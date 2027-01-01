import ast
import contextlib
import json
import sys

from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import transformers
from model.configuration_minicpmo import MiniCPMOConfig
from model.modeling_minicpmo import MiniCPMO
from model.processing_minicpmo import MiniCPMAAudioProcessor, MiniCPMOProcessor

sys.modules["vllm_omni.platforms.interface"] = NS(pause_gc_during_capture=contextlib.nullcontext)
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
    encode_streaming_audio_batch,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.silent_prefix import (
    SilentPrefix,
)


def stage(version, parent, methods):
    source = Path(f"vllm_omni/model_executor/models/minicpmo_{version}/duplex/stage0.py")
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name.endswith("Stage0DuplexRuntime")
    )
    node.bases = [ast.Name(id="Parent", ctx=ast.Load())]
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert len(node.body) == len(methods)
    scope = dict(
        Parent=parent,
        suppress=contextlib.suppress,
        __package__=f"vllm_omni.model_executor.models.minicpmo_{version}.duplex",
    )
    code = "from __future__ import annotations\n" + ast.unparse(node)
    exec(compile(code, str(source), "exec"), scope)
    return scope[node.name]


base = stage(
    "4_5",
    object,
    {
        "_set_audio_chunk_metadata",
        "_encode_ready_audio",
        "_batched_audio_chunk",
        "_stage_audio_embeddings_batch",
        "_streaming_audio_feature",
        "_process_streaming_audio",
    },
)
runtime = stage("5_5", base, {"_stage_audio_embeddings_batch"})
speech, rate = sf.read("speech.wav", dtype="float32")
assert rate == 16000
zero = np.zeros(16000, dtype=np.float32)


def waveform(i, onset):
    start = (i - onset) * 16000
    if start < 0 or start >= len(speech):
        return zero.copy()
    return np.pad(speech[start : start + 16000], (0, max(0, start + 16000 - len(speech))))


def session():
    p = object.__new__(MiniCPMOProcessor)
    p.audio_processor = MiniCPMAAudioProcessor()
    p.set_streaming_mode(
        mode="exact",
        chunk_ms=1000,
        first_chunk_ms=1035,
        cnn_redundancy_ms=20,
        enable_sliding_window=True,
        slide_trigger_seconds=30.0,
        slide_stride_seconds=10.0,
    )
    p.reset_streaming()
    return NS(audio_encoder_chunk_idx=0, audio_past_key_values=None, processor=p)


def embeddings(model, reuse):
    w = object.__new__(runtime)
    w._silent_prefix = SilentPrefix() if reuse else None
    w._use_native_audio_cache = False
    sizes = []

    def encode(chunks):
        sizes.append(len(chunks))
        return encode_streaming_audio_batch(
            model.apm,
            model.audio_projection_layer,
            model.audio_avg_pooler,
            chunks,
            pool_step=model.config.audio_pool_step,
        )

    w._batched_audio_encoder = lambda: encode

    def step(states, waves):
        requests = []
        for s, x in zip(states, waves, strict=True):
            i = s.audio_encoder_chunk_idx
            f = w._streaming_audio_feature(x if i else np.pad(x, (560, 0)), i, s.processor)
            requests.append(NS(state=s, batch_feature=f))
        sizes.clear()
        y = w._stage_audio_embeddings_batch(requests)
        for s in states:
            s.audio_encoder_chunk_idx += 1
        return y

    warm = session()
    for i in range(4):
        step([warm], [zero])
    states = [session(), session()]
    rows = {"a": [], "b": [], "reset": []}
    counts = []
    for i in range(13):
        if i == 3:
            states[1] = session()
        waves = [waveform(i, 1), waveform(i - 3, 1) if i >= 3 else zero.copy()]
        y = step(states, waves)
        counts.append(sum(sizes))
        for key, x, out in zip(["a", "reset" if i >= 3 else "b"], waves, y, strict=True):
            rows[key].append((x, out.clone()))
    print("reuse", reuse, "rows", counts, flush=True)
    return rows


def decode(model, host, rows, threshold):
    results = {}
    for key, seq in rows.items():
        torch.manual_seed(2027)
        host.prepare()
        decisions = []
        for x, y in seq:
            with patch.object(model, "get_audio_embedding_streaming", return_value=[[y]]) as mock:
                pre = host.streaming_prefill(audio_waveform=x.copy())
                assert pre["success"] and mock.call_count == 1, pre
            out = host.streaming_generate(
                decode_mode="greedy", ls_decision_mode="binary", speak_threshold=threshold, ls_log_prob=True
            )
            decisions.append("LISTEN" if out["is_listen"] else "SPEAK")
            print(key, len(decisions) - 1, decisions[-1], out.get("p_speak"), out.get("ls_decision"), flush=True)
        results[key] = dict(
            decisions=decisions,
            first_speak=decisions.index("SPEAK") if "SPEAK" in decisions else None,
        )
    return results


@torch.inference_mode()
def run():
    torch.manual_seed(2027)
    print(
        torch.__version__,
        transformers.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    cfg = MiniCPMOConfig.from_pretrained("model")
    cfg.init_tts = cfg.init_vision = False
    from accelerate import init_empty_weights
    from safetensors import safe_open

    cfg._name_or_path = str(Path("model").resolve())
    cfg._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = MiniCPMO(cfg)
    expected = model.state_dict()
    index = json.loads(Path("model/model.safetensors.index.json").read_text())["weight_map"]
    assert set(expected) <= set(index)
    weights = {}
    for shard in sorted({index[name] for name in expected}):
        with safe_open("model/" + shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name not in expected:
                    continue
                assert name not in weights and index[name] == shard
                value = tensors.get_tensor(name)
                assert value.shape == expected[name].shape, name
                weights[name] = value.to("cuda", dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
                del value
        print("loaded", shard, len(weights), "/", len(expected), flush=True)
    model.load_state_dict(weights, strict=True, assign=True)
    del weights, expected
    model = model.to("cuda").eval()
    print("loaded all required tensors", torch.cuda.memory_allocated(), flush=True)

    host = model.as_duplex(device="cuda:0", generate_audio=False)
    print(
        "binary_available",
        getattr(host.decoder, "ls_decision_available", False),
        flush=True,
    )
    a, b = [embeddings(model, reuse) for reuse in (False, True)]
    print(
        "max_embedding_error",
        max((u - v).abs().max().item() for key in a for (_, u), (_, v) in zip(a[key], b[key], strict=True)),
        flush=True,
    )
    assert host.decoder.ls_decision_available
    matches = []
    observed = False
    for threshold in (0.3, 0.5, 0.1, 0.01):
        if threshold < 0.3 and observed:
            break
        print("threshold", threshold, flush=True)
        off, on = decode(model, host, a, threshold), decode(model, host, b, threshold)
        print(json.dumps(dict(threshold=threshold, off=off, on=on, match=off == on)), flush=True)
        matches.append(off == on)
        observed |= any(row["first_speak"] is not None for row in off.values())
    assert all(matches)


if __name__ == "__main__":
    run()
