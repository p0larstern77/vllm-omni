import sys, numpy as np
from pathlib import Path
mode = sys.argv[1]
root = Path(__file__).resolve().parent
from types import SimpleNamespace as NS
from statistics import median
import torch, time, vllm
from torch import nn
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.whisper.modeling_whisper import WhisperConfig
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMWhisperEncoder,
    MultiModalProjector,
)
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
    encode_streaming_audio_batch,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.silent_prefix import (
    SilentPrefix,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import (
    MiniCPMO55Stage0DuplexRuntime as Runtime,
)


def state():
    return NS(audio_encoder_chunk_idx=0, audio_past_key_values=None)


def request(s, speech):
    i = s.audio_encoder_chunk_idx
    frames = 104 if i else 102
    x = torch.full((1, 80, frames), -1.5)
    if speech:
        x[..., 15:35] = speech
    f = BatchFeature(data={"audio_features": x, "audio_feature_lens": [torch.tensor([frames])]})
    f.chunk_idx = i
    return NS(state=s, batch_feature=f)


@torch.inference_mode()
def run(dtype):
    torch.manual_seed(2027)
    cfg = WhisperConfig(
        num_mel_bins=80,
        d_model=256,
        encoder_layers=4,
        encoder_attention_heads=4,
        encoder_ffn_dim=1024,
        max_source_positions=1500,
        dropout=0.0,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "sdpa"
    encoder = MiniCPMWhisperEncoder(cfg).eval().to("cuda", dtype)
    projection = MultiModalProjector(in_dim=256, out_dim=192).eval().to("cuda", dtype)
    pool = nn.AvgPool1d(5, stride=5)
    calls = []

    def encode(chunks):
        calls.append(len(chunks))
        return encode_streaming_audio_batch(encoder, projection, pool, chunks, pool_step=5)

    def worker(cache):
        m = object.__new__(Runtime)
        m._silent_prefix = SilentPrefix() if cache else None
        m._batched_audio_encoder_fn = encode
        return m

    ref, opt = worker(False), worker(True)

    def step(m, states, values):
        out = m._stage_audio_embeddings_batch([request(s, v) for s, v in zip(states, values, strict=True)])
        for s in states:
            s.audio_encoder_chunk_idx += 1
        return out

    warm = [state()]
    for _ in range(4):
        step(opt, warm, [0])
    rs, os = [state() for _ in range(4)], [state() for _ in range(4)]
    diffs = [0.0, 0.0]
    for j, (values, work) in enumerate(
        [
            ([0, 1, 0, 2], [2]),
            ([1, 0, 0, 3], [3]),
            ([0, 0, 0, 0], [3]),
            ([0, 0, 0, 0], []),
            ([1, 0, 0, 0], [1]),
        ]
    ):
        if j == 3:
            for s in rs + os:
                s.audio_past_key_values = None
                s.audio_encoder_chunk_idx = 0
        a = step(ref, rs, values)
        calls.clear()
        b = step(opt, os, values)
        assert calls == ([4] if mode == "base" else work), (calls, work)
        print("step", j, values, "reset", j == 3, "encoded off/on", 4, sum(calls), "lengths", [s.audio_past_key_values.length for s in os], flush=True)
        if dtype == torch.bfloat16:
            for label, outputs, sessions in [("on", b, os), ("off", a, rs)]:
                for kind, tensor in [
                    ("embedding", torch.stack(outputs)),
                    ("kv", torch.stack([s.audio_past_key_values.history(s.audio_past_key_values.length) for s in sessions])),
                ]:
                    data = tensor.contiguous().view(torch.uint16).cpu().numpy()
                    path = root / f"{kind}_{j}.npz"
                    if mode == "base" and label == "on":
                        np.savez_compressed(path, base=data)
                    else:
                        with np.load(path) as f:
                            saved = dict(f)
                        base = saved["base"]
                        torch.testing.assert_close(torch.from_numpy(base).view(torch.bfloat16), tensor.cpu(), atol=0.032, rtol=0.032)
                        saved[mode + "_" + label + "_xor_base"] = data ^ base
                        np.savez_compressed(path, **saved)
        for i in range(4):
            k, q = rs[i].audio_past_key_values, os[i].audio_past_key_values
            assert k.length == q.length
            for h, (u, v) in enumerate([(a[i], b[i]), (k.history(k.length), q.history(q.length))]):
                diffs[h] = max(diffs[h], (u - v).abs().max().item())
                tol = 1e-4 if dtype == torch.float32 else 0.032
                torch.testing.assert_close(u, v, atol=tol, rtol=tol)
        assert len({s.audio_past_key_values.history(1).data_ptr() for s in os}) == 4
    print(dtype, "20 row comparisons, max abs embedding, KV:", diffs, flush=True)
    if dtype == torch.float32:
        return
    for pos, values in [(0, [0, 1, 0, 2]), (0, [0, 0, 0, 2]), (0, [1, 2, 3, 4]), (1, [1, 2, 3, 4])]:
        rows = [request(state(), v) for v in values]

        if pos:
            step(ref, [r.state for r in rows], values)
            rows = [request(r.state, v) for r, v in zip(rows, values)]

        def bench(m, count):
            calls.clear()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(count):
                for row in rows:
                    if pos:
                        row.state.audio_past_key_values.length = 50
                    else:
                        row.state.audio_past_key_values = None
                m._stage_audio_embeddings_batch(rows)
            torch.cuda.synchronize()
            return round(1e6 * (time.perf_counter() - start) / count, 2), sum(calls) / count

        for m in [ref, opt]:
            bench(m, 16)
        samples = [[], []]
        for k in range(7):
            for idx in [0, 1] if k % 2 == 0 else [1, 0]:
                samples[idx].append(bench([ref, opt][idx], 32))
        print(
            pos,
            values,
            "us/batch and rows",
            samples,
            "medians",
            [median(t for t, _ in group) for group in samples],
            flush=True,
        )


print(mode, __import__("transformers").__version__)
print(torch.cuda.get_device_name(), torch.__version__, vllm.__version__)
for dtype in [torch.float32, torch.bfloat16]:
    run(dtype)
