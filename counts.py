from types import SimpleNamespace as NS

import torch
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
    StreamingAudioKVCache,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.silent_prefix import (
    SilentPrefix,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import (
    MiniCPMO55Stage0DuplexRuntime as Runtime,
)


def worker(enabled):
    m = object.__new__(Runtime)
    m._silent_prefix = SilentPrefix() if enabled else None
    prepare = m._batched_audio_chunk

    def get(*args, **kwargs):
        counts[0] += 1
        return prepare(*args, **kwargs)

    def encode(chunks):
        counts[1] += len(chunks)
        caches = []
        for chunk in chunks:
            kv = chunk.cache or StreamingAudioKVCache(2, 4, 2, 1500)
            kv.reserve(kv.length + 50, dtype=torch.float32, device=torch.device("cpu"))
            kv.commit(kv.length, torch.ones((2, 2, 50, 4)))
            kv.length += 50
            caches.append(kv)
        return [torch.ones(12, 4) for _ in chunks], caches

    m._batched_audio_chunk = get
    m._batched_audio_encoder_fn = encode
    return m


def request(value, state=None):
    n = 104 if state else 102
    return NS(
        state=state or NS(audio_past_key_values=None, audio_encoder_chunk_idx=0),
        batch_feature={
            "audio_features": torch.full((1, 80, n), value),
            "audio_feature_lens": [torch.tensor([n])],
        },
    )


def check(name, m, batch):
    counts[:] = [0, 0]
    m._stage_audio_embeddings_batch(batch)
    print(name, *counts)


counts = []
for enabled in [False, True]:
    m = worker(enabled)
    rows = [request(1.0) for _ in range(4)]
    check("speech_" + str(enabled), m, rows)
    if enabled:
        check("cold", m, [request(-1.5)])
        s = rows[0].state
        s.audio_encoder_chunk_idx += 1
        check("mixed", m, [request(1.0, s), request(-1.5), request(-1.5), request(2.0)])
