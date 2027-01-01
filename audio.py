import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from types import SimpleNamespace as NS
from processing_minicpmo import MiniCPMAAudioProcessor, MiniCPMOProcessor
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import StreamingAudioKVCache
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.silent_prefix import SilentPrefix
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime as Runtime


def audio(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample_poly(x.mean(axis=1), 16000, rate)


room, speech = audio("room.mp3"), audio("speech.wav")
print("samples", len(room), len(speech), "room RMS dBFS", 20 * np.log10(np.mean(room**2) ** 0.5))
assert len(room) >= 5 * 16000


class Prefix(SilentPrefix):
    def _signature(self, req, chunk):
        sig = super()._signature(req, chunk)
        counts[0] += int(sig is not None)
        return sig

    def _restore(self, state, chunk, signature):
        result = super()._restore(state, chunk, signature)
        counts[1] += int(result is not None)
        return result


def encode(chunks):
    counts[2] += len(chunks)
    caches = []
    for chunk in chunks:
        kv = chunk.cache or StreamingAudioKVCache(2, 4, 2, 1500)
        kv.reserve(kv.length + 50, dtype=torch.float32, device=torch.device("cpu"))
        kv.commit(kv.length, torch.ones((2, 2, 50, 4)))
        kv.length += 50
        caches.append(kv)
    return [torch.ones(12, 4) for _ in chunks], caches


m = object.__new__(Runtime)
m.stage_model = m.thinker = None
m._batched_audio_encoder_fn = encode
for source, background in [("zero", np.zeros_like(room)), ("mic", room)]:
    m._silent_prefix = Prefix()
    for phase in ("cold", "warm"):
        if phase == "warm" and source == "mic":
            m._silent_prefix = warm_zero
        states = [NS(audio_encoder_chunk_idx=0, audio_past_key_values=None) for _ in range(4)]
        processors = []
        for _ in states:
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
            processors.append(p)
        totals = np.zeros(3, dtype=int)
        for i in range(5):
            counts = [0, 0, 0]
            batch = []
            for s, p, onset in zip(states, processors, [1, 2, 3, 5], strict=True):
                j = i - onset
                x = background[i * 16000 : (i + 1) * 16000] if j < 0 else speech[j * 16000 : (j + 1) * 16000]
                if not i:
                    x = np.pad(x, (560, 0))
                f = m._streaming_audio_feature(x, i, p)
                batch.append(NS(state=s, batch_feature=f))
            m._stage_audio_embeddings_batch(batch)
            assert counts[1] + counts[2] == 4
            print(source, phase, i, tuple(f["audio_features"].shape), counts)
            totals += counts
            for s in states:
                s.audio_encoder_chunk_idx += 1
        print("total", source, phase, "eligible hits encoded", totals)

    if source == "zero":
        warm_zero = m._silent_prefix
