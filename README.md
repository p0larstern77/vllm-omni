# MiniCPM-o 5.5 Stage 0 mixed-prefix evidence for #13572

The three runtime files changed by E04 were restored from base `a994cc0ab761fba03f9e8a1c5b98d9022115af7e` for the first process. The second used head `c6766b4212bfb2779b5045dabbb29b8aced3e8eb`. Both ran on the same RTX 5090 host with Python 3.12, vLLM 0.36.0 and torch 2.14.0+cu132. The source tree emitted a version mismatch warning. The RTX 5090 benchmark uses synthetic encoder outputs generated with seed 2027. See below for a separate real-checkpoint replay on the GB10. No NPU or end-to-end serving run. Codex assisted with implementation, testing, analysis and writing.

Run the script from each checkout in order, pointing both commands to the same writable copy of this evidence script in an empty directory.

```bash
export OMP_NUM_THREADS=1 VLLM_PLUGINS=''
# From the base checkout
PYTHONPATH=. python /tmp/paired.py base > /tmp/base.log
# From the head checkout
PYTHONPATH=. python /tmp/paired.py head > /tmp/head.log
```

In each log the first timing group is reuse disabled and the second is enabled. The frozen base and head ran sequentially. Each group contains seven synchronized 32-batch samples after 16 warmups. Times include CPU dispatch and state setup. Compare both enabled columns for revision differences and both head columns for the effect of reuse within one process. A zero input code denotes silence. Other codes specify the synthetic speech patch value.

The five session steps use four ordered rows. Step 3 resets every session before processing. Each NPZ stores the actual BF16 outputs as uint16 bits, with the baseline enabled array stored directly. XOR deltas losslessly encode the other three arrays. KV includes the full active history. Run `python verify.py` with NumPy to reconstruct and compare every output. FP32 was checked in process. Only the BF16 arrays are archived.

## E04 follow-up for c6766b4

### Preparation and fallback

Run `python counts.py` with the repo root on PYTHONPATH on 108e5f9 and c6766b4. The two columns after the scenario name in before.log and after.log count chunk helper calls and rows sent to the stub encoder. The CPU regression test additionally exercises an unsupported row that must still use the individual fallback.

### Real inputs

The recording is the public [room tone_M24 by pushkin](https://freesound.org/people/pushkin/sounds/146435/) (CC0), recorded with an Oktava 012 in a quiet studio. Use the unmodified [HQ preview](https://cdn.freesound.org/previews/146/146435_336074-hq.mp3) as room.mp3. The mono 16 kHz speech input is [response_required_16k.wav](https://github.com/vllm-project/vllm-omni/blob/108e5f942a13ac7312023155daca985f1af192d5/tests/assets/minicpmo_4_5/response_required_16k.wav) saved as speech.wav. The processor is [processing_minicpmo.py](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be/processing_minicpmo.py).

| Input | SHA-256 |
|---|---|
| room.mp3 | 544c1d0b31a0d02cf60dbb6d21cbe7ae96aaf42431d7fdcea7f1999326a11d00 |
| speech.wav | 2e5fd4eb3ee434ce107ee3a0591fa624a33f7683c7462f45fe651c443c9af941 |
| processing_minicpmo.py | 9ad79120489cfd1f9569f8d1654f1b5209d06a9aa876bf8089343503c2a748b4 |

Run `OMP_NUM_THREADS=1 PYTHONPATH=/path/to/vllm-omni python audio.py` from the directory containing these inputs. The streaming extractor feeds the real Stage 0 dispatch with a stub encoder. No gain adjustment or noise gate. The MP3 preview was decoded and resampled to mono FP32 at 16 kHz. Room RMS over the preview was −56.19 dBFS. Four sessions receive speech at zero-based units 1, 2, 3 and 5 over five units. The fourth session stays quiet. Each trial uses new sessions. Cold trials start empty and warm trials use five units primed by exact silence.

Each row of audio.log records the source, cache condition, unit, feature shape and counts [eligible, hits, encoded]. Eligibility requires a valid signature, including the history check. Results describe these inputs only.

### Synthetic comparison

The rerun in head.log uses the same paired.py and GPU setup as the earlier run, now against the updated frozen base. All BF16 embedding and KV arrays were compared with the prior archive using numpy.array_equal and matched. OMP_NUM_THREADS=1, VLLM_PLUGINS empty. The timing records contain all seven rounds per case. No inference throughput claim is made.

Codex assisted with implementation, tests, data analysis and writing.

### GB10 decision replay

Use the [pinned OpenBMB snapshot](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be) under `model/` with the root Python modules, tokenizer, processor config, safetensors index and all 16 weight files. Verify file hashes against the snapshot metadata. Run from a clean scratch directory containing decision.py and speech.wav. Export only the required runtime files from a checkout of the PR:

```bash
git -C /path/to/vllm-omni archive c6766b4212bfb2779b5045dabbb29b8aced3e8eb \
  vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py \
  vllm_omni/model_executor/models/minicpmo_5_5/duplex/stage0.py \
  vllm_omni/model_executor/models/minicpmo_5_5/duplex/silent_prefix.py \
  vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_whisper_paged.py \
  vllm_omni/model_executor/models/minicpmo_4_5/streaming_audio_encoder.py | tar xf -
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python -u decision.py
```

The replay uses the checkpoint's own Python model code. It ran on one NVIDIA GB10 with Python 3.12, torch 2.10.0+cu128, transformers 5.27.0 and accelerate 1.16.0. Torch warned about compute capability 12.1 exceeding its reported 12.0 maximum. No CUDA graph, server, TTS or vision component is involved.

The loader constructs an empty model, streams the required tensors from the safetensors files and uses strict state-dict assignment. The harness extracts the relevant Stage 0 methods from the two source files with Python's AST module to avoid importing a serving engine. It calls the PR's batch dispatcher, SilentPrefix and streaming audio encoder with the checkpoint's real Whisper, projector and pooler. It passes the resulting embeddings to the official OpenBMB duplex decoder by substituting the model's per-session embedding call during prefill. This preserves the official decoder and avoids re-encoding each row. Session decoding is serial after two-row batch encoding.

Each arm primes four silent units. One session starts speech at unit 1. The other is silent for three units and restarts at batch index 3 with speech at local unit 1. Decoding starts fresh for each segment with seed 2027, greedy decoding, binary thresholds 0.3 (repository default) and 0.5 (argmax), and zero-based indices. If neither threshold elicits speech in the baseline, the harness also tries 0.1 and then 0.01 until a SPEAK is observed. Those additional runs are sensitivity checks. Only prefix reuse changes within each pair. The trace compares LISTEN/SPEAK decisions, not generated text or synthesized audio. A null first_speak means no SPEAK within the observed window.

### Observed decision difference

The unedited GB10 result.log ends in a failed parity assertion. The script ran as replay.py in the container and is included here as decision.py. Run `python verify-decisions.py` to reconstruct the decisions and check the recorded summaries. For each threshold the first 26 units are off and the next 26 are on. Units are zero-based within each segment.

| Threshold | A, 13 units off / on | B before reset, 3 units | B after reset, 10 units |
|---|---|---|---|
| 0.3, 0.5, 0.1 | 13 LISTEN / 13 LISTEN | 3 LISTEN in both | 10 LISTEN in both |
| 0.01 | 6 LISTEN + 7 SPEAK / 6 LISTEN + 5 SPEAK + 2 LISTEN | 3 LISTEN in both | 6 LISTEN + 4 SPEAK in both |

The first SPEAK index matched (6) in both speaking segments at 0.01. The subsequent differences in A were binary_locked_speak with reuse off and binary_listen with reuse on. At unit 6 the probabilities were 0.033086 off and 0.010987 on in A, 0.033086 off and 0.012432 on after reset. A threshold between those probabilities could change the first decision. This single input does not establish decision equivalence or the cause of the divergence.
