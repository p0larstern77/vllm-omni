# MiniCPM-o 5.5 Stage 0 mixed-prefix evidence for #13572

The two runtime files changed by E04 were restored from base `988fd0d986a03cef800f85d28f768824c781265b` for the first process. The second used head `108e5f942a13ac7312023155daca985f1af192d5`. Both ran on the same RTX 5090 host with Python 3.12, vLLM 0.36.0 and torch 2.14.0+cu132. The source tree emitted a version mismatch warning. No checkpoint, NPU or end-to-end serving run. These are synthetic encoder outputs generated with seed 2027. Codex assisted with implementation, testing, analysis and writing.

Run the script from each checkout in order, pointing both commands to the same writable copy of this evidence script in an empty directory.

```bash
export OMP_NUM_THREADS=1 VLLM_PLUGINS=''
# From the base checkout
PYTHONPATH=. python /tmp/paired.py base > /tmp/base.log
# From the head checkout
PYTHONPATH=. python /tmp/paired.py head > /tmp/head.log
```

In each log the first timing group is reuse disabled and the second is enabled. The two processes ran sequentially. Each group contains seven synchronized 32-batch samples after 16 warmups. Times include CPU dispatch and state setup. Compare both enabled columns for revision differences and both head columns for the effect of reuse within one process. A zero input code denotes silence. Other codes specify the synthetic speech patch value.

The five session steps use four ordered rows. Step 3 resets every session before processing. Each NPZ stores the actual BF16 outputs as uint16 bits, with the baseline enabled array stored directly. XOR deltas losslessly encode the other three arrays. KV includes the full active history. Run `python verify.py` with NumPy to reconstruct and compare every output. FP32 was checked in process. Only the BF16 arrays are archived.
