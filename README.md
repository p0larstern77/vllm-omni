# MiniCPM-o 5.5 camera upload measurements for PR #13469

[PR #13469](https://github.com/vllm-project/vllm-omni/pull/13469) covers E03. These are component measurements on synthetic RGB inputs with one RTX 5090, torch 2.14.0+cu132 and vLLM 0.36.0. No checkpoint or live serving run.

| Run | Baseline | Candidate |
| --- | --- | --- |
| Timing and profiler | [base.log](base.log) | [candidate.log](candidate.log) |
| 448×448 trace | [base](base-448.json) | [candidate](candidate-448.json) |
| 640×480 trace | [base](base-640.json) | [candidate](candidate-640.json) |
| Separate parity replay | [base arrays](base-pixels.npz) | [candidate arrays](candidate-pixels.npz) |

The baseline is 0ab1b4de76079fc7fb5a33de7e8312774beb5c60. The original timed candidate is b0b7156726bb0cd731ca11aae9741fcfa419bfda. The parity replay used 291f3defb84a27462905c27b9f414f0008ded136, which only extends a test relative to the timed candidate. Production code is identical.

Use the raw download for each JSON in a Chrome trace viewer. Host names were removed from profiler metadata and local checkout paths were replaced in logs. Profiler events, timing rounds and copy counts are unchanged.

Save [camera.py](camera.py) and [export_pixels.py](export_pixels.py) outside the checkout. From each revision run the corresponding script with tag base or candidate. For example, from the timed baseline run `PYTHONPATH=. python /path/to/camera.py base`. For pixel outputs run `PYTHONPATH=. python /path/to/export_pixels.py base`. Each log reports all nine 300-frame rounds per size after 32 warmup frames and a separate 32-frame profile.

The NPZ files contain five synthetic input arrays, their CPU references and all 15 GPU results for ABAABABCDCDABEA. A/B are 640×480, C/D are 448×448 and E is the non-grid 1280×960 case. Use `numpy.load(path, allow_pickle=False)` to inspect them. Each GPU array matched its CPU reference exactly and the two archives are byte-identical.

Codex assisted with implementation, tests, measurement and writing.
