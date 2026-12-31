import json, sys, time, statistics
from pathlib import Path
import numpy as np
from PIL import Image
import torch, vllm
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import (
    MiniCPMO55Stage0DuplexRuntime as Worker,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import prepare_frame
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs, _Replay

tag = sys.argv[1]
print(torch.cuda.get_device_name(), torch.__version__, vllm.__version__, tag)
torch.set_num_threads(1)
w = object.__new__(Worker)
w.device = torch.device("cuda")
w._camera_graphs = UnitGraphs("camera", 8)


def rgb(width, height, swap):
    a = np.zeros((height, width, 3), dtype=np.uint8)
    a[:, : width // 2] = (250, 10, 15)
    a[:, width // 2 :] = (10, 25, 240)
    a[height // 3 : height // 2, :, 1] = 220
    if swap:
        a = a[::-1, ::-1].copy()
    im = Image.fromarray(a)
    f = prepare_frame(im, pinned_bytes=True)
    assert "camera_grid" in f and f["pixel_values"][0][0].is_pinned()
    return f, prepare_frame(im)["pixel_values"][0][0]


def upload(f):
    return w._upload_camera_frame(f)["pixel_values"][0][0]


@torch.inference_mode()
def verify():
    frames = {
        name: rgb(x, y, i)
        for name, x, y, i in [
            ("A", 640, 480, 0),
            ("B", 640, 480, 1),
            ("C", 448, 448, 0),
            ("D", 448, 448, 1),
        ]
    }
    assert not torch.equal(frames["A"][1], frames["B"][1])
    assert not torch.equal(frames["C"][1], frames["D"][1])
    for k in "AB" * 8:
        upload(frames[k][0])
    orig = _Replay.run
    hits = []

    def record(self, args):
        hits.append((id(self), args[0].device.type))
        return orig(self, args)

    _Replay.run = record
    first = None
    try:
        for k in "ABABCDCDAB":
            frame, ref = frames[k]
            start = len(hits)
            prior_graphs = len(w._camera_graphs._graphs)
            out = upload(frame)
            replay = len(hits) == start + 1
            if k in "AB":
                assert replay and hits[-1][0] == hits[0][0]
            if replay:
                captured = len(w._camera_graphs._graphs) > prior_graphs
                assert hits[-1][1] == (
                    "cpu" if tag == "candidate" and not captured else "cuda"
                )
                print("capture" if captured else "cache hit", hits[-1][1])
            assert torch.equal(out.cpu(), ref), (k, (out.cpu() - ref).abs().max())
            if first is None:
                first = out
                snapshot = out.clone()
            else:
                assert first.data_ptr() != out.data_ptr()
                assert torch.equal(first, snapshot)
                assert torch.equal(first.cpu(), frames["A"][1])
            print(
                k,
                frame["camera_grid"],
                "replay",
                replay,
                "exact pixels + retained first OK",
            )
        assert len(hits) == 8 and len(w._camera_graphs._graphs) == 2
    finally:
        _Replay.run = orig
    for k1, k2 in [("A", "B"), ("C", "D")]:
        pair = [frames[k1][0], frames[k2][0]]
        h, width, _ = pair[0]["pixel_values"][0][0].shape

        def run(n):
            for i in range(n):
                upload(pair[i % 2])
            torch.cuda.synchronize()

        run(32)
        times = []
        for _ in range(9):
            start = time.perf_counter()
            run(300)
            times.append((time.perf_counter() - start) * 1e6 / 300)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CUDA,
                torch.profiler.ProfilerActivity.CPU,
            ]
        ) as p:
            run(32)
        name = f"{tag}-{width}.json"
        p.export_chrome_trace(name)
        events = json.loads(Path(name).read_text())["traceEvents"]
        launches = [
            e
            for e in events
            if "graphlaunch" in e.get("name", "").lower() and e.get("ph") == "X"
        ]
        copies = {
            d: [
                e["args"]["bytes"]
                for e in events
                if "Memcpy " + d in e.get("name", "") and "bytes" in e.get("args", {})
            ]
            for d in ["HtoD", "DtoD"]
        }
        print(
            json.dumps(
                dict(
                    width=width,
                    height=h,
                    grid=pair[0]["camera_grid"],
                    frames=32,
                    launches=len(launches),
                    median_us=statistics.median(times),
                    rounds=times,
                    bytes_per_frame={d: sum(v) / 32 for d, v in copies.items()},
                    rgb_d2d=copies["DtoD"].count(width * h * 3),
                )
            ),
            flush=True,
        )
        assert len(launches) == 32
        assert copies["HtoD"] == [width * h * 3] * 32
        assert copies["DtoD"].count(width * h * 3) == (0 if tag == "candidate" else 32)


verify()
