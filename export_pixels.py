from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import (
    MiniCPMO55Stage0DuplexRuntime as Worker,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import prepare_frame
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs


@torch.inference_mode()
def export(tag):
    worker = object.__new__(Worker)
    worker.device = torch.device("cuda")
    worker._camera_graphs = UnitGraphs("camera", 2)
    arrays = {}
    for key, (width, height) in zip(
        "ABCDE", [(640, 480)] * 2 + [(448, 448)] * 2 + [(1280, 960)], strict=True
    ):
        a = np.zeros((height, width, 3), dtype=np.uint8)
        a[:, : width // 2] = (250, 10, 15)
        a[:, width // 2 :] = (10, 25, 240)
        a[height // 3 : height // 2, :, 1] = 220
        if key in "BD":
            a = a[::-1, ::-1].copy()
        arrays["input_" + key] = a
        arrays["cpu_" + key] = prepare_frame(Image.fromarray(a))["pixel_values"][0][
            0
        ].numpy()
    for i, key in enumerate("ABAABABCDCDABEA"):
        f = prepare_frame(Image.fromarray(arrays["input_" + key]), pinned_bytes=True)
        assert ("camera_grid" in f) == (key != "E")
        out = worker._upload_camera_frame(f)["pixel_values"][0][0]
        if i == 3:
            first = out
        if i >= 3:
            np.testing.assert_array_equal(first.cpu().numpy(), arrays["cpu_A"])
        pixels = out.cpu().numpy()
        np.testing.assert_array_equal(pixels, arrays["cpu_" + key])
        arrays[f"gpu_{i:02d}_{key}"] = pixels
    assert len(worker._camera_graphs._graphs) == 2
    np.savez_compressed(Path(f"{tag}-pixels.npz"), **arrays)
    print(tag, "all 15 outputs matched CPU")


export(sys.argv[1])
