from pathlib import Path

import numpy as np


def decode(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


for step, length in enumerate([50, 100, 150, 50, 100]):
    for kind in ("embedding", "kv"):
        with np.load(Path(__file__).with_name(f"{kind}_{step}.npz")) as data:
            base = data["base"]
            assert base.shape[0] == 4
            if kind == "kv":
                assert base.shape[-2] == length
            for mode in ("base_off", "head_off", "head_on"):
                result = decode(base ^ data[f"{mode}_xor_base"])
                assert np.isfinite(result).all()
                np.testing.assert_allclose(result, decode(base), atol=0.032, rtol=0.032)
                print(step, kind, mode, result.shape, np.max(np.abs(result - decode(base))))
