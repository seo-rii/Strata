"""Check proposal quality with 1/2-bit levels stored in FP16 NPU constants.

The original DF2P pack still supplies all GPU selector weights. This diagnostic
measures the numerical effect of requantization and retains FP16 arithmetic.
"""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "terminal/tools/dflash2"))
from export_npu import Pack, fit_q2_groups, write_graphs


class Requantized(Pack):
    def __init__(self, path, bits):
        super().__init__(path)
        self.bits = bits

    def weight(self, name, precision="<f2", indices=None):
        original = super().weight(name, precision, indices)
        if self.tensors[name][0] != "q4_0":
            return original
        # Independently fit one symmetric scale per original group of 32.
        groups = original.reshape(-1, 32)
        output = np.empty_like(groups)
        for start in range(0, len(groups), 8192):
            w = groups[start:start + 8192].astype("f4")
            if self.bits == 2:
                codes, scale = fit_q2_groups(w)
                output[start:start + len(w)] = (2 * codes.astype("f4") - 3) * scale
            else:
                scale = np.abs(w).mean(axis=1, keepdims=True)
                output[start:start + len(w)] = np.copysign(scale, w)
        return output.reshape(original.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bits", required=True, type=int, choices=(1, 2))
    args = parser.parse_args()
    args.directory.parent.mkdir(parents=True, exist_ok=True)
    if args.directory.exists():
        raise FileExistsError(args.directory)
    with TemporaryDirectory(dir=args.directory.parent) as temporary:
        staged = Path(temporary) / "graphs"
        staged.mkdir()
        model = Requantized(args.pack, args.bits)
        write_graphs(model, args.pack, staged, f"w{args.bits}-levels-in-fp16", "fused", 512)
        staged.rename(args.directory)
