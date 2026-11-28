"""Exercise committed-only DFlash2 state on an Intel NPU and compare it to PyTorch."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from compare_npu import compare


def test_ring(replay, model_dir, pack, directory):
    rng = np.random.default_rng(356)
    rng.normal(size=(8, 12800)).astype("<f4").tofile(directory / "taps.f32")
    # Real target embeddings are small. A scaled FP16 RMSNorm once produced
    # non-finite values for this amplitude.
    (0.015 * rng.normal(size=(8, 2560))).astype("<f4").tofile(directory / "embed.f32")
    capacity = json.loads((model_dir / "manifest.json").read_text())["ring"]
    # The full model crosses the physical ring boundary. A bounded model uses
    # its last eight slots, exercising the largest legal anchor.
    anchor = 2067 if capacity == 2064 else capacity
    first = anchor - 8
    instructions = [
        f"block {anchor} embed.f32 empty.f32",
        f"commit {first} 8 taps.f32",
        f"block {anchor} embed.f32 full.f32",
        f"block {anchor} embed.f32 rejected.f32",
        f"rewind {first+3}",
        f"block {anchor} embed.f32 partial.f32",
    ]
    if capacity == 2064:
        instructions += ["block 4105 embed.f32 boundary.f32", "block 4110 embed.f32 expired.f32"]
    instructions += [
        "rewind 0",
        f"block {anchor} embed.f32 reset.f32",
        f"commit {first} 3 partial-taps.f32",
        f"block {anchor} embed.f32 fresh-partial.f32",
    ]
    tensors = np.fromfile(directory / "taps.f32", "<f4").reshape(8, 12800)
    tensors[:3].tofile(directory / "partial-taps.f32")
    trace = directory / "trace.txt"
    trace.write_text("\n".join(instructions) + "\n")
    subprocess.run([replay, model_dir, pack, trace], check=True)
    def output(name):
        return np.fromfile(directory / f"{name}.f32", "<f4")
    for left, right in [("full", "rejected"), ("partial", "fresh-partial"), ("empty", "reset")]:
        np.testing.assert_array_equal(output(left), output(right))
    if np.array_equal(output("empty"), output("full")):
        raise AssertionError("committing eight rows did not affect the block")
    with torch.inference_mode():
        compare(pack, trace, 0.99)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("pack", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as directory:
        test_ring(args.replay.resolve(), args.model_dir, args.pack, Path(directory))
