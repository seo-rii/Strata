"""Compare a Level Zero replay to the existing PyTorch FP32 DFlash2 reference."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dflash2_ref import Drafter
from export_npu import Pack


class TraceReference(Drafter):
    def __init__(self, pack):
        cfg = pack.cfg
        self.H, self.L = int(cfg["hidden"]), int(cfg["layers"])
        self.NH, self.NKV, self.HD = int(cfg["heads"]), int(cfg["kv_heads"]), int(cfg["head_dim"])
        self.win, self.gs, self.ks = int(cfg["window"]), int(cfg["conv_group"]), int(cfg["conv_kernel"])
        self.eps, self.theta = float(cfg["eps"]), float(cfg["rope_theta"])
        self.inv_freq = self.theta ** (-torch.arange(0, self.HD, 2, dtype=torch.float32) / self.HD)
        self.w = {}
        for name in pack.tensors:
            if name.startswith("candidate_selector."):
                continue
            w = torch.from_numpy(pack.weight(name, "<f4"))
            if name.endswith("base_kernel"):
                w = w.reshape(2, 2, self.H)
            elif w.shape[-1] == 1:
                w = w.flatten()
            self.w[name] = w


def compare(pack_path, trace, min_cosine):
    reference = TraceReference(Pack(pack_path))
    slots = {}
    blocks = 0
    for line in trace.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        op, pos = fields[0], int(fields[1])
        if op == "rewind":
            slots = {k: v for k, v in slots.items() if v[0] < pos}
        elif op == "commit":
            count = int(fields[2])
            taps = np.fromfile(trace.parent / fields[3], "<f4").reshape(count, 12800)
            for i, row in enumerate(taps):
                slots[(pos+i) % 2064] = (pos+i, row.copy())
        elif op == "block":
            active = sorted((p, row) for p, row in slots.values() if pos-reference.win < p < pos)
            positions = torch.tensor([p for p, _ in active], dtype=torch.long)
            feats = np.stack([row for _, row in active]) if active else np.empty((0, 12800), np.float32)
            reference.set_context(torch.from_numpy(feats), positions)
            embeds = np.fromfile(trace.parent / fields[2], "<f4").reshape(8, reference.H)
            ref = reference.block_hidden(pos, torch.from_numpy(embeds)).numpy()
            actual = np.fromfile(trace.parent / fields[3], "<f4").reshape(ref.shape)
            cosine = np.sum(actual*ref, axis=1) / (np.linalg.norm(actual, axis=1)*np.linalg.norm(ref, axis=1)).clip(min=1e-30)
            diff = actual-ref
            print(f"position {pos}, {len(active)} context rows, min cosine {cosine.min():.6f}, "
                  f"RMSE {np.sqrt(np.mean(diff**2)):.6g}, max abs {np.abs(diff).max():.6g}")
            if not np.isfinite(cosine).all() or cosine.min() < min_cosine:
                raise ValueError("hidden row parity threshold missed")
            blocks += 1
        else:
            raise ValueError(f"unknown trace operation {op}")
    if not blocks:
        raise ValueError("trace has no blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--min-cosine", type=float, default=0.99)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        compare(args.pack, args.trace, args.min_cosine)
