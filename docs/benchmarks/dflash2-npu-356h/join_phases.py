"""Join serve results, engine phases and Panther Lake PMT samples, or build the matched control fixture."""
import argparse
from bisect import bisect_left, bisect_right
import csv
import json
from pathlib import Path
import re
import statistics

from token_path import DECODE, join_trace


class Samples:
    def __init__(self, path):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
        self.time = [r["ns"] for r in rows]
        if len(rows) < 2 or any(y <= x for x, y in zip(self.time, self.time[1:])):
            raise ValueError("expected increasing QPC timestamps")
        self.period_ms = statistics.median(y - x for x, y in zip(self.time, self.time[1:])) / 1e6
        self.counters = {}
        for field, size, modulus in (("rd32", 32, 1 << 64), ("wr32", 32, 1 << 64),
                                     ("vpu1024", 1024, 1 << 32)):
            values = [0]
            for a, b in zip(rows, rows[1:]):
                values.append(values[-1] + size * ((b[field] - a[field]) % modulus))
            self.counters[field] = values
        clocks = [[r[f"mhz{i}"] for i in range(8)] for r in rows]
        self.levels = []
        for modules in clocks:
            live = [value for value in modules if value]
            self.levels.append([statistics.mean(live) if live else 0, len(live)/8, *modules])
        self.areas = [[0.] * 10]
        for n in range(1, len(rows)):
            dt = (self.time[n] - self.time[n-1]) / 1e6
            self.areas.append([area + (a+b)*dt/2 for area, a, b in
                               zip(self.areas[-1], self.levels[n-1], self.levels[n])])

    def at(self, stamp):
        i = min(bisect_right(self.time, stamp)-1, len(self.time)-2)
        if i < 0 or stamp > self.time[-1]:
            raise ValueError("telemetry does not cover engine time")
        u = (stamp-self.time[i])/(self.time[i+1]-self.time[i])
        return i, u

    def window(self, begin, end):
        i, a = self.at(begin)
        j, b = self.at(end)
        ms = (end-begin)/1e6
        if ms <= 0:
            raise ValueError("invalid phase duration")
        def difference(v):
            return v[j] - v[i] + b*(v[j+1]-v[j]) - a*(v[i+1]-v[i])
        def area(i, fraction, k):
            dt = fraction*(self.time[i+1]-self.time[i])/1e6
            v = self.levels[i][k]
            return self.areas[i][k] + dt * (v + fraction*(self.levels[i+1][k]-v)/2)
        av = [(area(j,b,k)-area(i,a,k))/ms for k in range(10)]
        return dict(begin_ns=begin, end_ns=end, ms=ms, read_B=difference(self.counters["rd32"]),
                    write_B=difference(self.counters["wr32"]), vpu_B=difference(self.counters["vpu1024"]),
                    mhz=av[0], reporting=av[1], module_mhz=av[2:],
                    samples=bisect_right(self.time,end)-bisect_left(self.time,begin))


def join(requests, log, samples):
    result = join_trace(requests, log)
    for req, (section, _) in zip(result, DECODE.findall(log), strict=True):
        windows = iter(req["path"]["windows"])
        pending = {}
        for line in section.splitlines():
            if line.startswith("strata path window:"):
                if "verify" not in pending:
                    raise ValueError("missing verifier bounds")
                next(windows)["phases"] = pending
                pending = {}
                continue
            m = re.fullmatch(r"strata phase (\w+) (\d+) (\d+)", line)
            if not m:
                continue
            phase, begin, end = m.groups()
            begin, end = int(begin), int(end)
            if phase == "context":
                req.setdefault("context_phases", []).append(samples.window(begin,end))
                continue
            if phase in ("expert_pool", "expert_read", "block_submit", "block_fence"):
                pending.setdefault(phase, []).append(samples.window(begin,end))
                continue
            pending[phase] = samples.window(begin,end)
            if phase == "verify":
                pending["verify_first50"] = samples.window(begin,min(end,begin+50_000_000))
                if end-begin > 60_000_000:
                    pending["verify_interior"] = samples.window(begin+30_000_000,end-30_000_000)
        if next(windows, None) is not None or pending:
            raise ValueError("unmatched verification window or trailing phase")
        req["sample_period_ms"] = samples.period_ms
    return result


def make_fixture(capture, calibration_log, output):
    blocks = [line.split() for line in (capture/"trace.txt").read_text().splitlines() if line.startswith("block ")]
    times = re.findall(r"^strata path npu: block_ms=([\d.]+)", calibration_log, re.M)
    if not blocks or len(blocks) != len(times) or output.parent.resolve() != capture.resolve():
        raise ValueError("use the same scenario and write the fixture beside the recorded tensors")
    lines = []
    for (_, pos, inputs, _), ms in zip(blocks, times):
        expected = inputs.removesuffix("-embeddings.f32") + "-expected.f32"
        if not all((capture/name).stat().st_size == 8*2560*4 for name in (inputs, expected)):
            raise ValueError("invalid recorded block")
        lines.append(f"{pos} {ms} {inputs} {expected}\n")
    output.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("join")
    for arg in ("serve_result", "engine_log", "samples", "out"):
        collect.add_argument(arg, type=Path)
    fixture = sub.add_parser("fixture")
    for arg in ("capture", "engine_log", "out"):
        fixture.add_argument(arg, type=Path)
    args = parser.parse_args()
    log = args.engine_log.read_text(encoding="utf-8", errors="replace")
    if args.command == "fixture":
        make_fixture(args.capture, log, args.out)
    else:
        requests = json.loads(args.serve_result.read_text(encoding="utf-8"))
        merged = join(requests["results"] if isinstance(requests, dict) else requests, log, Samples(args.samples))
        args.out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
