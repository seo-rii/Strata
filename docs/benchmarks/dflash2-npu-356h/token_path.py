"""Join one serve_test.py result with the engine's optional decode trace.

    python token_path.py result.json engine.log --out joined.json

Writes one object per request. Timers in totals are sums, in milliseconds.
read_* and file_work_ms count worker time, which can overlap across threads.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


DECODE = re.compile(r"^strata path begin\n(.*?)^strata path end: decode_ms=([\d.]+)", re.M | re.S)
DISPATCH = re.compile(
    r"timing: (\d+) windows, avg T [\d.]+, [\d.]+ tokens/window, [\d.]+ ms/window = "
    r".*?verify [\d.]+ \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) "
    r"\[plan [\d.]+ actq [\d.]+ jobs ([\d.]+) CPU ([\d.]+)\].*?draft ([\d.]+) \+"
)
DISPATCH_FIELDS = ("gpu_reach_wait_ms", "dispatch_ms", "jobs_ms", "cpu_experts_ms", "draft_stage_ms")
ROUTING = re.compile(
    r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)"
    r"(?:; (\d+) more read by the GPU over PCIe or from another GPU \([\d.]+% of all (\d+) routed\))?"
)


def parse_decode(section):
    totals = Counter()
    reads = Counter()
    windows = []
    for line in section.splitlines():
        if not line.startswith("strata path "):
            continue
        kind, details = line[len("strata path "):].split(": ", 1)
        fields = {name: float(value) if "." in value else int(value)
                  for name, value in re.findall(r"(\w+)=(-?[\d.]+)", details)}
        if kind == "read":
            reads.update(fields)
            reads["batches"] += 1
            continue
        if kind == "window":
            windows.append({**fields, "read": dict(reads)})
            totals.update({"read_" + name: value for name, value in reads.items()})
            reads.clear()
        if kind == "copy":
            kind += "_" + details.split()[0]
        if kind == "draft":
            totals["draft_calls"] += 1
        totals.update({kind + "_" + name: value for name, value in fields.items()})
    if reads:
        raise ValueError("read events remain after the final window")
    return windows, totals


def join_trace(requests, log):
    sections = list(DECODE.finditer(log))
    if not sections:
        if "strata path begin" in log:
            raise ValueError("incomplete decode trace")
        return requests
    if len(sections) != len(requests):
        raise ValueError("trace request count differs from serve result")
    joined = []
    for index, (request, match) in enumerate(zip(requests, sections)):
        section, elapsed = match.groups()
        next_request = sections[index + 1].start() if index + 1 < len(sections) else len(log)
        summary = DISPATCH.search(log, match.end(), next_request)
        routing = ROUTING.search(log, match.end(), next_request)
        windows, totals = parse_decode(section)
        if sum(w["emit"] for w in windows) != request["produced"] or abs(float(elapsed) - request["decode_ms"]) > 1:
            raise ValueError(f"trace disagrees with DONE for {request['name']}")
        if summary:
            count, *averages = summary.groups()
            if int(count) != len(windows):
                raise ValueError(f"dispatch window count differs for {request['name']}")
            # STRATA_DECODE_TIMING prints per-window averages rounded to 0.01 ms.
            totals.update({name: len(windows) * float(value) for name, value in zip(DISPATCH_FIELDS, averages)})
        if routing:
            hits, lookups, pcie, routed = routing.groups()
            totals.update(vram_hits=int(hits), target_lookups=int(lookups),
                          pcie_entries=int(pcie or 0), routed_entries=int(routed or lookups))
        joined.append({**request, "path": {"decode_ms": float(elapsed), "windows": windows, "totals": dict(totals)}})
    return joined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serve_result", type=Path)
    parser.add_argument("engine_log", type=Path)
    parser.add_argument("--out", type=Path, help="write UTF-8 JSON here (default: stdout)")
    args = parser.parse_args()
    result = json.loads(args.serve_result.read_text(encoding="utf-8"))
    requests = result["results"] if isinstance(result, dict) else result
    log = args.engine_log.read_text(encoding="utf-8", errors="replace")
    output = json.dumps(join_trace(requests, log), indent=2)
    if args.out is None:
        print(output)
    else:
        args.out.write_text(output + "\n", encoding="utf-8")
