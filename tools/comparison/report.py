"""Summarize cross-library medians and enforce warmed allocation budgets."""
import csv
import math
from pathlib import Path
import sys


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def report(directory, budgets):
    times = {}
    for row in rows(directory / "timings.csv"):
        key = row["operation"], int(row["bits"])
        backend = row["backend"]
        median = float(row["median_ns"])
        if not math.isfinite(median) or median <= 0:
            raise ValueError(f"invalid median for {key}")
        if times.setdefault(key, {}).setdefault(backend, median) != median:
            raise ValueError(f"inconsistent medians for {key}")
    allocations = {}
    for row in rows(directory / "allocations.csv"):
        if row["backend"] != "puremp":
            continue
        key = row["operation"], int(row["bits"])
        if key in allocations:
            raise ValueError(f"duplicate allocation row for {key}")
        counts = [int(row[f]) for f in ("allocations", "reallocations", "requested_bytes")]
        if min(counts) < 0:
            raise ValueError(f"negative allocation count for {key}")
        allocations[key] = (counts[0] + counts[1], counts[2])
    limits = {(r["operation"], int(r["bits"])): (int(r["requests"]), int(r["bytes"]))
              for r in rows(budgets)}
    if not limits or allocations.keys() != limits.keys() or times.keys() != limits.keys():
        raise ValueError("timings, allocations and budgets must cover the same workloads")
    print("## Median nanoseconds per operation\n")
    print("| Operation | Bits | puremp | GMP / MPFR | Rug | num-bigint | Requests | Bytes |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    failures = []
    for key, backends in sorted(times.items()):
        op, bits = key
        names = ["puremp"]
        if op.startswith("int."):
            names += ["GMP", "Rug", "num-bigint"]
        elif op.startswith("float."):
            names += ["MPFR", "Rug"]
        cells = [f"{backends[b]:,.1f}" for b in names]
        cells.extend(["—"] * (4 - len(cells)))
        requests, size = allocations[key]
        print(f"| {op} | {bits} | {' | '.join(cells)} | {requests} | {size} |")
        if requests > limits[key][0] or size > limits[key][1]:
            failures.append(f"{op} at {bits} bits used {requests} requests and {size} bytes"
                            f" (limits {limits[key][0]} and {limits[key][1]})")
    print("\nAllocation columns count warmed Rust requests for puremp, including reallocations.")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(__file__).with_name("budgets.csv"))
