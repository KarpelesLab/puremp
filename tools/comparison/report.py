"""Summarize cross-library medians and enforce warmed allocation budgets."""
import csv
import math
from pathlib import Path
import sys


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def reuse_report(times, allocations, noisy):
    pairs = []
    for operation, bits in sorted(times):
        if operation.endswith("_reused"):
            ordinary = operation.removesuffix("_reused"), bits
            if ordinary not in times:
                raise ValueError(f"no ordinary operation for {operation} at {bits} bits")
            pairs.append((ordinary, (operation, bits)))
    if not pairs:
        return
    print("\n## Reusing puremp workspaces\n")
    print("Speedup is ordinary time divided by reused time. Values above one favor reuse.")
    print("Savings subtract the warmed workspace cost from the ordinary operation.\n")
    print("| Operation | Bits | Ordinary (ns) | Reused (ns) | Speedup | Requests saved | Bytes saved |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for ordinary, reused in pairs:
        operation, bits = ordinary
        before, after = times[ordinary]["puremp"], times[reused]["puremp"]
        requests, size, _ = allocations[ordinary]
        warm_requests, warm_size, _ = allocations[reused]
        warning = " ⚠" if any((key, "puremp") in noisy for key in (ordinary, reused)) else ""
        print(f"| {operation} | {bits} | {before:,.1f} | {after:,.1f} | {before/after:.2f}×{warning}"
              f" | {requests-warm_requests:,} | {size-warm_size:,} |")


def report(directory, budgets):
    times = {}
    noisy = set()
    for row in rows(directory / "timings.csv"):
        key = row["operation"], int(row["bits"])
        backend = row["backend"]
        median = float(row["median_ns"])
        if not math.isfinite(median) or median <= 0:
            raise ValueError(f"invalid median for {key}")
        mad = float(row["mad_ns"])
        if not math.isfinite(mad) or mad < 0:
            raise ValueError(f"invalid MAD for {key}")
        if mad > 0.05 * median:
            noisy.add((key, backend))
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
        peak = int(row["peak_live_bytes"])
        if not 0 <= peak <= counts[2]:
            raise ValueError(f"invalid peak allocation for {key}")
        allocations[key] = (counts[0] + counts[1], counts[2], peak)
    limits = {(r["operation"], int(r["bits"])): (int(r["requests"]), int(r["bytes"]))
              for r in rows(budgets)}
    if not limits or allocations.keys() != limits.keys() or times.keys() != limits.keys():
        raise ValueError("timings, allocations and budgets must cover the same workloads")
    print("## Timing and heap use per operation\n")
    print("Times are median nanoseconds. The ratio divides puremp time by GMP or MPFR time.\n")
    print("| Operation | Bits | puremp | GMP / MPFR | Rug | num-bigint | Ratio | Requests | Total bytes | Peak bytes |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    failures = []
    for key, backends in sorted(times.items()):
        op, bits = key
        names = ["puremp"]
        if op.startswith("int."):
            names += ["GMP", "Rug", "num-bigint"]
        elif op.startswith("float.") and not op.endswith("_reused"):
            names += ["MPFR", "Rug"]
        cells = [f"{backends[b]:,.1f}" for b in names]
        cells.extend(["—"] * (4 - len(cells)))
        requests, size, peak = allocations[key]
        ratio = f"{backends['puremp']/backends[names[1]]:.2f}×" if len(names) > 1 else "—"
        if any((key, b) in noisy for b in names[:2]):
            ratio += " ⚠"
        print(f"| {op} | {bits} | {' | '.join(cells)} | {ratio} | {requests:,} | {size:,} | {peak:,} |")
        if requests > limits[key][0] or size > limits[key][1]:
            failures.append(f"{op} at {bits} bits used {requests} requests and {size} bytes"
                            f" (limits {limits[key][0]} and {limits[key][1]})")
    print("\nAllocation columns count warmed Rust requests for puremp, including reallocations.")
    print("Peak bytes measure the largest increase in live Rust heap storage during one call.")
    print("⚠ indicates a median absolute deviation over 5% for either time in a ratio.")
    reuse_report(times, allocations, noisy)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(__file__).with_name("budgets.csv"))
