#!/usr/bin/env python3
"""Build one benchmark suite against two puremp revisions and compare paired runs."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "benchmarks.rs": (
        "Arithmetic", ["std", "rational", "float", "decimal", "poly", "matrix", "ball", "linalg", "stats"],
    ),
    "numerics_benchmarks.rs": (
        "Numerical", ["std", "fft", "series", "linalg", "sparse", "numerics", "stats"],
    ),
    "exact_matrix_benchmarks.rs": ("Exact matrix", ["std", "rational", "matrix"]),
    "attention_benchmarks.rs": ("Attention", ["std", "float", "matrix"]),
    "learning_benchmarks.rs": ("Machine learning", ["std", "float", "matrix"]),
    "lfunctions_benchmarks.rs": ("L-function", ["std", "lfunctions", "interval"]),
}


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def snapshot(revision, dest):
    if revision == ".":
        return ROOT, "worktree"
    sha = output("git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
    archive = subprocess.check_output(["git", "archive", "--format=tar", sha], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")
    return dest, sha


def build(revision, work, suite, features):
    source, sha = snapshot(revision, work / "source")
    runner = work / "runner"
    runner.mkdir(parents=True)
    (runner / "main.rs").write_bytes((ROOT / "tools" / suite).read_bytes())
    shared = "benchmark_measure.rs"
    (runner / shared).write_bytes((ROOT / "tools" / shared).read_bytes())
    (runner / "Cargo.toml").write_text(f"""
[package]
name = "arithmetic-timing"
version = "0.0.0"
edition = "2024"

[[bin]]
name = "timing"
path = "main.rs"

[dependencies.puremp]
path = {json.dumps(str(source))}
default-features = false
features = {json.dumps(features)}

[profile.release]
lto = "thin"
""")
    target = work / "target"
    subprocess.run(
        ["cargo", "build", "--offline", "--release", "--target-dir", target],
        cwd=runner, check=True,
    )
    return target / "release/timing", sha


def sample(binary):
    values = {}
    for line in output(binary).splitlines():
        name, value = line.split("\t")
        ns = float(value)
        if name in values or not math.isfinite(ns) or ns <= 0:
            raise ValueError(f"invalid sample {line!r}")
        values[name] = ns
    if not values:
        raise ValueError("empty benchmark output")
    return values


def compare(pairs):
    ratios = [b / a for a, b in pairs]
    ratio = statistics.median(ratios)
    mad = statistics.median(abs(x - ratio) for x in ratios)
    change = ratio - 1
    consistent = sum((x - 1) * change > 0 for x in ratios) >= math.ceil(0.8 * len(pairs))
    status = "unchanged"
    if consistent and abs(change) > max(0.15, 3 * mad):
        status = "regression" if change > 0 else "faster"
    return {
        "base_ns": statistics.median(a for a, _ in pairs),
        "head_ns": statistics.median(b for _, b in pairs),
        "change": change, "ratio_mad": mad, "status": status, "pairs_ns": pairs,
    }


def report(base, head, pairs, dest, suite, features):
    results = {name: compare(data) for name, data in pairs.items()}
    regressions = sum(r["status"] == "regression" for r in results.values())
    metadata = {
        "base": base, "head": head, "features": features, "suite": suite,
        "rustc": output("rustc", "-Vv"), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "rustflags": os.environ.get("RUSTFLAGS", ""),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        metadata["cpu"] = next((line.split(":", 1)[1].strip() for line in
            cpuinfo.read_text().splitlines() if line.startswith("model name")), "")
    summary = [
        f"## {SUITES[suite][0]} benchmarks", "",
        f"Compared `{base[:12]}` with `{head[:12]}` on the same runner. "
        f"Flagged **{regressions}** potential regressions.", "",
        "| Operation | Base ns | Current ns | Paired change | Result |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, r in results.items():
        summary.append(f"| {name} | {r['base_ns']:,.2f} | {r['head_ns']:,.2f} "
                       f"| {r['change']:+.1%} | {r['status']} |")
    summary += ["", "A flag requires a change above 15% and three median absolute "
                "deviations, in the same direction in at least 80% of pairs.", ""]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n")
    (dest / "summary.md").write_text("\n".join(summary))
    print("\n".join(summary))
    return regressions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--numerics", action="store_const", dest="suite", const="numerics_benchmarks.rs",
                       help="compare transforms, series, quadrature, regression and linear algebra")
    group.add_argument("--exact-matrix", action="store_const", dest="suite", const="exact_matrix_benchmarks.rs",
                       help="compare integer and rational products, ranks, solves and inverses")
    group.add_argument("--attention", action="store_const", dest="suite", const="attention_benchmarks.rs",
                       help="compare attention setup, repeated queries and compact causal windows")
    group.add_argument("--learning", action="store_const", dest="suite", const="learning_benchmarks.rs",
                       help="compare loss, normalization, attention and mixed-precision products")
    group.add_argument("--lfunctions", action="store_const", dest="suite", const="lfunctions_benchmarks.rs",
                       help="compare local factors, Hardy functions, zeros and explicit formulas")
    parser.set_defaults(suite="benchmarks.rs")
    parser.add_argument("--base", default="HEAD", help="baseline git revision")
    parser.add_argument("--head", default=".", help="candidate git revision or . for working tree")
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("target/benchmarks"))
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args()
    if args.pairs < 3:
        parser.error("--pairs must be at least 3")
    suite = args.suite
    features = SUITES[suite][1]
    with tempfile.TemporaryDirectory() as temp:
        a, base = build(args.base, Path(temp) / "before", suite, features)
        b, head = build(args.head, Path(temp) / "after", suite, features)
        # Warm both binaries, then alternate which revision runs first.
        names = sample(a).keys()
        if sample(b).keys() != names:
            raise ValueError("benchmark suites differ")
        pairs = {name: [] for name in names}
        for i in range(args.pairs):
            if i % 2:
                y, x = sample(b), sample(a)
            else:
                x, y = sample(a), sample(b)
            if x.keys() != names or y.keys() != names:
                raise ValueError("inconsistent benchmark output")
            for name in names:
                pairs[name].append((x[name], y[name]))
    regressions = report(base, head, pairs, args.output, suite, features)
    if regressions and os.environ.get("GITHUB_ACTIONS"):
        print(f"::warning::{regressions} potential performance regressions. See the job summary.")
    if regressions and args.fail_on_regression:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
