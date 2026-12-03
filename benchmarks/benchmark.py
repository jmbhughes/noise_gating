"""Benchmark the Python and Rust noise-gating backends.

Runs both backends on synthetic Poisson-noise image cubes, checks that the
outputs agree, and writes the timings to benchmarks/RESULTS.md and
benchmarks/results.json.

Usage (from the repository root, after `maturin develop --release`):

    python benchmarks/benchmark.py
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("TQDM_DISABLE", "1")  # keep the Python loop's progress bar out of the timings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noisegate  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = [(64, 64, 32), (128, 128, 48), (256, 256, 64)]
BETA_COUNT = 10000
GAMMA = 3.0
WIDTH = 12
REPEATS = 3


def make_cube(shape, seed=0):
    """Smooth moving blob plus Poisson shot noise, roughly like a noisy EUV sequence."""
    rng = np.random.default_rng(seed)
    x, y, t = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
    signal = 200 * np.exp(-((x - 0.3 * t) ** 2 + y ** 2) / 0.05) + 10
    return rng.poisson(signal).astype(np.float64)


def time_backend(data, backend, repeats):
    """Best-of-`repeats` wall time for each stage, plus the last outputs."""
    best = {"coordinates": np.inf, "beta": np.inf, "gate": np.inf}
    for _ in range(repeats):
        t0 = time.perf_counter()
        coords = noisegate.define_image_coordinates(data, width=WIDTH)
        t1 = time.perf_counter()
        np.random.seed(0)
        beta = noisegate.calculate_beta(data, coords, count=BETA_COUNT, width=WIDTH, backend=backend)
        t2 = time.perf_counter()
        gated = noisegate.noise_gate(data, coords, beta, gamma=GAMMA, width=WIDTH, backend=backend)
        t3 = time.perf_counter()
        for k, v in zip(best, (t1 - t0, t2 - t1, t3 - t2)):
            best[k] = min(best[k], v)
    best["total"] = sum(best.values())
    return best, len(coords), beta, gated


def run_rust_only(threads):
    """Re-run this script in a subprocess so RAYON_NUM_THREADS takes effect."""
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    out = subprocess.run([sys.executable, __file__, "--rust-only"], env=env,
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def rust_only_main():
    import noisegate_rs
    results = {"threads": noisegate_rs.num_threads(), "timings": {}}
    for shape in SHAPES:
        timings, _, _, _ = time_backend(make_cube(shape), "rust", REPEATS)
        results["timings"]["x".join(map(str, shape))] = timings
    print(json.dumps(results))


def environment():
    import noisegate_rs  # noqa: F401
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()
    return {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rustc": rustc,
        "build": "maturin develop --release (lto=fat, codegen-units=1)",
        "beta_count": BETA_COUNT,
        "gamma": GAMMA,
        "width": WIDTH,
        "repeats": f"best of {REPEATS}",
    }


def main():
    env = environment()
    print(json.dumps(env, indent=2))
    rust_1 = run_rust_only(1)
    rust_n = run_rust_only(os.cpu_count())

    rows = []
    for shape in SHAPES:
        key = "x".join(map(str, shape))
        data = make_cube(shape)
        print(f"{key}: python...", flush=True)
        py, ntiles, py_beta, py_gated = time_backend(data, "python", REPEATS)
        _, _, rs_beta, rs_gated = time_backend(data, "rust", 1)
        scale = np.abs(py_gated).max()
        row = {
            "shape": key,
            "tiles": ntiles,
            "python": py,
            "rust_1_thread": rust_1["timings"][key],
            f"rust_{rust_n['threads']}_threads": rust_n["timings"][key],
            "max_abs_diff_beta": float(np.abs(py_beta - rs_beta).max()),
            "max_abs_diff_gated": float(np.abs(py_gated - rs_gated).max()),
            "max_rel_diff_gated": float(np.abs(py_gated - rs_gated).max() / scale),
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"environment": env, "results": rows}, f, indent=2)
    write_markdown(env, rows, rust_n["threads"])


def write_markdown(env, rows, nthreads):
    rn = f"rust_{nthreads}_threads"
    lines = [
        "# Benchmark results: Python vs Rust backend",
        "",
        "Generated by `python benchmarks/benchmark.py`. Raw numbers are in `results.json`.",
        "",
        "## Setup",
        "",
    ]
    lines += [f"- **{k}**: {v}" for k, v in env.items()]
    lines += [
        "- **data**: synthetic cube, a moving Gaussian blob plus a constant background with Poisson noise (`make_cube`)",
        "- **timing**: wall-clock seconds for `define_image_coordinates` + `calculate_beta` + `noise_gate`, "
        "tqdm disabled. Rust thread counts set with `RAYON_NUM_THREADS`.",
        "",
        "## End-to-end time (seconds)",
        "",
        f"| cube (x, y, t) | tiles | Python | Rust, 1 thread | Rust, {nthreads} threads | speedup (1 thread) | speedup ({nthreads} threads) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        p, r1, rnn = r["python"]["total"], r["rust_1_thread"]["total"], r[rn]["total"]
        lines.append(f"| {r['shape']} | {r['tiles']:,} | {p:.3f} | {r1:.3f} | {rnn:.3f} | {p / r1:.1f}x | {p / rnn:.1f}x |")
    lines += [
        "",
        "## Per stage (seconds)",
        "",
        f"| cube | stage | Python | Rust, 1 thread | Rust, {nthreads} threads |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        for stage in ("beta", "gate"):
            lines.append(f"| {r['shape']} | {stage} | {r['python'][stage]:.3f} | "
                         f"{r['rust_1_thread'][stage]:.3f} | {r[rn][stage]:.3f} |")
    lines += [
        "",
        "## Agreement with the Python implementation",
        "",
        "Same random seed for the beta tile selection in both backends.",
        "",
        "| cube | max abs diff (beta) | max abs diff (gated) | max diff / max(gated) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['shape']} | {r['max_abs_diff_beta']:.2e} | {r['max_abs_diff_gated']:.2e} | "
                     f"{r['max_rel_diff_gated']:.2e} |")
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-only", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().rust_only:
        rust_only_main()
    else:
        main()
