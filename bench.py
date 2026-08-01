#!/usr/bin/env python3
"""Zero-dependency benchmark runner for numpyinpy itself, plus an optional
side-by-side against real NumPy if it's importable.

Methodology mirrors rumpy's bench.rs / bench_numpy.py: 2 warmup runs,
median of N timed reps, CSV to stdout.

Sizes are smaller than rumpy's Rust benchmark (1M elements / 256x256
matmul vs rumpy's 10M / 512x512) - see README "Benchmarks" for why:
CPython's per-element interpreter overhead makes rumpy's original sizes
impractically slow here, and shrinking them is the honest adjustment
rather than a rigged one.

Run with: python3 bench.py
"""

import sys
import time

from numpyinpy import Array, matmul_ikj, matmul_naive

try:
    import numpy as np
except ImportError:
    np = None


def median_ms(f, reps):
    """Median wall time of `reps` runs of `f`, in milliseconds, after 2
    warmups. Median (not mean) so one scheduling hiccup can't skew it.
    """
    f()
    f()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    return times[len(times) // 2]


def main():
    print("op,size,impl,median_ms")

    # Elementwise + reduction: the fair fight vs NumPy (no BLAS involved).
    n = 1_000_000
    a = Array.arange(0.0, n, 1.0)
    b = Array.ones((n,))
    print(f"add,{n},numpyinpy,{median_ms(lambda: a.add(b), 10):.3f}")
    print(f"sum,{n},numpyinpy,{median_ms(lambda: a.sum(), 10):.3f}")

    if np is not None:
        na = np.arange(n, dtype=np.float64)
        nb = np.ones(n, dtype=np.float64)
        print(f"add,{n},numpy,{median_ms(lambda: na + nb, 10):.3f}")
        print(f"sum,{n},numpy,{median_ms(lambda: na.sum(), 10):.3f}")

    # Matmul: naive vs ikj is the story; NumPy (BLAS) is the reality check.
    m = 128
    x = Array.arange(0.0, m * m, 1.0).reshape((m, m)).mul_scalar(1e-6)
    y = x.reshape((m, m))  # copy, same values
    print(f"matmul_naive,{m}x{m},numpyinpy,{median_ms(lambda: matmul_naive(x, y), 3):.3f}")
    print(f"matmul_ikj,{m}x{m},numpyinpy,{median_ms(lambda: matmul_ikj(x, y), 3):.3f}")

    if np is not None:
        nx = (np.arange(m * m, dtype=np.float64) * 1e-6).reshape(m, m)
        ny = nx.copy()
        print(f"matmul,{m}x{m},numpy,{median_ms(lambda: nx @ ny, 5):.3f}")

    if np is None:
        print(
            "note: numpy not importable in this interpreter - ran numpyinpy-only. "
            "pip install numpy to get the comparison rows.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
