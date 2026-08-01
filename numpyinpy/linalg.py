"""Matrix multiplication: the efficiency showcase.

Two implementations with identical results and (in compiled code) wildly
different speed. `bench.py` measures both - see README "Benchmarks" for
why the story is less dramatic here than in rumpy's Rust version.

Read before touching this file:
- Why loop order matters (cache lines, row-major traversal): search
  "cache-friendly matrix multiplication loop order ikj" - any of the
  standard writeups will do.
- What NumPy actually does: dispatches to BLAS (OpenBLAS/Accelerate).
  Losing to BLAS by 10-100x+ is the *expected* result for both matmul
  functions here; beating your own naive version via loop order is the
  actual story either way.
"""

from array import array as _flatbuf

from .array import Array
from .errors import Incompatible


def _check_2d_matmul_shapes(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise Incompatible(a.shape, b.shape)
    return a.shape[0], a.shape[1], b.shape[1]  # m, k, n


def matmul_naive(a, b):
    """2-d matrix product, (m, k) x (k, n) -> (m, n), textbook i-j-k loops.

    The innermost loop walks `b` down a *column* - in C-order memory
    that's a stride of `n` elements per step, so in compiled code nearly
    every access misses cache. (In CPython the per-element interpreter
    overhead dwarfs that effect - see README.)

    Raises `Incompatible` unless both are 2-d with matching inner dimension.
    """
    m, k, n = _check_2d_matmul_shapes(a, b)
    ad, bd = a._data, b._data
    out = _flatbuf("d", [0.0]) * (m * n)
    for i in range(m):
        ai = i * k
        oi = i * n
        for j in range(n):
            acc = 0.0
            for p in range(k):
                acc += ad[ai + p] * bd[p * n + j]
            out[oi + j] = acc
    return Array(out, (m, n))


def matmul_ikj(a, b):
    """Same product, i-k-j loop order: the innermost loop walks `b` and the
    output along *rows* - contiguous memory, cache-friendly in compiled
    code. Same O(m*k*n) arithmetic as `matmul_naive`.
    """
    m, k, n = _check_2d_matmul_shapes(a, b)
    ad, bd = a._data, b._data
    out = _flatbuf("d", [0.0]) * (m * n)
    for i in range(m):
        ai = i * k
        oi = i * n
        for p in range(k):
            a_val = ad[ai + p]
            bi = p * n
            for j in range(n):
                out[oi + j] += a_val * bd[bi + j]
    return Array(out, (m, n))
