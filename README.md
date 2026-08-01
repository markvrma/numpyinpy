# numpyinpy

A bare-bones NumPy in pure Python. Zero runtime dependencies — every array
op, broadcast rule, and matrix multiply is implemented from scratch against
the same design NumPy uses internally (flat buffer + shape + strides), then
benchmarked head-to-head against real NumPy.

This is the Python sibling of [rumpy](https://github.com/markvrma/rumpy) (the
same project in pure Rust). Same design, same operation set, same benchmark
methodology — different language, different lessons. Where they diverge is
called out below instead of glossed over.

## Why

What an ndarray actually *is* under the hood (flat buffer + shape + strides,
not just the API surface), and an honest look at how much of NumPy's speed
comes from being a thin wrapper over BLAS/C rather than from the algorithms
themselves.

## How to work on it

```sh
python3 -m unittest discover -s tests -v   # the spec — 33 tests
python3 bench.py                           # numpyinpy timings
pip install numpy && python3 bench.py      # + a real-NumPy comparison
```

No install step for the library itself — it's stdlib-only. `numpy` is only
ever imported by `bench.py`, and only for the comparison columns.

## Layout

| File | Contents |
|---|---|
| `numpyinpy/errors.py` | `ShapeError` hierarchy (`SizeMismatch`, `Incompatible`, `AxisOutOfBounds`) |
| `numpyinpy/array.py` | `Array`: constructors, index math, reshape/transpose |
| `numpyinpy/ops.py` | elementwise ops, broadcasting, reductions — and wires them onto `Array` |
| `numpyinpy/linalg.py` | `matmul_naive` → `matmul_ikj` |
| `tests/` | `unittest` spec, ported 1:1 from rumpy's Rust tests |
| `bench.py` | benchmark harness (numpyinpy vs. optional real NumPy) |

## Design decisions

| Decision | Why | Same as rumpy? |
|---|---|---|
| `float` only (== C double) | One numeric type, no generics friction | Yes (`f64` only) |
| C-order (row-major) only | One layout to reason about | Yes |
| `array.array('d', ...)` flat buffer, not a `list` | A real homogeneous flat buffer, same shape as `Vec<f64>` — not just "a list of floats" | Mirrors `Vec<f64>` |
| Copy-based `reshape`/`transpose` | No-copy views force non-contiguous handling into every op | Yes |
| Exceptions (`ShapeError` subclasses), not `Optional`/`Result` returns | Python's idiomatic fallibility mechanism already *is* what Rust needs `Result` for — there's no separate "operators panic" tier to add on top | Diverges: rumpy needs both `Result` *and* panicking operators; Python collapses that into one raise |
| Methods attached to `Array` from `ops.py`/`linalg.py` via monkeypatching | Mirrors Rust's multiple `impl Array` blocks split across files — the struct and its methods don't have to live in the same file in either language | Same structural idea, different mechanism |
| Strides count elements, not bytes | Simpler arithmetic, same concept | Yes |
| Zero deps, hand-rolled bench harness | Same methodology as rumpy's bench_numpy.py; nothing hidden | Yes |

## Benchmarks

Methodology: 2 warmups, median of N reps, wall-clock via `time.perf_counter`.
Machine: Apple Silicon, CPython 3.9. Sizes are smaller than rumpy's Rust
benchmark (1M elements / 128×128 matmul vs. rumpy's 10M / 512×512) — CPython's
per-element interpreter overhead makes rumpy's original sizes impractically
slow here, and shrinking them is the honest adjustment, not a rigged one.

| op | size | numpyinpy (ms) | NumPy (ms) | numpyinpy / NumPy |
|---|---|---|---|---|
| add | 10⁶ | 777.7 | 0.258 | ~3,000× slower |
| sum | 10⁶ | 7.1 | 0.113 | ~63× slower |
| matmul naive | 128² | 301.3 | 0.091 | ~3,300× slower |
| matmul ikj | 128² | 325.8 | 0.091 | ~3,600× slower |

Two honest results here, not one:

**NumPy wins by three-to-four orders of magnitude**, more lopsided than
rumpy's Rust-vs-BLAS gap (10–100×). rumpy loses to hand-tuned assembly;
numpyinpy loses to hand-tuned assembly *and* pays CPython's per-element
interpreter dispatch on top. `sum` is the smaller gap because it's the one
place this code leans on a builtin (`sum()` over an `array.array`) instead of
a hand-rolled loop — the moment you go back to indexing element-by-element
(`add`, `matmul`), the interpreter tax dominates everything else.

**The ikj loop reorder — rumpy's centerpiece result — doesn't reproduce
here, and sometimes runs slightly *slower* than naive.** In compiled code,
reordering the innermost loop to walk both operands contiguously is a real
cache-locality win. In CPython, `out[i] += a * b` on an `array.array` costs a
read + a type-checked write on every single inner-loop iteration, which is
more per-step overhead than accumulating into a plain Python float and
writing once at the end (what `matmul_naive` does). The memory-hierarchy
story rumpy tells is real — it just requires code fast enough that cache
misses are the bottleneck instead of interpreter overhead. That's the
actual lesson: *ikj is a compiled-code optimization, not a universal one.*

## What numpyinpy deliberately doesn't do

Fancy indexing, slicing views, dtypes beyond `float`, `keepdims`, linalg
beyond matmul, non-contiguous/strided views (every array here is always
freshly contiguous — see the reshape/transpose decision above). Same scope
cuts as rumpy, for the same reason: each is a real feature, not a shortcut,
and adding it isn't free.
