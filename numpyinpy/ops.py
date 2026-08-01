"""Elementwise ops, broadcasting, and reductions.

Read before touching this file:
- Broadcasting rules: https://numpy.org/doc/stable/user/basics.broadcasting.html
- What a ufunc is: https://numpy.org/doc/stable/reference/ufuncs.html
"""

import operator
from array import array as _flatbuf
from itertools import product as _product

from .array import Array, _prod, strides_for
from .errors import AxisOutOfBounds, Incompatible

# ------------------------------------------------------------------ broadcasting


def broadcast_shape(a, b):
    """The broadcast result shape of two shapes, per NumPy's rules: align
    shapes right-to-left; dimensions match if equal or either is 1; missing
    leading dimensions count as 1. Raises `Incompatible` otherwise.
    """
    n = max(len(a), len(b))
    pad_a, pad_b = n - len(a), n - len(b)
    out = [0] * n
    for i in range(n):
        da = a[i - pad_a] if i >= pad_a else 1
        db = b[i - pad_b] if i >= pad_b else 1
        if da == db or db == 1:
            out[i] = da
        elif da == 1:
            out[i] = db
        else:
            raise Incompatible(a, b)
    return tuple(out)


def broadcast_strides(shape, strides, out_shape):
    """Logical strides for viewing a `shape`-shaped array (with `strides`) as
    `out_shape`: prepend to align, and set the stride to **0** on every
    broadcast dimension. Stride 0 means "moving along this axis revisits the
    same element" - exactly how NumPy broadcasts without copying data.
    """
    pad = len(out_shape) - len(shape)
    out = [0] * len(out_shape)
    for i in range(len(out_shape)):
        si = i - pad
        out[i] = 0 if si < 0 or shape[si] == 1 else strides[si]
    return tuple(out)


def _broadcast_binary(a, b, op):
    out_shape = broadcast_shape(a.shape, b.shape)
    a_strides = broadcast_strides(a.shape, a.strides, out_shape)
    b_strides = broadcast_strides(b.shape, b.strides, out_shape)
    out = _flatbuf("d", [0.0]) * _prod(out_shape)

    coords = _product(*[range(d) for d in out_shape]) if out_shape else [()]
    for i, coord in enumerate(coords):
        a_off = sum(c * s for c, s in zip(coord, a_strides))
        b_off = sum(c * s for c, s in zip(coord, b_strides))
        out[i] = op(a._data[a_off], b._data[b_off])
    return Array(out, out_shape)


# ---------------------------------------------------------- elementwise + scalar


def add(a, b):
    """Elementwise addition, with broadcasting."""
    return _broadcast_binary(a, b, operator.add)


def sub(a, b):
    """Elementwise subtraction, with broadcasting."""
    return _broadcast_binary(a, b, operator.sub)


def mul(a, b):
    """Elementwise multiplication, with broadcasting."""
    return _broadcast_binary(a, b, operator.mul)


def div(a, b):
    """Elementwise division, with broadcasting.

    Division by zero follows IEEE 754 (inf/nan), same as NumPy: this
    delegates to Python float division, which already does that.
    """
    return _broadcast_binary(a, b, operator.truediv)


def add_scalar(a, s):
    """Add a scalar to every element."""
    return Array(_flatbuf("d", (x + s for x in a._data)), a.shape)


def mul_scalar(a, s):
    """Multiply every element by a scalar."""
    return Array(_flatbuf("d", (x * s for x in a._data)), a.shape)


def map_array(a, f):
    """Apply `f` to every element - the poor man's ufunc.
    `map_array(a, math.sqrt)` is numpyinpy's `np.sqrt(a)`.
    """
    return Array(_flatbuf("d", (f(x) for x in a._data)), a.shape)


# ------------------------------------------------------------------- reductions


def array_sum(a):
    """Sum of all elements. Empty array sums to 0.0, like NumPy."""
    return sum(a._data)


def array_mean(a):
    """Mean of all elements. Empty array -> NaN (NumPy warns and returns NaN)."""
    if len(a._data) == 0:
        return float("nan")
    return array_sum(a) / len(a._data)


def array_min(a):
    """Smallest element, `None` when empty."""
    return min(a._data) if len(a._data) else None


def array_max(a):
    """Largest element, `None` when empty."""
    return max(a._data) if len(a._data) else None


def _reduce_axis(a, axis, combine, seed):
    if not (0 <= axis < a.ndim):
        raise AxisOutOfBounds(axis=axis, ndim=a.ndim)

    out_shape = a.shape[:axis] + a.shape[axis + 1 :]
    out_strides = strides_for(out_shape)
    out = _flatbuf("d", [seed]) * _prod(out_shape)

    for coord in _product(*[range(d) for d in a.shape]):
        src_off = sum(c * s for c, s in zip(coord, a.strides))
        out_coord = coord[:axis] + coord[axis + 1 :]
        dst_off = sum(c * s for c, s in zip(out_coord, out_strides))
        out[dst_off] = combine(out[dst_off], a._data[src_off])
    return Array(out, out_shape), a.shape[axis]


def sum_axis(a, axis):
    """Sum along one axis; the result drops that axis (no keepdims - see
    README gaps). E.g. shape (2, 3) summed over axis 0 -> shape (3,).
    """
    out, _ = _reduce_axis(a, axis, operator.add, 0.0)
    return out


def mean_axis(a, axis):
    """Mean along one axis; same shape rule as `sum_axis`."""
    out, n = _reduce_axis(a, axis, operator.add, 0.0)
    return mul_scalar(out, 1.0 / n)


# --------------------------------------------------------------------- wiring
#
# rumpy implements these as `impl Array { ... }` blocks living in ops.rs -
# a different file from the `Array` struct itself in array.rs. Python has
# no split-impl-block equivalent, so this module attaches the same
# functions as methods on the class defined in array.py. Operator sugar
# (`a + b`) is the same functions again - unlike rumpy there's no separate
# "raises" tier to add, Python's exceptions already are that.

Array.add = add
Array.sub = sub
Array.mul = mul
Array.div = div
Array.add_scalar = add_scalar
Array.mul_scalar = mul_scalar
Array.map = map_array
Array.sum = array_sum
Array.mean = array_mean
Array.min = array_min
Array.max = array_max
Array.sum_axis = sum_axis
Array.mean_axis = mean_axis

Array.__add__ = add
Array.__sub__ = sub
Array.__mul__ = mul
Array.__truediv__ = div
