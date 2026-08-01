"""The core n-dimensional array: one flat buffer + shape + strides.

Read before touching this file:
- NumPy internals (memory layout, why strides exist):
  https://numpy.org/doc/stable/dev/internals.html
- ndarray docs (shape/strides/order):
  https://numpy.org/doc/stable/reference/arrays.ndarray.html

Conventions (see README "Design decisions"):
- Python `float` only (== C double, same as Rust's `f64`).
- C-order (row-major) only.
- Strides count *elements*, not bytes (NumPy counts bytes - same idea,
  simpler arithmetic, and it's what rumpy does too).
- 0-d arrays only ever appear as the result of a full-axis reduction on
  a 1-d array; they are never a first-class construction target.
"""

import math
from array import array as _flatbuf
from itertools import product as _product

from .errors import SizeMismatch


def _prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def strides_for(shape):
    """C-order strides for a shape: how many *elements* one step along each
    axis skips in the flat buffer. E.g. shape (2, 3, 4) -> (12, 4, 1).

    This one function is the heart of the whole library - get it right and
    indexing, transpose and broadcasting all fall out of it.
    """
    strides = [0] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


class Array:
    """N-dimensional array of `float` owning a flat, contiguous, C-order buffer.

    Invariant every constructor must uphold: ``len(data) == prod(shape)``
    and ``strides == strides_for(shape)`` (this library never builds
    non-contiguous views - see README "what numpyinpy deliberately
    doesn't do").
    """

    __slots__ = ("_data", "_shape", "_strides")

    def __init__(self, data, shape):
        self._data = data
        self._shape = tuple(shape)
        self._strides = strides_for(self._shape)

    # ---------------------------------------------------------------- constructors

    @classmethod
    def zeros(cls, shape):
        """Array of the given shape, all elements 0.0."""
        return cls(_flatbuf("d", [0.0]) * _prod(shape), shape)

    @classmethod
    def ones(cls, shape):
        """Array of the given shape, all elements 1.0."""
        return cls(_flatbuf("d", [1.0]) * _prod(shape), shape)

    @classmethod
    def arange(cls, start, stop, step):
        """1-d array: start, start+step, ... up to but excluding stop.

        Mirrors `numpy.arange`. Exact for integer-valued steps; float
        steps accumulate rounding just like NumPy's (and rumpy's).
        """
        n = max(0, math.ceil((stop - start) / step))
        data = _flatbuf("d", (start + i * step for i in range(n)))
        return cls(data, (n,))

    @classmethod
    def from_list(cls, data, shape):
        """Take ownership of a flat sequence and give it a shape.

        Raises `SizeMismatch` if the element counts disagree.
        """
        data = _flatbuf("d", data)
        expected = _prod(shape)
        if len(data) != expected:
            raise SizeMismatch(expected=expected, got=len(data))
        return cls(data, shape)

    # -------------------------------------------------------------------- basics

    @property
    def shape(self):
        return self._shape

    @property
    def strides(self):
        return self._strides

    @property
    def ndim(self):
        return len(self._shape)

    def __len__(self):
        return len(self._data)

    def tolist(self):
        return list(self._data)

    def offset(self, index):
        """Flat-buffer offset of a multi-index, using strides:
        offset = sum(index[i] * strides[i]).
        `None` if len(index) != ndim or any coordinate is out of bounds.
        """
        if len(index) != len(self._shape):
            return None
        off = 0
        for i, ix in zip(index, self._shape):
            if not (0 <= i < ix):
                return None
        for c, s in zip(index, self._strides):
            off += c * s
        return off

    def get(self, index):
        """Element at a multi-index, `None` when out of bounds - the
        fallible access path (mirrors rumpy's `get`, which exists because
        Rust's `Index` trait can't be fallible; Python's `__getitem__`
        *can* raise, so this is here mostly for symmetry with rumpy and
        for callers who'd rather check than catch).
        """
        off = self.offset(index)
        return None if off is None else self._data[off]

    def __getitem__(self, index):
        if isinstance(index, int):
            index = (index,)
        off = self.offset(tuple(index))
        if off is None:
            raise IndexError(f"index {index} out of bounds for shape {self._shape}")
        return self._data[off]

    def __setitem__(self, index, value):
        if isinstance(index, int):
            index = (index,)
        off = self.offset(tuple(index))
        if off is None:
            raise IndexError(f"index {index} out of bounds for shape {self._shape}")
        self._data[off] = float(value)

    def __eq__(self, other):
        if not isinstance(other, Array):
            return NotImplemented
        return self._shape == other._shape and self._data == other._data

    def __repr__(self):
        return f"Array(shape={self._shape}, data={self.tolist()!r})"

    # ------------------------------------------------------------- shape changes

    def reshape(self, new_shape):
        """Same data, new shape. Raises `SizeMismatch` when counts differ.

        Copy-based (clones the buffer): NumPy reshapes contiguous arrays
        without copying - no-copy views are the named stretch goal (see
        README), and they'd force every op after this to handle
        non-contiguous layouts.
        """
        new_shape = tuple(new_shape)
        expected = _prod(new_shape)
        if len(self._data) != expected:
            raise SizeMismatch(expected=expected, got=len(self._data))
        return Array(_flatbuf("d", self._data), new_shape)

    def transpose(self):
        """Reverse the axes (2-d: rows become columns). Copy-based: builds
        a fresh C-order buffer in transposed order. NumPy instead just
        swaps shape and strides - zero copy - which is a good README
        design-note contrast.
        """
        new_shape = tuple(reversed(self._shape))
        out = _flatbuf("d", [0.0]) * _prod(new_shape)
        new_strides = strides_for(new_shape)
        for coord in _product(*[range(d) for d in self._shape]):
            src_off = sum(c * s for c, s in zip(coord, self._strides))
            dst_coord = tuple(reversed(coord))
            dst_off = sum(c * s for c, s in zip(dst_coord, new_strides))
            out[dst_off] = self._data[src_off]
        return Array(out, new_shape)
