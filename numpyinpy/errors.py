"""Exceptions for shape-level failures.

Mirrors rumpy's `ShapeError` enum. Rust needed an explicit `Result<_,
ShapeError>` type to force fallibility; Python's exceptions already are
that mechanism, so there's no separate "panicking operator" tier here -
`Array.add` and `a + b` raise the same way.
"""


class ShapeError(Exception):
    """Base class for every shape-level failure this library raises."""


class SizeMismatch(ShapeError):
    """Total element count doesn't match (e.g. reshape 2x3 into 4x2)."""

    def __init__(self, expected: int, got: int):
        self.expected = expected
        self.got = got
        super().__init__(f"size mismatch: expected {expected} elements, got {got}")


class Incompatible(ShapeError):
    """Two shapes can't be combined (elementwise / broadcast / matmul)."""

    def __init__(self, a, b):
        self.a = tuple(a)
        self.b = tuple(b)
        super().__init__(f"incompatible shapes: {self.a} vs {self.b}")


class AxisOutOfBounds(ShapeError):
    """Axis argument >= number of dimensions."""

    def __init__(self, axis: int, ndim: int):
        self.axis = axis
        self.ndim = ndim
        super().__init__(f"axis {axis} out of bounds for {ndim}-d array")
