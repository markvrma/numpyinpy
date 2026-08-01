"""numpyinpy - a bare-bones NumPy clone in pure Python, zero dependencies.

The pure-Python mirror of rumpy: same design (flat buffer + shape +
strides), same operation set, same benchmark methodology - see README.

Importing `ops` and `linalg` isn't just for their functions; `ops`
attaches `add`/`sum`/`sum_axis`/etc as methods onto `Array` (see its
"wiring" section), mirroring how rumpy splits `impl Array` across
array.rs and ops.rs.
"""

from .array import Array, strides_for
from .errors import AxisOutOfBounds, Incompatible, ShapeError, SizeMismatch
from .linalg import matmul_ikj, matmul_naive
from .ops import add, broadcast_shape, div, mul, sub

# broadcast_strides is intentionally not exported here: rumpy marks its
# equivalent `pub(crate)` (internal-only), unlike `broadcast_shape` which
# is genuinely public API on both sides.

__all__ = [
    "Array",
    "strides_for",
    "ShapeError",
    "SizeMismatch",
    "Incompatible",
    "AxisOutOfBounds",
    "matmul_naive",
    "matmul_ikj",
    "broadcast_shape",
    "add",
    "sub",
    "mul",
    "div",
]
