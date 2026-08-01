"""Spec tests for elementwise ops, broadcasting, and reductions.

Mirrors rumpy's src/ops.rs test module - same cases, same expected values.
"""

import math
import unittest

from numpyinpy import Array, AxisOutOfBounds, Incompatible, broadcast_shape

EPS = 1e-12


def arr(data, shape):
    return Array.from_list(data, shape)


class ElementwiseTests(unittest.TestCase):
    def test_add_equal_shapes(self):
        a = arr([1.0, 2.0, 3.0, 4.0], (2, 2))
        b = arr([10.0, 20.0, 30.0, 40.0], (2, 2))
        c = a.add(b)
        self.assertEqual(c.get((0, 0)), 11.0)
        self.assertEqual(c.get((1, 1)), 44.0)

    def test_sub_mul_div_equal_shapes(self):
        a = arr([8.0, 6.0], (2,))
        b = arr([2.0, 3.0], (2,))
        self.assertEqual(a.sub(b).get((0,)), 6.0)
        self.assertEqual(a.mul(b).get((1,)), 18.0)
        self.assertEqual(a.div(b).get((1,)), 2.0)

    def test_operator_sugar(self):
        a = arr([1.0, 2.0], (2,))
        b = arr([3.0, 4.0], (2,))
        c = a + b
        self.assertEqual(c.get((1,)), 6.0)
        d = c * a
        self.assertEqual(d.get((1,)), 12.0)

    def test_scalar_ops(self):
        a = arr([1.0, 2.0, 3.0], (3,))
        self.assertEqual(a.add_scalar(10.0).get((2,)), 13.0)
        self.assertEqual(a.mul_scalar(-2.0).get((0,)), -2.0)

    def test_map_applies_everywhere(self):
        a = arr([1.0, 4.0, 9.0], (3,))
        r = a.map(math.sqrt)
        self.assertAlmostEqual(r.get((2,)), 3.0, delta=EPS)

    def test_mismatched_shapes_error_without_broadcast(self):
        # (2,3) vs (4,) is incompatible even under full broadcasting.
        a = Array.zeros((2, 3))
        b = Array.zeros((4,))
        with self.assertRaises(Incompatible):
            a.add(b)


class BroadcastTests(unittest.TestCase):
    def test_broadcast_shape_rules(self):
        self.assertEqual(broadcast_shape((3, 1), (1, 4)), (3, 4))
        self.assertEqual(broadcast_shape((2, 3), (3,)), (2, 3))
        self.assertEqual(broadcast_shape((5,), (5,)), (5,))
        self.assertEqual(broadcast_shape((2, 1, 4), (3, 1)), (2, 3, 4))
        with self.assertRaises(Incompatible):
            broadcast_shape((2, 3), (4,))

    def test_broadcast_add_column_times_row(self):
        # [[0], [10], [20]] + [[1, 2, 3, 4]] -> 3x4, NumPy's canonical example.
        col = arr([0.0, 10.0, 20.0], (3, 1))
        row = arr([1.0, 2.0, 3.0, 4.0], (1, 4))
        c = col.add(row)
        self.assertEqual(c.shape, (3, 4))
        self.assertEqual(c.get((0, 0)), 1.0)
        self.assertEqual(c.get((1, 2)), 13.0)
        self.assertEqual(c.get((2, 3)), 24.0)

    def test_broadcast_add_missing_leading_dim(self):
        # (2,3) + (3,): the 1-d row is added to every row of the matrix.
        m = arr([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        v = arr([10.0, 20.0, 30.0], (3,))
        c = m.add(v)
        self.assertEqual(c.get((0, 0)), 11.0)
        self.assertEqual(c.get((1, 2)), 36.0)


class ReductionTests(unittest.TestCase):
    def test_full_reductions(self):
        a = arr([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        self.assertAlmostEqual(a.sum(), 21.0, delta=EPS)
        self.assertAlmostEqual(a.mean(), 3.5, delta=EPS)
        self.assertEqual(a.min(), 1.0)
        self.assertEqual(a.max(), 6.0)

    def test_empty_reductions(self):
        a = Array.zeros((0,))
        self.assertEqual(a.sum(), 0.0)
        self.assertTrue(math.isnan(a.mean()))
        self.assertIsNone(a.min())
        self.assertIsNone(a.max())

    def test_sum_axis_2d(self):
        a = arr([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        s0 = a.sum_axis(0)  # column sums
        self.assertEqual(s0.shape, (3,))
        self.assertAlmostEqual(s0.get((0,)), 5.0, delta=EPS)
        self.assertAlmostEqual(s0.get((2,)), 9.0, delta=EPS)
        s1 = a.sum_axis(1)  # row sums
        self.assertEqual(s1.shape, (2,))
        self.assertAlmostEqual(s1.get((0,)), 6.0, delta=EPS)
        self.assertAlmostEqual(s1.get((1,)), 15.0, delta=EPS)

    def test_sum_axis_3d_middle_axis(self):
        # shape (2,3,2), values 1..12 in C-order; summing axis 1 collapses
        # the middle: out[i][k] = sum over j of a[i][j][k].
        a = arr(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            (2, 3, 2),
        )
        s = a.sum_axis(1)
        self.assertEqual(s.shape, (2, 2))
        self.assertAlmostEqual(s.get((0, 0)), 9.0, delta=EPS)  # 1+3+5
        self.assertAlmostEqual(s.get((0, 1)), 12.0, delta=EPS)  # 2+4+6
        self.assertAlmostEqual(s.get((1, 0)), 27.0, delta=EPS)  # 7+9+11
        self.assertAlmostEqual(s.get((1, 1)), 30.0, delta=EPS)  # 8+10+12

    def test_mean_axis_2d(self):
        a = arr([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        m = a.mean_axis(0)
        self.assertAlmostEqual(m.get((1,)), 3.5, delta=EPS)  # (2+5)/2

    def test_axis_out_of_bounds(self):
        a = Array.zeros((2, 3))
        with self.assertRaises(AxisOutOfBounds) as ctx:
            a.sum_axis(2)
        self.assertEqual(ctx.exception.axis, 2)
        self.assertEqual(ctx.exception.ndim, 2)


if __name__ == "__main__":
    unittest.main()
