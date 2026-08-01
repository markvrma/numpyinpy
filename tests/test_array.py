"""Spec tests for Array construction, indexing, reshape/transpose.

Mirrors rumpy's src/array.rs test module - same cases, same expected
values, ported 1:1 where Python's semantics allow.
"""

import unittest

from numpyinpy import Array, SizeMismatch, strides_for

EPS = 1e-12


class StridesTests(unittest.TestCase):
    def test_strides_row_major(self):
        self.assertEqual(strides_for((2, 3, 4)), (12, 4, 1))
        self.assertEqual(strides_for((5,)), (1,))
        self.assertEqual(strides_for((4, 7)), (7, 1))


class ConstructorTests(unittest.TestCase):
    def test_zeros_shape_and_values(self):
        a = Array.zeros((2, 3))
        self.assertEqual(a.shape, (2, 3))
        self.assertEqual(len(a), 6)
        self.assertEqual(a.get((1, 2)), 0.0)

    def test_ones_values(self):
        a = Array.ones((3,))
        self.assertEqual(a.get((0,)), 1.0)
        self.assertEqual(a.get((2,)), 1.0)

    def test_arange_integer_step_is_exact(self):
        a = Array.arange(0.0, 5.0, 1.0)
        self.assertEqual(a.shape, (5,))
        for i in range(5):
            self.assertEqual(a.get((i,)), float(i))

    def test_arange_float_step_close_enough(self):
        a = Array.arange(0.0, 1.0, 0.25)
        self.assertEqual(len(a), 4)
        self.assertAlmostEqual(a.get((3,)), 0.75, delta=EPS)

    def test_from_list_ok(self):
        a = Array.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        self.assertEqual(a.shape, (2, 3))
        # C-order: row 0 is [1, 2, 3], row 1 is [4, 5, 6]
        self.assertEqual(a.get((0, 2)), 3.0)
        self.assertEqual(a.get((1, 0)), 4.0)

    def test_from_list_size_mismatch(self):
        with self.assertRaises(SizeMismatch) as ctx:
            Array.from_list([1.0, 2.0, 3.0], (2, 2))
        self.assertEqual(ctx.exception.expected, 4)
        self.assertEqual(ctx.exception.got, 3)


class IndexingTests(unittest.TestCase):
    def test_get_out_of_bounds_and_wrong_ndim(self):
        a = Array.zeros((2, 3))
        self.assertIsNone(a.get((2, 0)))  # row out of range
        self.assertIsNone(a.get((0, 3)))  # col out of range
        self.assertIsNone(a.get((0,)))  # wrong ndim

    def test_getitem_raises_out_of_bounds(self):
        a = Array.zeros((2, 3))
        with self.assertRaises(IndexError):
            a[2, 0]

    def test_setitem_writes_through(self):
        a = Array.zeros((2, 2))
        a[1, 1] = 7.5
        self.assertEqual(a.get((1, 1)), 7.5)
        self.assertEqual(a.get((0, 0)), 0.0)


class ShapeChangeTests(unittest.TestCase):
    def test_reshape_preserves_c_order(self):
        a = Array.arange(1.0, 7.0, 1.0)  # [1, 2, 3, 4, 5, 6]
        b = a.reshape((2, 3))
        self.assertEqual(b.get((0, 0)), 1.0)
        self.assertEqual(b.get((1, 2)), 6.0)
        c = b.reshape((3, 2))
        self.assertEqual(c.get((2, 1)), 6.0)

    def test_reshape_size_mismatch(self):
        a = Array.zeros((2, 3))
        with self.assertRaises(SizeMismatch) as ctx:
            a.reshape((4, 2))
        self.assertEqual(ctx.exception.expected, 8)
        self.assertEqual(ctx.exception.got, 6)

    def test_transpose_2d(self):
        a = Array.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        t = a.transpose()
        self.assertEqual(t.shape, (3, 2))
        for i in range(2):
            for j in range(3):
                self.assertEqual(t.get((j, i)), a.get((i, j)))

    def test_transpose_twice_is_identity(self):
        a = Array.from_list([1.0, 2.0, 3.0, 4.0], (2, 2))
        self.assertEqual(a.transpose().transpose(), a)


if __name__ == "__main__":
    unittest.main()
