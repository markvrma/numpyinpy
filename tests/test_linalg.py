"""Spec tests for matmul_naive / matmul_ikj.

Mirrors rumpy's src/linalg.rs test module - same cases, same expected
values, including the deterministic LCG used to cross-check the two
implementations agree (no `random` dependency, same as rumpy avoids the
`rand` crate).
"""

import unittest

from numpyinpy import Array, Incompatible, matmul_ikj, matmul_naive

EPS = 1e-9


def arr(data, shape):
    return Array.from_list(data, shape)


class MatmulTests(unittest.TestCase):
    def test_matmul_known_product(self):
        # [[1, 2, 3],    [[7,  8],      [[ 58,  64],
        #  [4, 5, 6]]  x  [9, 10],   =   [139, 154]]
        #                 [11, 12]]
        a = arr([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        b = arr([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], (3, 2))
        for f in (matmul_naive, matmul_ikj):
            c = f(a, b)
            self.assertEqual(c.shape, (2, 2))
            self.assertAlmostEqual(c.get((0, 0)), 58.0, delta=EPS)
            self.assertAlmostEqual(c.get((0, 1)), 64.0, delta=EPS)
            self.assertAlmostEqual(c.get((1, 0)), 139.0, delta=EPS)
            self.assertAlmostEqual(c.get((1, 1)), 154.0, delta=EPS)

    def test_matmul_identity(self):
        a = arr([1.0, 2.0, 3.0, 4.0], (2, 2))
        i2 = Array.zeros((2, 2))
        i2[0, 0] = 1.0
        i2[1, 1] = 1.0
        self.assertEqual(matmul_naive(a, i2), a)
        self.assertEqual(matmul_ikj(i2, a), a)

    def test_matmul_shape_mismatch(self):
        a = Array.zeros((2, 3))
        b = Array.zeros((4, 2))  # inner dims 3 vs 4
        with self.assertRaises(Incompatible):
            matmul_naive(a, b)
        v = Array.zeros((3,))  # not 2-d
        with self.assertRaises(Incompatible):
            matmul_naive(a, v)

    def test_naive_and_ikj_agree(self):
        # Deterministic pseudo-random 16x16 (tiny LCG - no `random` dependency).
        state = 42

        def next_val():
            nonlocal state
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            return (state >> 33) / (1 << 31) - 0.5

        data_a = [next_val() for _ in range(256)]
        data_b = [next_val() for _ in range(256)]
        a = arr(data_a, (16, 16))
        b = arr(data_b, (16, 16))
        c1 = matmul_naive(a, b)
        c2 = matmul_ikj(a, b)
        for i in range(16):
            for j in range(16):
                self.assertAlmostEqual(c1.get((i, j)), c2.get((i, j)), delta=EPS)


if __name__ == "__main__":
    unittest.main()
