import unittest

from puremp import Int, lattice, parallel_threads


class LatticeTests(unittest.TestCase):
    def test_reduction_and_shortest_vector(self):
        basis = [(3, 0), (3, 5), (0, 10)]
        for workers in {1, 0, min(4, parallel_threads())}:
            lll = lattice.lll_reduce_fp(iter(basis), threads=workers)
            bkz = lattice.bkz_reduce(basis, 2, threads=workers)
            for reduced in (lll, bkz):
                self.assertEqual(len(reduced), 2)
                (a, b), (c, d) = reduced
                self.assertEqual(abs(a * d - b * c), 15)
                self.assertEqual(a * a + b * b, 9)
            x, y = lattice.shortest_vector(basis, threads=workers)
            self.assertEqual((abs(x), y), (3, 0))

    def test_reuse_and_order(self):
        basis = [[Int(3), 0, 0], [0, "5", 0]]
        huge = 3 * 2**350
        targets = [(4, 8, -17), (-8, 1, 123), (huge + 1, 17, -2)] * 16
        expected = ((3, 10, 0), (-9, 0, 0), (huge, 15, 0)) * 16
        self.assertEqual(lattice.closest_vector(basis, targets[2], threads=0), expected[2])
        plan = lattice.CvpPlan(basis, threads=0)
        basis[0][0] = 17
        for workers in {1, 0, min(4, parallel_threads())}:
            self.assertEqual(plan.closest_vector(targets[0], threads=workers), expected[0])
            result = plan.closest_vectors(iter(targets), threads=workers)
            self.assertIsInstance(result[0][0], Int)
            self.assertEqual(result, expected)
        self.assertEqual(plan.closest_vectors([]), ())

    def test_membership_and_coordinates(self):
        def reconstruct(rows, coefficients):
            self.assertEqual(len(coefficients), len(rows))
            self.assertTrue(all(isinstance(x, Int) for x in coefficients))
            return tuple(sum(x * y for x, y in zip(column, coefficients)) for column in zip(*rows))

        # Two dependent generators are both needed to generate multiples of 3.
        basis = [(6, 0, 0), (9, 0, 0), (0, 5, 0), (0, 0, 0)]
        plan = lattice.CvpPlan(iter(basis))
        reduced = plan.reduced_basis()
        self.assertEqual(len(reduced), 2)
        self.assertTrue(all(isinstance(x, Int) for row in reduced for x in row))
        for t in [(3, -5, 0), (-3 * 2**350, 15, 0), (0, 0, 0)]:
            self.assertIs(lattice.lattice_contains(iter(basis), iter(t)), True)
            self.assertIs(plan.contains(iter(t)), True)
            self.assertEqual(reconstruct(basis, lattice.lattice_coordinates(basis, t)), t)
            self.assertEqual(reconstruct(reduced, plan.reduced_coordinates(t)), t)
        for t in [(4, -5, 0), (6, -5, 1)]:
            self.assertIs(lattice.lattice_contains(basis, t), False)
            self.assertIs(plan.contains(t), False)
            self.assertIsNone(lattice.lattice_coordinates(basis, t))
            self.assertIsNone(plan.reduced_coordinates(t))

    def test_babai(self):
        basis = [(3, 0), (0, 5)]
        plan = lattice.CvpPlan(basis)
        target = (3 * 2**350 + 1, -4)
        expected = (3 * 2**350, -5)
        self.assertEqual(lattice.babai_nearest_plane(iter(basis), iter(target)), expected)
        basis.clear()
        self.assertEqual(plan.babai_nearest_plane(target), expected)
        self.assertTrue(plan.contains(expected))

    def test_degenerate_lattice(self):
        for basis in ([], [(0, 0)]):
            self.assertIsNone(lattice.shortest_vector(basis))
            self.assertEqual(lattice.closest_vector(basis, [7, 9]), (0, 0))
            self.assertEqual(lattice.CvpPlan(basis).closest_vectors([(7, 9)]), ((0, 0),))
            self.assertEqual(lattice.lll_reduce_fp(basis), ())
            self.assertEqual(lattice.bkz_reduce(basis, 2), ())
            plan = lattice.CvpPlan(basis)
            self.assertEqual(plan.reduced_basis(), ())
            self.assertEqual(plan.reduced_coordinates([0, 0]), ())
            self.assertIsNone(plan.reduced_coordinates([0, 1]))
            self.assertEqual(lattice.lattice_coordinates(basis, [0, 0]), (0,) * len(basis))
            self.assertIsNone(lattice.lattice_coordinates(basis, [0, 1]))
            self.assertEqual(lattice.babai_nearest_plane(basis, [7, 9]), (0, 0))
            self.assertEqual(plan.babai_nearest_plane([7, 9]), (0, 0))
        self.assertEqual(lattice.CvpPlan([[]]).closest_vector([]), ())
        self.assertEqual(lattice.CvpPlan([[]]).reduced_coordinates([]), ())
        self.assertEqual(lattice.lattice_coordinates([[]], []), (0,))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            lattice.CvpPlan([[1], [2, 3]])
        basis = [(0, 0)]
        plan = lattice.CvpPlan(basis)
        with self.assertRaises(ValueError):
            lattice.closest_vector(basis, [1])
        with self.assertRaises(ValueError):
            plan.closest_vector([1])
        with self.assertRaises(ValueError):
            plan.closest_vectors([[1]])
        for query in (lattice.babai_nearest_plane, lattice.lattice_contains, lattice.lattice_coordinates):
            with self.assertRaises(ValueError):
                query(basis, [1])
        for query in (plan.babai_nearest_plane, plan.contains, plan.reduced_coordinates):
            with self.assertRaises(ValueError):
                query([1])
        with self.assertRaises(OverflowError):
            lattice.bkz_reduce(basis, -1)
        with self.assertRaises(OverflowError):
            plan.closest_vectors([], threads=-1)
        with self.assertRaises(TypeError):
            lattice.shortest_vector(["123"])
