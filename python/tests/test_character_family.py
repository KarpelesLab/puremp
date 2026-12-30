"""Exact character family sums and moments."""

import pickle
import unittest
from unittest.mock import patch

from puremp import CharacterFamily as Family, DirichletSeries as Series, Int


class CharacterFamilyTests(unittest.TestCase):
    def test_selectors(self):
        all_five = Family.all(5)
        self.assertIsNone(all_five.conductor)
        self.assertEqual(all_five.modulus, 5)
        self.assertEqual(all_five.count, 4)
        self.assertEqual(all_five.counts_by_parity(), (2, 2))
        self.assertEqual(len(Family.primitive(2)), 0)
        self.assertEqual(Family.primitive(5), Family.of_conductor(5, 5))
        family = Family.of_conductor(15, 5)
        self.assertEqual(family.modulus, 15)
        self.assertEqual(family.conductor, 5)
        self.assertEqual(len(family), 3)
        self.assertEqual(family.counts_by_parity(), (1, 2))
        for f in [all_five, family, Family.primitive(65536)]:
            self.assertEqual(pickle.loads(pickle.dumps(f)), f)

    def test_exact_sums(self):
        f = Family.of_conductor(15, 5)
        self.assertEqual(f.orthogonality(1, 11), 3)
        self.assertEqual(f.orthogonality(1, 6), 0)
        self.assertEqual(f.orthogonality(1, 2), -1)
        self.assertEqual(f.orthogonality(1, -1), -1)
        self.assertEqual(f.orthogonality_by_parity(1, 15 * 10**100 - 1), (1, -2))
        self.assertEqual(f.orthogonality_by_parity(1, 6), (0, 0))
        self.assertEqual(Family.primitive(65536).orthogonality(1, 32769), -16384)

    def test_moments(self):
        series = Series([1, 1, 10**100])
        f = Family.of_conductor(15, 5)
        total = f.twisted_second_moment(series, 3)
        by_parity = f.twisted_second_moment_by_parity(series, 3)
        self.assertEqual(f.twisted_second_moment(series, 0), 0)
        self.assertEqual(Family.all(1).twisted_second_moment(series, 3), (10**100 + 2)**2)
        del f, series
        self.assertEqual(total, 4)
        self.assertEqual(by_parity, (0, 4))
        self.assertTrue(all(isinstance(x, Int) for x in (total, *by_parity)))

    def test_limits(self):
        for constructor in [Family.all, Family.primitive]:
            for q in [0, 65537]:
                with self.assertRaises(ValueError):
                    constructor(q)
        with self.assertRaises(TypeError):
            Family()
        with self.assertRaises(ValueError):
            Family.of_conductor(15, 2)
        f = Family.primitive(5)
        with self.assertRaises(TypeError):
            f.orthogonality(0, 1.5)
        for method in [f.twisted_second_moment, f.twisted_second_moment_by_parity]:
            with self.assertRaises(ValueError):
                method(Series.zeta(5), 6)
            with self.assertRaises(OverflowError):
                method(Series.zeta(5), -1)
            with self.assertRaises(TypeError):
                method([1], 1)
        with patch.object(Family._api, "primitive", None):
            with self.assertRaises(NotImplementedError):
                Family.primitive(5)
