"""Sensor design independently of any particular traffic model."""

import unittest

from odivia.experimental import sensor_scores


class TestDesign(unittest.TestCase):
    def test_scaling_and_noise(self):
        j = [[1, 0], [0, 1], [0, 2]]
        scores = sensor_scores(j, [0], [1, 2], scales=[3, 1])
        self.assertAlmostEqual(scores[1], 1.0)
        self.assertAlmostEqual(scores[2], 2.0)
        scores = sensor_scores(j, [0], [1, 2], noise_sd=[1, 1, 4], scales=[3, 1])
        self.assertAlmostEqual(scores[1], 1.0)
        self.assertAlmostEqual(scores[2], 0.5)

    def test_insufficient_information(self):
        j = [[1, 1], [2, 2], [1, -1]]
        self.assertEqual(sensor_scores(j, [], [0, 1, 2]), {0: 0.0, 1: 0.0, 2: 0.0})
        s = sensor_scores(j, [0], [1, 2])
        self.assertEqual(s[1], 0.0)
        self.assertAlmostEqual(s[2], 2**0.5)

    def test_invalid_inputs(self):
        for fixed, candidates in (([1], [1]), ([], [1, 1]), ([-1], [0]), ([0], [2])):
            with self.assertRaises(ValueError):
                sensor_scores([[1.0], [2.0]], fixed, candidates)
        with self.assertRaises(ValueError):
            sensor_scores([[1.0]], [], [0], noise_sd=0.0)
