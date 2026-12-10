"""Tests for the signed subject-clustered time-trend score diagnostic."""

import math
import os
import sys
import unittest
from math import fsum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hazardterrace import (
    Cohort,
    Observation,
    signed_time_trend_statistic,
    sharded_time_trend_score,
    time_trend_score,
)
from hazardterrace.cluster_scores import cluster_scores
from hazardterrace.fixtures import example
from hazardterrace.residuals import residuals
from hazardterrace.time_trend import _accumulate, _resolve_trend
from hazardterrace.training import fit


class TimeTrendScoreTests(unittest.TestCase):
    def test_score_closes_with_efron_schoenfeld_residuals(self):
        cohort = example()
        beta = fit(cohort, method="efron", ridge=0.0, tolerance=1e-12).coefficients
        result = time_trend_score(cohort, marker=0, trend="linear", beta=beta)

        self.assertTrue(result.estimable, result.reason)
        self.assertIsNotNone(result.statistic)

        event_residuals = residuals(cohort, beta, method="efron")
        expected_score = fsum(time * values[0] for _stratum, time, values in event_residuals)
        self.assertAlmostEqual(result.score, expected_score, delta=1e-12)

        event_times = sorted({time for _stratum, time, _values in event_residuals})
        trend_value, _name = _resolve_trend("linear", event_times)
        accumulation = _accumulate(cohort.rows, beta, 0, trend_value, "efron")

        # The accumulated subject beta scores are the existing cluster scores.
        existing = cluster_scores(cohort, beta, method="efron")
        for subject in accumulation.subjects:
            self.assertEqual(
                accumulation.beta_scores[subject],
                list(existing[subject]),
            )

        # The projection solves I_beta * projection = I_{theta,beta}.
        for i in range(len(beta)):
            projected = fsum(
                accumulation.information[i][j] * result.projection[j]
                for j in range(len(beta))
            )
            self.assertAlmostEqual(projected, accumulation.cross_information[i], delta=1e-12)

        # Robust variance is the sum of squared projected subject influences.
        expected_variance = fsum(value * value for _subject, value in result.cluster_adjusted_scores)
        self.assertAlmostEqual(result.robust_variance, expected_variance, delta=1e-20)
        self.assertAlmostEqual(
            result.statistic,
            result.score / math.sqrt(result.robust_variance),
            delta=1e-12,
        )

        reversed_result = time_trend_score(
            cohort, marker=0, trend=lambda time, row: -time, beta=beta
        )
        self.assertTrue(reversed_result.estimable, reversed_result.reason)
        self.assertAlmostEqual(reversed_result.statistic, -result.statistic, delta=1e-10)

    def test_center_shards_and_cross_center_subject_match_central(self):
        base_rows = list(example().rows)
        cross_north = Observation(
            "cross", "mill", 0.0, 2.0, False, (0.5, 0.5)
        )
        cross_south = Observation(
            "cross", "yard", 2.0, 5.0, True, (-0.2, 0.8)
        )
        all_rows = tuple(base_rows + [cross_north, cross_south])
        central = Cohort(all_rows)

        north = Cohort(
            tuple(row for row in base_rows if row.stratum == "mill") + (cross_north,)
        )
        south = Cohort(
            tuple(row for row in base_rows if row.stratum == "yard") + (cross_south,)
        )

        central_result = time_trend_score(central, marker=0, trend="linear")
        mapping_result = time_trend_score(
            {"north": north, "south": south}, marker=0, trend="linear"
        )
        sequence_result = sharded_time_trend_score(
            (north, south), marker=0, trend="linear"
        )

        self.assertTrue(central_result.estimable, central_result.reason)
        self.assertTrue(mapping_result.estimable, mapping_result.reason)
        self.assertTrue(sequence_result.estimable, sequence_result.reason)
        self.assertEqual(mapping_result.cluster_count, 8)
        self.assertIn("cross", dict(mapping_result.cluster_adjusted_scores))

        self.assertAlmostEqual(
            mapping_result.statistic, central_result.statistic, delta=1e-12
        )
        self.assertAlmostEqual(
            sequence_result.statistic, central_result.statistic, delta=1e-12
        )
        for (subject, mapped_value), (central_subject, central_value) in zip(
            mapping_result.cluster_adjusted_scores,
            central_result.cluster_adjusted_scores,
        ):
            self.assertEqual(subject, central_subject)
            self.assertAlmostEqual(mapped_value, central_value, delta=1e-12)

        convenience = signed_time_trend_statistic(
            {"north": north, "south": south}, marker=0, trend="linear"
        )
        self.assertAlmostEqual(convenience, central_result.statistic, delta=1e-12)

    def test_insufficient_information_is_not_estimable(self):
        no_events = Cohort(
            (
                Observation("a", "s", 0.0, 1.0, False, (1.0,)),
                Observation("b", "s", 0.0, 2.0, False, (2.0,)),
            )
        )
        result = time_trend_score(no_events, marker=0, trend="linear")
        self.assertFalse(result.estimable)
        self.assertIsNone(result.statistic)
        self.assertEqual(result.reason, "no_event_times")
        self.assertIsNone(signed_time_trend_statistic(no_events, 0, "linear"))

        cohort = example()
        constant_trend = time_trend_score(
            cohort, marker=0, trend=lambda time, row: 2.0
        )
        self.assertFalse(constant_trend.estimable)
        self.assertIsNone(constant_trend.statistic)
        self.assertEqual(
            constant_trend.reason,
            "trend_not_identifiable_after_constant_coefficients",
        )

        constant_marker = Cohort(
            (
                Observation("a", "s", 0.0, 1.0, True, (1.0,)),
                Observation("b", "s", 0.0, 2.0, True, (1.0,)),
                Observation("c", "s", 0.0, 3.0, False, (1.0,)),
            )
        )
        singular = time_trend_score(constant_marker, marker=0, trend="linear")
        self.assertFalse(singular.estimable)
        self.assertIsNone(singular.statistic)
        self.assertEqual(
            singular.reason, "constant_coefficient_information_singular"
        )

        with self.assertRaises(ValueError):
            time_trend_score(cohort, marker=2, trend="linear")

    def test_linear_trend_sign_follows_temporal_marker_pattern(self):
        # Low-marker events occur early; high-marker events occur late.
        specification = (
            (1.0, 0.0), (1.5, 0.2), (2.0, 0.1), (2.5, 0.3),
            (8.0, 2.0), (8.5, 2.2), (9.0, 1.9), (9.5, 2.1),
            (10.0, 2.3), (10.5, 2.0),
        )
        rows = [
            Observation(f"event-{i}", "center-a", 0.0, time, True, (marker,))
            for i, (time, marker) in enumerate(specification)
        ]
        rows.extend(
            (
                Observation("censor-early", "center-a", 0.0, 4.0, False, (0.5,)),
                Observation("censor-middle", "center-a", 0.0, 7.0, False, (1.5,)),
                Observation("censor-late", "center-a", 0.0, 11.0, False, (2.5,)),
            )
        )
        cohort = Cohort(tuple(rows))

        positive_time = time_trend_score(cohort, marker=0, trend="linear")
        negative_time = time_trend_score(
            cohort, marker=0, trend=lambda time, row: -time
        )
        self.assertTrue(positive_time.estimable, positive_time.reason)
        self.assertTrue(negative_time.estimable, negative_time.reason)
        self.assertGreater(positive_time.statistic, 0.0)
        self.assertLess(negative_time.statistic, 0.0)
        self.assertAlmostEqual(
            positive_time.statistic, -negative_time.statistic, delta=1e-10
        )

    def test_efron_tied_groups_are_supported(self):
        from hazardterrace.events import failures
        from hazardterrace.strata import groups

        cohort = example()
        self.assertTrue(
            any(
                any(len(tied) >= 2 for _time, tied in failures(stratum_rows))
                for stratum_rows in groups(cohort).values()
            )
        )
        result = time_trend_score(cohort, marker=0, trend="linear", method="efron")
        self.assertTrue(result.estimable, result.reason)
        self.assertEqual(result.method, "efron")
        self.assertGreaterEqual(result.event_count, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
