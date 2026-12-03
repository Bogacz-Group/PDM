"""Fast checks of the descriptive metrics; no scientific simulations run."""

import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from spike_timing_dependent_plasticity.revision_analysis import error_metrics, main


class FitMetricsTest(unittest.TestCase):
    def test_perfect_fit_and_mean_predictor(self):
        observed = np.array([1.0, 2.0, 3.0])
        exact = error_metrics(observed, observed)
        mean = error_metrics(observed, np.full(3, 2.0))
        self.assertEqual(exact["r_squared"], 1.0)
        self.assertEqual(exact["rmse_percentage_points"], 0.0)
        self.assertEqual(mean["r_squared"], 0.0)
        self.assertAlmostEqual(mean["rmse_percentage_points"], np.sqrt(2 / 3))

    def test_weighted_baseline_and_negative_r_squared(self):
        # Weighted observed mean is 2.5; SSE=4 and SST=3 for prediction 2.
        result = error_metrics(np.array([1.0, 3.0]), np.array([2.0, 2.0]), np.array([1.0, 3.0]))
        self.assertEqual(result["sse"], 4.0)
        self.assertEqual(result["sst_about_corresponding_mean"], 3.0)
        self.assertAlmostEqual(result["r_squared"], -1 / 3)
        self.assertEqual(result["rmse_percentage_points"], 1.0)
        self.assertEqual(result["mean_residual_percentage_points"], -0.5)

    def test_constant_response_has_no_r_squared(self):
        result = error_metrics(np.array([2.0, 2.0]), np.array([2.0, 3.0]))
        self.assertIsNone(result["r_squared"])
        self.assertAlmostEqual(result["rmse_percentage_points"], np.sqrt(0.5))

    def test_invalid_inputs_rejected(self):
        examples = [
            (np.array([]), np.array([]), None),
            (np.array([1.0, 2.0]), np.array([1.0]), None),
            (np.array([np.nan]), np.array([1.0]), None),
            (np.array([1.0]), np.array([np.inf]), None),
            (np.array([1.0]), np.array([1.0]), np.array([0.0])),
            (np.array([1.0]), np.array([1.0]), np.array([-1.0])),
        ]
        for observed, predicted, weights in examples:
            with self.subTest(observed=observed, predicted=predicted, weights=weights):
                with self.assertRaises(ValueError):
                    error_metrics(observed, predicted, weights)


class AnalysisCommandTest(unittest.TestCase):
    def test_public_ray_address_selection(self):
        # Stop at initialization: exercise the public CLI without starting Ray
        # or evaluating the scientific model. Temporary files stay in the repo.
        class InitializationReached(Exception):
            pass

        for argv, expected in [([], "auto"), (["--address", "local"], "local"),
                               (["--address", "example.invalid:6379"], "example.invalid:6379")]:
            with self.subTest(address=expected), tempfile.TemporaryDirectory(dir=Path.cwd()) as output:
                initialize = Mock(side_effect=InitializationReached)
                with patch.dict("sys.modules", {"ray": SimpleNamespace(init=initialize)}):
                    with self.assertRaises(InitializationReached):
                        main(["--output", output, *argv])
                initialize.assert_called_once_with(address=expected, ignore_reinit_error=True)


if __name__ == "__main__":
    unittest.main()
