import unittest

import numpy as np
import pandas as pd

from varlearn.features import HISTORY_FEATURES, MARKET_FEATURES
from varlearn.regimes import block_counts, breakdown, fit_frozen, state_labels


class RegimeTests(unittest.TestCase):
    def test_crossings_and_reset(self):
        s = state_labels(pd.Series([1, 1, 3, 4, 1, 1, 1, 1, 5, 4, 3, 4]), 2, 3)
        self.assertEqual(
            s.state.tolist(),
            [
                "normal",
                "normal",
                "entering",
                "entering",
                "leaving",
                "leaving",
                "leaving",
                "normal",
                "entering",
                "entering",
                "entering",
                "high",
            ],
        )
        self.assertEqual(s.switch.sum(), 3)

    def test_later_returns_cannot_relabel_an_earlier_transition(self):
        r = pd.Series(np.random.default_rng(0).normal(size=100))
        a = state_labels(r.shift().rolling(21).std().dropna(), 1)
        r.iloc[60:] *= 20
        b = state_labels(r.shift().rolling(21).std().dropna(), 1)
        pd.testing.assert_frame_equal(a.loc[:60], b.loc[:60])

    def test_bootstrap_compares_two_conditional_means(self):
        p = pd.DataFrame(
            {
                "return": np.zeros(100),
                "median_market": -np.ones(100),
                "median_history": np.tile([-2.0, -1.0], 50),
                "state_75_5": ["entering", "normal"] * 50,
            }
        )
        w = block_counts(100, block=10, reps=200)
        rows = breakdown(p, "sample", "period", "median", "75_5", w)
        self.assertAlmostEqual(rows[-1]["delta"], 0.05)
        self.assertAlmostEqual(rows[-1]["low"], 0.05)
        self.assertAlmostEqual(rows[-1]["high"], 0.05)

    def test_frozen_ml_ignores_test_targets_and_future_features(self):
        dates = pd.bdate_range("2021-01-01", "2023-01-31")
        cols = MARKET_FEATURES + HISTORY_FEATURES
        frame = pd.DataFrame(
            np.random.default_rng(0).normal(size=(len(dates), len(cols))),
            columns=cols,
            index=dates,
        )
        frame["sigma"] = 1.0
        frame["target"] = frame.return_lag1
        train, test = frame.loc[:"2022"], frame.loc["2023":].copy()
        methods = [
            "linear",
            "neighbors",
            "spline",
            "kernel",
            "boosting",
            "forest",
            "neural",
        ]
        a = fit_frozen(train, test, methods)
        test["target"] += 500
        test.loc[test.index[5] :, "vol_5"] += 100
        b = fit_frozen(train, test, methods)
        np.testing.assert_allclose(a.iloc[:5], b.iloc[:5], atol=1e-9)
        with self.assertRaises(ValueError):
            fit_frozen(frame, test, methods)
