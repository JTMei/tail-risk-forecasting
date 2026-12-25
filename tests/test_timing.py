"""Behavioral checks: temporal leakage, GARCH filtering and lag construction."""

import unittest

import numpy as np
import pandas as pd
from arch import arch_model

from varlearn.baseline import forecast_garch
from varlearn.config import Config
from varlearn.features import HISTORY_FEATURES, MARKET_FEATURES, make_features
from varlearn.regimes import pinball


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = Config(garch_window=150, garch_refit=20)
        cls.returns = pd.Series(
            np.random.default_rng(91).standard_t(8, size=370),
            index=pd.bdate_range("2010-01-01", periods=370),
        )
        cls.baseline = forecast_garch(cls.returns, cls.config)
        cls.frame = make_features(cls.returns, cls.baseline, cls.config)

    def test_garch_forecasts_do_not_use_current_or_future_returns(self):
        cut = 325
        changed = self.returns.copy()
        changed.iloc[cut:] = changed.iloc[cut:] * 1.5 + 0.5
        revised = forecast_garch(changed, self.config)
        cols = ["q_base", "mu", "sigma", "nu", "garch_fit_end"]
        pd.testing.assert_frame_equal(
            self.baseline.loc[: self.returns.index[cut], cols],
            revised.loc[: self.returns.index[cut], cols],
        )

    def test_variance_filter_matches_arch_fixed_parameter_forecasts(self):
        x = self.returns.to_numpy()
        fitted = arch_model(
            x[:150], mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
        ).fit(disp="off", show_warning=False, options={"maxiter": 500})
        fixed = arch_model(
            x[:170], mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
        ).fix(fitted.params)
        reference = fixed.forecast(horizon=1, start=149, reindex=False).variance.iloc[
            :20, 0
        ]
        np.testing.assert_allclose(
            self.baseline["sigma"].iloc[:20] ** 2, reference, rtol=1e-9
        )

    def test_features_exclude_same_day_outcome(self):
        cut = 310
        changed_returns = self.returns.copy()
        changed_returns.iloc[cut:] += 20
        changed_base = self.baseline.copy()
        changed_base["return"] = changed_returns.reindex(changed_base.index)
        revised = make_features(changed_returns, changed_base, self.config)
        cols = MARKET_FEATURES + HISTORY_FEATURES
        pd.testing.assert_frame_equal(
            self.frame.loc[: self.returns.index[cut], cols],
            revised.loc[: self.returns.index[cut], cols],
        )
        self.assertNotEqual(
            self.frame.loc[self.returns.index[cut], "target"],
            revised.loc[self.returns.index[cut], "target"],
        )

    def test_feature_history_is_baseline_out_of_sample_history(self):
        first = self.frame.index[0]
        position = self.baseline.index.get_loc(first)
        self.assertEqual(position, self.config.feature_window)
        before = self.baseline.iloc[position - 5 : position]
        self.assertEqual(
            self.frame.loc[first, "hits_5"], (before["return"] < before["q_base"]).sum()
        )
        self.assertEqual(
            self.frame.loc[first, "return_lag1"], self.returns.loc[:first].iloc[-2]
        )

    def test_return_scale_loss_matches_sigma_weighted_standardized_loss(self):
        y = np.array([-3, 1, -2.0])
        base = np.array([-2, -2, -1.0])
        sigma = np.array([1, 2, 0.5])
        adjustment = np.array([0.2, -0.3, 0.1])
        np.testing.assert_allclose(
            pinball(y, base + sigma * adjustment, 0.05),
            sigma * pinball((y - base) / sigma, adjustment, 0.05),
        )
