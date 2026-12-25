"""Quantile learner checks independent of the market results."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import check_grad

from varlearn.learners import (
    LearnerSettings,
    LinearQuantile,
    NeuralQuantile,
    QuantileForest,
    weighted_quantile,
)
from varlearn.nonlinear import NonlinearQuantile, Settings, objective
from varlearn.regimes import pinball


class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(
            LearnerSettings(), forest_trees=5, forest_min_leaf=10, neural_epochs=5
        )
        self.rng = np.random.default_rng(22)
        self.X = self.rng.normal(size=(100, 3))
        self.y = self.X[:, 0] + self.rng.normal(size=100)
        self.w = np.linspace(0.5, 2, 100)

    def test_weighted_quantile_minimizes_weighted_pinball(self):
        y, w = np.array([-4.0, -1, 2, 9]), np.array([2.0, 1, 5, 2])
        q = weighted_quantile(y, w, 0.25)
        optimum = np.average(pinball(y, q, 0.25), weights=w)
        for candidate in np.linspace(-5, 10, 61):
            self.assertLessEqual(
                optimum, np.average(pinball(y, candidate, 0.25), weights=w) + 1e-12
            )

    def test_forest_uses_leaf_response_distributions_not_tree_means(self):
        x = np.zeros((100, 2))
        y = np.arange(100, dtype=float)
        forest = QuantileForest(0.05, self.settings).fit(x, y, sample_weight=self.w)
        self.assertAlmostEqual(
            forest.predict(x[:1])[0], weighted_quantile(y, self.w, 0.05)
        )
        self.assertNotAlmostEqual(
            forest.predict(x[:1])[0], forest.model_.predict(x[:1])[0]
        )
        weights = forest.distribution_weights(x[:3])
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_allclose(weights[0], self.w / self.w.sum())

    def test_linear_intercept_recovers_constant_feature_quantile(self):
        model = LinearQuantile(0.05, self.settings).fit(
            np.zeros_like(self.X), self.y, sample_weight=self.w
        )
        self.assertAlmostEqual(
            model.predict(np.zeros((1, 3)))[0],
            weighted_quantile(self.y, self.w, 0.05),
            places=8,
        )

    def test_all_learners_are_deterministic_and_prediction_does_not_refit(self):
        for cls in (LinearQuantile, QuantileForest, NeuralQuantile):
            with self.subTest(learner=cls.__name__):
                first = cls(0.05, self.settings).fit(
                    self.X, self.y, sample_weight=self.w
                )
                second = cls(0.05, self.settings).fit(
                    self.X, self.y, sample_weight=self.w
                )
                before = first.predict(self.X[:3])
                np.testing.assert_allclose(
                    before, second.predict(self.X[:3]), atol=0, rtol=0
                )
                first.predict(100 * self.X[:3])
                np.testing.assert_array_equal(before, first.predict(self.X[:3]))
                self.assertTrue(np.isfinite(before).all())

    def test_scaler_is_fit_only_on_training_rows(self):
        for cls in (LinearQuantile, NeuralQuantile):
            model = cls(0.05, self.settings).fit(self.X, self.y, sample_weight=self.w)
            np.testing.assert_allclose(
                model.scaler_.mean_, np.average(self.X, axis=0, weights=self.w)
            )


class NonlinearChecks(unittest.TestCase):
    def test_pinball_gradient(self):
        rng = np.random.default_rng(235)
        x = np.column_stack((np.ones(80), rng.normal(size=(80, 6))))
        w = rng.uniform(size=80)
        args = (x, rng.normal(size=80), w / w.sum(), 0.05, 0.025, 0.02)
        error = check_grad(
            lambda b: objective(b, *args)[0],
            lambda b: objective(b, *args)[1],
            rng.normal(size=7),
        )
        self.assertLess(error, 1e-6)

    def test_neighbors_respect_distance_and_weights(self):
        x = np.arange(6).reshape(-1, 1)
        model = NonlinearQuantile("neighbors", 0.25, Settings(neighbors=3))
        model.fit(x, [1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 8, 1])
        np.testing.assert_array_equal(model.predict(x[[0, 5]]), [1, 5])
