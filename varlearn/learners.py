"""Three additional quantile learners with a shared fit/predict interface."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class LearnerSettings:
    """Fixed before observing the extended comparison; not a tuning grid."""

    linear_penalty: float = 0.01
    forest_trees: int = 80
    forest_min_leaf: int = 50
    forest_max_depth: int = 6
    forest_max_features: float = 0.7
    neural_widths: tuple[int, int] = (32, 16)
    neural_epochs: int = 150
    neural_learning_rate: float = 0.003
    neural_l2: float = 0.001


ALGORITHMS = {
    "linear": "L1 linear quantile",
    "forest": "Quantile random forest",
    "neural": "Quantile neural network",
}


def checked_training(X, y, sample_weight):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    w = (
        np.ones(len(y))
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    if (
        X.ndim != 2
        or y.ndim != 1
        or X.shape[0] != len(y)
        or w.shape != y.shape
        or len(y) < 2
        or not np.isfinite(X).all()
        or not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Require finite aligned training arrays and positive weights")
    return X, y, w


def weighted_quantile(y, weights, alpha):
    """Left-continuous empirical inverse CDF, a weighted pinball minimizer."""
    y, weights = np.asarray(y, dtype=float), np.asarray(weights, dtype=float)
    if (
        y.ndim != 1
        or weights.shape != y.shape
        or not len(y)
        or not 0 < alpha < 1
        or not np.isfinite(y).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid weighted quantile input")
    order = np.argsort(y, kind="stable")
    index = np.searchsorted(
        np.cumsum(weights[order]), alpha * weights.sum(), side="left"
    )
    return float(y[order[min(index, len(y) - 1)]])


class LinearQuantile:
    def __init__(self, alpha, settings, seed=1729):
        self.alpha, self.settings = alpha, settings

    def fit(self, X, y, sample_weight=None):
        X, y, w = checked_training(X, y, sample_weight)
        self.scaler_ = StandardScaler().fit(X, sample_weight=w)
        self.model_ = QuantileRegressor(
            quantile=self.alpha, alpha=self.settings.linear_penalty, solver="highs"
        )
        self.model_.fit(self.scaler_.transform(X), y, sample_weight=w)
        return self

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(X))


class QuantileForest:
    """Forest leaf distributions, rather than quantiles across tree means.

    Trees use all training rows (bootstrap=False) with random feature subsets.
    For each query, average sigma-weighted empirical distributions within its
    leaves. Each tree contributes equal total mass. Splits optimize squared error;
    quantiles are extracted from the resulting conditional empirical CDF.
    """

    def __init__(self, alpha, settings, seed=1729):
        self.alpha, self.settings, self.seed = alpha, settings, seed

    def fit(self, X, y, sample_weight=None):
        X, y, w = checked_training(X, y, sample_weight)
        s = self.settings
        self.model_ = RandomForestRegressor(
            n_estimators=s.forest_trees,
            min_samples_leaf=s.forest_min_leaf,
            max_depth=s.forest_max_depth,
            max_features=s.forest_max_features,
            bootstrap=False,
            random_state=self.seed,
            n_jobs=1,
        )
        self.model_.fit(X, y, sample_weight=w)
        self.targets_ = y.copy()
        leaves = self.model_.apply(X)
        self.leaf_mass_ = []
        for tree_index in range(leaves.shape[1]):
            mapping = {}
            for leaf in np.unique(leaves[:, tree_index]):
                positions = np.flatnonzero(leaves[:, tree_index] == leaf)
                mapping[leaf] = (positions, w[positions] / w[positions].sum())
            self.leaf_mass_.append(mapping)
        return self

    def distribution_weights(self, X):
        leaves = self.model_.apply(np.asarray(X, dtype=float))
        weights = np.zeros((len(leaves), len(self.targets_)))
        for row_index, row in enumerate(leaves):
            for tree_index, leaf in enumerate(row):
                positions, mass = self.leaf_mass_[tree_index][leaf]
                weights[row_index, positions] += mass / len(self.leaf_mass_)
        return weights

    def predict(self, X):
        return np.array(
            [
                weighted_quantile(self.targets_, w, self.alpha)
                for w in self.distribution_weights(X)
            ]
        )


class NeuralQuantile:
    """Small CPU ReLU network, trained directly with weighted pinball loss."""

    def __init__(self, alpha, settings, seed=1729):
        self.alpha, self.settings, self.seed = alpha, settings, seed

    def fit(self, X, y, sample_weight=None):
        import torch
        from torch import nn

        X, y, w = checked_training(X, y, sample_weight)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.scaler_ = StandardScaler().fit(X, sample_weight=w)
        features = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32)
        targets = torch.as_tensor(y, dtype=torch.float32)
        weights = torch.as_tensor(w / w.mean(), dtype=torch.float32)
        s = self.settings
        # Keep initialization local; refits do not consume unrelated global RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model_ = nn.Sequential(
                nn.Linear(X.shape[1], s.neural_widths[0]),
                nn.ReLU(),
                nn.Linear(s.neural_widths[0], s.neural_widths[1]),
                nn.ReLU(),
                nn.Linear(s.neural_widths[1], 1),
            )
        # Begin at a training-only constant quantile correction.
        nn.init.zeros_(self.model_[-1].weight)
        nn.init.constant_(self.model_[-1].bias, weighted_quantile(y, w, self.alpha))
        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=s.neural_learning_rate
        )
        self.loss_curve_ = []
        self.model_.train()
        for _ in range(s.neural_epochs):
            optimizer.zero_grad(set_to_none=True)
            error = targets - self.model_(features).squeeze(-1)
            pinball = (
                weights * torch.maximum(self.alpha * error, (self.alpha - 1) * error)
            ).mean()
            # Penalize weights, not intercepts; use an explicit documented objective.
            penalty = sum(
                p.square().sum()
                for name, p in self.model_.named_parameters()
                if "weight" in name
            )
            loss = pinball + s.neural_l2 * penalty
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite neural training objective")
            loss.backward()
            optimizer.step()
            self.loss_curve_.append(float(loss.detach()))
        self.model_.eval()
        return self

    def predict(self, X):
        import torch

        features = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32)
        with torch.no_grad():
            return self.model_(features).squeeze(-1).numpy().astype(float)


def make_learner(name, alpha, settings, seed=1729):
    classes = {
        "linear": LinearQuantile,
        "forest": QuantileForest,
        "neural": NeuralQuantile,
    }
    if name not in classes:
        raise ValueError(f"Unknown learner {name}")
    return classes[name](alpha, settings, seed)
