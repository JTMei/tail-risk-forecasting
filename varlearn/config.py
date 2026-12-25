"""Forecast and gradient boosting settings for the 2023–2025 evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    alpha: float = 0.05
    garch_window: int = 500
    garch_refit: int = 20
    feature_window: int = 63
    calibration_window: int = 252
    max_iter: int = 60
    max_leaf_nodes: int = 7
    min_samples_leaf: int = 60
    learning_rate: float = 0.05
    l2_regularization: float = 5.0
    seed: int = 1729
