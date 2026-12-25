"""Local, additive and kernel quantile corrections for the VaR study."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .learners import checked_training, weighted_quantile


@dataclass(frozen=True)
class Settings:
    neighbors: int = 200
    knots: int = 4
    rank: int = 48
    ridge: float = 0.02
    smoothing: float = 0.025
    seed: int = 1729


def objective(beta, X, y, w, alpha, smoothing, ridge):
    """Smooth pinball plus ridge. Column zero is the unpenalized intercept."""
    residual = y - X @ beta
    scaled = -residual / smoothing
    score = alpha * residual + smoothing * np.logaddexp(0.0, scaled)
    grad = X.T @ (w * (expit(scaled) - alpha))
    grad[1:] += ridge * beta[1:]
    return w @ score + 0.5 * ridge * (beta[1:] @ beta[1:]), grad


class NonlinearQuantile:
    def __init__(self, method, alpha=0.05, settings=Settings()):
        if method not in ("neighbors", "spline", "kernel") or not 0 < alpha < 1:
            raise ValueError("Invalid method or quantile")
        self.method, self.alpha, self.settings = method, alpha, settings

    def fit(self, X, y, sample_weight=None):
        X, y, w = checked_training(X, y, sample_weight)
        self.active = np.ptp(X, axis=0) > 1e-10
        self.constant = weighted_quantile(y, w, self.alpha)
        if not self.active.any():
            return self
        s = self.settings
        self.scaler = StandardScaler().fit(X[:, self.active], sample_weight=w)
        z = self.scaler.transform(X[:, self.active])
        if self.method == "neighbors":
            self.z, self.y, self.w = z, y.copy(), w.copy()
            return self
        if self.method == "spline":
            self.basis = SplineTransformer(
                n_knots=s.knots,
                degree=2,
                knots="uniform",
                extrapolation="constant",
                include_bias=False,
            )
        else:
            # Training-only median squared distance fixes the RBF length scale.
            d2 = pdist(z, metric="sqeuclidean")
            gamma = 1.0 / max(np.median(d2[d2 > 0]), 1e-10)
            self.basis = Nystroem(
                kernel="rbf",
                gamma=gamma,
                n_components=min(s.rank, len(y)),
                random_state=s.seed,
                n_jobs=1,
            )
        design = np.column_stack((np.ones(len(y)), self.basis.fit_transform(z)))
        initial = np.zeros(design.shape[1])
        initial[0] = self.constant
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            args=(design, y, w / w.sum(), self.alpha, s.smoothing, s.ridge),
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"{self.method} optimization failed: {result.message}")
        self.beta = result.x
        return self

    def predict(self, X):
        if not self.active.any():
            return np.full(len(X), self.constant)
        z = self.scaler.transform(np.asarray(X)[:, self.active])
        if self.method == "neighbors":
            nearest = np.argsort(
                cdist(z, self.z, metric="sqeuclidean"), axis=1, kind="stable"
            )[:, : self.settings.neighbors]
            return np.array(
                [
                    weighted_quantile(self.y[idx], self.w[idx], self.alpha)
                    for idx in nearest
                ]
            )
        return self.beta[0] + self.basis.transform(z) @ self.beta[1:]
