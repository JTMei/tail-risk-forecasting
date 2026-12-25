"""Rolling GARCH(1,1)-t with parameters refitted periodically and variance daily."""

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import t as student_t


def validate_returns(returns):
    if not isinstance(returns, pd.Series) or not isinstance(
        returns.index, pd.DatetimeIndex
    ):
        raise TypeError("Expected a Series with a DatetimeIndex")
    if (
        returns.index.has_duplicates
        or not returns.index.is_monotonic_increasing
        or returns.index.hasnans
        or not np.isfinite(returns.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Returns must be finite, sorted, unique, dated observations")
    if len(returns) < 2:
        raise ValueError("At least two returns required")
    return returns.astype(float).rename("return")


def forecast_garch(returns, config):
    returns = validate_returns(returns)
    if len(returns) <= config.garch_window:
        raise ValueError("Insufficient data for the GARCH window")
    rows = []
    values = returns.to_numpy()
    for i in range(config.garch_window, len(returns)):
        if (i - config.garch_window) % config.garch_refit == 0:
            history = values[i - config.garch_window : i]
            model = arch_model(
                history, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
            )
            result = model.fit(disp="off", show_warning=False, options={"maxiter": 500})
            if result.convergence_flag != 0:
                raise RuntimeError(
                    f"GARCH failed before {returns.index[i]}: {result.optimization_result.message}"
                )
            params = result.params
            mu, omega, a, b, nu = (
                float(params[k]) for k in ("mu", "omega", "alpha[1]", "beta[1]", "nu")
            )
            h = float(result.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
            fit_end = returns.index[i - 1]
        else:
            h = omega + a * (values[i - 1] - mu) ** 2 + b * h
        if not np.isfinite(h) or h <= 0 or nu <= 2:
            raise RuntimeError(f"Invalid GARCH state before {returns.index[i]}")
        sigma = np.sqrt(h)
        df = nu
        q = mu + sigma * student_t.ppf(config.alpha, df) * np.sqrt((df - 2) / df)
        rows.append((returns.index[i], values[i], q, mu, sigma, nu, fit_end))
    return pd.DataFrame(
        rows, columns=["date", "return", "q_base", "mu", "sigma", "nu", "garch_fit_end"]
    ).set_index("date")
