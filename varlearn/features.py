"""All market and baseline-breach history is observable before the forecast date."""

import numpy as np

MARKET_FEATURES = [
    "q_base",
    "sigma",
    "return_lag1",
    "abs_return_lag1",
    "return_5",
    "return_21",
    "vol_5",
    "vol_21",
    "vol_long",
    "drawdown_long",
]
HISTORY_FEATURES = [
    "hit_lag1",
    "hits_5",
    "hits_21",
    "hits_long",
    "days_since_hit",
    "age_left_censored",
    "hit_run",
    "severity_lag1",
    "severity_21",
]


def make_features(returns, baseline, config):
    if not baseline.index.isin(returns.index).all():
        raise ValueError("Baseline dates must belong to the return series")
    frame = baseline.copy()
    past = returns.shift(1)
    frame["return_lag1"] = past
    frame["abs_return_lag1"] = past.abs()
    for window in (5, 21):
        frame[f"return_{window}"] = past.rolling(window).sum()
        frame[f"vol_{window}"] = past.rolling(window).std(ddof=1)
    frame["vol_long"] = past.rolling(config.feature_window).std(ddof=1)
    # Cumulative log wealth, ending at t-1; all-time level cancels in drawdown.
    log_wealth = (returns / 100).cumsum().shift(1)
    frame["drawdown_long"] = np.expm1(
        log_wealth - log_wealth.rolling(config.feature_window).max()
    )
    hit = (baseline["return"] < baseline["q_base"]).astype(float)
    frame["hit_lag1"] = hit.shift(1)
    for window, name in (
        (5, "hits_5"),
        (21, "hits_21"),
        (config.feature_window, "hits_long"),
    ):
        frame[name] = hit.shift(1).rolling(window).sum()
    severity = ((baseline["q_base"] - baseline["return"]) / baseline["sigma"]).clip(
        lower=0
    )
    frame["severity_lag1"] = severity.shift(1)
    frame["severity_21"] = severity.shift(1).rolling(21).mean()
    last_hit, run = None, 0
    ages, censored, runs = [], [], []
    for i, value in enumerate(hit):
        ages.append(min(252, i - last_hit if last_hit is not None else i + 1))
        censored.append(int(last_hit is None))
        runs.append(run)
        # Update only after recording the forecast-date feature values.
        if value:
            last_hit, run = i, run + 1
        else:
            run = 0
    frame["days_since_hit"], frame["age_left_censored"], frame["hit_run"] = (
        ages,
        censored,
        runs,
    )
    frame["target"] = (frame["return"] - frame["q_base"]) / frame["sigma"]
    frame = frame.dropna(subset=MARKET_FEATURES + HISTORY_FEATURES)
    if (
        not np.isfinite(frame[MARKET_FEATURES + HISTORY_FEATURES + ["target"]])
        .all()
        .all()
    ):
        raise ValueError("Nonfinite feature or target")
    return frame
