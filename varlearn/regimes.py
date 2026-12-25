"""Frozen ML corrections during volatility transitions, trained through 2022."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .baseline import forecast_garch
from .config import Config
from .features import HISTORY_FEATURES, MARKET_FEATURES, make_features
from .learners import LearnerSettings, make_learner
from .nonlinear import NonlinearQuantile, Settings

START = pd.Timestamp("2023-01-01")
SERIES = {"sp500": "SP500", "nasdaq": "NASDAQCOM"}
METHODS = ["linear", "neighbors", "spline", "kernel", "boosting", "forest", "neural"]
RULES = [(75, 5), (65, 5), (85, 5), (75, 3), (75, 10)]
CFG = Config()
SAMPLES = 2000


def pinball(actual, forecast, alpha):
    error = np.asarray(actual) - np.asarray(forecast)
    return np.maximum(alpha * error, (alpha - 1) * error)


def new_estimator(config):
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=config.alpha,
        max_iter=config.max_iter,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        # Built-in random validation would break the temporal design.
        early_stopping=False,
        random_state=config.seed,
    )


def source_url(code):
    return f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd=2016-12-30&coed=2025-12-31"


def prices(cache):
    cache.mkdir(parents=True, exist_ok=True)
    series, sources = {}, {}
    for name, code in SERIES.items():
        file = cache / (code + "_regime.csv")
        if not file.exists():
            with urlopen(source_url(code), timeout=40) as response:
                file.write_bytes(response.read())
        x = pd.read_csv(file, index_col=0, parse_dates=True, na_values=["."])[
            code
        ].dropna()
        x = x.loc["2016-12-30":"2025-12-31"]
        if (
            not x.index.is_monotonic_increasing
            or x.index.has_duplicates
            or (x <= 0).any()
        ):
            raise ValueError("Invalid closing prices")
        series[name] = x
        sources[name] = {
            "url": source_url(code),
            "sha256": sha256(file.read_bytes()).hexdigest(),
        }
    both = pd.concat(series, axis=1)
    excluded = both.index[both.isna().any(axis=1)].strftime("%Y-%m-%d").tolist()
    both = both.dropna()
    if (
        both.index[0] != pd.Timestamp("2016-12-30")
        or both.index[-1] != pd.Timestamp("2025-12-31")
        or len(both.loc["2020"]) != 253
        or len(both.loc[START:]) != 752
    ):
        raise ValueError(
            "Expected the complete archived date range. Use the original cached files."
        )
    return (100 * np.log(both / both.shift(1))).iloc[1:], sources, excluded


def state_labels(vol, threshold, window=5):
    """At t, vol is the sample SD of returns t-21 through t-1."""
    high = vol.gt(threshold)
    switch = high.ne(high.shift(1)) & high.shift(1).notna()
    recent = switch.rolling(window, min_periods=1).max().astype(bool)
    return pd.DataFrame(
        {
            "state": np.select(
                [recent & high, recent, high],
                ["entering", "leaving", "high"],
                default="normal",
            ),
            "switch": switch,
            "transition": recent,
        },
        index=vol.index,
    )


def local_states(vol):
    cutoff = vol.shift(1).rolling(252).quantile(0.75)
    eligible = cutoff.notna()
    result = state_labels(vol[eligible], cutoff[eligible], 5)
    result["cutoff"] = cutoff
    return result


def relative_states(vol):
    """Exploratory volatility change across non-overlapping 21-session windows."""
    ratio = vol / vol.shift(21)
    return pd.Series(
        np.select(
            [ratio.ge(1.5), ratio.le(1 / 1.5)],
            ["entering", "leaving"],
            default="normal",
        ),
        index=vol.index,
    )


def model(method):
    if method == "boosting":
        return new_estimator(CFG)
    if method in ("linear", "forest", "neural"):
        return make_learner(method, CFG.alpha, LearnerSettings(), CFG.seed)
    return NonlinearQuantile(method, CFG.alpha, Settings())


def fit_frozen(train, test, methods=METHODS):
    if train.index.max() >= START or test.index.min() < START:
        raise ValueError("ML fit must end before 2023")
    out = pd.DataFrame(index=test.index)
    with threadpool_limits(limits=1):
        for variant, cols in [
            ("market", MARKET_FEATURES),
            ("history", MARKET_FEATURES + HISTORY_FEATURES),
        ]:
            for method in methods:
                learner = model(method)
                learner.fit(
                    train[cols].to_numpy(),
                    train.target.to_numpy(),
                    sample_weight=train.sigma.to_numpy(),
                )
                correction = learner.predict(test[cols].to_numpy())
                out[method + "_" + variant] = test.q_base + test.sigma * correction
            out["median_" + variant] = out[[m + "_" + variant for m in methods]].median(
                axis=1
            )
    if not np.isfinite(out).all().all():
        raise ValueError("Nonfinite forecast")
    return out


def generate(cache, output):
    returns, sources, excluded = prices(cache)
    output.mkdir(parents=True, exist_ok=False)
    spec = {
        "sources": sources,
        "removed_unmatched_dates": excluded,
        "methods": METHODS,
        "exploratory_rules": ["local_5", "ratio"],
        "primary": "median across seven forecasts, separately for each feature set",
        "rules": RULES,
        "alpha": CFG.alpha,
        "bootstrap_samples": SAMPLES,
        "block": 20,
        "seed": CFG.seed,
        "config": asdict(CFG),
        "nonlinear": asdict(Settings()),
        "learners": asdict(LearnerSettings()),
        "assets": {},
    }
    for asset, x in returns.items():
        print("Fitting", asset, flush=True)
        base = forecast_garch(x, CFG)
        frame = make_features(x, base, CFG)
        train, test = frame.loc[frame.index < START], frame.loc[frame.index >= START]
        if len(train.loc["2020"]) != 253:
            raise AssertionError("2020 missing from training")
        out = test[["return", "q_base", "sigma", "garch_fit_end", "vol_21"]].copy()
        out["ml_fit_end"] = train.index[-1]
        # Exploratory follow-up after the fixed cutoff yielded no 2023 transitions.
        local = local_states(frame.vol_21).loc[test.index]
        out["state_local_5"] = local.state
        out["local_cutoff"] = local.cutoff
        out["state_ratio"] = relative_states(frame.vol_21).loc[test.index]
        out["calibrated"] = (
            test.q_base
            + test.sigma
            * frame.target.shift(1)
            .rolling(CFG.calibration_window)
            .quantile(CFG.alpha)
            .loc[test.index]
        )
        thresholds = {}
        for pct, days in RULES:
            threshold = train.vol_21.quantile(pct / 100)
            thresholds[pct] = threshold
            labels = state_labels(frame.vol_21, threshold, days).loc[test.index]
            out["state_" + str(pct) + "_" + str(days)] = labels.state
            if (pct, days) == RULES[0]:
                out["crossing"] = labels.switch
        out = out.join(fit_frozen(train, test))
        # Sensitivity only. Omitting 2020 targets does not remove 2020 from
        # later rolling indicators, the GARCH filter or the shared state labels.
        reduced = train.loc[train.index.year != 2020]
        out = out.join(fit_frozen(reduced, test).add_prefix("omit2020_"))
        out.to_csv(output / (asset + ".csv"), index_label="date", float_format="%.17g")
        spec["assets"][asset] = {
            "train_start": str(train.index[0].date()),
            "train_end": str(train.index[-1].date()),
            "test_start": str(test.index[0].date()),
            "test_end": str(test.index[-1].date()),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_2020": len(train.loc["2020"]),
            "cutoffs": thresholds,
            "train_sha256": sha256(train.to_csv().encode()).hexdigest(),
        }
    (output / "design.json").write_text(json.dumps(spec, indent=2))


def read_output(path, asset):
    return pd.read_csv(
        path / (asset + ".csv"),
        index_col="date",
        parse_dates=["date", "ml_fit_end", "garch_fit_end"],
        float_precision="round_trip",
    )


def block_counts(n, seed=CFG.seed, block=20, reps=SAMPLES):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (reps, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    return np.array([np.bincount(row, minlength=n) for row in idx], dtype=float)


def interval(values):
    finite = values[np.isfinite(values)]
    if len(finite) < 0.9 * len(values):
        return np.nan, np.nan
    return np.quantile(finite, [0.025, 0.975])


def breakdown(p, asset, period, method, rule, weights, omit=False):
    """Keep the time axis intact when resampling sparse groups of dates."""
    label = p["state_" + rule]
    transition = label.isin(["entering", "leaving"]).to_numpy()
    which = ("omit2020_" if omit else "") + method
    a, b = p[which + "_market"].to_numpy(), p[which + "_history"].to_numpy()
    r = p["return"].to_numpy()
    loss_a, loss_b = pinball(r, a, 0.05), pinball(r, b, 0.05)
    diff = loss_b - loss_a
    groups = {
        "all": np.ones(len(p), bool),
        "transition": transition,
        "stable": ~transition,
    }
    groups.update(
        {k: label.eq(k).to_numpy() for k in ["entering", "leaving", "normal", "high"]}
    )
    if method != "median" or omit or rule not in ("75_5", "ratio"):
        groups = {k: groups[k] for k in ("all", "transition", "stable")}
    rows, sampled, point = [], {}, {}
    for group, mask in groups.items():
        if not mask.any():
            continue
        denom = weights @ mask.astype(float)
        sampled[group] = np.divide(
            weights @ (diff * mask),
            denom,
            out=np.full(len(weights), np.nan),
            where=denom > 0,
        )
        point[group] = diff[mask].mean()
        low, high = interval(sampled[group])
        rows.append(
            {
                "asset": asset,
                "period": period,
                "method": method,
                "rule": rule,
                "omit2020": omit,
                "group": group,
                "n": int(mask.sum()),
                "episodes": int(np.sum(mask & ~np.r_[False, mask[:-1]])),
                "market_hits": int((r[mask] < a[mask]).sum()),
                "history_hits": int((r[mask] < b[mask]).sum()),
                "market_loss": loss_a[mask].mean(),
                "history_loss": loss_b[mask].mean(),
                "delta": point[group],
                "relative_pct": 100 * point[group] / loss_a[mask].mean(),
                "low": low,
                "high": high,
                "valid_draws": int(np.isfinite(sampled[group]).sum()),
            }
        )
    if "transition" in point and "stable" in point:
        contrast = sampled["transition"] - sampled["stable"]
        low, high = interval(contrast)
        rows.append(
            {
                "asset": asset,
                "period": period,
                "method": method,
                "rule": rule,
                "omit2020": omit,
                "group": "transition_minus_stable",
                "delta": point["transition"] - point["stable"],
                "low": low,
                "high": high,
                "valid_draws": int(np.isfinite(contrast).sum()),
            }
        )
    return rows


def evaluate(output):
    rows, scores = [], []
    with threadpool_limits(limits=1):
        for asset in SERIES:
            full = read_output(output, asset)
            for period, p in [
                ("2023-25", full),
                ("2023", full.loc["2023"]),
                ("2024-25", full.loc["2024":]),
            ]:
                weights = block_counts(len(p))
                for m in METHODS + ["median"]:
                    rows.extend(breakdown(p, asset, period, m, "75_5", weights))
                rows.extend(
                    breakdown(p, asset, period, "median", "75_5", weights, True)
                )
                rows.extend(breakdown(p, asset, period, "median", "local_5", weights))
                rows.extend(breakdown(p, asset, period, "median", "ratio", weights))
                for threshold, window in RULES[1:]:
                    rows.extend(
                        breakdown(
                            p, asset, period, "median", f"{threshold}_{window}", weights
                        )
                    )
                transition = p.state_75_5.isin(["entering", "leaving"])
                gated = np.where(transition, p.median_history, p.median_market)
                market = pinball(p["return"], p.median_market, 0.05)
                for name, q in [
                    ("GARCH-t", p.q_base),
                    ("Rolling calibration", p.calibrated),
                    ("Market only", p.median_market),
                    ("History every day", p.median_history),
                    ("History on transitions", gated),
                ]:
                    loss = pinball(p["return"], q, 0.05)
                    low, high = interval(weights @ (loss - market) / len(p))
                    scores.append(
                        {
                            "asset": asset,
                            "period": period,
                            "model": name,
                            "n": len(p),
                            "hits": int((p["return"] < q).sum()),
                            "loss": loss.mean(),
                            "vs_market_pct": 100 * (loss.mean() / market.mean() - 1),
                            "low_vs_market": low,
                            "high_vs_market": high,
                        }
                    )
    pd.DataFrame(rows).to_csv(output / "regime_scores.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "overall.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.cache, args.output)
    evaluate(args.output)
