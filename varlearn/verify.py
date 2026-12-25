"""Audit the regime study against the locally cached FRED inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from varlearn.regimes import (
    CFG,
    METHODS,
    RULES,
    START,
    pinball,
    prices,
    read_output,
)

parser = argparse.ArgumentParser()
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path("runs/replication"))
args = parser.parse_args()
r, sources, excluded = prices(args.cache)
spec = json.loads((args.output / "design.json").read_text())
assert sources == spec["sources"] and excluded == spec["removed_unmatched_dates"]
scores = pd.read_csv(args.output / "regime_scores.csv")
for name, series in r.items():
    p = read_output(args.output, name)
    v = series.shift(1).rolling(21).std().iloc[CFG.garch_window + CFG.feature_window :]
    train = v[v.index < START]
    assert len(train) == 947 and len(train.loc["2020"]) == 253
    assert p.index.equals(v.loc[START:].index) and len(p.loc["2023"]) == 250
    assert (p.ml_fit_end == train.index[-1]).all() and (p.garch_fit_end < p.index).all()
    np.testing.assert_allclose(p["return"], series.loc[p.index], atol=1e-10)
    np.testing.assert_allclose(p.vol_21, v.loc[p.index], atol=1e-10)
    for pct, days in RULES:
        threshold = train.quantile(pct / 100)
        high = v > threshold
        recent = high.diff().fillna(False).rolling(days).sum() > 0
        expected = np.select(
            [high & recent, recent, high],
            ["entering", "leaving", "high"],
            default="normal",
        )
        np.testing.assert_array_equal(p[f"state_{pct}_{days}"], expected[-len(p) :])
    np.testing.assert_allclose(
        p.local_cutoff, v.rolling(252).quantile(0.75).shift(1).loc[p.index]
    )
    ratio = (v / v.shift(21)).loc[p.index]
    np.testing.assert_array_equal(
        p.state_ratio,
        np.select(
            [ratio >= 1.5, ratio <= 2 / 3], ["entering", "leaving"], default="normal"
        ),
    )
    for variant in ("market", "history"):
        np.testing.assert_allclose(
            p["median_" + variant],
            np.median(p[[m + "_" + variant for m in METHODS]].values, axis=1),
        )
    for row in scores[scores.asset.eq(name)].itertuples():
        t = (
            p
            if row.period == "2023-25"
            else p.loc["2023"]
            if row.period == "2023"
            else p.loc["2024":]
        )
        state = t["state_" + row.rule]
        transition = state.isin(["entering", "leaving"])
        key = ("omit2020_" if row.omit2020 else "") + row.method
        a = pinball(t["return"], t[key + "_market"], 0.05)
        b = pinball(t["return"], t[key + "_history"], 0.05)
        if row.group == "transition_minus_stable":
            delta = (b - a)[transition].mean() - (b - a)[~transition].mean()
        else:
            mask = {
                "all": np.ones(len(t), bool),
                "transition": transition,
                "stable": ~transition,
            }.get(row.group, state.eq(row.group))
            assert mask.sum() == row.n
            delta = b[mask].mean() - a[mask].mean()
            np.testing.assert_allclose(
                row.relative_pct, 100 * delta / a[mask].mean(), atol=1e-9
            )
        np.testing.assert_allclose(row.delta, delta, atol=1e-10)
    print(name, "verified", len(p), "test dates and all group loss differences")
