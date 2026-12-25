# Forecasting one-day tail risk with GARCH and machine learning

[One-page report](report/research-note.pdf) · [Executed notebook](notebooks/backtest.ipynb) · [Python backtest](varlearn/regimes.py) · [Results](results/overall.csv)

When a market falls below its forecast risk threshold, does that miss help predict tomorrow's downside? I tested seven quantile models on the S&P 500 and Nasdaq Composite, using the same dates and algorithms with and without past Value at Risk (VaR) breaches.

**Adding breach history reduced the ensemble's loss by 0.60% on the S&P 500 and raised it by 0.73% on Nasdaq.** Four of seven individual models improved on the S&P 500. All seven did worse on Nasdaq.

![Change in pinball loss for seven models and their median. Lower is better. The effect of breach history varies by index.](report/feature-effect.png)

## How the backtest works

| Stage | Dates | What happens |
|---|---|---|
| Warm-up | Dec 2016 – Mar 2019 | Align closing prices, compute daily log returns and build a history of one-step forecasts. |
| Train | Apr 2019 – Dec 2022 | Fit models separately for each index on 947 dates, including all 253 trading sessions in 2020. |
| Test | Jan 2023 – Dec 2025 | Freeze the ML fits. Update the inputs and GARCH volatility daily for 752 forecasts per index. |

1. **Forecast the lower tail.** A rolling Student-t GARCH(1,1) estimates the fifth percentile of next-day returns. I refit the parameters every 20 sessions on the previous 500 returns. A return below the forecast is a breach.
2. **Learn a correction.** Each model estimates the fifth percentile of the standardized error `(return − GARCH forecast) / volatility`. I multiply its prediction by forecast volatility and add it to the GARCH forecast.
3. **Change one feature set.** The first fit uses ten inputs including recent returns, volatility, drawdown and the GARCH estimates. The second adds nine features describing earlier GARCH breaches, including their frequency, timing, streaks and severity. [Feature construction](varlearn/features.py) and [timing tests](tests/test_timing.py) show how today's outcome stays out of today's predictors.
4. **Compare like with like.** I take the daily median across the seven models for each feature set. This avoids choosing a winner on the test sample. I compare mean pinball loss and breach rates on paired dates, with 2,000 circular block bootstrap draws using 20-session blocks.

The seven estimators are L1-regularized linear quantile regression, nearest neighbors, additive splines, an approximate RBF kernel, histogram gradient boosting, a quantile forest and a feedforward neural network. See [model implementations](varlearn/learners.py), [nonlinear estimators](varlearn/nonlinear.py) and [settings](results/design.json).

## What the forecasts got right and wrong

Lower pinball loss means a more accurate quantile forecast. For calibration, the breach rate should be near 5%. Compare losses within each index because the two return series have different scales.

| Forecast, 2023–2025 | S&P 500 loss | Breach rate | Nasdaq loss | Breach rate |
|---|---:|---:|---:|---:|
| GARCH-t | 0.10985 | 6.78% | 0.15021 | 6.91% |
| Rolling calibration | 0.11025 | 5.32% | 0.15000 | 5.32% |
| Market-only ensemble | 0.10963 | 3.86% | **0.14825** | 4.39% |
| Ensemble with history | **0.10898** | 3.72% | 0.14934 | 4.79% |

On Nasdaq the extra features brought the breach rate closer to 5% while increasing loss. Counting breaches misses how far returns fall below the threshold. In 2023 alone, GARCH-t beat both ensembles on loss for both indices. Each ensemble recorded just five S&P breaches and three Nasdaq breaches against an expected 12.5 per index.

### Does history help when volatility changes?

I flagged the day trailing 21-session volatility crossed its training-set 75th percentile in either direction and the next four sessions. The rule flagged only 10 S&P sessions and 26 Nasdaq sessions, all after 2023. Switching to the history model only on flagged days changed full-period loss by −0.06% and +0.27%, respectively.

**My choice would be to keep the market-only ensemble and use breach history to monitor calibration.** The benefit varied by market and the transition sample was small. The [detailed scores](results/regime_scores.csv) include alternate thresholds, a fit excluding 2020 and exploratory rules. These comparisons use the same test period.

## Run the project

The [notebook](notebooks/backtest.ipynb) works offline with NumPy, pandas and Jupyter. It uses a synthetic shock to check feature timing, then analyzes the published aggregate results. To rebuild the figure, run `python scripts/plot_results.py` with pandas and Matplotlib installed.

For the full study, use Python 3.12 in a virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m varlearn.regimes --cache .market-cache --output runs/replication
python -m varlearn.verify --cache .market-cache --output runs/replication
```

The backtest downloads [S&P 500](https://fred.stlouisfed.org/series/SP500) and [Nasdaq Composite](https://fred.stlouisfed.org/series/NASDAQCOM) closing prices from FRED. It stores inputs and daily forecasts locally. Use a fresh output directory for each run. The verification step checks forecast timing, regime assignments and paired loss differences against the cached inputs.

FRED's S&P 500 history rolls forward. If the full December 30, 2016 through December 31, 2025 window is unavailable, supply archived FRED-format files in `.market-cache/` named `SP500_regime.csv` and `NASDAQCOM_regime.csv`. Each needs a date column followed by the series ID column. [Run metadata](results/design.json) records source URLs, input checksums and split dates. Raw market data is excluded.

---

Juntao Mei · This project extends my [master's thesis on dependence in VaR breaches](https://github.com/JTMei/var-dependence-backtesting) from backtesting to forecasting.
