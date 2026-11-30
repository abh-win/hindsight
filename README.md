# hindsight

**Catch look-ahead bias in quant and ML research code before it costs money, and backtest it fast.**

Look-ahead bias is the most common reason a backtest "works" and live trading does not. It hides in
`rolling(center=True)`, `bfill()`, a scaler fitted on the full sample, a `shift(-1)` left in a feature
pipeline. `hindsight` finds it with a black-box test that needs no knowledge of how your code is written.

```python
from hindsight import check_causal
print(check_causal(build_features, df))
```
```
LOOK-AHEAD DETECTED in 3 output column(s) (>= 19999 future bar(s) used):
  - ofi_z: row 2026-10-17 19:17:56 changed when future data was removed (8/8 trials, >= 19999 bars ahead)
  - imb_sparse: row 2026-10-17 20:13:28 changed when future data was removed (5/8 trials, >= 85 bars ahead)
  - smooth_dev: row 2026-10-17 20:03:29 changed when future data was removed (8/8 trials, >= 5 bars ahead)
```

## How it works

A feature function `f` is causal if row `t` of `f(data)` depends only on rows `<= t`. Two tests:

1. **Truncation.** `f(data[:t+1])` must equal `f(data)[:t+1]`. Deleting the future cannot change the past.
2. **Perturbation.** Replace `data[t+1:]` with bootstrapped noise. Rows `<= t` must not move.

It runs both at the last bar (where `shift(-k)` leaks are strongest) and at random cut points, and
reports the leaking column, the first row that changed, and a lower bound on how many future bars were
used. Works for any `DataFrame -> DataFrame/Series` function: pandas, sklearn scalers, custom code.

## Worked example: a model that prints money (`examples/leaky_ml_demo.py`)

LightGBM predicts the next-10-second return on 1-second Binance book data (4 pairs, walk-forward split,
out-of-sample only). Three innocent-looking feature bugs inflate it:

| out-of-sample annualised Sharpe | 0 bp cost | 0.5 bp cost |
|---|---|---|
| leaky features | 1127 | **+417** |
| clean features (same model, bugs fixed) | 438 | **-185** |

`hindsight` flags all three bugs and passes the fixed code. Plot: `results/leaky_vs_clean.png`.
(The 0.5 bp cost is deliberately optimistic. The honest model has real but untradeable book-imbalance
signal, which is why it earns before costs and loses after.)

## Fast backtester (C++ core, pybind11)

```python
from hindsight import backtest, sweep_ma_crossover
res = backtest(prices_df, weights_df, cost_bps=5, borrow_bps_per_bar=0.1)
res.stats()          # sharpe, ann_return, ann_vol, max_drawdown, turnover_per_bar
grid = sweep_ma_crossover(px, fasts=range(2, 102), slows=range(50, 550, 5), cost_bps=2)
```

* **Safe by construction.** A weight computed at bar `t` earns the `t -> t+1` return, never its own
  bar's (tested: a perfect-foresight same-bar signal earns |Sharpe| < 1).
* **Drift-aware costs.** Turnover is measured against weights drifted by price moves, with optional
  short-borrow financing. Verified against an independent Python reference to 1e-12.
* **Parameter sweeps.** O(1) moving averages from prefix sums, multi-threaded.

Benchmarks (`python benchmarks/bench.py`, 12 threads, i5-class laptop):

| task | hindsight | baseline | speed-up |
|---|---|---|---|
| 1M bars x 50 assets, costs on | 0.28 s | 1.18 s pandas, 0.35 s numpy (no drift) | 4.2x pandas, 1.2x numpy |
| 9,703-config MA grid on 1M bars | 4.3 s | 393 s pandas (extrapolated from one run) | 91x |
| single MA-crossover, 100k bars | 0.6 ms | 5.3 s backtrader | not like-for-like: backtrader is a full event-driven broker simulator |

The plain-portfolio kernel is memory-bound, so numpy is close. The wins are the grid search and
correct drift/borrow accounting at no extra cost.

## CLI and CI

```bash
hindsight check research/features.py:build_features data/sample.parquet --index-col ts
```
Exit code 1 on look-ahead, so it can gate a CI job (see `.github/workflows/ci.yml`).
`assert_causal(fn, df)` works inside pytest, and `@causal(df)` fuzzes a function on first call.

## Install and test

```bash
pip install -e ".[dev]" && pytest        # 24 tests: 14 leak patterns, engine vs reference, CLI
```
Tests cover 6 causal features that must pass, 8 classic leaks that must be caught (`shift(-k)`,
centered windows, global z-score, sklearn scaler on all data, `bfill`, global rank, future-window labels),
exact horizon recovery, and the engine against an independent reference implementation.
