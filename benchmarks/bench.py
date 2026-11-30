"""Reproduce with: python benchmarks/bench.py  (prints the tables used in the README)."""
import json
import os
import time

import numpy as np
import pandas as pd

from hindsight import backtest, sweep_ma_crossover

rng = np.random.default_rng(0)
out = {"cpu_threads": os.cpu_count()}


def best_of(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


# 1. multi-asset portfolio backtest: 1,000,000 bars x 50 assets, costs on
T, N = 1_000_000, 50
P = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, (T, N)), axis=0))
W = rng.normal(0, 1 / N, (T, N))
t_cpp = best_of(lambda: backtest(P, W, cost_bps=5.0))


def numpy_vectorised():
    ret = P[1:] / P[:-1] - 1.0
    gross = (W[:-1] * ret).sum(axis=1)
    turn = np.abs(np.diff(W, axis=0)).sum(axis=1)  # ignores weight drift
    return gross - 5e-4 * turn


def pandas_vectorised():
    px, w = pd.DataFrame(P), pd.DataFrame(W)
    ret = px.pct_change()
    gross = (w.shift(1) * ret).sum(axis=1)
    return gross - 5e-4 * w.diff().abs().sum(axis=1)


t_np = best_of(numpy_vectorised)
t_pd = best_of(pandas_vectorised, reps=2)
out["portfolio"] = {"bars": T, "assets": N, "hindsight_s": t_cpp, "numpy_s": t_np, "pandas_s": t_pd}

# 2. MA-crossover grid search: 100 x 100 (fast, slow) grid on 1M bars
price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 1_000_000)))
fasts, slows = np.arange(2, 102), np.arange(50, 550, 5)
t_sweep = best_of(lambda: sweep_ma_crossover(price, fasts, slows, cost_bps=2.0), reps=2)
valid = int((fasts[:, None] < slows[None, :]).sum())
# one pandas configuration, timed on 1M bars, extrapolated to the grid
s = pd.Series(price)
def one_pandas():
    sig = (s.rolling(20).mean() > s.rolling(200).mean()).astype(float)
    pnl = sig.shift(1) * s.pct_change() - 2e-4 * sig.diff().abs()
    return pnl.mean() / pnl.std()
t_one = best_of(one_pandas, reps=2)
out["sweep"] = {"bars": len(price), "configs": valid, "hindsight_s": t_sweep,
                "pandas_per_config_s": t_one, "pandas_extrapolated_s": t_one * valid}

# 3. event-driven comparison on one strategy: backtrader, 100,000 bars
try:
    import backtrader as bt
    n = 100_000
    px = pd.DataFrame({"open": price[:n], "high": price[:n], "low": price[:n], "close": price[:n],
                       "volume": 1.0}, index=pd.date_range("2020-01-01", periods=n, freq="min"))

    class Cross(bt.Strategy):
        def __init__(self):
            self.f = bt.ind.SMA(period=20); self.s = bt.ind.SMA(period=200)
            self.cross = bt.ind.CrossOver(self.f, self.s)
        def next(self):
            if self.cross > 0 and not self.position: self.buy()
            elif self.cross < 0 and self.position: self.close()

    def run_bt():
        c = bt.Cerebro(stdstats=False); c.adddata(bt.feeds.PandasData(dataname=px)); c.addstrategy(Cross)
        c.broker.setcash(1e6); c.run()
    t_bt = best_of(run_bt, reps=1)
    t_h = best_of(lambda: sweep_ma_crossover(price[:n], [20], [200], cost_bps=2.0), reps=5)
    out["backtrader"] = {"bars": n, "backtrader_s": t_bt, "hindsight_s": t_h}
except ImportError:
    pass

print(json.dumps(out, indent=2))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "results.json"), "w"), indent=2)
