"""Fast portfolio backtester. Positions are shifted by construction: a weight computed with
information up to bar t earns the return from t to t+1, never the return of bar t."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import _core


@dataclass
class BacktestResult:
    net_returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    bars_per_year: float

    @property
    def equity(self) -> pd.Series:
        return (1.0 + self.net_returns).cumprod()

    def stats(self) -> dict:
        r = self.net_returns.to_numpy()
        sd = r.std()
        eq = self.equity.to_numpy()
        peak = np.maximum.accumulate(eq)
        return {
            "sharpe": float(r.mean() / sd * np.sqrt(self.bars_per_year)) if sd > 0 else float("nan"),
            "ann_return": float(r.mean() * self.bars_per_year),
            "ann_vol": float(sd * np.sqrt(self.bars_per_year)),
            "max_drawdown": float((eq / peak - 1.0).min()),
            "turnover_per_bar": float(self.turnover.mean()),
            "total_return": float(eq[-1] - 1.0),
        }


def backtest(prices, weights, cost_bps: float = 0.0, borrow_bps_per_bar: float = 0.0,
             bars_per_year: float = 252.0) -> BacktestResult:
    """prices, weights: DataFrames (or 2-D arrays) with identical shape; weights as fraction of equity."""
    index = prices.index if isinstance(prices, (pd.DataFrame, pd.Series)) else None
    P = np.ascontiguousarray(np.asarray(prices, dtype=float).reshape(len(prices), -1))
    W = np.ascontiguousarray(np.asarray(weights, dtype=float).reshape(len(weights), -1))
    net, gross, turn = _core.backtest(P, W, cost_bps, borrow_bps_per_bar)
    mk = lambda a, name: pd.Series(a, index=index, name=name)  # noqa: E731
    return BacktestResult(mk(net, "net"), mk(gross, "gross"), mk(turn, "turnover"), bars_per_year)


def sweep_ma_crossover(price, fasts, slows, cost_bps: float = 0.0, bars_per_year: float = 252.0,
                       n_threads: int = 0) -> pd.DataFrame:
    """Sharpe grid for a long/flat SMA crossover over every (fast, slow) pair, multi-threaded."""
    import os
    fasts = np.asarray(fasts, dtype=np.int64)
    slows = np.asarray(slows, dtype=np.int64)
    out = _core.sweep_ma(np.ascontiguousarray(np.asarray(price, dtype=float)), fasts, slows,
                         cost_bps, bars_per_year, n_threads or (os.cpu_count() or 1))
    return pd.DataFrame(out, index=pd.Index(fasts, name="fast"), columns=pd.Index(slows, name="slow"))
