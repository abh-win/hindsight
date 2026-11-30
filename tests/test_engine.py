import numpy as np
import pandas as pd

from hindsight import backtest, sweep_ma_crossover


def ref_backtest(P, W, cost_bps, borrow_bps):
    """Straightforward Python reference, written independently of the C++ kernel."""
    T, N = P.shape
    c, b = cost_bps * 1e-4, borrow_bps * 1e-4
    net, gross, turn = np.zeros(T), np.zeros(T), np.zeros(T)
    drift = np.zeros(N)
    prev_r, prev_short = 0.0, 0.0
    for t in range(T):
        w = np.nan_to_num(W[t])
        traded = np.abs(w - drift).sum()
        gross[t] = prev_r
        net[t] = prev_r - prev_short * b - c * traded
        turn[t] = traded
        if t + 1 < T:
            rets = P[t + 1] / P[t] - 1.0
            r = float(w @ rets)
            drift = w * (1 + rets) / (1 + r)
            prev_r, prev_short = r, -w[w < 0].sum()
    return net, gross, turn


def make(T=500, N=6, seed=0):
    rng = np.random.default_rng(seed)
    P = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    W = rng.normal(0, 0.3, (T, N))
    W[rng.random((T, N)) < 0.1] = np.nan
    return P, W


def test_matches_reference_with_costs_and_borrow():
    P, W = make()
    r = backtest(P, W, cost_bps=7.5, borrow_bps_per_bar=0.3)
    net, gross, turn = ref_backtest(P, W, 7.5, 0.3)
    np.testing.assert_allclose(r.net_returns.to_numpy(), net, atol=1e-12)
    np.testing.assert_allclose(r.gross_returns.to_numpy(), gross, atol=1e-12)
    np.testing.assert_allclose(r.turnover.to_numpy(), turn, atol=1e-12)


def test_weight_cannot_earn_its_own_bar():
    """A perfect-foresight weight (sign of the same-bar return) must NOT print money:
    bar t's weight only earns the t -> t+1 return."""
    rng = np.random.default_rng(3)
    P = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (4000, 1)), axis=0))
    ret = np.r_[0, P[1:, 0] / P[:-1, 0] - 1]
    peeking = np.sign(ret)[:, None]                 # uses return of bar t to size bar t
    r = backtest(P, peeking)
    assert abs(r.stats()["sharpe"]) < 1.0           # would be enormous if same-bar PnL leaked


def test_costs_only_reduce_pnl():
    P, W = make(seed=4)
    free = backtest(P, W).stats()["total_return"]
    paid = backtest(P, W, cost_bps=10).stats()["total_return"]
    assert paid < free


def test_single_asset_buy_and_hold():
    P = np.array([[100.0], [110.0], [99.0]])
    r = backtest(P, np.ones((3, 1)))
    np.testing.assert_allclose(r.equity.to_numpy()[-1], 0.99, atol=1e-12)


def test_sweep_matches_pandas_bruteforce():
    rng = np.random.default_rng(5)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 3000))))
    fasts, slows = [3, 10, 25], [30, 60, 120]
    grid = sweep_ma_crossover(px.to_numpy(), fasts, slows, cost_bps=2.0, bars_per_year=252.0)
    for f in fasts:
        for s in slows:
            sig = (px.rolling(f).mean() > px.rolling(s).mean()).astype(float)
            pos = sig.iloc[s - 1:]
            ret = px.pct_change().shift(-1).iloc[s - 1:-1]
            pos = pos.iloc[:-1]
            flips = pos.diff().abs().fillna(pos.iloc[0] * 1.0)
            pnl = pos * ret - 2e-4 * flips
            sharpe = pnl.mean() / pnl.std(ddof=0) * np.sqrt(252)
            assert abs(grid.loc[f, s] - sharpe) < 1e-6, (f, s, grid.loc[f, s], sharpe)
