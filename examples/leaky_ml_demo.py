"""A model that 'prints money' because of three innocent-looking feature bugs, and the one-line check that catches it.

Data: 1-second top-of-book mid prices for 4 Binance USDT pairs (50k seconds each).
Task: predict the sign of the next-10-second return with LightGBM, trade it, walk-forward split.
"""
import glob
import os
import sys

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hindsight import backtest, check_causal

DATA = os.path.expanduser("~/Projects/Optimal Market Making/data/processed/*.seconds.parquet")
H = 10                      # prediction horizon, seconds
BARS_PER_YEAR = 365 * 24 * 3600


def leaky_features(d: pd.DataFrame) -> pd.DataFrame:
    mid = d["mid"]
    f = pd.DataFrame(index=d.index)
    # BUG 1: centered window (a "smoother" that peeks 5s ahead)
    f["smooth_dev"] = mid.rolling(11, center=True).mean() / mid - 1
    # BUG 2: z-score using whole-sample mean/std
    f["ofi_z"] = (d["ofi1"] - d["ofi1"].mean()) / d["ofi1"].std()
    # BUG 3: back-fill of a sparse signal
    f["imb_sparse"] = d["imb_1"].where(d["imb_1"].abs() > 0.8).bfill()
    f["imb"] = d["imb_1"]
    return f


def clean_features(d: pd.DataFrame) -> pd.DataFrame:
    mid = d["mid"]
    f = pd.DataFrame(index=d.index)
    f["smooth_dev"] = mid.rolling(11).mean() / mid - 1
    f["ofi_z"] = (d["ofi1"] - d["ofi1"].expanding(100).mean()) / d["ofi1"].expanding(100).std()
    f["imb_sparse"] = d["imb_1"].where(d["imb_1"].abs() > 0.8).ffill()
    f["imb"] = d["imb_1"]
    return f


def run(feature_fn, frames, cost_bps=0.0):
    rets, curves = [], {}
    for sym, d in frames.items():
        X = feature_fn(d)
        y = (d["mid"].shift(-H) / d["mid"] - 1 > 0).astype(int)   # label may look ahead; features may not
        ok = X.notna().all(axis=1) & d["mid"].shift(-H).notna()
        cut = int(len(d) * 0.6)
        tr, te = ok & (np.arange(len(d)) < cut - H), ok & (np.arange(len(d)) >= cut)
        m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, verbose=-1)
        m.fit(X[tr], y[tr])
        p = pd.Series(0.0, index=d.index)
        p[te] = m.predict_proba(X[te])[:, 1] - 0.5
        w = np.sign(p).where(p.abs() > 0.02, 0.0)
        r = backtest(d[["mid"]], w.to_frame(), cost_bps=cost_bps, bars_per_year=BARS_PER_YEAR)
        rets.append(r.net_returns.iloc[cut:])
        curves[sym] = r.stats()
    port = pd.concat(rets, axis=1).mean(axis=1)
    sharpe = port.mean() / port.std() * np.sqrt(BARS_PER_YEAR)
    return sharpe, port, curves


def main():
    frames = {}
    for f in sorted(glob.glob(DATA)):
        d = pd.read_parquet(f)
        d.index = pd.to_datetime(d["sec"], unit="s")
        frames[os.path.basename(f).split(".")[0]] = d[["mid", "ofi1", "imb_1"]].copy()

    lines = []
    COST = 0.5   # bps per unit traded, deliberately optimistic (maker-rebate-like)
    lines.append(f"{'out-of-sample annualised Sharpe':34s}{'0 bp cost':>12s}{COST:>8.1f} bp cost")
    res = {}
    for name, fn in (("leaky features", leaky_features), ("clean features", clean_features)):
        s0, _, _ = run(fn, frames, 0.0)
        s1, r1, _ = run(fn, frames, COST)
        res[name] = (s1, r1)
        lines.append(f"{name:34s}{s0:12.1f}{s1:16.1f}")
    lines.append("")
    sh_leak, r_leak = res["leaky features"]
    sh_clean, r_clean = res["clean features"]
    sample = next(iter(frames.values())).iloc[:20000]
    lines.append("$ hindsight check on leaky_features:")
    lines.append(str(check_causal(leaky_features, sample, n_trials=8)))
    lines.append("\n$ hindsight check on clean_features:")
    lines.append(str(check_causal(clean_features, sample, n_trials=8)))
    text = "\n".join(lines)
    print(text)
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    open(os.path.join(out, "demo.txt"), "w").write(text + "\n")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    (1 + r_leak).cumprod().plot(ax=ax, label=f"leaky features (Sharpe {sh_leak:.0f})", color="#c0392b")
    (1 + r_clean).cumprod().plot(ax=ax, label=f"clean features (Sharpe {sh_clean:.1f})", color="#2c3e50")
    ax.set_title("Same model, same data: only the feature code differs")
    ax.set_ylabel("equity, 0.5 bp cost, 4 pairs equal-weight"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "leaky_vs_clean.png"), dpi=140)


if __name__ == "__main__":
    sys.exit(main())
