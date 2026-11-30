import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from hindsight import assert_causal, check_causal


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(1)
    n = 600
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    idx = pd.date_range("2026-01-01", periods=n, freq="min")
    return pd.DataFrame({"close": px, "vol": rng.lognormal(0, 0.3, n)}, index=idx)


# ----- causal features: must pass -------------------------------------------------------
CLEAN = {
    "pct_change": lambda d: d[["close"]].pct_change(),
    "rolling_mean": lambda d: d["close"].rolling(20).mean(),
    "ewm_zscore": lambda d: (d["close"] - d["close"].ewm(span=30).mean()) / d["close"].ewm(span=30).std(),
    "expanding_scaler": lambda d: (d - d.expanding().mean()) / d.expanding().std(),
    "ffill_lag": lambda d: d["vol"].shift(3).ffill(),
    "cumret": lambda d: np.log(d["close"]).diff().cumsum(),
}

# ----- classic leaks: must be caught ----------------------------------------------------
def _sklearn_scaler(d):
    return pd.DataFrame(StandardScaler().fit_transform(d), index=d.index, columns=d.columns)


LEAKY = {
    "shift_minus_1": (lambda d: d["close"].pct_change().shift(-1), 1),
    "shift_minus_5": (lambda d: d["close"].shift(-5), 5),
    "centered_window": (lambda d: d["close"].rolling(11, center=True).mean(), 5),
    "global_zscore": (lambda d: (d["close"] - d["close"].mean()) / d["close"].std(), 1),
    "sklearn_scaler_on_all": (_sklearn_scaler, 1),
    "bfill": (lambda d: d["vol"].where(d["vol"] > d["vol"].quantile(0.9)).bfill(), 1),
    "global_rank": (lambda d: d["close"].rank(pct=True), 1),
    "future_vol_label": (lambda d: d["close"].pct_change().rolling(10).std().shift(-10), 10),
}


@pytest.mark.parametrize("name", CLEAN)
def test_clean_features_pass(df, name):
    assert_causal(CLEAN[name], df)


@pytest.mark.parametrize("name", LEAKY)
def test_leaks_are_caught(df, name):
    fn, horizon = LEAKY[name]
    rep = check_causal(fn, df)
    assert not rep.ok, f"{name} slipped through"
    if name in ("shift_minus_1", "shift_minus_5", "centered_window", "future_vol_label"):
        assert rep.max_lookahead_bars >= horizon, str(rep)


def test_report_names_the_leaky_column(df):
    fn = lambda d: pd.DataFrame({"ok": d["close"].pct_change(), "bad": d["close"].shift(-2)}, index=d.index)
    rep = check_causal(fn, df)
    assert [v.column for v in rep.violations] == ["bad"]
    assert "bad" in str(rep)


def test_horizon_is_exact_for_shift(df):
    rep = check_causal(lambda d: d["close"].shift(-7), df, n_trials=8)
    assert rep.max_lookahead_bars == 7


def test_wrong_length_rejected(df):
    with pytest.raises(ValueError):
        check_causal(lambda d: d["close"].iloc[1:], df)


def test_assert_causal_raises_with_report(df):
    with pytest.raises(AssertionError, match="LOOK-AHEAD DETECTED"):
        assert_causal(lambda d: d["close"].shift(-1), df)
