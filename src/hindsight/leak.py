"""Look-ahead-bias fuzzer.

A feature/signal function f is *causal* if row t of f(data) depends only on rows <= t of data.
Two black-box tests, both needing no knowledge of how f is written:

1. truncation: f(data[:t+1]) must equal f(data)[:t+1] (the past cannot change when the future
   is deleted; catches shift(-k), centered windows, bfill, whole-sample scalers, ...);
2. perturbation: replacing data[t+1:] with bootstrapped noise must leave f(data)[:t+1]
   untouched (catches dependence on the future that truncation can miss, e.g. NaN-padding quirks).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Violation:
    column: str
    first_bad_row: object        # index label of the earliest row that changed
    trials_failed: int
    max_lookahead_bars: int      # lower bound on how many future bars the row used
    kind: str                    # "truncation" or "perturbation"
    example: str = ""


@dataclass
class LeakReport:
    ok: bool
    n_trials: int
    violations: list[Violation] = field(default_factory=list)

    @property
    def max_lookahead_bars(self) -> int:
        return max((v.max_lookahead_bars for v in self.violations), default=0)

    def __bool__(self) -> bool:
        return self.ok

    def __str__(self) -> str:
        if self.ok:
            return f"CAUSAL: no look-ahead found in {self.n_trials} trials"
        lines = [f"LOOK-AHEAD DETECTED in {len(self.violations)} output column(s) "
                 f"(>= {self.max_lookahead_bars} future bar(s) used):"]
        for v in sorted(self.violations, key=lambda v: -v.max_lookahead_bars):
            lines.append(f"  - {v.column}: row {v.first_bad_row} changed when future data was "
                         f"{'removed' if v.kind == 'truncation' else 'perturbed'} "
                         f"({v.trials_failed}/{self.n_trials} trials, >= {v.max_lookahead_bars} bars ahead)"
                         + (f"  [{v.example}]" if v.example else ""))
        return "\n".join(lines)


def _as_frame(x) -> pd.DataFrame:
    if isinstance(x, pd.Series):
        return x.to_frame(x.name if x.name is not None else "value")
    if isinstance(x, pd.DataFrame):
        return x
    return pd.DataFrame(np.asarray(x))


def _diff_rows(a: pd.DataFrame, b: pd.DataFrame, rtol: float, atol: float) -> pd.DataFrame:
    """Boolean frame, True where a and b disagree (NaN == NaN)."""
    a, b = a.reindex(b.index), b
    an, bn = a.isna().to_numpy(), b.isna().to_numpy()
    av, bv = a.to_numpy(dtype=float, na_value=np.nan), b.to_numpy(dtype=float, na_value=np.nan)
    close = np.isclose(av, bv, rtol=rtol, atol=atol, equal_nan=True)
    return pd.DataFrame((~close) | (an != bn), index=b.index, columns=b.columns)


def _bootstrap_future(data: pd.DataFrame, t: int, rng: np.random.Generator) -> pd.DataFrame:
    """Replace rows after position t with rows resampled from the past (keeps dtypes/ranges)."""
    out = data.copy()
    n_future = len(data) - (t + 1)
    if n_future <= 0:
        return out
    src = rng.integers(0, t + 1, size=n_future)
    fut = data.iloc[src].copy()
    for col in fut.columns:  # nudge so a copy of a past value is never an exact tie
        if pd.api.types.is_float_dtype(fut[col]):
            fut[col] = fut[col].to_numpy() * (1 + rng.normal(0, 0.05, n_future))
    fut.index = data.index[t + 1:]
    out.iloc[t + 1:] = fut.to_numpy()
    return out


def check_causal(fn: Callable[[pd.DataFrame], pd.DataFrame | pd.Series], data: pd.DataFrame,
                 n_trials: int = 12, min_history: int | None = None, seed: int = 0,
                 rtol: float = 1e-7, atol: float = 1e-9, perturb: bool = True) -> LeakReport:
    """Fuzz `fn` for look-ahead bias. `fn` maps a DataFrame to features/signals aligned to its rows."""
    rng = np.random.default_rng(seed)
    n = len(data)
    lo = min_history if min_history is not None else max(10, n // 10)
    if n < lo + 5:
        raise ValueError("data too short for the requested min_history")
    full = _as_frame(fn(data.copy()))
    if len(full) != n:
        raise ValueError("fn must return one output row per input row")
    # always probe the tail (shift(-1)-style leaks are strongest there) plus random cut points
    cuts = sorted({n - 2, *rng.integers(lo, n - 1, size=max(0, n_trials - 1)).tolist()})[:n_trials]
    found: dict[tuple[str, str], Violation] = {}

    def record(kind: str, cut: int, bad: pd.DataFrame) -> None:
        for col in bad.columns[bad.any(axis=0).to_numpy()]:
            rows = np.flatnonzero(bad[col].to_numpy())
            first = int(rows[0])
            horizon = cut - first + 1
            key = (str(col), kind)
            v = found.setdefault(key, Violation(str(col), full.index[first], 0, horizon, kind))
            v.trials_failed += 1
            if first < full.index.get_loc(v.first_bad_row):
                v.first_bad_row = full.index[first]
            v.max_lookahead_bars = max(v.max_lookahead_bars, horizon)

    for cut in cuts:
        trunc = _as_frame(fn(data.iloc[:cut + 1].copy()))
        record("truncation", cut, _diff_rows(full.iloc[:cut + 1], trunc, rtol, atol))
        if perturb:
            alt = _as_frame(fn(_bootstrap_future(data, cut, rng)))
            record("perturbation", cut, _diff_rows(alt.iloc[:cut + 1], full.iloc[:cut + 1], rtol, atol))

    # merge per column (a column flagged by both tests is reported once, at the larger horizon)
    merged: dict[str, Violation] = {}
    for (col, _), v in found.items():
        if col not in merged or v.max_lookahead_bars > merged[col].max_lookahead_bars:
            merged[col] = v
    return LeakReport(ok=not merged, n_trials=len(cuts), violations=list(merged.values()))


def assert_causal(fn, data, **kw) -> None:
    """pytest-friendly: raises AssertionError with the full report if `fn` looks ahead."""
    rep = check_causal(fn, data, **kw)
    if not rep.ok:
        raise AssertionError(str(rep))


def causal(data: pd.DataFrame, **kw):
    """Decorator: the wrapped feature function is fuzzed once, on first call."""
    def deco(fn):
        checked = {"done": False}

        @functools.wraps(fn)
        def wrapper(df, *a, **k):
            if not checked["done"]:
                checked["done"] = True
                assert_causal(lambda d: fn(d, *a, **k), data, **kw)
            return fn(df, *a, **k)
        return wrapper
    return deco
