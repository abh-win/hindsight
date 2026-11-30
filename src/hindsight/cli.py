"""hindsight check path/to/features.py:func data.parquet|csv [--index-col ts] [--trials 12]"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from .leak import check_causal


def _load_fn(spec: str):
    path, _, name = spec.partition(":")
    if not name:
        raise SystemExit("function spec must look like file.py:function")
    mod_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    mod_spec.loader.exec_module(mod)
    return getattr(mod, name)


def _load_data(path: str, index_col: str | None) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if index_col:
        df = df.set_index(index_col)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hindsight")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="fuzz a feature/signal function for look-ahead bias")
    c.add_argument("fn", help="file.py:function taking and returning a DataFrame")
    c.add_argument("data", help="csv or parquet file")
    c.add_argument("--index-col")
    c.add_argument("--trials", type=int, default=12)
    c.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep = check_causal(_load_fn(a.fn), _load_data(a.data, a.index_col), n_trials=a.trials, seed=a.seed)
    print(rep)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
