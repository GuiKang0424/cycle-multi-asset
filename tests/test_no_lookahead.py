"""Ensure truncating future data does not change signals at T."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factors.compute import compute_factor_scores


def _fake_prices(codes: list[str], dates: pd.DatetimeIndex) -> dict:
    import numpy as np

    n = len(dates)
    data = {}
    for i, c in enumerate(codes):
        close = pd.Series(10 + np.arange(n) * 0.01 + i * 0.1, index=dates)
        data[c] = close
    close_w = pd.DataFrame(data)
    return {
        "close": close_w,
        "high": close_w * 1.01,
        "low": close_w * 0.99,
        "volume": pd.DataFrame(1e6, index=dates, columns=codes),
        "amount": close_w * 1e6,
    }


def test_factor_scores_no_lookahead():
    dates = pd.bdate_range("2023-01-01", periods=300)
    codes = ["600000", "600519", "000001"]
    prices = _fake_prices(codes, dates)
    as_of = dates[200]
    cfg = {"risk": {"breakout_lookback": 55, "volume_ratio_min": 1.2}}

    s1 = compute_factor_scores(prices, as_of, None, cfg)
    truncated = {k: v.loc[v.index <= as_of] for k, v in prices.items()}
    future = {k: v.loc[v.index <= dates[-1]] for k, v in prices.items()}
    s2 = compute_factor_scores(truncated, as_of, None, cfg)
    s3 = compute_factor_scores(future, as_of, None, cfg)

    assert s1["score_left"].equals(s2["score_left"])
    assert s1["score_right"].equals(s3["score_right"])


if __name__ == "__main__":
    test_factor_scores_no_lookahead()
    print("ok")
