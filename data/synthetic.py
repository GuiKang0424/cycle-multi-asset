"""Synthetic market data for offline backtest / CI."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_bundle(
    start: str = "2020-01-01",
    end: str = "2024-06-30",
    n_stocks: int = 40,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    index_close = 3000 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    index_df = pd.DataFrame(
        {
            "date": dates,
            "open": index_close * 0.999,
            "high": index_close * 1.005,
            "low": index_close * 0.995,
            "close": index_close,
            "volume": rng.integers(1e8, 5e8, n),
        }
    )

    bond_close = 100 * np.cumprod(1 + rng.normal(0.00005, 0.002, n))
    bond_df = pd.DataFrame(
        {
            "date": dates,
            "open": bond_close,
            "high": bond_close * 1.001,
            "low": bond_close * 0.999,
            "close": bond_close,
            "volume": rng.integers(1e6, 5e6, n),
            "code": "511010",
        }
    )

    codes = [f"{600000 + i:06d}" for i in range(n_stocks)]
    frames = []
    industries = ["银行", "食品饮料", "医药", "电子", "电力", "汽车", "化工", "建筑", "传媒", "钢铁"]
    industry_map = {c: industries[i % len(industries)] for i, c in enumerate(codes)}

    for i, code in enumerate(codes):
        ret = rng.normal(0.0003, 0.015, n)
        close = (10 + i) * np.cumprod(1 + ret)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": code,
                    "open": close * 0.998,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": rng.integers(1e5, 1e7, n),
                    "amount": close * rng.integers(1e5, 1e7, n),
                }
            )
        )

    panel = pd.concat(frames, ignore_index=True)
    macro = pd.DataFrame(
        {
            "date": pd.date_range(start, end, freq="MS"),
            "growth": 50 + rng.normal(0, 2, len(pd.date_range(start, end, freq="MS"))),
            "inflation": 2 + rng.normal(0, 0.3, len(pd.date_range(start, end, freq="MS"))),
        }
    )
    financials = pd.DataFrame(
        {
            "code": codes,
            "ep": rng.uniform(0.02, 0.15, n_stocks),
            "roe": rng.uniform(5, 25, n_stocks),
            "bp": rng.uniform(0.5, 3, n_stocks),
        }
    )

    pit_rows = []
    for p in pd.Series(dates).dt.to_period("M").unique():
        me = p.to_timestamp(how="end")
        for c in codes:
            pit_rows.append({"date": me, "code": c})
    pit = pd.DataFrame(pit_rows)

    return {
        "index_df": index_df,
        "bond_df": bond_df,
        "panel": panel,
        "macro": macro,
        "financials": financials,
        "industry_map": industry_map,
        "pit": pit,
        "codes": codes,
    }
