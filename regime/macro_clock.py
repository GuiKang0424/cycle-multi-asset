"""Macro investment clock quadrant from growth/inflation proxies."""

from __future__ import annotations

import numpy as np
import pandas as pd


QUADRANTS = ("recovery", "expansion", "slowdown", "recession")


def _growth_inflation_at_date(
    macro: pd.DataFrame, as_of: pd.Timestamp, index_ret_6m: float | None
) -> tuple[float, float]:
    sub = macro[macro["date"] <= as_of].tail(1)
    growth = float(sub["growth"].iloc[0]) if not sub.empty and pd.notna(sub["growth"].iloc[0]) else np.nan
    inflation = float(sub["inflation"].iloc[0]) if not sub.empty and pd.notna(sub["inflation"].iloc[0]) else np.nan
    if np.isnan(growth) and index_ret_6m is not None:
        growth = index_ret_6m * 100
    if np.isnan(inflation):
        inflation = 2.0
    if np.isnan(growth):
        growth = 0.0
    return growth, inflation


def classify_quadrant(
    growth: float,
    inflation: float,
    growth_median: float,
    inflation_median: float,
) -> str:
    g_high = growth >= growth_median
    i_high = inflation >= inflation_median
    if not g_high and i_high:
        return "recovery"
    if g_high and i_high:
        return "expansion"
    if g_high and not i_high:
        return "slowdown"
    return "recession"


def macro_quadrant_series(
    dates: pd.DatetimeIndex,
    macro: pd.DataFrame,
    index_close: pd.Series,
    growth_median: float,
    inflation_median: float,
) -> pd.Series:
    index_close = index_close.sort_index()
    out = []
    for d in dates:
        hist = index_close[index_close.index <= d]
        ret_6m = None
        if len(hist) >= 126:
            ret_6m = float(hist.iloc[-1] / hist.iloc[-126] - 1)
        g, i = _growth_inflation_at_date(macro, d, ret_6m)
        out.append(classify_quadrant(g, i, growth_median, inflation_median))
    return pd.Series(out, index=dates, name="macro_quadrant")


def fixed_macro_medians(macro: pd.DataFrame, index_close: pd.Series) -> tuple[float, float]:
    """Use full-sample medians fixed before walk-forward segments."""
    growths, inflations = [], []
    for d in macro["date"]:
        g, i = _growth_inflation_at_date(macro, pd.Timestamp(d), None)
        growths.append(g)
        inflations.append(i)
    g_med = float(np.median(growths)) if growths else 50.0
    i_med = float(np.median(inflations)) if inflations else 2.0
    return g_med, i_med
