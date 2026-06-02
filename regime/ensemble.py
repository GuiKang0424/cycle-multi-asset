"""Combine macro, market, spectral across multiple windows."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .macro_clock import QUADRANTS, fixed_macro_medians, macro_quadrant_series
from .market_regime import risk_state_series
from .spectral import spectral_cycle_series


@dataclass
class RegimeState:
    date: pd.Timestamp
    macro_quadrant: str
    risk_state: str
    spectral_cycle: str
    trade_mode: str


def resolve_trade_mode(macro: str, risk: str) -> str:
    mapping = {
      ("recession", "risk_on"): "left",
      ("recession", "neutral"): "left",
      ("recession", "risk_off"): "left",
      ("slowdown", "risk_off"): "left",
      ("slowdown", "neutral"): "blend",
      ("slowdown", "risk_on"): "blend",
      ("recovery", "risk_on"): "right",
      ("recovery", "neutral"): "blend",
      ("recovery", "risk_off"): "blend",
      ("expansion", "risk_on"): "right",
      ("expansion", "neutral"): "blend",
      ("expansion", "risk_off"): "left",
    }
    return mapping.get((macro, risk), "blend")


def target_allocation(macro: str, risk: str, cfg: dict) -> tuple[float, float, float]:
    alloc = cfg["allocation"]
    if risk == "risk_off" or macro == "recession":
        return alloc["risk_off_stock"], alloc["risk_off_bond"], alloc["risk_off_cash"]
    if risk == "risk_on" and macro in ("recovery", "expansion"):
        return alloc["risk_on_stock"], alloc["risk_on_bond"], alloc["risk_on_cash"]
    return alloc["neutral_stock"], alloc["neutral_bond"], alloc["neutral_cash"]


def _window_vote(series: pd.Series, dates: pd.DatetimeIndex, window: int) -> pd.Series:
    out = []
    for d in dates:
        sub = series[series.index <= d].tail(window)
        if sub.empty:
            out.append(series.iloc[0] if len(series) else "neutral")
            continue
        out.append(sub.mode().iloc[0])
    return pd.Series(out, index=dates)


def compute_regime_series(
    dates: pd.DatetimeIndex,
    index_close: pd.Series,
    bond_close: pd.Series,
    macro: pd.DataFrame,
    cfg: dict,
    growth_median: float | None = None,
    inflation_median: float | None = None,
) -> pd.DataFrame:
    if growth_median is None or inflation_median is None:
        growth_median, inflation_median = fixed_macro_medians(macro, index_close)

    windows = cfg["regime"]["macro_windows"]
    macro_votes = []
    risk_votes = []
    for w in windows:
        mq = macro_quadrant_series(dates, macro, index_close, growth_median, inflation_median)
        macro_votes.append(_window_vote(mq, dates, w))
        rs = risk_state_series(dates, index_close, bond_close)
        risk_votes.append(_window_vote(rs, dates, w))

    macro_final = pd.concat(macro_votes, axis=1).mode(axis=1)[0]
    risk_final = pd.concat(risk_votes, axis=1).mode(axis=1)[0]
    spectral = spectral_cycle_series(dates, index_close)

    trade_modes = [resolve_trade_mode(m, r) for m, r in zip(macro_final, risk_final)]
    alloc = [target_allocation(m, r, cfg) for m, r in zip(macro_final, risk_final)]

    return pd.DataFrame(
        {
            "date": dates,
            "macro_quadrant": macro_final.values,
            "risk_state": risk_final.values,
            "spectral_cycle": spectral.values,
            "trade_mode": trade_modes,
            "target_stock": [x[0] for x in alloc],
            "target_bond": [x[1] for x in alloc],
            "target_cash": [x[2] for x in alloc],
        }
    )
