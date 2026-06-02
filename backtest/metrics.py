"""Performance metrics for backtest segments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(equity: pd.Series, turnover_annual: float = 0.0) -> dict:
    equity = equity.dropna()
    if len(equity) < 2:
        return {"error": "insufficient data"}

    ret = equity.pct_change().dropna()
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-6)
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
    vol = ret.std() * np.sqrt(252) if len(ret) > 1 else 0.0
    sharpe = (ret.mean() * 252) / vol if vol > 1e-8 else 0.0
    dd = equity / equity.cummax() - 1
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-8 else 0.0

    return {
        "total_return": float(total_ret),
        "cagr": float(cagr),
        "volatility": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "turnover_annual": float(turnover_annual),
        "n_days": int(len(equity)),
    }


def segment_metrics(equity: pd.Series, start: str, end: str) -> dict:
    sub = equity[(equity.index >= start) & (equity.index <= end)]
    return compute_metrics(sub)
