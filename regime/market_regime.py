"""Market risk-on / neutral / risk-off from trend, vol, stock-bond correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    ret = close.pct_change()
    return ret.rolling(window).std() * np.sqrt(252)


def risk_state_series(
    dates: pd.DatetimeIndex,
    index_close: pd.Series,
    bond_close: pd.Series,
) -> pd.Series:
    index_close = index_close.sort_index()
    bond_close = bond_close.sort_index().reindex(index_close.index).ffill()
    ma200 = index_close.rolling(200).mean().shift(1)
    vol20 = _realized_vol(index_close).shift(1)
    vol_rank = vol20.rolling(252, min_periods=60).apply(
        lambda x: (x.iloc[-1] <= x).mean() if len(x) > 0 else 0.5, raw=False
    )
    idx_ret = index_close.pct_change()
    bnd_ret = bond_close.pct_change()
    corr60 = idx_ret.rolling(60).corr(bnd_ret).shift(1)

    states = []
    for d in dates:
        if d not in index_close.index:
            states.append("neutral")
            continue
        price = index_close.loc[d]
        ma = ma200.loc[d] if d in ma200.index else np.nan
        vr = vol_rank.loc[d] if d in vol_rank.index else 0.5
        cr = corr60.loc[d] if d in corr60.index else 0

        trend_up = pd.notna(ma) and price > ma
        high_vol = pd.notna(vr) and vr > 0.7
        high_corr = pd.notna(cr) and cr > 0.3

        if trend_up and not high_vol and not high_corr:
            states.append("risk_on")
        elif (not trend_up) or high_vol or high_corr:
            states.append("risk_off")
        else:
            states.append("neutral")
    return pd.Series(states, index=dates, name="risk_state")
