"""Left / right factor scores with shift(1) discipline."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rank_cs(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def compute_factor_scores(
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    financials: pd.DataFrame | None,
    cfg: dict,
) -> pd.DataFrame:
    """Cross-section scores at as_of using data <= as_of only."""
    close = prices["close"]
    high = prices.get("high", close)
    low = prices.get("low", close)
    volume = prices.get("volume", close * 0)
    amount = prices.get("amount")
    if amount is None:
        amount = volume * close

    sub_close = close[close.index <= as_of]
    if sub_close.empty:
        return pd.DataFrame()
    d = sub_close.index[-1]
    codes = sub_close.columns

    c = sub_close.loc[d]
    h = high[high.index <= as_of].iloc[-1] if len(high[high.index <= as_of]) else c
    l = low[low.index <= as_of].iloc[-1] if len(low[low.index <= as_of]) else c
    amt = amount[amount.index <= as_of].iloc[-1] if len(amount[amount.index <= as_of]) else c

    lookback = cfg["risk"]["breakout_lookback"]
    hist = sub_close.tail(lookback + 1)
    high55 = hist.iloc[:-1].max() if len(hist) > 1 else c
    breakout = (c > high55).astype(float)

    ma50 = sub_close.rolling(50).mean().shift(1).loc[d]
    ma200 = sub_close.rolling(200).mean().shift(1).loc[d]
    trend_ok = ((c > ma200) & (ma50 > ma200)).astype(float)

    ret_60 = sub_close.pct_change(60).shift(1).loc[d]
    left_contrarian = 1 - _rank_cs(ret_60)

    high_52w = sub_close.rolling(252, min_periods=60).max().shift(1).loc[d]
    drawdown = (c / high_52w.replace(0, np.nan)) - 1

    vol20 = sub_close.pct_change().rolling(20).std().shift(1).loc[d] * np.sqrt(252)
    low_vol = 1 - _rank_cs(vol20)

    amt_ma = amount[amount.index <= as_of].rolling(20).mean().shift(1)
    vol_ratio = (amt / amt_ma.loc[d].replace(0, np.nan)) if d in amt_ma.index else pd.Series(1, index=codes)
    volume_confirm = (vol_ratio >= cfg["risk"]["volume_ratio_min"]).astype(float)

    if len(sub_close) >= 252:
        mom_12_1 = sub_close.iloc[-21] / sub_close.iloc[-252] - 1
        mom_12_1 = mom_12_1.shift(0)
    else:
        mom_12_1 = sub_close.pct_change(120).shift(1).loc[d]
    momentum = _rank_cs(mom_12_1)

    ep = pd.Series(np.nan, index=codes)
    roe = pd.Series(np.nan, index=codes)
    bp = pd.Series(np.nan, index=codes)
    if financials is not None and not financials.empty:
        fin = financials.set_index("code")
        for code in codes:
            if code in fin.index:
                ep[code] = fin.loc[code].get("ep", np.nan)
                roe[code] = fin.loc[code].get("roe", np.nan)
                bp[code] = fin.loc[code].get("bp", np.nan)

    value = _rank_cs(ep.fillna(ep.median())).fillna(0.5) * 0.5 + _rank_cs(bp.fillna(bp.median())).fillna(0.5) * 0.5
    quality = _rank_cs(roe.fillna(roe.median())).fillna(0.5)
    margin = ((drawdown <= -0.15) & (value >= 0.5)).astype(float) * 0.1
    value = (value + margin).clip(0, 1)

    score_left = (
        0.45 * value + 0.25 * quality + 0.20 * left_contrarian + 0.10 * low_vol
    )

    br_rank = _rank_cs(breakout)
    tr_rank = _rank_cs(trend_ok)
    vol_rank = _rank_cs(vol_ratio.fillna(1))
    score_right = (
        0.35 * br_rank
        + 0.25 * momentum
        + 0.20 * tr_rank
        + 0.10 * vol_rank
        + 0.10 * quality
    )
    penalty = ((breakout < 1) | (trend_ok < 1)).astype(float)
    score_right = score_right * (1 - 0.5 * penalty)

    score_blend = 0.5 * score_left + 0.5 * score_right
    entry_style = np.where(score_left >= score_right, "left", "right")

    breakout_price = high55

    return pd.DataFrame(
        {
            "code": codes,
            "score_left": score_left.values,
            "score_right": score_right.values,
            "score_blend": score_blend.values,
            "entry_style": entry_style,
            "breakout_price": breakout_price.values,
            "close": c.values,
        }
    )
