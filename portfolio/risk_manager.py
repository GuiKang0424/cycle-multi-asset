"""Daily stop-loss, trailing stop, right-side add with anti-chase guards."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Position:
    code: str
    entry_style: str
    entry_price: float
    entry_date: pd.Timestamp
    shares: float
    breakout_price: float
    added: bool = False
    peak_price: float = 0.0


@dataclass
class RiskEvent:
    date: pd.Timestamp
    code: str
    event: str
    reason: str


class RiskManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.risk = cfg["risk"]

    def check_stops(
        self,
        date: pd.Timestamp,
        positions: dict[str, Position],
        prices: dict[str, float],
        atr_map: dict[str, float] | None = None,
    ) -> list[RiskEvent]:
        events = []
        for code, pos in list(positions.items()):
            px = prices.get(code)
            if px is None or np.isnan(px):
                continue
            pos.peak_price = max(pos.peak_price, px)
            pnl = px / pos.entry_price - 1
            if pos.entry_style == "left":
                if pnl <= self.risk["left_stop_loss_pct"]:
                    events.append(RiskEvent(date, code, "stop", "left_pct"))
                    continue
                atr = atr_map.get(code) if atr_map else None
                if atr and px < pos.entry_price - self.risk["left_stop_atr_mult"] * atr:
                    events.append(RiskEvent(date, code, "stop", "left_atr"))
                    continue
                days = (date - pos.entry_date).days
                if days >= self.risk["left_time_stop_days"] and px <= pos.entry_price:
                    events.append(RiskEvent(date, code, "stop", "left_time"))
            else:
                if pnl <= self.risk["right_stop_loss_pct"]:
                    events.append(RiskEvent(date, code, "stop", "right_pct"))
                    continue
                if pos.breakout_price > 0:
                    if px < pos.breakout_price * (1 + self.risk["right_stop_below_breakout_pct"]):
                        events.append(RiskEvent(date, code, "stop", "right_breakout"))
                        continue
                if pnl >= self.risk["right_trailing_gain_trigger"]:
                    dd = px / pos.peak_price - 1
                    if dd <= -self.risk["right_trailing_drawdown"]:
                        events.append(RiskEvent(date, code, "stop", "right_trail"))
        return events

    def can_add_right(
        self,
        date: pd.Timestamp,
        pos: Position,
        px: float,
        trade_mode: str,
        recent_returns: pd.Series | None,
    ) -> tuple[bool, str]:
        if trade_mode != "right" or pos.entry_style != "right" or pos.added:
            return False, "mode_or_added"
        if px / pos.entry_price - 1 > self.risk["add_forbid_vs_entry"]:
            return False, "chase_entry"
        if pos.breakout_price > 0 and px / pos.breakout_price - 1 > self.risk["add_forbid_vs_breakout"]:
            return False, "chase_breakout"
        if pos.breakout_price > 0 and px / pos.breakout_price - 1 > self.risk["add_max_vs_breakout"]:
            return False, "too_far_breakout"
        if recent_returns is not None and (recent_returns.max() >= self.risk["add_max_single_day_gain"]):
            return False, "pulse"
        return True, "ok"
