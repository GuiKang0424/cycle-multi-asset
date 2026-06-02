"""Conditional rebalance by trade_mode cadence."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class RebalanceDecision:
    should_trade: bool
    reason: str


class RebalanceRules:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def check_interval(self, trade_mode: str) -> int:
        return self.cfg["trade_mode_check_days"][trade_mode]

    def min_days_between(self, trade_mode: str) -> int:
        return self.cfg["min_days_between_trades"][trade_mode]

    def thresholds(self, trade_mode: str) -> dict:
        return self.cfg["rebalance_thresholds"][trade_mode]

    def is_check_day(
        self,
        date: pd.Timestamp,
        trade_mode: str,
        last_check: pd.Timestamp | None,
        trading_days: pd.DatetimeIndex,
    ) -> bool:
        interval = self.check_interval(trade_mode)
        if last_check is None:
            return True
        between = trading_days[(trading_days > last_check) & (trading_days <= date)]
        return len(between) >= interval

    def evaluate(
        self,
        trade_mode: str,
        turnover: float,
        alloc_drift: float,
        max_weight_drift: float,
        regime_changed: bool,
        mode_changed: bool,
        industry_broken: bool,
        days_since_trade: int,
        force_full_review: bool = False,
    ) -> RebalanceDecision:
        th = self.thresholds(trade_mode)
        if mode_changed or regime_changed:
            return RebalanceDecision(True, "regime_or_mode")
        if industry_broken:
            return RebalanceDecision(True, "industry")
        if force_full_review:
            return RebalanceDecision(True, "full_review")
        if days_since_trade < self.min_days_between(trade_mode):
            return RebalanceDecision(False, "min_days")
        if alloc_drift > th["allocation_drift"]:
            return RebalanceDecision(True, "alloc_drift")
        if turnover > th["turnover"]:
            return RebalanceDecision(True, "turnover")
        if max_weight_drift > th["single_weight_drift"]:
            return RebalanceDecision(True, "weight_drift")
        return RebalanceDecision(False, "skip")
