"""Event-driven backtest: T+1 open, daily stops, conditional rebalance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.fetch import DataStore, load_config
from factors.compute import compute_factor_scores
from factors.selector import apply_mode_score
from portfolio.allocator import select_portfolio
from portfolio.rebalance_rules import RebalanceDecision, RebalanceRules
from portfolio.risk_manager import Position, RiskManager
from regime.ensemble import compute_regime_series, fixed_macro_medians


@dataclass
class BacktestResult:
    equity: pd.Series
    regime_timeline: pd.DataFrame
    rebalance_log: pd.DataFrame
    stop_loss_log: pd.DataFrame
    industry_exposure: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict


class BacktestEngine:
    def __init__(self, cfg: dict | None = None, store: DataStore | None = None):
        self.cfg = cfg or load_config()
        self.store = store or DataStore(self.cfg)
        self.risk_mgr = RiskManager(self.cfg)
        self.reb_rules = RebalanceRules(self.cfg)

    def run(
        self,
        start: str,
        end: str | None = None,
        max_stocks: int = 80,
        initial_capital: float = 1_000_000.0,
        offline: bool = False,
    ) -> BacktestResult:
        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        idx_sym = self.cfg["universe"]["index_symbol"]
        bond_code = self.cfg["universe"]["bond_etf"]

        industry_map: dict[str, str]
        pit: pd.DataFrame
        financials: pd.DataFrame

        if offline:
            from data.synthetic import generate_synthetic_bundle

            bundle = generate_synthetic_bundle(start, end, n_stocks=max_stocks)
            index_df = bundle["index_df"]
            bond_df = bundle["bond_df"]
            panel = bundle["panel"]
            macro = bundle["macro"]
            pit = bundle["pit"]
            industry_map = bundle["industry_map"]
            financials = bundle["financials"]
        else:
            index_df = self.store.fetch_index_daily(idx_sym, start, end)
            bond_df = self.store.fetch_etf_daily(bond_code, start, end)
            macro = self.store.fetch_macro_proxy(start)
            pit = self.store.build_universe_pit(pd.DatetimeIndex(index_df["date"]), idx_sym)
            codes = self.store.fetch_universe_current(idx_sym)
            panel = self.store.load_price_panel(codes, start, end, max_codes=max_stocks)
            industry_map = self.store.fetch_industry_map(list(panel["code"].unique()))
            financials = self.store.load_financial_snapshot(list(panel["code"].unique()))

        trading_days = pd.DatetimeIndex(index_df["date"])
        index_close = index_df.set_index("date")["close"]
        bond_close = bond_df.set_index("date")["close"].reindex(index_close.index).ffill()

        g_med, i_med = fixed_macro_medians(macro, index_close)
        regime_df = compute_regime_series(trading_days, index_close, bond_close, macro, self.cfg, g_med, i_med)
        regime_df = regime_df.set_index("date")

        prices = self.store.pivot_prices(panel)
        close_w = prices["close"]
        open_w = prices.get("open", close_w)

        cash = initial_capital
        bond_shares = 0.0
        positions: dict[str, Position] = {}
        stock_shares: dict[str, float] = {}

        equity_rows = []
        rebalance_logs = []
        stop_logs = []
        industry_rows = []
        trade_rows = []

        last_trade_date: pd.Timestamp | None = None
        last_check_date: pd.Timestamp | None = None
        last_trade_mode: str | None = None
        last_macro: str | None = None
        days_since_full_review = 0
        total_turnover = 0.0

        bond_etf = bond_code

        for i, date in enumerate(trading_days):
            if i == 0:
                continue
            signal_date = trading_days[i - 1]
            trade_date = date

            if trade_date not in open_w.index:
                continue

            reg = regime_df.loc[signal_date] if signal_date in regime_df.index else regime_df.iloc[-1]
            trade_mode = reg["trade_mode"]
            tgt_stock = float(reg["target_stock"])
            tgt_bond = float(reg["target_bond"])

            px_close = {c: close_w.at[signal_date, c] for c in close_w.columns if signal_date in close_w.index and pd.notna(close_w.at[signal_date, c])}
            px_open = {c: open_w.at[trade_date, c] for c in open_w.columns if trade_date in open_w.index and pd.notna(open_w.at[trade_date, c])}

            # Daily stops (signal on signal_date, trade today open)
            stop_events = self.risk_mgr.check_stops(signal_date, positions, px_close)
            for ev in stop_events:
                if ev.code in stock_shares and ev.code in px_open:
                    proceeds = stock_shares[ev.code] * px_open[ev.code]
                    cash += proceeds * (1 - self.cfg["costs"]["commission"] - self.cfg["costs"]["stamp_tax_sell"])
                    del stock_shares[ev.code]
                    del positions[ev.code]
                    stop_logs.append({"date": trade_date, "code": ev.code, "event": ev.event, "reason": ev.reason})
                    trade_rows.append({"date": trade_date, "code": ev.code, "side": "sell", "reason": ev.reason})

            # Portfolio value
            stock_val = sum(stock_shares.get(c, 0) * px_close.get(c, 0) for c in stock_shares)
            bond_px = float(bond_close.loc[signal_date]) if signal_date in bond_close.index else 0
            bond_val = bond_shares * bond_px
            nav = cash + stock_val + bond_val

            is_check = self.reb_rules.is_check_day(signal_date, trade_mode, last_check_date, trading_days)
            if is_check:
                last_check_date = signal_date
                days_since_full_review += self.reb_rules.check_interval(trade_mode)

            universe = self.store.get_universe_on_date(signal_date, pit)
            universe = [c for c in universe if c in close_w.columns]

            scores = compute_factor_scores(
                {k: v[[c for c in v.columns if c in universe]] for k, v in prices.items()},
                signal_date,
                financials,
                self.cfg,
            )
            if scores.empty:
                equity_rows.append({"date": trade_date, "nav": nav})
                continue

            score_s = apply_mode_score(scores, trade_mode)
            target_list = select_portfolio(scores, score_s, industry_map, self.cfg)

            current_w = {c: (stock_shares.get(c, 0) * px_close.get(c, 0)) / nav for c in stock_shares if nav > 0}
            target_w = {c: tgt_stock / max(len(target_list), 1) for c in target_list}
            turnover = sum(abs(target_w.get(c, 0) - current_w.get(c, 0)) for c in set(target_w) | set(current_w)) / 2

            alloc_drift = abs(stock_val / nav - tgt_stock) if nav > 0 else 0
            max_w_drift = max((abs(current_w.get(c, 0) - target_w.get(c, 0)) for c in set(current_w) | set(target_w)), default=0)
            regime_changed = last_macro is not None and reg["macro_quadrant"] != last_macro
            mode_changed = last_trade_mode is not None and trade_mode != last_trade_mode
            days_since = (trade_date - last_trade_date).days if last_trade_date else 999
            force_review = days_since_full_review >= self.cfg["left_full_review_days"]

            decision = RebalanceDecision(False, "not_check")
            if is_check:
                decision = self.reb_rules.evaluate(
                    trade_mode,
                    turnover,
                    alloc_drift,
                    max_w_drift,
                    regime_changed,
                    mode_changed,
                    False,
                    days_since,
                    force_review,
                )

            need_initial = len(stock_shares) == 0 and len(target_list) > 0
            if need_initial and is_check:
                decision = RebalanceDecision(True, "initial")

            # Stops always allowed; rebalance if decision
            if decision.should_trade or mode_changed or need_initial:
                comm = self.cfg["costs"]["commission"]
                stamp = self.cfg["costs"]["stamp_tax_sell"]
                slip = self.cfg["costs"]["slippage"]

                # Liquidate stocks to cash before rebuild
                for c in list(stock_shares.keys()):
                    if c in px_open:
                        cash += stock_shares[c] * px_open[c] * (1 - comm - stamp)
                    stock_shares.pop(c, None)
                    positions.pop(c, None)

                # Rebalance bond leg from cash
                if bond_px > 0 and bond_shares > 0:
                    cash += bond_shares * bond_px * (1 - comm)
                    bond_shares = 0.0
                target_bond_val = nav * tgt_bond
                if bond_px > 0 and target_bond_val > 0:
                    bond_cost = min(target_bond_val, cash * 0.99)
                    bond_shares = bond_cost / (bond_px * (1 + slip))
                    cash -= bond_cost

                investable = min(nav * tgt_stock, cash * 0.98)
                per_name = investable / max(len(target_list), 1)
                max_init = self.cfg["portfolio"]["max_single_weight_initial"]

                for c in target_list:
                    if c not in px_open:
                        continue
                    price = px_open[c] * (1 + slip)
                    target_val = min(per_name, nav * max_init)
                    if target_val <= 0 or cash <= 0:
                        continue
                    shares = target_val / price
                    cost = shares * price * (1 + comm)
                    if cost > cash:
                        shares = cash / (price * (1 + comm))
                        cost = shares * price * (1 + comm)
                    if shares <= 0:
                        continue
                    cash -= cost
                    stock_shares[c] = shares
                    row = scores[scores["code"] == c].iloc[0]
                    positions[c] = Position(
                        code=c,
                        entry_style=row["entry_style"],
                        entry_price=price,
                        entry_date=trade_date,
                        shares=shares,
                        breakout_price=float(row["breakout_price"]),
                        peak_price=price,
                    )
                    trade_rows.append({"date": trade_date, "code": c, "side": "buy", "reason": decision.reason})

                last_trade_date = trade_date
                days_since_full_review = 0
                total_turnover += turnover
                rebalance_logs.append(
                    {
                        "date": trade_date,
                        "trade_mode": trade_mode,
                        "traded": True,
                        "reason": decision.reason,
                        "turnover": turnover,
                    }
                )
            elif is_check:
                rebalance_logs.append(
                    {
                        "date": trade_date,
                        "trade_mode": trade_mode,
                        "traded": False,
                        "reason": decision.reason,
                        "turnover": turnover,
                    }
                )

            # Right add on check day
            if is_check and trade_mode == "right":
                for code, pos in positions.items():
                    if pos.entry_style != "right" or pos.added:
                        continue
                    px = px_close.get(code)
                    if px is None:
                        continue
                    ok, why = self.risk_mgr.can_add_right(signal_date, pos, px, trade_mode, None)
                    if ok and code in px_open:
                        add_val = pos.shares * pos.entry_price * self.cfg["risk"]["right_add_size_pct"]
                        price = px_open[code] * (1 + self.cfg["costs"]["slippage"])
                        add_sh = add_val / price
                        cost = add_sh * price * (1 + self.cfg["costs"]["commission"])
                        if cost <= cash:
                            cash -= cost
                            stock_shares[code] += add_sh
                            pos.shares += add_sh
                            pos.added = True
                            stop_logs.append({"date": trade_date, "code": code, "event": "add", "reason": why})
                            trade_rows.append({"date": trade_date, "code": code, "side": "add", "reason": why})

            stock_val = sum(stock_shares.get(c, 0) * px_close.get(c, 0) for c in stock_shares)
            bond_val = bond_shares * bond_px
            nav = cash + stock_val + bond_val
            equity_rows.append({"date": trade_date, "nav": nav})

            if nav > 0:
                ind_w: dict[str, float] = {}
                for c, sh in stock_shares.items():
                    ind = industry_map.get(c, "未知")
                    ind_w[ind] = ind_w.get(ind, 0) + sh * px_close.get(c, 0) / nav
                for ind, w in ind_w.items():
                    industry_rows.append({"date": trade_date, "industry": ind, "weight": w})

            last_trade_mode = trade_mode
            last_macro = reg["macro_quadrant"]

        equity = pd.DataFrame(equity_rows).set_index("date")["nav"]
        years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-6)
        ann_turn = total_turnover / years

        from backtest.metrics import compute_metrics

        metrics = compute_metrics(equity, ann_turn)
        metrics["segment"] = "full"

        return BacktestResult(
            equity=equity,
            regime_timeline=regime_df.reset_index(),
            rebalance_log=pd.DataFrame(rebalance_logs),
            stop_loss_log=pd.DataFrame(stop_logs),
            industry_exposure=pd.DataFrame(industry_rows),
            trades=pd.DataFrame(trade_rows),
            metrics=metrics,
        )
