#!/usr/bin/env python3
"""CLI entry for cycle-driven stock-bond backtest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics, segment_metrics
from backtest.walk_forward import generate_windows
from data.fetch import load_config


def write_reports(result, out_dir: Path, cfg: dict, label: str = "full") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity.to_csv(out_dir / "equity_curve.csv", header=["nav"])
    result.regime_timeline.to_csv(out_dir / "regime_timeline.csv", index=False)
    result.rebalance_log.to_csv(out_dir / "rebalance_log.csv", index=False)
    result.stop_loss_log.to_csv(out_dir / "stop_loss_log.csv", index=False)
    result.industry_exposure.to_csv(out_dir / "industry_exposure.csv", index=False)
    result.trades.to_csv(out_dir / "trades.csv", index=False)

    summary = {label: result.metrics}
    is_end = cfg["dates"]["in_sample_end"]
    oos_start = cfg["dates"]["oos_start"]
    summary["in_sample"] = segment_metrics(result.equity, str(result.equity.index[0].date()), is_end)
    summary["out_of_sample"] = segment_metrics(result.equity, oos_start, str(result.equity.index[-1].date()))

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    eq = result.equity / result.equity.iloc[0]
    axes[0].plot(eq.index, eq.values, label="Strategy")
    axes[0].set_title("Equity Curve (normalized)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    dd = eq / eq.cummax() - 1
    axes[1].fill_between(dd.index, dd.values, 0, alpha=0.4, color="red")
    axes[1].set_title("Drawdown")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "backtest.html".replace(".html", ".png"))
    plt.close()

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Backtest</title></head>
<body><h1>Cycle Multi-Asset Backtest ({label})</h1>
<img src="backtest.png" width="900"/>
<pre>{json.dumps(summary, indent=2, ensure_ascii=False)}</pre></body></html>"""
    (out_dir / "backtest.html").write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Cycle-driven stock-bond backtest")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--max-stocks", type=int, default=80)
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--oos-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Shorter range for smoke test")
    parser.add_argument("--offline", action="store_true", help="Synthetic data (no AKShare network)")
    args = parser.parse_args()

    cfg = load_config()
    start = args.start or cfg["dates"]["default_start"]
    end = args.end or cfg["dates"].get("default_end") or pd.Timestamp.today().strftime("%Y-%m-%d")
    if args.oos_only:
        start = cfg["dates"]["oos_start"]
    if args.quick:
        start = "2020-01-01"
        end = "2024-06-30"
        args.max_stocks = min(args.max_stocks, 40)
        args.offline = True

    reports = ROOT / "reports"
    engine = BacktestEngine(cfg)

    print(f"Running backtest {start} -> {end}, max_stocks={args.max_stocks}")
    result = engine.run(start=start, end=end, max_stocks=args.max_stocks, offline=args.offline)
    write_reports(result, reports, cfg, "full")
    print("Metrics:", json.dumps(result.metrics, indent=2))

    if args.walk_forward:
        wf_dir = reports / "walk_forward"
        wf_dir.mkdir(parents=True, exist_ok=True)
        windows = generate_windows(
            result.equity.index,
            cfg["walk_forward"]["train_years"],
            cfg["walk_forward"]["test_years"],
        )
        wf_metrics = []
        for w in windows:
            sub = result.equity[(result.equity.index > w.test_start) & (result.equity.index <= w.test_end)]
            if len(sub) < 10:
                continue
            m = compute_metrics(sub)
            m["test_start"] = str(w.test_start.date())
            m["test_end"] = str(w.test_end.date())
            wf_metrics.append(m)
        with open(wf_dir / "wf_summary.json", "w", encoding="utf-8") as f:
            json.dump(wf_metrics, f, indent=2)

    print(f"Reports written to {reports}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
