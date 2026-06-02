"""Universe helper returns consistent codes for same as_of month."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.fetch import DataStore, load_config


def test_universe_pit_monotonic():
    cfg = load_config()
    store = DataStore(cfg)
    dates = pd.bdate_range("2023-01-01", "2023-06-30")
    pit = store.build_universe_pit(dates, "000300")
    d1 = pd.Timestamp("2023-02-15")
    d2 = pd.Timestamp("2023-02-28")
    u1 = store.get_universe_on_date(d1, pit)
    u2 = store.get_universe_on_date(d2, pit)
    assert set(u1) == set(u2)


if __name__ == "__main__":
    test_universe_pit_monotonic()
    print("ok")
