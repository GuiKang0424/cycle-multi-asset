"""Walk-forward window generator."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class WFWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_windows(
    trading_days: pd.DatetimeIndex,
    train_years: int = 5,
    test_years: int = 1,
) -> list[WFWindow]:
    start = trading_days[0]
    end = trading_days[-1]
    windows = []
    cursor = start + pd.DateOffset(years=train_years)
    while cursor + pd.DateOffset(years=test_years) <= end:
        train_end = cursor
        test_end = cursor + pd.DateOffset(years=test_years)
        windows.append(
            WFWindow(
                train_start=start,
                train_end=train_end,
                test_start=train_end + pd.Timedelta(days=1),
                test_end=test_end,
            )
        )
        cursor = test_end
    return windows
