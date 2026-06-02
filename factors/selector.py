"""Optional IC tweak within mode — blend skips IC."""

from __future__ import annotations

import pandas as pd


def apply_mode_score(scores: pd.DataFrame, trade_mode: str) -> pd.Series:
    if trade_mode == "left":
        return scores["score_left"]
    if trade_mode == "right":
        return scores["score_right"]
    return scores["score_blend"]
