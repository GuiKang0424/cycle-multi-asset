"""Industry-constrained portfolio selection."""

from __future__ import annotations

import pandas as pd


def select_portfolio(
    scores: pd.DataFrame,
    score_col: pd.Series,
    industry_map: dict[str, str],
    cfg: dict,
    liquidity_mask: pd.Series | None = None,
) -> list[str]:
    p = cfg["portfolio"]
    target = p["target_holdings"]
    min_ind = p["min_industries"]
    max_per = p["max_per_industry"]
    max_ind_w = p["max_industry_weight"]

    df = scores.copy()
    df["score"] = score_col.values
    if liquidity_mask is not None:
        df = df[liquidity_mask.reindex(df["code"]).fillna(False).values]

    df = df.sort_values("score", ascending=False)
    selected: list[str] = []
    ind_counts: dict[str, int] = {}
    ind_weights: dict[str, float] = {}
    weight_each = 1.0 / target

    for _, row in df.iterrows():
        code = row["code"]
        ind = industry_map.get(code, "未知")
        if ind_counts.get(ind, 0) >= max_per:
            continue
        if ind_weights.get(ind, 0) + weight_each > max_ind_w:
            continue
        selected.append(code)
        ind_counts[ind] = ind_counts.get(ind, 0) + 1
        ind_weights[ind] = ind_weights.get(ind, 0) + weight_each
        if len(selected) >= target:
            break

    covered = set(industry_map.get(c, "未知") for c in selected)
    if len(selected) < target or len(covered) < min_ind:
        for ind in set(industry_map.values()):
            if len(covered) >= min_ind and len(selected) >= target:
                break
            if ind in covered:
                continue
            sub = df[df["code"].map(lambda c: industry_map.get(c, "未知") == ind)]
            for _, row in sub.iterrows():
                code = row["code"]
                if code in selected:
                    continue
                if ind_counts.get(ind, 0) >= max_per:
                    break
                selected.append(code)
                ind_counts[ind] = ind_counts.get(ind, 0) + 1
                covered.add(ind)
                if len(selected) >= target:
                    break

    return selected[:target]
