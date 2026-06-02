"""Market data loader with PIT discipline and local parquet cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

try:
    import akshare as ak
except ImportError:
    ak = None

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _norm_code(code: str) -> str:
    c = str(code).strip().upper().replace(".SH", "").replace(".SZ", "")
    if len(c) == 6:
        return c
    return c


def _to_ak_symbol(code: str) -> str:
    c = _norm_code(code)
    if c.startswith(("5", "6", "9")):
        return f"sh{c}"
    return f"sz{c}"


class DataStore:
    """Fetch and cache prices, universe, macro proxies."""

    def __init__(self, config: dict[str, Any] | None = None, cache_dir: Path | None = None):
        self.config = config or load_config()
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, name: str) -> Path:
        return self.cache_dir / f"{name}.parquet"

    def _read_cache(self, name: str) -> pd.DataFrame | None:
        p = self._cache_path(name)
        csv_p = self.cache_dir / f"{name}.csv"
        if p.exists():
            return pd.read_parquet(p)
        if csv_p.exists():
            df = pd.read_csv(csv_p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            return df
        return None

    def _write_cache(self, name: str, df: pd.DataFrame) -> None:
        try:
            df.to_parquet(self._cache_path(name), index=False)
        except ImportError:
            df.to_csv(self.cache_dir / f"{name}.csv", index=False)

    def fetch_index_daily(
        self, symbol: str = "000300", start: str = "2010-01-01", end: str | None = None
    ) -> pd.DataFrame:
        cache_name = f"index_{symbol}_{start}_{end or 'latest'}"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached

        if ak is None:
            raise ImportError("akshare is required for data download")

        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = ak.index_zh_a_hist(symbol=symbol, period="daily", start_date=start.replace("-", ""), end_date=end.replace("-", ""))
        df = df.rename(
            columns={
                "日期": "date",
                "开盘": "open",
                "收盘": "close",
                "最高": "high",
                "最低": "low",
                "成交量": "volume",
            }
        )
        df["date"] = pd.to_datetime(df["date"])
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values("date").reset_index(drop=True)
        self._write_cache(cache_name, df)
        return df

    def fetch_etf_daily(self, code: str, start: str, end: str | None = None) -> pd.DataFrame:
        cache_name = f"etf_{code}_{start}_{end or 'latest'}"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached

        if ak is None:
            raise ImportError("akshare is required")

        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        sym = _to_ak_symbol(code)
        df = ak.fund_etf_hist_em(symbol=code, period="daily", start_date=start.replace("-", ""), end_date=end.replace("-", ""), adjust="qfq")
        if df is None or df.empty:
            df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start.replace("-", ""), end_date=end.replace("-", ""), adjust="qfq")
        col_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"])
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["code"] = code
        df = df.sort_values("date").reset_index(drop=True)
        self._write_cache(cache_name, df)
        return df

    def fetch_universe_current(self, index_symbol: str = "000300") -> list[str]:
        cache_path = self.cache_dir / f"universe_{index_symbol}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        if ak is None:
            raise ImportError("akshare is required")

        codes: list[str] = []
        try:
            cons = ak.index_stock_cons_csindex(symbol=f"{index_symbol}")
            if cons is not None and not cons.empty:
                col = "成分券代码" if "成分券代码" in cons.columns else cons.columns[0]
                codes = [_norm_code(x) for x in cons[col].dropna().unique()]
        except Exception:
            pass
        if not codes:
            try:
                cons = ak.index_stock_cons(symbol=f"sh{index_symbol}")
                col = "品种代码" if "品种代码" in cons.columns else cons.columns[1]
                codes = [_norm_code(x) for x in cons[col].dropna().unique()]
            except Exception:
                pass
        if not codes:
            raise RuntimeError(f"Could not load index constituents for {index_symbol}")

        cache_path.write_text(json.dumps(codes), encoding="utf-8")
        return codes

    def build_universe_pit(self, trading_dates: pd.DatetimeIndex, index_symbol: str = "000300") -> pd.DataFrame:
        """Monthly PIT universe: same constituent list applied until next month snapshot."""
        codes = self.fetch_universe_current(index_symbol)
        months = pd.Series(trading_dates).dt.to_period("M").unique()
        rows = []
        for p in months:
            month_end = p.to_timestamp(how="end")
            for c in codes:
                rows.append({"date": month_end, "code": c})
        pit = pd.DataFrame(rows)
        pit_path = self.cache_dir / f"universe_pit_{index_symbol}.parquet"
        try:
            pit.to_parquet(pit_path, index=False)
        except ImportError:
            pit.to_csv(pit_path.with_suffix(".csv"), index=False)
        return pit

    def get_universe_on_date(self, as_of: pd.Timestamp, pit: pd.DataFrame | None = None) -> list[str]:
        if pit is None:
            pit_path = self.cache_dir / f"universe_pit_{self.config['universe']['index_symbol']}.parquet"
            csv_path = pit_path.with_suffix(".csv")
            if pit_path.exists():
                pit = pd.read_parquet(pit_path)
            elif csv_path.exists():
                pit = pd.read_csv(csv_path)
                pit["date"] = pd.to_datetime(pit["date"])
            else:
                return self.fetch_universe_current()
        sub = pit[pit["date"] <= as_of]
        if sub.empty:
            return self.fetch_universe_current()
        last = sub["date"].max()
        return sub[sub["date"] == last]["code"].astype(str).tolist()

    def fetch_stock_daily(self, code: str, start: str, end: str | None = None) -> pd.DataFrame:
        cache_name = f"stock_{code}_{start}_{end or 'latest'}"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached

        if ak is None:
            raise ImportError("akshare is required")

        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = ak.stock_zh_a_hist(
            symbol=code,
            period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="qfq",
        )
        col_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"])
        if "amount" not in df.columns and "volume" in df.columns and "close" in df.columns:
            df["amount"] = df["volume"] * df["close"]
        for col in ("open", "high", "low", "close", "volume", "amount"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["code"] = code
        df = df.sort_values("date").reset_index(drop=True)
        self._write_cache(cache_name, df)
        return df

    def load_price_panel(
        self, codes: list[str], start: str, end: str | None = None, max_codes: int | None = None
    ) -> pd.DataFrame:
        """Long-format panel: date, code, open, high, low, close, volume, amount."""
        cache_name = f"panel_{len(codes)}_{start}_{end or 'latest'}"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached

        use_codes = codes[:max_codes] if max_codes else codes
        frames = []
        for i, code in enumerate(use_codes):
            try:
                df = self.fetch_stock_daily(code, start, end)
                frames.append(df)
            except Exception:
                continue
            if (i + 1) % 50 == 0:
                print(f"  loaded {i + 1}/{len(use_codes)} stocks")

        if not frames:
            raise RuntimeError("No stock prices loaded")

        panel = pd.concat(frames, ignore_index=True)
        self._write_cache(cache_name, panel)
        return panel

    def pivot_prices(self, panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Return dict of wide DataFrames keyed by field."""
        out = {}
        for field in ("open", "high", "low", "close", "volume", "amount"):
            if field not in panel.columns:
                continue
            wide = panel.pivot(index="date", columns="code", values=field).sort_index()
            out[field] = wide
        return out

    def fetch_macro_proxy(self, start: str) -> pd.DataFrame:
        """Monthly macro: growth and inflation proxies with publish lag applied later."""
        cache_name = f"macro_{start}"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached

        rows = []
        if ak is None:
            return pd.DataFrame(columns=["date", "growth", "inflation"])

        try:
            pmi = ak.macro_china_pmi()
            if pmi is not None and not pmi.empty:
                dcol = "日期" if "日期" in pmi.columns else pmi.columns[0]
                vcol = "制造业" if "制造业" in pmi.columns else pmi.columns[1]
                for _, r in pmi.iterrows():
                    rows.append(
                        {
                            "date": pd.to_datetime(r[dcol]),
                            "growth": float(r[vcol]) if pd.notna(r[vcol]) else np.nan,
                            "inflation": np.nan,
                        }
                    )
        except Exception:
            pass

        try:
            cpi = ak.macro_china_cpi()
            if cpi is not None and not cpi.empty:
                dcol = "月份" if "月份" in cpi.columns else cpi.columns[0]
                vcol = "全国" if "全国" in cpi.columns else cpi.columns[1]
                cpi_df = pd.DataFrame(
                    {
                        "date": pd.to_datetime(cpi[dcol].astype(str) + "-01", errors="coerce"),
                        "inflation": pd.to_numeric(cpi[vcol], errors="coerce"),
                    }
                )
                if rows:
                    base = pd.DataFrame(rows).groupby("date", as_index=False).first()
                    merged = pd.merge(base, cpi_df, on="date", how="outer", suffixes=("", "_cpi"))
                    if "inflation_cpi" in merged.columns:
                        merged["inflation"] = merged["inflation"].fillna(merged["inflation_cpi"])
                        merged = merged.drop(columns=["inflation_cpi"])
                    df = merged.sort_values("date")
                else:
                    df = cpi_df
                df = df.sort_values("date").reset_index(drop=True)
                self._write_cache(cache_name, df)
                return df
        except Exception:
            pass

        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["date", "growth", "inflation"])
        if not df.empty:
            df = df.sort_values("date").reset_index(drop=True)
            self._write_cache(cache_name, df)
        return df

    def fetch_industry_map(self, codes: list[str]) -> dict[str, str]:
        cache_path = self.cache_dir / "industry_map.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        mapping: dict[str, str] = {}
        if ak is None:
            return {c: "未知" for c in codes}

        try:
            info = ak.stock_board_industry_name_em()
            if info is not None and not info.empty:
                for _, row in info.iterrows():
                    pass
        except Exception:
            pass

        for code in codes:
            if code in mapping:
                continue
            try:
                individual = ak.stock_individual_info_em(symbol=code)
                if individual is not None and not individual.empty:
                    ind_row = individual[individual["item"] == "行业"]
                    if not ind_row.empty:
                        mapping[code] = str(ind_row.iloc[0]["value"])
                        continue
            except Exception:
                pass
            mapping[code] = "未知"

        cache_path.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
        return mapping

    def load_financial_snapshot(self, codes: list[str]) -> pd.DataFrame:
        """Cross-section financials; caller applies lag for PIT."""
        cache_name = "financials_snapshot"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached

        rows = []
        for code in codes:
            try:
                if ak is None:
                    break
                ind = ak.stock_financial_analysis_indicator(symbol=code, start_year="2018")
                if ind is None or ind.empty:
                    continue
                ind = ind.sort_values("日期" if "日期" in ind.columns else ind.columns[0])
                last = ind.iloc[-1]
                rows.append(
                    {
                        "code": code,
                        "ep": pd.to_numeric(last.get("每股收益"), errors="coerce"),
                        "roe": pd.to_numeric(last.get("净资产收益率(%)"), errors="coerce"),
                        "bp": np.nan,
                    }
                )
            except Exception:
                continue

        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["code", "ep", "roe", "bp"])
        if not df.empty:
            close_proxy = 10.0
            df["ep"] = df.apply(
                lambda r: (r["ep"] / close_proxy) if pd.notna(r["ep"]) and r["ep"] > 0 else np.nan,
                axis=1,
            )
            self._write_cache(cache_name, df)
        return df
