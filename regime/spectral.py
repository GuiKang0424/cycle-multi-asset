"""HP filter + FFT dominant cycle as tie-break only."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from scipy import signal as scipy_signal
except ImportError:
    scipy_signal = None


def hp_filter(series: np.ndarray, lamb: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(series)
    if n < 10:
        return series.copy(), np.zeros_like(series)
    # Hodrick-Prescott via scipy sparse solver (when available)
    try:
        from scipy.sparse import diags, eye
        from scipy.sparse.linalg import spsolve

        e = np.ones(n)
        offsets = np.arange(2, n)
        if len(offsets) > 0:
            D = diags([e, -2 * e, e], [0, 1, 2], shape=(n - 2, n))
            A = eye(n, format="csc") + lamb * (D.T @ D)
            trend = spsolve(A, series)
            return np.asarray(trend), np.asarray(series - trend)
    except Exception:
        pass
    trend = pd.Series(series).rolling(min(60, n), min_periods=1).mean().values
    return trend, series - trend


def dominant_cycle_label(close: pd.Series, as_of: pd.Timestamp, lookback: int = 252) -> str:
    hist = close[close.index <= as_of].tail(lookback)
    if len(hist) < 60:
        return "mid_cycle"
    logp = np.log(hist.clip(lower=1e-6).values)
    n = len(logp)
    lamb = 6.25 * (n**4)
    _, cycle = hp_filter(logp, lamb)
    if len(cycle) < 20:
        return "mid_cycle"
    fft = np.fft.rfft(cycle - cycle.mean())
    power = np.abs(fft[1:]) ** 2
    if len(power) == 0:
        return "mid_cycle"
    k = int(np.argmax(power)) + 1
    period = n / k if k > 0 else n
    if period < 40:
        return "short_cycle"
    if period > 120:
        return "long_cycle"
    return "mid_cycle"


def spectral_cycle_series(dates: pd.DatetimeIndex, index_close: pd.Series) -> pd.Series:
    labels = [dominant_cycle_label(index_close, d) for d in dates]
    return pd.Series(labels, index=dates, name="spectral_cycle")
