"""Load price data and derive log-return series.

The bundled S&P 500 file stores values as strings with thousands
separators and rows in descending date order; this module normalizes
all of that into a clean, ascending, float-typed frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")


def _to_float(value: object) -> float:
    """Parse a numeric cell; placeholders like '-' become NaN."""
    if isinstance(value, str):
        cleaned = value.replace(",", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return float("nan")
    return float(value)  # type: ignore[arg-type]


def load_price_data(path: str | Path) -> pd.DataFrame:
    """Load an OHLCV xlsx/csv file into an ascending, float-typed frame.

    Returns a DataFrame indexed by ``Date`` (datetime64) with float columns
    ``Open, High, Low, Close, Adj Close, Volume`` sorted oldest first.
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    missing = {"Date", "Adj Close"} - set(df.columns)
    if missing:
        msg = f"Missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    for col in _PRICE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_to_float)

    df = df.sort_values("Date").set_index("Date")
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna(subset=["Adj Close"])


def compute_log_returns(prices: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
    """Compute log returns ``log(p_t / p_{t-1})`` dropping the first NaN."""
    if isinstance(prices, pd.Series):
        p = prices.astype(float).to_numpy()
        rets = np.diff(np.log(p))
        return pd.Series(rets, index=prices.index[1:], name="log_return")
    p = np.asarray(prices, dtype=float)
    return np.diff(np.log(p))


def load_returns(
    path: str | Path,
    *,
    price_column: str = "Adj Close",
) -> pd.Series:
    """Load a price file and return the log-return series (indexed by date)."""
    df = load_price_data(path)
    if price_column not in df.columns:
        msg = f"Column {price_column!r} not found in {path}"
        raise ValueError(msg)
    rets = compute_log_returns(df[price_column])
    assert isinstance(rets, pd.Series)
    return rets
