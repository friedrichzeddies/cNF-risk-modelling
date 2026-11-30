from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfriskmodelling.data import compute_log_returns, load_price_data, load_returns

DATA = Path(__file__).resolve().parents[1] / "data" / "sp_5yr.xlsx"


def test_load_price_data_normalizes_strings_and_sorts() -> None:
    df = load_price_data(DATA)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert df["Adj Close"].dtype == np.float64
    assert df["Volume"].dtype == np.float64
    assert np.all(df["Adj Close"] > 0)


def test_load_returns_matches_manual_log_returns() -> None:
    rets = load_returns(DATA)
    df = load_price_data(DATA)
    expected = np.diff(np.log(df["Adj Close"].to_numpy()))
    assert len(rets) == len(expected)
    np.testing.assert_allclose(rets.to_numpy(), expected, rtol=1e-12)


def test_compute_log_returns_array_input() -> None:
    prices = np.array([100.0, 101.0, 99.0])
    rets = compute_log_returns(prices)
    np.testing.assert_allclose(rets, np.log([101.0 / 100.0, 99.0 / 101.0]))


def test_load_price_data_missing_column(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Date": ["2024-01-01"], "Close": [1.0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="Adj Close"):
        load_price_data(bad)
