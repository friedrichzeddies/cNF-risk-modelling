import numpy as np
import pytest

from nfriskmodelling.evaluation import per_day_frame, rolling_risk_evaluation
from nfriskmodelling.forecasting import price_paths_from_returns, simulate_return_paths
from nfriskmodelling.models.baselines import (
    RollingGaussianBaseline,
    RollingHistoricalBaseline,
)


def _returns(n: int = 300, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_t(df=5, size=n) * 0.01


def test_simulate_return_paths_shape_and_reproducibility() -> None:
    rets = _returns()
    model = RollingGaussianBaseline(window_size=10).fit(rets)
    ctx = rets[-10:]
    p1 = simulate_return_paths(model, ctx, horizon=5, n_paths=20, seed=0)
    p2 = simulate_return_paths(model, ctx, horizon=5, n_paths=20, seed=0)
    assert p1.shape == (20, 5)
    assert np.all(np.isfinite(p1))
    np.testing.assert_array_equal(p1, p2)  # seeded -> reproducible (numpy baselines)


def test_simulate_rejects_short_context() -> None:
    rets = _returns()
    model = RollingHistoricalBaseline(window_size=10).fit(rets)
    with pytest.raises(ValueError, match="window_size"):
        simulate_return_paths(model, rets[-5:], horizon=3, n_paths=4)


def test_price_paths_from_returns() -> None:
    rp = np.array([[0.01, -0.02, 0.0], [0.0, 0.0, 0.01]])
    pp = price_paths_from_returns(100.0, rp)
    assert pp.shape == (2, 4)
    assert np.all(pp[:, 0] == 100.0)
    np.testing.assert_allclose(pp[0, 1], 100.0 * np.exp(0.01))
    np.testing.assert_allclose(pp[0, 2], 100.0 * np.exp(0.01 - 0.02))
    with pytest.raises(ValueError, match="positive"):
        price_paths_from_returns(-1.0, rp)


def test_per_day_frame_columns() -> None:
    rets = _returns(n=200)
    w = 10
    models = {"rg": RollingGaussianBaseline(window_size=w).fit(rets)}
    result = rolling_risk_evaluation(models, rets, alpha=0.05, n_samples=200, seed=0)
    df = per_day_frame(result, "rg")
    assert list(df.columns) == ["realized", "var", "es", "violation"]
    assert len(df) == rets.size - w
    assert df["violation"].dtype == bool
    with pytest.raises(KeyError):
        per_day_frame(result, "nope")
