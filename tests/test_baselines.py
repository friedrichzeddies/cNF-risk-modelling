import numpy as np
import pytest

from nfriskmodelling.models.baselines import (
    GaussianBaseline,
    GMMBaseline,
    HistoricalSimulationBaseline,
    RollingGaussianBaseline,
    RollingHistoricalBaseline,
)


def _fat_tailed_returns(n: int = 4000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_t(df=4, size=n) * 0.01).astype(np.float64)


def test_gaussian_baseline_fit_and_eval() -> None:
    rets = _fat_tailed_returns()
    model = GaussianBaseline().fit(rets)
    ll = model.log_prob(rets)
    assert ll.shape == (rets.size,)
    assert np.all(np.isfinite(ll))
    samples = model.sample(1000)
    assert samples.shape == (1000,)
    assert samples.std() == pytest.approx(model.std, rel=0.1)


def test_gmm_beats_gaussian_on_fat_tailed_data() -> None:
    rets = _fat_tailed_returns()
    gmm = GMMBaseline(n_components=3).fit(rets)
    gauss = GaussianBaseline().fit(rets)
    assert gmm.log_prob(rets).mean() > gauss.log_prob(rets).mean()
    assert gmm.sample(500).shape == (500,)


def test_historical_baseline() -> None:
    rets = _fat_tailed_returns()
    model = HistoricalSimulationBaseline().fit(rets)
    assert model.log_prob(rets[:50]).shape == (50,)
    assert model.sample(200).shape == (200,)


def test_rolling_baselines_shapes() -> None:
    rets = _fat_tailed_returns(n=500)
    w = 20
    contexts = np.stack([rets[i : i + w] for i in range(rets.size - w)])
    targets = rets[w:]
    for model in (
        RollingHistoricalBaseline(window_size=w),
        RollingGaussianBaseline(window_size=w),
    ):
        model.fit(rets)
        ll = model.log_prob(targets, contexts)
        assert ll.shape == (targets.size,)
        assert np.all(np.isfinite(ll))
        s = model.sample(contexts[:5], n_samples_per_context=8)
        assert s.shape == (5, 8)


def test_unfitted_baselines_raise() -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        GMMBaseline().log_prob(np.array([0.0]))
    with pytest.raises(RuntimeError, match="fitted"):
        HistoricalSimulationBaseline().sample(10)
