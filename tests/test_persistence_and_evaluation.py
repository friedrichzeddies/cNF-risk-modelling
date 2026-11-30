from pathlib import Path

import numpy as np

from nfriskmodelling.evaluation import (
    backtest_summary,
    compare_unconditional,
    make_windows,
    rolling_risk_evaluation,
)
from nfriskmodelling.models.baselines import (
    GaussianBaseline,
    RollingGaussianBaseline,
    RollingHistoricalBaseline,
)
from nfriskmodelling.models.conditional_flow import fit_conditional_flow
from nfriskmodelling.models.unconditional_flow import fit_unconditional_flow
from nfriskmodelling.models.wrappers import ConditionalFlowDensity, FlowDensity
from nfriskmodelling.persistence import (
    load_conditional,
    load_unconditional,
    save_conditional,
    save_unconditional,
)


def _returns(n: int = 300, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_t(df=5, size=n) * 0.01).astype(np.float32)


def test_unconditional_roundtrip(tmp_path: Path) -> None:
    rets = _returns()
    artifacts = fit_unconditional_flow(
        rets,
        num_layers=2,
        hidden_features=16,
        num_blocks=1,
        num_bins=8,
        epochs=2,
        batch_size=64,
        show_progress=False,
    )
    path = tmp_path / "uncond.pt"
    save_unconditional(
        artifacts,
        path,
        config={
            "num_layers": 2,
            "hidden_features": 16,
            "num_blocks": 1,
            "num_bins": 8,
            "tail_bound": 4.0,
        },
    )
    loaded = load_unconditional(path)
    x = rets[:20]
    np.testing.assert_allclose(
        FlowDensity(artifacts).log_prob(x), FlowDensity(loaded).log_prob(x), rtol=1e-5
    )


def test_conditional_roundtrip(tmp_path: Path) -> None:
    rets = _returns()
    artifacts = fit_conditional_flow(
        rets,
        window_size=10,
        num_layers=2,
        hidden_features=16,
        num_blocks=1,
        num_bins=8,
        epochs=2,
        batch_size=64,
        show_progress=False,
    )
    path = tmp_path / "cond.pt"
    save_conditional(
        artifacts,
        path,
        config={
            "num_layers": 2,
            "hidden_features": 16,
            "num_blocks": 1,
            "num_bins": 8,
            "tail_bound": 4.0,
        },
    )
    loaded = load_conditional(path)
    assert loaded.window_size == artifacts.window_size
    ctx, tgt = make_windows(rets, 10)
    np.testing.assert_allclose(
        ConditionalFlowDensity(artifacts).log_prob(tgt[:15], ctx[:15]),
        ConditionalFlowDensity(loaded).log_prob(tgt[:15], ctx[:15]),
        rtol=1e-5,
    )


def test_compare_unconditional_table() -> None:
    rets = _returns()
    models = {"gaussian": GaussianBaseline().fit(rets)}
    table = compare_unconditional(models, rets)
    assert list(table.columns) == ["model", "mean_log_likelihood"]
    assert table.shape[0] == 1


def test_rolling_backtest_summary() -> None:
    rets = _returns(n=400).astype(np.float64)
    w = 10
    models = {
        "rolling_gauss": RollingGaussianBaseline(window_size=w).fit(rets),
        "rolling_hist": RollingHistoricalBaseline(window_size=w).fit(rets),
    }
    result = rolling_risk_evaluation(models, rets, alpha=0.05, n_samples=500, seed=0)
    summary = backtest_summary(result, alpha=0.05)
    assert set(summary["model"]) == {"rolling_gauss", "rolling_hist"}
    assert np.all((summary["violation_rate"] >= 0) & (summary["violation_rate"] <= 1))
    assert result.forecasts["rolling_gauss"]["var"].shape == (rets.size - w,)
