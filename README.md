# nfriskmodelling

Conditional normalizing flows for financial risk modelling: estimate the
conditional distribution of next-period returns $p(r_{t+1} | r_{t-1..t-k})$ and
derive Value-at-Risk (VaR) and Expected Shortfall (ES) from it, benchmarked
against classical baselines.

## Setup

```bash
uv sync                 # core stack
uv sync --extra dev     # + pytest, ruff, mypy
```

## Quick start

Train a conditional flow on the bundled S&P 500 data and benchmark it:

```bash
python train.py --data data/sp_5yr.xlsx --model conditional \
    --window-size 20 --epochs 1600 --output artifacts/cond.pt
```

Or via the installed console script: `nfrisk-train ...` / `python -m nfriskmodelling ...`.

Unconditional density estimation (flow vs Gaussian/GMM/historical):

```bash
python train.py --model unconditional --output artifacts/uncond.pt
```

## Package layout

```
src/nfriskmodelling/
├── data/loader.py        # xlsx/csv -> clean price frame -> log returns
├── models/
│   ├── unconditional_flow.py   # 1D spline flow, train/fit/sample/log_prob
│   ├── conditional_flow.py     # context-conditioned flow with early stopping
│   ├── baselines.py            # Gaussian, GMM, historical, rolling baselines
│   ├── protocols.py            # UnconditionalDensity / ConditionalDensity
│   └── wrappers.py             # flow artifacts -> protocol adapters
├── risk/metrics.py       # VaR, ES, violation rate, Kupiec, Christoffersen
├── evaluation.py         # NLL comparison, rolling VaR/ES backtest, per-day frames
├── forecasting.py        # multi-step path simulation + price fan charts
├── persistence.py        # save/load trained artifacts (.pt)
└── cli.py                # `nfrisk-train` entry point
```

Notebooks: `01_data_analysis` → `02_density_estimation` → `03_conditional_flow`
→ `04_risk_evaluation` (rolling VaR/ES backtest) → `05_forecast_scenarios`
(20-day context + 5-day fan charts anchored at the last close vs the true
index; position P&L, VaR/ES in dollars, stop-loss trigger calibration) →
`06_regime_analysis` (calibration by volatility regime).

Documentation: `docs/report.pdf` (compiled from `docs/report.tex` — theory,
experiments, results, discussion) and `docs/STUDY_GUIDE.md` (plain-language
walkthrough, glossary, interview Q&A). Figures live in `docs/figures/`.

## Library usage

```python
from nfriskmodelling.data import load_returns
from nfriskmodelling.models import fit_conditional_flow, ConditionalFlowDensity
from nfriskmodelling.evaluation import rolling_risk_evaluation, backtest_summary
from nfriskmodelling.models import RollingHistoricalBaseline
from nfriskmodelling.persistence import save_conditional, load_conditional

rets = load_returns("data/sp_5yr.xlsx").to_numpy()
artifacts = fit_conditional_flow(rets, window_size=20, epochs=1600)
save_conditional(artifacts, "artifacts/cond.pt")

models = {
    "flow": ConditionalFlowDensity(load_conditional("artifacts/cond.pt")),
    "rolling_hist": RollingHistoricalBaseline(window_size=20).fit(rets),
}
result = rolling_risk_evaluation(models, rets, alpha=0.05, n_samples=2000)
print(backtest_summary(result, alpha=0.05))
```

## Methodology

- **Model**: stack of autoregressive rational-quadratic spline transforms
  (normflows) over a diagonal Gaussian base, conditioned on a trailing
  window of past returns; trained by conditional NLL with AdamW, gradient
  clipping, validation split, and early stopping with best-state restore.
- **Preprocessing**: returns standardized with train-set mean/std; densities
  mapped back to the original scale via the change-of-variables term.
- **Risk measures**: VaR/ES computed from predictive samples per time step;
  backtested with violation rate, Kupiec POF, and Christoffersen independence
  tests. VaR is reported as a positive loss number; a violation is r < -VaR.

## Testing & quality

```bash
python -m pytest          # 25 tests
ruff check src tests train.py && ruff format --check src tests train.py
mypy --ignore-missing-imports src/nfriskmodelling
```

## Scope & limitations

- Single liquid asset, daily frequency, 1D return distribution.
- VaR/ES are sample-based (Monte Carlo), so tail estimates carry sampling
  noise; use large `n_samples` for production.
- The flow conditions only on past returns; exogenous features (macro,
  sentiment) and multivariate extensions are future work (see `tasks.md`).
