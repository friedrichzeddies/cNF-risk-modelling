# Study Guide: Conditional Normalizing Flows for Financial Risk

A plain-language + technical walkthrough of this project, written so you can
explain it to anyone — from a curious friend to an interviewer.

---

## Part 1 — The story in plain language

**The question.** If I hold a stock today, how bad could tomorrow be? Not "what
will happen" — "what is the *distribution* of possible outcomes, and how much
can I lose in the worst 5% of cases?"

**The classic answer is too rigid.** Most textbooks say: returns are Gaussian
(normal distribution), so risk = mean + z-score × volatility. Real markets
break this: crashes are far more frequent than a bell curve predicts ("fat
tails"), and calm periods cluster with calm, panic with panic ("volatility
clustering"). A bell curve systematically **underestimates** how often big
losses happen.

**The idea of this project.** Instead of assuming a shape, *learn* the shape
from data — and learn how the shape **changes depending on recent history**.
If the last 20 days were wild, tomorrow's distribution should have fatter tails.
That is the "conditional" part: `p(tomorrow's return | last 20 days)`.

**The tool: a normalizing flow.** Imagine a machine that takes random numbers
from a simple bell curve and stretches/bends them into exactly the shape of
real returns — like kneading dough into a specific form. Because the
transformation is invertible and we know its math exactly, we get three things:
1. a **formula for how likely** any return is (likelihood) → train the machine
   by maximizing it,
2. the ability to **generate realistic fake returns** (sampling) → simulate
   thousands of tomorrows and read off the worst ones,
3. the ability to **invert** it → exact quantiles.

**The risk numbers.** From simulated tomorrows we compute:
- **VaR (Value at Risk)** at 5%: "in the worst 5% of days, losses exceed X".
  E.g. VaR = 2% means: on 1 day in 20, you lose more than 2%.
- **ES (Expected Shortfall)**: "on those worst 5% of days, my *average* loss
  is Y". ES answers "if it goes bad, how bad on average?" — VaR only tells
  you the threshold.

**How we check we're right.** Run the model over history, day by day, and count
how often reality was worse than the predicted VaR. If the model says 5% and
reality violates 5% of the time, it's **calibrated**. Two statistical tests
(Kupiec, Christoffersen) check this formally.

---

## Part 2 — Glossary (terms explained for a general crowd)

| Term | Plain meaning | In this project |
|---|---|---|
| Log return | `log(p_t / p_{t-1})`; approx. % change, additive over time | `data/loader.py: compute_log_returns` |
| Distribution p(r) | The "shape" of all possible returns, with probabilities | learned by the flow |
| Conditional distribution p(r\|x) | The shape of returns *given* extra info x | x = last 20 returns |
| Normalizing flow | Invertible neural transform that morphs a simple distribution into a complex one | spline layers in `models/conditional_flow.py` |
| Base distribution | The simple distribution we start from (standard Gaussian) | `DiagGaussian(1)` |
| Change of variables | `p(x) = p(z)·\|det J\|` — how densities transform under invertible maps; gives exact likelihood | the `- log σ` term in `conditional_log_likelihood` |
| Rational-quadratic spline | A smooth, invertible piecewise curve with `num_bins` knots; linear tails outside `±tail_bound` | `AutoregressiveRationalQuadraticSpline` |
| Context / conditioning | The network that produces spline parameters reads the past window | `num_context_channels=window_size` |
| NLL (negative log-likelihood) | "Surprise" of the data under the model; lower = better fit. Training minimizes it (= maximum likelihood) | loss in `train_conditional_flow` |
| Standardization | z = (r − μ)/σ so the model works near unit scale | `prepare_conditional_tensors` |
| VaR α | Loss level exceeded only α% of the time; reported positive. Violation: return < −VaR | `risk/metrics.py: value_at_risk` |
| ES α | Average loss *given* the loss exceeds VaR. "Coherent" risk measure | `risk/metrics.py: expected_shortfall` |
| Violation rate | Fraction of days where reality was worse than VaR; should ≈ α | `risk/metrics.py: violation_rate` |
| Kupiec test | Statistical test: is the violation rate consistent with α? (calibration) | `kupiec_test` |
| Christoffersen test | Are violations independent over time, or clustered? (missed dynamics) | `christoffersen_test` |
| Backtesting | Replaying the model over history to check its risk forecasts | `evaluation.rolling_risk_evaluation` |
| Baseline | A simpler model to beat: Gaussian, GMM, historical simulation | `models/baselines.py` |
| Early stopping | Stop training when validation loss stops improving; keep best weights | `train_conditional_flow` |
| GARCH | Classical Wall-Street model: conditional *Gaussian* with time-varying volatility. We beat its shape assumption | mentioned in `tasks.md` |
| GMM | Gaussian Mixture Model — a fixed sum of bell curves; flexible but less so than a flow | `GMMBaseline` |

---

## Part 3 — The technical deep dive (interview level)

### 3.1 Problem formulation

Model the one-step conditional density of log returns:

```
p(r_{t+1} | r_t, ..., r_{t-k+1}),   k = window_size = 20
```

Pairs are built by a sliding window: `build_context_target_pairs`.

### 3.2 Why normalizing flows

A flow is an invertible map `z = f(x; θ)` with base density `p_Z`. Exact density
via change of variables:

```
p_X(x) = p_Z(f(x)) · |det ∂f/∂x|
```

This yields exact log-likelihood (trainable by MLE), sampling, and inversion —
all three are needed for risk: likelihood for honest model comparison,
sampling for Monte Carlo VaR/ES, inversion for quantiles.

### 3.3 Architecture

- Stack of `num_layers=12` **autoregressive rational-quadratic spline** layers,
  `num_bins=16` knots, `tail_bound=4` (in standardized space), linear tails
  outside → stable extrapolation, `init_identity=True` for stable start.
- Each layer's spline parameters (knot x/y, slopes) are emitted by an MLP with
  `num_hidden_channels=128`, `num_blocks=3` residual blocks, which **also
  consumes the 20-day context** (`num_context_channels=20`). This is the
  conditioning mechanism: the context warps the entire conditional shape.
- Base: `DiagGaussian(1)`.

### 3.4 Training

Minimize conditional NLL on standardized returns:

```
L = −mean log p(r_{t+1} | context)
```

- AdamW, lr 7e-4, weight decay 1e-5, grad clip 5.0 (Jacobian terms can explode)
- 80/20 split, early stopping patience 120, best-state restore
- Seed fixed → reproducible

Density mapped back to raw returns: `log p_r(r) = log p_z((r−μ)/σ) − log σ`.

### 3.5 From density to risk

Per day t, sample `n_samples` from `p(r_{t+1} | window_t)`; then with losses
`L = −r`:

```
VaR_α = quantile(L, 1−α)          ES_α = mean(L | L ≥ VaR_α)
```

Violation when `r < −VaR_α`. Rolling backtest over the test period
(`evaluation.rolling_risk_evaluation`).

### 3.6 Validation of risk forecasts

| Check | Target | Function |
|---|---|---|
| Violation rate | ≈ α | `violation_rate` |
| Kupiec POF | p-value not tiny → calibrated | `kupiec_test` |
| Christoffersen | p-value not tiny → no clustering of misses | `christoffersen_test` |

Baselines: Gaussian, GMM(3), historical KDE (unconditional); rolling-historical,
rolling-Gaussian (conditional). Honest result on this data (~1000 train points):
the flow clearly beats the conditional baselines on held-out log-likelihood
(3.40 vs 3.33 rolling-Gaussian) and ties the unconditional GMM (3.41) on the
marginal — with so little data, GMM/KDE are strong on a 1D marginal. The flow's
real edge is tail calibration and regime behavior (notebooks 04/06), where it
stays calibrated (Kupiec p > 0.01) while rolling-historical over-violates in
the 1% tail.

### 3.7 Code map

| Concept | Location |
|---|---|
| End-to-end pipeline | `src/nfriskmodelling/cli.py`, root `train.py` |
| Context windows | `models/conditional_flow.py: build_context_target_pairs` |
| Model definition | `models/conditional_flow.py: build_conditional_flow` |
| Training loop | `models/conditional_flow.py: train_conditional_flow` |
| Standardization / change of variables | `models/conditional_flow.py: conditional_log_likelihood` |
| VaR / ES / tests | `risk/metrics.py` |
| Rolling backtest | `evaluation.py` |
| Baselines | `models/baselines.py` |
| Model save/load | `persistence.py` |
| Data loading | `data/loader.py` |

### 3.8 Limitations (say these proactively)

- 1D, daily, single asset; no exogenous variables yet
- VaR/ES are sample-based → Monte Carlo noise in the tail; raise `n_samples`
- Spline tails are linear beyond `tail_bound` → extreme events extrapolated, not learned
- ~1250 samples → overfitting risk, mitigated by early stopping
- Regime shifts (2008, 2020) can still break calibration → Phase 5 analysis

---

## Part 4 — Interview Q&A (short answers)

**Why flows instead of a GMM?**
Exact likelihood + unlimited shape flexibility + sampling/inversion in one
model. A GMM is a fixed sum of Gaussians — it can approximate fat tails only
by spending components on them, and gets clunky in higher dimensions.

**Why not GARCH?**
GARCH models *time-varying volatility* but assumes Gaussian (or fixed)
innovations. Real return distributions are skewed and fat-tailed; the flow
learns the actual conditional distribution instead of assuming its shape.

**Why standardize?**
Keeps the spline domain near unit scale where optimization is stable; the
`- log σ` term restores the correct density on the raw scale (change of
variables).

**How do you know your VaR is trustworthy?**
Backtest: violation rate ≈ α, Kupiec POF doesn't reject calibration,
Christoffersen doesn't reject independence. Plus comparison against Gaussian/
historical baselines on held-out NLL.

**What is the loss you minimize?**
Negative log-likelihood — i.e., maximum likelihood estimation of the
conditional density. No heuristic, statistically principled.

**What would you do next?**
Multivariate flows for portfolio risk, LSTM/Transformer context encoder,
regime analysis (calm vs crisis), inverse-CDF VaR instead of sampling,
exogenous features (macro, sentiment).

---

## Part 5 — How to run things

```bash
# tests / lint
.venv/bin/python -m pytest tests/ -q

# train + benchmark (CLI)
python train.py --data data/sp_5yr.xlsx --model conditional \
    --window-size 20 --epochs 1600 --output artifacts/cond.pt
python train.py --model unconditional --output artifacts/uncond.pt

# notebooks
jupyter lab notebooks/        # 01 analysis, 02 density, 03 conditional,
                              # 04 risk backtest, 05 forecast scenarios, 06 regimes
```

## Part 6 — Multi-step scenarios and regime analysis (notebooks 05/06)

**Multi-step simulation** (`forecasting.simulate_return_paths`): sample one
day, slide it into the context window, repeat. Used in
`05_forecast_scenarios.ipynb`, reframed around a position question: "I hold
$10,000 today — what is my 5-day P&L distribution, VaR/ES in dollars, and how
often would a VaR-based stop trigger?". Each fan chart shows the past 20 days
(the exact context window), then the 5-day fan **anchored at the last close**
with the true path on the same anchor. Key honest findings: daily returns are
nearly unpredictable in *direction* (median 5-day P&L ≈ $0 — the model claims
no edge), but the uncertainty is calibrated: true 5-day return inside the 90%
fan in **92.7%** of 246 test windows (target ~90%), and the 5-day 5% VaR
violation rate was **0.8%** (Kupiec p=0.84, not rejected) — i.e. conservative,
never underestimating risk. On the sample window: 5-day VaR ≈ $304, ES ≈ $391
on a $10k position. Advice framing: size the position to the VaR, set stops at
VaR, expect ES as the average loss when stopped out.

**Regime analysis** (`06_regime_analysis.ipynb`): label each test day by the
tercile of its *past* 20-day volatility (no lookahead), then compare violation
rates per regime. Finding: the flow stays calibrated in all regimes (Kupiec
p > 0.01 everywhere) and is slightly conservative in high-vol periods — its
context conditioning widens VaR exactly when it should, instead of
underestimating risk.
