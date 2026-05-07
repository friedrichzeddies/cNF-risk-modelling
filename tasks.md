# Task Sheet: Conditional Normalizing Flow for Financial Risk Modelling

## Objective

Develop a probabilistic model for financial returns that estimates the **conditional distribution of next-period returns**:

    p(r_{t+1} | x_t)

where x_t represents historical information (e.g., past returns). Use this model to derive and evaluate **risk measures** such as Value-at-Risk (VaR) and Expected Shortfall (ES).

---

## Scope

- Asset: Single liquid asset (e.g., S&P 500 ETF or BTC)
- Frequency: Daily data (initially)
- Modeling focus: 1D return distribution
- Methods: Normalizing Flows (primary), classical baselines (secondary)

---

## Phase 1 — Data Analysis and Statistical Properties

### Tasks

- Acquire historical price data
- Compute log returns
- Analyze statistical properties:
  - Distribution (histogram)
  - QQ-plot vs Gaussian
  - Autocorrelation (returns and squared returns)

### Deliverables

- Notebook: `01_data_analysis.ipynb`
- Plots demonstrating:
  - Non-Gaussianity (fat tails, skewness)
  - Volatility clustering

### Acceptance Criteria

- Clear empirical evidence that Gaussian assumption is violated

---

## Phase 2 — Unconditional Density Estimation

### Tasks

- Model the marginal distribution:

      p(r_t)

- Implement a Normalizing Flow (e.g., RealNVP, MAF)
- Fit baseline models:
  - Gaussian
  - Gaussian Mixture Model (GMM)

### Evaluation

- Log-likelihood on held-out data
- Visual comparison:
  - Empirical vs learned density
  - Sample quality

### Deliverables

- Module: `models/unconditional_flow.py`
- Notebook: `02_density_estimation.ipynb`
- Comparative plots and likelihood table

### Acceptance Criteria

- Flow model outperforms Gaussian baseline in likelihood
- Flow captures tail behavior more accurately

### Hints

- Use libraries such as `nflows`, `pyro`, or `torch.distributions`
- Begin with low-capacity models; increase complexity only if justified

---

## Phase 3 — Conditional Density Estimation

### Tasks

- Model the conditional distribution:

      p(r_{t+1} | r_t, r_{t-1}, ..., r_{t-k})

- Define context window (e.g., k = 20)
- Implement conditional flow:
  - Flow parameters conditioned on context via:
    - MLP (baseline)
    - LSTM (recommended)

### Evaluation

- Negative log-likelihood on test set
- Stability across time

### Deliverables

- Module: `models/conditional_flow.py`
- Training script: `train.py`

### Acceptance Criteria

- Model trains stably
- Conditional likelihood improves over unconditional model

### Hints

- Normalize inputs (zero mean, unit variance)
- Monitor overfitting (small datasets, high noise)

---

## Phase 4 — Risk Estimation

### Tasks

- Use the learned conditional distribution to compute:
  - Value-at-Risk (VaR) at level α (e.g., 5%)
  - Expected Shortfall (ES)

- Implement rolling evaluation:
  - At each time t, predict distribution of r\_{t+1}
  - Compare predicted risk with realized return

### Baselines

- Historical VaR
- Gaussian VaR
- (Optional) GARCH-based VaR

### Evaluation Metrics

- VaR violation rate (expected ≈ α)
- Calibration (coverage accuracy)
- Visual inspection (VaR vs realized returns)

### Deliverables

- Module: `risk/metrics.py`
- Notebook: `03_risk_evaluation.ipynb`

### Acceptance Criteria

- Empirical violation rate close to nominal level
- Flow-based VaR improves over Gaussian baseline

### Hints

- VaR can be estimated via sampling or inverse CDF
- ES requires tail expectation; ensure sufficient tail samples

---

## Phase 5 — Regime and Robustness Analysis

### Tasks

- Identify different market regimes:
  - Low volatility vs high volatility periods
- Evaluate model performance across regimes:
  - Likelihood
  - VaR calibration

### Stress Testing

- Analyze known crisis periods (e.g., 2008, 2020)
- Check for systematic underestimation of risk

### Deliverables

- Notebook: `04_regime_analysis.ipynb`

### Acceptance Criteria

- Clear analysis of model limitations under regime shifts
- Identification of failure modes

### Hints

- Segment data by rolling volatility
- Compare metrics across segments

---

## Final Deliverables

### Codebase

- Structured repository:
  - `models/`
  - `risk/`
  - `notebooks/`
  - `train.py`

### Documentation

- `README.md` including:
  - Problem formulation
  - Methodology
  - Results
  - Limitations

## Project Scaffold

- Package name: `nfriskmodelling`
- Build backend: `hatchling`
- Environment manager: `uv`
- Core focus: data analysis plus optional PyTorch and `normflows` extras

### Required Results

1. Statistical validation:
   - Evidence of non-Gaussian returns

2. Model comparison:
   - Flow vs Gaussian vs GMM

3. Risk estimation:
   - VaR predictions
   - Violation rates

4. Robustness:
   - Performance across regimes

---

## Evaluation Criteria

- Correct probabilistic formulation
- Sound implementation of Normalizing Flows
- Appropriate baselines and comparisons
- Quality of empirical evaluation
- Clarity of documentation and reproducibility

---

## Optional Extensions

- Transformer-based conditioning
- Latent variable models (flow + VAE hybrid)
- Multivariate extension (portfolio setting)
- Incorporation of exogenous features (macro, sentiment)

---
