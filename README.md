# nfriskmodelling

`nfriskmodelling` is a Python project for financial risk analysis with a focus on
data exploration, conditional density estimation, and normalizing flows.

## Setup with uv

Create the environment and install the core analysis stack:

```bash
uv sync
```

Install notebook and flow extras when you need them:

```bash
uv sync --extra notebooks --extra flows
```

For development tooling:

```bash
uv sync --extra dev
```

## Package layout

- `src/nfriskmodelling/` main package
- `src/nfriskmodelling/models/` flow and baseline model code
- `src/nfriskmodelling/risk/` VaR and ES utilities
- `notebooks/` analysis notebooks
- `data/` source data and intermediate artifacts

## Scope

The initial dependency set is suited for:

- exploratory data analysis
- statistical validation of return distributions
- classical baselines such as Gaussian and GMM models
- deep learning experiments with PyTorch
- normalizing flows with `normflows`
