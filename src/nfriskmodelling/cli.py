"""Train a normalizing-flow risk model from the command line.

Examples
--------
Unconditional flow on the bundled S&P 500 data:

    python train.py --data data/sp_5yr.xlsx --model unconditional --output artifacts/uncond.pt

Conditional flow with a 20-day context window:

    python train.py --data data/sp_5yr.xlsx --model conditional --window-size 20 \
        --epochs 800 --output artifacts/cond.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nfriskmodelling.data import load_returns
from nfriskmodelling.evaluation import compare_unconditional, make_windows
from nfriskmodelling.models.baselines import (
    GaussianBaseline,
    GMMBaseline,
    HistoricalSimulationBaseline,
    RollingGaussianBaseline,
    RollingHistoricalBaseline,
)
from nfriskmodelling.models.protocols import UnconditionalDensity
from nfriskmodelling.models.conditional_flow import fit_conditional_flow
from nfriskmodelling.models.unconditional_flow import fit_unconditional_flow
from nfriskmodelling.models.wrappers import ConditionalFlowDensity, FlowDensity
from nfriskmodelling.persistence import save_conditional, save_unconditional


def _split(returns: np.ndarray, test_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    n_test = max(1, int(round(returns.size * test_fraction)))
    return returns[:-n_test], returns[-n_test:]


def _train_unconditional(args: argparse.Namespace) -> int:
    rets = load_returns(args.data).to_numpy()
    train, test = _split(rets, args.test_fraction)

    artifacts = fit_unconditional_flow(
        train,
        num_layers=args.num_layers,
        hidden_features=args.hidden_features,
        num_blocks=args.num_blocks,
        num_bins=args.num_bins,
        tail_bound=args.tail_bound,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        show_progress=not args.quiet,
    )

    flow = FlowDensity(artifacts)
    baselines: dict[str, UnconditionalDensity] = {
        "gaussian": GaussianBaseline().fit(train),
        "gmm": GMMBaseline(n_components=args.gmm_components).fit(train),
        "historical": HistoricalSimulationBaseline().fit(train),
    }
    table = compare_unconditional({"flow": flow, **baselines}, test)
    print("\nHeld-out mean log-likelihood (higher is better):")
    print(table.to_string(index=False))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_unconditional(
            artifacts,
            out,
            config={
                "num_layers": args.num_layers,
                "hidden_features": args.hidden_features,
                "num_blocks": args.num_blocks,
                "num_bins": args.num_bins,
                "tail_bound": args.tail_bound,
            },
        )
        print(f"\nSaved artifact to {out}")
    return 0


def _train_conditional(args: argparse.Namespace) -> int:
    rets = load_returns(args.data).to_numpy()
    train, test = _split(rets, args.test_fraction)

    artifacts = fit_conditional_flow(
        train,
        window_size=args.window_size,
        num_layers=args.num_layers,
        hidden_features=args.hidden_features,
        num_blocks=args.num_blocks,
        num_bins=args.num_bins,
        tail_bound=args.tail_bound,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        validation_fraction=args.validation_fraction,
        patience=args.patience,
        seed=args.seed,
        show_progress=not args.quiet,
    )

    # Conditional NLL on the held-out tail vs unconditional baselines.
    flow = ConditionalFlowDensity(artifacts)
    ctx_test, tgt_test = make_windows(test, args.window_size)

    flow_nll = -float(np.mean(flow.log_prob(tgt_test, ctx_test)))
    uncond_ll = GaussianBaseline().fit(train).log_prob(tgt_test).mean()
    gmm_ll = (
        GMMBaseline(n_components=args.gmm_components)
        .fit(train)
        .log_prob(tgt_test)
        .mean()
    )
    hist_ll = HistoricalSimulationBaseline().fit(train).log_prob(tgt_test).mean()
    rolling_hist = RollingHistoricalBaseline(window_size=args.window_size).fit(train)
    rolling_gauss = RollingGaussianBaseline(window_size=args.window_size).fit(train)
    rh_nll = -float(np.mean(rolling_hist.log_prob(tgt_test, ctx_test)))
    rg_nll = -float(np.mean(rolling_gauss.log_prob(tgt_test, ctx_test)))

    print("\nHeld-out conditional NLL (lower is better):")
    print(f"  conditional flow      : {flow_nll:.4f}")
    print(f"  rolling historical    : {rh_nll:.4f}")
    print(f"  rolling gaussian      : {rg_nll:.4f}")
    print("Held-out mean log-likelihood of unconditional baselines (higher is better):")
    print(f"  gaussian              : {uncond_ll:.4f}")
    print(f"  gmm                   : {gmm_ll:.4f}")
    print(f"  historical (KDE)      : {hist_ll:.4f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_conditional(
            artifacts,
            out,
            config={
                "num_layers": args.num_layers,
                "hidden_features": args.hidden_features,
                "num_blocks": args.num_blocks,
                "num_bins": args.num_bins,
                "tail_bound": args.tail_bound,
            },
        )
        print(f"\nSaved artifact to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train normalizing-flow risk models.")
    p.add_argument("--data", default="data/sp_5yr.xlsx", help="Path to OHLCV xlsx/csv.")
    p.add_argument(
        "--model", choices=["unconditional", "conditional"], default="conditional"
    )
    p.add_argument("--window-size", type=int, default=20)
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--hidden-features", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=3)
    p.add_argument("--num-bins", type=int, default=16)
    p.add_argument("--tail-bound", type=float, default=4.0)
    p.add_argument("--epochs", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=120)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--gmm-components", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--output", default=None, help="Where to save the trained artifact (.pt)."
    )
    p.add_argument("--quiet", action="store_true", help="Disable progress bars.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.model == "unconditional":
        return _train_unconditional(args)
    return _train_conditional(args)


if __name__ == "__main__":
    raise SystemExit(main())
