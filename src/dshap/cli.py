"""Command line interface for dshap-engine."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from dshap._version import package_version
from dshap.exact import exact_shapley
from dshap.games import SyntheticGame
from dshap.tmc import tmc_shapley


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dshap",
        description="Data Shapley valuation engine (exact oracle + Monte Carlo estimators).",
    )
    parser.add_argument("--version", action="version", version=f"dshap {package_version()}")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser(
        "demo",
        help="run the built-in exact-vs-Monte-Carlo check on a synthetic game",
    )
    demo.add_argument("--n", type=int, default=8, help="number of players (default: 8)")
    demo.add_argument(
        "--permutations",
        type=int,
        default=20_000,
        help="Monte Carlo orderings to sample (default: 20000)",
    )
    demo.add_argument("--seed", type=int, default=0, help="base seed (default: 0)")
    return parser


def _run_demo(n: int, permutations: int, seed: int) -> int:
    game = SyntheticGame(n, seed=seed)
    exact = exact_shapley(game, n)
    mc = tmc_shapley(game, n, n_permutations=permutations, seed=seed)
    error = np.abs(mc.phi - exact.phi)

    print(f"game: SyntheticGame(n={n}, seed={seed})")
    print(f"permutations: {permutations}")
    print()
    print(f"{'index':>5}  {'exact':>12}  {'tmc':>12}  {'|error|':>12}")
    for index in range(n):
        print(
            f"{index:>5}  {exact.phi[index]:>12.6f}  {mc.phi[index]:>12.6f}  {error[index]:>12.6f}"
        )
    print()
    print(f"max |error|          : {float(error.max()):.6f}")
    print(f"max standard error   : {mc.max_abs_error:.6f}")
    print(
        "efficiency residual  : "
        f"exact={exact.efficiency_residual:.3e}  tmc={mc.efficiency_residual:.3e}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:  # noqa: RET503 - argparse.error is NoReturn
    """Entry point for the ``dshap`` console script."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        n = int(args.n)
        permutations = int(args.permutations)
        seed = int(args.seed)
        if n < 1:
            parser.error("--n must be positive")
        if permutations < 1:
            parser.error("--permutations must be positive")
        if seed < 0:
            parser.error("--seed must be non-negative")
        return _run_demo(n, permutations, seed)

    parser.error(f"unknown command {args.command!r}")
