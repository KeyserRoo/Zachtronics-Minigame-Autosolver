from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from controller import SolverController
from solvers import SOLVERS, get_solver
from ui import run_interactive_selector


def build_parser() -> argparse.ArgumentParser:
    valid_keys = ", ".join(s.key for s in SOLVERS)
    parser = argparse.ArgumentParser(
        description="Zachtronics Minigame Autosolver — Interactive Level Selector & Runner"
    )
    parser.add_argument(
        "game",
        nargs="?",
        help=f"Optional solver key to start immediately ({valid_keys})",
    )
    parser.add_argument(
        "-n",
        "--runs",
        type=int,
        default=None,
        help="Number of successful finishes before stopping (default: Unlimited)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available minigame solvers and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        print("Available Zachtronics Minigame Solvers:")
        for solver in SOLVERS:
            print(f"  {solver.key:<10} {solver.display_name}")
        return 0

    initial_solver = None
    if args.game:
        initial_solver = get_solver(args.game)
        if initial_solver is None:
            valid = ", ".join(s.key for s in SOLVERS)
            print(f"Unknown solver '{args.game}'. Valid options: {valid}", file=sys.stderr)
            return 2

    if args.runs is not None and args.runs <= 0:
        print("--runs must be a positive integer.", file=sys.stderr)
        return 2

    controller = SolverController()
    run_interactive_selector(
        controller=controller,
        solvers=SOLVERS,
        initial_solver=initial_solver,
        initial_target_runs=args.runs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
