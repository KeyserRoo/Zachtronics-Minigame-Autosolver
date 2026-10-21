from __future__ import annotations

from controller import SolverController
from solvers import SOLVERS
from ui import run_interactive_selector


def main() -> None:
    controller = SolverController()
    run_interactive_selector(controller=controller, solvers=SOLVERS)


if __name__ == "__main__":
    main()
