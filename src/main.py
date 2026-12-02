from __future__ import annotations

from controller import SolverController
from log_utils import configure_session_logging
from solvers import SOLVERS
from ui import run_interactive_selector


def main() -> None:
    configure_session_logging()
    controller = SolverController()
    run_interactive_selector(controller=controller, solvers=SOLVERS)


if __name__ == "__main__":
    main()
