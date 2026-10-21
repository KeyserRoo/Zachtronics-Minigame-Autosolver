from __future__ import annotations

import threading
import time

from controller import SolverController
from main import main
from solvers import SOLVERS, get_solver


def test_explicit_solver_registry() -> None:
    keys = [s.key for s in SOLVERS]
    assert keys == ["shenzhen", "opus"]
    assert get_solver("shenzhen") is not None
    assert get_solver("opus") is not None
    assert get_solver("unknown") is None


def test_controller_finite_runs() -> None:
    controller = SolverController(stub_solve_seconds=0.05)
    solver = get_solver("shenzhen")
    assert solver is not None

    summary = controller.run_session(
        solver=solver,
        target_runs=3,
        enable_global_esc=False,
    )
    assert summary.completed_runs == 3
    assert summary.target_runs == 3
    assert summary.interrupted is False


def test_controller_unlimited_interrupted() -> None:
    controller = SolverController(stub_solve_seconds=0.05)
    solver = get_solver("opus")
    assert solver is not None

    stop_event = threading.Event()

    def trigger_stop() -> None:
        time.sleep(0.08)
        stop_event.set()

    stopper = threading.Thread(target=trigger_stop, daemon=True)
    stopper.start()

    summary = controller.run_session(
        solver=solver,
        target_runs=None,  # Unlimited
        stop_event=stop_event,
        enable_global_esc=False,
    )
    assert summary.interrupted is True
    assert summary.completed_runs >= 1


def test_cli_list_flag() -> None:
    assert main(["--list"]) == 0
