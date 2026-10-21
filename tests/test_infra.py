from __future__ import annotations

import threading
import time
from collections.abc import Sequence

from controller import SolverController, WindowSnapshot
from main import main
from solvers import SOLVERS, get_solver


def test_explicit_solver_registry() -> None:
    keys = [s.key for s in SOLVERS]
    assert keys == ["shenzhen", "opus"]
    assert get_solver("shenzhen") is not None
    assert get_solver("opus") is not None
    assert get_solver("unknown") is None


def test_controller_finite_runs() -> None:
    controller = SolverController(stub_solve_seconds=0.05, dry_run_wait_seconds=0.05)
    solver = get_solver("shenzhen")
    assert solver is not None

    summary = controller.run_session(
        solver=solver,
        target_runs=3,
        enable_global_esc=False,
        enforce_window_focus=False,
    )
    assert summary.completed_runs == 3
    assert summary.target_runs == 3
    assert summary.interrupted is False


def test_controller_unlimited_interrupted() -> None:
    controller = SolverController(stub_solve_seconds=0.05, dry_run_wait_seconds=0.05)
    solver = get_solver("opus")
    assert solver is not None

    stop_event = threading.Event()

    def trigger_stop() -> None:
        time.sleep(0.08)
        stop_event.set()

    threading.Thread(target=trigger_stop, daemon=True).start()

    summary = controller.run_session(
        solver=solver,
        target_runs=None,
        stop_event=stop_event,
        enable_global_esc=False,
        enforce_window_focus=False,
    )
    assert summary.interrupted is True
    assert summary.completed_runs >= 1


def test_waits_for_focus_at_start_and_captures_pid() -> None:
    """When the game is open but unfocused, waits until focused and captures game_pid."""
    focused = [False]
    statuses: list[str] = []

    def fake_inspector(_patterns: Sequence[str]) -> WindowSnapshot:
        return WindowSnapshot(
            game_pid=4242,
            game_is_focused=focused[0],
            frontmost_app="SHENZHEN I/O" if focused[0] else "Ghostty",
        )

    controller = SolverController(
        stub_solve_seconds=0.05,
        dry_run_wait_seconds=0.05,
        window_inspector=fake_inspector,
    )
    solver = get_solver("shenzhen")
    assert solver is not None

    def simulate_user_alt_tab() -> None:
        time.sleep(0.12)
        focused[0] = True

    threading.Thread(target=simulate_user_alt_tab, daemon=True).start()

    summary = controller.run_session(
        solver=solver,
        target_runs=1,
        on_status=lambda _c, msg: statuses.append(msg),
        enable_global_esc=False,
        enforce_window_focus=True,
    )
    assert any("Waiting for SHENZHEN I/O" in s for s in statuses)
    assert controller.active_game_pid == 4242
    assert summary.completed_runs == 1
    assert summary.interrupted is False


def test_dry_run_countdown_when_game_not_open() -> None:
    """When the game is not running at all, waits dry_run_wait_seconds and runs stub."""
    statuses: list[str] = []

    def fake_inspector(_patterns: Sequence[str]) -> WindowSnapshot:
        return WindowSnapshot(
            game_pid=None,
            game_is_focused=False,
            frontmost_app="Ghostty",
        )

    controller = SolverController(
        stub_solve_seconds=0.04,
        dry_run_wait_seconds=0.12,
        window_inspector=fake_inspector,
    )
    solver = get_solver("opus")
    assert solver is not None

    summary = controller.run_session(
        solver=solver,
        target_runs=1,
        on_status=lambda _c, msg: statuses.append(msg),
        enable_global_esc=False,
        enforce_window_focus=True,
    )
    assert any("starting stub dry-run" in s for s in statuses)
    assert controller.active_game_pid is None
    assert summary.completed_runs == 1
    assert summary.interrupted is False


def test_cli_list_flag() -> None:
    assert main(["--list"]) == 0
