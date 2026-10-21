from __future__ import annotations

import threading
import time
from collections.abc import Sequence

from controller import RunProgress, SolverController, WindowSnapshot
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

    stopper = threading.Thread(target=trigger_stop, daemon=True)
    stopper.start()

    summary = controller.run_session(
        solver=solver,
        target_runs=None,  # Unlimited
        stop_event=stop_event,
        enable_global_esc=False,
        enforce_window_focus=False,
    )
    assert summary.interrupted is True
    assert summary.completed_runs >= 1


def test_window_focus_pauses_until_alt_tabbed() -> None:
    """When the game is running but unfocused, solver must pause until the game gains focus."""
    focused = [False]
    paused_seen = [False]

    def fake_inspector(_patterns: Sequence[str]) -> WindowSnapshot:
        return WindowSnapshot(
            game_is_running=True,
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

    def on_progress(prog: RunProgress) -> None:
        if prog.is_paused_for_focus:
            paused_seen[0] = True

    def simulate_user_alt_tab() -> None:
        time.sleep(0.08)
        focused[0] = True

    threading.Thread(target=simulate_user_alt_tab, daemon=True).start()

    summary = controller.run_session(
        solver=solver,
        target_runs=1,
        on_progress=on_progress,
        enable_global_esc=False,
        enforce_window_focus=True,
    )
    assert paused_seen[0] is True
    assert summary.completed_runs == 1
    assert summary.interrupted is False


def test_dry_run_countdown_when_game_not_open() -> None:
    """When the game is not running at all, waits dry_run_wait_seconds and runs stub."""
    countdown_seen = [False]

    def fake_inspector(_patterns: Sequence[str]) -> WindowSnapshot:
        return WindowSnapshot(
            game_is_running=False,
            game_is_focused=False,
            frontmost_app="Ghostty",
        )

    controller = SolverController(
        stub_solve_seconds=0.04,
        dry_run_wait_seconds=0.08,
        window_inspector=fake_inspector,
    )
    solver = get_solver("opus")
    assert solver is not None

    def on_progress(prog: RunProgress) -> None:
        if "starting dry-run stub" in prog.focus_status:
            countdown_seen[0] = True

    summary = controller.run_session(
        solver=solver,
        target_runs=1,
        on_progress=on_progress,
        enable_global_esc=False,
        enforce_window_focus=True,
    )
    assert countdown_seen[0] is True
    assert summary.completed_runs == 1
    assert summary.interrupted is False


def test_cli_list_flag() -> None:
    assert main(["--list"]) == 0
