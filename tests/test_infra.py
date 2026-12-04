from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from controller import (
    SolverController,
    WindowBounds,
    WindowSnapshot,
    inspect_macos_windows,
)
from log_utils import SESSION_BANNER, AutosolverFileHandler, configure_session_logging
from solvers import SOLVERS
from solvers.base import BaseSolver
from ui import _group_solvers_by_game


class _StubSolver(BaseSolver):
    @property
    def game_title(self) -> str:
        return "SHENZHEN I/O"

    @property
    def minigame_name(self) -> str:
        return "Stub Minigame"

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> bool:
        return controller.stub_solve_once(stop_event)


def test_explicit_solver_registry() -> None:
    titles = [s.game_title for s in SOLVERS]
    assert titles == [
        "SHENZHEN I/O",
        "Opus Magnum",
        "MOLEK-SYNTEZ",
        "U.V.S. Nirmana",
    ]


def test_ui_groups_solvers_by_game_title() -> None:
    groups = _group_solvers_by_game(SOLVERS)
    assert [title for title, _ in groups] == [
        "SHENZHEN I/O",
        "Opus Magnum",
        "MOLEK-SYNTEZ",
        "U.V.S. Nirmana",
    ]
    assert all(len(items) == 1 for _, items in groups)

    # Also verify submenu grouping when multiple solvers share a parent game title.
    multi_groups = _group_solvers_by_game([_StubSolver(), _StubSolver(), SOLVERS[1]])
    assert [title for title, _ in multi_groups] == ["SHENZHEN I/O", "Opus Magnum"]
    assert len(multi_groups[0][1]) == 2
    assert len(multi_groups[1][1]) == 1


def test_controller_finite_runs() -> None:
    controller = SolverController(stub_solve_seconds=0.05, dry_run_wait_seconds=0.05)
    solver = SOLVERS[0]

    summary = controller.run_session(
        solver=solver,
        target_runs=3,
        enforce_window_focus=False,
    )
    assert summary.completed_runs == 3
    assert summary.target_runs == 3
    assert summary.interrupted is False


def test_controller_unlimited_interrupted() -> None:
    controller = SolverController(stub_solve_seconds=0.05, dry_run_wait_seconds=0.05)
    solver = SOLVERS[1]

    stop_event = threading.Event()

    def trigger_stop() -> None:
        time.sleep(0.08)
        stop_event.set()

    threading.Thread(target=trigger_stop, daemon=True).start()

    summary = controller.run_session(
        solver=solver,
        target_runs=None,
        stop_event=stop_event,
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
    solver = _StubSolver()

    def simulate_user_alt_tab() -> None:
        time.sleep(0.12)
        focused[0] = True

    threading.Thread(target=simulate_user_alt_tab, daemon=True).start()

    summary = controller.run_session(
        solver=solver,
        target_runs=1,
        on_status=lambda _c, msg: statuses.append(msg),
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
    solver = SOLVERS[1]

    summary = controller.run_session(
        solver=solver,
        target_runs=1,
        on_status=lambda _c, msg: statuses.append(msg),
        enforce_window_focus=True,
    )
    assert any("starting stub dry-run" in s for s in statuses)
    assert controller.active_game_pid is None
    assert summary.completed_runs == 1
    assert summary.interrupted is False


def test_send_drag_to_pid_posts_interpolated_events(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: list[tuple[str, tuple[str, tuple[float, float]]]] = []

    fake_quartz = SimpleNamespace(
        kCGHIDEventTap="hid",
        kCGEventMouseMoved="moved",
        kCGEventLeftMouseDown="down",
        kCGEventLeftMouseDragged="dragged",
        kCGEventLeftMouseUp="up",
        kCGMouseButtonLeft=0,
        CGEventCreateMouseEvent=lambda _src, etype, point, _btn: (etype, point),
        CGEventPost=lambda tap, evt: posted.append((tap, evt)),
    )
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz)

    controller = SolverController()
    controller.active_game_pid = 1337

    completed = controller.send_drag_to_pid(10, 20, 110, 220, duration=0.0, steps=4)
    assert completed is True
    assert all(tap == "hid" for tap, _ in posted)

    events: list[Any] = [evt for _, evt in posted]
    assert events[0] == ("moved", (10.0, 20.0))
    assert events[1] == ("down", (10.0, 20.0))
    assert events[2:-1] == [
        ("dragged", (35.0, 70.0)),
        ("dragged", (60.0, 120.0)),
        ("dragged", (85.0, 170.0)),
        ("dragged", (110.0, 220.0)),
    ]
    assert events[-1] == ("up", (110.0, 220.0))


def test_send_drag_aborts_if_game_unfocused(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: list[Any] = []
    fake_quartz = SimpleNamespace(
        kCGHIDEventTap="hid",
        kCGEventMouseMoved="moved",
        kCGEventLeftMouseDown="down",
        kCGEventLeftMouseDragged="dragged",
        kCGEventLeftMouseUp="up",
        kCGMouseButtonLeft=0,
        CGEventCreateMouseEvent=lambda _src, etype, point, _btn: (etype, point),
        CGEventPost=lambda tap, evt: posted.append((tap, evt)),
    )
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz)

    controller = SolverController(
        window_inspector=lambda _p: WindowSnapshot(
            game_pid=1337,
            game_is_focused=False,
            frontmost_app="Ghostty",
        )
    )
    controller.active_game_pid = 1337
    controller._active_patterns = ("shenzhen",)
    controller._enforce_window_focus = True

    assert controller.send_drag_to_pid(10, 20, 110, 220, duration=0.0, steps=4) is False
    assert posted == []


def test_send_drag_to_pid_no_pid_returns_false() -> None:
    controller = SolverController()
    assert controller.send_drag_to_pid(0, 0, 10, 10, duration=0.0) is False


def test_inspect_macos_windows_skips_fullscreen_titlebar_strip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_windows = [
        # macOS fullscreen auto-hiding titlebar strip appears first in Z-order
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerName": "SHENZHEN I/O",
            "kCGWindowName": "",
            "kCGWindowOwnerPID": 70073,
            "kCGWindowBounds": {"X": 0.0, "Y": -44.0, "Width": 2048.0, "Height": 44.0},
        },
        # Actual fullscreen game window
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerName": "SHENZHEN I/O",
            "kCGWindowName": "SHENZHEN I/O",
            "kCGWindowOwnerPID": 70073,
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2048.0, "Height": 1330.0},
        },
    ]
    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _opts, _wid: fake_windows,
    )
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz)

    snap = inspect_macos_windows(("shenzhen i/o", "shenzhen"))
    assert snap.game_pid == 70073
    assert snap.game_is_focused is True
    assert snap.window_bounds == WindowBounds(x=0.0, y=0.0, width=2048.0, height=1330.0)


def test_session_logging_appends_banner_per_session(tmp_path: Path) -> None:
    log_path = configure_session_logging(log_dir=tmp_path)
    try:
        assert log_path.name.startswith("logs_")
        assert log_path.name.endswith(".log")

        controller = SolverController(stub_solve_seconds=0.02, dry_run_wait_seconds=0.02)
        solver = _StubSolver()
        controller.run_session(solver=solver, target_runs=1, enforce_window_focus=False)
        controller.run_session(solver=solver, target_runs=1, enforce_window_focus=False)

        content = log_path.read_text(encoding="utf-8")
        assert content.count(SESSION_BANNER) == 2
        assert "Session started:" in content
        assert "Session finished:" in content
    finally:
        root = logging.getLogger()
        for handler in list(root.handlers):
            if isinstance(handler, AutosolverFileHandler):
                root.removeHandler(handler)
                handler.close()
