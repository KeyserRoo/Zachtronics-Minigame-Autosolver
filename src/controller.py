from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from solvers.base import BaseSolver

DEFAULT_STUB_SOLVE_SECONDS = 2.0
DEFAULT_DRY_RUN_WAIT_SECONDS = 10.0


@dataclass(frozen=True)
class WindowSnapshot:
    game_pid: int | None
    game_is_focused: bool
    frontmost_app: str

    @property
    def game_is_running(self) -> bool:
        return self.game_pid is not None


def inspect_macos_windows(patterns: Sequence[str]) -> WindowSnapshot:
    """Check if the target game is open (grabbing its PID) and whether its window is in front."""
    normalized = tuple(p.lower() for p in patterns if p)
    try:
        import Quartz

        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
    except Exception:
        return WindowSnapshot(game_pid=None, game_is_focused=False, frontmost_app="Unknown")

    def _matches(win: Any) -> bool:
        owner = str(win.get("kCGWindowOwnerName") or "").lower()
        title = str(win.get("kCGWindowName") or "").lower()
        return any(pat in owner or pat in title for pat in normalized)

    frontmost_app: str | None = None
    game_is_focused = False
    game_pid: int | None = None

    for win in windows or ():
        if win.get("kCGWindowLayer") != 0:
            continue

        if frontmost_app is None:
            frontmost_app = str(win.get("kCGWindowOwnerName") or "Unknown")
            if _matches(win):
                game_is_focused = True
                raw_pid = win.get("kCGWindowOwnerPID")
                game_pid = int(raw_pid) if raw_pid is not None else None
                break

        if _matches(win):
            raw_pid = win.get("kCGWindowOwnerPID")
            if raw_pid is not None:
                game_pid = int(raw_pid)
                break

    return WindowSnapshot(
        game_pid=game_pid,
        game_is_focused=game_is_focused,
        frontmost_app=frontmost_app or "Desktop",
    )


@dataclass(frozen=True)
class RunSummary:
    solver: BaseSolver
    completed_runs: int
    target_runs: int | None
    interrupted: bool
    elapsed_seconds: float

    @property
    def status_label(self) -> str:
        target_str = "∞" if self.target_runs is None else str(self.target_runs)
        state = "INTERRUPTED" if self.interrupted else "COMPLETED"
        return (
            f"[{state}] {self.solver.display_name} — "
            f"Finished {self.completed_runs}/{target_str} in {self.elapsed_seconds:.1f}s"
        )


class GlobalEscListener:
    """Listens globally for the ESC key (even when the game window is focused)."""

    def __init__(self, stop_event: threading.Event) -> None:
        self._stop_event = stop_event
        self._listener: Any = None

    def __enter__(self) -> GlobalEscListener:
        try:
            from pynput import keyboard

            def on_press(key: Any) -> bool | None:
                if key == keyboard.Key.esc:
                    self._stop_event.set()
                    return False
                return None

            listener = keyboard.Listener(on_press=on_press)
            listener.daemon = True
            listener.start()
            self._listener = listener
        except Exception:
            self._listener = None
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class SolverController:
    """Shared controller: waits for game window at start, sends PID-targeted clicks, handles ESC."""

    def __init__(
        self,
        stub_solve_seconds: float = DEFAULT_STUB_SOLVE_SECONDS,
        dry_run_wait_seconds: float = DEFAULT_DRY_RUN_WAIT_SECONDS,
        window_inspector: Callable[[Sequence[str]], WindowSnapshot] = inspect_macos_windows,
    ) -> None:
        self.stub_solve_seconds = stub_solve_seconds
        self.dry_run_wait_seconds = dry_run_wait_seconds
        self._window_inspector = window_inspector
        self.active_game_pid: int | None = None

    def send_click_to_pid(self, x: float, y: float, pid: int | None = None) -> None:
        """Send a left mouse click directly to the game process PID via Quartz."""
        target_pid = pid if pid is not None else self.active_game_pid
        if target_pid is None:
            return
        import Quartz

        point = (float(x), float(y))
        Quartz.CGWarpMouseCursorPosition(point)
        down = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventLeftMouseDown, point, Quartz.kCGMouseButtonLeft
        )
        up = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventLeftMouseUp, point, Quartz.kCGMouseButtonLeft
        )
        Quartz.CGEventPostToPid(target_pid, down)
        Quartz.CGEventPostToPid(target_pid, up)

    def stub_solve_once(self, stop_event: threading.Event) -> bool:
        """Controller-level stub: simulates solving 1 game in 2.0s (or stops immediately on ESC)."""
        return not stop_event.wait(timeout=max(0.01, self.stub_solve_seconds))

    def _wait_to_start(
        self,
        solver: BaseSolver,
        stop_event: threading.Event,
        on_status: Callable[[int, str], None] | None,
    ) -> bool:
        """Wait until the game is in front (if open), or 10s countdown for dry-run stub."""
        wait_start = time.monotonic()

        while not stop_event.is_set():
            snap = self._window_inspector(solver.window_patterns)
            self.active_game_pid = snap.game_pid

            if snap.game_is_focused:
                return True

            if snap.game_is_running:
                msg = (
                    f"Waiting for {solver.game_title} in front "
                    f"(PID {snap.game_pid}, current front: {snap.frontmost_app})..."
                )
            else:
                remaining = self.dry_run_wait_seconds - (time.monotonic() - wait_start)
                if remaining <= 0:
                    return True
                msg = (
                    f"Game not open — open {solver.game_title} or starting stub dry-run "
                    f"in {remaining:.1f}s..."
                )

            if on_status is not None:
                on_status(0, msg)

            if stop_event.wait(timeout=0.1):
                return False

        return False

    def run_session(
        self,
        solver: BaseSolver,
        target_runs: int | None = None,
        stop_event: threading.Event | None = None,
        on_status: Callable[[int, str], None] | None = None,
        enable_global_esc: bool = True,
        enforce_window_focus: bool = True,
    ) -> RunSummary:
        """Wait for game in front (or 10s dry-run), then run `solver` until `target_runs` or ESC."""
        if stop_event is None:
            stop_event = threading.Event()

        start_time = time.monotonic()
        completed = 0

        def _execute() -> None:
            nonlocal completed
            if enforce_window_focus and not self._wait_to_start(solver, stop_event, on_status):
                return

            mode = (
                f"PID {self.active_game_pid}"
                if self.active_game_pid is not None
                else "dry-run stub"
            )
            while not stop_event.is_set():
                if target_runs is not None and completed >= target_runs:
                    break

                if on_status is not None:
                    on_status(completed, f"Solving game #{completed + 1} ({mode})...")

                if solver.solve_once(self, stop_event) and not stop_event.is_set():
                    completed += 1
                else:
                    break

        if enable_global_esc:
            with GlobalEscListener(stop_event):
                _execute()
        else:
            _execute()

        elapsed = time.monotonic() - start_time
        interrupted = stop_event.is_set() or (
            target_runs is not None and completed < target_runs
        )
        return RunSummary(
            solver=solver,
            completed_runs=completed,
            target_runs=target_runs,
            interrupted=interrupted,
            elapsed_seconds=elapsed,
        )
