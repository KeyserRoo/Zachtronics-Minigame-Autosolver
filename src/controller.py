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
    game_is_running: bool
    game_is_focused: bool
    frontmost_app: str


def inspect_macos_windows(patterns: Sequence[str]) -> WindowSnapshot:
    """Query macOS WindowServer live via Quartz to check if the target game is open and focused."""
    normalized = tuple(p.lower() for p in patterns if p)
    try:
        import Quartz

        on_screen = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        all_windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionAll,
            Quartz.kCGNullWindowID,
        )
    except Exception:
        return WindowSnapshot(
            game_is_running=False,
            game_is_focused=False,
            frontmost_app="Unknown",
        )

    def _matches(win: Any) -> bool:
        owner = str(win.get("kCGWindowOwnerName") or "").lower()
        title = str(win.get("kCGWindowName") or "").lower()
        return any(pat in owner or pat in title for pat in normalized)

    frontmost_app = "Desktop"
    game_is_focused = False

    if on_screen:
        for win in on_screen:
            if win.get("kCGWindowLayer") == 0:
                owner_raw = str(win.get("kCGWindowOwnerName") or "Unknown")
                frontmost_app = owner_raw
                game_is_focused = _matches(win)
                break

    game_is_running = game_is_focused
    if not game_is_running and all_windows:
        for win in all_windows:
            if win.get("kCGWindowLayer") == 0 and _matches(win):
                game_is_running = True
                break

    return WindowSnapshot(
        game_is_running=game_is_running,
        game_is_focused=game_is_focused,
        frontmost_app=frontmost_app,
    )


@dataclass(frozen=True)
class RunProgress:
    solver: BaseSolver
    completed_runs: int
    target_runs: int | None  # None means Unlimited
    current_attempt: int
    attempt_progress: float  # 0.0 to 1.0 within the current solve
    global_hotkey_active: bool
    is_paused_for_focus: bool = False
    focus_status: str = ""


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
        self.is_active: bool = False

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
            self.is_active = bool(getattr(listener, "IS_TRUSTED", True))
        except Exception:
            self._listener = None
            self.is_active = False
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
    """Shared controller managing solver execution, window focus safety, and interrupts."""

    def __init__(
        self,
        stub_solve_seconds: float = DEFAULT_STUB_SOLVE_SECONDS,
        dry_run_wait_seconds: float = DEFAULT_DRY_RUN_WAIT_SECONDS,
        window_inspector: Callable[[Sequence[str]], WindowSnapshot] = inspect_macos_windows,
    ) -> None:
        self.stub_solve_seconds = stub_solve_seconds
        self.dry_run_wait_seconds = dry_run_wait_seconds
        self._window_inspector = window_inspector
        self._active_guard: Callable[[float], bool] | None = None

    def wait_until_safe(self, progress_ratio: float = 0.0) -> bool:
        """Block while the game window is unfocused; return False if session was interrupted."""
        if self._active_guard is not None:
            return self._active_guard(progress_ratio)
        return True

    def stub_solve_once(
        self,
        stop_event: threading.Event,
        on_tick: Callable[[float], None] | None = None,
    ) -> bool:
        """Controller-level stub: simulates solving 1 game in `stub_solve_seconds` (default 2.0s).

        Automatically pauses its timer whenever the game window loses focus.
        """
        duration = max(0.01, self.stub_solve_seconds)
        accumulated = 0.0
        step = min(0.05, duration / 10.0)

        while not stop_event.is_set():
            ratio = min(1.0, accumulated / duration)
            if not self.wait_until_safe(ratio):
                return False

            if accumulated >= duration:
                if on_tick is not None:
                    on_tick(1.0)
                return True

            if on_tick is not None:
                on_tick(ratio)

            t0 = time.monotonic()
            if stop_event.wait(timeout=step):
                return False
            accumulated += time.monotonic() - t0

        return False

    def run_session(
        self,
        solver: BaseSolver,
        target_runs: int | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[RunProgress], None] | None = None,
        enable_global_esc: bool = True,
        enforce_window_focus: bool = True,
    ) -> RunSummary:
        """Run `solver` repeatedly until `target_runs` successes or interrupted via `stop_event`.

        - If the target game is open on macOS, waits for its window to be focused and pauses
          automatically whenever it loses focus.
        - If the target game is not open at all, waits `dry_run_wait_seconds` (10.0s) after
          pressing Enter so stub testing still works automatically.
        """
        if stop_event is None:
            stop_event = threading.Event()

        start_time = time.monotonic()
        completed = 0
        dry_run_unlocked = not enforce_window_focus
        focus_label = "FOCUSED"

        def _notify(
            done_count: int,
            attempt: int,
            ratio: float,
            global_active: bool,
            paused: bool,
            status_str: str,
        ) -> None:
            if on_progress is not None:
                on_progress(
                    RunProgress(
                        solver=solver,
                        completed_runs=done_count,
                        target_runs=target_runs,
                        current_attempt=attempt,
                        attempt_progress=ratio,
                        global_hotkey_active=global_active,
                        is_paused_for_focus=paused,
                        focus_status=status_str,
                    )
                )

        def _ensure_focused_or_dry_run(
            done_count: int,
            attempt: int,
            ratio: float,
            global_active: bool,
        ) -> bool:
            nonlocal dry_run_unlocked, focus_label
            if not enforce_window_focus:
                focus_label = "BYPASSED (test mode)"
                return not stop_event.is_set()

            not_running_start: float | None = None

            while not stop_event.is_set():
                snap = self._window_inspector(solver.window_patterns)

                if snap.game_is_focused:
                    focus_label = f"FOCUSED ({solver.game_title} is active window)"
                    return True

                if snap.game_is_running:
                    # Game is open on macOS, but another window (e.g., Terminal) is focused
                    not_running_start = None
                    msg = (
                        f"PAUSED — Alt-Tab to {solver.game_title} "
                        f"(current window: {snap.frontmost_app})"
                    )
                    focus_label = msg
                    _notify(done_count, attempt, ratio, global_active, True, msg)
                    if stop_event.wait(timeout=0.05):
                        return False
                    continue

                # Game is not running on macOS at all
                if dry_run_unlocked:
                    focus_label = "DRY-RUN STUB (game not running — simulating)"
                    return True

                if not_running_start is None:
                    not_running_start = time.monotonic()

                elapsed_wait = time.monotonic() - not_running_start
                remaining = self.dry_run_wait_seconds - elapsed_wait
                if remaining <= 0:
                    dry_run_unlocked = True
                    focus_label = "DRY-RUN STUB (game not running — simulating)"
                    return True

                msg = (
                    f"WAITING — Open/focus {solver.game_title}, or starting dry-run stub "
                    f"in {remaining:.1f}s..."
                )
                focus_label = msg
                _notify(done_count, attempt, ratio, global_active, True, msg)
                if stop_event.wait(timeout=0.05):
                    return False

            return False

        def _execute(global_active: bool) -> None:
            nonlocal completed
            # Initial hand-off before game #1 starts
            if not _ensure_focused_or_dry_run(0, 1, 0.0, global_active):
                return

            while not stop_event.is_set():
                if target_runs is not None and completed >= target_runs:
                    break

                attempt_num = completed + 1
                current_done = completed

                def guard_fn(
                    ratio: float,
                    done_snap: int = current_done,
                    att_snap: int = attempt_num,
                ) -> bool:
                    return _ensure_focused_or_dry_run(done_snap, att_snap, ratio, global_active)

                self._active_guard = guard_fn

                def handle_tick(
                    progress_ratio: float,
                    done_snapshot: int = current_done,
                    attempt: int = attempt_num,
                ) -> None:
                    _notify(
                        done_snapshot,
                        attempt,
                        progress_ratio,
                        global_active,
                        False,
                        focus_label,
                    )

                handle_tick(0.0)
                solved = solver.solve_once(
                    controller=self,
                    stop_event=stop_event,
                    on_tick=handle_tick,
                )
                self._active_guard = None

                if solved and not stop_event.is_set():
                    completed += 1
                    _notify(completed, attempt_num, 1.0, global_active, False, focus_label)
                else:
                    break

        if enable_global_esc:
            with GlobalEscListener(stop_event) as esc_listener:
                _execute(esc_listener.is_active)
        else:
            _execute(False)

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
