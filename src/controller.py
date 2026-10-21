from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from solvers.base import BaseSolver

DEFAULT_STUB_SOLVE_SECONDS = 2.0


@dataclass(frozen=True)
class RunProgress:
    solver: BaseSolver
    completed_runs: int
    target_runs: int | None  # None means Unlimited
    current_attempt: int
    attempt_progress: float  # 0.0 to 1.0 within the current 2s solve
    global_hotkey_active: bool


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
            # On macOS, IS_TRUSTED indicates whether Input Monitoring / Accessibility is granted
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
    """Shared controller managing solver execution, interrupts, and future screen/input I/O."""

    def __init__(self, stub_solve_seconds: float = DEFAULT_STUB_SOLVE_SECONDS) -> None:
        self.stub_solve_seconds = stub_solve_seconds

    def stub_solve_once(
        self,
        stop_event: threading.Event,
        on_tick: Callable[[float], None] | None = None,
    ) -> bool:
        """Controller-level stub: simulates solving 1 game in `stub_solve_seconds` (default 2.0s).

        Returns True if the 2s solve finished, or False immediately if interrupted.
        """
        duration = max(0.01, self.stub_solve_seconds)
        start = time.monotonic()
        step = min(0.05, duration / 10.0)

        while not stop_event.is_set():
            elapsed = time.monotonic() - start
            if elapsed >= duration:
                if on_tick is not None:
                    on_tick(1.0)
                return True
            if on_tick is not None:
                on_tick(min(1.0, elapsed / duration))
            if stop_event.wait(timeout=step):
                return False

        return False

    def run_session(
        self,
        solver: BaseSolver,
        target_runs: int | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[RunProgress], None] | None = None,
        enable_global_esc: bool = True,
    ) -> RunSummary:
        """Run `solver` repeatedly until `target_runs` successes or interrupted via `stop_event`.

        `target_runs=None` means unlimited runs until interrupted.
        """
        if stop_event is None:
            stop_event = threading.Event()

        start_time = time.monotonic()
        completed = 0

        def _notify(done_count: int, attempt: int, ratio: float, global_active: bool) -> None:
            if on_progress is not None:
                on_progress(
                    RunProgress(
                        solver=solver,
                        completed_runs=done_count,
                        target_runs=target_runs,
                        current_attempt=attempt,
                        attempt_progress=ratio,
                        global_hotkey_active=global_active,
                    )
                )

        def _execute(global_active: bool) -> None:
            nonlocal completed
            while not stop_event.is_set():
                if target_runs is not None and completed >= target_runs:
                    break

                attempt_num = completed + 1
                current_done = completed

                def handle_tick(
                    progress_ratio: float,
                    done_snapshot: int = current_done,
                    attempt: int = attempt_num,
                ) -> None:
                    _notify(done_snapshot, attempt, progress_ratio, global_active)

                handle_tick(0.0)
                solved = solver.solve_once(
                    controller=self,
                    stop_event=stop_event,
                    on_tick=handle_tick,
                )
                if solved and not stop_event.is_set():
                    completed += 1
                    _notify(completed, attempt_num, 1.0, global_active)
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
