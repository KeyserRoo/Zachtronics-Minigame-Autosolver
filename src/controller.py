from __future__ import annotations

import ctypes
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from log_utils import SESSION_BANNER
from solvers.base import BaseSolver

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_STUB_SOLVE_SECONDS = 2.0
DEFAULT_DRY_RUN_WAIT_SECONDS = 10.0


@dataclass(frozen=True)
class WindowBounds:
    """Logical screen coordinates (macOS points) of a window or capture region."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class WindowSnapshot:
    game_pid: int | None
    game_is_focused: bool
    frontmost_app: str
    window_bounds: WindowBounds | None = None

    @property
    def game_is_running(self) -> bool:
        return self.game_pid is not None


def _extract_window_bounds(win: Any) -> WindowBounds | None:
    raw = win.get("kCGWindowBounds")
    if raw is None:
        return None
    try:
        x = float(raw["X"])
        y = float(raw["Y"])
        width = float(raw["Width"])
        height = float(raw["Height"])
    except (KeyError, TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return WindowBounds(x=x, y=y, width=width, height=height)


def has_screen_recording_permission() -> bool:
    """Return True if macOS Screen Recording permission is granted (or non-macOS)."""
    try:
        import Quartz

        if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
            return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return True
    return True


def has_accessibility_permission() -> bool:
    """Return True if macOS Accessibility permission is granted for synthetic input."""
    try:
        app_services = ctypes.CDLL(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        app_services.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(app_services.AXIsProcessTrusted())
    except Exception:
        return True


def inspect_macos_windows(patterns: Sequence[str]) -> WindowSnapshot:
    """Check if the target game is open (grabbing its PID/bounds) and whether it is in front."""
    normalized = tuple(p.lower() for p in patterns if p)
    try:
        import Quartz

        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
    except Exception:
        logger.exception("Failed to query macOS windows via Quartz")
        return WindowSnapshot(game_pid=None, game_is_focused=False, frontmost_app="Unknown")

    def _matches(win: Any) -> bool:
        owner = str(win.get("kCGWindowOwnerName") or "").lower()
        title = str(win.get("kCGWindowName") or "").lower()
        return any(pat in owner or pat in title for pat in normalized)

    frontmost_app: str | None = None
    game_is_focused = False
    game_pid: int | None = None
    window_bounds: WindowBounds | None = None
    best_area = 0.0

    for win in windows or ():
        if win.get("kCGWindowLayer") != 0:
            continue

        bounds = _extract_window_bounds(win)
        # Skip macOS fullscreen hidden titlebars / auxiliary strips (e.g. y=-44, height=44)
        is_auxiliary = bounds is not None and (
            bounds.width < 200.0
            or bounds.height < 150.0
            or bounds.y + bounds.height <= 0.0
        )

        if frontmost_app is None and not is_auxiliary:
            frontmost_app = str(win.get("kCGWindowOwnerName") or "Unknown")
            if _matches(win):
                game_is_focused = True

        if _matches(win):
            raw_pid = win.get("kCGWindowOwnerPID")
            if game_pid is None and raw_pid is not None:
                game_pid = int(raw_pid)
            if bounds is not None and not is_auxiliary:
                area = bounds.width * bounds.height
                if area > best_area:
                    best_area = area
                    window_bounds = bounds
                    if raw_pid is not None:
                        game_pid = int(raw_pid)

    return WindowSnapshot(
        game_pid=game_pid,
        game_is_focused=game_is_focused,
        frontmost_app=frontmost_app or "Desktop",
        window_bounds=window_bounds,
    )


def _log_visible_macos_windows() -> None:
    """Log visible layer-0 macOS windows to help diagnose window-pattern matching."""
    if not logger.isEnabledFor(logging.INFO):
        return
    try:
        import Quartz

        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
    except Exception:
        return

    entries: list[str] = []
    for win in windows or ():
        if win.get("kCGWindowLayer") != 0:
            continue
        owner = str(win.get("kCGWindowOwnerName") or "")
        title = str(win.get("kCGWindowName") or "")
        pid = win.get("kCGWindowOwnerPID")
        bounds = _extract_window_bounds(win)
        entries.append(f"owner={owner!r} title={title!r} pid={pid} bounds={bounds}")
    logger.info("Visible layer-0 macOS windows (%d): %s", len(entries), "; ".join(entries[:12]))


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


class SolverController:
    """Shared controller: waits for game window at start and sends PID-targeted clicks."""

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
        self.active_window_bounds: WindowBounds | None = None
        self._active_patterns: tuple[str, ...] = ()
        self._enforce_window_focus: bool = False
        self._status_cb: Callable[[int, str], None] | None = None
        self._session_completed: int = 0

    def is_game_focused(self) -> bool:
        """Return True if the active game window is currently focused (or focus guard is off)."""
        if not self._enforce_window_focus or not self._active_patterns:
            return True
        snap = self._window_inspector(self._active_patterns)
        return snap.game_is_focused

    def report_status(self, message: str) -> None:
        """Report a live phase/status update to the UI during a solver run."""
        if self._status_cb is not None:
            self._status_cb(self._session_completed, message)

    def refresh_window_snapshot(self, patterns: Sequence[str]) -> WindowSnapshot:
        """Inspect macOS windows and refresh cached PID and bounds."""
        snap = self._window_inspector(patterns)
        self.active_game_pid = snap.game_pid
        self.active_window_bounds = snap.window_bounds
        return snap

    def capture_screen(
        self,
        bounds: WindowBounds | None = None,
    ) -> tuple[Image.Image, WindowBounds]:
        """Capture the game window (or primary monitor) via mss as an RGB PIL Image.

        Returns `(image, logical_bounds)` where `logical_bounds` is in macOS points,
        matching Quartz mouse event coordinates regardless of Retina scaling.
        """
        import mss
        from PIL import Image as PILImage

        target = bounds if bounds is not None else self.active_window_bounds
        with mss.mss() as sct:
            if target is not None and target.width > 0 and target.height > 0:
                region = {
                    "left": int(round(target.x)),
                    "top": int(round(target.y)),
                    "width": int(round(target.width)),
                    "height": int(round(target.height)),
                }
            else:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                region = {
                    "left": int(mon["left"]),
                    "top": int(mon["top"]),
                    "width": int(mon["width"]),
                    "height": int(mon["height"]),
                }

            shot = sct.grab(region)
            img = PILImage.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            actual_bounds = WindowBounds(
                x=float(region["left"]),
                y=float(region["top"]),
                width=float(region["width"]),
                height=float(region["height"]),
            )
            logger.debug(
                "capture_screen region=(%.0f, %.0f, %.0fx%.0f) image_px=%dx%d",
                actual_bounds.x,
                actual_bounds.y,
                actual_bounds.width,
                actual_bounds.height,
                img.width,
                img.height,
            )
            return img, actual_bounds

    def send_click_to_pid(self, x: float, y: float, pid: int | None = None) -> None:
        """Send a focus-guarded left mouse click to the game window via Quartz HID tap."""
        target_pid = pid if pid is not None else self.active_game_pid
        if target_pid is None:
            logger.warning("send_click_to_pid skipped (no active PID) at (%.1f, %.1f)", x, y)
            return
        if not self.is_game_focused():
            logger.warning("send_click_to_pid skipped (game lost focus) at (%.1f, %.1f)", x, y)
            return
        import Quartz

        logger.debug("send_click pid=%d point=(%.1f, %.1f)", target_pid, x, y)
        point = (float(x), float(y))
        move = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventMouseMoved, point, Quartz.kCGMouseButtonLeft
        )
        down = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventLeftMouseDown, point, Quartz.kCGMouseButtonLeft
        )
        up = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventLeftMouseUp, point, Quartz.kCGMouseButtonLeft
        )
        if hasattr(Quartz, "CGEventSetIntegerValueField") and hasattr(
            Quartz, "kCGMouseEventClickState"
        ):
            Quartz.CGEventSetIntegerValueField(down, Quartz.kCGMouseEventClickState, 1)
            Quartz.CGEventSetIntegerValueField(up, Quartz.kCGMouseEventClickState, 1)

        tap = Quartz.kCGHIDEventTap
        Quartz.CGEventPost(tap, move)
        time.sleep(0.055)
        Quartz.CGEventPost(tap, down)
        time.sleep(0.060)
        Quartz.CGEventPost(tap, up)

    def send_drag_to_pid(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        duration: float = 0.16,
        steps: int = 10,
        settle_delay: float | None = None,
        pid: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Send a focus-guarded left-button click-and-drag via Quartz HID event tap.

        Uses `kCGHIDEventTap` (required by SDL2/Mono/Unity games like SHENZHEN I/O)
        with >=55ms settle delays (safe for 30 FPS game loops) while verifying the
        target game remains focused so inputs never hit other apps.
        Returns True if the drag completed, or False if aborted/unfocused.
        """
        target_pid = pid if pid is not None else self.active_game_pid
        if target_pid is None:
            logger.warning(
                "send_drag_to_pid skipped (no active PID): (%.1f, %.1f) -> (%.1f, %.1f)",
                start_x,
                start_y,
                end_x,
                end_y,
            )
            return False
        if stop_event is not None and stop_event.is_set():
            return False
        if not self.is_game_focused():
            logger.warning(
                "send_drag_to_pid aborted (game lost focus): (%.1f, %.1f) -> (%.1f, %.1f)",
                start_x,
                start_y,
                end_x,
                end_y,
            )
            return False

        import Quartz

        effective_settle = (
            settle_delay
            if settle_delay is not None
            else (0.0 if duration <= 0.0 else 0.055)
        )

        logger.debug(
            "send_drag pid=%d (%.1f, %.1f) -> (%.1f, %.1f) dur=%.3fs steps=%d settle=%.3fs",
            target_pid,
            start_x,
            start_y,
            end_x,
            end_y,
            duration,
            steps,
            effective_settle,
        )

        def _sleep(seconds: float) -> bool:
            if seconds <= 0:
                return stop_event is not None and stop_event.is_set()
            if stop_event is not None:
                return stop_event.wait(timeout=seconds)
            time.sleep(seconds)
            return False

        tap = Quartz.kCGHIDEventTap
        has_click_state = hasattr(Quartz, "CGEventSetIntegerValueField") and hasattr(
            Quartz, "kCGMouseEventClickState"
        )

        def _post(event_type: Any, x: float, y: float, click_state: int | None = None) -> None:
            evt = Quartz.CGEventCreateMouseEvent(
                None, event_type, (float(x), float(y)), Quartz.kCGMouseButtonLeft
            )
            if click_state is not None and has_click_state:
                Quartz.CGEventSetIntegerValueField(evt, Quartz.kCGMouseEventClickState, click_state)
            Quartz.CGEventPost(tap, evt)

        num_steps = max(1, steps)
        step_delay = max(0.0, duration) / num_steps

        _post(Quartz.kCGEventMouseMoved, start_x, start_y)
        if _sleep(effective_settle):
            return False
        _post(Quartz.kCGEventLeftMouseDown, start_x, start_y, click_state=1)

        cur_x, cur_y = float(start_x), float(start_y)
        if _sleep(effective_settle):
            _post(Quartz.kCGEventLeftMouseUp, cur_x, cur_y, click_state=1)
            return False

        for i in range(1, num_steps + 1):
            t = i / num_steps
            cur_x = start_x + (end_x - start_x) * t
            cur_y = start_y + (end_y - start_y) * t
            _post(Quartz.kCGEventLeftMouseDragged, cur_x, cur_y)
            if _sleep(step_delay):
                _post(Quartz.kCGEventLeftMouseUp, cur_x, cur_y, click_state=1)
                return False

        if _sleep(effective_settle):
            _post(Quartz.kCGEventLeftMouseUp, cur_x, cur_y, click_state=1)
            return False

        _post(Quartz.kCGEventLeftMouseUp, end_x, end_y, click_state=1)
        return True

    def stub_solve_once(self, stop_event: threading.Event) -> bool:
        """Controller-level stub: simulates solving 1 game in 2.0s (or stops immediately)."""
        return not stop_event.wait(timeout=max(0.01, self.stub_solve_seconds))

    def _wait_to_start(
        self,
        solver: BaseSolver,
        stop_event: threading.Event,
        on_status: Callable[[int, str], None] | None,
    ) -> bool:
        """Wait until the game is in front (if open), or 10s countdown for dry-run stub."""
        wait_start = time.monotonic()
        last_logged_state: tuple[int | None, bool, str] | None = None
        dumped_windows = False

        while not stop_event.is_set():
            snap = self.refresh_window_snapshot(solver.window_patterns)

            cur_state = (snap.game_pid, snap.game_is_focused, snap.frontmost_app)
            if cur_state != last_logged_state:
                logger.info(
                    "Window wait state: pid=%s focused=%s frontmost=%r bounds=%s patterns=%s",
                    snap.game_pid,
                    snap.game_is_focused,
                    snap.frontmost_app,
                    snap.window_bounds,
                    solver.window_patterns,
                )
                last_logged_state = cur_state

            if not dumped_windows and snap.game_pid is None:
                dumped_windows = True
                _log_visible_macos_windows()

            if snap.game_is_focused:
                logger.info(
                    "Game window focused: pid=%s bounds=%s",
                    snap.game_pid,
                    snap.window_bounds,
                )
                return True

            if snap.game_is_running:
                msg = (
                    f"Waiting for {solver.game_title} in front "
                    f"(PID {snap.game_pid}, current front: {snap.frontmost_app})..."
                )
            else:
                remaining = self.dry_run_wait_seconds - (time.monotonic() - wait_start)
                if remaining <= 0:
                    logger.info("Dry-run timeout reached; starting stub mode (pid=None)")
                    return True
                msg = (
                    f"Game not open — open {solver.game_title} or starting stub dry-run "
                    f"in {remaining:.1f}s..."
                )

            if on_status is not None:
                on_status(0, msg)

            if stop_event.wait(timeout=0.1):
                logger.info("Wait cancelled via stop_event")
                return False

        return False

    def run_session(
        self,
        solver: BaseSolver,
        target_runs: int | None = None,
        stop_event: threading.Event | None = None,
        on_status: Callable[[int, str], None] | None = None,
        enforce_window_focus: bool = True,
    ) -> RunSummary:
        """Wait for game in front (or 10s dry-run), then run `solver` until done or stopped."""
        if stop_event is None:
            stop_event = threading.Event()

        start_time = time.monotonic()
        completed = 0
        self._status_cb = on_status
        self._session_completed = 0
        self._active_patterns = solver.window_patterns
        self._enforce_window_focus = enforce_window_focus

        logger.info("\n%s", SESSION_BANNER)
        logger.info(
            "Session started: solver=%r target_runs=%s enforce_window_focus=%s",
            solver.display_name,
            target_runs,
            enforce_window_focus,
        )

        try:
            if not enforce_window_focus or self._wait_to_start(solver, stop_event, on_status):
                mode = (
                    f"PID {self.active_game_pid}"
                    if self.active_game_pid is not None
                    else "dry-run stub"
                )
                logger.info(
                    "Entering solve loop: mode=%s bounds=%s",
                    mode,
                    self.active_window_bounds,
                )
                if (
                    self.active_game_pid is not None
                    and self._window_inspector is inspect_macos_windows
                ):
                    sr_ok = has_screen_recording_permission()
                    ax_ok = has_accessibility_permission()
                    logger.info(
                        "macOS permissions: screen_recording=%s accessibility=%s",
                        sr_ok,
                        ax_ok,
                    )
                    if not sr_ok:
                        logger.warning(
                            "macOS Screen Recording permission is NOT granted "
                            "(CGPreflightScreenCaptureAccess=False); screen capture will hide "
                            "game windows."
                        )
                    if not ax_ok:
                        logger.warning(
                            "macOS Accessibility permission is NOT granted "
                            "(AXIsProcessTrusted=False); mouse clicks/drags will be ignored by "
                            "macOS! Enable Accessibility for your terminal in System Settings -> "
                            "Privacy & Security -> Accessibility, then restart terminal."
                        )
                while not stop_event.is_set():
                    if target_runs is not None and completed >= target_runs:
                        break

                    self._session_completed = completed
                    if on_status is not None:
                        on_status(completed, f"Solving game #{completed + 1} ({mode})...")

                    logger.info("Starting run #%d (%s)", completed + 1, mode)
                    try:
                        solved = solver.solve_once(self, stop_event)
                    except Exception:
                        logger.exception("Unhandled exception in solver.solve_once")
                        break

                    if solved and not stop_event.is_set():
                        completed += 1
                        self._session_completed = completed
                        logger.info("Completed run #%d", completed)
                    else:
                        logger.info(
                            "Run #%d stopped (solved=%s stop_event=%s)",
                            completed + 1,
                            solved,
                            stop_event.is_set(),
                        )
                        break
        finally:
            self._status_cb = None
            self._active_patterns = ()
            self._enforce_window_focus = False

        elapsed = time.monotonic() - start_time
        interrupted = stop_event.is_set() or (
            target_runs is not None and completed < target_runs
        )
        summary = RunSummary(
            solver=solver,
            completed_runs=completed,
            target_runs=target_runs,
            interrupted=interrupted,
            elapsed_seconds=elapsed,
        )
        logger.info("Session finished: %s", summary.status_label)
        return summary
