"""Live Shenzhen Solitaire solver connecting vision, A* search, and focus-guarded input."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from solvers.base import BaseSolver
from solvers.shenzhen.game import CELL_LOCKED_BASE, Move, ShenzhenState, is_locked_cell
from solvers.shenzhen.search import solve_shenzhen
from solvers.shenzhen.vision import BoardLayout, BoardObservation, ShenzhenVision

if TYPE_CHECKING:
    from controller import SolverController

logger = logging.getLogger(__name__)


def _states_visually_equal(a: ShenzhenState, b: ShenzhenState) -> bool:
    """Compare board states ignoring face-down locked dragon IDs & foundation slot order."""
    if a.tableau != b.tableau:
        return False
    if a.foundations != b.foundations or a.flower_done != b.flower_done:
        return False
    norm_a = tuple(CELL_LOCKED_BASE if is_locked_cell(c) else c for c in a.cells)
    norm_b = tuple(CELL_LOCKED_BASE if is_locked_cell(c) else c for c in b.cells)
    return norm_a == norm_b


class ShenzhenSolitaireSolver(BaseSolver):
    """Isolated solver for SHENZHEN I/O — Shenzhen Solitaire."""

    def __init__(
        self,
        *,
        drag_duration: float = 0.16,
        drag_steps: int = 10,
        drag_settle_seconds: float | None = None,
        retry_drag_duration: float = 0.28,
        retry_drag_steps: int = 14,
        retry_settle_seconds: float | None = None,
        poll_interval_seconds: float = 0.06,
        deal_wait_seconds: float = 2.0,
        verify_moves: bool = True,
    ) -> None:
        self._vision = ShenzhenVision()
        self._drag_duration = drag_duration
        self._drag_steps = drag_steps
        self._drag_settle_seconds = drag_settle_seconds
        self._retry_drag_duration = retry_drag_duration
        self._retry_drag_steps = retry_drag_steps
        self._retry_settle_seconds = retry_settle_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._deal_wait_seconds = deal_wait_seconds
        self._verify_moves = verify_moves

    @property
    def game_title(self) -> str:
        return "SHENZHEN I/O"

    @property
    def minigame_name(self) -> str:
        return "Shenzhen Solitaire"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        return ("shenzhen i/o", "shenzhen")

    def _sleep(self, seconds: float, stop_event: threading.Event) -> bool:
        """Sleep for `seconds`, returning True if interrupted by `stop_event`."""
        if seconds <= 0:
            return stop_event.is_set()
        return stop_event.wait(timeout=seconds)

    def _observe_board(self, controller: SolverController) -> BoardObservation | None:
        img, bounds = controller.capture_screen()
        return self._vision.read_board(img, screen_bounds=bounds)

    def _click_new_game(
        self,
        controller: SolverController,
        layout: BoardLayout,
        stop_event: threading.Event,
    ) -> bool:
        nx, ny = layout.new_game_button_center()
        logger.info("Clicking NEW GAME at (%.1f, %.1f)", nx, ny)
        controller.send_click_to_pid(nx, ny)
        return not self._sleep(self._deal_wait_seconds, stop_event)

    def _wait_for_playable_board(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> BoardObservation | None:
        """Wait until a valid, settled 40-card Shenzhen Solitaire board is readable."""
        last_wait_reason: str | None = None
        last_valid: ShenzhenState | None = None

        while not stop_event.is_set():
            snap = controller.refresh_window_snapshot(self.window_patterns)
            if not snap.game_is_running:
                logger.warning("SHENZHEN I/O window no longer detected; aborting solve_once")
                controller.report_status("SHENZHEN I/O closed.")
                return None

            obs = self._observe_board(controller)
            if obs is None:
                last_valid = None
                if last_wait_reason != "no_board":
                    logger.info("Green felt board not detected yet; waiting...")
                    last_wait_reason = "no_board"
                from controller import has_screen_recording_permission

                if not has_screen_recording_permission():
                    controller.report_status(
                        "Missing macOS Screen Recording permission for terminal!"
                    )
                else:
                    controller.report_status("Waiting for Shenzhen Solitaire board...")
                if self._sleep(0.25, stop_event):
                    return None
                continue

            if obs.is_empty_board:
                last_valid = None
                logger.info("Detected empty/won board; clicking NEW GAME")
                last_wait_reason = "empty"
                controller.report_status("Starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return None
                continue

            if obs.is_valid_deck:
                if not self._verify_moves or (
                    last_valid is not None and _states_visually_equal(obs.state, last_valid)
                ):
                    logger.info(
                        "Valid settled 40-card board ready (worst_dist=%.4f)",
                        obs.worst_match_distance,
                    )
                    return obs
                last_valid = obs.state
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return None
                continue

            last_valid = None
            if last_wait_reason != "settling":
                logger.info("Board read did not validate full 40-card deck; waiting to settle...")
                last_wait_reason = "settling"
            controller.report_status("Waiting for cards to settle...")
            if self._sleep(0.20, stop_event):
                return None

        return None

    def _execute_move(
        self,
        controller: SolverController,
        layout: BoardLayout,
        state: ShenzhenState,
        move: Move,
        stop_event: threading.Event,
        *,
        slow_retry: bool = False,
    ) -> bool:
        if stop_event.is_set():
            return False

        if move.kind == "dragon":
            bx, by = layout.dragon_button_center(move.src)
            controller.send_click_to_pid(bx, by)
            return True

        if move.kind == "t2t":
            src_len = len(state.tableau[move.src])
            dst_len = len(state.tableau[move.dst])
            sx, sy = layout.tableau_pickup_point(move.src, move.card_idx, src_len)
            ex, ey = layout.tableau_drop_point(move.dst, dst_len)
        elif move.kind == "t2c":
            src_len = len(state.tableau[move.src])
            sx, sy = layout.tableau_pickup_point(move.src, src_len - 1, src_len)
            ex, ey = layout.cell_center(move.dst)
        elif move.kind == "c2t":
            dst_len = len(state.tableau[move.dst])
            sx, sy = layout.cell_center(move.src)
            ex, ey = layout.tableau_drop_point(move.dst, dst_len)
        elif move.kind == "t2f":
            src_len = len(state.tableau[move.src])
            sx, sy = layout.tableau_pickup_point(move.src, src_len - 1, src_len)
            ex, ey = layout.foundation_center(move.dst)
        elif move.kind == "c2f":
            sx, sy = layout.cell_center(move.src)
            ex, ey = layout.foundation_center(move.dst)
        else:
            raise ValueError(f"Unsupported move kind: {move.kind!r}")

        duration = self._retry_drag_duration if slow_retry else self._drag_duration
        steps = self._retry_drag_steps if slow_retry else self._drag_steps
        settle = (
            self._retry_settle_seconds
            if slow_retry
            else self._drag_settle_seconds
        )
        if slow_retry and settle is None and duration > 0.0:
            settle = 0.085

        return controller.send_drag_to_pid(
            sx,
            sy,
            ex,
            ey,
            duration=duration,
            steps=steps,
            settle_delay=settle,
            stop_event=stop_event,
        )

    def _wait_for_move_outcome(
        self,
        controller: SolverController,
        prev_state: ShenzhenState,
        expected_state: ShenzhenState,
        auto_count: int,
        stop_event: threading.Event,
    ) -> tuple[str, BoardObservation | None]:
        """Closed-loop poll after a move until expected state lands, board wins, or stabilizes.

        Returns `(outcome, observation)` where `outcome` is one of:
        `"matched"`, `"won"`, `"unchanged"`, `"diverged"`, `"aborted"`, or `"timeout"`.
        """
        start = time.monotonic()
        if expected_state.is_won():
            timeout = max(6.0, 2.0 + auto_count * 0.45)
        else:
            timeout = max(1.8, 1.0 + auto_count * 0.50)

        min_unchanged_elapsed = 0.25 if self._poll_interval_seconds > 0 else 0.0
        required_stable = 2

        last_valid_obs: BoardObservation | None = None
        stable_count = 0

        while not stop_event.is_set() and (time.monotonic() - start) < timeout:
            if not controller.is_game_focused():
                logger.warning("Game lost focus while waiting for move outcome")
                return ("aborted", None)

            obs = self._observe_board(controller)
            if obs is None:
                stable_count = 0
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return ("aborted", None)
                continue

            if obs.is_empty_board:
                return ("won", obs)

            if obs.is_valid_deck:
                if not expected_state.is_won() and _states_visually_equal(
                    obs.state, expected_state
                ):
                    return ("matched", obs)

                if last_valid_obs is not None and _states_visually_equal(
                    obs.state, last_valid_obs.state
                ):
                    stable_count += 1
                else:
                    last_valid_obs = obs
                    stable_count = 1

                elapsed = time.monotonic() - start
                if stable_count >= required_stable and elapsed >= min_unchanged_elapsed:
                    if _states_visually_equal(obs.state, prev_state):
                        return ("unchanged", obs)
                    return ("diverged", obs)
            else:
                # Cards mid-animation: reset stability counter and keep waiting
                stable_count = 0
                last_valid_obs = None

            if self._sleep(self._poll_interval_seconds, stop_event):
                return ("aborted", None)

        if stop_event.is_set():
            return ("aborted", None)
        if last_valid_obs is not None:
            if _states_visually_equal(last_valid_obs.state, prev_state):
                return ("unchanged", last_valid_obs)
            return ("diverged", last_valid_obs)
        return ("timeout", None)

    def _wait_for_win_clear(
        self,
        controller: SolverController,
        stop_event: threading.Event,
        timeout_seconds: float = 8.0,
    ) -> bool:
        """Wait for final auto-move cascade to clear the board to empty."""
        deadline = time.monotonic() + timeout_seconds
        while not stop_event.is_set() and time.monotonic() < deadline:
            obs = self._observe_board(controller)
            if obs is not None and obs.is_empty_board:
                return True
            if self._sleep(0.20, stop_event):
                return False
        return False

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> bool:
        """Solve one full game of Shenzhen Solitaire (or run dry-run stub if game is closed)."""
        if controller.active_game_pid is None:
            return controller.stub_solve_once(stop_event)

        consecutive_replan_failures = 0
        max_replan_failures = 4
        pending_obs: BoardObservation | None = None

        while not stop_event.is_set():
            if pending_obs is not None:
                obs = pending_obs
                pending_obs = None
            else:
                controller.report_status("Reading board state...")
                waited = self._wait_for_playable_board(controller, stop_event)
                if waited is None:
                    return False
                obs = waited

            logger.info("Computing solution with weighted A*...")
            controller.report_status("Computing solution...")
            t0 = time.monotonic()
            result = solve_shenzhen(obs.state, stop_event=stop_event)
            logger.info(
                "solve_shenzhen finished in %.3fs: solved=%s moves=%d expanded=%d interrupted=%s",
                time.monotonic() - t0,
                result.solved,
                len(result.moves),
                result.states_expanded,
                result.interrupted,
            )
            if result.interrupted or stop_event.is_set():
                return False

            if not result.solved:
                logger.info("Deal unsolvable within budget; starting new game")
                controller.report_status("Unsolvable deal — starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                continue

            cur_obs = obs
            cur_state, _initial_auto = obs.state.apply_auto_moves()
            total_moves = len(result.moves)
            need_replan = False

            for idx, move in enumerate(result.moves, start=1):
                if stop_event.is_set():
                    return False

                expected_state, auto_count = cur_state.apply_move(move)
                logger.info(
                    "Executing move %d/%d: %s (expected_autos=%d)",
                    idx,
                    total_moves,
                    move.describe(),
                    auto_count,
                )
                controller.report_status(f"Move {idx}/{total_moves}: {move.describe()}")

                if not self._execute_move(controller, cur_obs.layout, cur_state, move, stop_event):
                    logger.warning("Move %d/%d failed or interrupted", idx, total_moves)
                    return False

                if not self._verify_moves:
                    cur_state = expected_state
                    continue

                outcome, new_obs = self._wait_for_move_outcome(
                    controller, cur_state, expected_state, auto_count, stop_event
                )

                if outcome == "unchanged":
                    logger.warning(
                        "Move %d/%d (%s) left board unchanged; retrying with slower drag",
                        idx,
                        total_moves,
                        move.describe(),
                    )
                    if not self._execute_move(
                        controller,
                        cur_obs.layout,
                        cur_state,
                        move,
                        stop_event,
                        slow_retry=True,
                    ):
                        return False
                    outcome, new_obs = self._wait_for_move_outcome(
                        controller, cur_state, expected_state, auto_count, stop_event
                    )

                if outcome == "aborted":
                    return False

                if outcome == "won":
                    logger.info(
                        "Board cleared to empty on move %d/%d — game solved!",
                        idx,
                        total_moves,
                    )
                    return True

                if outcome == "matched" and new_obs is not None:
                    cur_obs = new_obs
                    # Use live foundation_slots from vision alongside expected state
                    cur_state = new_obs.state
                    consecutive_replan_failures = 0
                    continue

                if outcome in ("diverged", "unchanged") and new_obs is not None:
                    logger.warning(
                        "Move %d/%d outcome=%s; replanning from live board",
                        idx,
                        total_moves,
                        outcome,
                    )
                    if outcome == "unchanged":
                        consecutive_replan_failures += 1
                    else:
                        consecutive_replan_failures = 0
                    pending_obs = new_obs
                    need_replan = True
                    break

                logger.warning(
                    "Move %d/%d timed out waiting for board; resyncing",
                    idx,
                    total_moves,
                )
                consecutive_replan_failures += 1
                need_replan = True
                break

            if not need_replan:
                logger.info("All %d moves sent; waiting for win cascade", total_moves)
                controller.report_status("Waiting for win cascade...")
                if self._wait_for_win_clear(controller, stop_event):
                    logger.info("Win cascade cleared; game solved!")
                    return True
                consecutive_replan_failures += 1

            if consecutive_replan_failures >= max_replan_failures:
                logger.warning("Too many consecutive resync failures; starting new game")
                controller.report_status("Resync failed — starting new game...")
                if not self._click_new_game(controller, cur_obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                pending_obs = None

        return False
