"""Live MOLEK-SYNTEZ Solitaire solver with closed-loop click verification."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from solvers.base import BaseSolver
from solvers.molek.game import MolekMove, MolekState
from solvers.molek.search import solve_molek
from solvers.molek.vision import (
    COL_XS,
    COL_Y0,
    MolekBoardLayout,
    MolekObservation,
    MolekVision,
)

if TYPE_CHECKING:
    from controller import SolverController

logger = logging.getLogger(__name__)


class MolekSolitaireSolver(BaseSolver):
    """Isolated solver for MOLEK-SYNTEZ — Solitaire."""

    def __init__(
        self,
        *,
        inter_click_seconds: float = 0.08,
        retry_inter_click_seconds: float = 0.14,
        poll_interval_seconds: float = 0.06,
        deal_wait_seconds: float = 1.4,
        verify_moves: bool = True,
    ) -> None:
        self._vision = MolekVision()
        self._inter_click_seconds = inter_click_seconds
        self._retry_inter_click_seconds = retry_inter_click_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._deal_wait_seconds = deal_wait_seconds
        self._post_deal_settle_seconds = 0.35 if deal_wait_seconds > 0 else 0.0
        self._verify_moves = verify_moves

    @property
    def game_title(self) -> str:
        return "MOLEK-SYNTEZ"

    @property
    def minigame_name(self) -> str:
        return "Solitaire"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        return ("molek-syntez", "molek")

    def _sleep(self, seconds: float, stop_event: threading.Event) -> bool:
        if seconds <= 0:
            return stop_event.is_set()
        return stop_event.wait(timeout=seconds)

    def _observe_board(self, controller: SolverController) -> MolekObservation | None:
        img, bounds = controller.capture_screen()
        return self._vision.read_board(img, screen_bounds=bounds)

    def _click_new_game(
        self,
        controller: SolverController,
        layout: MolekBoardLayout,
        stop_event: threading.Event,
    ) -> bool:
        nx, ny = layout.new_game_button_center()
        logger.info("Clicking MOLEK-SYNTEZ NEW GAME at (%.1f, %.1f)", nx, ny)
        controller.send_click_to_pid(nx, ny)
        return not self._sleep(self._deal_wait_seconds, stop_event)

    def _click_victory_dismiss(
        self,
        controller: SolverController,
        layout: MolekBoardLayout,
        stop_event: threading.Event,
    ) -> bool:
        vx, vy = layout.victory_banner_center()
        logger.info("Dismissing MOLEK-SYNTEZ VICTORY banner at (%.1f, %.1f)", vx, vy)
        controller.send_click_to_pid(vx, vy)
        return not self._sleep(min(0.6, self._deal_wait_seconds), stop_event)

    def _wait_for_playable_board(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> MolekObservation | None:
        """Wait until a valid, settled 36-card MOLEK-SYNTEZ board is readable."""
        last_wait_reason: str | None = None
        last_valid_state: MolekState | None = None

        while not stop_event.is_set():
            snap = controller.refresh_window_snapshot(self.window_patterns)
            if not snap.game_is_running:
                logger.warning("MOLEK-SYNTEZ window no longer detected; aborting solve_once")
                controller.report_status("MOLEK-SYNTEZ closed.")
                return None

            obs = self._observe_board(controller)
            if obs is None:
                last_valid_state = None
                if last_wait_reason != "no_board":
                    logger.info("MOLEK-SYNTEZ Solitaire board not detected yet; waiting...")
                    last_wait_reason = "no_board"
                from controller import has_screen_recording_permission

                if not has_screen_recording_permission():
                    controller.report_status(
                        "Missing macOS Screen Recording permission for terminal!"
                    )
                else:
                    controller.report_status("Waiting for MOLEK-SYNTEZ Solitaire board...")
                if self._sleep(0.25, stop_event):
                    return None
                continue

            if obs.is_victory_banner or obs.is_won_board:
                last_valid_state = None
                last_wait_reason = "won"
                controller.report_status("Starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return None
                continue

            if obs.is_valid_deck:
                if not self._verify_moves or last_valid_state == obs.state:
                    if (
                        last_wait_reason in ("victory", "won", "settling")
                        and self._post_deal_settle_seconds > 0
                    ):
                        if self._sleep(self._post_deal_settle_seconds, stop_event):
                            return None
                        refreshed = self._observe_board(controller)
                        if refreshed is not None and refreshed.is_valid_deck:
                            obs = refreshed
                    logger.info(
                        "Valid settled MOLEK-SYNTEZ board ready (collapsed=%d, worst_dist=%.4f)",
                        obs.state.collapsed_count(),
                        obs.worst_match_distance,
                    )
                    return obs
                last_valid_state = obs.state
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return None
                continue

            last_valid_state = None
            if last_wait_reason != "settling":
                logger.info("MOLEK-SYNTEZ board not settled yet; waiting...")
                last_wait_reason = "settling"
            controller.report_status("Waiting for cards to settle...")
            if self._sleep(0.20, stop_event):
                return None

        return None

    def _execute_move(
        self,
        controller: SolverController,
        layout: MolekBoardLayout,
        state: MolekState,
        move: MolekMove,
        stop_event: threading.Event,
        *,
        is_retry: bool = False,
    ) -> bool:
        if stop_event.is_set() or not controller.is_game_focused():
            return False

        delay = self._retry_inter_click_seconds if is_retry else self._inter_click_seconds

        if is_retry:
            # Click empty black background left of column 0 to clear any stuck selection
            bx, by = layout.canonical_to_screen(float(COL_XS[0] - 80), float(COL_Y0 + 80))
            controller.send_click_to_pid(bx, by)
            if self._sleep(delay, stop_event):
                return False
            if not controller.is_game_focused():
                return False

        src_len = len(state.columns[move.src_col].cards)
        dst_len = len(state.columns[move.dst_col].cards)

        sx, sy = layout.card_click_point(move.src_col, move.card_idx, src_len)
        controller.send_click_to_pid(sx, sy)
        if self._sleep(delay, stop_event):
            return False
        if not controller.is_game_focused():
            return False

        dx, dy = layout.column_dest_point(move.dst_col, dst_len)
        controller.send_click_to_pid(dx, dy)
        return True

    def _wait_for_move_outcome(
        self,
        controller: SolverController,
        prev_state: MolekState,
        expected_state: MolekState,
        stop_event: threading.Event,
    ) -> tuple[str, MolekObservation | None]:
        """Closed-loop poll after clicking source -> destination."""
        start = time.monotonic()
        timeout = 3.5 if expected_state.is_won() else 1.8
        min_unchanged_elapsed = 0.25 if self._poll_interval_seconds > 0 else 0.0

        last_valid_obs: MolekObservation | None = None
        stable_count = 0

        while not stop_event.is_set() and (time.monotonic() - start) < timeout:
            if not controller.is_game_focused():
                logger.warning("Game lost focus while waiting for MOLEK-SYNTEZ move outcome")
                return ("aborted", None)

            obs = self._observe_board(controller)
            if obs is None:
                stable_count = 0
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return ("aborted", None)
                continue

            if obs.is_victory_banner or obs.is_won_board:
                return ("won", obs)

            if obs.is_valid_deck:
                if not expected_state.is_won() and obs.state == expected_state:
                    return ("matched", obs)

                if last_valid_obs is not None and obs.state == last_valid_obs.state:
                    stable_count += 1
                else:
                    last_valid_obs = obs
                    stable_count = 1

                elapsed = time.monotonic() - start
                if stable_count >= 2 and elapsed >= min_unchanged_elapsed:
                    if obs.state == prev_state:
                        return ("unchanged", obs)
                    return ("diverged", obs)
            else:
                stable_count = 0
                last_valid_obs = None

            if self._sleep(self._poll_interval_seconds, stop_event):
                return ("aborted", None)

        if stop_event.is_set():
            return ("aborted", None)
        if last_valid_obs is not None:
            if last_valid_obs.state == prev_state:
                return ("unchanged", last_valid_obs)
            return ("diverged", last_valid_obs)
        return ("timeout", None)

    def _wait_for_win(
        self,
        controller: SolverController,
        stop_event: threading.Event,
        timeout_seconds: float = 5.0,
    ) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while not stop_event.is_set() and time.monotonic() < deadline:
            obs = self._observe_board(controller)
            if obs is not None and (obs.is_victory_banner or obs.is_won_board):
                return True
            if self._sleep(0.15, stop_event):
                return False
        return False

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> bool:
        """Solve one full game of MOLEK-SYNTEZ Solitaire (or run dry-run stub if closed)."""
        if controller.active_game_pid is None:
            return controller.stub_solve_once(stop_event)

        consecutive_replan_failures = 0
        max_replan_failures = 4
        pending_obs: MolekObservation | None = None

        while not stop_event.is_set():
            if pending_obs is not None:
                obs = pending_obs
                pending_obs = None
            else:
                controller.report_status("Reading MOLEK-SYNTEZ board...")
                waited = self._wait_for_playable_board(controller, stop_event)
                if waited is None:
                    return False
                obs = waited

            logger.info("Computing MOLEK-SYNTEZ solution...")
            controller.report_status("Computing solution...")
            t0 = time.monotonic()
            result = solve_molek(obs.state, stop_event=stop_event)
            logger.info(
                "solve_molek finished in %.3fs: solved=%s moves=%d expanded=%d interrupted=%s",
                time.monotonic() - t0,
                result.solved,
                len(result.moves),
                result.states_expanded,
                result.interrupted,
            )
            if result.interrupted or stop_event.is_set():
                return False

            if not result.solved:
                logger.info("MOLEK-SYNTEZ deal unsolvable within budget; starting new game")
                controller.report_status("Unsolvable deal — starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                continue

            cur_obs = obs
            cur_state = obs.state.normalize()
            total_moves = len(result.moves)
            need_replan = False

            for idx, move in enumerate(result.moves, start=1):
                if stop_event.is_set():
                    return False

                expected_state = cur_state.apply_move(move)
                desc = move.describe(cur_state)
                logger.info("Executing MOLEK move %d/%d: %s", idx, total_moves, desc)
                controller.report_status(f"Move {idx}/{total_moves}: {desc}")

                if not self._execute_move(controller, cur_obs.layout, cur_state, move, stop_event):
                    logger.warning("MOLEK move %d/%d failed or interrupted", idx, total_moves)
                    return False

                if not self._verify_moves:
                    cur_state = expected_state
                    continue

                outcome, new_obs = self._wait_for_move_outcome(
                    controller, cur_state, expected_state, stop_event
                )

                if outcome == "unchanged":
                    logger.warning(
                        "MOLEK move %d/%d (%s) left board unchanged; deselecting and retrying",
                        idx,
                        total_moves,
                        desc,
                    )
                    if not self._execute_move(
                        controller,
                        cur_obs.layout,
                        cur_state,
                        move,
                        stop_event,
                        is_retry=True,
                    ):
                        return False
                    outcome, new_obs = self._wait_for_move_outcome(
                        controller, cur_state, expected_state, stop_event
                    )

                if outcome == "aborted":
                    return False

                if outcome == "won":
                    logger.info(
                        "MOLEK-SYNTEZ victory reached on move %d/%d!",
                        idx,
                        total_moves,
                    )
                    return True

                if outcome == "matched" and new_obs is not None:
                    cur_obs = new_obs
                    cur_state = new_obs.state
                    consecutive_replan_failures = 0
                    continue

                if outcome in ("diverged", "unchanged") and new_obs is not None:
                    logger.warning(
                        "MOLEK move %d/%d outcome=%s; replanning from live board",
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

                logger.warning("MOLEK move %d/%d timed out; resyncing", idx, total_moves)
                consecutive_replan_failures += 1
                need_replan = True
                break

            if not need_replan:
                logger.info("All %d MOLEK moves sent; waiting for VICTORY", total_moves)
                controller.report_status("Waiting for VICTORY...")
                if self._wait_for_win(controller, stop_event):
                    logger.info("MOLEK-SYNTEZ victory confirmed!")
                    return True
                consecutive_replan_failures += 1

            if consecutive_replan_failures >= max_replan_failures:
                logger.warning("Too many MOLEK resync failures; starting new game")
                controller.report_status("Resync failed — starting new game...")
                if not self._click_new_game(controller, cur_obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                pending_obs = None

        return False
