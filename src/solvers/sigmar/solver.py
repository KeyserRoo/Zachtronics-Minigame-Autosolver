"""Live Sigmar's Garden solver connecting hex vision, bitmask search, and focus-guarded clicks."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from solvers.base import BaseSolver
from solvers.sigmar.game import SigmarBoard, SigmarMove
from solvers.sigmar.search import solve_sigmar
from solvers.sigmar.vision import SigmarBoardLayout, SigmarObservation, SigmarVision

if TYPE_CHECKING:
    from controller import SolverController

logger = logging.getLogger(__name__)


class SigmarsGardenSolver(BaseSolver):
    """Isolated solver for Opus Magnum — Sigmar's Garden."""

    def __init__(
        self,
        *,
        inter_click_seconds: float = 0.06,
        retry_inter_click_seconds: float = 0.10,
        poll_interval_seconds: float = 0.05,
        deal_wait_seconds: float = 1.6,
        verify_moves: bool = True,
    ) -> None:
        self._vision = SigmarVision()
        self._inter_click_seconds = inter_click_seconds
        self._retry_inter_click_seconds = retry_inter_click_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._deal_wait_seconds = deal_wait_seconds
        self._post_deal_settle_seconds = 0.55 if deal_wait_seconds > 0 else 0.0
        self._verify_moves = verify_moves

    @property
    def game_title(self) -> str:
        return "Opus Magnum"

    @property
    def minigame_name(self) -> str:
        return "Sigmar's Garden"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        return ("opus magnum", "lightning")

    def _sleep(self, seconds: float, stop_event: threading.Event) -> bool:
        if seconds <= 0:
            return stop_event.is_set()
        return stop_event.wait(timeout=seconds)

    def _observe_board(self, controller: SolverController) -> SigmarObservation | None:
        img, bounds = controller.capture_screen()
        return self._vision.read_board(img, screen_bounds=bounds)

    def _click_new_game(
        self,
        controller: SolverController,
        layout: SigmarBoardLayout,
        stop_event: threading.Event,
    ) -> bool:
        nx, ny = layout.new_game_button_center()
        logger.info("Clicking Sigmar NEW GAME at (%.1f, %.1f)", nx, ny)
        controller.send_click_to_pid(nx, ny)
        return not self._sleep(self._deal_wait_seconds, stop_event)

    def _wait_for_playable_board(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> SigmarObservation | None:
        """Wait until a valid, settled Sigmar's Garden board is readable."""
        last_wait_reason: str | None = None
        last_valid_mask: int | None = None

        while not stop_event.is_set():
            snap = controller.refresh_window_snapshot(self.window_patterns)
            if not snap.game_is_running:
                logger.warning("Opus Magnum window no longer detected; aborting solve_once")
                controller.report_status("Opus Magnum closed.")
                return None

            obs = self._observe_board(controller)
            if obs is None:
                last_valid_mask = None
                if last_wait_reason != "no_board":
                    logger.info("Sigmar hex board not detected yet; waiting...")
                    last_wait_reason = "no_board"
                from controller import has_screen_recording_permission

                if not has_screen_recording_permission():
                    controller.report_status(
                        "Missing macOS Screen Recording permission for terminal!"
                    )
                else:
                    controller.report_status("Waiting for Sigmar's Garden board...")
                if self._sleep(0.25, stop_event):
                    return None
                continue

            if obs.is_empty_board:
                last_valid_mask = None
                logger.info("Detected empty/victory Sigmar board; clicking NEW GAME")
                last_wait_reason = "empty"
                controller.report_status("Starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return None
                continue

            if obs.is_valid_playable:
                cur_mask = obs.board.occupied_mask()
                if not self._verify_moves or last_valid_mask == cur_mask:
                    # After a fresh deal finishes dropping all 55 marbles, Opus Magnum plays
                    # a brief unlock glow (~0.5s) before accepting clicks.
                    if (
                        last_wait_reason in ("empty", "settling")
                        and self._post_deal_settle_seconds > 0
                    ):
                        if self._sleep(self._post_deal_settle_seconds, stop_event):
                            return None
                        refreshed = self._observe_board(controller)
                        if refreshed is not None and refreshed.is_valid_playable:
                            obs = refreshed
                    logger.info(
                        "Valid settled Sigmar board ready (marbles=%d, full=%s, min_conf=%.3f)",
                        obs.board.marble_count(),
                        obs.is_valid_full_deck,
                        obs.min_confidence,
                    )
                    return obs
                last_valid_mask = cur_mask
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return None
                continue

            last_valid_mask = None
            if last_wait_reason != "settling":
                logger.info("Sigmar board not playable/settled yet; waiting...")
                last_wait_reason = "settling"
            controller.report_status("Waiting for marbles to settle...")
            if self._sleep(0.20, stop_event):
                return None

        return None

    def _execute_move(
        self,
        controller: SolverController,
        layout: SigmarBoardLayout,
        move: SigmarMove,
        stop_event: threading.Event,
        *,
        triple_retry: bool = False,
    ) -> bool:
        if stop_event.is_set() or not controller.is_game_focused():
            return False

        if move.is_gold_click:
            gx, gy = layout.hex_center(move.first)
            controller.send_click_to_pid(gx, gy)
            return True

        delay = self._retry_inter_click_seconds if triple_retry else self._inter_click_seconds

        # On retry, click A -> B -> A: mathematically resolves EVERY prior selection state:
        # - selected=None -> A selects A, B clears (A+B), A hits empty hex (no-op)
        # - selected=A    -> A deselects A, B selects B, A clears (B+A)
        # - selected=B    -> A clears (B+A), B & A hit empty hexes (no-ops)
        # - selected=C    -> A selects A, B clears (A+B), A hits empty hex (no-op)
        click_sequence = (
            (move.first, move.second, move.first)
            if triple_retry
            else (move.first, move.second)
        )

        for step_i, hex_idx in enumerate(click_sequence):
            if step_i > 0:
                if self._sleep(delay, stop_event):
                    return False
                if not controller.is_game_focused():
                    return False
            px, py = layout.hex_center(hex_idx)
            controller.send_click_to_pid(px, py)
        return True

    def _wait_for_move_outcome(
        self,
        controller: SolverController,
        prev_mask: int,
        expected_mask: int,
        stop_event: threading.Event,
    ) -> tuple[str, SigmarObservation | None]:
        """Closed-loop poll after clicking a marble pair (or Gold)."""
        start = time.monotonic()
        timeout = 3.0 if expected_mask == 0 else 1.5
        min_unchanged_elapsed = 0.22 if self._poll_interval_seconds > 0 else 0.0

        last_obs: SigmarObservation | None = None
        last_mask: int | None = None
        stable_count = 0

        while not stop_event.is_set() and (time.monotonic() - start) < timeout:
            if not controller.is_game_focused():
                logger.warning("Game lost focus while waiting for Sigmar move outcome")
                return ("aborted", None)

            obs = self._observe_board(controller)
            if obs is None:
                stable_count = 0
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return ("aborted", None)
                continue

            if obs.is_empty_board:
                return ("won", obs)

            cur_mask = obs.board.occupied_mask()
            if expected_mask != 0 and cur_mask == expected_mask:
                return ("matched", obs)

            if last_mask == cur_mask:
                stable_count += 1
            else:
                last_mask = cur_mask
                last_obs = obs
                stable_count = 1

            elapsed = time.monotonic() - start
            if stable_count >= 2 and elapsed >= min_unchanged_elapsed:
                if cur_mask == prev_mask:
                    return ("unchanged", obs)
                return ("diverged", obs)

            if self._sleep(self._poll_interval_seconds, stop_event):
                return ("aborted", None)

        if stop_event.is_set():
            return ("aborted", None)
        if last_obs is not None:
            if last_mask == prev_mask:
                return ("unchanged", last_obs)
            return ("diverged", last_obs)
        return ("timeout", None)

    def _wait_for_win_clear(
        self,
        controller: SolverController,
        stop_event: threading.Event,
        timeout_seconds: float = 5.0,
    ) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while not stop_event.is_set() and time.monotonic() < deadline:
            obs = self._observe_board(controller)
            if obs is not None and obs.is_empty_board:
                return True
            if self._sleep(0.15, stop_event):
                return False
        return False

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> bool:
        """Solve one full game of Sigmar's Garden (or run dry-run stub if game is closed)."""
        if controller.active_game_pid is None:
            return controller.stub_solve_once(stop_event)

        consecutive_replan_failures = 0
        max_replan_failures = 4
        pending_obs: SigmarObservation | None = None

        while not stop_event.is_set():
            if pending_obs is not None:
                obs = pending_obs
                pending_obs = None
            else:
                controller.report_status("Reading Sigmar's Garden board...")
                waited = self._wait_for_playable_board(controller, stop_event)
                if waited is None:
                    return False
                obs = waited

            logger.info("Computing Sigmar's Garden solution...")
            controller.report_status("Computing solution...")
            t0 = time.monotonic()
            result = solve_sigmar(obs.board, stop_event=stop_event)
            logger.info(
                "solve_sigmar finished in %.3fs: solved=%s moves=%d visited=%d interrupted=%s",
                time.monotonic() - t0,
                result.solved,
                len(result.moves),
                result.states_visited,
                result.interrupted,
            )
            if result.interrupted or stop_event.is_set():
                return False

            if not result.solved:
                logger.info("Sigmar board unsolvable within budget; starting new game")
                controller.report_status("Unsolvable board — starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                continue

            cur_obs = obs
            cur_board: SigmarBoard = obs.board
            total_moves = len(result.moves)
            need_replan = False

            for idx, move in enumerate(result.moves, start=1):
                if stop_event.is_set():
                    return False

                prev_mask = cur_board.occupied_mask()
                next_board = cur_board.apply_move(move)
                expected_mask = next_board.occupied_mask()

                desc = move.describe(cur_board)
                logger.info("Executing Sigmar move %d/%d: %s", idx, total_moves, desc)
                controller.report_status(f"Move {idx}/{total_moves}: {desc}")

                if not self._execute_move(controller, cur_obs.layout, move, stop_event):
                    logger.warning("Sigmar move %d/%d failed or interrupted", idx, total_moves)
                    return False

                if not self._verify_moves:
                    cur_board = next_board
                    continue

                outcome, new_obs = self._wait_for_move_outcome(
                    controller, prev_mask, expected_mask, stop_event
                )

                if outcome == "unchanged":
                    logger.warning(
                        "Sigmar move %d/%d (%s) left board unchanged; retrying with A->B->A",
                        idx,
                        total_moves,
                        desc,
                    )
                    if not self._execute_move(
                        controller,
                        cur_obs.layout,
                        move,
                        stop_event,
                        triple_retry=True,
                    ):
                        return False
                    outcome, new_obs = self._wait_for_move_outcome(
                        controller, prev_mask, expected_mask, stop_event
                    )

                if outcome == "aborted":
                    return False

                if outcome == "won":
                    logger.info(
                        "Sigmar board cleared on move %d/%d — victory!",
                        idx,
                        total_moves,
                    )
                    return True

                if outcome == "matched" and new_obs is not None:
                    cur_obs = new_obs
                    cur_board = next_board
                    consecutive_replan_failures = 0
                    continue

                if outcome in ("diverged", "unchanged") and new_obs is not None:
                    logger.warning(
                        "Sigmar move %d/%d outcome=%s; replanning from live board",
                        idx,
                        total_moves,
                        outcome,
                    )
                    if outcome == "unchanged":
                        consecutive_replan_failures += 1
                    else:
                        consecutive_replan_failures = 0
                    if new_obs.is_valid_playable:
                        pending_obs = new_obs
                    need_replan = True
                    break

                logger.warning("Sigmar move %d/%d timed out; resyncing", idx, total_moves)
                consecutive_replan_failures += 1
                need_replan = True
                break

            if not need_replan:
                logger.info("All %d Sigmar moves sent; waiting for board clear", total_moves)
                controller.report_status("Waiting for victory clear...")
                if self._wait_for_win_clear(controller, stop_event):
                    logger.info("Sigmar board cleared — victory!")
                    return True
                consecutive_replan_failures += 1

            if consecutive_replan_failures >= max_replan_failures:
                logger.warning("Too many Sigmar resync failures; starting new game")
                controller.report_status("Resync failed — starting new game...")
                if not self._click_new_game(controller, cur_obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                pending_obs = None

        return False
