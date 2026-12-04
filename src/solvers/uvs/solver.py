"""Live U.V.S. Nirmana — Eternal Solitaire solver with closed-loop verification."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from solvers.base import BaseSolver
from solvers.uvs.game import EternalState, MoveOutcome, apply_move
from solvers.uvs.search import solve_eternal
from solvers.uvs.vision import EternalBoardLayout, EternalObservation, EternalVision

if TYPE_CHECKING:
    from controller import SolverController

logger = logging.getLogger(__name__)


class EternalSolitaireSolver(BaseSolver):
    """Isolated high-score beam-search solver for U.V.S. Nirmana — Eternal Solitaire."""

    def __init__(
        self,
        *,
        search_time_budget: float = 1.6,
        sow_click_delay: float = 0.09,
        capture_click_delay: float = 0.12,
        post_turn_settle: float = 0.14,
        poll_interval_seconds: float = 0.06,
        deal_wait_seconds: float = 0.9,
        verify_moves: bool = True,
    ) -> None:
        self._search_time_budget = search_time_budget
        self._vision = EternalVision()
        self._sow_click_delay = sow_click_delay
        self._capture_click_delay = capture_click_delay
        self._post_turn_settle = post_turn_settle
        self._poll_interval_seconds = poll_interval_seconds
        self._deal_wait_seconds = deal_wait_seconds
        self._verify_moves = verify_moves

    @property
    def game_title(self) -> str:
        return "U.V.S. Nirmana"

    @property
    def minigame_name(self) -> str:
        return "Eternal Solitaire"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        return ("u.v.s. nirmana", "uvs nirmana", "nirmana")

    def _sleep(self, seconds: float, stop_event: threading.Event) -> bool:
        if seconds <= 0:
            return stop_event.is_set()
        return stop_event.wait(timeout=seconds)

    def _observe_board(self, controller: SolverController) -> EternalObservation | None:
        img, bounds = controller.capture_screen()
        return self._vision.read_board(img, screen_bounds=bounds)

    def _click_new_game(
        self,
        controller: SolverController,
        layout: EternalBoardLayout,
        stop_event: threading.Event,
    ) -> bool:
        nx, ny = layout.new_game_button_center()
        logger.info("Clicking U.V.S. Nirmana NEW GAME at (%.1f, %.1f)", nx, ny)
        controller.send_click_to_pid(nx, ny)
        return not self._sleep(self._deal_wait_seconds, stop_event)

    def _wait_for_playable_board(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> EternalObservation | None:
        """Wait until a stable, non-empty Eternal Solitaire board is readable."""
        last_wait_reason: str | None = None
        last_state: EternalState | None = None

        while not stop_event.is_set():
            snap = controller.refresh_window_snapshot(self.window_patterns)
            if not snap.game_is_running:
                logger.warning("U.V.S. Nirmana window no longer detected; aborting solve_once")
                controller.report_status("U.V.S. Nirmana closed.")
                return None

            obs = self._observe_board(controller)
            if obs is None:
                last_state = None
                if last_wait_reason != "no_board":
                    logger.info("Eternal Solitaire board not detected yet; waiting...")
                    last_wait_reason = "no_board"
                from controller import has_screen_recording_permission

                if not has_screen_recording_permission():
                    controller.report_status(
                        "Missing macOS Screen Recording permission for terminal!"
                    )
                else:
                    controller.report_status("Waiting for Eternal Solitaire board...")
                if self._sleep(0.25, stop_event):
                    return None
                continue

            if obs.state.is_won():
                last_state = None
                if last_wait_reason != "already_won":
                    logger.info("Board is currently empty (0 seeds); clicking NEW GAME")
                    last_wait_reason = "already_won"
                controller.report_status("Starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return None
                continue

            # If a previous capture glow is sitting on screen, clear it before solving.
            if obs.glowing_pits:
                last_state = None
                pit_g = obs.glowing_pits[0]
                gx, gy = obs.layout.pit_click_point(pit_g)
                logger.info("Clicking pending glowing pit %d at (%.1f, %.1f)", pit_g, gx, gy)
                controller.send_click_to_pid(gx, gy)
                if self._sleep(self._capture_click_delay, stop_event):
                    return None
                continue

            if not self._verify_moves or last_state == obs.state:
                logger.info(
                    "Settled Eternal Solitaire board: counts=%s total=%d peril=%s dist=%.4f",
                    obs.state.counts,
                    obs.state.total_seeds,
                    obs.state.in_peril,
                    obs.worst_match_distance,
                )
                return obs

            last_state = obs.state
            if self._sleep(self._poll_interval_seconds, stop_event):
                return None

        return None

    def _execute_turn(
        self,
        controller: SolverController,
        layout: EternalBoardLayout,
        outcome: MoveOutcome,
        stop_event: threading.Event,
    ) -> bool:
        """Click source pit -> sow clockwise 1 click per seed -> click capture chain pits."""
        if stop_event.is_set() or not controller.is_game_focused():
            return False

        # 1. Pick up all seeds from source pit.
        sx, sy = layout.pit_click_point(outcome.source_pit)
        controller.send_click_to_pid(sx, sy)
        if self._sleep(self._sow_click_delay, stop_event):
            return False

        # Verify pickup registered when closed-loop verification is enabled.
        if self._verify_moves:
            post_pickup = self._observe_board(controller)
            if (
                post_pickup is not None
                and post_pickup.state.counts[outcome.source_pit] > 0
                and not post_pickup.glowing_pits
            ):
                logger.warning(
                    "Pickup click on pit %d did not register; retrying once",
                    outcome.source_pit,
                )
                if not controller.is_game_focused():
                    return False
                controller.send_click_to_pid(sx, sy)
                if self._sleep(self._sow_click_delay * 1.4, stop_event):
                    return False

        # 2. Sow clockwise: 1 click per consecutive pit.
        for sow_pit in outcome.sow_pits:
            if stop_event.is_set() or not controller.is_game_focused():
                return False
            px, py = layout.pit_click_point(sow_pit)
            controller.send_click_to_pid(px, py)
            if self._sleep(self._sow_click_delay, stop_event):
                return False

        # 3. Collect points: click each glowing capture pit in counter-clockwise order.
        for cap_pit in outcome.capture_pits:
            if stop_event.is_set() or not controller.is_game_focused():
                return False
            # Brief extra pause so the +2/+3/+4/+9 capture highlight is active before clicking.
            if self._capture_click_delay > self._sow_click_delay:
                extra = self._capture_click_delay - self._sow_click_delay
                if self._sleep(extra, stop_event):
                    return False
            cx, cy = layout.pit_click_point(cap_pit)
            controller.send_click_to_pid(cx, cy)
            if self._sleep(self._capture_click_delay, stop_event):
                return False

        return True

    def _wait_for_turn_outcome(
        self,
        controller: SolverController,
        prev_state: EternalState,
        expected_state: EternalState,
        stop_event: threading.Event,
    ) -> tuple[str, EternalObservation | None]:
        """Poll after executing a turn, finishing any leftover capture glow if needed."""
        if self._sleep(self._post_turn_settle, stop_event):
            return ("aborted", None)

        deadline = time.monotonic() + (2.5 if expected_state.is_won() else 1.5)
        last_obs: EternalObservation | None = None
        stable = 0
        extra_capture_clicks = 0

        while not stop_event.is_set() and time.monotonic() < deadline:
            if not controller.is_game_focused():
                logger.warning("Game lost focus while waiting for Eternal Solitaire turn outcome")
                return ("aborted", None)

            obs = self._observe_board(controller)
            if obs is None:
                stable = 0
                if self._sleep(self._poll_interval_seconds, stop_event):
                    return ("aborted", None)
                continue

            # If a capture or next-sow highlight is still waiting for a click, click it now.
            if obs.glowing_pits and extra_capture_clicks < 24:
                pit_g = obs.glowing_pits[0]
                gx, gy = obs.layout.pit_click_point(pit_g)
                logger.info(
                    "Clicking lingering glowing pit %d at (%.1f, %.1f)",
                    pit_g,
                    gx,
                    gy,
                )
                controller.send_click_to_pid(gx, gy)
                extra_capture_clicks += 1
                stable = 0
                deadline = max(deadline, time.monotonic() + 1.0)
                if self._sleep(self._capture_click_delay, stop_event):
                    return ("aborted", None)
                continue

            if obs.state.is_won():
                return ("won", obs)

            if obs.state == expected_state:
                return ("matched", obs)

            if last_obs is not None and obs.state == last_obs.state:
                stable += 1
            else:
                last_obs = obs
                stable = 1

            if stable >= 2:
                if obs.state == prev_state:
                    return ("unchanged", obs)
                return ("diverged", obs)

            if self._sleep(self._poll_interval_seconds, stop_event):
                return ("aborted", None)

        if stop_event.is_set():
            return ("aborted", None)
        if last_obs is not None:
            if last_obs.state.is_won():
                return ("won", last_obs)
            if last_obs.state == prev_state:
                return ("unchanged", last_obs)
            return ("diverged", last_obs)
        return ("timeout", None)

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> bool:
        """Solve one full game of Eternal Solitaire and leave the won board untouched."""
        if controller.active_game_pid is None:
            return controller.stub_solve_once(stop_event)

        consecutive_replan_failures = 0
        max_replan_failures = 4
        pending_obs: EternalObservation | None = None

        while not stop_event.is_set():
            if pending_obs is not None:
                obs = pending_obs
                pending_obs = None
            else:
                controller.report_status("Reading Eternal Solitaire board...")
                waited = self._wait_for_playable_board(controller, stop_event)
                if waited is None:
                    return False
                obs = waited

            logger.info("Computing Eternal Solitaire solution...")
            controller.report_status("Searching for high-score solution...")
            t0 = time.monotonic()
            result = solve_eternal(
                obs.state,
                time_budget_seconds=self._search_time_budget,
                stop_event=stop_event,
            )
            logger.info(
                "solve_eternal finished in %.3fs: solved=%s moves=%d score=%d expanded=%d",
                time.monotonic() - t0,
                result.solved,
                len(result.moves),
                result.expected_score,
                result.states_expanded,
            )
            if result.interrupted or stop_event.is_set():
                return False

            if not result.solved:
                logger.info("Eternal Solitaire deal unsolvable; clicking NEW GAME")
                controller.report_status("Unsolvable deal — starting new game...")
                if not self._click_new_game(controller, obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                continue

            cur_obs = obs
            cur_state = obs.state
            total_turns = len(result.moves)
            need_replan = False

            for idx, pit in enumerate(result.moves, start=1):
                if stop_event.is_set():
                    return False

                outcome = apply_move(cur_state, pit)
                if outcome is None or outcome.lost:
                    logger.warning(
                        "Planned move %d (pit %d) invalid for state %s",
                        idx,
                        pit,
                        cur_state,
                    )
                    need_replan = True
                    break

                logger.info(
                    "Turn %d/%d: pick pit %d (%d seeds) -> sow %s, capture %s (+%d pts)",
                    idx,
                    total_turns,
                    pit,
                    cur_state.counts[pit],
                    outcome.sow_pits,
                    outcome.capture_pits,
                    outcome.points,
                )
                controller.report_status(
                    f"Turn {idx}/{total_turns} (target score {result.expected_score})"
                )

                if not self._execute_turn(controller, cur_obs.layout, outcome, stop_event):
                    logger.warning("Turn %d/%d execution failed or interrupted", idx, total_turns)
                    return False

                if not self._verify_moves:
                    cur_state = outcome.next_state
                    if cur_state.is_won():
                        logger.info("Eternal Solitaire victory reached (unverified mode)!")
                        return True
                    continue

                status, new_obs = self._wait_for_turn_outcome(
                    controller, cur_state, outcome.next_state, stop_event
                )

                if status == "aborted":
                    return False

                if status == "won":
                    logger.info(
                        "Eternal Solitaire victory on turn %d/%d! Leaving board untouched.",
                        idx,
                        total_turns,
                    )
                    controller.report_status("Victory! Board cleared.")
                    return True

                if status == "matched" and new_obs is not None:
                    cur_obs = new_obs
                    cur_state = new_obs.state
                    consecutive_replan_failures = 0
                    continue

                if status in ("diverged", "unchanged") and new_obs is not None:
                    logger.warning(
                        "Turn %d/%d outcome=%s (expected=%s observed=%s); replanning",
                        idx,
                        total_turns,
                        status,
                        outcome.next_state,
                        new_obs.state,
                    )
                    if status == "unchanged":
                        consecutive_replan_failures += 1
                    else:
                        consecutive_replan_failures = 0
                    pending_obs = new_obs
                    need_replan = True
                    break

                logger.warning("Turn %d/%d verification timed out; resyncing", idx, total_turns)
                consecutive_replan_failures += 1
                need_replan = True
                break

            if not need_replan:
                # Final check after executing all planned turns; leave finished game untouched.
                final_obs = self._observe_board(controller)
                if final_obs is not None and final_obs.state.is_won():
                    logger.info("Eternal Solitaire victory confirmed! Leaving board untouched.")
                    controller.report_status("Victory! Board cleared.")
                    return True
                consecutive_replan_failures += 1

            if consecutive_replan_failures >= max_replan_failures:
                logger.warning("Too many resync failures; starting new game")
                controller.report_status("Resync failed — starting new game...")
                if not self._click_new_game(controller, cur_obs.layout, stop_event):
                    return False
                consecutive_replan_failures = 0
                pending_obs = None

        return False
