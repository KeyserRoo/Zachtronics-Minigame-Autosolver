from __future__ import annotations

import random
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from controller import SolverController, WindowBounds, WindowSnapshot
from solvers.shenzhen import ShenzhenSolitaireSolver
from solvers.shenzhen.game import (
    CELL_EMPTY,
    CELL_LOCKED_BASE,
    DRAGON_RED,
    DRAGON_WHITE,
    FLOWER,
    FULL_DECK_COUNTS,
    Move,
    ShenzhenState,
    can_stack_on,
    str_to_card,
)
from solvers.shenzhen.search import solve_shenzhen
from solvers.shenzhen.solver import _states_visually_equal
from solvers.shenzhen.vision import (
    CANON_H,
    CANON_W,
    BoardLayout,
    BoardObservation,
    ShenzhenVision,
    detect_green_board,
)

# Exact 8x5 initial deal from screenshots/shenzhen/full.png
FULL_DEAL_LABELS: tuple[tuple[str, ...], ...] = (
    ("5B", "F", "6R", "2R", "2G"),
    ("DR", "8R", "1B", "4R", "3B"),
    ("6B", "2B", "1R", "DW", "5G"),
    ("DR", "DR", "9G", "DW", "DW"),
    ("7B", "5R", "3R", "DR", "3G"),
    ("9B", "6G", "9R", "DG", "8B"),
    ("7G", "DG", "8G", "DG", "4B"),
    ("1G", "DG", "4G", "DW", "7R"),
)


def _state_from_labels(cols: tuple[tuple[str, ...], ...]) -> ShenzhenState:
    return ShenzhenState(
        tableau=tuple(tuple(str_to_card(lbl) for lbl in col) for col in cols)
    )


def test_card_stacking_rules() -> None:
    assert can_stack_on(str_to_card("4R"), str_to_card("5B")) is True
    assert can_stack_on(str_to_card("4G"), str_to_card("5B")) is True
    # Same suit cannot stack
    assert can_stack_on(str_to_card("4B"), str_to_card("5B")) is False
    # Wrong rank cannot stack
    assert can_stack_on(str_to_card("6R"), str_to_card("5B")) is False
    assert can_stack_on(str_to_card("3R"), str_to_card("5B")) is False
    # Dragons and flower cannot stack
    assert can_stack_on(DRAGON_RED, str_to_card("5B")) is False
    assert can_stack_on(str_to_card("4R"), DRAGON_RED) is False
    assert can_stack_on(FLOWER, str_to_card("2B")) is False


def test_auto_moves_rules() -> None:
    # Flower, 1s, and 2s auto-move immediately; 3s only auto-move when all foundations >= 2
    state = ShenzhenState(
        tableau=(
            (str_to_card("3B"), str_to_card("2B"), str_to_card("1B")),
            (str_to_card("1G"),),
            (FLOWER,),
            (),
            (),
            (),
            (),
            (),
        )
    )
    after, auto_count = state.apply_auto_moves()
    assert after.flower_done is True
    assert after.foundations == (2, 1, 0)  # 1B, 2B, 1G moved; 3B stayed because R=0 < 2
    assert after.tableau[0] == (str_to_card("3B"),)
    assert after.foundation_slots[:2] == (0, 1)
    assert auto_count == 4


def test_dragon_collapse_uses_leftmost_empty_cell() -> None:
    # Matches game behavior: 3 white dragons in tableau + 1 in cell 2 -> collapses to cell 0
    state = ShenzhenState(
        tableau=(
            (str_to_card("9B"), DRAGON_WHITE),
            (DRAGON_WHITE,),
            (DRAGON_WHITE,),
            (),
            (),
            (),
            (),
            (),
        ),
        cells=(CELL_EMPTY, CELL_EMPTY, DRAGON_WHITE),
    )
    assert state.can_collapse_dragon(2) is True
    after, _ = state.apply_move(Move(kind="dragon", src=2))
    assert after.cells == (CELL_LOCKED_BASE + 2, CELL_EMPTY, CELL_EMPTY)
    assert after.tableau[0] == (str_to_card("9B"),)
    assert after.tableau[1] == ()
    assert after.tableau[2] == ()


def test_solver_solves_full_deal_and_replays_to_win() -> None:
    initial = _state_from_labels(FULL_DEAL_LABELS)
    assert initial.validate_full_deck() is True

    result = solve_shenzhen(initial, max_states=50_000)
    assert result.solved is True
    assert len(result.moves) > 0

    cur, _ = initial.apply_auto_moves()
    for move in result.moves:
        assert move in cur.generate_moves()
        cur, _ = cur.apply_move(move)
    assert cur.is_won() is True


def test_solver_solves_deterministic_random_deals() -> None:
    rng = random.Random(12345)
    deck = list(FULL_DECK_COUNTS.elements())

    solved_count = 0
    for _ in range(10):
        rng.shuffle(deck)
        cols = tuple(tuple(deck[c * 5 : (c + 1) * 5]) for c in range(8))
        state = ShenzhenState(tableau=cols)
        assert state.validate_full_deck() is True
        res = solve_shenzhen(state, max_states=60_000)
        if res.solved:
            solved_count += 1
            cur, _ = state.apply_auto_moves()
            for move in res.moves:
                cur, _ = cur.apply_move(move)
            assert cur.is_won() is True

    assert solved_count >= 9


def test_solver_respects_stop_event() -> None:
    initial = _state_from_labels(FULL_DEAL_LABELS)
    stop_event = threading.Event()
    stop_event.set()
    res = solve_shenzhen(initial, stop_event=stop_event)
    assert res.interrupted is True
    assert res.solved is False


def test_board_layout_retina_coordinate_mapping() -> None:
    # Simulated Retina 2x capture of a window at (100, 50) sized 1024x665 logical (2048x1330 px)
    layout = BoardLayout(
        screen_bounds=WindowBounds(x=100.0, y=50.0, width=1024.0, height=665.0),
        image_width=2048,
        image_height=1330,
        board_left=400,
        board_top=200,
        board_right=1677,
        board_bottom=1002,
    )
    # Top-left of board (0, 0) in canonical space -> pixel (400, 200) -> logical (100+200, 50+100)
    assert layout.canonical_to_screen(0.0, 0.0) == (300.0, 150.0)
    # Bottom-right of board (CANON_W, CANON_H) -> pixel (1677, 1002) -> logical (100+838.5, 50+501)
    assert layout.canonical_to_screen(float(CANON_W), float(CANON_H)) == (938.5, 551.0)


def test_detect_green_board_rejects_blank_image() -> None:
    blank = Image.new("RGB", (800, 600), color=(30, 30, 30))
    assert detect_green_board(blank) is None


def test_vision_reads_reference_screenshots_if_present() -> None:
    screenshots_dir = Path("screenshots/shenzhen")
    full_path = screenshots_dir / "full.png"
    if not full_path.exists():
        return

    vision = ShenzhenVision()
    img = Image.open(full_path)
    obs = vision.read_board(img)
    assert obs is not None
    assert obs.is_valid_deck is True
    assert obs.state == _state_from_labels(FULL_DEAL_LABELS)

    # Also verify resized (0.6x) screenshot reads the exact same 40-card state
    scaled = img.resize((int(img.width * 0.6), int(img.height * 0.6)), Image.Resampling.BILINEAR)
    scaled_obs = vision.read_board(scaled)
    assert scaled_obs is not None
    assert scaled_obs.is_valid_deck is True
    assert scaled_obs.state == _state_from_labels(FULL_DEAL_LABELS)


def test_live_solver_executes_moves_with_mocked_controller() -> None:
    screenshots_dir = Path("screenshots/shenzhen")
    full_path = screenshots_dir / "full.png"
    empty_path = screenshots_dir / "Screenshot 2026-12-02 at 13.17.52.png"
    if not (full_path.exists() and empty_path.exists()):
        return

    full_img = Image.open(full_path).convert("RGB")
    empty_img = Image.open(empty_path).convert("RGB")
    actions: list[tuple[str, Any]] = []
    call_count = [0]

    class FakeController(SolverController):
        def capture_screen(
            self,
            bounds: WindowBounds | None = None,
        ) -> tuple[Image.Image, WindowBounds]:
            call_count[0] += 1
            # First call returns full deal; subsequent call (post-moves win check) returns empty
            img = full_img if call_count[0] == 1 else empty_img
            return img, WindowBounds(x=0.0, y=0.0, width=float(img.width), height=float(img.height))

        def send_click_to_pid(self, x: float, y: float, pid: int | None = None) -> None:
            actions.append(("click", (round(x, 1), round(y, 1))))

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
            actions.append(
                ("drag", (round(start_x, 1), round(start_y, 1), round(end_x, 1), round(end_y, 1)))
            )
            return True

    controller = FakeController(
        window_inspector=lambda _p: WindowSnapshot(
            game_pid=9999,
            game_is_focused=True,
            frontmost_app="SHENZHEN I/O",
            window_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
        )
    )
    solver = ShenzhenSolitaireSolver(
        drag_duration=0.0,
        drag_steps=1,
        poll_interval_seconds=0.0,
        deal_wait_seconds=0.0,
        verify_moves=False,
    )
    summary = controller.run_session(solver=solver, target_runs=1, enforce_window_focus=True)
    assert summary.completed_runs == 1
    assert summary.interrupted is False
    # Verify both drags and 3 dragon clicks were emitted
    clicks = [a for a in actions if a[0] == "click"]
    drags = [a for a in actions if a[0] == "drag"]
    assert len(clicks) == 3
    assert len(drags) >= 15


def test_states_visually_equal_ignores_locked_dragon_order() -> None:
    s1 = ShenzhenState(
        tableau=((), (), (), (), (), (), (), ()),
        cells=(CELL_LOCKED_BASE + 2, CELL_LOCKED_BASE + 0, CELL_EMPTY),
        foundations=(5, 5, 9),
        foundation_slots=(2, 0, 1),
        flower_done=True,
    )
    s2 = ShenzhenState(
        tableau=((), (), (), (), (), (), (), ()),
        cells=(CELL_LOCKED_BASE + 0, CELL_LOCKED_BASE + 2, CELL_EMPTY),
        foundations=(5, 5, 9),
        foundation_slots=(0, 1, 2),
        flower_done=True,
    )
    assert _states_visually_equal(s1, s2) is True


def test_closed_loop_retries_unchanged_move_then_completes() -> None:
    initial = _state_from_labels(FULL_DEAL_LABELS)
    solution = solve_shenzhen(initial, max_states=50_000)
    assert solution.solved is True

    layout = BoardLayout(
        screen_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
        image_width=2048,
        image_height=1330,
        board_left=421,
        board_top=233,
        board_right=1698,
        board_bottom=1035,
    )

    sim_state, _ = initial.apply_auto_moves()
    move_idx = [0]
    first_move_dropped = [False]
    slow_retries: list[float] = []

    class SimulatedSolver(ShenzhenSolitaireSolver):
        def _observe_board(self, _controller: SolverController) -> BoardObservation:
            is_empty = sim_state.is_won()
            return BoardObservation(
                layout=layout,
                state=sim_state,
                is_valid_deck=not is_empty,
                is_empty_board=is_empty,
                worst_match_distance=0.03,
            )

    class SimulatedController(SolverController):
        def _advance(self, *, duration: float) -> None:
            nonlocal sim_state
            # Drop the very first move once to exercise the slow-retry closed-loop path!
            if move_idx[0] == 0 and not first_move_dropped[0]:
                first_move_dropped[0] = True
                return
            if duration > 0.2:
                slow_retries.append(duration)
            if move_idx[0] < len(solution.moves):
                sim_state, _ = sim_state.apply_move(solution.moves[move_idx[0]])
                move_idx[0] += 1

        def send_click_to_pid(self, x: float, y: float, pid: int | None = None) -> None:
            self._advance(duration=0.0)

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
            self._advance(duration=duration)
            return True

    controller = SimulatedController(
        window_inspector=lambda _p: WindowSnapshot(
            game_pid=9999,
            game_is_focused=True,
            frontmost_app="SHENZHEN I/O",
            window_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
        )
    )
    solver = SimulatedSolver(
        drag_duration=0.0,
        drag_steps=1,
        retry_drag_duration=0.28,
        retry_drag_steps=2,
        retry_settle_seconds=0.0,
        poll_interval_seconds=0.0,
        deal_wait_seconds=0.0,
        verify_moves=True,
    )
    summary = controller.run_session(solver=solver, target_runs=1, enforce_window_focus=True)
    assert summary.completed_runs == 1
    assert summary.interrupted is False
    assert first_move_dropped[0] is True
    assert len(slow_retries) == 1
    assert sim_state.is_won() is True
