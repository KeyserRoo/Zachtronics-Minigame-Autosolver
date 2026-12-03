from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PIL import Image

from controller import SolverController, WindowBounds, WindowSnapshot
from solvers.sigmar import SigmarsGardenSolver
from solvers.sigmar.game import (
    AIR,
    COORD_TO_IDX,
    COPPER,
    EARTH,
    FIRE,
    GOLD,
    IRON,
    LEAD,
    MORS,
    QUICKSILVER,
    SALT,
    SILVER,
    TIN,
    VITAE,
    WATER,
    SigmarBoard,
    can_match_types,
    is_hex_free,
)
from solvers.sigmar.search import solve_sigmar
from solvers.sigmar.vision import (
    CANON_H,
    CANON_W,
    SigmarBoardLayout,
    SigmarObservation,
    SigmarVision,
    detect_sigmar_hex_board,
    parse_marble_label,
)

# Exact 55-marble deal from screenshots/sigmar/full.png
FULL_SIGMAR_LABELS: dict[tuple[int, int], str] = {
    (3, -5): "water",
    (4, -5): "earth",
    (2, -4): "earth",
    (3, -4): "air",
    (4, -4): "vitae",
    (1, -3): "salt",
    (2, -3): "fire",
    (3, -3): "fire",
    (4, -3): "water",
    (0, -2): "salt",
    (1, -2): "silver",
    (2, -2): "earth",
    (3, -2): "fire",
    (4, -2): "air",
    (5, -2): "fire",
    (-4, -1): "salt",
    (-3, -1): "fire",
    (-2, -1): "mors",
    (-1, -1): "salt",
    (0, -1): "mors",
    (1, -1): "quicksilver",
    (3, -1): "copper",
    (4, -1): "quicksilver",
    (-4, 0): "air",
    (-3, 0): "air",
    (-2, 0): "air",
    (-1, 0): "earth",
    (0, 0): "gold",
    (1, 0): "vitae",
    (2, 0): "fire",
    (3, 0): "earth",
    (4, 0): "water",
    (-4, 1): "water",
    (-3, 1): "mors",
    (-1, 1): "quicksilver",
    (0, 1): "iron",
    (1, 1): "earth",
    (2, 1): "air",
    (3, 1): "earth",
    (4, 1): "tin",
    (-5, 2): "mors",
    (-4, 2): "vitae",
    (-3, 2): "air",
    (-2, 2): "fire",
    (-1, 2): "earth",
    (0, 2): "air",
    (-4, 3): "water",
    (-3, 3): "water",
    (-2, 3): "fire",
    (-1, 3): "water",
    (-4, 4): "lead",
    (-3, 4): "water",
    (-2, 4): "quicksilver",
    (-4, 5): "quicksilver",
    (-3, 5): "vitae",
}


def _full_board() -> SigmarBoard:
    return SigmarBoard.from_mapping(
        {coord: parse_marble_label(lbl) for coord, lbl in FULL_SIGMAR_LABELS.items()}
    )


def test_matching_rules() -> None:
    # Cardinals match same element or Salt; Salt matches Salt
    assert can_match_types(AIR, AIR, LEAD) is True
    assert can_match_types(AIR, FIRE, LEAD) is False
    assert can_match_types(SALT, WATER, LEAD) is True
    assert can_match_types(EARTH, SALT, LEAD) is True
    assert can_match_types(SALT, SALT, LEAD) is True
    # Vitae & Mors only match each other
    assert can_match_types(VITAE, MORS, LEAD) is True
    assert can_match_types(VITAE, SALT, LEAD) is False
    assert can_match_types(VITAE, VITAE, LEAD) is False
    # Quicksilver matches only the currently active lower metal
    assert can_match_types(QUICKSILVER, LEAD, LEAD) is True
    assert can_match_types(QUICKSILVER, TIN, LEAD) is False
    assert can_match_types(QUICKSILVER, TIN, TIN) is True
    assert can_match_types(QUICKSILVER, GOLD, GOLD) is False


def test_free_hex_three_consecutive_empty_neighbors() -> None:
    center = COORD_TO_IDX[(0, 0)]
    # 3 consecutive occupied neighbors -> remaining 3 are consecutive empty -> FREE
    occ_free = (
        (1 << center)
        | (1 << COORD_TO_IDX[(1, 0)])
        | (1 << COORD_TO_IDX[(1, -1)])
        | (1 << COORD_TO_IDX[(0, -1)])
    )
    assert is_hex_free(center, occ_free) is True

    # 2 opposite occupied neighbors -> max consecutive empty is 2 -> BLOCKED
    occ_blocked = (
        (1 << center)
        | (1 << COORD_TO_IDX[(1, 0)])
        | (1 << COORD_TO_IDX[(-1, 0)])
    )
    assert is_hex_free(center, occ_blocked) is False

    # Corner hex (5, -5) has 3 off-board consecutive empty neighbors -> ALWAYS FREE
    corner = COORD_TO_IDX[(5, -5)]
    all_occ = (1 << 91) - 1
    assert is_hex_free(corner, all_occ) is True


def test_solve_full_sigmar_deal_and_verify_replay() -> None:
    board = _full_board()
    assert board.validate_full_deck() is True
    assert board.validate_playable_state() is True

    res = solve_sigmar(board)
    assert res.solved is True
    assert len(res.moves) == 28  # 27 pairs + 1 solo Gold click

    cur = board
    for mv in res.moves:
        mask = cur.occupied_mask()
        assert is_hex_free(mv.first, mask)
        am = cur.active_metal(mask)
        if mv.is_gold_click:
            assert cur.cells[mv.first] == GOLD
            assert am == GOLD
        else:
            assert is_hex_free(mv.second, mask)
            assert can_match_types(cur.cells[mv.first], cur.cells[mv.second], am)
        cur = cur.apply_move(mv)
    assert cur.is_empty() is True


def test_solver_prunes_impossible_salt_parity() -> None:
    # 1 Air + 1 Fire + 0 Salt -> impossible!
    board = SigmarBoard.from_mapping({(0, 0): AIR, (5, -5): FIRE})
    assert board.validate_playable_state() is False
    res = solve_sigmar(board)
    assert res.solved is False
    assert res.states_visited == 0


def test_solver_respects_stop_event() -> None:
    board = _full_board()
    stop_event = threading.Event()
    stop_event.set()
    res = solve_sigmar(board, stop_event=stop_event)
    assert res.interrupted is True
    assert res.solved is False


def test_sigmar_layout_retina_mapping() -> None:
    layout = SigmarBoardLayout(
        screen_bounds=WindowBounds(x=50.0, y=20.0, width=1024.0, height=665.0),
        image_width=2048,
        image_height=1330,
        board_left=844,
        board_top=157,
        board_right=1901,
        board_bottom=1079,
    )
    assert layout.canonical_to_screen(0.0, 0.0) == (50.0 + 422.0, 20.0 + 78.5)
    assert layout.canonical_to_screen(float(CANON_W), float(CANON_H)) == (
        50.0 + 950.5,
        20.0 + 539.5,
    )


def test_detect_sigmar_board_rejects_blank() -> None:
    blank = Image.new("RGB", (800, 600), color=(25, 25, 25))
    assert detect_sigmar_hex_board(blank) is None


def test_vision_reads_sigmar_screenshots_and_scales_if_present() -> None:
    root = Path("screenshots/sigmar")
    full_path = root / "full.png"
    mid_path = root / "mid-game.png"
    vic_path = root / "victory.png"
    if not (full_path.exists() and mid_path.exists() and vic_path.exists()):
        return

    vision = SigmarVision()
    expected_full = _full_board()

    full_img = Image.open(full_path)
    obs = vision.read_board(full_img)
    assert obs is not None
    assert obs.is_valid_full_deck is True
    assert obs.board == expected_full

    # Verify exact 55/55 recognition across 0.5x to 2.0x dynamic resizes
    for factor in (0.5, 0.75, 1.5, 2.0):
        scaled = full_img.resize(
            (int(full_img.width * factor), int(full_img.height * factor)),
            Image.Resampling.BILINEAR,
        )
        s_obs = vision.read_board(scaled)
        assert s_obs is not None
        assert s_obs.is_valid_full_deck is True
        assert s_obs.board == expected_full

    mid_obs = vision.read_board(Image.open(mid_path))
    assert mid_obs is not None
    assert mid_obs.board.marble_count() == 39
    assert mid_obs.is_valid_playable is True
    assert solve_sigmar(mid_obs.board).solved is True

    vic_obs = vision.read_board(Image.open(vic_path))
    assert vic_obs is not None
    assert vic_obs.is_empty_board is True


@pytest.mark.parametrize("drop_click_num", [1, 2])
def test_sigmar_closed_loop_triple_retry_handles_dropped_click(drop_click_num: int) -> None:
    """Verify A->B->A retry recovers when click 1 (selected=B) or click 2 (selected=A) drops."""
    base_board = SigmarBoard.from_mapping(
        {
            (0, 0): GOLD,
            (5, -5): LEAD,
            (-5, 5): QUICKSILVER,
            (5, 0): AIR,
            (-5, 0): AIR,
            (0, 5): TIN,
            (0, -5): QUICKSILVER,
            (4, -5): IRON,
            (-4, 5): QUICKSILVER,
            (3, -5): COPPER,
            (-3, 5): QUICKSILVER,
            (2, -5): SILVER,
            (-2, 5): QUICKSILVER,
        }
    )
    assert base_board.validate_playable_state() is True

    layout = SigmarBoardLayout(
        screen_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
        image_width=2048,
        image_height=1330,
        board_left=844,
        board_top=157,
        board_right=1901,
        board_bottom=1079,
    )

    def _nearest_hex(x: float, y: float) -> int:
        best_i = 0
        best_d = float("inf")
        for i in range(91):
            hx, hy = layout.hex_center(i)
            d = (hx - x) ** 2 + (hy - y) ** 2
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    sim_board = base_board
    clicks: list[tuple[float, float]] = []
    selected: list[int] = []
    dropped = [False]

    class SimSolver(SigmarsGardenSolver):
        def _observe_board(self, _controller: SolverController) -> SigmarObservation:
            empty = sim_board.is_empty()
            return SigmarObservation(
                layout=layout,
                board=sim_board,
                is_empty_board=empty,
                is_valid_full_deck=False,
                is_valid_playable=not empty and sim_board.validate_playable_state(),
                min_confidence=0.95,
            )

    class SimController(SolverController):
        def send_click_to_pid(self, x: float, y: float, pid: int | None = None) -> None:
            nonlocal sim_board
            clicks.append((x, y))
            if len(clicks) == drop_click_num and not dropped[0]:
                dropped[0] = True
                return
            idx = _nearest_hex(x, y)
            if sim_board.cells[idx] == -1:
                return
            if sim_board.cells[idx] == GOLD and sim_board.active_metal() == GOLD:
                cells = list(sim_board.cells)
                cells[idx] = -1
                sim_board = SigmarBoard(cells=tuple(cells))
                selected.clear()
                return
            if not selected:
                selected.append(idx)
            elif selected[0] == idx:
                # Clicking an already-selected marble deselects it (matches Opus Magnum)
                selected.clear()
            else:
                first = selected.pop()
                cells = list(sim_board.cells)
                cells[first] = -1
                cells[idx] = -1
                sim_board = SigmarBoard(cells=tuple(cells))

    controller = SimController(
        window_inspector=lambda _p: WindowSnapshot(
            game_pid=5555,
            game_is_focused=True,
            frontmost_app="Opus Magnum",
            window_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
        )
    )
    solver = SimSolver(
        inter_click_seconds=0.0,
        retry_inter_click_seconds=0.0,
        poll_interval_seconds=0.0,
        deal_wait_seconds=0.0,
        verify_moves=True,
    )
    summary = controller.run_session(solver=solver, target_runs=1, enforce_window_focus=True)
    assert summary.completed_runs == 1
    assert summary.interrupted is False
    assert dropped[0] is True
    assert sim_board.is_empty() is True
