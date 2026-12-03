from __future__ import annotations

import random
import threading
from pathlib import Path

from PIL import Image

from controller import SolverController, WindowBounds, WindowSnapshot
from solvers.molek import MolekSolitaireSolver
from solvers.molek.game import (
    COMPLETED_RUN,
    FULL_DECK_COUNTS,
    MolekColumn,
    MolekMove,
    MolekState,
    str_to_rank,
)
from solvers.molek.search import solve_molek
from solvers.molek.vision import (
    CANON_ANCHOR_X,
    CANON_ANCHOR_Y,
    MolekBoardLayout,
    MolekObservation,
    MolekVision,
    detect_molek_anchor,
)

NEW_GAME_COLS: tuple[tuple[str, ...], ...] = (
    ("9", "8", "K", "8", "9", "T"),
    ("K", "8", "7", "K", "7", "10"),
    ("7", "V", "6", "9", "10", "10"),
    ("T", "D", "D", "D", "10", "6"),
    ("6", "D", "T", "V", "9", "7"),
    ("T", "V", "V", "K", "6", "8"),
)

MID_GAME_COLS: tuple[tuple[str, ...], ...] = (
    ("T", "K", "D", "V", "10", "9", "8", "7"),
    ("V", "10", "9", "8", "7", "6"),
    ("6",),
    ("COLLAPSED",),
    ("K", "T", "K", "7"),
    ("8", "6", "T", "D", "D", "V", "10", "9"),
)

END_GAME_COLS: tuple[tuple[str, ...], ...] = (
    ("COLLAPSED",),
    (),
    ("COLLAPSED",),
    ("COLLAPSED",),
    ("T", "K", "D"),
    ("V", "10", "9", "8", "7", "6"),
)


def _make_state(cols: tuple[tuple[str, ...], ...]) -> MolekState:
    out: list[MolekColumn] = []
    for col in cols:
        if col == ("COLLAPSED",):
            out.append(MolekColumn(collapsed=True))
        else:
            out.append(MolekColumn(cards=tuple(str_to_rank(r) for r in col)))
    return MolekState(columns=tuple(out))


def test_cheating_and_uncheating_rules() -> None:
    # Start with 2 columns: [K, 7] and [9]
    state = MolekState(
        columns=(
            MolekColumn(cards=(str_to_rank("K"), str_to_rank("7"))),
            MolekColumn(cards=(str_to_rank("9"),)),
            MolekColumn(cards=(str_to_rank("8"),)),
            MolekColumn(),
            MolekColumn(),
            MolekColumn(),
        )
    )
    # Cheat 7 onto 9 (invalid position -> top_cheated=True)
    cheat_mv = MolekMove(src_col=0, card_idx=1, dst_col=1, is_cheat=True)
    assert cheat_mv in state.generate_moves()
    after_cheat = state.apply_move(cheat_mv)
    assert after_cheat.columns[1].top_cheated is True
    assert after_cheat.columns[1].cards == (str_to_rank("9"), str_to_rank("7"))

    # Nothing can be stacked onto col 1 while cheated, and col 1's cheated 7 cannot cheat again
    legal_after = after_cheat.generate_moves()
    assert all(m.dst_col != 1 for m in legal_after)
    assert all(not (m.src_col == 1 and m.is_cheat) for m in legal_after)

    # Moving cheated 7 onto valid 8 (col 2) uncheats it!
    uncheat_mv = MolekMove(src_col=1, card_idx=1, dst_col=2, is_cheat=False)
    assert uncheat_mv in legal_after
    after_uncheat = after_cheat.apply_move(uncheat_mv)
    assert after_uncheat.columns[1].top_cheated is False
    assert after_uncheat.columns[2].top_cheated is False
    assert after_uncheat.columns[2].cards == (str_to_rank("8"), str_to_rank("7"))


def test_completed_stack_auto_collapses() -> None:
    state = _make_state(END_GAME_COLS)
    assert state.validate_full_deck() is True
    mv = MolekMove(src_col=5, card_idx=0, dst_col=4, is_cheat=False)
    assert mv in state.generate_moves()
    nxt = state.apply_move(mv)
    assert nxt.columns[4].collapsed is True
    assert nxt.columns[5].is_empty is True
    assert nxt.is_won() is True


def test_solver_solves_screenshot_deals_and_random_deals() -> None:
    for cols in (NEW_GAME_COLS, MID_GAME_COLS, END_GAME_COLS):
        st = _make_state(cols)
        assert st.validate_full_deck() is True
        res = solve_molek(st)
        assert res.solved is True
        cur = st.normalize()
        for mv in res.moves:
            assert mv in cur.generate_moves()
            cur = cur.apply_move(mv)
        assert cur.is_won() is True

    rng = random.Random(77)
    deck = list(FULL_DECK_COUNTS.elements())
    for _ in range(10):
        rng.shuffle(deck)
        st = MolekState(
            columns=tuple(MolekColumn(cards=tuple(deck[i * 6 : (i + 1) * 6])) for i in range(6))
        )
        res = solve_molek(st, max_states=50_000)
        assert res.solved is True
        cur = st.normalize()
        for mv in res.moves:
            cur = cur.apply_move(mv)
        assert cur.is_won() is True


def test_solver_respects_stop_event() -> None:
    st = _make_state(NEW_GAME_COLS)
    stop_event = threading.Event()
    stop_event.set()
    res = solve_molek(st, stop_event=stop_event)
    assert res.interrupted is True
    assert res.solved is False


def test_molek_layout_retina_mapping() -> None:
    layout = MolekBoardLayout(
        screen_bounds=WindowBounds(x=10.0, y=20.0, width=1024.0, height=665.0),
        image_width=2048,
        image_height=1330,
        anchor_px_x=CANON_ANCHOR_X,
        anchor_px_y=CANON_ANCHOR_Y,
        scale=1.0,
    )
    # Anchor pixel (1028, 1133) maps to (10 + 514, 20 + 566.5) on 2x Retina
    assert layout.canonical_to_screen(CANON_ANCHOR_X, CANON_ANCHOR_Y) == (524.0, 586.5)


def test_detect_molek_anchor_rejects_blank() -> None:
    blank = Image.new("RGB", (800, 600), color=(0, 0, 0))
    assert detect_molek_anchor(blank) is None


def test_vision_reads_molek_screenshots_and_scales_if_present() -> None:
    root = Path("screenshots/molek")
    ng_p = root / "new-game.png"
    mid_p = root / "game2-mid.png"
    end_p = root / "game2-end.png"
    vic_p = root / "victory.png"
    if not (ng_p.exists() and mid_p.exists() and end_p.exists() and vic_p.exists()):
        return

    vision = MolekVision()
    ng_img = Image.open(ng_p)
    ng_obs = vision.read_board(ng_img)
    assert ng_obs is not None
    assert ng_obs.is_valid_deck is True
    assert ng_obs.state == _make_state(NEW_GAME_COLS)

    # Dynamic scaling test (0.5x to 2.0x)
    for factor in (0.5, 0.75, 1.5, 2.0):
        scaled = ng_img.resize(
            (int(ng_img.width * factor), int(ng_img.height * factor)),
            Image.Resampling.BILINEAR,
        )
        s_obs = vision.read_board(scaled)
        assert s_obs is not None
        assert s_obs.is_valid_deck is True
        assert s_obs.state == _make_state(NEW_GAME_COLS)

    mid_obs = vision.read_board(Image.open(mid_p))
    assert mid_obs is not None
    assert mid_obs.is_valid_deck is True
    assert mid_obs.state == _make_state(MID_GAME_COLS)

    end_obs = vision.read_board(Image.open(end_p))
    assert end_obs is not None
    assert end_obs.is_valid_deck is True
    assert end_obs.state == _make_state(END_GAME_COLS)

    vic_obs = vision.read_board(Image.open(vic_p))
    assert vic_obs is not None
    assert vic_obs.is_victory_banner is True
    assert vic_obs.is_won_board is True


def test_molek_closed_loop_retry_and_win() -> None:
    initial = _make_state(END_GAME_COLS)
    layout = MolekBoardLayout(
        screen_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
        image_width=2048,
        image_height=1330,
        anchor_px_x=CANON_ANCHOR_X,
        anchor_px_y=CANON_ANCHOR_Y,
        scale=1.0,
    )

    sim_state = initial
    clicks: list[tuple[float, float]] = []
    dropped_once = [False]

    class SimSolver(MolekSolitaireSolver):
        def _observe_board(self, _controller: SolverController) -> MolekObservation:
            won = sim_state.is_won()
            return MolekObservation(
                layout=layout,
                state=sim_state,
                is_valid_deck=True,
                is_victory_banner=won,
                is_won_board=won,
                worst_match_distance=0.0,
            )

    class SimController(SolverController):
        def send_click_to_pid(self, x: float, y: float, pid: int | None = None) -> None:
            nonlocal sim_state
            clicks.append((x, y))
            # Drop the 2nd click once so the solver exercises its deselect+retry path!
            if len(clicks) == 2 and not dropped_once[0]:
                dropped_once[0] = True
                return
            # Retry sequence sends: deselect margin (click 3), src col 5 (click 4), dst col 4 (5)
            if len(clicks) == 5:
                mv = MolekMove(src_col=5, card_idx=0, dst_col=4, is_cheat=False)
                sim_state = sim_state.apply_move(mv)

    controller = SimController(
        window_inspector=lambda _p: WindowSnapshot(
            game_pid=8888,
            game_is_focused=True,
            frontmost_app="MOLEK-SYNTEZ",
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
    assert dropped_once[0] is True
    assert sim_state.is_won() is True
    assert COMPLETED_RUN == (8, 7, 6, 5, 4, 3, 2, 1, 0)
