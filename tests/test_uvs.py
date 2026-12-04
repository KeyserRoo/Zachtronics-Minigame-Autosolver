"""Unit and screenshot-based vision tests for U.V.S. Nirmana — Eternal Solitaire."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from controller import WindowBounds, WindowSnapshot
from solvers.uvs.game import EternalState, apply_move
from solvers.uvs.search import solve_eternal
from solvers.uvs.solver import EternalSolitaireSolver
from solvers.uvs.templates import DigitMatcher
from solvers.uvs.vision import (
    EternalBoardLayout,
    EternalObservation,
    EternalVision,
    detect_board_layout,
)

SCREENSHOT_DIR = Path(__file__).resolve().parent.parent / "screenshots" / "uvs"

_SCREENSHOT_TRUTHS: dict[str, tuple[tuple[int, ...], bool, tuple[int, ...]]] = {
    "starting-game.png": ((1, 6, 3, 8, 3, 1, 5, 3, 4, 2, 8, 6), False, ()),
    "hover-over.png": ((1, 6, 3, 8, 3, 1, 5, 3, 4, 2, 8, 6), False, ()),
    "after-pickup.png": ((1, 6, 3, 8, 3, 1, 5, 3, 4, 2, 0, 6), False, (11,)),
    "gather-points.png": ((5, 4, 5, 2, 5, 0, 9, 7, 8, 1, 2, 2), False, (10,)),
    "1st turn.png": ((3, 3, 2, 4, 1, 6, 1, 8, 0, 8, 7, 7), False, ()),
    "after 1st move.png": ((3, 3, 2, 4, 1, 6, 0, 9, 0, 8, 7, 7), True, ()),
    "try-restart.png": ((0, 0, 0, 0, 0, 0, 8, 0, 12, 9, 1, 1), True, (9,)),
    "finished game.png": ((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), False, ()),
}


def test_apply_move_matches_first_turn_peril_transition() -> None:
    """Sowing 1 seed from pit 6 into pit 7 (8 -> 9) scores 0 and activates peril."""
    s0 = EternalState(counts=(3, 3, 2, 4, 1, 6, 1, 8, 0, 8, 7, 7), in_peril=False)
    out = apply_move(s0, 6)
    assert out is not None
    assert out.sow_pits == (7,)
    assert out.capture_pits == ()
    assert out.points == 0
    assert out.lost is False
    assert out.next_state == EternalState(
        counts=(3, 3, 2, 4, 1, 6, 0, 9, 0, 8, 7, 7),
        in_peril=True,
    )


def test_apply_move_wrap_around_deposits_into_origin_pit() -> None:
    """When sowing >= 12 seeds, wrapping around deposits 1 seed back into the starting pit."""
    s0 = EternalState(counts=(14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), in_peril=False)
    out = apply_move(s0, 0)
    assert out is not None
    # Deposits 1 into pits 1..11, 1 into pit 0, and 1 more into pits 1 and 2 -> pit 2 ends with 2!
    assert len(out.sow_pits) == 14
    assert out.sow_pits[11] == 0  # 12th deposit lands back in origin pit 0
    assert out.sow_pits[-1] == 2
    # Pit 2 has 2 (+2), then CCW pit 1 has 2 (+4), then pit 0 has 1 (stops).
    assert out.capture_pits == (2, 1)
    assert out.points == 2 + 4
    assert out.next_state.counts[0] == 1
    assert out.next_state.counts[1] == 0
    assert out.next_state.counts[2] == 0
    assert out.next_state.in_peril is False


def test_apply_move_capture_chain_and_peril_loss() -> None:
    """Verify +2/+3 initial capture + squared CCW chain (+4/+9) and peril loss."""
    # Pit 10 has 2 -> lands on pit 0 (2 -> 3), CCW pit 11 has 3 (+9), pit 10 is 0 (stops).
    s_chain = EternalState(counts=(2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2), in_peril=True)
    out = apply_move(s_chain, 10)
    assert out is not None
    # Pit 10 -> 0; pit 11 -> 3; pit 0 -> 3 -> capture pit 0 (+3), CCW pit 11 (+9).
    assert out.capture_pits == (0, 11)
    assert out.points == 3 + 9
    assert out.lost is False
    assert out.next_state.in_peril is False
    assert out.next_state.is_won()

    # Failing to score while already in peril loses immediately.
    s_peril = EternalState(counts=(1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), in_peril=True)
    lost_out = apply_move(s_peril, 0)
    assert lost_out is not None
    assert lost_out.points == 0
    assert lost_out.lost is True


def test_solve_eternal_high_score_beam_search() -> None:
    """Beam search finds valid 100+ point winning sequences on all three reference deals."""
    boards = (
        EternalState((1, 6, 3, 8, 3, 1, 5, 3, 4, 2, 8, 6)),
        EternalState((3, 3, 2, 4, 1, 6, 1, 8, 0, 8, 7, 7)),
        EternalState((5, 4, 5, 2, 5, 0, 9, 7, 8, 1, 2, 2)),
    )
    for initial in boards:
        res = solve_eternal(initial, time_budget_seconds=1.2)
        assert res.solved is True
        assert len(res.moves) > 0
        assert res.expected_score >= 100

        cur = initial
        score = 0
        for pit in res.moves:
            out = apply_move(cur, pit)
            assert out is not None and not out.lost
            score += out.points
            cur = out.next_state
        assert cur.is_won()
        assert score == res.expected_score


def test_solve_eternal_respects_stop_event() -> None:
    stop = threading.Event()
    stop.set()
    res = solve_eternal(
        EternalState((1, 6, 3, 8, 3, 1, 5, 3, 4, 2, 8, 6)),
        stop_event=stop,
    )
    assert res.interrupted is True
    assert res.solved is False


def test_solve_eternal_unsolvable_single_seed() -> None:
    res = solve_eternal(EternalState((1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
    assert res.solved is False


def test_digit_matcher_self_consistency_all_ten_digits() -> None:
    """Every canonical 0..9 template classifies back to itself cleanly."""
    matcher = DigitMatcher()
    for d in range(10):
        mask = matcher._templates[d] > 0.5
        if d == 1:
            # Digit '1' has natural aspect ratio ~0.49 (8x16).
            mask = (
                np.array(
                    Image.fromarray(mask.astype(np.uint8) * 255).resize(
                        (8, 16), Image.Resampling.NEAREST
                    )
                )
                > 127
            )
        pred, score = matcher.match_mask(mask, allow_zero=True)
        assert pred == d
        assert score < 0.10


def test_multi_digit_read_synthetic() -> None:
    """Verify two-digit pit numbers (e.g. 10, 14, 23) split and decode accurately."""
    matcher = DigitMatcher()
    vision = EternalVision()
    # Build a synthetic 2048x1330 image with a dark wood board and two-digit cream glyphs at pit 0.
    layout = EternalBoardLayout(
        cx=980.5, cy=671.5, r_disc=132.5, image_width=2048, image_height=1330
    )
    dx, dy = layout.digit_center_image(0)
    ix, iy = int(round(dx)), int(round(dy))

    for val in (10, 11, 12, 14, 19, 21, 23):
        rgb = np.full((1330, 2048, 3), (68.0, 56.0, 46.0), dtype=np.float32)
        d1, d2 = val // 10, val % 10
        g1 = matcher._templates[d1] > 0.5
        g2 = matcher._templates[d2] > 0.5
        # Render side-by-side (width 10 for '1', 15 for others, 3px gap)
        w1 = 9 if d1 == 1 else 15
        w2 = 9 if d2 == 1 else 15
        p1 = (
            np.array(
                Image.fromarray(g1.astype(np.uint8) * 255).resize(
                    (w1, 18), Image.Resampling.NEAREST
                )
            )
            > 127
        )
        p2 = (
            np.array(
                Image.fromarray(g2.astype(np.uint8) * 255).resize(
                    (w2, 18), Image.Resampling.NEAREST
                )
            )
            > 127
        )
        gap = 3
        total_w = w1 + gap + w2
        x0 = ix - total_w // 2
        y0 = iy - 9
        for r in range(18):
            for c in range(w1):
                if p1[r, c]:
                    rgb[y0 + r, x0 + c] = (176.0, 157.0, 126.0)
            for c in range(w2):
                if p2[r, c]:
                    rgb[y0 + r, x0 + w1 + gap + c] = (176.0, 157.0, 126.0)
        read_val, _ = vision._read_pit_count(rgb, layout, 0)
        assert read_val == val, f"Expected {val}, got {read_val}"


@pytest.mark.skipif(not SCREENSHOT_DIR.exists(), reason="Local UVS screenshots not present")
@pytest.mark.parametrize("filename", list(_SCREENSHOT_TRUTHS.keys()))
def test_vision_reads_real_screenshots_100_percent(filename: str) -> None:
    """Verify dynamic anchor, 12/12 digit OCR, peril ring, and pit glow on real screenshots."""
    path = SCREENSHOT_DIR / filename
    if not path.exists():
        pytest.skip(f"Missing screenshot {filename}")
    expected_counts, expected_peril, expected_glow = _SCREENSHOT_TRUTHS[filename]

    img = Image.open(path).convert("RGB")
    vision = EternalVision()
    obs = vision.read_board(img)
    assert obs is not None
    assert obs.state.counts == expected_counts
    assert obs.state.in_peril is expected_peril
    assert obs.glowing_pits == expected_glow
    nx, ny = obs.layout.new_game_button_center()
    assert 1695.0 <= nx <= 1910.0
    assert 645.0 <= ny <= 682.0


@pytest.mark.skipif(not SCREENSHOT_DIR.exists(), reason="Local UVS screenshots not present")
@pytest.mark.parametrize("scale", [0.5, 0.75, 1.25])
def test_vision_scale_invariance(scale: float) -> None:
    """Verify dynamic SCORE-disc anchor + OCR across 0.5x, 0.75x, and 1.25x rescaling."""
    path = SCREENSHOT_DIR / "starting-game.png"
    if not path.exists():
        pytest.skip("Missing starting-game.png")
    base = Image.open(path).convert("RGB")
    scaled = base.resize(
        (int(round(base.width * scale)), int(round(base.height * scale))),
        Image.Resampling.BILINEAR,
    )
    layout = detect_board_layout(scaled)
    assert layout is not None
    obs = EternalVision().read_board(scaled, layout=layout)
    assert obs is not None
    assert obs.state.counts == (1, 6, 3, 8, 3, 1, 5, 3, 4, 2, 8, 6)
    assert obs.state.in_peril is False


def test_solver_executes_sow_and_capture_clicks_and_leaves_won_board(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify source -> sow -> capture click order and that NEW GAME is NOT clicked on win."""
    layout = EternalBoardLayout(
        cx=980.5, cy=671.5, r_disc=132.5, image_width=2048, image_height=1330
    )
    # 1-turn win: pit 10 (2) sows pit 11 (2->3) & pit 0 (2->3), captures pit 0 (+3) & pit 11 (+9).
    initial = EternalState(counts=(2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2), in_peril=False)
    won = EternalState(counts=(0,) * 12, in_peril=False)

    clicks: list[tuple[float, float]] = []

    class _FakeController:
        active_game_pid = 9999

        def refresh_window_snapshot(self, _patterns: tuple[str, ...]) -> WindowSnapshot:
            return WindowSnapshot(
                game_pid=9999,
                game_is_focused=True,
                frontmost_app="U.V.S. Nirmana",
                window_bounds=WindowBounds(0.0, 0.0, 2048.0, 1330.0),
            )

        def is_game_focused(self) -> bool:
            return True

        def report_status(self, _msg: str) -> None:
            pass

        def send_click_to_pid(self, x: float, y: float) -> bool:
            clicks.append((x, y))
            return True

        def capture_screen(self) -> tuple[Image.Image, WindowBounds]:
            return Image.new("RGB", (10, 10)), WindowBounds(0.0, 0.0, 2048.0, 1330.0)

    solver = EternalSolitaireSolver(
        sow_click_delay=0.0,
        capture_click_delay=0.0,
        post_turn_settle=0.0,
        poll_interval_seconds=0.0,
        deal_wait_seconds=0.0,
        verify_moves=True,
    )

    # Observed sequence: initial (x2 for settle), after pickup (pit 10 -> 0), after turn (won).
    obs_seq = iter(
        [
            EternalObservation(
                layout=layout, state=initial, glowing_pits=(), worst_match_distance=0.0
            ),
            EternalObservation(
                layout=layout, state=initial, glowing_pits=(), worst_match_distance=0.0
            ),
            EternalObservation(
                layout=layout,
                state=EternalState((2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2)),
                glowing_pits=(11,),
                worst_match_distance=0.0,
            ),
            EternalObservation(layout=layout, state=won, glowing_pits=(), worst_match_distance=0.0),
        ]
    )
    monkeypatch.setattr(solver, "_observe_board", lambda _ctrl: next(obs_seq))

    ctrl = _FakeController()
    ok = solver.solve_once(ctrl, threading.Event())  # type: ignore[arg-type]
    assert ok is True

    # Expected click sequence: source pit 10, sow pit 11, sow pit 0, capture pit 0, capture pit 11.
    # Crucially NO NEW GAME click after winning!
    expected_clicks = [
        layout.pit_click_point(10),
        layout.pit_click_point(11),
        layout.pit_click_point(0),
        layout.pit_click_point(0),
        layout.pit_click_point(11),
    ]
    assert clicks == expected_clicks
