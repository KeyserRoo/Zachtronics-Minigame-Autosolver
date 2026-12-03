"""Dynamic hex-board detection, coordinate mapping, and 14-marble vision for Sigmar's Garden."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from solvers.sigmar.game import (
    EMPTY,
    FULL_DECK_COUNTS,
    HEX_COORDS,
    MARBLE_FROM_NAME,
    MARBLE_NAMES,
    NUM_HEXES,
    NUM_MARBLE_TYPES,
    TOTAL_MARBLES,
    SigmarBoard,
)
from solvers.sigmar.templates import TMPL_SIZE, load_sigmar_templates

if TYPE_CHECKING:
    from controller import WindowBounds

logger = logging.getLogger(__name__)

# Canonical detected hex-board box size (aspect ~1.1464)
CANON_W = 1057
CANON_H = 922

# Exact hex grid parameters in canonical (1057 x 922) board space
HEX_CX = 528.0
HEX_CY = 462.0
HEX_DX = 89.2
HEX_DY = HEX_DX * math.sqrt(3.0) / 2.0
PATCH_R = 30

# NEW GAME button center relative to canonical hex-board box
NEW_GAME_BTN_X = 56.0
NEW_GAME_BTN_Y = 975.0

# Occupancy threshold on dish-subtracted RGB RMSE (normalized [0, 1]):
# Empty hexes <= 0.0146, occupied marbles >= 0.0184 across 0.5x-2.0x scales
OCCUPIED_RMSE_THRESHOLD = 0.0165


def _make_circle_mask() -> NDArray[np.bool_]:
    c = (TMPL_SIZE - 1) / 2.0
    yy, xx = np.ogrid[:TMPL_SIZE, :TMPL_SIZE]
    return ((xx - c) ** 2 + (yy - c) ** 2) <= (TMPL_SIZE * 0.44) ** 2


_CIRCLE_MASK: NDArray[np.bool_] = _make_circle_mask()


@dataclass(frozen=True)
class SigmarBoardLayout:
    """Maps canonical Sigmar's Garden hex-board coords (1057x922) to logical screen coords."""

    screen_bounds: WindowBounds
    image_width: int
    image_height: int
    board_left: int
    board_top: int
    board_right: int
    board_bottom: int

    @property
    def board_width(self) -> int:
        return self.board_right - self.board_left

    @property
    def board_height(self) -> int:
        return self.board_bottom - self.board_top

    def canonical_to_screen(self, cx: float, cy: float) -> tuple[float, float]:
        u = cx / CANON_W
        v = cy / CANON_H
        px = self.board_left + u * self.board_width
        py = self.board_top + v * self.board_height
        sx = self.screen_bounds.x + (px / self.image_width) * self.screen_bounds.width
        sy = self.screen_bounds.y + (py / self.image_height) * self.screen_bounds.height
        return (sx, sy)

    def hex_center(self, hex_idx: int) -> tuple[float, float]:
        q, r = HEX_COORDS[hex_idx]
        cx = HEX_CX + (q + 0.5 * r) * HEX_DX
        cy = HEX_CY + r * HEX_DY
        return self.canonical_to_screen(cx, cy)

    def new_game_button_center(self) -> tuple[float, float]:
        return self.canonical_to_screen(NEW_GAME_BTN_X, NEW_GAME_BTN_Y)


@dataclass(frozen=True)
class SigmarObservation:
    """Result of reading a Sigmar's Garden board screenshot."""

    layout: SigmarBoardLayout
    board: SigmarBoard
    is_empty_board: bool
    is_valid_full_deck: bool
    is_valid_playable: bool
    min_confidence: float


def detect_sigmar_hex_board(image: Image.Image) -> tuple[int, int, int, int] | None:
    """Detect the warm beige hexagonal playing board in an Opus Magnum screenshot.

    Returns `(left, top, right, bottom)` in image pixels, or `None` if not visible.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    h, w, _ = rgb.shape
    if h < 150 or w < 200:
        return None

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    beige = (
        (r >= 135)
        & (g >= 125)
        & (b >= 95)
        & (r - b >= 14)
        & (r - b <= 58)
        & (np.abs(r - g) <= 22)
    )

    # Hex board lives in the right portion of the Sigmar's Garden overlay, above the bottom bar
    x_start = int(w * 0.39)
    y_end = int(h * 0.83)
    sub = beige[:y_end, x_start:]

    row_counts = sub.sum(axis=1)
    ys = np.where(row_counts >= int(w * 0.12))[0]
    if len(ys) < 80:
        logger.debug(
            "detect_sigmar_hex_board: insufficient beige rows in %dx%d (max_row=%d)",
            w,
            h,
            int(row_counts.max()) if len(row_counts) else 0,
        )
        return None

    top, bottom = int(ys[0]), int(ys[-1]) + 1
    sub_tb = sub[top:bottom, :]
    col_counts = sub_tb.sum(axis=0)
    xs = np.where(col_counts >= max(6, int((bottom - top) * 0.015)))[0]
    if len(xs) < 80:
        return None

    left = x_start + int(xs[0])
    right = x_start + int(xs[-1]) + 1
    bw = right - left
    bh = bottom - top
    aspect = bw / max(1, bh)

    # True hex board aspect ratio is ~1.146; reject non-board shapes
    if bw < 200 or bh < 180 or not (1.00 <= aspect <= 1.32):
        logger.debug(
            "detect_sigmar_hex_board: rejected candidate box=(%d,%d,%d,%d) aspect=%.3f",
            left,
            top,
            right,
            bottom,
            aspect,
        )
        return None

    return (left, top, right, bottom)


def _ncc_feature(patch: NDArray[np.float32], empty_zm: NDArray[np.float32]) -> NDArray[np.float32]:
    """Zero-mean dish-subtracted unit-norm RGB feature inside the circular marble mask."""
    pm = patch - patch[_CIRCLE_MASK].mean(axis=0) - empty_zm
    v = pm[_CIRCLE_MASK].reshape(-1).astype(np.float32)
    v = v - float(v.mean())
    norm = float(np.linalg.norm(v))
    out: NDArray[np.float32] = (v / max(norm, 1e-6)).astype(np.float32)
    return out


def _assign_exact_55_deck(
    occ_indices: list[int],
    score_matrix: NDArray[np.float32],
) -> dict[int, int]:
    """Globally maximize total NCC similarity assigning 55 occupied hexes to the exact 55 deck."""
    # Build the 55 target slots (one per marble instance in FULL_DECK_COUNTS)
    slots: list[int] = []
    for mtype in range(NUM_MARBLE_TYPES):
        slots.extend([mtype] * FULL_DECK_COUNTS[mtype])
    n = len(slots)
    assert len(occ_indices) == n == TOTAL_MARBLES

    # Standard O(n^3) Hungarian algorithm (Kuhn-Munkres) for maximizing similarity (n=55 -> <2ms)
    cost = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for j, mtype in enumerate(slots):
            cost[i, j] = -float(score_matrix[i, mtype])

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, float("inf"), dtype=np.float64)
        used = np.zeros(n + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - float(u[i0]) - float(v[j])
                    if cur < float(minv[j]):
                        minv[j] = cur
                        way[j] = j0
                    if float(minv[j]) < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: dict[int, int] = {}
    for j in range(1, n + 1):
        row_idx = int(p[j]) - 1
        assignment[occ_indices[row_idx]] = slots[j - 1]
    return assignment


class SigmarVision:
    """Reads Sigmar's Garden boards from any resolution/aspect-ratio screenshot."""

    def __init__(self) -> None:
        empty_zm, lit_raw, faded_raw = load_sigmar_templates()
        self._empty_zm: NDArray[np.float32] = empty_zm
        self._lit_vecs: list[NDArray[np.float32]] = [
            _ncc_feature(lit_raw[name], empty_zm) for name in MARBLE_NAMES
        ]
        self._faded_vecs: list[NDArray[np.float32]] = [
            _ncc_feature(faded_raw[name], empty_zm) for name in MARBLE_NAMES
        ]
        self._lit_mat: NDArray[np.float32] = np.stack(self._lit_vecs, axis=0)  # (14, D)
        self._faded_mat: NDArray[np.float32] = np.stack(self._faded_vecs, axis=0)  # (14, D)

    def _extract_patch(
        self,
        board_img: Image.Image,
        cx: float,
        cy: float,
    ) -> NDArray[np.float32]:
        ix = int(round(cx))
        iy = int(round(cy))
        crop = board_img.crop((ix - PATCH_R, iy - PATCH_R, ix + PATCH_R, iy + PATCH_R))
        small = crop.resize((TMPL_SIZE, TMPL_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(small, dtype=np.float32) / 255.0

    def _is_occupied(self, patch: NDArray[np.float32]) -> bool:
        p_zm = patch - patch[_CIRCLE_MASK].mean(axis=0)
        diff = p_zm[_CIRCLE_MASK] - self._empty_zm[_CIRCLE_MASK]
        rmse = float(np.sqrt(np.mean(diff * diff)))
        return rmse >= OCCUPIED_RMSE_THRESHOLD

    def _score_marble(self, patch: NDArray[np.float32]) -> NDArray[np.float32]:
        feat = _ncc_feature(patch, self._empty_zm)
        s_lit = self._lit_mat @ feat
        s_fad = self._faded_mat @ feat
        best: NDArray[np.float32] = np.maximum(s_lit, s_fad).astype(np.float32)
        return best

    def read_board(
        self,
        image: Image.Image,
        screen_bounds: WindowBounds | None = None,
    ) -> SigmarObservation | None:
        """Detect the hex board in `image` and decode all 91 hexes."""
        box = detect_sigmar_hex_board(image)
        if box is None:
            return None

        img_w, img_h = image.size
        if screen_bounds is not None:
            bounds = screen_bounds
        else:
            from controller import WindowBounds

            bounds = WindowBounds(x=0.0, y=0.0, width=float(img_w), height=float(img_h))

        layout = SigmarBoardLayout(
            screen_bounds=bounds,
            image_width=img_w,
            image_height=img_h,
            board_left=box[0],
            board_top=box[1],
            board_right=box[2],
            board_bottom=box[3],
        )

        board_img = image.convert("RGB").crop(box).resize(
            (CANON_W, CANON_H), Image.Resampling.BILINEAR
        )

        cells = [EMPTY] * NUM_HEXES
        occ_indices: list[int] = []
        occ_scores: list[NDArray[np.float32]] = []
        min_conf = 1.0

        for idx, (q, r) in enumerate(HEX_COORDS):
            cx = HEX_CX + (q + 0.5 * r) * HEX_DX
            cy = HEX_CY + r * HEX_DY
            patch = self._extract_patch(board_img, cx, cy)
            if not self._is_occupied(patch):
                continue

            # Small +-1px refinement picks the crispest match under arbitrary screen scaling
            best_scores = self._score_marble(patch)
            best_peak = float(best_scores.max())
            if best_peak < 0.90:
                for dy in (-1.0, 0.0, 1.0):
                    for dx in (-1.0, 0.0, 1.0):
                        if dx == 0.0 and dy == 0.0:
                            continue
                        sc = self._score_marble(self._extract_patch(board_img, cx + dx, cy + dy))
                        pk = float(sc.max())
                        if pk > best_peak:
                            best_peak = pk
                            best_scores = sc

            best_type = int(np.argmax(best_scores))
            cells[idx] = best_type
            occ_indices.append(idx)
            occ_scores.append(best_scores)
            min_conf = min(min_conf, best_peak)

        board = SigmarBoard(cells=tuple(cells))
        is_empty = len(occ_indices) == 0

        # If exactly 55 marbles are present (fresh deal) and raw argmax missed 1-2 marbles,
        # use global optimal assignment to enforce exact 55-marble deck counts.
        if len(occ_indices) == TOTAL_MARBLES and not board.validate_full_deck():
            score_mat = np.stack(occ_scores, axis=0)
            assigned = _assign_exact_55_deck(occ_indices, score_mat)
            refined = [EMPTY] * NUM_HEXES
            for hex_idx, mtype in assigned.items():
                refined[hex_idx] = mtype
            board = SigmarBoard(cells=tuple(refined))
            logger.info("Applied global 55-marble exact-deck assignment refinement")

        is_full = board.validate_full_deck()
        is_playable = board.validate_playable_state()
        logger.info(
            "read_board(sigmar): box=%s img=%dx%d marbles=%d full=%s playable=%s min_conf=%.3f",
            box,
            img_w,
            img_h,
            len(occ_indices),
            is_full,
            is_playable,
            min_conf if occ_indices else 1.0,
        )

        return SigmarObservation(
            layout=layout,
            board=board,
            is_empty_board=is_empty,
            is_valid_full_deck=is_full,
            is_valid_playable=is_playable,
            min_confidence=min_conf if occ_indices else 1.0,
        )


def parse_marble_label(name: str) -> int:
    return MARBLE_FROM_NAME[name.strip().lower()]
