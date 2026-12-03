"""Dynamic anchor detection, coordinate mapping, and card vision for MOLEK-SYNTEZ Solitaire."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from solvers.molek.game import (
    NUM_COLUMNS,
    RANK_NAMES,
    MolekColumn,
    MolekState,
    rank_to_str,
)
from solvers.molek.templates import (
    PATCH_HEIGHT,
    PATCH_OFFSET_X,
    PATCH_OFFSET_Y,
    PATCH_WIDTH,
    load_molek_templates,
)

if TYPE_CHECKING:
    from controller import WindowBounds

logger = logging.getLogger(__name__)

# Canonical reference coordinate system (derived from native 2048x1330 pixel-art layout)
CANON_BTN_LEFT = 494.0
CANON_BTN_TOP = 1133.0
CANON_BTN_RIGHT = 1562.0
CANON_BTN_BOTTOM = 1185.0
CANON_BTN_WIDTH = CANON_BTN_RIGHT - CANON_BTN_LEFT  # 1068.0
CANON_ANCHOR_X = (CANON_BTN_LEFT + CANON_BTN_RIGHT) * 0.5  # 1028.0
CANON_ANCHOR_Y = CANON_BTN_TOP  # 1133.0

# Virtual canonical canvas cropped around the playfield (x=[460..1600], y=[360..1210])
CROP_X0 = 460
CROP_Y0 = 360
CROP_W = 1140
CROP_H = 850

# Column geometry in native 2048x1330 coordinates
COL_XS: tuple[int, ...] = tuple(544 + i * 164 for i in range(NUM_COLUMNS))
CARD_W = 140
CARD_H = 189
COLLAPSED_BOT_REL = 177
COL_Y0 = 415
CARD_DY = 32

# Button / popup centers in native 2048x1330 coordinates
NEW_GAME_X = 1028.0
NEW_GAME_Y = 1159.0
VICTORY_BOX_X0 = 828
VICTORY_BOX_X1 = 1221
VICTORY_BOX_Y0 = 439
VICTORY_BOX_Y1 = 570
VICTORY_CENTER_X = (VICTORY_BOX_X0 + VICTORY_BOX_X1) * 0.5
VICTORY_CENTER_Y = (VICTORY_BOX_Y0 + VICTORY_BOX_Y1) * 0.5


@dataclass(frozen=True)
class MolekBoardLayout:
    """Maps native MOLEK-SYNTEZ coordinates to live logical macOS screen coordinates."""

    screen_bounds: WindowBounds
    image_width: int
    image_height: int
    anchor_px_x: float  # center X of bottom button bar in image pixels
    anchor_px_y: float  # top Y of bottom button bar in image pixels
    scale: float  # live pixels per canonical pixel (uniform in X and Y)

    def canonical_to_pixel(self, cx: float, cy: float) -> tuple[float, float]:
        px = self.anchor_px_x + (cx - CANON_ANCHOR_X) * self.scale
        py = self.anchor_px_y + (cy - CANON_ANCHOR_Y) * self.scale
        return (px, py)

    def canonical_to_screen(self, cx: float, cy: float) -> tuple[float, float]:
        px, py = self.canonical_to_pixel(cx, cy)
        sx = self.screen_bounds.x + (px / self.image_width) * self.screen_bounds.width
        sy = self.screen_bounds.y + (py / self.image_height) * self.screen_bounds.height
        return (sx, sy)

    def card_click_point(self, col: int, row: int, col_len: int) -> tuple[float, float]:
        cx = COL_XS[col] + CARD_W * 0.5
        if row < col_len - 1:
            cy = COL_Y0 + row * CARD_DY + CARD_DY * 0.5
        else:
            cy = COL_Y0 + row * CARD_DY + 55.0
        return self.canonical_to_screen(cx, cy)

    def column_dest_point(self, col: int, col_len: int) -> tuple[float, float]:
        cx = COL_XS[col] + CARD_W * 0.5
        cy = COL_Y0 + 80.0 if col_len == 0 else COL_Y0 + (col_len - 1) * CARD_DY + 70.0
        return self.canonical_to_screen(cx, cy)

    def new_game_button_center(self) -> tuple[float, float]:
        return self.canonical_to_screen(NEW_GAME_X, NEW_GAME_Y)

    def victory_banner_center(self) -> tuple[float, float]:
        return self.canonical_to_screen(VICTORY_CENTER_X, VICTORY_CENTER_Y)


@dataclass(frozen=True)
class MolekObservation:
    """Result of reading a MOLEK-SYNTEZ Solitaire screenshot."""

    layout: MolekBoardLayout
    state: MolekState
    is_valid_deck: bool
    is_victory_banner: bool
    is_won_board: bool
    worst_match_distance: float


def detect_molek_anchor(image: Image.Image) -> tuple[float, float, float] | None:
    """Detect the bottom button bar (`WIN COUNT`, `NEW GAME`, `SHOW INSTRUCTIONS`).

    Returns `(anchor_px_x, anchor_px_y, scale)` or `None` if MOLEK-SYNTEZ Solitaire is not visible.
    """
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if h < 180 or w < 300:
        return None

    # MOLEK-SYNTEZ Solitaire sits on a pure black background (check that image is mostly dark)
    if float(np.mean(gray < 25)) < 0.70:
        return None

    y_lo = int(h * 0.72)
    y_hi = int(h * 0.97)
    x_hi = int(w * 0.90)
    sub = gray[y_lo:y_hi, :x_hi] > 40

    row_counts = sub.sum(axis=1)
    ys = np.where(row_counts > int(w * 0.12))[0]
    if len(ys) < 2:
        return None

    top = y_lo + int(ys[0])
    bottom = y_lo + int(ys[-1]) + 1
    bh = bottom - top

    col_counts = sub[ys[0] : ys[-1] + 1, :].sum(axis=0)
    xs = np.where(col_counts >= max(3, int(bh * 0.12)))[0]
    if len(xs) < 100:
        return None

    left = int(xs[0])
    right = int(xs[-1]) + 1
    bw = right - left
    aspect = bw / max(1, bh)

    # Bottom 3-button bar has aspect ratio ~20.5 (1068 / 52)
    if bw < 200 or bh < 10 or not (14.0 <= aspect <= 28.0):
        logger.debug(
            "detect_molek_anchor: rejected bar (%d,%d,%d,%d) aspect=%.2f",
            left,
            top,
            right,
            bottom,
            aspect,
        )
        return None

    anchor_x = (left + right) * 0.5
    anchor_y = float(top)
    scale = bw / CANON_BTN_WIDTH
    return (anchor_x, anchor_y, scale)


class MolekVision:
    """Reads MOLEK-SYNTEZ Solitaire boards at any resolution/aspect ratio."""

    def __init__(self) -> None:
        raw = load_molek_templates()
        self._templates: tuple[tuple[int, NDArray[np.float32]], ...] = tuple(
            (idx, raw[name]) for idx, name in enumerate(RANK_NAMES)
        )

    def _classify_rank(
        self,
        canvas: NDArray[np.float32],
        card_x: int,
        card_y: int,
    ) -> tuple[int, bool, float]:
        """Classify a card at canvas `(card_x, card_y)` -> `(rank, is_cheated, distance)`."""
        h, w = canvas.shape
        x0 = card_x + PATCH_OFFSET_X
        y0 = card_y + PATCH_OFFSET_Y
        base_patch = canvas[y0 : y0 + PATCH_HEIGHT, x0 : x0 + PATCH_WIDTH]
        is_cheated = float(base_patch.mean()) > 0.50

        best_dist = float("inf")
        best_rank = 0
        for dy in (-1, 0, 1):
            py0 = y0 + dy
            py1 = py0 + PATCH_HEIGHT
            if py0 < 0 or py1 > h:
                continue
            for dx in (-1, 0, 1):
                px0 = x0 + dx
                px1 = px0 + PATCH_WIDTH
                if px0 < 0 or px1 > w:
                    continue
                patch = canvas[py0:py1, px0:px1]
                if is_cheated:
                    patch = 1.0 - patch
                for rank_idx, tmpl in self._templates:
                    diff = patch - tmpl
                    dist = float(np.sqrt(np.mean(diff * diff)))
                    if dist < best_dist:
                        best_dist = dist
                        best_rank = rank_idx
        return best_rank, is_cheated, best_dist

    @staticmethod
    def _detect_victory_banner(canvas: NDArray[np.float32]) -> bool:
        """Detect the centered white-bordered `VICTORY` overlay box.

        During gameplay, the vertical gap between columns 2 and 3 (`x=1016..1032`) is pure black;
        when `VICTORY` appears, its top/bottom borders (`y=439, 570`) and text cut across the gap.
        """
        gap_x0 = 1016 - CROP_X0
        gap_x1 = 1032 - CROP_X0
        yt = VICTORY_BOX_Y0 - CROP_Y0
        yb = VICTORY_BOX_Y1 - CROP_Y0

        top_gap = canvas[max(0, yt - 2) : yt + 4, gap_x0:gap_x1]
        bot_gap = canvas[max(0, yb - 3) : yb + 3, gap_x0:gap_x1]
        if float((top_gap.max(axis=0) > 0.50).mean()) < 0.80:
            return False
        if float((bot_gap.max(axis=0) > 0.50).mean()) < 0.80:
            return False

        # Also verify the solid horizontal top/bottom borders across the full VICTORY banner
        bx0 = VICTORY_BOX_X0 - CROP_X0 + 10
        bx1 = VICTORY_BOX_X1 - CROP_X0 - 10
        top_full = float((canvas[max(0, yt - 2) : yt + 4, bx0:bx1].max(axis=0) > 0.50).mean())
        bot_full = float((canvas[max(0, yb - 3) : yb + 3, bx0:bx1].max(axis=0) > 0.50).mean())
        return top_full > 0.85 and bot_full > 0.85

    def read_board(
        self,
        image: Image.Image,
        screen_bounds: WindowBounds | None = None,
    ) -> MolekObservation | None:
        """Detect the MOLEK-SYNTEZ Solitaire board and decode all 6 columns."""
        anchor = detect_molek_anchor(image)
        if anchor is None:
            return None

        anchor_x, anchor_y, scale = anchor
        img_w, img_h = image.size
        if screen_bounds is not None:
            bounds = screen_bounds
        else:
            from controller import WindowBounds

            bounds = WindowBounds(x=0.0, y=0.0, width=float(img_w), height=float(img_h))

        layout = MolekBoardLayout(
            screen_bounds=bounds,
            image_width=img_w,
            image_height=img_h,
            anchor_px_x=anchor_x,
            anchor_px_y=anchor_y,
            scale=scale,
        )

        # Warp/crop the canonical playfield region around columns and victory box
        px0, py0 = layout.canonical_to_pixel(float(CROP_X0), float(CROP_Y0))
        px1, py1 = layout.canonical_to_pixel(float(CROP_X0 + CROP_W), float(CROP_Y0 + CROP_H))
        gray_img = image.convert("L")
        warped = gray_img.crop((px0, py0, px1, py1)).resize(
            (CROP_W, CROP_H), Image.Resampling.BILINEAR
        )
        canvas = np.asarray(warped, dtype=np.float32) / 255.0

        is_victory = self._detect_victory_banner(canvas)
        if is_victory:
            won_state = MolekState(
                columns=(
                    MolekColumn(collapsed=True),
                    MolekColumn(collapsed=True),
                    MolekColumn(collapsed=True),
                    MolekColumn(collapsed=True),
                    MolekColumn(),
                    MolekColumn(),
                )
            )
            logger.info("read_board(molek): VICTORY banner detected (scale=%.3f)", scale)
            return MolekObservation(
                layout=layout,
                state=won_state,
                is_valid_deck=True,
                is_victory_banner=True,
                is_won_board=True,
                worst_match_distance=0.0,
            )

        y0 = COL_Y0 - CROP_Y0
        cols: list[MolekColumn] = []
        worst_dist = 0.0

        for col_idx in range(NUM_COLUMNS):
            cx = COL_XS[col_idx] - CROP_X0

            # 1. Check empty column (hollow dashed outline -> near-zero interior brightness)
            interior = canvas[y0 + 25 : y0 + 165, cx + 18 : cx + CARD_W - 18]
            if float(interior.mean()) < 0.015:
                cols.append(MolekColumn())
                continue

            # 2. Measure bottom-most bright horizontal card edge (stop well above bottom buttons)
            max_col_y = min(CROP_H - 2, int(CANON_BTN_TOP - CROP_Y0 - 40))
            col_mid = canvas[y0:max_col_y, cx + 15 : cx + CARD_W - 15]
            bright_rows = np.where((col_mid > 0.45).mean(axis=1) > 0.65)[0]
            bot_rel = int(bright_rows[-1]) if len(bright_rows) else -1

            # 3. Check collapsed stack (1-card height ~177-205, top-left corner has NO rank glyph)
            strip0 = canvas[
                y0 + PATCH_OFFSET_Y : y0 + PATCH_OFFSET_Y + PATCH_HEIGHT,
                cx + PATCH_OFFSET_X : cx + PATCH_OFFSET_X + PATCH_WIDTH,
            ]
            if bot_rel < 215 and float(strip0.mean()) < 0.11:
                cols.append(MolekColumn(collapsed=True))
                continue

            # 4. Normal or cheated active column: compute card count from bottom edge
            num_cards = max(1, int(round((bot_rel - CARD_H) / CARD_DY)) + 1)
            ranks: list[int] = []
            top_cheated = False
            for row in range(num_cards):
                cy = y0 + row * CARD_DY
                if cy + PATCH_OFFSET_Y + PATCH_HEIGHT + 1 >= CROP_H:
                    break
                rank, is_cheated, dist = self._classify_rank(canvas, cx, cy)
                worst_dist = max(worst_dist, dist)
                ranks.append(rank)
                if row == num_cards - 1:
                    top_cheated = is_cheated
            cols.append(MolekColumn(collapsed=False, top_cheated=top_cheated, cards=tuple(ranks)))

        state = MolekState(columns=tuple(cols))
        is_valid = state.validate_full_deck()
        is_won = state.is_won()

        logger.info(
            "read_board(molek): scale=%.3f valid=%s won=%s collapsed=%d worst_dist=%.4f",
            scale,
            is_valid,
            is_won,
            state.collapsed_count(),
            worst_dist,
        )
        if not is_valid:
            desc = [
                "COLLAPSED"
                if c.collapsed
                else ([rank_to_str(r) for r in c.cards] + (["*CHEAT*"] if c.top_cheated else []))
                for c in state.columns
            ]
            logger.debug("read_board(molek) invalid columns: %s", desc)

        return MolekObservation(
            layout=layout,
            state=state,
            is_valid_deck=is_valid,
            is_victory_banner=False,
            is_won_board=is_won,
            worst_match_distance=worst_dist,
        )
