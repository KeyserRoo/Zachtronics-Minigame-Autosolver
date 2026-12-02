"""Dynamic board detection, coordinate mapping, and card recognition for Shenzhen Solitaire."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from solvers.shenzhen.game import (
    CELL_EMPTY,
    CELL_LOCKED_BASE,
    DRAGON_GREEN,
    DRAGON_RED,
    DRAGON_WHITE,
    DRAGONS,
    FLOWER,
    NUM_CELLS,
    NUM_COLUMNS,
    NUM_FOUNDATIONS,
    SUIT_BLACK,
    SUIT_GREEN,
    SUIT_RED,
    ShenzhenState,
    card_to_str,
    make_number_card,
)
from solvers.shenzhen.templates import (
    PATCH_HEIGHT,
    PATCH_OFFSET_X,
    PATCH_OFFSET_Y,
    PATCH_WIDTH,
    load_glyph_templates,
)

if TYPE_CHECKING:
    from controller import WindowBounds

logger = logging.getLogger(__name__)

# Canonical green-felt board dimensions (derived from native board geometry, aspect ~1.5923)
CANON_W = 1277
CANON_H = 802

# Card slot coordinates in canonical (1277 x 802) board space
COL_XS: tuple[int, ...] = tuple(47 + i * 152 for i in range(NUM_COLUMNS))
CARD_W = 119
CARD_H = 229
TAB_Y0 = 282
CARD_DY = 31

TOP_Y0 = 18
TOP_CARD_H = 221
FLOWER_X = 615

# Button centers in canonical (1277 x 802) board space
DRAGON_BTN_X = 531.5
DRAGON_BTN_YS: tuple[float, float, float] = (49.5, 132.5, 215.5)
NEW_GAME_BTN_X = 1157.5
NEW_GAME_BTN_Y = 828.0


@dataclass(frozen=True)
class BoardLayout:
    """Maps canonical board coordinates (1277x802) to live logical macOS screen coordinates."""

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
        """Convert a canonical (1277x802) board point to logical Quartz screen coordinates."""
        u = cx / CANON_W
        v = cy / CANON_H
        px = self.board_left + u * self.board_width
        py = self.board_top + v * self.board_height
        sx = self.screen_bounds.x + (px / self.image_width) * self.screen_bounds.width
        sy = self.screen_bounds.y + (py / self.image_height) * self.screen_bounds.height
        return (sx, sy)

    def tableau_pickup_point(self, col: int, row: int, col_len: int) -> tuple[float, float]:
        cx = COL_XS[col] + CARD_W * 0.5
        if row < col_len - 1:
            cy = TAB_Y0 + row * CARD_DY + CARD_DY * 0.5
        else:
            cy = TAB_Y0 + row * CARD_DY + 60.0
        return self.canonical_to_screen(cx, cy)

    def tableau_drop_point(self, col: int, col_len: int) -> tuple[float, float]:
        cx = COL_XS[col] + CARD_W * 0.5
        cy = TAB_Y0 + 80.0 if col_len == 0 else TAB_Y0 + (col_len - 1) * CARD_DY + 80.0
        return self.canonical_to_screen(cx, cy)

    def cell_center(self, cell_idx: int) -> tuple[float, float]:
        cx = COL_XS[cell_idx] + CARD_W * 0.5
        cy = TOP_Y0 + TOP_CARD_H * 0.5
        return self.canonical_to_screen(cx, cy)

    def foundation_center(self, slot_idx: int) -> tuple[float, float]:
        cx = COL_XS[5 + slot_idx] + CARD_W * 0.5
        cy = TOP_Y0 + TOP_CARD_H * 0.5
        return self.canonical_to_screen(cx, cy)

    def dragon_button_center(self, dragon_idx: int) -> tuple[float, float]:
        return self.canonical_to_screen(DRAGON_BTN_X, DRAGON_BTN_YS[dragon_idx])

    def new_game_button_center(self) -> tuple[float, float]:
        return self.canonical_to_screen(NEW_GAME_BTN_X, NEW_GAME_BTN_Y)


@dataclass(frozen=True)
class BoardObservation:
    """Result of reading a Shenzhen Solitaire board screenshot."""

    layout: BoardLayout
    state: ShenzhenState
    is_valid_deck: bool
    is_empty_board: bool
    worst_match_distance: float


def detect_green_board(image: Image.Image) -> tuple[int, int, int, int] | None:
    """Detect the dark-green felt Shenzhen Solitaire board rectangle in `image`.

    Returns `(left, top, right, bottom)` in pixel coordinates, or `None` if not visible.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Shenzhen Solitaire felt is a distinct dark emerald green
    green_mask = (g > r + 18) & (g > b + 8) & (g >= 35) & (g <= 125) & (r <= 60)

    h, w = green_mask.shape
    if h < 100 or w < 150:
        return None

    row_counts = green_mask.sum(axis=1)
    col_counts = green_mask.sum(axis=0)

    row_thresh = max(20, int(w * 0.10))
    col_thresh = max(20, int(h * 0.10))

    ys = np.where(row_counts >= row_thresh)[0]
    xs = np.where(col_counts >= col_thresh)[0]
    if len(ys) < 50 or len(xs) < 80:
        logger.debug(
            "detect_green_board: insufficient green pixels in %dx%d "
            "(green_px=%d, max_row=%d, max_col=%d)",
            w,
            h,
            int(green_mask.sum()),
            int(row_counts.max()) if h else 0,
            int(col_counts.max()) if w else 0,
        )
        return None

    top, bottom = int(ys[0]), int(ys[-1])
    left, right = int(xs[0]), int(xs[-1])

    sub = green_mask[top : bottom + 1, left : right + 1]
    sh, sw = sub.shape
    sub_row_ok = np.where(sub.sum(axis=1) >= sw * 0.15)[0]
    sub_col_ok = np.where(sub.sum(axis=0) >= sh * 0.15)[0]
    if len(sub_row_ok) < 50 or len(sub_col_ok) < 80:
        return None

    top2 = top + int(sub_row_ok[0])
    bottom2 = top + int(sub_row_ok[-1]) + 1
    left2 = left + int(sub_col_ok[0])
    right2 = left + int(sub_col_ok[-1]) + 1

    bw = right2 - left2
    bh = bottom2 - top2
    aspect = bw / max(1, bh)
    # True green-felt board aspect ratio is ~1.592; reject wildly unrelated green patches
    if bw < 200 or bh < 120 or not (1.35 <= aspect <= 1.85):
        logger.debug(
            "detect_green_board: rejected candidate box=(%d,%d,%d,%d) size=%dx%d aspect=%.3f",
            left2,
            top2,
            right2,
            bottom2,
            bw,
            bh,
            aspect,
        )
        return None

    return (left2, top2, right2, bottom2)


class ShenzhenVision:
    """Reads Shenzhen Solitaire board state from any resolution/aspect-ratio screenshot."""

    def __init__(self) -> None:
        self._templates: dict[str, NDArray[np.float32]] = load_glyph_templates()

    def _classify_corner(
        self,
        board_rgb: NDArray[np.float32],
        card_x: int,
        card_y: int,
    ) -> tuple[int, float]:
        """Classify a card from its top-left corner at canonical `(card_x, card_y)`.

        Returns `(card_id, match_distance)`.
        """
        h, w, _ = board_rgb.shape
        best_dist = float("inf")
        best_glyph = "1"
        best_patch: NDArray[np.float32] | None = None
        best_strength: NDArray[np.float32] | None = None

        # Search +-1 px around canonical position to absorb non-integer screen resize rounding
        for dy in (-1, 0, 1):
            y0 = card_y + PATCH_OFFSET_Y + dy
            y1 = y0 + PATCH_HEIGHT
            if y0 < 0 or y1 > h:
                continue
            for dx in (-1, 0, 1):
                x0 = card_x + PATCH_OFFSET_X + dx
                x1 = x0 + PATCH_WIDTH
                if x0 < 0 or x1 > w:
                    continue
                patch = board_rgb[y0:y1, x0:x1]
                bg = np.median(patch.reshape(-1, 3), axis=0)
                strength = np.maximum(0.0, bg - patch).max(axis=2)
                norm = np.clip(strength / 180.0, 0.0, 1.0)

                ink_mask = strength > 38.0
                if bool(np.any(ink_mask)):
                    thresh = max(38.0, float(np.percentile(strength[ink_mask], 50)))
                    strong = patch[strength >= thresh]
                    mr = float(strong[:, 0].mean())
                    mg = float(strong[:, 1].mean())
                    mb = float(strong[:, 2].mean())
                else:
                    mr, mg, mb = 0.0, 0.0, 0.0

                is_red = mr - max(mg, mb) > 35.0
                is_green = mg - max(mr, mb) > 15.0
                is_black = not is_red and not is_green

                for glyph, tmpl in self._templates.items():
                    if glyph == "DR" and not is_red:
                        continue
                    if glyph == "DG" and not is_green:
                        continue
                    if glyph == "DW" and not is_black:
                        continue
                    if glyph == "F" and not is_red:
                        continue
                    diff = norm - tmpl
                    dist = float(np.sqrt(np.mean(diff * diff)))
                    if dist < best_dist:
                        best_dist = dist
                        best_glyph = glyph
                        best_patch = patch
                        best_strength = strength

        if best_glyph == "DR":
            return DRAGON_RED, best_dist
        if best_glyph == "DG":
            return DRAGON_GREEN, best_dist
        if best_glyph == "DW":
            return DRAGON_WHITE, best_dist
        if best_glyph == "F":
            return FLOWER, best_dist

        # Numbered card '1'..'9': distinguish suit solely by strong ink RGB color
        assert best_patch is not None and best_strength is not None
        ink_mask = best_strength > 38.0
        if bool(np.any(ink_mask)):
            thresh = max(38.0, float(np.percentile(best_strength[ink_mask], 50)))
            strong = best_patch[best_strength >= thresh]
            mean_r = float(strong[:, 0].mean())
            mean_g = float(strong[:, 1].mean())
            mean_b = float(strong[:, 2].mean())
        else:
            mean_r, mean_g, mean_b = 0.0, 0.0, 0.0

        if mean_r - max(mean_g, mean_b) > 35.0:
            suit = SUIT_RED
        elif mean_g - max(mean_r, mean_b) > 15.0:
            suit = SUIT_GREEN
        else:
            suit = SUIT_BLACK

        return make_number_card(suit, int(best_glyph)), best_dist

    @staticmethod
    def _is_cream_mask(rgb: NDArray[np.float32]) -> NDArray[np.bool_]:
        return (rgb[:, :, 0] > 155.0) & (rgb[:, :, 1] > 155.0) & (rgb[:, :, 2] > 145.0)

    @staticmethod
    def _detect_top_slot_kind(
        board_rgb: NDArray[np.float32],
        slot_x: int,
    ) -> tuple[str, int]:
        """Inspect a top-row card slot at `slot_x`.

        Returns `(kind, top_y)` where `kind` is `"empty"`, `"face_up"`, or `"locked"`.
        """
        region = board_rgb[4 : TOP_Y0 + TOP_CARD_H + 4, slot_x + 8 : slot_x + CARD_W - 8]
        # Green felt check: empty slot is overwhelmingly dark green
        r, g = region[:, :, 0], region[:, :, 1]
        green_frac = float(np.mean((g > r + 15.0) & (r < 70.0)))
        if green_frac > 0.70:
            return ("empty", TOP_Y0)

        # Distinguish face-up cream card vs checkered face-down dragon back
        # Face-up card has a uniform cream top-right band; checkered back has high alternation
        top_right = board_rgb[TOP_Y0 + 10 : TOP_Y0 + 55, slot_x + 55 : slot_x + CARD_W - 12]
        cream_frac = float(
            np.mean(
                (top_right[:, :, 0] > 170.0)
                & (top_right[:, :, 1] > 170.0)
                & (top_right[:, :, 2] > 160.0)
            )
        )
        if cream_frac < 0.55:
            return ("locked", TOP_Y0)

        # Find exact top edge `top_y` (foundation cards shift up ~1px per stacked card)
        strip = board_rgb[4:34, slot_x + 12 : slot_x + CARD_W - 12]
        cream_rows = np.where(ShenzhenVision._is_cream_mask(strip).mean(axis=1) > 0.5)[0]
        top_y = 4 + int(cream_rows[0]) if len(cream_rows) > 0 else TOP_Y0
        return ("face_up", top_y)

    def read_board(
        self,
        image: Image.Image,
        screen_bounds: WindowBounds | None = None,
    ) -> BoardObservation | None:
        """Detect the board in `image` and decode its full `ShenzhenState`.

        Returns `None` if the green Shenzhen Solitaire felt board is not visible.
        """
        box = detect_green_board(image)
        if box is None:
            return None

        img_w, img_h = image.size
        if screen_bounds is not None:
            bounds = screen_bounds
        else:
            from controller import WindowBounds

            bounds = WindowBounds(x=0.0, y=0.0, width=float(img_w), height=float(img_h))
        layout = BoardLayout(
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
        board_rgb = np.asarray(board_img, dtype=np.float32)
        cream = self._is_cream_mask(board_rgb)

        worst_dist = 0.0

        # 1. Read 8 tableau columns
        tableau: list[tuple[int, ...]] = []
        for col_idx in range(NUM_COLUMNS):
            cx = COL_XS[col_idx]
            col_cream = cream[TAB_Y0 : CANON_H - 4, cx + 10 : cx + CARD_W - 10]
            active_rows = np.where(col_cream.mean(axis=1) > 0.45)[0]
            if len(active_rows) < 40:
                tableau.append(())
                continue

            bottom_y = TAB_Y0 + int(active_rows[-1])
            # Single card bottom is TAB_Y0 + CARD_H = 511; each extra card adds CARD_DY = 31
            num_cards = max(1, int(round((bottom_y - (TAB_Y0 + CARD_H)) / CARD_DY)) + 1)
            cards: list[int] = []
            for row in range(num_cards):
                cy = TAB_Y0 + row * CARD_DY
                if cy + PATCH_OFFSET_Y + PATCH_HEIGHT + 1 >= CANON_H:
                    break
                card_id, dist = self._classify_corner(board_rgb, cx, cy)
                worst_dist = max(worst_dist, dist)
                cards.append(card_id)
            tableau.append(tuple(cards))

        # 2. Read 3 free cells
        raw_cells: list[int] = [CELL_EMPTY, CELL_EMPTY, CELL_EMPTY]
        locked_indices: list[int] = []
        for cell_idx in range(NUM_CELLS):
            cx = COL_XS[cell_idx]
            kind, top_y = self._detect_top_slot_kind(board_rgb, cx)
            if kind == "empty":
                raw_cells[cell_idx] = CELL_EMPTY
            elif kind == "locked":
                locked_indices.append(cell_idx)
            else:
                card_id, dist = self._classify_corner(board_rgb, cx, top_y)
                worst_dist = max(worst_dist, dist)
                raw_cells[cell_idx] = card_id

        # 3. Read flower slot
        flower_kind, _ = self._detect_top_slot_kind(board_rgb, FLOWER_X)
        flower_done = flower_kind == "face_up"

        # 4. Read 3 foundation slots
        foundations = [0, 0, 0]
        fslots = [-1, -1, -1]
        for slot_idx in range(NUM_FOUNDATIONS):
            cx = COL_XS[5 + slot_idx]
            kind, top_y = self._detect_top_slot_kind(board_rgb, cx)
            if kind == "face_up":
                card_id, dist = self._classify_corner(board_rgb, cx, top_y)
                worst_dist = max(worst_dist, dist)
                if 0 <= card_id < 27:
                    suit = card_id // 9
                    rank = (card_id % 9) + 1
                    foundations[suit] = rank
                    fslots[slot_idx] = suit

        # Assign locked free cells to whichever dragon types have 0 visible cards on the board
        if locked_indices:
            visible_cards = [c for col in tableau for c in col] + [
                c for c in raw_cells if c >= 0
            ]
            missing_dragons = [
                d_idx for d_idx, d_card in enumerate(DRAGONS) if d_card not in visible_cards
            ]
            for pos, cell_idx in enumerate(locked_indices):
                d_idx = missing_dragons[pos] if pos < len(missing_dragons) else pos
                raw_cells[cell_idx] = CELL_LOCKED_BASE + d_idx

        is_empty_board = (
            all(len(col) == 0 for col in tableau)
            and all(c == CELL_EMPTY for c in raw_cells)
            and not locked_indices
            and not flower_done
            and foundations == [0, 0, 0]
        )

        state = ShenzhenState(
            tableau=tuple(tableau),
            cells=(raw_cells[0], raw_cells[1], raw_cells[2]),
            foundations=(foundations[0], foundations[1], foundations[2]),
            foundation_slots=(fslots[0], fslots[1], fslots[2]),
            flower_done=flower_done,
        )

        is_valid = state.validate_full_deck()
        logger.info(
            "read_board: box=%s img=%dx%d valid=%s empty=%s worst_dist=%.4f "
            "cells=%s found=%s flower=%s",
            box,
            img_w,
            img_h,
            is_valid,
            is_empty_board,
            worst_dist,
            [card_to_str(c) for c in state.cells],
            state.foundations,
            state.flower_done,
        )
        if not is_valid and not is_empty_board:
            cols_str = [
                [card_to_str(c) for c in col] for col in state.tableau
            ]
            logger.debug("read_board invalid tableau: %s", cols_str)

        return BoardObservation(
            layout=layout,
            state=state,
            is_valid_deck=is_valid,
            is_empty_board=is_empty_board,
            worst_match_distance=worst_dist,
        )
