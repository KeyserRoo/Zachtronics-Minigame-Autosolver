"""Dynamic vision, SCORE-disc anchor, digit OCR, and peril detection for Eternal Solitaire."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from solvers.uvs.game import NUM_PITS, EternalState
from solvers.uvs.templates import DigitMatcher

if TYPE_CHECKING:
    from controller import WindowBounds

# Reference anchor measured at 2048x1330: cx=980.5, cy=671.5, r_disc=132.5.
# Scale-normalized (dx / r_disc, dy / r_disc) offsets for each of the 12 pit digit slots,
# clockwise from k=0 (11:30) through k=11 (10:30).
_DIGIT_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.4189, -1.5962),  # 0 (11:30)
    (0.4377, -1.5811),  # 1 (12:30)
    (1.1962, -1.1472),  # 2 (1:30)
    (1.6113, -0.4075),  # 3 (2:30)
    (1.6113, 0.4491),  # 4 (3:30)
    (1.1698, 1.1736),  # 5 (4:30)
    (0.4189, 1.6038),  # 6 (5:30)
    (-0.4340, 1.5887),  # 7 (6:30)
    (-1.1887, 1.1547),  # 8 (7:30)
    (-1.5887, 0.3962),  # 9 (8:30)
    (-1.5887, -0.4566),  # 10 (9:30)
    (-1.1585, -1.1811),  # 11 (10:30)
)

# Pit click ring geometry (normalized to r_disc):
# Bowl diameter is ~1.06 * r_disc (~141 px at 2048x1330), centered at r = 2.488 * r_disc.
_PIT_RING_RADIUS_RATIO = 2.488
_PIT_ANGLE_OFFSET_DEG = 0.65

# Right-hand handheld NEW GAME button center relative to (cx, cy, r_disc):
# At 2048x1330: button box is x=[1688..1915], y=[640..686] -> center (1801.5, 663.0).
# (1801.5 - 980.5) / 132.5 = 6.1962, (663.0 - 671.5) / 132.5 = -0.0642.
_NEW_GAME_OFFSET = (6.1962, -0.0642)

# Warm cream digit foreground color RGB=(176, 157, 126).
_DIGIT_RGB = np.array([176.0, 157.0, 126.0], dtype=np.float32)


@dataclass(frozen=True)
class EternalBoardLayout:
    """Dynamically located Eternal Solitaire board geometry in image & screen coordinates."""

    cx: float
    cy: float
    r_disc: float
    image_width: int
    image_height: int
    screen_x: float = 0.0
    screen_y: float = 0.0
    screen_scale_x: float = 1.0
    screen_scale_y: float = 1.0

    def image_to_screen(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.screen_x + x * self.screen_scale_x,
            self.screen_y + y * self.screen_scale_y,
        )

    def digit_center_image(self, pit: int) -> tuple[float, float]:
        dx, dy = _DIGIT_OFFSETS[pit]
        return (self.cx + dx * self.r_disc, self.cy + dy * self.r_disc)

    def pit_center_image(self, pit: int) -> tuple[float, float]:
        ang = math.radians(-105.0 + pit * 30.0 + _PIT_ANGLE_OFFSET_DEG)
        r = self.r_disc * _PIT_RING_RADIUS_RATIO
        return (self.cx + r * math.cos(ang), self.cy + r * math.sin(ang))

    def pit_click_point(self, pit: int) -> tuple[float, float]:
        ix, iy = self.pit_center_image(pit)
        return self.image_to_screen(ix, iy)

    def new_game_button_center(self) -> tuple[float, float]:
        ix = self.cx + _NEW_GAME_OFFSET[0] * self.r_disc
        iy = self.cy + _NEW_GAME_OFFSET[1] * self.r_disc
        return self.image_to_screen(ix, iy)


@dataclass(frozen=True)
class EternalObservation:
    """Complete parsed snapshot of an Eternal Solitaire board."""

    layout: EternalBoardLayout
    state: EternalState
    glowing_pits: tuple[int, ...]
    worst_match_distance: float


def detect_board_layout(
    image: Image.Image,
    *,
    screen_bounds: WindowBounds | None = None,
) -> EternalBoardLayout | None:
    """Locate the central circular SCORE medallion to establish resolution-independent geometry."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    if w < 320 or h < 240:
        return None

    x0, x1 = int(w * 0.22), int(w * 0.78)
    y0, y1 = int(h * 0.18), int(h * 0.82)
    sub = rgb[y0:y1, x0:x1]

    r_ch, g_ch, b_ch = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    # Central SCORE medallion disc is warm tan/cream: R > 145, G > 120, B > 85, R > G > B.
    disc_mask = (
        (r_ch > 145.0)
        & (g_ch > 120.0)
        & (b_ch > 85.0)
        & (r_ch > g_ch)
        & (g_ch > b_ch)
        & ((r_ch - b_ch) >= 24.0)
        & ((r_ch - b_ch) <= 98.0)
    )

    step = max(1, min(w, h) // 320)
    small = disc_mask[::step, ::step]
    sh, sw = small.shape

    visited = np.zeros((sh, sw), dtype=bool)
    best_pts: list[tuple[int, int]] = []
    for sy in range(sh):
        for sx in range(sw):
            if small[sy, sx] and not visited[sy, sx]:
                stack = [(sy, sx)]
                visited[sy, sx] = True
                pts: list[tuple[int, int]] = []
                while stack:
                    cy_s, cx_s = stack.pop()
                    pts.append((cx_s, cy_s))
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy_s + dy, cx_s + dx
                        if 0 <= ny < sh and 0 <= nx < sw and small[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
                if len(pts) > len(best_pts):
                    best_pts = pts

    if len(best_pts) < 80:
        return None

    xs_coarse = np.array([p[0] * step for p in best_pts], dtype=np.int32)
    ys_coarse = np.array([p[1] * step for p in best_pts], dtype=np.int32)

    bx0 = max(0, int(xs_coarse.min()) - step * 2)
    bx1 = min(x1 - x0, int(xs_coarse.max()) + step * 2 + 1)
    by0 = max(0, int(ys_coarse.min()) - step * 2)
    by1 = min(y1 - y0, int(ys_coarse.max()) + step * 2 + 1)

    local_mask = disc_mask[by0:by1, bx0:bx1]
    fys, fxs = np.where(local_mask)
    if len(fxs) == 0:
        return None

    fx_min = float(fxs.min() + bx0 + x0)
    fx_max = float(fxs.max() + bx0 + x0)
    fy_min = float(fys.min() + by0 + y0)
    fy_max = float(fys.max() + by0 + y0)

    diam_x = fx_max - fx_min
    diam_y = fy_max - fy_min
    if diam_x <= 0 or diam_y <= 0:
        return None

    # Verify the medallion is circular (aspect ratio near 1.0) and reasonably sized.
    aspect = diam_x / diam_y
    if not (0.85 <= aspect <= 1.18):
        return None

    r_disc = (diam_x + diam_y) / 4.0
    if not (0.04 * min(w, h) <= r_disc <= 0.22 * min(w, h)):
        return None

    cx = (fx_min + fx_max) / 2.0
    cy = (fy_min + fy_max) / 2.0

    # Verify the circular disc fill ratio (a circle fills ~pi/4 = 0.785 of its bounding box).
    fill_ratio = float(len(fxs)) / max(diam_x * diam_y, 1.0)
    if fill_ratio < 0.55:
        return None

    # Verify dark wood bezel surrounds the medallion at r = 1.08 * r_disc.
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    rx = np.clip(np.round(cx + 1.08 * r_disc * np.cos(angles)).astype(int), 0, w - 1)
    ry = np.clip(np.round(cy + 1.08 * r_disc * np.sin(angles)).astype(int), 0, h - 1)
    bezel_lum = float(rgb[ry, rx].mean())
    if bezel_lum > 115.0:
        return None

    if screen_bounds is not None and w > 0 and h > 0:
        screen_x = screen_bounds.x
        screen_y = screen_bounds.y
        scale_x = screen_bounds.width / w
        scale_y = screen_bounds.height / h
    else:
        screen_x = 0.0
        screen_y = 0.0
        scale_x = 1.0
        scale_y = 1.0

    return EternalBoardLayout(
        cx=cx,
        cy=cy,
        r_disc=r_disc,
        image_width=w,
        image_height=h,
        screen_x=screen_x,
        screen_y=screen_y,
        screen_scale_x=scale_x,
        screen_scale_y=scale_y,
    )


def _split_horizontal_components(mask: np.ndarray) -> list[np.ndarray]:
    """Split a binary mask into left-to-right digit sub-masks if multiple digits are present."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    sub = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    bh, bw = sub.shape

    # Always check first for an empty vertical column gap separating side-by-side digits.
    # This handles narrow two-digit numbers like "11" whose combined aspect (~1.15) is < 1.32.
    col_counts = sub.sum(axis=0)
    gap_cols = np.where(col_counts == 0)[0]
    if len(gap_cols) > 0:
        parts: list[np.ndarray] = []
        in_span = False
        span_start = 0
        for col in range(bw):
            if col_counts[col] > 0 and not in_span:
                span_start = col
                in_span = True
            elif col_counts[col] == 0 and in_span:
                piece = sub[:, span_start:col]
                pys, pxs = np.where(piece)
                if len(pxs) >= 6:
                    y_lo, y_hi = int(pys.min()), int(pys.max()) + 1
                    x_lo, x_hi = int(pxs.min()), int(pxs.max()) + 1
                    if (y_hi - y_lo) >= max(4, int(bh * 0.65)):
                        parts.append(piece[y_lo:y_hi, x_lo:x_hi])
                in_span = False
        if in_span:
            piece = sub[:, span_start:bw]
            pys, pxs = np.where(piece)
            if len(pxs) >= 6:
                y_lo, y_hi = int(pys.min()), int(pys.max()) + 1
                x_lo, x_hi = int(pxs.min()), int(pxs.max()) + 1
                if (y_hi - y_lo) >= max(4, int(bh * 0.65)):
                    parts.append(piece[y_lo:y_hi, x_lo:x_hi])
        if len(parts) >= 2:
            return parts

    if bw / max(bh, 1) <= 1.32:
        return [sub]

    # Fallback for touching wide multi-digit glyphs: split at minimum-density center column.
    lo = max(1, bw // 4)
    hi = min(bw - 1, (3 * bw) // 4)
    split_x = lo + int(np.argmin(col_counts[lo:hi]))
    left = sub[:, :split_x]
    right = sub[:, split_x:]
    out: list[np.ndarray] = []
    for piece in (left, right):
        pys, pxs = np.where(piece)
        if len(pxs) >= 4:
            out.append(
                piece[int(pys.min()) : int(pys.max()) + 1, int(pxs.min()) : int(pxs.max()) + 1]
            )
    return out if out else [sub]


class EternalVision:
    """Parses Eternal Solitaire screenshots into EternalObservation instances."""

    def __init__(self) -> None:
        self._matcher = DigitMatcher()

    def _read_pit_count(
        self,
        rgb: np.ndarray,
        layout: EternalBoardLayout,
        pit: int,
    ) -> tuple[int, float]:
        h, w, _ = rgb.shape
        dx, dy = layout.digit_center_image(pit)
        # Allow a slightly wider horizontal window to accommodate 2-digit numbers (10..29).
        half_y = max(7, int(round(layout.r_disc * 0.12)))
        half_x = max(9, int(round(layout.r_disc * 0.18)))
        ix, iy = int(round(dx)), int(round(dy))
        y0, y1 = max(0, iy - half_y), min(h, iy + half_y + 1)
        x0, x1 = max(0, ix - half_x), min(w, ix + half_x + 1)
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            return 0, 0.0

        dist = np.abs(crop - _DIGIT_RGB).max(axis=2)
        mask = dist < 36.0

        # Filter out stray border pixels far from the digit center by keeping components
        # whose vertical span overlaps the central band of the crop.
        ys, xs = np.where(mask)
        min_px = max(6, int(((layout.r_disc / 132.5) ** 2) * 28))
        if len(xs) < min_px:
            return 0, 0.0

        # Restrict to central horizontal zone if outer edges caught wood highlights:
        # trim columns with no pixel near the middle rows.
        ch = mask.shape[0]
        mid_rows = mask[max(0, ch // 4) : min(ch, (3 * ch) // 4 + 1), :]
        valid_cols = mid_rows.any(axis=0)
        if not valid_cols.any():
            return 0, 0.0
        clean_mask = mask.copy()
        clean_mask[:, ~valid_cols] = False

        ys, xs = np.where(clean_mask)
        if len(xs) < min_px:
            return 0, 0.0

        parts = _split_horizontal_components(clean_mask)
        if not parts:
            return 0, 0.0

        if len(parts) == 1:
            digit, score = self._matcher.match_mask(parts[0], allow_zero=False)
            return digit, score

        # Multi-digit value (e.g. 10..29)
        value = 0
        worst_score = 0.0
        for idx, part in enumerate(parts):
            digit, score = self._matcher.match_mask(part, allow_zero=(idx > 0))
            value = value * 10 + digit
            worst_score = max(worst_score, score)
        return value, worst_score

    def _detect_peril(self, rgb: np.ndarray, layout: EternalBoardLayout) -> bool:
        """Detect crimson/orange peril glow on the 12 triangular wedges around SCORE."""
        h, w, _ = rgb.shape
        angles = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        hot_samples = 0
        total_samples = 0
        for r_ratio in (1.15, 1.21, 1.27):
            r = layout.r_disc * r_ratio
            px = np.clip(np.round(layout.cx + r * cos_a).astype(int), 0, w - 1)
            py = np.clip(np.round(layout.cy + r * sin_a).astype(int), 0, h - 1)
            vals = rgb[py, px]
            redness = vals[:, 0] - np.maximum(vals[:, 1], vals[:, 2])
            hot_samples += int((redness > 50.0).sum())
            total_samples += len(angles)

        return (hot_samples / max(total_samples, 1)) > 0.25

    def is_pit_glowing(
        self,
        rgb: np.ndarray,
        layout: EternalBoardLayout,
        pit: int,
    ) -> bool:
        """Detect bright cyan/teal glow for either a capture (+2/+3/+4/+9) or next-sow pit.

        - Capturable pits show a glowing mint/teal circle inside the bowl (`r ~= 0.20 * r_disc`).
        - Next-sow pits show a glowing teal ring around the outer rim (`r ~= 0.56 * r_disc`).
        """
        h, w, _ = rgb.shape
        pcx, pcy = layout.pit_center_image(pit)
        angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        for r_ratio in (0.20, 0.58):
            r = layout.r_disc * r_ratio
            px = np.clip(np.round(pcx + r * cos_a).astype(int), 0, w - 1)
            py = np.clip(np.round(pcy + r * sin_a).astype(int), 0, h - 1)
            vals = rgb[py, px]
            r_c, g_c, b_c = vals[:, 0], vals[:, 1], vals[:, 2]
            # Teal/mint glow has green & blue elevated above red (unlike warm ivory gems R > G > B).
            is_teal = (g_c > 120.0) & (b_c > 110.0) & ((g_c - r_c) > 8.0)
            if float(is_teal.mean()) > 0.16:
                return True

        return False

    def read_board(
        self,
        image: Image.Image,
        *,
        screen_bounds: WindowBounds | None = None,
        layout: EternalBoardLayout | None = None,
    ) -> EternalObservation | None:
        """Detect board layout (unless provided) and read all 12 pits, peril, and glows."""
        resolved_layout = layout or detect_board_layout(image, screen_bounds=screen_bounds)
        if resolved_layout is None:
            return None

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        counts: list[int] = []
        worst_dist = 0.0
        for pit in range(NUM_PITS):
            cnt, dist = self._read_pit_count(rgb, resolved_layout, pit)
            counts.append(cnt)
            if cnt > 0:
                worst_dist = max(worst_dist, dist)

        in_peril = self._detect_peril(rgb, resolved_layout)
        glowing = tuple(
            pit for pit in range(NUM_PITS) if self.is_pit_glowing(rgb, resolved_layout, pit)
        )

        return EternalObservation(
            layout=resolved_layout,
            state=EternalState(counts=tuple(counts), in_peril=in_peril),
            glowing_pits=glowing,
            worst_match_distance=worst_dist,
        )
