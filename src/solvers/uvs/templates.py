"""Embedded 16x16 1-bit digit templates and stroke-aware matcher for Eternal Solitaire."""

from __future__ import annotations

import numpy as np
from PIL import Image

TEMPLATE_SIZE = 16

# 16x16 1-bit canonical font glyphs (digits 0..9) extracted from U.V.S. Nirmana.
# Each tuple holds 16 row bitmasks (MSB = leftmost pixel).
_DIGIT_BITMAPS: dict[int, tuple[int, ...]] = {
    0: (
        0x3FFC,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xF07F,
        0xF0FF,
        0xF1FF,
        0xF3EF,
        0xF7CF,
        0xFF8F,
        0xFF0F,
        0xFE0F,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0x7FFE,
    ),
    1: (
        0x003F,
        0x007F,
        0x03FF,
        0x1FFF,
        0x1FFF,
        0xFFFF,
        0x007F,
        0x003F,
        0x003F,
        0x003F,
        0x003F,
        0x003F,
        0x003F,
        0x003F,
        0x003F,
        0x003F,
    ),
    2: (
        0x3FFC,
        0x7FFE,
        0xFFFF,
        0xE007,
        0xE007,
        0x0007,
        0x0007,
        0x3FFF,
        0xFFFE,
        0xFFFC,
        0xE000,
        0xE000,
        0xE000,
        0xFFFF,
        0xFFFF,
        0xFFFF,
    ),
    3: (
        0x3FFC,
        0x7FFE,
        0xFFFF,
        0xE007,
        0xE007,
        0x0007,
        0x07FE,
        0x07FC,
        0x07FC,
        0x0006,
        0x0007,
        0xE007,
        0xE007,
        0xFFFF,
        0x7FFE,
        0x3FFC,
    ),
    4: (
        0x0078,
        0x00F8,
        0x00F8,
        0x03F8,
        0x03F8,
        0x07B8,
        0x1F38,
        0x1E38,
        0x7C38,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0x003C,
        0x0038,
        0x0038,
        0x0038,
    ),
    5: (
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xE000,
        0xE000,
        0xE000,
        0xFFFC,
        0xFFFE,
        0xFFFF,
        0xFFFF,
        0x0007,
        0xE007,
        0xE007,
        0xFFFF,
        0x7FFE,
        0x3FFC,
    ),
    6: (
        0x3FFC,
        0x7FFE,
        0xFFFF,
        0xE007,
        0xE007,
        0xE000,
        0xFFFC,
        0xFFFC,
        0xFFFF,
        0xF007,
        0xE007,
        0xE007,
        0xE007,
        0xFFFF,
        0x7FFE,
        0x3FFC,
    ),
    7: (
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0x001E,
        0x001C,
        0x001C,
        0x0018,
        0x0038,
        0x0038,
        0x0038,
        0x00E0,
        0x00E0,
        0x00E0,
        0x01C0,
        0x01C0,
        0x01C0,
    ),
    8: (
        0x3FFC,
        0x7FFE,
        0xFFFF,
        0xE007,
        0xE007,
        0xE007,
        0xE00F,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xE007,
        0xE007,
        0xE007,
        0xFFFF,
        0x7FFE,
        0x3FFC,
    ),
    9: (
        0x3FFC,
        0x7FFE,
        0xFFFF,
        0xE007,
        0xE007,
        0xE007,
        0xE007,
        0xFFFF,
        0x7FFF,
        0x3FFF,
        0x0007,
        0xE007,
        0xE007,
        0xFFFF,
        0x7FFE,
        0x3FFC,
    ),
}

_DIGIT_ASPECT: dict[int, float] = {
    0: 0.98,
    1: 0.49,
    2: 1.00,
    3: 1.00,
    4: 1.09,
    5: 1.00,
    6: 1.00,
    7: 1.00,
    8: 0.99,
    9: 1.00,
}


def _decode_bitmap(rows: tuple[int, ...]) -> np.ndarray:
    arr = np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE), dtype=np.float32)
    for r, mask in enumerate(rows):
        for c in range(TEMPLATE_SIZE):
            if (mask >> (TEMPLATE_SIZE - 1 - c)) & 1:
                arr[r, c] = 1.0
    return arr


def _stroke_signature(glyph: np.ndarray) -> np.ndarray:
    """Extract phase-invariant stroke & notch features on a 16x16 binary digit glyph.

    In Eternal Solitaire's geometric font, digits 5, 6, 8, and 9 differ by crisp
    notches in the upper-right (rows 3..6, cols 13..16) and lower-left (rows 9..13,
    cols 0..3) vertical stems. Using per-row minimum stem density makes notch
    detection completely invariant to 1-pixel vertical phase shifts of the center bar.
    """
    ur_rows = glyph[3:7, 13:16].mean(axis=1)
    ll_rows = glyph[9:13, 0:3].mean(axis=1)
    return np.array(
        [
            float(glyph[3:6, 0:3].mean()),  # upper-left stem (0 on 2,3; 1 on 5,6,8,9)
            float(ur_rows.min()),  # upper-right notch (0 on 5,6; 1 on 8,9)
            float(ll_rows.min()),  # lower-left notch (0 on 3,5,9; 1 on 6,8)
            float(glyph[10:13, 13:16].mean()),  # lower-right stem (0 on 2; 1 on 3,5,6,8,9)
            float(glyph[6:10, 5:11].mean()),  # center bar (0 on 0; 1 on 2,3,5,6,8,9)
        ],
        dtype=np.float32,
    )


def _min_shifted_l1(a: np.ndarray, b: np.ndarray) -> float:
    """Compute minimum L1 distance over small vertical/horizontal shifts (-1, 0, +1)."""
    best = float(np.abs(a - b).mean())
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ay0, ay1 = max(0, dy), TEMPLATE_SIZE + min(0, dy)
            by0, by1 = max(0, -dy), TEMPLATE_SIZE + min(0, -dy)
            ax0, ax1 = max(0, dx), TEMPLATE_SIZE + min(0, dx)
            bx0, bx1 = max(0, -dx), TEMPLATE_SIZE + min(0, -dx)
            d = float(np.abs(a[ay0:ay1, ax0:ax1] - b[by0:by1, bx0:bx1]).mean())
            if d < best:
                best = d
    return best


class DigitMatcher:
    """Classifies tight binary digit masks into 0..9."""

    def __init__(self) -> None:
        self._templates: dict[int, np.ndarray] = {
            d: _decode_bitmap(rows) for d, rows in _DIGIT_BITMAPS.items()
        }
        self._signatures: dict[int, np.ndarray] = {
            d: _stroke_signature(arr) for d, arr in self._templates.items()
        }

    def match_mask(
        self,
        binary_mask: np.ndarray,
        *,
        allow_zero: bool = False,
    ) -> tuple[int, float]:
        """Classify a tightly cropped boolean/uint8 digit mask into a digit and distance."""
        bh, bw = binary_mask.shape
        aspect = bw / max(bh, 1)
        pil = Image.fromarray(binary_mask.astype(np.uint8) * 255).resize(
            (TEMPLATE_SIZE, TEMPLATE_SIZE),
            Image.Resampling.BILINEAR,
        )
        glyph = (np.array(pil, dtype=np.float32) / 255.0 >= 0.45).astype(np.float32)
        sig = _stroke_signature(glyph)

        candidates = range(0, 10) if allow_zero else range(1, 10)
        best_digit = 1
        best_score = 999.0

        for d in candidates:
            tpl = self._templates[d]
            l1 = _min_shifted_l1(glyph, tpl)
            sig_err = float(np.abs(sig - self._signatures[d]).mean())
            ar_err = abs(aspect - _DIGIT_ASPECT[d])
            score = l1 + 1.15 * sig_err + 0.40 * ar_err
            if score < best_score:
                best_score = score
                best_digit = d

        return best_digit, best_score
