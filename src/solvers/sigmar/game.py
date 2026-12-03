"""Core game rules, 91-hex axial board representation, and bitmask helpers for Sigmar's Garden."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

# Marble type IDs (0..13)
EMPTY = -1

SALT = 0
AIR = 1
FIRE = 2
WATER = 3
EARTH = 4
VITAE = 5
MORS = 6
QUICKSILVER = 7
LEAD = 8
TIN = 9
IRON = 10
COPPER = 11
SILVER = 12
GOLD = 13

NUM_MARBLE_TYPES = 14
CARDINALS: tuple[int, int, int, int] = (AIR, FIRE, WATER, EARTH)
LOWER_METALS: tuple[int, int, int, int, int] = (LEAD, TIN, IRON, COPPER, SILVER)
ALL_METALS: tuple[int, int, int, int, int, int] = (LEAD, TIN, IRON, COPPER, SILVER, GOLD)

MARBLE_NAMES: tuple[str, ...] = (
    "salt",
    "air",
    "fire",
    "water",
    "earth",
    "vitae",
    "mors",
    "quicksilver",
    "lead",
    "tin",
    "iron",
    "copper",
    "silver",
    "gold",
)
MARBLE_FROM_NAME: dict[str, int] = {name: idx for idx, name in enumerate(MARBLE_NAMES)}

FULL_DECK_COUNTS: dict[int, int] = {
    SALT: 4,
    AIR: 8,
    FIRE: 8,
    WATER: 8,
    EARTH: 8,
    VITAE: 4,
    MORS: 4,
    QUICKSILVER: 5,
    LEAD: 1,
    TIN: 1,
    IRON: 1,
    COPPER: 1,
    SILVER: 1,
    GOLD: 1,
}
TOTAL_MARBLES = 55

# 91-hex axial grid of radius 5: -5 <= q, r, q+r <= 5
HEX_RADIUS = 5
HEX_COORDS: tuple[tuple[int, int], ...] = tuple(
    (q, r)
    for r in range(-HEX_RADIUS, HEX_RADIUS + 1)
    for q in range(-HEX_RADIUS, HEX_RADIUS + 1)
    if -HEX_RADIUS <= q + r <= HEX_RADIUS
)
NUM_HEXES = len(HEX_COORDS)  # 91
COORD_TO_IDX: dict[tuple[int, int], int] = {coord: i for i, coord in enumerate(HEX_COORDS)}

# Clockwise 6-neighbor axial offsets
NEIGHBOR_DIRS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)

# Precomputed neighbor index (-1 if off-board) for each hex 0..90
HEX_NEIGHBORS: tuple[tuple[int, int, int, int, int, int], ...] = tuple(
    (
        COORD_TO_IDX.get((q + 1, r), -1),
        COORD_TO_IDX.get((q + 1, r - 1), -1),
        COORD_TO_IDX.get((q, r - 1), -1),
        COORD_TO_IDX.get((q - 1, r), -1),
        COORD_TO_IDX.get((q - 1, r + 1), -1),
        COORD_TO_IDX.get((q, r + 1), -1),
    )
    for q, r in HEX_COORDS
)

# Precomputed 3-consecutive-empty-neighbor bitmasks for every hex 0..90:
# A hex is free iff for at least one of the 6 consecutive triples around it,
# (occupied_mask & triple_mask) == 0.
HEX_FREE_MASKS: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        {
            (
                (0 if HEX_NEIGHBORS[idx][d % 6] == -1 else (1 << HEX_NEIGHBORS[idx][d % 6]))
                | (
                    0
                    if HEX_NEIGHBORS[idx][(d + 1) % 6] == -1
                    else (1 << HEX_NEIGHBORS[idx][(d + 1) % 6])
                )
                | (
                    0
                    if HEX_NEIGHBORS[idx][(d + 2) % 6] == -1
                    else (1 << HEX_NEIGHBORS[idx][(d + 2) % 6])
                )
            )
            for d in range(6)
        }
    )
    for idx in range(NUM_HEXES)
)

# Bitmask of all neighbors for each hex (used for heuristic / unlocking score)
HEX_ADJ_MASK: tuple[int, ...] = tuple(
    sum(1 << nb for nb in HEX_NEIGHBORS[idx] if nb != -1) for idx in range(NUM_HEXES)
)


def is_hex_free(idx: int, occupied_mask: int) -> bool:
    """Return True if hex `idx` has >= 3 consecutive empty neighbors under `occupied_mask`."""
    for triple_mask in HEX_FREE_MASKS[idx]:
        if (occupied_mask & triple_mask) == 0:
            return True
    return False


def is_cardinal(marble: int) -> bool:
    return AIR <= marble <= EARTH


def is_metal(marble: int) -> bool:
    return LEAD <= marble <= GOLD


def can_match_types(a: int, b: int, active_metal: int) -> bool:
    """Return True if marble types `a` and `b` form a legal matching pair."""
    if is_cardinal(a) and is_cardinal(b):
        return a == b
    if a == SALT and (b == SALT or is_cardinal(b)):
        return True
    if b == SALT and is_cardinal(a):
        return True
    if (a == VITAE and b == MORS) or (a == MORS and b == VITAE):
        return True
    if (a == QUICKSILVER and b == active_metal and active_metal != GOLD) or (
        b == QUICKSILVER and a == active_metal and active_metal != GOLD
    ):
        return True
    return False


@dataclass(frozen=True)
class SigmarMove:
    """A single move in Sigmar's Garden: click `first` (and `second` unless clearing Gold)."""

    first: int  # hex index 0..90
    second: int = -1  # hex index 0..90, or -1 for solo Gold click

    @property
    def is_gold_click(self) -> bool:
        return self.second == -1

    @property
    def clear_mask(self) -> int:
        if self.second == -1:
            return 1 << self.first
        return (1 << self.first) | (1 << self.second)

    def describe(self, board: SigmarBoard | None = None) -> str:
        q1, r1 = HEX_COORDS[self.first]
        if self.second == -1:
            return f"gold({q1},{r1})"
        q2, r2 = HEX_COORDS[self.second]
        if board is not None:
            n1 = MARBLE_NAMES[board.cells[self.first]]
            n2 = MARBLE_NAMES[board.cells[self.second]]
            return f"{n1}({q1},{r1}) + {n2}({q2},{r2})"
        return f"({q1},{r1}) + ({q2},{r2})"


@dataclass(frozen=True)
class SigmarBoard:
    """Immutable 91-hex Sigmar's Garden board (`EMPTY = -1`, or marble ID `0..13`)."""

    cells: tuple[int, ...]  # length 91

    @staticmethod
    def from_mapping(mapping: dict[tuple[int, int], int]) -> SigmarBoard:
        cells = [EMPTY] * NUM_HEXES
        for coord, mtype in mapping.items():
            cells[COORD_TO_IDX[coord]] = mtype
        return SigmarBoard(cells=tuple(cells))

    def occupied_mask(self) -> int:
        mask = 0
        for idx, val in enumerate(self.cells):
            if val != EMPTY:
                mask |= 1 << idx
        return mask

    def marble_count(self) -> int:
        return sum(1 for val in self.cells if val != EMPTY)

    def is_empty(self) -> bool:
        return all(val == EMPTY for val in self.cells)

    def apply_move(self, move: SigmarMove) -> SigmarBoard:
        cells = list(self.cells)
        cells[move.first] = EMPTY
        if move.second != -1:
            cells[move.second] = EMPTY
        return SigmarBoard(cells=tuple(cells))

    def active_metal(self, mask: int | None = None) -> int:
        """Return the lowest remaining metal type (LEAD..GOLD), or EMPTY if all cleared."""
        occ = self.occupied_mask() if mask is None else mask
        present_metals: set[int] = set()
        m = occ
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            val = self.cells[idx]
            if is_metal(val):
                present_metals.add(val)
            m ^= lsb
        for metal in ALL_METALS:
            if metal in present_metals:
                return metal
        return EMPTY

    def validate_full_deck(self) -> bool:
        """Return True iff the board holds the exact 55-marble starting multiset."""
        counts = Counter(val for val in self.cells if val != EMPTY)
        return dict(counts) == FULL_DECK_COUNTS

    def validate_playable_state(self) -> bool:
        """Return True if marble counts are consistent with a legal mid-game or fresh board."""
        counts = Counter(val for val in self.cells if val != EMPTY)
        if not counts:
            return False
        for mtype, cnt in counts.items():
            if mtype not in FULL_DECK_COUNTS or cnt > FULL_DECK_COUNTS[mtype]:
                return False
        # Vitae and Mors are always cleared in pairs
        if counts.get(VITAE, 0) != counts.get(MORS, 0):
            return False
        # Each lower metal Lead..Silver is cleared with one Quicksilver; metals clear in order
        lower_present = [m for m in LOWER_METALS if counts.get(m, 0) == 1]
        if counts.get(QUICKSILVER, 0) != len(lower_present):
            return False
        # Check metal ordering: if a lower metal is present, all higher metals must still exist
        seen_present = False
        for metal in ALL_METALS:
            has_m = counts.get(metal, 0) == 1
            if has_m:
                seen_present = True
            elif seen_present:
                return False
        # Cardinal + Salt parity feasibility
        odd_cardinals = sum(counts.get(c, 0) % 2 for c in CARDINALS)
        salts = counts.get(SALT, 0)
        if salts < odd_cardinals or (salts - odd_cardinals) % 2 != 0:
            return False
        return True
