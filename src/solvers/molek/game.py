"""Core game rules, state representation, and move generation for MOLEK-SYNTEZ Solitaire."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

# Rank encoding: 0="6" .. 8="T" (Ace)
RANK_NAMES: tuple[str, ...] = ("6", "7", "8", "9", "10", "V", "D", "K", "T")
RANK_FROM_NAME: dict[str, int] = {name: idx for idx, name in enumerate(RANK_NAMES)}

NUM_RANKS = 9
NUM_COLUMNS = 6
TOTAL_CARDS = 36
COMPLETED_RUN: tuple[int, ...] = (8, 7, 6, 5, 4, 3, 2, 1, 0)  # T -> K -> D -> V -> 10..6
FULL_DECK_COUNTS: Counter[int] = Counter({r: 4 for r in range(NUM_RANKS)})


def rank_to_str(rank: int) -> str:
    return RANK_NAMES[rank]


def str_to_rank(label: str) -> int:
    s = label.strip().upper()
    if s not in RANK_FROM_NAME:
        raise ValueError(f"Unknown MOLEK-SYNTEZ card rank: {label!r}")
    return RANK_FROM_NAME[s]


@dataclass(frozen=True, order=True)
class MolekColumn:
    """Single column in MOLEK-SYNTEZ Solitaire.

    - Empty: `cards=()`, `top_cheated=False`, `collapsed=False`
    - Completed collapsed stack (`T..6`): `cards=()`, `top_cheated=False`, `collapsed=True`
    - Active column: `len(cards) >= 1`, `collapsed=False`; if `top_cheated=True`,
      only `cards[-1]` is in an invalid (cheated) position and blocks stacking.
    """

    collapsed: bool = False
    top_cheated: bool = False
    cards: tuple[int, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.collapsed and len(self.cards) == 0

    def is_completed_run(self) -> bool:
        return not self.collapsed and not self.top_cheated and self.cards == COMPLETED_RUN


@dataclass(frozen=True)
class MolekMove:
    """A single click-source -> click-destination move in MOLEK-SYNTEZ Solitaire."""

    src_col: int
    card_idx: int  # row index in src_col of top card being moved
    dst_col: int
    is_cheat: bool = False

    def describe(self, state: MolekState | None = None) -> str:
        tag = " [CHEAT]" if self.is_cheat else ""
        if state is not None and self.card_idx < len(state.columns[self.src_col].cards):
            rank_s = rank_to_str(state.columns[self.src_col].cards[self.card_idx])
            return f"col {self.src_col}[{self.card_idx}:]({rank_s}) -> col {self.dst_col}{tag}"
        return f"col {self.src_col}[{self.card_idx}:] -> col {self.dst_col}{tag}"


@dataclass(frozen=True)
class MolekState:
    """Immutable 6-column MOLEK-SYNTEZ Solitaire state."""

    columns: tuple[MolekColumn, ...]  # length 6

    def collapsed_count(self) -> int:
        return sum(1 for col in self.columns if col.collapsed)

    def is_won(self) -> bool:
        return self.collapsed_count() == 4 and all(
            col.collapsed or col.is_empty for col in self.columns
        )

    def validate_full_deck(self) -> bool:
        """Verify all 36 cards (4 copies of each rank 6..T) are accounted for."""
        if len(self.columns) != NUM_COLUMNS:
            return False
        counts: Counter[int] = Counter()
        for col in self.columns:
            if col.collapsed:
                for r in range(NUM_RANKS):
                    counts[r] += 1
            else:
                if col.top_cheated and not col.cards:
                    return False
                counts.update(col.cards)
        return counts == FULL_DECK_COUNTS

    def normalize(self) -> MolekState:
        """Auto-collapse any standalone completed `T..6` stacks."""
        changed = False
        new_cols: list[MolekColumn] = []
        for col in self.columns:
            if col.is_completed_run():
                new_cols.append(MolekColumn(collapsed=True))
                changed = True
            else:
                new_cols.append(col)
        return MolekState(columns=tuple(new_cols)) if changed else self

    def canonical_key(self) -> tuple[MolekColumn, ...]:
        """Symmetry-reduced hashable key (invariant to column permutations)."""
        return tuple(sorted(self.columns))

    def apply_move(self, move: MolekMove) -> MolekState:
        """Apply a legal move and auto-collapse any newly completed `T..6` column."""
        cols = list(self.columns)
        src = cols[move.src_col]
        dst = cols[move.dst_col]

        moving = src.cards[move.card_idx :]
        remaining = src.cards[: move.card_idx]
        new_src = MolekColumn(collapsed=False, top_cheated=False, cards=remaining)

        new_dst_cards = dst.cards + moving
        new_dst = MolekColumn(
            collapsed=False,
            top_cheated=move.is_cheat,
            cards=new_dst_cards,
        )
        if new_dst.is_completed_run():
            new_dst = MolekColumn(collapsed=True)
        if new_src.is_completed_run():
            new_src = MolekColumn(collapsed=True)

        cols[move.src_col] = new_src
        cols[move.dst_col] = new_dst
        return MolekState(columns=tuple(cols))

    def generate_moves(self) -> list[MolekMove]:
        """Generate legal, non-redundant normal and cheat moves from this state."""
        moves: list[MolekMove] = []
        first_empty = next((i for i, col in enumerate(self.columns) if col.is_empty), -1)

        # Normal (valid) moves
        for src_idx, src in enumerate(self.columns):
            if src.collapsed or not src.cards:
                continue
            n = len(src.cards)

            if src.top_cheated:
                # Cheated card can ONLY move as a single card to a valid destination
                card = src.cards[-1]
                for dst_idx, dst in enumerate(self.columns):
                    if dst_idx == src_idx or dst.collapsed or dst.top_cheated:
                        continue
                    if dst.is_empty:
                        if dst_idx == first_empty:
                            moves.append(
                                MolekMove(
                                    src_col=src_idx,
                                    card_idx=n - 1,
                                    dst_col=dst_idx,
                                    is_cheat=False,
                                )
                            )
                    elif dst.cards[-1] == card + 1:
                        moves.append(
                            MolekMove(
                                src_col=src_idx,
                                card_idx=n - 1,
                                dst_col=dst_idx,
                                is_cheat=False,
                            )
                        )
                continue

            # Normal column: find longest descending run at bottom
            run_top = n - 1
            while run_top > 0 and src.cards[run_top] == src.cards[run_top - 1] - 1:
                run_top -= 1

            for card_idx in range(run_top, n):
                head = src.cards[card_idx]
                for dst_idx, dst in enumerate(self.columns):
                    if dst_idx == src_idx or dst.collapsed or dst.top_cheated:
                        continue
                    if dst.is_empty:
                        # Skip moving an entire column onto an empty column
                        if dst_idx == first_empty and card_idx > 0:
                            moves.append(
                                MolekMove(
                                    src_col=src_idx,
                                    card_idx=card_idx,
                                    dst_col=dst_idx,
                                    is_cheat=False,
                                )
                            )
                    elif dst.cards[-1] == head + 1:
                        moves.append(
                            MolekMove(
                                src_col=src_idx,
                                card_idx=card_idx,
                                dst_col=dst_idx,
                                is_cheat=False,
                            )
                        )

            # Cheat moves: single bottom normal card onto an invalid non-empty normal column
            bottom = src.cards[-1]
            for dst_idx, dst in enumerate(self.columns):
                if dst_idx == src_idx or dst.collapsed or dst.top_cheated or dst.is_empty:
                    continue
                if dst.cards[-1] != bottom + 1:
                    moves.append(
                        MolekMove(
                            src_col=src_idx,
                            card_idx=n - 1,
                            dst_col=dst_idx,
                            is_cheat=True,
                        )
                    )

        return moves
