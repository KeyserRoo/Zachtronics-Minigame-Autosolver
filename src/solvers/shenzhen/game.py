"""Core game rules, state representation, and move generation for Shenzhen Solitaire."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

# Suit indices for numbered cards (0..26)
SUIT_BLACK = 0  # Characters (萬)
SUIT_GREEN = 1  # Bamboo
SUIT_RED = 2  # Coins / Dots

SUIT_NAMES: tuple[str, str, str] = ("B", "G", "R")
SUIT_FROM_CHAR: dict[str, int] = {"B": SUIT_BLACK, "G": SUIT_GREEN, "R": SUIT_RED}

# Special card IDs
DRAGON_RED = 27  # 中 (dragon button 0)
DRAGON_GREEN = 28  # 發 (dragon button 1)
DRAGON_WHITE = 29  # ▯ (dragon button 2)
FLOWER = 30

DRAGONS: tuple[int, int, int] = (DRAGON_RED, DRAGON_GREEN, DRAGON_WHITE)
DRAGON_LABELS: tuple[str, str, str] = ("DR", "DG", "DW")

# Free-cell sentinel values
CELL_EMPTY = -1
CELL_LOCKED_BASE = 100  # 100 + dragon_idx (0=Red, 1=Green, 2=White)

NUM_COLUMNS = 8
NUM_CELLS = 3
NUM_FOUNDATIONS = 3
TOTAL_DECK_CARDS = 40


def make_number_card(suit: int, rank: int) -> int:
    """Encode a numbered card (suit in 0..2, rank in 1..9) into card ID 0..26."""
    if not (0 <= suit <= 2 and 1 <= rank <= 9):
        raise ValueError(f"Invalid numbered card: suit={suit}, rank={rank}")
    return suit * 9 + (rank - 1)


def is_number_card(card: int) -> bool:
    return 0 <= card < 27


def is_dragon_card(card: int) -> bool:
    return DRAGON_RED <= card <= DRAGON_WHITE


def is_locked_cell(cell_val: int) -> bool:
    return cell_val >= CELL_LOCKED_BASE


def card_suit(card: int) -> int:
    return card // 9


def card_rank(card: int) -> int:
    return (card % 9) + 1


def card_to_str(card: int) -> str:
    if is_number_card(card):
        return f"{card_rank(card)}{SUIT_NAMES[card_suit(card)]}"
    if card == DRAGON_RED:
        return "DR"
    if card == DRAGON_GREEN:
        return "DG"
    if card == DRAGON_WHITE:
        return "DW"
    if card == FLOWER:
        return "F"
    if card == CELL_EMPTY:
        return ".."
    if is_locked_cell(card):
        return f"L{card - CELL_LOCKED_BASE}"
    return f"?{card}"


def str_to_card(label: str) -> int:
    s = label.strip().upper()
    if s == "DR":
        return DRAGON_RED
    if s == "DG":
        return DRAGON_GREEN
    if s == "DW":
        return DRAGON_WHITE
    if s == "F":
        return FLOWER
    if len(s) == 2 and s[0].isdigit() and s[1] in SUIT_FROM_CHAR:
        return make_number_card(SUIT_FROM_CHAR[s[1]], int(s[0]))
    raise ValueError(f"Unknown Shenzhen card label: {label!r}")


def can_stack_on(top_card: int, bottom_card: int) -> bool:
    """Return True if `top_card` can be placed directly onto `bottom_card` in a tableau column."""
    if not (is_number_card(top_card) and is_number_card(bottom_card)):
        return False
    return card_rank(top_card) == card_rank(bottom_card) - 1 and card_suit(top_card) != card_suit(
        bottom_card
    )


def is_valid_run(cards: tuple[int, ...], start_idx: int) -> bool:
    """Return True if `cards[start_idx:]` is a legally draggable substack."""
    n = len(cards)
    if start_idx >= n:
        return False
    if start_idx == n - 1:
        return True
    for i in range(start_idx, n - 1):
        if not can_stack_on(cards[i + 1], cards[i]):
            return False
    return True


def expected_full_deck_counts() -> Counter[int]:
    counts: Counter[int] = Counter()
    for card in range(27):
        counts[card] = 1
    for dragon in DRAGONS:
        counts[dragon] = 4
    counts[FLOWER] = 1
    return counts


FULL_DECK_COUNTS: Counter[int] = expected_full_deck_counts()


@dataclass(frozen=True)
class Move:
    """A single player action in Shenzhen Solitaire."""

    kind: str  # "t2t", "t2c", "c2t", "t2f", "c2f", "dragon"
    src: int  # col index (0..7), cell index (0..2), or dragon index (0..2)
    dst: int = -1  # dst col (0..7), dst cell (0..2), or foundation slot (0..2)
    card_idx: int = -1  # for "t2t": row index of top card in dragged substack

    def describe(self) -> str:
        if self.kind == "t2t":
            return f"col {self.src}[{self.card_idx}:] -> col {self.dst}"
        if self.kind == "t2c":
            return f"col {self.src} -> cell {self.dst}"
        if self.kind == "c2t":
            return f"cell {self.src} -> col {self.dst}"
        if self.kind == "t2f":
            return f"col {self.src} -> foundation {self.dst}"
        if self.kind == "c2f":
            return f"cell {self.src} -> foundation {self.dst}"
        if self.kind == "dragon":
            return f"collapse {DRAGON_LABELS[self.src]}"
        return f"{self.kind}({self.src}->{self.dst})"


@dataclass(frozen=True)
class ShenzhenState:
    """Immutable Shenzhen Solitaire board state."""

    tableau: tuple[tuple[int, ...], ...]  # 8 columns, top-to-bottom
    cells: tuple[int, int, int] = (CELL_EMPTY, CELL_EMPTY, CELL_EMPTY)
    foundations: tuple[int, int, int] = (0, 0, 0)  # top rank per suit (B, G, R)
    foundation_slots: tuple[int, int, int] = (-1, -1, -1)  # suit index per physical slot 0..2
    flower_done: bool = False

    def is_won(self) -> bool:
        return (
            self.flower_done
            and self.foundations == (9, 9, 9)
            and all(len(col) == 0 for col in self.tableau)
            and all(is_locked_cell(c) or c == CELL_EMPTY for c in self.cells)
        )

    def locked_dragon_count(self) -> int:
        return sum(1 for c in self.cells if is_locked_cell(c))

    def validate_full_deck(self) -> bool:
        """Verify that every single card of the 40-card deck is accounted for exactly once."""
        counts: Counter[int] = Counter()
        for col in self.tableau:
            counts.update(col)
        for cell in self.cells:
            if cell == CELL_EMPTY:
                continue
            if is_locked_cell(cell):
                dragon_idx = cell - CELL_LOCKED_BASE
                if not (0 <= dragon_idx <= 2):
                    return False
                counts[DRAGON_RED + dragon_idx] += 4
            else:
                counts[cell] += 1
        for suit in range(3):
            top = self.foundations[suit]
            if not (0 <= top <= 9):
                return False
            for r in range(1, top + 1):
                counts[make_number_card(suit, r)] += 1
        if self.flower_done:
            counts[FLOWER] += 1
        return counts == FULL_DECK_COUNTS

    def canonical_key(self) -> tuple[
        tuple[tuple[int, ...], ...],
        tuple[int, ...],
        tuple[int, int, int],
        bool,
    ]:
        """Symmetry-reduced hashable key (invariant to column & free-cell permutations)."""
        norm_cells = tuple(sorted(CELL_LOCKED_BASE if is_locked_cell(c) else c for c in self.cells))
        norm_tab = tuple(sorted(self.tableau))
        return (norm_tab, norm_cells, self.foundations, self.flower_done)

    def foundation_slot_for_suit(self, suit: int) -> int:
        """Return physical foundation slot (0..2) currently holding or available for `suit`."""
        for idx, s in enumerate(self.foundation_slots):
            if s == suit:
                return idx
        for idx, s in enumerate(self.foundation_slots):
            if s == -1:
                return idx
        return 0

    def apply_auto_moves(self) -> tuple[ShenzhenState, int]:
        """Apply all automatic SHENZHEN I/O moves until quiescent.

        Returns `(new_state, auto_move_count)`.
        """
        tableau = [list(col) for col in self.tableau]
        cells = list(self.cells)
        foundations = list(self.foundations)
        fslots = list(self.foundation_slots)
        flower_done = self.flower_done
        auto_count = 0

        def _can_auto_foundation(card: int) -> bool:
            if not is_number_card(card):
                return False
            suit = card_suit(card)
            rank = card_rank(card)
            if foundations[suit] != rank - 1:
                return False
            if rank <= 2:
                return True
            return min(foundations) >= rank - 1

        def _push_foundation(card: int) -> None:
            suit = card_suit(card)
            foundations[suit] += 1
            if suit not in fslots:
                for i in range(NUM_FOUNDATIONS):
                    if fslots[i] == -1:
                        fslots[i] = suit
                        break

        changed = True
        while changed:
            changed = False
            for col in tableau:
                if not col:
                    continue
                card = col[-1]
                if card == FLOWER:
                    col.pop()
                    flower_done = True
                    auto_count += 1
                    changed = True
                elif _can_auto_foundation(card):
                    col.pop()
                    _push_foundation(card)
                    auto_count += 1
                    changed = True
            for i in range(NUM_CELLS):
                card = cells[i]
                if card == CELL_EMPTY or is_locked_cell(card):
                    continue
                if card == FLOWER:
                    cells[i] = CELL_EMPTY
                    flower_done = True
                    auto_count += 1
                    changed = True
                elif _can_auto_foundation(card):
                    cells[i] = CELL_EMPTY
                    _push_foundation(card)
                    auto_count += 1
                    changed = True

        new_state = ShenzhenState(
            tableau=tuple(tuple(col) for col in tableau),
            cells=(cells[0], cells[1], cells[2]),
            foundations=(foundations[0], foundations[1], foundations[2]),
            foundation_slots=(fslots[0], fslots[1], fslots[2]),
            flower_done=flower_done,
        )
        return new_state, auto_count

    def can_collapse_dragon(self, dragon_idx: int) -> bool:
        """Return True if all 4 copies of dragon `dragon_idx` are exposed and a cell is usable."""
        card = DRAGON_RED + dragon_idx
        exposed = sum(1 for col in self.tableau if col and col[-1] == card) + sum(
            1 for c in self.cells if c == card
        )
        if exposed != 4:
            return False
        return any(c == CELL_EMPTY or c == card for c in self.cells)

    def apply_move(self, move: Move) -> tuple[ShenzhenState, int]:
        """Apply a legal player move followed by automatic moves.

        Returns `(resulting_state, auto_move_count)`.
        """
        tableau = [list(col) for col in self.tableau]
        cells = list(self.cells)
        foundations = list(self.foundations)
        fslots = list(self.foundation_slots)

        if move.kind == "t2t":
            moving = tableau[move.src][move.card_idx :]
            del tableau[move.src][move.card_idx :]
            tableau[move.dst].extend(moving)
        elif move.kind == "t2c":
            card = tableau[move.src].pop()
            cells[move.dst] = card
        elif move.kind == "c2t":
            card = cells[move.src]
            cells[move.src] = CELL_EMPTY
            tableau[move.dst].append(card)
        elif move.kind == "t2f":
            card = tableau[move.src].pop()
            suit = card_suit(card)
            foundations[suit] += 1
            if suit not in fslots:
                fslots[move.dst] = suit
        elif move.kind == "c2f":
            card = cells[move.src]
            cells[move.src] = CELL_EMPTY
            suit = card_suit(card)
            foundations[suit] += 1
            if suit not in fslots:
                fslots[move.dst] = suit
        elif move.kind == "dragon":
            dragon_card = DRAGON_RED + move.src
            for col in tableau:
                if col and col[-1] == dragon_card:
                    col.pop()
            for i in range(NUM_CELLS):
                if cells[i] == dragon_card:
                    cells[i] = CELL_EMPTY
            for i in range(NUM_CELLS):
                if cells[i] == CELL_EMPTY:
                    cells[i] = CELL_LOCKED_BASE + move.src
                    break
        else:
            raise ValueError(f"Unknown move kind: {move.kind!r}")

        after = ShenzhenState(
            tableau=tuple(tuple(col) for col in tableau),
            cells=(cells[0], cells[1], cells[2]),
            foundations=(foundations[0], foundations[1], foundations[2]),
            foundation_slots=(fslots[0], fslots[1], fslots[2]),
            flower_done=self.flower_done,
        )
        return after.apply_auto_moves()

    def generate_moves(self) -> list[Move]:
        """Generate legal, non-redundant moves from this state."""
        moves: list[Move] = []

        for d_idx in range(3):
            if self.can_collapse_dragon(d_idx):
                moves.append(Move(kind="dragon", src=d_idx))

        first_empty_col = next((i for i, col in enumerate(self.tableau) if not col), -1)
        first_empty_cell = next((i for i, c in enumerate(self.cells) if c == CELL_EMPTY), -1)

        for c_idx, col in enumerate(self.tableau):
            if not col:
                continue
            card = col[-1]
            if is_number_card(card):
                suit = card_suit(card)
                if self.foundations[suit] == card_rank(card) - 1:
                    moves.append(
                        Move(kind="t2f", src=c_idx, dst=self.foundation_slot_for_suit(suit))
                    )

        for cell_idx, card in enumerate(self.cells):
            if is_number_card(card):
                suit = card_suit(card)
                if self.foundations[suit] == card_rank(card) - 1:
                    moves.append(
                        Move(kind="c2f", src=cell_idx, dst=self.foundation_slot_for_suit(suit))
                    )

        for cell_idx, card in enumerate(self.cells):
            if card == CELL_EMPTY or is_locked_cell(card):
                continue
            for dst_col, col in enumerate(self.tableau):
                if not col:
                    if dst_col == first_empty_col:
                        moves.append(Move(kind="c2t", src=cell_idx, dst=dst_col))
                elif can_stack_on(card, col[-1]):
                    moves.append(Move(kind="c2t", src=cell_idx, dst=dst_col))

        for src_col, col in enumerate(self.tableau):
            n = len(col)
            if n == 0:
                continue

            run_top = n - 1
            while run_top > 0 and can_stack_on(col[run_top], col[run_top - 1]):
                run_top -= 1

            for card_idx in range(run_top, n):
                moving_head = col[card_idx]
                for dst_col, dcol in enumerate(self.tableau):
                    if dst_col == src_col:
                        continue
                    if not dcol:
                        if dst_col == first_empty_col and card_idx > 0:
                            moves.append(
                                Move(kind="t2t", src=src_col, dst=dst_col, card_idx=card_idx)
                            )
                    elif can_stack_on(moving_head, dcol[-1]):
                        moves.append(Move(kind="t2t", src=src_col, dst=dst_col, card_idx=card_idx))

        if first_empty_cell != -1:
            for src_col, col in enumerate(self.tableau):
                if col:
                    moves.append(Move(kind="t2c", src=src_col, dst=first_empty_cell))

        return moves
