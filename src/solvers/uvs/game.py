"""Pure game rules and state transitions for U.V.S. Nirmana — Eternal Solitaire."""

from __future__ import annotations

from dataclasses import dataclass

NUM_PITS = 12
INITIAL_SEED_TOTAL = 50


@dataclass(frozen=True)
class EternalState:
    """Immutable 12-pit circular board state + peril flag.

    Pit indices run clockwise starting at 11:30 (`k = 0`) through 10:30 (`k = 11`).
    """

    counts: tuple[int, ...]
    in_peril: bool = False

    def __post_init__(self) -> None:
        if len(self.counts) != NUM_PITS:
            raise ValueError(f"Expected {NUM_PITS} pit counts, got {len(self.counts)}")
        if any(c < 0 for c in self.counts):
            raise ValueError(f"Pit counts must be non-negative: {self.counts}")

    @property
    def total_seeds(self) -> int:
        return sum(self.counts)

    def is_won(self) -> bool:
        return self.total_seeds == 0

    def legal_pits(self) -> tuple[int, ...]:
        return tuple(i for i, c in enumerate(self.counts) if c > 0)


@dataclass(frozen=True)
class MoveOutcome:
    """Result of sowing all seeds from a single pit."""

    source_pit: int
    sow_pits: tuple[int, ...]
    capture_pits: tuple[int, ...]
    points: int
    next_state: EternalState
    lost: bool

    @property
    def scored(self) -> bool:
        return self.points > 0


def apply_move(state: EternalState, pit: int) -> MoveOutcome | None:
    """Apply sowing from `pit` clockwise, depositing 1 seed into each consecutive pit.

    Rules confirmed from U.V.S. Nirmana — Eternal Solitaire:
    - Pick up all `n` seeds from `pit` (`n > 0`).
    - Sow clockwise placing 1 seed per pit: `(pit + 1) % 12`, ..., `(pit + n) % 12`.
      When `n >= 12`, wrapping around deposits a seed back into `pit` itself.
    - If the last seed lands in a pit whose resulting count is 2 or 3:
      remove those seeds for `+2` or `+3` points, then continue counter-clockwise
      removing adjacent pits with count 2 or 3 for `+4` (`2²`) or `+9` (`3²`) points
      until hitting a pit whose count is neither 2 nor 3.
    - Scoring exits peril (`in_peril = False`).
    - Failing to score while not in peril enters peril (`in_peril = True`).
    - Failing to score while already in peril loses the game (`lost = True`).
    """
    if not (0 <= pit < NUM_PITS):
        return None
    seeds = state.counts[pit]
    if seeds <= 0:
        return None

    arr = list(state.counts)
    arr[pit] = 0

    sow_pits: list[int] = []
    pos = pit
    for _ in range(seeds):
        pos = (pos + 1) % NUM_PITS
        arr[pos] += 1
        sow_pits.append(pos)

    capture_pits: list[int] = []
    points = 0
    if arr[pos] in (2, 3):
        points += arr[pos]
        arr[pos] = 0
        capture_pits.append(pos)

        cur = (pos - 1) % NUM_PITS
        while arr[cur] in (2, 3):
            points += arr[cur] * arr[cur]
            arr[cur] = 0
            capture_pits.append(cur)
            cur = (cur - 1) % NUM_PITS

    if points > 0:
        next_state = EternalState(counts=tuple(arr), in_peril=False)
        return MoveOutcome(
            source_pit=pit,
            sow_pits=tuple(sow_pits),
            capture_pits=tuple(capture_pits),
            points=points,
            next_state=next_state,
            lost=False,
        )

    lost = state.in_peril
    next_state = EternalState(counts=tuple(arr), in_peril=True)
    return MoveOutcome(
        source_pit=pit,
        sow_pits=tuple(sow_pits),
        capture_pits=(),
        points=0,
        next_state=next_state,
        lost=lost,
    )
