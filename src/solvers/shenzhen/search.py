"""Fast weighted A* / best-first solver for Shenzhen Solitaire."""

from __future__ import annotations

import heapq
import threading
from dataclasses import dataclass

from solvers.shenzhen.game import (
    CELL_EMPTY,
    DRAGON_RED,
    Move,
    ShenzhenState,
    can_stack_on,
    card_rank,
    card_suit,
    is_locked_cell,
    is_number_card,
)


@dataclass(frozen=True)
class SolveResult:
    solved: bool
    moves: tuple[Move, ...]
    states_expanded: int
    interrupted: bool = False


def heuristic(state: ShenzhenState) -> int:
    """Fast heuristic estimating remaining moves to clear the Shenzhen Solitaire board."""
    if state.is_won():
        return 0

    remaining_foundations = 27 - sum(state.foundations)
    remaining_flower = 0 if state.flower_done else 1
    remaining_dragons = 3 - state.locked_dragon_count()

    disorder_penalty = 0
    buried_needed_penalty = 0
    empty_cols = 0

    next_needed = (
        state.foundations[0] + 1,
        state.foundations[1] + 1,
        state.foundations[2] + 1,
    )

    for col in state.tableau:
        n = len(col)
        if n == 0:
            empty_cols += 1
            continue

        for i in range(n - 1):
            if not can_stack_on(col[i + 1], col[i]):
                disorder_penalty += 2

        for idx, card in enumerate(col):
            cards_above = n - 1 - idx
            if cards_above > 0 and is_number_card(card):
                suit = card_suit(card)
                rank = card_rank(card)
                if rank == next_needed[suit]:
                    buried_needed_penalty += cards_above * 2
                elif rank == next_needed[suit] + 1:
                    buried_needed_penalty += cards_above

    occupied_cells = sum(
        1 for c in state.cells if c != CELL_EMPTY and not is_locked_cell(c)
    )

    ready_dragons = sum(1 for d in range(3) if state.can_collapse_dragon(d))

    dragon_bury = 0
    for d in range(3):
        d_card = DRAGON_RED + d
        for col in state.tableau:
            n = len(col)
            for idx, card in enumerate(col):
                if card == d_card and idx < n - 1:
                    dragon_bury += n - 1 - idx

    score = (
        remaining_foundations * 2
        + remaining_flower * 2
        + remaining_dragons * 5
        + disorder_penalty
        + buried_needed_penalty
        + occupied_cells * 3
        + dragon_bury
        - empty_cols * 2
        - ready_dragons * 4
    )
    return max(1, score)


def solve_shenzhen(
    initial_state: ShenzhenState,
    *,
    max_states: int = 40_000,
    weight: float = 2.5,
    stop_event: threading.Event | None = None,
) -> SolveResult:
    """Find a winning sequence of player moves using weighted A* search.

    Note: `initial_state` is first normalized via `apply_auto_moves()`.
    """
    start, _ = initial_state.apply_auto_moves()
    if start.is_won():
        return SolveResult(solved=True, moves=(), states_expanded=0)

    parents: list[tuple[int, Move | None]] = [(-1, None)]
    states: list[ShenzhenState] = [start]

    start_key = start.canonical_key()
    best_g: dict[object, int] = {start_key: 0}

    h0 = heuristic(start)
    heap: list[tuple[float, int, int, int, int]] = [(weight * h0, h0, 0, 0, 0)]
    counter = 1
    expanded = 0

    while heap and expanded < max_states:
        if stop_event is not None and (expanded & 255) == 0 and stop_event.is_set():
            return SolveResult(solved=False, moves=(), states_expanded=expanded, interrupted=True)

        _f, _h, _tie, g, node_id = heapq.heappop(heap)
        state = states[node_id]

        key = state.canonical_key()
        if g > best_g.get(key, g):
            continue

        expanded += 1
        next_g = g + 1

        for move in state.generate_moves():
            nxt, _auto = state.apply_move(move)
            if nxt.is_won():
                path: list[Move] = [move]
                cur = node_id
                while cur != 0:
                    p_id, p_move = parents[cur]
                    assert p_move is not None
                    path.append(p_move)
                    cur = p_id
                path.reverse()
                return SolveResult(
                    solved=True,
                    moves=tuple(path),
                    states_expanded=expanded,
                )

            nxt_key = nxt.canonical_key()
            prev_g = best_g.get(nxt_key)
            if prev_g is not None and prev_g <= next_g:
                continue

            best_g[nxt_key] = next_g
            nxt_id = len(states)
            states.append(nxt)
            parents.append((node_id, move))

            h_val = heuristic(nxt)
            f_val = next_g + weight * h_val
            heapq.heappush(heap, (f_val, h_val, counter, next_g, nxt_id))
            counter += 1

    return SolveResult(solved=False, moves=(), states_expanded=expanded)
