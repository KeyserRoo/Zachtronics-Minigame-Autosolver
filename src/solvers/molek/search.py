"""Fast weighted A* solver for MOLEK-SYNTEZ Solitaire (supporting strategic cheating)."""

from __future__ import annotations

import heapq
import threading
from dataclasses import dataclass

from solvers.molek.game import MolekMove, MolekState


@dataclass(frozen=True)
class MolekSolveResult:
    solved: bool
    moves: tuple[MolekMove, ...]
    states_expanded: int
    interrupted: bool = False


def heuristic(state: MolekState) -> int:
    """Estimate remaining moves to collapse all 4 `T..6` stacks."""
    if state.is_won():
        return 0

    collapsed = state.collapsed_count()
    remaining_stacks = 4 - collapsed

    disorder = 0
    t_progress = 0
    empty_cols = 0
    cheated_penalty = 0

    for col in state.columns:
        if col.collapsed:
            continue
        if col.is_empty:
            empty_cols += 1
            continue

        cards = col.cards
        n = len(cards)

        # Count T-anchored descending prefix from row 0 (progress toward collapsing this column)
        prefix = 0
        if cards[0] == 8:  # T at top
            prefix = 1
            limit = n - 1 if col.top_cheated else n
            while prefix < limit and cards[prefix] == 8 - prefix:
                prefix += 1
            t_progress += prefix

        # Count disorder breaks (adjacent pairs not descending by 1)
        limit_pairs = n - 2 if col.top_cheated else n - 1
        for i in range(limit_pairs):
            if cards[i + 1] != cards[i] - 1:
                disorder += 1

        if col.top_cheated:
            cheated_penalty += 3
            if prefix >= 2:
                cheated_penalty += 2

    score = (
        remaining_stacks * 12
        + disorder * 3
        + cheated_penalty
        - t_progress * 2
        - empty_cols * 3
    )
    return max(1, score)


def solve_molek(
    initial_state: MolekState,
    *,
    max_states: int = 80_000,
    weight: float = 2.5,
    stop_event: threading.Event | None = None,
) -> MolekSolveResult:
    """Find a winning sequence of moves (including legal cheats) via weighted A*."""
    start = initial_state.normalize()
    if start.is_won():
        return MolekSolveResult(solved=True, moves=(), states_expanded=0)

    parents: list[tuple[int, MolekMove | None]] = [(-1, None)]
    states: list[MolekState] = [start]

    start_key = start.canonical_key()
    best_g: dict[object, int] = {start_key: 0}

    h0 = heuristic(start)
    heap: list[tuple[float, int, int, int, int]] = [(weight * h0, h0, 0, 0, 0)]
    counter = 1
    expanded = 0

    while heap and expanded < max_states:
        if stop_event is not None and (expanded & 255) == 0 and stop_event.is_set():
            return MolekSolveResult(
                solved=False,
                moves=(),
                states_expanded=expanded,
                interrupted=True,
            )

        _f, _h, _tie, g, node_id = heapq.heappop(heap)
        state = states[node_id]

        key = state.canonical_key()
        if g > best_g.get(key, g):
            continue

        expanded += 1
        next_g = g + 1

        for move in state.generate_moves():
            nxt = state.apply_move(move)
            if nxt.is_won():
                path: list[MolekMove] = [move]
                cur = node_id
                while cur != 0:
                    p_id, p_move = parents[cur]
                    assert p_move is not None
                    path.append(p_move)
                    cur = p_id
                path.reverse()
                return MolekSolveResult(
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

    return MolekSolveResult(solved=False, moves=(), states_expanded=expanded)
