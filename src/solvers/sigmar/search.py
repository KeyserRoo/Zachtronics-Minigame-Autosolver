"""Fast bitmask solver for Opus Magnum — Sigmar's Garden."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from solvers.sigmar.game import (
    AIR,
    ALL_METALS,
    CARDINALS,
    EARTH,
    EMPTY,
    FIRE,
    GOLD,
    HEX_ADJ_MASK,
    MORS,
    QUICKSILVER,
    SALT,
    VITAE,
    WATER,
    SigmarBoard,
    SigmarMove,
    is_hex_free,
)


@dataclass(frozen=True)
class SigmarSolveResult:
    solved: bool
    moves: tuple[SigmarMove, ...]
    states_visited: int
    interrupted: bool = False


def solve_sigmar(
    board: SigmarBoard,
    *,
    max_states: int = 120_000,
    stop_event: threading.Event | None = None,
) -> SigmarSolveResult:
    """Find a complete clearing sequence for a Sigmar's Garden board using pruned DFS.

    Because marbles never change position, every game state is uniquely represented
    by a single 91-bit integer occupancy mask, making visited-state checks O(1).
    """
    initial_mask = board.occupied_mask()
    if initial_mask == 0:
        return SigmarSolveResult(solved=True, moves=(), states_visited=0)

    cells = board.cells

    # Precompute bitmask of hexes belonging to each marble type (for fast O(1) parity checks)
    type_masks = [0] * 14
    metal_hex: dict[int, int] = {}
    for idx, val in enumerate(cells):
        if val != EMPTY:
            bit = 1 << idx
            type_masks[val] |= bit
            if val in ALL_METALS:
                metal_hex[val] = idx

    salt_mask = type_masks[SALT]
    air_mask = type_masks[AIR]
    fire_mask = type_masks[FIRE]
    water_mask = type_masks[WATER]
    earth_mask = type_masks[EARTH]
    vitae_mask = type_masks[VITAE]
    mors_mask = type_masks[MORS]
    qs_mask = type_masks[QUICKSILVER]

    # Ordered list of metals actually present on this board
    present_metals: tuple[tuple[int, int, int], ...] = tuple(
        (m, metal_hex[m], 1 << metal_hex[m]) for m in ALL_METALS if m in metal_hex
    )

    visited: set[int] = set()
    states_visited = 0
    interrupted = False

    def _is_parity_feasible(mask: int) -> bool:
        salts = (mask & salt_mask).bit_count()
        odd = (
            ((mask & air_mask).bit_count() & 1)
            + ((mask & fire_mask).bit_count() & 1)
            + ((mask & water_mask).bit_count() & 1)
            + ((mask & earth_mask).bit_count() & 1)
        )
        return salts >= odd and ((salts - odd) & 1) == 0

    def _active_metal(mask: int) -> tuple[int, int]:
        for mtype, m_idx, m_bit in present_metals:
            if mask & m_bit:
                return (mtype, m_idx)
        return (EMPTY, -1)

    def _free_indices(mask: int) -> list[int]:
        free: list[int] = []
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            if is_hex_free(idx, mask):
                free.append(idx)
            m ^= lsb
        return free

    def _unlock_bonus(idx: int, mask: int) -> int:
        """Count blocked neighbors of `idx` (weighted higher for metals/qs/vitae/mors)."""
        adj = mask & HEX_ADJ_MASK[idx]
        score = adj.bit_count()
        if adj & (qs_mask | vitae_mask | mors_mask):
            score += 2
        return score

    def _generate_ordered_moves(mask: int) -> list[SigmarMove]:
        active_m, active_m_idx = _active_metal(mask)
        free = _free_indices(mask)

        # Group free hexes by marble type
        by_type: dict[int, list[int]] = {}
        for idx in free:
            by_type.setdefault(cells[idx], []).append(idx)

        # 1. Forced instant win/progress: if Gold is active and free, click Gold immediately!
        if active_m == GOLD and active_m_idx in by_type.get(GOLD, ()):
            return [SigmarMove(first=active_m_idx)]

        scored: list[tuple[int, SigmarMove]] = []

        # 2. Metal promotion (Quicksilver + active lower metal): highest priority
        if active_m != EMPTY and active_m != GOLD and active_m_idx in by_type.get(active_m, ()):
            m_bonus = _unlock_bonus(active_m_idx, mask)
            for q_idx in by_type.get(QUICKSILVER, ()):
                scored.append(
                    (
                        100 + m_bonus + _unlock_bonus(q_idx, mask),
                        SigmarMove(first=q_idx, second=active_m_idx),
                    )
                )

        # 3. Vitae + Mors pairs
        free_v = by_type.get(VITAE, ())
        free_m = by_type.get(MORS, ())
        if free_v and free_m:
            for vi in free_v:
                vb = _unlock_bonus(vi, mask)
                for mi in free_m:
                    scored.append(
                        (70 + vb + _unlock_bonus(mi, mask), SigmarMove(first=vi, second=mi))
                    )

        # 4. Same-element cardinal pairs (preserve Salt wildcards!)
        for ctype in CARDINALS:
            c_list = by_type.get(ctype, ())
            n = len(c_list)
            if n >= 2:
                for i in range(n):
                    bi = _unlock_bonus(c_list[i], mask)
                    for j in range(i + 1, n):
                        scored.append(
                            (
                                55 + bi + _unlock_bonus(c_list[j], mask),
                                SigmarMove(first=c_list[i], second=c_list[j]),
                            )
                        )

        # 5. Salt + Cardinal (prefer matching an odd-count cardinal, and check parity!)
        free_s = by_type.get(SALT, ())
        if free_s:
            for ctype in CARDINALS:
                c_list = by_type.get(ctype, ())
                if not c_list:
                    continue
                is_odd = bool((mask & type_masks[ctype]).bit_count() & 1)
                base_prio = 40 if is_odd else 20
                for si in free_s:
                    sb = _unlock_bonus(si, mask)
                    for ci in c_list:
                        move = SigmarMove(first=si, second=ci)
                        if _is_parity_feasible(mask ^ move.clear_mask):
                            scored.append((base_prio + sb + _unlock_bonus(ci, mask), move))

            # 6. Salt + Salt (only if remaining salts can still fix all odd cardinals)
            ns = len(free_s)
            if ns >= 2:
                for i in range(ns):
                    bi = _unlock_bonus(free_s[i], mask)
                    for j in range(i + 1, ns):
                        move = SigmarMove(first=free_s[i], second=free_s[j])
                        if _is_parity_feasible(mask ^ move.clear_mask):
                            scored.append((15 + bi + _unlock_bonus(free_s[j], mask), move))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [mv for _, mv in scored]

    # Iterative DFS stack: (mask, moves_list, next_move_idx)
    if not _is_parity_feasible(initial_mask):
        return SigmarSolveResult(solved=False, moves=(), states_visited=0)

    visited.add(initial_mask)
    stack: list[tuple[int, list[SigmarMove], int]] = [
        (initial_mask, _generate_ordered_moves(initial_mask), 0)
    ]
    path: list[SigmarMove] = []

    while stack and states_visited < max_states:
        if stop_event is not None and (states_visited & 255) == 0 and stop_event.is_set():
            interrupted = True
            break

        cur_mask, moves, idx = stack[-1]
        if idx >= len(moves):
            stack.pop()
            if path:
                path.pop()
            continue

        move = moves[idx]
        stack[-1] = (cur_mask, moves, idx + 1)

        nxt_mask = cur_mask ^ move.clear_mask
        if nxt_mask == 0:
            path.append(move)
            return SigmarSolveResult(
                solved=True,
                moves=tuple(path),
                states_visited=states_visited + 1,
            )

        if nxt_mask in visited:
            continue

        visited.add(nxt_mask)
        states_visited += 1
        path.append(move)
        stack.append((nxt_mask, _generate_ordered_moves(nxt_mask), 0))

    return SigmarSolveResult(
        solved=False,
        moves=(),
        states_visited=states_visited,
        interrupted=interrupted,
    )
