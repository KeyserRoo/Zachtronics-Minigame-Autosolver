"""Multi-alpha beam search for U.V.S. Nirmana — Eternal Solitaire."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from solvers.uvs.game import NUM_PITS, EternalState, apply_move


@dataclass(frozen=True)
class EternalSearchResult:
    """Result returned by `solve_eternal`."""

    solved: bool
    moves: tuple[int, ...]
    expected_score: int
    states_expanded: int
    interrupted: bool = False


def _chain_cluster_score(counts: tuple[int, ...]) -> float:
    """Score adjacent 2/3-seed setups that enable high-value counter-clockwise +4/+9 chains."""
    cluster = 0.0
    for i in range(NUM_PITS):
        c = counts[i]
        if c == 3:
            cluster += 0.9
            prev = counts[(i - 1) % NUM_PITS]
            if prev == 3:
                cluster += 1.5
            elif prev == 2:
                cluster += 0.6
        elif c == 2:
            cluster += 0.35
            if counts[(i - 1) % NUM_PITS] == 3:
                cluster += 0.6
    return cluster


def _beam_eval(state: EternalState, score: int, alpha: float, w_cluster: float) -> float:
    """Rank beam candidates by `score + alpha * remaining_seeds + chain_cluster`.

    With `alpha ~ 2.25..2.55` pts/seed, burning seeds on single `+2`/`+3` captures
    (`1.0 pt/seed`) is penalized while 0-point setup turns and `+9` chains (`2.3..2.8 pt/seed`)
    are preserved and expanded.
    """
    peril_pen = 0.8 if state.in_peril else 0.0
    return (
        score
        + alpha * state.total_seeds
        + w_cluster * _chain_cluster_score(state.counts)
        - peril_pen
    )


def _run_beam_pass(
    initial: EternalState,
    *,
    beam_width: int,
    alpha: float,
    w_cluster: float,
    max_depth: int,
    deadline: float,
    stop_event: threading.Event | None,
    best_win: tuple[int, tuple[int, ...]] | None,
) -> tuple[tuple[int, tuple[int, ...]] | None, int, bool]:
    """Turn-by-turn beam search optimizing `score + alpha * remaining_seeds + cluster`."""
    layer: dict[EternalState, tuple[int, tuple[int, ...]]] = {initial: (0, ())}
    expanded = 0

    for _ in range(max_depth):
        if not layer:
            break
        if stop_event is not None and stop_event.is_set():
            return best_win, expanded, True
        if best_win is not None and time.monotonic() >= deadline:
            break

        next_layer: dict[EternalState, tuple[int, tuple[int, ...]]] = {}
        for state, (sc, path) in layer.items():
            expanded += 1
            if (expanded & 255) == 0:
                if stop_event is not None and stop_event.is_set():
                    return best_win, expanded, True
                if best_win is not None and time.monotonic() >= deadline:
                    return best_win, expanded, False

            for pit in range(NUM_PITS):
                if state.counts[pit] == 0:
                    continue
                outcome = apply_move(state, pit)
                if outcome is None or outcome.lost:
                    continue

                nxt = outcome.next_state
                nsc = sc + outcome.points
                nrem = nxt.total_seeds
                if nrem == 1:
                    continue
                if nrem == 0:
                    if best_win is None or nsc > best_win[0]:
                        best_win = (nsc, path + (pit,))
                    continue
                # Upper bound: each remaining seed can yield at most 3 pts (+9 for 3 seeds).
                if best_win is not None and nsc + nrem * 3 <= best_win[0]:
                    continue

                prev = next_layer.get(nxt)
                if prev is None or nsc > prev[0]:
                    next_layer[nxt] = (nsc, path + (pit,))

        if len(next_layer) > beam_width:
            ranked = sorted(
                next_layer.items(),
                key=lambda kv: _beam_eval(kv[0], kv[1][0], alpha, w_cluster),
                reverse=True,
            )[:beam_width]
            layer = dict(ranked)
        else:
            layer = next_layer

    return best_win, expanded, False


def solve_eternal(
    initial: EternalState,
    *,
    time_budget_seconds: float = 1.6,
    stop_event: threading.Event | None = None,
) -> EternalSearchResult:
    """Solve Eternal Solitaire with multi-alpha high-score beam search.

    Runs four chain-oriented beam passes within `time_budget_seconds` (typically
    scoring 105–120+ points on 50-seed boards), with a low-alpha rescue pass if no
    solution was found yet on an unusual board.
    """
    if initial.is_won():
        return EternalSearchResult(
            solved=True,
            moves=(),
            expected_score=0,
            states_expanded=0,
        )
    if initial.total_seeds == 1:
        return EternalSearchResult(
            solved=False,
            moves=(),
            expected_score=0,
            states_expanded=0,
        )

    total_expanded = 0
    best_win: tuple[int, tuple[int, ...]] | None = None

    budget_total = max(0.1, time_budget_seconds)
    total_deadline = time.monotonic() + budget_total
    beam_configs: tuple[tuple[int, float, float, float], ...] = (
        (400, 2.25, 1.0, 0.25),
        (450, 2.45, 1.0, 0.28),
        (450, 2.55, 1.4, 0.28),
        (350, 2.35, 0.4, 0.19),
    )

    for width, alpha, w_cl, share in beam_configs:
        now = time.monotonic()
        if best_win is not None and now >= total_deadline:
            break
        pass_deadline = min(total_deadline, now + budget_total * share)
        best_win, exp, interrupted = _run_beam_pass(
            initial,
            beam_width=width,
            alpha=alpha,
            w_cluster=w_cl,
            max_depth=44,
            deadline=pass_deadline,
            stop_event=stop_event,
            best_win=best_win,
        )
        total_expanded += exp
        if interrupted:
            return EternalSearchResult(
                solved=False,
                moves=(),
                expected_score=0,
                states_expanded=total_expanded,
                interrupted=True,
            )

    # Rescue pass if high-alpha passes didn't close out an unusual low-seed board.
    if best_win is None:
        best_win, exp, interrupted = _run_beam_pass(
            initial,
            beam_width=600,
            alpha=0.8,
            w_cluster=0.0,
            max_depth=48,
            deadline=time.monotonic() + 0.6,
            stop_event=stop_event,
            best_win=None,
        )
        total_expanded += exp
        if interrupted:
            return EternalSearchResult(
                solved=False,
                moves=(),
                expected_score=0,
                states_expanded=total_expanded,
                interrupted=True,
            )

    if best_win is not None:
        return EternalSearchResult(
            solved=True,
            moves=best_win[1],
            expected_score=best_win[0],
            states_expanded=total_expanded,
        )
    return EternalSearchResult(
        solved=False,
        moves=(),
        expected_score=0,
        states_expanded=total_expanded,
    )
