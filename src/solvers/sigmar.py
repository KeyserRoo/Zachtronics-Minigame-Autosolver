from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from solvers.base import BaseSolver

if TYPE_CHECKING:
    from controller import SolverController


class SigmarsGardenSolver(BaseSolver):
    """Isolated solver for Opus Magnum — Sigmar's Garden."""

    @property
    def key(self) -> str:
        return "opus"

    @property
    def game_title(self) -> str:
        return "Opus Magnum"

    @property
    def minigame_name(self) -> str:
        return "Sigmar's Garden"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        return ("opus magnum", "lightning")

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
        on_tick: Callable[[float], None] | None = None,
    ) -> bool:
        # Stubbed at the controller level: simulates a 2-second solve
        return controller.stub_solve_once(stop_event=stop_event, on_tick=on_tick)
