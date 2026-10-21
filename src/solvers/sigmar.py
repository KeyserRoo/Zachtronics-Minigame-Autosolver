from __future__ import annotations

import threading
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
    ) -> bool:
        return controller.stub_solve_once(stop_event)
