from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from solvers.base import BaseSolver

if TYPE_CHECKING:
    from controller import SolverController


class ShenzhenSolitaireSolver(BaseSolver):
    """Isolated solver for SHENZHEN I/O — Shenzhen Solitaire."""

    @property
    def key(self) -> str:
        return "shenzhen"

    @property
    def game_title(self) -> str:
        return "SHENZHEN I/O"

    @property
    def minigame_name(self) -> str:
        return "Shenzhen Solitaire"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        return ("shenzhen i/o", "shenzhen")

    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
    ) -> bool:
        return controller.stub_solve_once(stop_event)
