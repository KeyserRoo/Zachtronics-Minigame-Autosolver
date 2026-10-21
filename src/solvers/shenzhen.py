from __future__ import annotations

import threading
from collections.abc import Callable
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
        on_tick: Callable[[float], None] | None = None,
    ) -> bool:
        # Stubbed at the controller level: simulates a 2-second solve
        return controller.stub_solve_once(stop_event=stop_event, on_tick=on_tick)
