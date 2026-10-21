from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from controller import SolverController


class BaseSolver(ABC):
    """Base interface for an isolated Zachtronics minigame solver."""

    @property
    @abstractmethod
    def key(self) -> str:
        """Short CLI identifier (e.g., 'shenzhen')."""

    @property
    @abstractmethod
    def game_title(self) -> str:
        """Parent Zachtronics game title (e.g., 'SHENZHEN I/O')."""

    @property
    @abstractmethod
    def minigame_name(self) -> str:
        """Minigame title (e.g., 'Shenzhen Solitaire')."""

    @property
    def display_name(self) -> str:
        return f"{self.game_title} — {self.minigame_name}"

    @property
    def window_patterns(self) -> tuple[str, ...]:
        """Lowercase substrings matching the macOS application/window name."""
        return (self.game_title.lower(),)

    @abstractmethod
    def solve_once(
        self,
        controller: SolverController,
        stop_event: threading.Event,
        on_tick: Callable[[float], None] | None = None,
    ) -> bool:
        """Execute a single full game solve.

        Returns True if the game was solved, or False if interrupted via stop_event.
        """
