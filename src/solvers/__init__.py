from __future__ import annotations

from solvers.base import BaseSolver
from solvers.shenzhen import ShenzhenSolitaireSolver
from solvers.sigmar import SigmarsGardenSolver

# Explicit closed list of supported Zachtronics minigame solvers
SOLVERS: tuple[BaseSolver, ...] = (
    ShenzhenSolitaireSolver(),
    SigmarsGardenSolver(),
)

SOLVERS_BY_KEY: dict[str, BaseSolver] = {solver.key: solver for solver in SOLVERS}


def get_solver(key: str) -> BaseSolver | None:
    return SOLVERS_BY_KEY.get(key.lower().strip())
