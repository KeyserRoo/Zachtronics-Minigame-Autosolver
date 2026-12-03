from __future__ import annotations

from solvers.base import BaseSolver
from solvers.molek import MolekSolitaireSolver
from solvers.shenzhen import ShenzhenSolitaireSolver
from solvers.sigmar import SigmarsGardenSolver

# Explicit closed list of supported Zachtronics minigame solvers
SOLVERS: tuple[BaseSolver, ...] = (
    ShenzhenSolitaireSolver(),
    SigmarsGardenSolver(),
    MolekSolitaireSolver(),
)
