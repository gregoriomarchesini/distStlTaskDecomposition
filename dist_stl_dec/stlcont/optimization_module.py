import numpy as np
import casadi as ca
from ..stl import geometry as pc
from abc import ABC, abstractmethod

from ..stl.dynamics  import DynamicalModel


class ImpactSolver(ABC):
    """
    Solves the linear program  min/max Lg@u  s.t.  A_u@u <= b_u  over the (bounded) input polytope of a dynamical model.

    The optimum of a linear program over a polytope is attained at one of its vertices. The vertices of the input polytope are
    computed once, so each call reduces to a product between a small matrix and a vector, instead of the solution of a LP.
    """

    def __init__(self, model : DynamicalModel) -> None :
        self._model    = model
        A_u            = np.asarray(model.input_constraints_A, dtype=float)
        b_u            = np.asarray(model.input_constraints_b, dtype=float).reshape(-1)
        vertices       = pc.extreme(pc.Polytope(A_u, b_u))
        if vertices is None or len(vertices) == 0 :
            raise ValueError("The input constraints of the model must define a bounded polytope with at least one vertex.")
        self._vertices = np.asarray(vertices, dtype=float) # (number of vertices, input dimension)

    @property
    def vertices(self) -> np.ndarray :
        return self._vertices

    @abstractmethod
    def _select(self, values: np.ndarray) -> int :
        """Index of the optimal vertex given the values of Lg@vertex"""
        pass

    def compute(self, Lg:np.ndarray) -> ca.DM:
        """Returns the optimal input (as a column) for the given Lg"""
        values = self._vertices @ np.asarray(Lg, dtype=float).reshape(-1)
        return ca.DM(self._vertices[self._select(values)])


class BestImpactSolver(ImpactSolver):
    """argmax_u Lg@u  s.t. A_u@u <= b_u"""
    def _select(self, values: np.ndarray) -> int :
        return int(np.argmax(values))


class WorseImpactSolver(ImpactSolver):
    """argmin_u Lg@u  s.t. A_u@u <= b_u"""
    def _select(self, values: np.ndarray) -> int :
        return int(np.argmin(values))
