"""
Minimal H-polytope {x : A x <= b}, covering what the package needs: construction with normalized rows, membership,
vertex enumeration and plotting. It replaces the `polytope` package (whose installation is fragile across numpy/python
versions) with plain numpy/scipy.

The row normalization and the 2D vertex enumeration follow the same steps as `polytope` (v0.2.5), so the vertices are
produced in the same order and with the same values as before.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection

ABS_TOL = 1e-7


class Polytope:
    """Polytope {x : A x <= b}. The rows of A (and b accordingly) are normalized to unit norm"""

    def __init__(self, A: np.ndarray, b: np.ndarray, normalize: bool = True) -> None:
        A = np.atleast_2d(np.asarray(A, dtype=float))
        self.A = A.copy()
        self.b = np.asarray(b, dtype=float).flatten()
        if self.A.shape[0] != self.b.size:
            raise ValueError(f"A has {self.A.shape[0]} rows but b has {self.b.size} entries.")
        if A.size > 0 and normalize:
            norm = np.sqrt(np.sum(A * A, 1)).flatten()
            keep = np.nonzero(norm > 1e-10)[0]
            self.A, self.b, norm = self.A[keep, :], self.b[keep], norm[keep]
            mult = 1 / norm
            for i in range(self.A.shape[0]):
                self.A[i, :] = self.A[i, :] * mult[i]
            self.b = self.b.flatten() * mult
        self._vertices = None

    @property
    def dim(self) -> int:
        return self.A.shape[1]

    def copy(self) -> "Polytope":
        return Polytope(self.A.copy(), self.b.copy())

    def contains(self, points: np.ndarray, abs_tol: float = ABS_TOL) -> np.ndarray:
        """Points given as columns. Returns a boolean per point (the boundary is included up to abs_tol)"""
        return np.all(self.A.dot(points) - self.b[:, np.newaxis] < abs_tol, axis=0)

    def __contains__(self, point) -> bool:
        return bool(self.contains(np.asarray(point, dtype=float).reshape(-1, 1))[0])

    def chebyshev_center(self) -> tuple[np.ndarray, float]:
        """Center and radius of the largest ball inside the polytope"""
        norms  = np.linalg.norm(self.A, axis=1)
        cost   = np.zeros(self.dim + 1)
        cost[-1] = -1.  # maximize the radius
        result = linprog(cost, A_ub=np.hstack([self.A, norms[:, None]]), b_ub=self.b,
                         bounds=[(None, None)] * self.dim + [(0, None)], method="highs")
        if result.status != 0:
            raise ValueError("The polytope is empty or unbounded.")
        return result.x[:-1], float(result.x[-1])

    def vertices(self) -> np.ndarray:
        """Vertices (number of vertices, dim) of a bounded, full dimensional polytope"""
        if self._vertices is None:
            self._vertices = _vertices(self)
        return self._vertices

    def plot(self, ax=None, color="tab:blue", alpha=0.3, **kwargs):
        import matplotlib.pyplot as plt
        if self.dim != 2:
            raise ValueError("Only 2D polytopes can be plotted.")
        ax = plt.gca() if ax is None else ax
        vertices = self.vertices()
        center   = vertices.mean(axis=0)
        order    = np.argsort(np.arctan2(*(vertices - center).T[::-1]))
        ax.fill(*vertices[order].T, color=color, alpha=alpha, **kwargs)
        return ax

    def __repr__(self) -> str:
        return f"Polytope(A={self.A.tolist()}, b={self.b.tolist()})"


def extreme(polytope: Polytope) -> np.ndarray:
    """Vertices (number of vertices, dim) of a bounded polytope"""
    return polytope.vertices()


def _vertices(polytope: Polytope) -> np.ndarray:
    center, radius = polytope.chebyshev_center()
    if radius <= 1e-10:
        raise ValueError("The polytope is not full dimensional.")
    try:
        intersection = HalfspaceIntersection(np.hstack([polytope.A, -polytope.b[:, None]]), center)
    except Exception as error:
        raise ValueError("The vertices of the polytope could not be computed. Make sure that the polytope is bounded.") from error
    vertices = intersection.intersections
    if not np.all(np.isfinite(vertices)):
        raise ValueError("The polytope is unbounded.")

    if polytope.dim != 2:
        # remove the duplicates of degenerate vertices
        return np.unique(np.round(vertices, 12), axis=0)

    # 2D : non redundant hyperplanes (active at two vertices), then consecutive hyperplanes intersected in order of angle
    active  = np.abs(vertices @ polytope.A.T - polytope.b) < 1e-9
    keep    = np.nonzero(active.sum(axis=0) >= 2)[0]
    A, b    = polytope.A[keep], polytope.b[keep].copy()
    if len(b) > 3:
        # bit-level reproduction of `polytope.reduce` (it adds and removes a slack of 0.1 on b and normalizes again),
        # so that the vertices are exactly the ones of the original implementation
        b = (b + 0.1) - 0.1
    reduced = Polytope(A, b)
    A, b    = reduced.A, reduced.b
    order   = np.argsort(np.angle(A[:, 0] + 1j * A[:, 1]))
    order   = np.hstack([order, order[0]])
    return np.array([np.linalg.solve(np.vstack([A[order[k]], A[order[k + 1]]]), np.hstack([b[order[k]], b[order[k + 1]]]))
                     for k in range(len(A))])
