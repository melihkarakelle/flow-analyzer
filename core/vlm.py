"""Vortex lattice method on the cambered mean surface.

Axes (aircraft): x aft, y right span, z up.  Horseshoe vortices: bound leg on
the panel quarter chord, trailing legs to +infinity along x; control points at
the panel three-quarter chord.  Lift and moment from Kutta-Joukowski on the
bound legs, induced drag in the Trefftz plane.
"""
from __future__ import annotations

import math

import numpy as np

FOUR_PI = 4.0 * math.pi


def _seg(P, A, B, eps=1e-10):
    """Velocity at points P (M,3) from unit segments A->B (N,3): (M,N,3)."""
    r1 = P[:, None, :] - A[None]
    r2 = P[:, None, :] - B[None]
    r0 = (B - A)[None]
    cr = np.cross(r1, r2)
    cr2 = np.sum(cr * cr, axis=2)
    n1 = np.linalg.norm(r1, axis=2)
    n2 = np.linalg.norm(r2, axis=2)
    dot = np.sum(r0 * (r1 / np.maximum(n1, eps)[..., None] - r2 / np.maximum(n2, eps)[..., None]), axis=2)
    l0 = np.linalg.norm(r0, axis=2)
    core = (1e-4 * l0) ** 2
    k = np.where(cr2 > core * np.maximum(n1, n2) ** 2 * 1e-2 + 1e-20, dot / np.maximum(cr2, 1e-30), 0.0)
    return cr * (k / FOUR_PI)[..., None]


def _semi(P, A, d, eps=1e-10):
    """Semi-infinite unit vortex from A along unit direction d."""
    r = P[:, None, :] - A[None]
    nr = np.linalg.norm(r, axis=2)
    dr = np.sum(r * d[None, None, :], axis=2)
    den = nr * (nr - dr)
    cr = np.cross(np.broadcast_to(d, r.shape), r)
    k = np.where(den > 1e-12, 1.0 / np.maximum(den, 1e-30), 0.0)
    return cr * (k / FOUR_PI)[..., None]


def horseshoe(P, A, B, d=np.array([1.0, 0.0, 0.0])):
    return -_semi(P, A, d) + _seg(P, A, B) + _semi(P, B, d)


class Lattice:
    """Panel geometry.  grid: (ns+1, nc+1, 3) surface points (span x chord)."""

    def __init__(self, grid: np.ndarray, strip_info: list[dict]):
        self.grid = grid
        ns, nc = grid.shape[0] - 1, grid.shape[1] - 1
        self.ns, self.nc = ns, nc
        P00 = grid[:-1, :-1]
        P10 = grid[1:, :-1]
        P01 = grid[:-1, 1:]
        P11 = grid[1:, 1:]
        A = P00 + 0.25 * (P01 - P00)
        B = P10 + 0.25 * (P11 - P10)
        CP = 0.5 * (P00 + 0.75 * (P01 - P00) + P10 + 0.75 * (P11 - P10))
        nrm = np.cross(P11 - P00, P10 - P01)
        # stations run left tip -> right tip, chord LE -> TE: this order gives
        # normals on the upper side (inboard side on winglets)
        nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
        self.A = A.reshape(-1, 3)
        self.B = B.reshape(-1, 3)
        self.CP = CP.reshape(-1, 3)
        self.N = nrm.reshape(-1, 3)
        self.area = 0.5 * np.linalg.norm(np.cross(P11 - P00, P10 - P01), axis=2).reshape(-1)
        self.strips = strip_info
        self._aic = None

    def aic(self):
        if self._aic is None:
            V = horseshoe(self.CP, self.A, self.B)
            self._aic = np.einsum("mnk,mk->mn", V, self.N)
            self._aic_lu = None
        return self._aic

    def solve(self, vinf: np.ndarray, rhs_extra=None):
        A = self.aic()
        rhs = -self.N @ vinf
        if rhs_extra is not None:
            rhs = rhs + rhs_extra
        return np.linalg.solve(A, rhs)

    def forces(self, gamma: np.ndarray, vinf: np.ndarray, rho: float = 1.0):
        """Kutta-Joukowski force on every bound leg (N,3) and leg midpoints."""
        mid = 0.5 * (self.A + self.B)
        Vind = np.einsum("mnk,n->mk", horseshoe(mid, self.A, self.B), gamma)
        Vloc = vinf[None] + Vind
        L = self.B - self.A
        F = rho * gamma[:, None] * np.cross(Vloc, L)
        return F, mid

    def trefftz_drag(self, gamma: np.ndarray, rho: float = 1.0) -> float:
        """Induced drag from the wake trace (y,z) of the trailing legs."""
        g = gamma.reshape(self.ns, self.nc).sum(axis=1)  # strip circulation
        # wake trace points: strip edges at the trailing edge
        te = self.grid[:, -1, 1:3]  # (ns+1, 2) (y,z)
        shed = np.zeros(self.ns + 1)
        shed[1:] += g   # right leg of strip i (along +x)
        shed[:-1] -= g  # left leg of strip i
        mid = 0.5 * (te[:-1] + te[1:])
        ds = te[1:] - te[:-1]
        nrm = np.stack([-ds[:, 1], ds[:, 0]], 1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
        r = mid[:, None, :] - te[None]
        r2 = np.sum(r * r, axis=2)
        # 2D point vortex (strength shed, positive about +x): v = G/(2 pi r^2) * (-rz, ry)
        vy = -shed[None] * r[..., 1] / (2 * math.pi * np.maximum(r2, 1e-12))
        vz = shed[None] * r[..., 0] / (2 * math.pi * np.maximum(r2, 1e-12))
        wn = vy.sum(1) * nrm[:, 0] + vz.sum(1) * nrm[:, 1]
        dsl = np.linalg.norm(ds, axis=1)
        return float(-0.5 * rho * np.sum(g * wn * dsl))
