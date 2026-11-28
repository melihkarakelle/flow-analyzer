"""3D lattice Boltzmann flow solver on the Apple GPU (MLX + custom Metal kernel).

* D3Q19 lattice, one fused kernel per time step (pull streaming + collision).
* Regularized BGK collision with a Smagorinsky LES model, so it stays stable at
  the Reynolds numbers of model aircraft (1e5 - 1e6).
* Half-way bounce-back walls (wall half a cell from the solid node).
* Equilibrium velocity inlet, zero-gradient outlet with a sponge layer,
  periodic side boundaries.

Forces: momentum exchange over every fluid-solid link (total force) and the
pressure acting on the wetted cell faces (pressure part); friction is the
difference.  The stored populations are post-collision values; density and
velocity are collision invariants so the macroscopic fields are read from them
directly.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .backend import mlx

C = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
], dtype=np.int64)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=np.float64)
OPP = np.array([int(np.flatnonzero((C == -C[i]).all(axis=1))[0]) for i in range(19)])
Q = 19

_KERNEL_SRC = """
    uint idx = thread_position_in_grid.x;
    const uint nx = dims[0], ny = dims[1], nz = dims[2];
    const uint N = nx * ny * nz;
    if (idx >= N) return;
    const int cx[19] = {0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0};
    const int cy[19] = {0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1};
    const int cz[19] = {0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1};
    const int op[19] = {0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17};
    const float w[19] = {1.0f/3.0f, 1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,
                         1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,
                         1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f};
    uint z = idx % nz;
    uint y = (idx / nz) % ny;
    uint x = idx / (ny * nz);
    if (solid[idx]) {
        for (int i = 0; i < 19; i++) fout[i * N + idx] = 0.0f;
        return;
    }
    if (x == 0) {
        for (int i = 0; i < 19; i++) fout[i * N + idx] = feqin[i];
        return;
    }
    float f[19];
    for (int i = 0; i < 19; i++) {
        int sx = int(x) - cx[i];
        int sy = (int(y) - cy[i] + int(ny)) % int(ny);
        int sz = (int(z) - cz[i] + int(nz)) % int(nz);
        if (sx > int(nx) - 1) sx = int(nx) - 1;
        uint s = (uint(sx) * ny + uint(sy)) * nz + uint(sz);
        f[i] = solid[s] ? fin[op[i] * N + idx] : fin[i * N + s];
    }
    float rho = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    for (int i = 0; i < 19; i++) {
        rho += f[i]; ux += cx[i] * f[i]; uy += cy[i] * f[i]; uz += cz[i] * f[i];
    }
    float inv = 1.0f / rho;
    ux *= inv; uy *= inv; uz *= inv;
    float usq = ux * ux + uy * uy + uz * uz;
    float feq[19];
    float pxx = 0, pyy = 0, pzz = 0, pxy = 0, pxz = 0, pyz = 0;
    for (int i = 0; i < 19; i++) {
        float cu = cx[i] * ux + cy[i] * uy + cz[i] * uz;
        feq[i] = w[i] * rho * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * usq);
        float ne = f[i] - feq[i];
        pxx += cx[i] * cx[i] * ne; pyy += cy[i] * cy[i] * ne; pzz += cz[i] * cz[i] * ne;
        pxy += cx[i] * cy[i] * ne; pxz += cx[i] * cz[i] * ne; pyz += cy[i] * cz[i] * ne;
    }
    float pmag = sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0f * (pxy * pxy + pxz * pxz + pyz * pyz));
    float t0 = tau0[x];
    float tau = 0.5f * (t0 + sqrt(t0 * t0 + params[0] * pmag * inv));
    float omf = 1.0f - 1.0f / tau;
    float tr = (pxx + pyy + pzz) * (1.0f / 3.0f);
    for (int i = 0; i < 19; i++) {
        float qp = cx[i] * cx[i] * pxx + cy[i] * cy[i] * pyy + cz[i] * cz[i] * pzz - tr
                 + 2.0f * (cx[i] * cy[i] * pxy + cx[i] * cz[i] * pxz + cy[i] * cz[i] * pyz);
        // split into deviatoric (shear, LES-relaxed) and bulk parts; the bulk part is
        // relaxed separately (params[1] = 1 - 1/tau_bulk) to damp acoustic noise
        float c2 = float(cx[i] * cx[i] + cy[i] * cy[i] + cz[i] * cz[i]);
        float bp = tr * (c2 - 1.0f);
        float fo = feq[i] + 4.5f * w[i] * (omf * (qp - bp) + params[1] * bp);
        float sg = sigma[x];
        fout[i * N + idx] = sg > 0.0f ? fo + sg * (feqin[i] - fo) : fo;
    }
"""

_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        mx = mlx()
        _kernel = mx.fast.metal_kernel(
            name="lbm_d3q19_rbgk_les",
            input_names=["fin", "solid", "tau0", "feqin", "dims", "params", "sigma"],
            output_names=["fout"],
            source=_KERNEL_SRC,
        )
    return _kernel


def feq_np(rho, u):
    cu = C @ np.asarray(u, dtype=np.float64)
    usq = float(np.dot(u, u))
    return W * rho * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * usq)


class LBM:
    """Lattice state for one case; all large arrays live on the GPU."""

    def __init__(self, solid: np.ndarray, u_lb: float, tau0: float, cs: float = 0.16,
                 sponge: int = 16, tau_bulk: float = 1.0):
        mx = mlx()
        if mx is None:
            raise RuntimeError("MLX (Apple GPU) is not available")
        self.mx = mx
        self.shape = tuple(int(s) for s in solid.shape)
        nx, ny, nz = self.shape
        self.N = nx * ny * nz
        self.u_lb = float(u_lb)
        self.tau0 = float(tau0)
        self.cs = float(cs)
        self.step_count = 0
        self.solid_np = solid.astype(bool)
        # keep inlet / outlet planes free
        self.solid_np[0] = False
        self.solid_np[-1] = False

        tau = np.full(nx, tau0, dtype=np.float32)
        sig = np.zeros(nx, dtype=np.float32)
        sp = min(sponge, nx // 4)
        if sp > 0:
            ramp = (np.arange(sp, dtype=np.float32) + 1) / sp
            tau[nx - sp:] = tau0 + 0.45 * ramp ** 2
            sig[nx - sp:] = 0.2 * ramp ** 2
        si = min(max(4, sponge // 2), nx // 8)
        if si > 0:  # absorbing layer behind the inlet (acoustic waves from the impulsive start)
            ramp = 1.0 - np.arange(si, dtype=np.float32) / si
            sig[1:1 + si] = np.maximum(sig[1:1 + si], 0.2 * ramp ** 2)
        self.tau = mx.array(tau)
        self.sigma = mx.array(sig)
        self.solid = mx.array(self.solid_np.reshape(-1).astype(np.uint8))
        self.dims = mx.array(np.array([nx, ny, nz], dtype=np.uint32))
        self.tau_bulk = float(tau_bulk)
        self.params = mx.array(np.array([18.0 * math.sqrt(2.0) * cs * cs, 1.0 - 1.0 / tau_bulk], dtype=np.float32))
        fin = feq_np(1.0, (u_lb, 0.0, 0.0)).astype(np.float32)
        self.feqin = mx.array(fin)
        # initial state: uniform flow everywhere (solid cells are ignored by the kernel)
        fluid = (1 - self.solid.astype(mx.float32))[None]
        self.f = (mx.broadcast_to(self.feqin[:, None], (Q, self.N)) * fluid).reshape(-1)
        mx.eval(self.f)
        self._kernel = _get_kernel()
        self._build_force_masks()
        self.u_mean = None
        self.rho_mean = None

    # ------------------------------------------------------------------
    def _build_force_masks(self):
        mx = self.mx
        s = self.solid_np
        fluid = ~s
        # link_i(x): fluid x whose pull source x - c_i is solid (x clamped like the kernel)
        idx_list = []
        dirs = []
        for i in range(1, Q):
            src_solid = np.roll(s, shift=tuple(C[i]), axis=(0, 1, 2))
            if C[i, 0] == 1:
                src_solid[0] = False
            if C[i, 0] == -1:
                src_solid[-1] = s[-1]
            link = fluid & src_solid
            link[0] = False
            flat = np.flatnonzero(link.reshape(-1))
            if flat.size:
                # population read back is the opposite direction at the same cell
                idx_list.append(OPP[i] * self.N + flat)
                dirs.append(np.repeat(C[i][None, :], flat.size, axis=0))
        if idx_list:
            self.link_idx = mx.array(np.concatenate(idx_list).astype(np.uint32))
            self.link_c = mx.array(np.concatenate(dirs).astype(np.float32))
            self.n_links = int(sum(a.size for a in idx_list))
        else:
            self.link_idx = None
            self.n_links = 0
        # pressure force: fluid cells with solid face neighbours, summed body normal
        n = np.zeros((3,) + s.shape, dtype=np.float32)
        for ax in range(3):
            for sgn in (1, -1):
                nb_solid = np.roll(s, shift=sgn, axis=ax)
                if ax == 0:
                    nb_solid[0 if sgn == 1 else -1] = False
                n[ax] += np.where(fluid & nb_solid, sgn, 0).astype(np.float32)
        cells = np.flatnonzero(np.abs(n).sum(axis=0).reshape(-1) > 0)
        self.p_idx = mx.array(cells.astype(np.uint32))
        self.p_n = mx.array(n.reshape(3, -1)[:, cells].T.copy())
        self.wet_cells = int(cells.size)

    # ------------------------------------------------------------------
    def run(self, n: int):
        mx = self.mx
        f = self.f
        for k in range(n):
            if k and k % 8 == 0:
                mx.eval(f)  # keep the lazy graph short (bounded memory)
            f = self._kernel(
                inputs=[f, self.solid, self.tau, self.feqin, self.dims, self.params, self.sigma],
                grid=(self.N, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(Q * self.N,)], output_dtypes=[mx.float32],
            )[0]
        mx.eval(f)
        self.f = f
        self.step_count += n

    def _fq(self):
        return self.f.reshape(Q, self.N)

    def macros(self):
        """rho (N,), u (3,N) in lattice units."""
        mx = self.mx
        f = self._fq()
        rho = mx.sum(f, axis=0)
        cm = mx.array(C.T.astype(np.float32))
        u = mx.matmul(cm, f) / mx.maximum(rho, 1e-6)[None]
        solid = self.solid.astype(mx.bool_)
        u = mx.where(solid[None], 0.0, u)
        rho = mx.where(solid, 1.0, rho)
        return rho, u

    def forces(self):
        """(total[3], pressure[3]) body forces in lattice units."""
        mx = self.mx
        total = mx.zeros((3,))
        if self.link_idx is not None:
            vals = mx.take(self.f, self.link_idx)
            total = -2.0 * mx.sum(self.link_c * vals[:, None], axis=0)
        f = self._fq()
        rho_w = mx.sum(mx.take(f, self.p_idx, axis=1), axis=0)
        p = (rho_w - 1.0) * (1.0 / 3.0)
        pres = -mx.sum(self.p_n * p[:, None], axis=0)
        mx.eval(total, pres)
        return np.array(total, dtype=np.float64), np.array(pres, dtype=np.float64)

    def update_mean(self, alpha: float):
        mx = self.mx
        rho, u = self.macros()
        if self.u_mean is None or alpha >= 1.0:
            self.u_mean, self.rho_mean = u, rho
        else:
            self.u_mean = self.u_mean * (1 - alpha) + u * alpha
            self.rho_mean = self.rho_mean * (1 - alpha) + rho * alpha
        mx.eval(self.u_mean, self.rho_mean)

    def fields_np(self, mean: bool = True):
        """u (3,nx,ny,nz) normalised by U_inf and cp (nx,ny,nz), numpy float32."""
        if mean and self.u_mean is not None:
            u, rho = self.u_mean, self.rho_mean
        else:
            rho, u = self.macros()
        mx = self.mx
        cp = (rho - 1.0) * (1.0 / 3.0) / (0.5 * self.u_lb ** 2)
        un = u * (1.0 / self.u_lb)
        mx.eval(un, cp)
        return (np.array(un, dtype=np.float32).reshape((3,) + self.shape),
                np.array(cp, dtype=np.float32).reshape(self.shape))

    def finite(self) -> bool:
        mx = self.mx
        s = mx.sum(self.f[:: 997])
        mx.eval(s)
        return bool(np.isfinite(float(s.item())))


def benchmark(shape=(160, 80, 80), steps=50):
    nx, ny, nz = shape
    X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    s = (X - nx * 0.3) ** 2 + (Y - ny / 2) ** 2 + (Z - nz / 2) ** 2 < (ny * 0.12) ** 2
    solver = LBM(s, 0.05, 0.5001)
    solver.run(5)
    t = time.perf_counter()
    solver.run(steps)
    dt = time.perf_counter() - t
    cells = nx * ny * nz
    return {"cells": cells, "ms_per_step": round(1000 * dt / steps, 2),
            "mlups": round(cells * steps / dt / 1e6, 1), "finite": solver.finite()}
