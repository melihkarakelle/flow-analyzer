"""Post-processing of a flow field for display: streamlines, surface values,
slices and a coarse velocity field for particle animation."""
from __future__ import annotations

import base64

import numpy as np


def b64(a: np.ndarray, dtype=np.float32) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def _trilinear(F, P):
    """F: (C,nx,ny,nz) cell-centred, P: (M,3) grid coords (cell centres at i+0.5)."""
    _, nx, ny, nz = F.shape
    x = np.clip(P[:, 0] - 0.5, 0, nx - 1.001)
    y = np.clip(P[:, 1] - 0.5, 0, ny - 1.001)
    z = np.clip(P[:, 2] - 0.5, 0, nz - 1.001)
    i, j, k = x.astype(np.int64), y.astype(np.int64), z.astype(np.int64)
    tx, ty, tz = x - i, y - j, z - k
    out = 0
    for di, wx in ((0, 1 - tx), (1, tx)):
        for dj, wy in ((0, 1 - ty), (1, ty)):
            for dk, wz in ((0, 1 - tz), (1, tz)):
                out = out + F[:, i + di, j + dj, k + dk] * (wx * wy * wz)
    return out.T  # (M,C)


def streamlines(u, cp, solid, seeds, max_steps=900, ds=0.5):
    """Trace from seeds (M,3 grid coords). Returns points (P,3), speed (P), cp (P), counts (M)."""
    F = np.concatenate([u, cp[None]], axis=0)
    nx, ny, nz = solid.shape
    M = len(seeds)
    pos = seeds.astype(np.float64).copy()
    alive = np.ones(M, bool)
    rec = np.full((max_steps, M, 5), np.nan, dtype=np.float32)
    for step in range(max_steps):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        p = pos[idx]
        s = _trilinear(F, p)
        rec[step, idx, :3] = p
        rec[step, idx, 3] = np.linalg.norm(s[:, :3], axis=1)
        rec[step, idx, 4] = s[:, 3]
        v1 = s[:, :3]
        n1 = np.linalg.norm(v1, axis=1)
        ok = n1 > 1e-4
        mid = p + 0.5 * ds * v1 / np.maximum(n1, 1e-9)[:, None]
        v2 = _trilinear(F, mid)[:, :3]
        n2 = np.linalg.norm(v2, axis=1)
        ok &= n2 > 1e-4
        newp = p + ds * v2 / np.maximum(n2, 1e-9)[:, None]
        inside = ((newp[:, 0] > 0.5) & (newp[:, 0] < nx - 0.5) & (newp[:, 1] > 0.5) & (newp[:, 1] < ny - 0.5)
                  & (newp[:, 2] > 0.5) & (newp[:, 2] < nz - 0.5))
        ii = np.clip(newp.astype(np.int64), 0, np.array(solid.shape) - 1)
        free = ~solid[ii[:, 0], ii[:, 1], ii[:, 2]]
        ok &= inside & free
        pos[idx] = newp
        alive[idx[~ok]] = False
    valid = ~np.isnan(rec[:, :, 0])  # (steps, M), each column is a prefix
    counts = valid.sum(0)
    counts[counts < 2] = 0
    keep = valid & (counts[None] > 0)
    a = rec.transpose(1, 0, 2)[keep.T]  # line-major order
    return a[:, :3], a[:, 3], a[:, 4], counts


def seeds(mode, n, solid, pos=0.5):
    """Seed points (grid coords) at the inlet side of the body."""
    occ = np.argwhere(solid)
    lo, hi = occ.min(0), occ.max(0) + 1
    nx, ny, nz = solid.shape
    D = (hi - lo).max()
    pad = 0.12 * D
    y0, y1 = lo[1] - pad, hi[1] + pad
    z0, z1 = lo[2] - pad, hi[2] + pad
    mh = 0.35 * D
    if y1 - y0 < mh:
        m = (y0 + y1) / 2; y0, y1 = m - mh / 2, m + mh / 2
    if z1 - z0 < mh:
        m = (z0 + z1) / 2; z0, z1 = m - mh / 2, m + mh / 2
    y0, y1 = max(1, y0), min(ny - 1, y1)
    z0, z1 = max(1, z0), min(nz - 1, z1)
    x = max(1.5, lo[0] - 0.35 * D)
    if mode == "rake_v":  # vertical rake at a span station
        z = lo[2] + 0.5 + pos * (hi[2] - lo[2] - 1)
        yy = np.linspace(y0, y1, n)
        return np.stack([np.full(n, x), yy, np.full(n, z)], 1)
    if mode == "rake_h":
        y = y0 + pos * (y1 - y0)
        zz = np.linspace(z0, z1, n)
        return np.stack([np.full(n, x), np.full(n, y), zz], 1)
    hy, hz = y1 - y0, z1 - z0
    m = max(hy, hz)
    a = max(2, int(round(n * hy / m)))
    b = max(2, int(round(n * hz / m)))
    yy, zz = np.meshgrid(y0 + (np.arange(a) + 0.5) / a * hy, z0 + (np.arange(b) + 0.5) / b * hz, indexing="ij")
    return np.stack([np.full(a * b, x), yy.ravel(), zz.ravel()], 1)


def surface_values(u, cp, verts_grid, normals, h_off=1.2):
    F = np.concatenate([u, cp[None]], 0)
    s_cp = _trilinear(F, verts_grid + normals * 0.9)[:, 3]
    s_u = _trilinear(F, verts_grid + normals * h_off)[:, :3]
    return np.linalg.norm(s_u, axis=1), s_cp


def slice_planes(u, cp, solid, axis, pos):
    nx, ny, nz = solid.shape
    spd = np.linalg.norm(u, axis=0)
    if axis == "xy":
        k = int(round(pos * (nz - 1)))
        return spd[:, :, k], cp[:, :, k], solid[:, :, k], k
    if axis == "xz":
        j = int(round(pos * (ny - 1)))
        return spd[:, j, :], cp[:, j, :], solid[:, j, :], j
    i = int(round(pos * (nx - 1)))
    return spd[i], cp[i], solid[i], i


def coarse_field(u, max_n=110):
    _, nx, ny, nz = u.shape
    f = max(1, int(np.ceil(nx / max_n)))
    cx, cy, cz = nx // f, ny // f, nz // f
    v = u[:, :cx * f, :cy * f, :cz * f].reshape(3, cx, f, cy, f, cz, f).mean(axis=(2, 4, 6))
    return v, f
