"""Triangle mesh -> solid voxel mask.

The surface is sampled densely (spacing h/3) to mark a shell of cells; the
exterior is then flood-filled from the domain boundary.  Everything that is not
reachable from outside is solid.  This works for meshes that are not watertight
as long as their holes are smaller than a cell, and keeps thin parts (wing
skins, plates) as at least one solid cell.
"""
from __future__ import annotations

import math

import numpy as np

from .backend import mlx


def surface_shell(tris: np.ndarray, origin, h: float, shape) -> np.ndarray:
    """tris: (T,3,3) world coordinates. Returns bool (nx,ny,nz) shell mask."""
    nx, ny, nz = shape
    g = (tris - np.asarray(origin, dtype=np.float64)) / h  # grid units
    a = g[:, 0]
    e1 = g[:, 1] - a
    e2 = g[:, 2] - a
    lmax = np.maximum.reduce([np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1),
                              np.linalg.norm(e1 - e2, axis=1)])
    n = np.maximum(1, np.ceil(lmax * 3.0)).astype(np.int64)
    shell = np.zeros(nx * ny * nz, dtype=bool)
    # group triangles by subdivision count so each group is one vectorised op
    order = np.argsort(n)
    n_sorted = n[order]
    bounds = np.flatnonzero(np.diff(n_sorted)) + 1
    for grp in np.split(order, bounds):
        if grp.size == 0:
            continue
        k = int(n[grp[0]])
        s, t = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = (s + t) <= k
        bs = (s[m] / k)[None, :, None]
        bt = (t[m] / k)[None, :, None]
        # chunk to bound memory
        step = max(1, 4_000_000 // max(1, bs.shape[1]))
        for i in range(0, grp.size, step):
            gi = grp[i:i + step]
            p = a[gi][:, None, :] + e1[gi][:, None, :] * bs + e2[gi][:, None, :] * bt
            p = np.floor(p.reshape(-1, 3)).astype(np.int64)
            ok = (p[:, 0] >= 0) & (p[:, 0] < nx) & (p[:, 1] >= 0) & (p[:, 1] < ny) & (p[:, 2] >= 0) & (p[:, 2] < nz)
            p = p[ok]
            shell[(p[:, 0] * ny + p[:, 1]) * nz + p[:, 2]] = True
    return shell.reshape(nx, ny, nz)


def flood_exterior(shell: np.ndarray) -> np.ndarray:
    """6-connected flood fill of the non-shell region from the domain faces."""
    mx = mlx()
    free = ~shell
    ext = np.zeros_like(shell)
    ext[0, :, :] = ext[-1, :, :] = True
    ext[:, 0, :] = ext[:, -1, :] = True
    ext[:, :, 0] = ext[:, :, -1] = True
    ext &= free
    if mx is not None:
        e = mx.array(ext)
        fr = mx.array(free)

        def grow(e):
            n = e
            n = n | mx.pad(e[1:], [(0, 1), (0, 0), (0, 0)]) | mx.pad(e[:-1], [(1, 0), (0, 0), (0, 0)])
            n = n | mx.pad(e[:, 1:], [(0, 0), (0, 1), (0, 0)]) | mx.pad(e[:, :-1], [(0, 0), (1, 0), (0, 0)])
            n = n | mx.pad(e[:, :, 1:], [(0, 0), (0, 0), (0, 1)]) | mx.pad(e[:, :, :-1], [(0, 0), (0, 0), (1, 0)])
            return n & fr

        grow_c = mx.compile(grow)
        prev = -1
        while True:
            for _ in range(16):
                e = grow_c(e)
            cnt = int(mx.sum(e).item())
            if cnt == prev:
                break
            prev = cnt
        return np.array(e)
    prev = -1
    while True:
        n = ext.copy()
        n[1:] |= ext[:-1]; n[:-1] |= ext[1:]
        n[:, 1:] |= ext[:, :-1]; n[:, :-1] |= ext[:, 1:]
        n[:, :, 1:] |= ext[:, :, :-1]; n[:, :, :-1] |= ext[:, :, 1:]
        n &= free
        cnt = int(n.sum())
        ext = n
        if cnt == prev:
            return ext
        prev = cnt


def is_watertight(tris: np.ndarray) -> bool:
    v = tris.reshape(-1, 3)
    scale = max(1e-12, float(np.abs(v).max()))
    key = np.round(v / scale * 1e6).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    e = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]])
    e.sort(axis=1)
    e = e[e[:, 0] != e[:, 1]]
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool(cnt.size) and bool(np.all(cnt == 2))


def parity_fill(tris: np.ndarray, origin, h: float, shape) -> np.ndarray:
    """Cell-centre inside test by ray parity along +x (needs a closed mesh)."""
    nx, ny, nz = shape
    o = np.asarray(origin, dtype=np.float64)
    g = (tris - o) / h - 0.5  # cell centres at integer coordinates
    # tiny irrational offset so rays never hit edges/vertices exactly
    g[..., 1] += 1.234567e-4 * math.pi
    g[..., 2] += 2.345678e-4 * math.e
    y, z = g[..., 1], g[..., 2]
    j0 = np.clip(np.ceil(y.min(axis=1)), 0, ny).astype(np.int64)
    j1 = np.clip(np.floor(y.max(axis=1)), -1, ny - 1).astype(np.int64)
    k0 = np.clip(np.ceil(z.min(axis=1)), 0, nz).astype(np.int64)
    k1 = np.clip(np.floor(z.max(axis=1)), -1, nz - 1).astype(np.int64)
    nj = np.maximum(0, j1 - j0 + 1)
    nk = np.maximum(0, k1 - k0 + 1)
    cnt = nj * nk
    counts = np.zeros((ny * nz, nx + 1), dtype=np.int32)
    tri_ids = np.flatnonzero(cnt)
    # process in chunks of candidate pairs
    csum = np.cumsum(cnt[tri_ids])
    start = 0
    chunk = 6_000_000
    while start < tri_ids.size:
        base = csum[start - 1] if start else 0
        stop = int(np.searchsorted(csum, base + chunk, side="right"))
        stop = max(stop, start + 1)
        ids = tri_ids[start:stop]
        c = cnt[ids]
        t = np.repeat(ids, c)
        off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        jj = j0[t] + off // nk[t]
        kk = k0[t] + off % nk[t]
        A = g[t, 0]; B = g[t, 1]; Cc = g[t, 2]
        # barycentric coordinates of (jj,kk) in the yz projection
        d = (B[:, 1] - Cc[:, 1]) * (A[:, 2] - Cc[:, 2]) + (Cc[:, 2] - B[:, 2]) * (A[:, 1] - Cc[:, 1])
        ok = np.abs(d) > 1e-14
        ds = np.where(ok, d, 1.0)
        l1 = ((B[:, 1] - Cc[:, 1]) * (kk - Cc[:, 2]) + (Cc[:, 2] - B[:, 2]) * (jj - Cc[:, 1])) / ds
        l2 = ((Cc[:, 1] - A[:, 1]) * (kk - Cc[:, 2]) + (A[:, 2] - Cc[:, 2]) * (jj - Cc[:, 1])) / ds
        l3 = 1.0 - l1 - l2
        inside = ok & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        xi = l1 * A[:, 0] + l2 * B[:, 0] + l3 * Cc[:, 0]
        xi, jj, kk = xi[inside], jj[inside], kk[inside]
        ci = np.clip(np.ceil(xi), 0, nx).astype(np.int64)
        np.add.at(counts, (jj * nz + kk, ci), 1)
        start = stop
    par = (np.cumsum(counts, axis=1)[:, :nx] % 2).astype(bool)  # (ny*nz, nx)
    return par.reshape(ny, nz, nx).transpose(2, 0, 1).copy()


def voxelize(tris: np.ndarray, origin, h: float, shape, method: str = "auto") -> np.ndarray:
    """Solid mask.  'parity' (cell centres inside a closed mesh, accurate size),
    'shell' (surface shell + exterior flood fill, robust for open meshes)."""
    if method == "auto":
        method = "parity" if is_watertight(tris) else "shell"
    if method in ("parity", "parity+shell"):
        s = parity_fill(tris, origin, h, shape)
        if s.any():
            if method == "parity+shell":
                s |= surface_shell(tris, origin, h, shape)
            return s
    shell = surface_shell(tris, origin, h, shape)
    ext = flood_exterior(shell)
    return ~ext


def mesh_volume(tris: np.ndarray) -> float:
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def mesh_area(tris: np.ndarray) -> float:
    return float(0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())


def seal_diagonals(s: np.ndarray, passes: int = 2) -> np.ndarray:
    """Make solid walls tight for D3Q19 diagonal links.

    A diagonal link from fluid cell p to p+ea+eb slips between two solid cells p+ea and p+eb
    that touch only along an edge (staircase plates).  Fill p in that case.
    """
    s = s.copy()
    for _ in range(passes):
        add = np.zeros_like(s)
        for a in range(3):
            for b in range(a + 1, 3):
                for sa in (1, -1):
                    for sb in (1, -1):
                        A = np.roll(s, -sa, axis=a)              # solid(p + sa*ea)
                        B = np.roll(s, -sb, axis=b)              # solid(p + sb*eb)
                        AB = np.roll(np.roll(s, -sa, axis=a), -sb, axis=b)
                        add |= (~s) & A & B & (~AB)
        if not add.any():
            break
        s |= add
    return s
