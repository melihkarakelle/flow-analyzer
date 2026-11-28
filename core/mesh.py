"""Triangle mesh helpers: STL/OBJ reading, primitives, transforms."""
from __future__ import annotations

import math
import struct

import numpy as np


def read_stl(data: bytes) -> np.ndarray:
    """Return (T,3,3) float64 triangles from binary or ASCII STL bytes."""
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data) and n > 0:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(np.float64)
    text = data.decode("latin-1")
    vals = [line.split()[1:4] for line in text.splitlines() if line.strip().startswith("vertex")]
    v = np.array(vals, dtype=np.float64)
    return v.reshape(-1, 3, 3)


def read_obj(data: bytes) -> np.ndarray:
    verts, faces = [], []
    for line in data.decode("latin-1").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif p[0] == "f":
            idx = [int(q.split("/")[0]) for q in p[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    v = np.array(verts, dtype=np.float64)
    return v[np.array(faces, dtype=np.int64)]


def read_mesh(name: str, data: bytes) -> np.ndarray:
    n = name.lower()
    if n.endswith(".stl"):
        return read_stl(data)
    if n.endswith(".obj"):
        return read_obj(data)
    raise ValueError("Unsupported mesh format (use STL or OBJ)")


def write_stl(tris: np.ndarray, path: str, name: str = "mesh"):
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-30), 0).astype(np.float32)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"] = n
    rec["v"] = tris
    with open(path, "wb") as fh:
        fh.write(name.encode()[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        fh.write(rec.tobytes())


def rot_matrix(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def sphere(r=0.5, n_lat=32, n_lon=64) -> np.ndarray:
    th = np.linspace(0, math.pi, n_lat + 1)
    ph = np.linspace(0, 2 * math.pi, n_lon + 1)
    P = np.stack([np.outer(np.sin(th), np.cos(ph)), np.outer(np.cos(th), np.ones_like(ph)),
                  np.outer(np.sin(th), np.sin(ph))], axis=-1) * r
    tris = []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            if i > 0:
                tris.append([a, b, d])
            if i < n_lat - 1:
                tris.append([b, c, d])
    return np.array(tris)


def cylinder_z(r=0.5, length=2.0, n=64) -> np.ndarray:
    ph = np.linspace(0, 2 * math.pi, n + 1)
    tris = []
    z0, z1 = -length / 2, length / 2
    for j in range(n):
        p0 = np.array([r * math.cos(ph[j]), r * math.sin(ph[j])])
        p1 = np.array([r * math.cos(ph[j + 1]), r * math.sin(ph[j + 1])])
        a, b = [*p0, z0], [*p1, z0]
        c, d = [*p1, z1], [*p0, z1]
        tris += [[a, b, c], [a, c, d], [[0, 0, z0], b, a], [[0, 0, z1], d, c]]
    return np.array(tris, dtype=np.float64)


def bbox(tris: np.ndarray):
    v = tris.reshape(-1, 3)
    return v.min(axis=0), v.max(axis=0)


def vertex_normals(tris: np.ndarray, crease_deg: float = 35.0):
    """Per-corner normals for a triangle soup, smoothed across edges under the crease angle."""
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(fn, axis=1, keepdims=True)
    fnu = fn / np.maximum(area, 1e-30)
    v = tris.reshape(-1, 3)
    scale = max(1e-12, float(np.abs(v).max()))
    key = np.round(v / scale * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nv = inv.max() + 1
    acc = np.zeros((nv, 3))
    np.add.at(acc, inv, np.repeat(fn, 3, axis=0))
    smooth = acc[inv]
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-30)
    face = np.repeat(fnu, 3, axis=0)
    cosc = math.cos(math.radians(crease_deg))
    use = (smooth * face).sum(axis=1) > cosc
    out = np.where(use[:, None], smooth, face)
    return out.reshape(-1, 3, 3)
