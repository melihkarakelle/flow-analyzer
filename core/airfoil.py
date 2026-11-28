"""Airfoil geometry: .dat files, NACA 4/5-digit (incl. reflexed) generators,
normalisation, repanelling, camber/thickness, flap deflection, CST fit."""
from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = ROOT / "airfoils"
# large UIUC-style library on this Mac (read only); local folder wins
LIBRARY_DIRS = [LOCAL_DIR, Path.home() / "Documents/BMK_FF_Tools/airfoils/dat"]


def cosspace(n):
    return 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))


# ----------------------------------------------------------------------------
# generators
def naca4(code: str, n: int = 120) -> np.ndarray:
    m = int(code[0]) / 100
    p = int(code[1]) / 10
    t = int(code[2:]) / 100
    x = cosspace(n)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0 and p > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dy = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dy = np.zeros_like(x)
    return _from_camber_thickness(x, yc, dy, yt)


_N5_STD = {1: (0.0580, 361.40), 2: (0.1260, 51.640), 3: (0.2025, 15.957), 4: (0.2900, 6.643), 5: (0.3910, 3.230)}
_N5_REF = {2: (0.1300, 51.990, 0.000764), 3: (0.2170, 15.793, 0.00677), 4: (0.3180, 6.520, 0.0303),
           5: (0.4410, 3.191, 0.1355)}


def naca5(code: str, n: int = 120) -> np.ndarray:
    """NACA 5-digit; third digit 1 = reflexed camber line (near-zero Cm0)."""
    L = int(code[0])
    P = int(code[1])
    Qr = int(code[2])
    t = int(code[3:]) / 100
    cl_scale = (3 * L / 20) / 0.3
    x = cosspace(n)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if Qr == 0:
        r, k1 = _N5_STD[P]
        yc = np.where(x < r, k1 / 6 * (x ** 3 - 3 * r * x ** 2 + r ** 2 * (3 - r) * x), k1 * r ** 3 / 6 * (1 - x))
        dy = np.where(x < r, k1 / 6 * (3 * x ** 2 - 6 * r * x + r ** 2 * (3 - r)), -k1 * r ** 3 / 6)
    else:
        r, k1, k21 = _N5_REF[P]
        yc = np.where(x < r, k1 / 6 * ((x - r) ** 3 - k21 * (1 - r) ** 3 * x - r ** 3 * x + r ** 3),
                      k1 / 6 * (k21 * (x - r) ** 3 - k21 * (1 - r) ** 3 * x - r ** 3 * x + r ** 3))
        dy = np.where(x < r, k1 / 6 * (3 * (x - r) ** 2 - k21 * (1 - r) ** 3 - r ** 3),
                      k1 / 6 * (3 * k21 * (x - r) ** 2 - k21 * (1 - r) ** 3 - r ** 3))
    return _from_camber_thickness(x, yc * cl_scale, dy * cl_scale, yt)


def _from_camber_thickness(x, yc, dy, yt):
    th = np.arctan(dy)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    up = np.stack([xu, yu], 1)[::-1]
    lo = np.stack([xl, yl], 1)[1:]
    return np.concatenate([up, lo])


# ----------------------------------------------------------------------------
def parse_dat(text: str) -> tuple[str, np.ndarray]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    name = lines[0] if lines and not re.match(r"^[-+0-9. ]+$", lines[0]) else "airfoil"
    pts = []
    for l in lines:
        p = l.replace(",", " ").split()
        if len(p) >= 2:
            try:
                pts.append((float(p[0]), float(p[1])))
            except ValueError:
                pass
    pts = np.array(pts)
    # Lednicer format: first numeric line holds point counts (>1)
    if len(pts) and pts[0, 0] > 1.5 and pts[0, 1] > 1.5:
        nu, nl = int(pts[0, 0]), int(pts[0, 1])
        up = pts[1:1 + nu]
        lo = pts[1 + nu:1 + nu + nl]
        pts = np.concatenate([up[::-1], lo[1:]])
    return name, pts


def find_dat(name: str) -> Path | None:
    key = name.lower().replace(".dat", "")
    for d in LIBRARY_DIRS:
        p = d / f"{key}.dat"
        if p.is_file():
            return p
    return None


def library_list() -> list[str]:
    names = set()
    for d in LIBRARY_DIRS:
        if d.is_dir():
            names.update(p.stem.lower() for p in d.glob("*.dat"))
    return sorted(names)


@lru_cache(maxsize=512)
def _coords_cached(name: str) -> tuple:
    n = name.strip().lower()
    m = re.match(r"^naca\s*(\d{4,5})$", n)
    if m and not find_dat(n.replace(" ", "")):
        code = m.group(1)
        pts = naca4(code) if len(code) == 4 else naca5(code)
        return tuple(map(tuple, normalize(pts)))
    p = find_dat(n)
    if p is None:
        raise ValueError(f"Airfoil '{name}' not found (use NACA xxxx/xxxxx or a .dat name)")
    _, pts = parse_dat(p.read_text(errors="ignore"))
    return tuple(map(tuple, normalize(pts)))


def coords(name: str) -> np.ndarray:
    return np.array(_coords_cached(name))


def normalize(pts: np.ndarray) -> np.ndarray:
    """LE at (0,0), TE midpoint at (1,0); Selig order (upper TE -> LE -> lower TE)."""
    pts = np.asarray(pts, dtype=np.float64)
    # remove consecutive duplicates
    keep = np.ones(len(pts), bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
    pts = pts[keep]
    te = 0.5 * (pts[0] + pts[-1])
    i_le = int(np.argmax(np.linalg.norm(pts - te, axis=1)))
    le = pts[i_le]
    d = te - le
    ch = np.linalg.norm(d)
    ang = math.atan2(d[1], d[0])
    c, s = math.cos(-ang), math.sin(-ang)
    R = np.array([[c, -s], [s, c]])
    out = ((pts - le) @ R.T) / ch
    # make sure the first half is the upper surface
    if out[: i_le + 1, 1].mean() < out[i_le:, 1].mean():
        out = out[::-1]
    return out


def split_surfaces(pts: np.ndarray):
    i_le = int(np.argmin(pts[:, 0]))
    up = pts[: i_le + 1][::-1]  # LE -> TE
    lo = pts[i_le:]
    return up, lo


def repanel(pts: np.ndarray, n_side: int = 80) -> np.ndarray:
    """Cosine-spaced Selig coordinates with 2*n_side-1 points."""
    up, lo = split_surfaces(pts)
    x = cosspace(n_side)
    yu = np.interp(x, *_mono(up))
    yl = np.interp(x, *_mono(lo))
    return np.concatenate([np.stack([x, yu], 1)[::-1], np.stack([x, yl], 1)[1:]])


def _mono(s):
    order = np.argsort(s[:, 0], kind="stable")
    xs, ys = s[order, 0], s[order, 1]
    xs, idx = np.unique(xs, return_index=True)
    return xs, ys[idx]


def camber_thickness(pts: np.ndarray, x: np.ndarray):
    up, lo = split_surfaces(pts)
    yu = np.interp(x, *_mono(up))
    yl = np.interp(x, *_mono(lo))
    return 0.5 * (yu + yl), yu - yl


def max_thickness(pts: np.ndarray):
    x = np.linspace(0, 1, 401)
    _, t = camber_thickness(pts, x)
    i = int(np.argmax(t))
    return float(t[i]), float(x[i])


def blend(a: np.ndarray, b: np.ndarray, t: float, n_side: int = 80) -> np.ndarray:
    """Shape interpolation between two airfoils (0 -> a, 1 -> b)."""
    if t <= 0:
        return repanel(a, n_side)
    if t >= 1:
        return repanel(b, n_side)
    return (1 - t) * repanel(a, n_side) + t * repanel(b, n_side)


def deflect_flap(pts: np.ndarray, hinge_x: float, deg: float) -> np.ndarray:
    """Rotate the part behind the hinge (on the camber line) by deg (positive = TE down)."""
    if abs(deg) < 1e-9:
        return pts.copy()
    p = repanel(pts, 100)
    yc, _ = camber_thickness(p, np.array([hinge_x]))
    hx, hy = hinge_x, float(yc[0])
    a = -math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    out = p.copy()
    m = p[:, 0] > hx
    d = p[m] - [hx, hy]
    out[m] = np.stack([hx + c * d[:, 0] - s * d[:, 1], hy + s * d[:, 0] + c * d[:, 1]], 1)
    return out


# ----------------------------------------------------------------------------
# Kulfan / CST (N1=0.5, N2=1, 8 weights per side + LE modification + TE thickness)
def kulfan_fit(pts: np.ndarray, n_w: int = 8) -> dict:
    p = repanel(normalize(pts), 100)
    x, y = p[:, 0], p[:, 1]
    i_le = int(np.argmin(x))
    is_up = np.arange(len(x)) <= i_le
    Cf = np.sqrt(x) * (1 - x)
    N = n_w - 1
    K = np.array([comb(N, i) for i in range(N + 1)], dtype=np.float64)
    S = K[:, None] * x[None] ** np.arange(N + 1)[:, None] * (1 - x[None]) ** (N - np.arange(N + 1))[:, None]
    CS = (Cf[None] * S).T  # (n, n_w)
    lem = x * np.maximum(1 - x, 0) ** (n_w + 0.5)
    te = np.where(is_up, x / 2, -x / 2)
    A = np.concatenate([np.where(is_up[:, None], 0, CS), np.where(is_up[:, None], CS, 0), lem[:, None], te[:, None]], 1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    if sol[-1] < 0:
        sol2, *_ = np.linalg.lstsq(A[:, :-1], y, rcond=None)
        sol = np.concatenate([sol2, [0.0]])
    return {"lower": sol[:n_w], "upper": sol[n_w:2 * n_w], "le": float(sol[-2]), "te": float(sol[-1])}


def area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
