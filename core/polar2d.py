"""2D viscous airfoil coefficients (Cl, Cd, Cm, transition) at any Re.

Uses the NeuralFoil networks (MIT licence, P. Sharpe; weights in
core/nf_weights) evaluated with plain numpy, so neither AeroSandbox nor scipy
is needed.  NeuralFoil is trained on XFoil results: viscous drag (skin friction
+ pressure), laminar/turbulent transition (e^N) and moment.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import airfoil as af

_DIR = Path(__file__).resolve().parent / "nf_weights"
_dist = dict(np.load(_DIR / "scaled_input_distribution.npz"))
_NIN = len(_dist["mean_inputs_scaled"])
_nets: dict = {}


def _net(size):
    if size not in _nets:
        p = dict(np.load(_DIR / f"nn-{size}.npz"))
        layers = sorted({int(k.split(".")[1]) for k in p})
        _nets[size] = [(p[f"net.{i}.weight"], p[f"net.{i}.bias"]) for i in layers]
    return _nets[size]


def _forward(x, layers):
    h = x.T
    for j, (w, b) in enumerate(layers):
        h = w @ h + b[:, None]
        if j < len(layers) - 1:
            h = h / (1 + np.exp(-h))  # swish
    return h.T


def _maha(x):
    d = x - _dist["mean_inputs_scaled"][None]
    return np.sum(d @ _dist["inv_cov_inputs_scaled"] * d, axis=1)


def kvec(kul) -> np.ndarray:
    return np.concatenate([kul["upper"], kul["lower"], [kul["le"], kul["te"]]])


def eval_batch(K: np.ndarray, alpha, Re, n_crit=9.0, size="large"):
    """K: (n,18) Kulfan rows (upper8, lower8, le, te); alpha, Re: (n,)."""
    K = np.asarray(K, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    n = alpha.size
    kul = {"upper": [K[:, i] for i in range(8)], "lower": [K[:, 8 + i] for i in range(8)],
           "le": K[:, 16], "te": K[:, 17]}
    return _eval(kul, alpha, Re, n_crit, size=size, n=n)


def _eval(kul, alpha, Re, n_crit=9.0, xtr_u=1.0, xtr_l=1.0, size="large", n=None):
    alpha = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    Re = np.broadcast_to(np.asarray(Re, dtype=np.float64), alpha.shape)
    n = alpha.size
    a = np.radians(alpha)
    cols = [*[np.broadcast_to(kul["upper"][i], (n,)) for i in range(8)],
            *[np.broadcast_to(kul["lower"][i], (n,)) for i in range(8)],
            np.broadcast_to(kul["le"], (n,)), np.broadcast_to(kul["te"], (n,)) * 50,
            np.sin(2 * a), np.cos(a), 1 - np.cos(a) ** 2,
            (np.log(Re) - 12.5) / 3.5, np.full(n, (n_crit - 9) / 4.5),
            np.full(n, xtr_u), np.full(n, xtr_l)]
    x = np.stack(cols, axis=1)
    L = _net(size)
    y = _forward(x, L)[:, :6]
    y[:, 0] -= _maha(x) / (2 * _NIN)
    xf = x.copy()
    xf[:, :8] = -x[:, 8:16]
    xf[:, 8:16] = -x[:, :8]
    xf[:, 16] = -x[:, 16]
    xf[:, 18] = -x[:, 18]
    xf[:, 23] = x[:, 24]
    xf[:, 24] = x[:, 23]
    yf = _forward(xf, L)[:, :6]
    yf[:, 0] -= _maha(xf) / (2 * _NIN)
    yu = yf.copy()
    yu[:, 1] *= -1
    yu[:, 3] *= -1
    yu[:, 4], yu[:, 5] = yf[:, 5], yf[:, 4]
    yy = (y + yu) / 2
    return {
        "confidence": 1 / (1 + np.exp(-np.clip(yy[:, 0], -50, 50))),
        "cl": yy[:, 1] / 2,
        "cd": np.exp((yy[:, 2] - 2) * 2),
        "cm": yy[:, 3] / 20,
        "xtr_top": np.clip(yy[:, 4], 0, 1),
        "xtr_bot": np.clip(yy[:, 5], 0, 1),
    }


@lru_cache(maxsize=256)
def _kulfan_cached(key: tuple):
    return af.kulfan_fit(np.array(key))


def kulfan(pts: np.ndarray) -> dict:
    p = af.repanel(af.normalize(pts), 60)
    return _kulfan_cached(tuple(map(tuple, np.round(p, 6))))


def analyze(pts: np.ndarray, alpha, Re, n_crit: float = 9.0, size: str = "large") -> dict:
    """Coefficients for coordinates `pts` at angles `alpha` (deg) and Reynolds `Re`."""
    k = kulfan(pts)
    r = _eval(k, alpha, Re, n_crit, size=size)
    # moment reference: quarter chord of the normalised airfoil (already normalised)
    return {key: v for key, v in r.items()}


def polar(pts: np.ndarray, Re: float, a0=-8.0, a1=16.0, da=0.5, n_crit=9.0, size="large") -> dict:
    a = np.arange(a0, a1 + 1e-9, da)
    r = analyze(pts, a, Re, n_crit, size)
    r["alpha"] = a
    cl = r["cl"]
    i = int(np.argmax(cl))
    r["cl_max"] = float(cl[i])
    r["alpha_clmax"] = float(a[i])
    ld = cl / r["cd"]
    j = int(np.argmax(ld))
    r["ld_max"] = float(ld[j])
    r["alpha_ldmax"] = float(a[j])
    # zero-lift angle and lift slope from the linear range
    lin = (a > -4) & (a < 6)
    if lin.sum() > 3:
        sl, ic = np.polyfit(a[lin], cl[lin], 1)
        r["cla_per_deg"] = float(sl)
        r["alpha0"] = float(-ic / sl)
    r["cm0"] = float(np.interp(0.0, cl[lin], r["cm"][lin])) if lin.sum() > 3 else float(r["cm"][0])
    return r
