"""Wing / flying-wing analysis: geometry, VLM aerodynamics, viscous strip drag
(NeuralFoil), stability, trim and flight performance with a Li-ion battery.

Wing definition (half span, mirrored), units metres / degrees / kg:

    {
      "sections": [{"y":0, "x_le":0, "z":0, "chord":0.24, "twist":0, "airfoil":"mh45"}, ...],
      "elevon": {"y0":0.18, "y1":0.47, "hinge":0.78, "max_deg":18},
      "mass_kg": 0.6,                # everything except the battery
      "cg_x": 0.17,                  # m aft of root leading edge (null -> from static margin)
      "target_sm": 0.07,             # used when cg_x is null
      "battery": {"cell":"Samsung 35E", "s":3, "p":2},
      "propulsion": {"eta":0.55, "avionics_w":2.0},
      "extra_drag_cm2": 25,          # fuselage pod, motor, hinges: equivalent flat-plate area
      "rho": 1.225, "nu": 1.5e-5, "n_crit": 9,
      "speeds": [7, 30, 0.5]
    }

Aircraft axes: x aft, y right, z up.
"""
from __future__ import annotations

import math

import numpy as np

from . import airfoil as af
from . import polar2d
from .vlm import Lattice, horseshoe

G0 = 9.80665

CELLS = {
    # name: (capacity Ah, nominal V, mass g, max continuous A)
    "Samsung 35E": (3.4, 3.6, 50.0, 8),
    "LG MJ1": (3.5, 3.635, 47.0, 10),
    "Panasonic NCR18650GA": (3.45, 3.6, 48.0, 10),
    "Sony VTC6": (3.0, 3.6, 46.6, 15),
    "Molicel P28A": (2.8, 3.6, 46.0, 35),
    "Samsung 30Q": (3.0, 3.6, 45.0, 15),
}


# ----------------------------------------------------------------------------
# geometry
def _sections(w):
    s = sorted(w["sections"], key=lambda d: (d["y"], d.get("z", 0.0)))
    return s


def _seg_param(secs):
    """cumulative arc length of the section reference line (y,z) for interpolation"""
    yz = np.array([[d["y"], d.get("z", 0.0)] for d in secs])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(yz, axis=0), axis=1))]
    return seg


def section_at(w, s_arc: float, secs=None, n_side=60):
    secs = secs or _sections(w)
    seg = _seg_param(secs)
    s_arc = float(np.clip(s_arc, 0, seg[-1]))
    i = int(np.clip(np.searchsorted(seg, s_arc, side="right") - 1, 0, len(secs) - 2))
    t = 0.0 if seg[i + 1] == seg[i] else (s_arc - seg[i]) / (seg[i + 1] - seg[i])
    a, b = secs[i], secs[i + 1]
    lerp = lambda k, d=0.0: (1 - t) * a.get(k, d) + t * b.get(k, d)
    pts = af.blend(af.coords(a["airfoil"]), af.coords(b["airfoil"]), t, n_side)
    return {"y": lerp("y"), "z": lerp("z"), "x_le": lerp("x_le"), "chord": lerp("chord"),
            "twist": lerp("twist"), "pts": pts}


def planform(w):
    secs = _sections(w)
    y = np.array([d["y"] for d in secs])
    c = np.array([d["chord"] for d in secs])
    xle = np.array([d["x_le"] for d in secs])
    # projected area / MAC by trapezoid integration over y (both halves)
    yy = np.linspace(y[0], y[-1], 400)
    cc = np.interp(yy, y, c)
    xx = np.interp(yy, y, xle)
    S = 2 * np.trapezoid(cc, yy)
    mac = 2 * np.trapezoid(cc ** 2, yy) / S
    x_mac = 2 * np.trapezoid(xx * cc, yy) / S
    y_mac = 2 * np.trapezoid(yy * cc, yy) / S
    b = 2 * y[-1]
    sweep_c4 = math.degrees(math.atan2((xle[-1] + 0.25 * c[-1]) - (xle[0] + 0.25 * c[0]), y[-1] - y[0]))
    return {"S": float(S), "b": float(b), "AR": float(b * b / S), "mac": float(mac), "x_mac_le": float(x_mac),
            "y_mac": float(y_mac), "taper": float(c[-1] / c[0]), "root_chord": float(c[0]),
            "tip_chord": float(c[-1]), "sweep_c4_deg": float(sweep_c4)}


def span_stations(w, n_half=26):
    secs = _sections(w)
    seg = _seg_param(secs)
    L = seg[-1]
    s = L * np.sin(np.linspace(0, math.pi / 2, n_half + 1))  # denser at the tip
    extra = list(seg)
    el = w.get("elevon")
    if el:
        for yv in (el["y0"], el["y1"]):
            # arc position of this y on the reference line
            ys = np.array([d["y"] for d in secs])
            extra.append(float(np.interp(yv, ys, seg)))
    s = np.unique(np.round(np.r_[s, extra], 6))
    keep = [s[0]]
    for v in s[1:]:
        if v - keep[-1] > 0.15 * L / n_half:
            keep.append(v)
        else:
            keep[-1] = v if v in extra else keep[-1]
    return np.array(keep)


def build_lattice(w, n_half=26, nc=10):
    secs = _sections(w)
    s_arc = span_stations(w, n_half)
    xc = np.linspace(0.0, 1.0, nc + 1)  # uniform chordwise panels (1/4-3/4 rule exact)
    half = []
    info = []
    for sa in s_arc:
        sec = section_at(w, sa, secs)
        yc, _ = af.camber_thickness(sec["pts"], xc)
        th = math.radians(sec["twist"])
        c = sec["chord"]
        px = xc * c * math.cos(th) + yc * c * math.sin(th)
        pz = -xc * c * math.sin(th) + yc * c * math.cos(th)
        half.append(np.stack([sec["x_le"] + px, np.full_like(px, sec["y"]), sec["z"] + pz], 1))
        info.append(sec)
    half = np.array(half)  # (ns+1, nc+1, 3) root -> tip
    mirror = half[::-1].copy()
    mirror[..., 1] *= -1
    grid = np.concatenate([mirror[:-1], half], axis=0)  # left tip -> right tip
    sec_list = info[::-1][:-1] + info
    strips = []
    el = w.get("elevon") or {}
    for i in range(grid.shape[0] - 1):
        a, b = sec_list[i], sec_list[i + 1]
        ym = 0.5 * (a["y"] + b["y"])
        side = 1 if (grid[i, 0, 1] + grid[i + 1, 0, 1]) > 0 else -1
        pts = 0.5 * (a["pts"] + b["pts"])
        strips.append({
            "y": side * ym, "chord": 0.5 * (a["chord"] + b["chord"]),
            "width": float(np.linalg.norm(grid[i + 1, 0, 1:] - grid[i, 0, 1:])),
            "pts": pts, "side": side,
            "elevon": bool(el) and el["y0"] - 1e-9 <= ym <= el["y1"] + 1e-9,
        })
    lat = Lattice(grid, strips)
    lat.nc = nc
    # elevon panels: chordwise index whose panel centre is behind the hinge
    hinge = el.get("hinge", 0.78) if el else 1.0
    xcm = 0.5 * (xc[:-1] + xc[1:])
    flap_mask = np.zeros((len(strips), nc), dtype=bool)
    for i, st in enumerate(strips):
        if st["elevon"]:
            flap_mask[i] = xcm > hinge
    lat.flap = flap_mask.reshape(-1)
    lat.side = np.repeat([st["side"] for st in strips], nc)
    return lat


def _rodrigues(v, k, ang):
    k = k / np.linalg.norm(k, axis=-1, keepdims=True)
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return v * c + np.cross(k, v) * s + k * np.sum(k * v, axis=-1, keepdims=True) * (1 - c)


class WingAero:
    """Inviscid model of one wing geometry (lattice + cached matrices)."""

    def __init__(self, w, n_half=26, nc=10):
        self.w = w
        self.lat = build_lattice(w, n_half, nc)
        self.pf = planform(w)
        lat = self.lat
        lat.aic()
        self.mid = 0.5 * (lat.A + lat.B)
        self.Vmid = horseshoe(self.mid, lat.A, lat.B)  # (N,N,3)
        self.span_axis = lat.B - lat.A

    def normals(self, d_pitch_deg=0.0, d_roll_deg=0.0):
        n = self.lat.N.copy()
        if self.lat.flap.any() and (d_pitch_deg or d_roll_deg):
            ang = np.where(self.lat.flap, np.radians(d_pitch_deg + self.lat.side * d_roll_deg), 0.0)
            n = _rodrigues(n, self.span_axis * np.sign(self.span_axis[:, 1:2] + 1e-30), ang)
        return n

    def solve(self, alpha_deg, beta_deg=0.0, d_pitch=0.0, d_roll=0.0, cg=(0.0, 0.0, 0.0)):
        a, b = math.radians(alpha_deg), math.radians(beta_deg)
        vinf = np.array([math.cos(a) * math.cos(b), -math.sin(b), math.sin(a) * math.cos(b)])
        n = self.normals(d_pitch, d_roll)
        gamma = np.linalg.solve(self.lat.aic(), -n @ vinf)
        Vloc = vinf[None] + np.einsum("mnk,n->mk", self.Vmid, gamma)
        F = gamma[:, None] * np.cross(Vloc, self.lat.B - self.lat.A)  # rho = 1, V = 1
        S, c, bspan = self.pf["S"], self.pf["mac"], self.pf["b"]
        q = 0.5
        ldir = np.array([-math.sin(a), 0.0, math.cos(a)])
        ddir = vinf
        Ftot = F.sum(0)
        r = self.mid - np.asarray(cg)
        M = np.cross(r, F).sum(0)
        CDi = self.lat.trefftz_drag(gamma) / (q * S)
        nc = self.lat.nc
        Fs = F.reshape(-1, nc, 3).sum(1)
        strip_cl = (Fs @ ldir) / (q * np.array([s["chord"] * s["width"] for s in self.lat.strips]))
        return {
            "CL": float(Ftot @ ldir / (q * S)), "CDi": float(CDi), "CDi_near": float(Ftot @ ddir / (q * S)),
            "CY": float(Ftot[1] / (q * S)),
            "Cm": float(M[1] / (q * S * c)),           # nose-up positive
            "Cl": float(-M[0] / (q * S * bspan)),      # right wing down positive
            "Cn": float(-M[2] / (q * S * bspan)),      # nose right positive
            "strip_cl": strip_cl, "gamma": gamma,
        }


# ----------------------------------------------------------------------------
def _cg(w, pf, x_np=None):
    if w.get("cg_x") is not None:
        return float(w["cg_x"])
    if x_np is None:
        return pf["x_mac_le"] + 0.25 * pf["mac"]
    return x_np - float(w.get("target_sm", 0.07)) * pf["mac"]


def battery(w):
    bt = w.get("battery") or {}
    name = bt.get("cell", "Samsung 35E")
    cap, v, m, imax = CELLS.get(name, CELLS["Samsung 35E"])
    s, p = int(bt.get("s", 3)), int(bt.get("p", 2))
    wh = s * p * cap * v
    mass = s * p * m / 1000 * 1.06  # + wiring, wrap, BMS-free nickel strips
    return {"cell": name, "s": s, "p": p, "Wh": wh, "mass_kg": mass, "V_nom": s * v,
            "Ah": p * cap, "I_max": p * imax, "usable": float(bt.get("usable", 0.85))}


class StripPolars:
    """Profile drag lookup for the strips of one side (symmetric flight)."""

    def __init__(self, aero: WingAero, n_crit=9.0):
        self.aero = aero
        self.n_crit = n_crit
        lat = aero.lat
        self.idx = [i for i, s in enumerate(lat.strips) if s["side"] > 0]
        self.alpha = np.arange(-10.0, 18.01, 0.5)
        hinge = (aero.w.get("elevon") or {}).get("hinge", 0.78)
        self.hinge = hinge
        self._k = {}
        self._cache = {}

    def _kul(self, i, d):
        key = (i, round(d * 2) / 2)
        if key not in self._k:
            pts = self.aero.lat.strips[i]["pts"]
            if self.aero.lat.strips[i]["elevon"] and abs(key[1]) > 1e-9:
                pts = af.deflect_flap(pts, self.hinge, key[1])
            self._k[key] = polar2d.kvec(polar2d.kulfan(pts))
        return self._k[key]

    def tables(self, V, nu, d_pitch):
        """(cl[n_strip, n_alpha], cd, cm, clmax[n_strip]) for the right-side strips."""
        dq = round(d_pitch * 2) / 2
        key = (round(V, 2), dq)
        if key in self._cache:
            return self._cache[key]
        lat = self.aero.lat
        rows, al, re = [], [], []
        for i in self.idx:
            st = lat.strips[i]
            k = self._kul(i, dq if st["elevon"] else 0.0)
            rows.append(np.repeat(k[None], self.alpha.size, 0))
            al.append(self.alpha)
            re.append(np.full(self.alpha.size, max(2e4, V * st["chord"] / nu)))
        r = polar2d.eval_batch(np.concatenate(rows), np.concatenate(al), np.concatenate(re), self.n_crit)
        shp = (len(self.idx), self.alpha.size)
        cl, cd, cm = r["cl"].reshape(shp), r["cd"].reshape(shp), r["cm"].reshape(shp)
        conf = r["confidence"].reshape(shp)
        clmax = cl.max(axis=1)
        out = (cl, cd, cm, clmax, conf)
        self._cache[key] = out
        return out

    def profile(self, V, nu, d_pitch, strip_cl_right):
        cl, cd, cm, clmax, conf = self.tables(V, nu, d_pitch)
        cds, stall, confs = [], [], []
        for k in range(len(self.idx)):
            imax = int(np.argmax(cl[k]))
            c_up = cl[k, : imax + 1]
            # monotonic part below cl_max
            mono = np.maximum.accumulate(c_up)
            target = strip_cl_right[k]
            if target >= clmax[k]:
                cds.append(cd[k, imax] * 1.5)
                stall.append(True)
                confs.append(conf[k, imax])
            else:
                lo = max(0, int(np.argmin(np.abs(cl[k] - (-0.4)))))
                xs = mono[lo:]
                ys = cd[k, lo: imax + 1]
                xs, u = np.unique(xs, return_index=True)
                cds.append(float(np.interp(target, xs, ys[u])))
                stall.append(False)
                confs.append(float(np.interp(target, xs, conf[k, lo: imax + 1][u])))
        return np.array(cds), np.array(stall), clmax, np.array(confs)


# ----------------------------------------------------------------------------
def analyze(w: dict, n_half=26, nc=10) -> dict:
    aero = WingAero(w, n_half, nc)
    pf = aero.pf
    rho = float(w.get("rho", 1.225))
    nu = float(w.get("nu", 1.5e-5))
    S, c = pf["S"], pf["mac"]

    # ---- linear coefficients about a provisional point, then neutral point
    ref = np.array([pf["x_mac_le"] + 0.25 * c, 0.0, 0.0])
    r00 = aero.solve(0.0, cg=ref)
    r40 = aero.solve(4.0, cg=ref)
    CLa = (r40["CL"] - r00["CL"]) / 4.0  # per deg
    dCm_dCL = (r40["Cm"] - r00["Cm"]) / (r40["CL"] - r00["CL"])
    x_np = ref[0] - dCm_dCL * c
    cg_x = _cg(w, pf, x_np)
    cg = np.array([cg_x, 0.0, float(w.get("cg_z", 0.0))])
    sm = (x_np - cg_x) / c

    b0 = aero.solve(0.0, cg=cg)
    b4 = aero.solve(4.0, cg=cg)
    bd = aero.solve(0.0, d_pitch=5.0, cg=cg)
    CL0, Cm0 = b0["CL"], b0["Cm"]
    Cma = (b4["Cm"] - Cm0) / 4.0
    CLd = (bd["CL"] - CL0) / 5.0
    Cmd = (bd["Cm"] - Cm0) / 5.0
    # roll control and lateral-directional stability
    br = aero.solve(4.0, d_roll=5.0, cg=cg)
    Cl_da = (br["Cl"] - b4["Cl"]) / 5.0
    bb = aero.solve(4.0, beta_deg=4.0, cg=cg)
    Cl_beta = (bb["Cl"] - b4["Cl"]) / 4.0
    Cn_beta = (bb["Cn"] - b4["Cn"]) / 4.0
    alpha0 = -CL0 / CLa

    Mlin = np.array([[CLa, CLd], [Cma, Cmd]])
    el = w.get("elevon") or {}
    dmax = float(el.get("max_deg", 18.0))

    def trim(CL_req):
        try:
            a, d = np.linalg.solve(Mlin, [CL_req - CL0, -Cm0])
        except np.linalg.LinAlgError:
            a, d = (CL_req - CL0) / CLa, 0.0
        return float(a), float(d)

    bat = battery(w)
    mass = float(w.get("mass_kg", 0.6)) + bat["mass_kg"]
    W = mass * G0
    prop = w.get("propulsion") or {}
    eta = float(prop.get("eta", 0.55))
    p_av = float(prop.get("avionics_w", 2.0))
    cd_extra = float(w.get("extra_drag_cm2", 25.0)) * 1e-4 / S
    sp = StripPolars(aero, float(w.get("n_crit", 9.0)))
    right = [i for i, s in enumerate(aero.lat.strips) if s["side"] > 0]
    chords = np.array([aero.lat.strips[i]["chord"] for i in right])
    widths = np.array([aero.lat.strips[i]["width"] for i in right])

    def flight(V):
        q = 0.5 * rho * V * V
        CL_req = W / (q * S)
        a, d = trim(CL_req)
        r = aero.solve(a, d_pitch=d, cg=cg)
        # one Newton correction on alpha (VLM is slightly non-linear)
        a += (CL_req - r["CL"]) / CLa
        r = aero.solve(a, d_pitch=d, cg=cg)
        scl = r["strip_cl"][right]
        cd_s, stall, clmax, conf = sp.profile(V, nu, d, scl)
        CDp = 2 * np.sum(cd_s * chords * widths) / S
        CD = r["CDi"] + CDp + cd_extra
        D = q * S * CD
        P_aero = D * V
        P_el = P_aero / eta + p_av
        E = bat["Wh"] * bat["usable"]
        hours = E / P_el
        return {
            "V": V, "alpha": a, "elevon": d, "CL": r["CL"], "CD": CD, "CDi": r["CDi"], "CDp": CDp,
            "CDx": cd_extra, "LD": r["CL"] / CD, "sink": D * V / W, "P_aero": P_aero, "P_elec": P_el,
            "I_A": P_el / bat["V_nom"], "endurance_min": hours * 60, "range_km": hours * V * 3.6,
            "stall": bool(stall.any()), "elevon_sat": abs(d) > dmax,
            "cl_ratio": float(np.max(scl / np.maximum(clmax, 1e-3))),
            "confidence": float(np.min(conf)),
            "_strip": (scl, clmax, cd_s),
        }

    v0, v1, dv = (w.get("speeds") or [6.0, 30.0, 0.5])
    speeds = np.arange(float(v0), float(v1) + 1e-9, float(dv))
    rows = [flight(float(V)) for V in speeds]
    ok = [r for r in rows if not r["stall"] and not r["elevon_sat"]]
    # stall speed: first speed (from low) without stalled strips
    v_stall = ok[0]["V"] if ok else float("nan")
    best_ld = max(ok, key=lambda r: r["LD"]) if ok else None
    min_pow = min(ok, key=lambda r: r["P_elec"]) if ok else None
    max_rng = max(ok, key=lambda r: r["range_km"]) if ok else None
    cruise_v = float(w.get("cruise_ms") or (min_pow["V"] * 1.15 if min_pow else 12))
    cruise = flight(cruise_v)
    scl, clmax, cds = cruise.pop("_strip")
    for r in rows:
        r.pop("_strip", None)
    for r in (best_ld, min_pow, max_rng):
        if r:
            r.pop("_strip", None)

    ys = np.array([aero.lat.strips[i]["y"] for i in right])
    # elliptic reference loading (same lift)
    b2 = pf["b"] / 2
    cl_c = scl * chords
    ell = np.sqrt(np.maximum(0, 1 - (ys / b2) ** 2))
    ell *= np.sum(cl_c * widths) / max(1e-9, np.sum(ell * widths))

    e_oswald = cruise["CL"] ** 2 / (math.pi * pf["AR"] * cruise["CDi"]) if cruise["CDi"] > 0 else float("nan")
    return {
        "planform": pf,
        "mass": {"total_kg": mass, "battery_kg": bat["mass_kg"], "airframe_kg": float(w.get("mass_kg", 0.6)),
                 "wing_loading_gdm2": mass * 1000 / (S * 100)},
        "battery": bat,
        "stability": {"x_np": x_np, "cg_x": cg_x, "static_margin": sm, "CLa_per_rad": CLa * 180 / math.pi,
                      "CL0": CL0, "Cm0": Cm0, "Cma_per_rad": Cma * 180 / math.pi, "alpha0_deg": alpha0,
                      "CL_d_per_deg": CLd, "Cm_d_per_deg": Cmd, "Cl_da_per_deg": Cl_da,
                      "Cl_beta_per_rad": Cl_beta * 180 / math.pi, "Cn_beta_per_rad": Cn_beta * 180 / math.pi,
                      "oswald_e": e_oswald},
        "speeds": rows,
        "best": {"v_stall": v_stall, "best_ld": best_ld, "min_power": min_pow, "max_range": max_rng},
        "cruise": cruise,
        "spanload": {"y": ys.tolist(), "cl": scl.tolist(), "clmax": clmax.tolist(), "cl_c": cl_c.tolist(),
                     "elliptic_cl_c": ell.tolist(), "cd": cds.tolist(), "chord": chords.tolist()},
        "lattice": {"panels": int(aero.lat.CP.shape[0]), "strips": len(aero.lat.strips)},
    }


# ----------------------------------------------------------------------------
def mesh(w: dict, n_side=50, dy=0.01) -> np.ndarray:
    """Closed triangle surface of the full wing, aircraft axes (x aft, y right, z up), metres."""
    secs = _sections(w)
    seg = _seg_param(secs)
    L = seg[-1]
    s = np.unique(np.r_[np.linspace(0, L, max(2, int(L / dy) + 1)), seg])
    rings = []
    for sa in s:
        sec = section_at(w, sa, secs, n_side)
        p = sec["pts"]
        th = math.radians(sec["twist"])
        c = sec["chord"]
        x = p[:, 0] * c * math.cos(th) + p[:, 1] * c * math.sin(th)
        z = -p[:, 0] * c * math.sin(th) + p[:, 1] * c * math.cos(th)
        rings.append(np.stack([sec["x_le"] + x, np.full_like(x, sec["y"]), sec["z"] + z], 1))
    half = np.array(rings)
    if np.max(np.linalg.norm(half[:, 0] - half[:, -1], axis=1)) < 1e-7:
        half = half[:, :-1]  # closed trailing edge: drop the duplicate point, the wrap closes it
    mir = half[::-1].copy()
    mir[..., 1] *= -1
    allr = np.concatenate([mir[:-1], half], 0)
    tris = []
    m = allr.shape[1]
    for i in range(allr.shape[0] - 1):
        a, b = allr[i], allr[i + 1]
        for j in range(m - 1):
            tris.append([a[j], b[j], b[j + 1]])
            tris.append([a[j], b[j + 1], a[j + 1]])
        # close the trailing edge gap
        tris.append([a[-1], b[-1], b[0]])
        tris.append([a[-1], b[0], a[0]])
    for ring, flip in ((allr[0], True), (allr[-1], False)):
        cen = ring.mean(0)
        for j in range(m):
            t = [cen, ring[j], ring[(j + 1) % m]]
            tris.append(t[::-1] if flip else t)
    return np.array(tris)


def to_flow_axes(tris: np.ndarray) -> np.ndarray:
    """aircraft (x aft, y right, z up) -> flow solver (x stream, y up, z span)."""
    t = tris[..., [0, 2, 1]].copy()
    return t[:, [0, 2, 1]]  # swap two corners to keep outward winding


PRESETS = {
    "Rectangular AR8 test": {
        "sections": [{"y": 0, "x_le": 0, "z": 0, "chord": 0.125, "twist": 0, "airfoil": "naca0012"},
                     {"y": 0.5, "x_le": 0, "z": 0, "chord": 0.125, "twist": 0, "airfoil": "naca0012"}],
        "elevon": {"y0": 0.25, "y1": 0.48, "hinge": 0.75, "max_deg": 20},
        "mass_kg": 0.3, "cg_x": None, "target_sm": 0.1,
        "battery": {"cell": "Samsung 35E", "s": 2, "p": 1}, "speeds": [6, 25, 1],
    },
}
