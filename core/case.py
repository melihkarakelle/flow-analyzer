"""A 3D flow case: geometry + physical settings -> LBM run -> forces and fields.

Axes: free stream along +x, lift +y, side force +z.  The model's nose must
point to -x and its top to +y (use the base rotation for other meshes).
Angle of attack pitches the nose up (rotation about z by -alpha), sideslip
yaws about y.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import mesh as meshmod
from .lbm import LBM, C
from .voxel import voxelize

AIR_RHO = 1.225
AIR_NU = 1.5e-5


class FlowCase:
    def __init__(self, tris_model: np.ndarray, cfg: dict):
        """tris_model: (T,3,3) in metres, already in the base orientation."""
        self.cfg = dict(cfg)
        self.t_created = time.time()
        aoa = float(cfg.get("aoa_deg", 0.0))
        beta = float(cfg.get("sideslip_deg", 0.0))
        R = meshmod.rot_matrix("z", -aoa) @ meshmod.rot_matrix("y", beta)
        pivot = np.asarray(cfg.get("pivot_m", None) if cfg.get("pivot_m") is not None
                           else tris_model.reshape(-1, 3).mean(axis=0))
        tris = np.einsum("ij,nj->ni", R, tris_model.reshape(-1, 3) - pivot) + pivot
        self.tris = tris.reshape(-1, 3, 3)
        self.R = R
        self.pivot = pivot

        lo, hi = meshmod.bbox(self.tris)
        D = float((hi - lo).max())
        res = float(cfg.get("resolution", 96))
        h = D / res
        dom = {"normal": (0.8, 2.2, 0.6), "compact": (0.5, 1.3, 0.35)}.get(cfg.get("domain", "normal"), (0.8, 2.2, 0.6))
        up, down, lat = (float(cfg.get("margin_up", dom[0])), float(cfg.get("margin_down", dom[1])),
                         float(cfg.get("margin_side", dom[2])))
        max_cells = float(cfg.get("max_cells", 4.5e6))
        while True:
            o = np.array([lo[0] - up * D, lo[1] - lat * D, lo[2] - lat * D])
            e = np.array([hi[0] + down * D, hi[1] + lat * D, hi[2] + lat * D])
            shape = tuple(int(math.ceil(v)) for v in (e - o) / h)
            if np.prod(shape) <= max_cells:
                break
            h *= 1.05
        self.h, self.origin, self.shape, self.D = h, o, shape, D

        t0 = time.perf_counter()
        self.voxel_method = cfg.get("voxel", "auto")
        if self.voxel_method == "auto":
            from .voxel import is_watertight, mesh_area, mesh_volume
            if is_watertight(self.tris):
                # thin bodies (wings: mean thickness ~ 2 V/A below 3 cells) lose cells with a pure
                # cell-centre test -> add the surface shell so the body stays continuous
                thin = 2 * mesh_volume(self.tris) / max(mesh_area(self.tris), 1e-12) < 3 * h
                self.voxel_method = "parity+shell" if thin else "parity"
                self.solid = voxelize(self.tris, o, h, shape, self.voxel_method)
            else:
                self.voxel_method = "shell"
                self.solid = voxelize(self.tris, o, h, shape, "shell")
        else:
            self.solid = voxelize(self.tris, o, h, shape, self.voxel_method)
        from .voxel import seal_diagonals
        n0 = int(self.solid.sum())
        self.solid = seal_diagonals(self.solid)
        self.sealed_cells = int(self.solid.sum()) - n0
        self.t_voxel = time.perf_counter() - t0

        # physical scaling
        self.V = float(cfg.get("speed_ms", 15.0))
        self.rho = float(cfg.get("rho", AIR_RHO))
        self.nu = float(cfg.get("nu", AIR_NU))
        self.L_ref = float(cfg.get("ref_length_m") or D)
        self.Re = self.V * self.L_ref / self.nu
        self.u_lb = float(cfg.get("u_lb", 0.05))
        re_max = cfg.get("re_cap")
        re_sim = self.Re if not re_max else min(self.Re, float(re_max))
        nu_lb = self.u_lb * (self.L_ref / h) / re_sim
        self.tau0 = 0.5 + 3.0 * nu_lb
        self.Re_sim = re_sim

        # reference area: user value or projected planform (x-z) area of the body
        proj = self.solid.any(axis=1).sum() * h * h
        self.planform_area = float(proj)
        self.frontal_area = float(self.solid.any(axis=0).sum() * h * h)
        self.A_ref = float(cfg.get("ref_area_m2") or proj)
        self.cg = np.asarray(cfg.get("moment_ref_m") if cfg.get("moment_ref_m") is not None else pivot,
                             dtype=np.float64)

        self.solver = LBM(self.solid, self.u_lb, self.tau0, cs=float(cfg.get("smagorinsky", 0.16)))
        self._build_moment_arms()
        self.history = []  # dicts
        self.diverged = False
        self.steps_per_flow = int(shape[0] / self.u_lb)  # steps for one domain flow-through
        self.t_run = 0.0

    # ------------------------------------------------------------------
    def _build_moment_arms(self):
        """Wall points of every momentum-exchange link (for the moment), in metres."""
        s = self.solver
        if s.link_idx is None:
            self.link_r = None
            return
        mx = s.mx
        idx = np.array(s.link_idx, dtype=np.int64)
        cell = idx % s.N
        nx, ny, nz = self.shape
        x = cell // (ny * nz)
        y = (cell // nz) % ny
        z = cell % nz
        cdir = np.array(s.link_c)
        # wall sits half way between the fluid cell and the solid cell (x - c)
        g = np.stack([x, y, z], axis=1) + 0.5 - 0.5 * cdir
        r = self.origin + g * self.h - self.cg
        self.link_r = mx.array(r.astype(np.float32))

    def lattice_to_coeff(self, F_lb):
        A_lb = self.A_ref / (self.h * self.h)
        return np.asarray(F_lb) / (0.5 * self.u_lb ** 2 * A_lb)

    def advance(self, n: int):
        t = time.perf_counter()
        self.solver.run(n)
        self.t_run += time.perf_counter() - t
        if not self.solver.finite():
            self.diverged = True
            return
        tot, pres = self.solver.forces()
        Ct = self.lattice_to_coeff(tot)
        Cp = self.lattice_to_coeff(pres)
        cm = float("nan")
        if self.link_r is not None:
            mx = self.solver.mx
            vals = mx.take(self.solver.f, self.solver.link_idx)
            dF = -2.0 * self.solver.link_c * vals[:, None]
            Mz = mx.sum(self.link_r[:, 0] * dF[:, 1] - self.link_r[:, 1] * dF[:, 0])
            mx.eval(Mz)
            # lattice force x metres -> divide by h to get lattice moment
            Mz_lb = float(Mz.item()) / self.h
            A_lb = self.A_ref / (self.h * self.h)
            cref_lb = float(self.cfg.get("ref_chord_m") or self.L_ref) / self.h
            cm = -Mz_lb / (0.5 * self.u_lb ** 2 * A_lb * cref_lb)
        self.history.append({
            "step": self.solver.step_count,
            "CD": float(Ct[0]), "CL": float(Ct[1]), "CY": float(Ct[2]),
            "CDp": float(Cp[0]), "CLp": float(Cp[1]), "Cm": cm,
        })

    def summary(self, window_frac: float = 0.25) -> dict:
        h = self.history
        out = {
            "grid": list(self.shape), "cells": int(np.prod(self.shape)), "h_mm": self.h * 1000,
            "solid_cells": int(self.solid.sum()), "steps": self.solver.step_count,
            "flow_throughs": self.solver.step_count / max(1, self.steps_per_flow),
            "Re": self.Re, "Re_sim": self.Re_sim, "tau0": self.tau0, "u_lb": self.u_lb,
            "A_ref_m2": self.A_ref, "planform_m2": self.planform_area, "frontal_m2": self.frontal_area,
            "L_ref_m": self.L_ref, "speed_ms": self.V, "diverged": self.diverged,
            "ref_cells": self.L_ref / self.h, "voxel_method": self.voxel_method,
            # how many cells the chord rises over at this angle of attack (< 2: incidence not resolved)
            "incidence_cells": self.L_ref * abs(math.sin(math.radians(float(self.cfg.get("aoa_deg", 0.0))))) / self.h,
            "voxel_s": self.t_voxel,
            "mlups": (self.solver.step_count * np.prod(self.shape) / self.t_run / 1e6) if self.t_run else 0,
        }
        if h:
            n = max(1, int(len(h) * window_frac))
            tail = h[-n:]
            m = {k: float(np.mean([r[k] for r in tail])) for k in ("CD", "CL", "CY", "CDp", "Cm")}
            m["CDf"] = m["CD"] - m["CDp"]
            m["LD"] = m["CL"] / m["CD"] if abs(m["CD"]) > 1e-9 else 0.0
            q = 0.5 * self.rho * self.V ** 2
            m.update({"lift_N": m["CL"] * q * self.A_ref, "drag_N": m["CD"] * q * self.A_ref,
                      "drag_pressure_N": m["CDp"] * q * self.A_ref, "drag_friction_N": m["CDf"] * q * self.A_ref,
                      "side_N": m["CY"] * q * self.A_ref, "q_Pa": q})
            if len(tail) > 3:
                cd = np.array([r["CD"] for r in tail])
                m["CD_std"] = float(cd.std())
            out["mean"] = m
        return out
