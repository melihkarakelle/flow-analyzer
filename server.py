#!/usr/bin/env python3
"""Flow Analyzer — local server: web UI + JSON API (see API.md).

    ./run.sh            -> http://127.0.0.1:8824/

All GPU / numerical work runs on one worker thread.  The 3D flow case is
advanced in chunks between jobs, so the UI stays responsive while it runs.
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import queue
import re
import threading
import time
import traceback
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import core  # noqa: F401  (warning filters)
from core import airfoil as af
from core import backend, mesh as meshmod, polar2d, viz, wing
from core.case import FlowCase

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MODELS = ROOT / "models"
PROJECTS = ROOT / "projects"
PROJECTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------
class Sim:
    """State of the current 3D flow case (owned by the worker thread)."""

    def __init__(self):
        self.case: FlowCase | None = None
        self.running = False
        self.target_ft = 4.0
        self.mesh_tris = None   # display mesh in flow coordinates (metres)
        self.mesh_normals = None
        self.model_info = {}
        self.chunk = 200
        self.error = None
        self.mean_started = False

    def status(self):
        c = self.case
        if c is None:
            return {"active": False, "error": self.error}
        hist = c.history
        step = max(1, len(hist) // 400)
        return jsonable({
            "active": True, "running": self.running, "target_flow_throughs": self.target_ft,
            "summary": c.summary(), "history": hist[::step], "model": self.model_info, "error": self.error,
        })


SIM = Sim()
_jobs: "queue.Queue" = queue.Queue()


def _worker():
    while True:
        try:
            job = _jobs.get(timeout=0.0 if (SIM.running and SIM.case) else 0.5)
        except queue.Empty:
            job = None
        if job is not None:
            fn, fut = job
            try:
                fut.set_result(fn())
            except BaseException as exc:  # noqa: BLE001
                traceback.print_exc()
                fut.set_exception(exc)
            continue
        if SIM.running and SIM.case is not None:
            c = SIM.case
            try:
                t = time.perf_counter()
                c.advance(SIM.chunk)
                dt = time.perf_counter() - t
                SIM.chunk = int(np.clip(SIM.chunk * 0.35 / max(dt, 1e-3), 20, 4000))
                ft = c.solver.step_count / max(1, c.steps_per_flow)
                if ft > 1.0:
                    c.solver.update_mean(0.04 if SIM.mean_started else 1.0)
                    SIM.mean_started = True
                if c.diverged:
                    SIM.running = False
                    SIM.error = "Solution diverged (try a lower speed cap, coarser grid or larger Smagorinsky constant)"
                elif ft >= SIM.target_ft:
                    SIM.running = False
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                SIM.running = False
                SIM.error = str(exc)


def compute(fn):
    fut: Future = Future()
    _jobs.put((fn, fut))
    return fut.result()


# ----------------------------------------------------------------------------
def load_models_meta():
    p = MODELS / "models.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def save_models_meta(meta):
    (MODELS / "models.json").write_text(json.dumps(meta, indent=2))


def model_triangles(spec: dict):
    """Return (tris in flow axes metres, info)."""
    kind = spec.get("type", "sphere")
    if kind == "sphere":
        d = float(spec.get("size_m", 0.2))
        return meshmod.sphere(d / 2, 40, 80), {"title": f"Sphere D={d} m"}
    if kind == "cylinder":
        d = float(spec.get("size_m", 0.1))
        return meshmod.cylinder_z(d / 2, d * 3, 64), {"title": f"Cylinder D={d} m, L={3 * d} m"}
    if kind == "wing":
        wdef = spec["wing"]
        t = wing.to_flow_axes(wing.mesh(wdef))
        return t, {"title": wdef.get("name", "Wing"), "pivot_m": None}
    if kind == "file":
        name = Path(spec["file"]).name
        meta = load_models_meta().get(name, {})
        tris = meshmod.read_mesh(name, (MODELS / name).read_bytes())
        rot = spec.get("rot", meta.get("rot", []))
        Rm = np.eye(3)
        for ax, deg in rot:
            Rm = meshmod.rot_matrix(ax, float(deg)) @ Rm
        v = np.einsum("ij,nj->ni", Rm, tris.reshape(-1, 3))
        lo, hi = v.min(0), v.max(0)
        size = float(spec.get("size_m") or meta.get("size_m") or ((hi - lo).max() / (1000 if (hi - lo).max() > 50 else 1)))
        v = (v - 0.5 * (lo + hi)) * (size / (hi - lo).max())
        return v.reshape(-1, 3, 3), {"title": meta.get("title", name), "size_m": size, "rot": rot}
    raise ValueError(f"unknown model type {kind}")


def flow_start(body):
    spec = body.get("model") or {"type": "sphere"}
    cfg = body.get("cfg") or {}
    tris, info = model_triangles(spec)
    SIM.running = False
    SIM.case = None
    SIM.error = None
    backend.release()
    c = FlowCase(tris, cfg)
    SIM.case = c
    SIM.mesh_tris = c.tris
    SIM.mesh_normals = meshmod.vertex_normals(c.tris)
    SIM.model_info = info
    SIM.target_ft = float(body.get("flow_throughs", 4.0))
    SIM.chunk = 200
    SIM.mean_started = False
    SIM.running = bool(body.get("run", True))
    t = SIM.mesh_tris.astype(np.float32)
    return jsonable({
        "summary": c.summary(), "model": info,
        "mesh": {"positions": viz.b64(t.reshape(-1)), "normals": viz.b64(SIM.mesh_normals.reshape(-1)),
                 "count": int(t.shape[0] * 3)},
        "domain": {"origin": c.origin.tolist(), "h": c.h, "shape": list(c.shape)},
    })


def flow_viz(body):
    c = SIM.case
    if c is None:
        raise ValueError("no flow case")
    u, cp = c.solver.fields_np(mean=bool(body.get("mean", True)))
    solid = c.solid
    out = {"step": c.solver.step_count}
    if body.get("lines", True):
        sd = viz.seeds(body.get("seed", "grid"), int(body.get("n", 20)), solid, float(body.get("seed_pos", 0.5)))
        pts, sp, cpv, counts = viz.streamlines(u, cp, solid, sd)
        world = c.origin + pts * c.h
        out["lines"] = {"pts": viz.b64(world.reshape(-1)), "speed": viz.b64(sp), "cp": viz.b64(cpv),
                        "counts": counts.tolist()}
    if body.get("surface", True) and SIM.mesh_tris is not None:
        vg = (SIM.mesh_tris.reshape(-1, 3) - c.origin) / c.h
        spd, scp = viz.surface_values(u, cp, vg, SIM.mesh_normals.reshape(-1, 3))
        out["surface"] = {"speed": viz.b64(spd), "cp": viz.b64(scp)}
    sl = body.get("slice")
    if sl and sl != "off":
        a, b, s, idx = viz.slice_planes(u, cp, solid, sl, float(body.get("slice_pos", 0.5)))
        # texture rows = second display axis: xy -> rows y, xz -> rows z, yz -> rows y (cols z)
        if sl != "yz":
            a, b, s = a.T, b.T, s.T
        out["slice"] = {"axis": sl, "index": idx, "w": int(a.shape[1]), "h": int(a.shape[0]),
                        "speed": viz.b64(a.reshape(-1)), "cp": viz.b64(b.reshape(-1)),
                        "solid": viz.b64(s.reshape(-1).astype(np.uint8), np.uint8)}
    if body.get("field", True):
        v, f = viz.coarse_field(u)
        out["field"] = {"data": viz.b64(v.reshape(-1), np.float16), "shape": list(v.shape[1:]), "factor": f,
                        "origin": c.origin.tolist(), "h": c.h * f}
    return out


def airfoil_info(body):
    name = body.get("name", "naca2412")
    pts = af.coords(name)
    Re = float(body.get("Re", 2e5))
    r = polar2d.polar(pts, Re, n_crit=float(body.get("n_crit", 9)))
    t, xt = af.max_thickness(pts)
    return jsonable({"name": name, "coords": af.repanel(pts, 80), "thickness": t, "x_thickness": xt,
                     "polar": {k: r[k] for k in ("alpha", "cl", "cd", "cm", "xtr_top", "xtr_bot", "confidence")},
                     "cl_max": r["cl_max"], "ld_max": r["ld_max"], "alpha_ldmax": r["alpha_ldmax"],
                     "cm0": r["cm0"], "alpha0": r.get("alpha0")})


def wing_mesh_payload(wdef):
    t = wing.mesh(wdef, n_side=40, dy=0.02).astype(np.float32)
    n = meshmod.vertex_normals(t.astype(np.float64)).astype(np.float32)
    return {"positions": viz.b64(t.reshape(-1)), "normals": viz.b64(n.reshape(-1)), "count": int(t.shape[0] * 3)}


def wing_analyze(body):
    wdef = body["wing"]
    res = wing.analyze(wdef)
    res["mesh"] = wing_mesh_payload(wdef)
    return jsonable(res)


# ---------------------------------------------------------------- projects
def _safe(name):
    n = re.sub(r"[^A-Za-z0-9_.\- ]", "_", name).strip() or "project"
    return n[:80]


def project_list():
    out = []
    for p in sorted(PROJECTS.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text())
            out.append({"name": p.stem, "title": d.get("title", p.stem), "saved": d.get("saved"),
                        "notes": d.get("notes", "")[:200]})
        except Exception:  # noqa: BLE001
            pass
    return out


def project_save(body):
    name = _safe(body.get("name", "project"))
    data = dict(body.get("data") or {})
    data["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
    data.setdefault("title", name)
    (PROJECTS / f"{name}.json").write_text(json.dumps(jsonable(data), indent=2))
    return {"ok": True, "name": name}


def project_load(name):
    p = PROJECTS / f"{_safe(name)}.json"
    return json.loads(p.read_text())


# ----------------------------------------------------------------------------
def info():
    presets = {}
    for p in sorted(PROJECTS.glob("*.json")):
        try:
            d = json.loads(p.read_text())
            if d.get("wing"):
                presets[d.get("title", p.stem)] = d["wing"]
        except Exception:  # noqa: BLE001
            pass
    presets.update(wing.PRESETS)
    return jsonable({
        "backend": backend.info(), "airfoils": af.library_list(), "cells": list(wing.CELLS.keys()),
        "wing_presets": presets, "models": load_models_meta(), "projects": project_list(),
    })


class Handler(BaseHTTPRequestHandler):
    server_version = "FlowAnalyzer/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, payload, ctype="application/json; charset=utf-8"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path, _, qs = self.path.partition("?")
        try:
            if path == "/api/info":
                return self._send(200, info())
            if path == "/api/flow/status":
                return self._send(200, SIM.status())
            if path == "/api/projects":
                return self._send(200, project_list())
            if path == "/api/project":
                m = re.search(r"name=([^&]+)", qs)
                from urllib.parse import unquote
                return self._send(200, project_load(unquote(m.group(1))))
        except Exception as exc:  # noqa: BLE001
            return self._send(400, {"error": str(exc)})
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB / rel).resolve()
        if WEB not in target.parents or not target.is_file():
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript; charset=utf-8"
        return self._send(200, target.read_bytes(), ctype)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            if path == "/api/snapshot":
                fname = Path(self.headers.get("X-Filename", "")).name
                if not re.fullmatch(r"[a-z0-9_-]{1,60}\.png", fname) or not raw.startswith(b"\x89PNG"):
                    raise ValueError("bad snapshot name or data")
                d = ROOT / "docs" / "img"
                d.mkdir(parents=True, exist_ok=True)
                (d / fname).write_bytes(raw)
                return self._send(200, {"ok": True, "path": f"docs/img/{fname}"})
            if path == "/api/flow/upload":
                fname = Path(self.headers.get("X-Filename", "upload.stl")).name
                if not fname.lower().endswith((".stl", ".obj")):
                    raise ValueError("only STL / OBJ")
                (MODELS / fname).write_bytes(raw)
                meta = load_models_meta()
                meta.setdefault(fname, {"title": fname, "rot": []})
                save_models_meta(meta)
                return self._send(200, {"ok": True, "file": fname, "models": meta})
            body = json.loads(raw or b"{}")
            if path == "/api/wing/analyze":
                return self._send(200, compute(lambda: wing_analyze(body)))
            if path == "/api/airfoil":
                return self._send(200, compute(lambda: airfoil_info(body)))
            if path == "/api/flow/start":
                return self._send(200, compute(lambda: flow_start(body)))
            if path == "/api/flow/control":
                act = body.get("action")

                def ctl():
                    if act == "pause":
                        SIM.running = False
                    elif act == "resume" and SIM.case is not None:
                        c = SIM.case
                        if c.solver.step_count / max(1, c.steps_per_flow) >= SIM.target_ft:
                            SIM.target_ft += float(body.get("more", 2.0))
                        SIM.running = True
                    elif act == "stop":
                        SIM.running = False
                        SIM.case = None
                        backend.release()
                    return SIM.status()
                return self._send(200, compute(ctl))
            if path == "/api/flow/viz":
                return self._send(200, compute(lambda: flow_viz(body)))
            if path == "/api/model/meta":
                meta = load_models_meta()
                f = Path(body["file"]).name
                meta.setdefault(f, {})
                meta[f].update({k: body[k] for k in ("rot", "size_m", "title") if k in body})
                save_models_meta(meta)
                return self._send(200, meta)
            if path == "/api/project/save":
                return self._send(200, project_save(body))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._send(400, {"error": str(exc)})
        return self._send(404, {"error": "unknown endpoint"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8824)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    threading.Thread(target=_worker, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Flow Analyzer on http://{a.host}:{a.port}/  ({backend.info()})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
