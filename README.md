<div align="center">

# Flow Analyzer

**Aerodynamic design and flow visualisation for model aircraft — on the Apple GPU.**

Vortex-lattice + NeuralFoil wing analysis in half a second, and a lattice Boltzmann 3D flow
solver running at ~400 million cell updates per second in a single Metal kernel.

![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M4-black?logo=apple)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![MLX](https://img.shields.io/badge/GPU-MLX%20%2B%20Metal-ff6f00)
![three.js](https://img.shields.io/badge/UI-three.js-049EF4?logo=threedotjs&logoColor=white)
![No build step](https://img.shields.io/badge/build%20step-none-success)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

<img src="docs/img/cessna-streamlines.png" alt="Streamlines and surface speed around a Cessna 172, lattice Boltzmann on the GPU" width="100%">

<sub>Cessna 172 at 50 m/s, α = 4°: streamlines, moving particles and surface speed from the GPU lattice Boltzmann solver (4.5 M cells, 328 MLUPS on an M4).</sub>

</div>

---

## What it does

| | **Wing tab** — design numbers | **3D Flow tab** — flow field |
|---|---|---|
| Method | Vortex lattice on the cambered surface + NeuralFoil viscous strip drag | D3Q19 lattice Boltzmann, regularized BGK + Smagorinsky LES |
| Runs on | CPU (numpy), ~0.5 s per full analysis | Apple GPU (MLX + custom Metal kernel), minutes |
| Gives you | CL, CDi, profile drag, Cm, neutral point, static margin, trim α and elevon, Cnβ / Clβ, span loading, stall speed, L/D, power, **endurance and range on an 18650 pack** | Streamlines, particles, surface Cp / speed, colour slices, time-averaged forces and moments |
| Geometry | Sections (span, sweep, chord, twist, airfoil), elevons, battery, mass, CG | Any closed or open STL / OBJ, or the wing from the Wing tab |

### Wing analysis

<img src="docs/img/ui-wing.png" alt="Wing tab: section table, 3D wing coloured by cl/cl_max, metrics and charts" width="100%">

<img src="docs/img/wing-charts.png" alt="Trimmed L/D, power and endurance, drag breakdown, span loading, trim and drag polar" width="100%">

- **Vortex lattice** (`core/vlm.py`) on the real cambered mean surface: lift, Trefftz-plane induced drag,
  pitch / roll / yaw moments, elevon deflection, sideslip; validated on an elliptic wing (e = 1.01).
- **NeuralFoil** viscous polars (`core/polar2d.py`): XFoil-trained networks re-implemented in plain numpy
  — skin friction + pressure drag with e^N transition, evaluated per strip at its local Reynolds number
  and cl, with the deflected elevon airfoil on elevon strips.
- **Stability and trim** at every airspeed, **performance** with Li-ion cells (Samsung 35E, LG MJ1, Molicel…):
  power, current, sink, endurance, range.
- Airfoils: NACA 4/5-digit generators (5-digit reflex, e.g. `naca23112`), a bundled set of reflexed and
  sailplane sections in `airfoils/` (MH 45–83, S5010/5020, Eppler, SD7037, AG…) and any Selig / Lednicer `.dat`.

### 3D flow

<img src="docs/img/ui-flow.png" alt="3D Flow tab: Cessna 172 streamlines, metrics and force history" width="100%">

<table><tr>
<td width="50%"><img src="docs/img/cessna-cp-slice.png" alt="Pressure coefficient slice with the stagnation region at the propeller"></td>
<td width="50%"><img src="docs/img/flow-charts.png" alt="Force coefficients and moment during the run"></td>
</tr><tr>
<td><sub>Pressure-coefficient slice (side view): stagnation at the nose, voxel body outline.</sub></td>
<td><sub>Force and moment coefficients during the run; values are averaged over the last quarter.</sub></td>
</tr></table>

- **One fused Metal kernel per time step** (`core/lbm.py`, via `mx.fast.metal_kernel`): pull streaming,
  regularized collision, Smagorinsky LES, a separate bulk relaxation that damps acoustic noise,
  half-way bounce-back walls, absorbing sponges at inlet and outlet. ~300–450 MLUPS on an M4.
- **Voxelizer** (`core/voxel.py`): ray parity for closed meshes, surface shell + flood fill for open ones,
  sealing of staircase plates against diagonal leaks.
- **Forces** by momentum exchange (total), wetted-face pressure (pressure part) and the difference (friction);
  pitching moment about the CG.

---

## How it fits together

```mermaid
flowchart LR
  subgraph Browser["Browser UI (web/, three.js)"]
    W[Wing tab] --- F[3D Flow tab] --- P[Projects]
  end
  subgraph Server["server.py (stdlib HTTP, one GPU worker thread)"]
    API[JSON API]
  end
  subgraph Core["core/"]
    VLM[vlm.py<br/>vortex lattice] --> WING[wing.py<br/>trim · stability · performance]
    NF[polar2d.py<br/>NeuralFoil numpy] --> WING
    AF[airfoil.py] --> NF
    VOX[voxel.py] --> CASE[case.py<br/>units · forces]
    LBM[lbm.py<br/>Metal kernel] --> CASE
    CASE --> VIZ[viz.py<br/>streamlines · slices]
  end
  W -- "/api/wing/analyze" --> API --> WING
  F -- "/api/flow/start · status · viz" --> API --> CASE
  P -- "/api/project/*" --> API
  LBM -. MLX .-> GPU[(Apple GPU)]
```

---

## Installation

### Requirements

- **macOS on Apple Silicon** (M1 or newer) for the 3D solver. The Wing tab also runs on Intel Macs, Linux
  and Windows (numpy only).
- **Python 3.10 – 3.12** (`python3 --version`).
- 16 GB RAM is enough: the 3D grid is capped at 4.5 million cells (~3 GB).

### 1. Get the code

```sh
git clone https://github.com/melihkarakelle/flow-analyzer.git
cd flow-analyzer
```

### 2. Create the environment

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt       # numpy + mlx (mlx only on Apple Silicon)
```

That is all — no scipy, no Node, no build step. three.js is vendored in `web/vendor/`, the NeuralFoil
weights in `core/nf_weights/`.

### 3. Run

```sh
./run.sh                                        # → http://127.0.0.1:8824/
```

Open **http://127.0.0.1:8824/** in a browser. The header shows `GPU: Device(gpu, 0) · MLX …` when the GPU
solver is available. Other port: `./run.sh --port 9000`.

### Optional

- **More airfoils:** drop `.dat` files into `airfoils/`, or point `LIBRARY_DIRS` in `core/airfoil.py` at a
  larger library (this Mac uses `~/Documents/BMK_FF_Tools/airfoils/dat`, 1665 sections).
- **Your own meshes:** *3D Flow → Upload STL / OBJ*. Files go to `models/` (not in git); orientation and real
  size are stored in `models/models.json`. The nose must point to −X and the top to +Y — use the rotate
  buttons once, they are remembered.
- **Check the GPU speed:** `.venv/bin/python -c "from core import lbm; print(lbm.benchmark((256,112,112), 50))"`

### Troubleshooting

| Symptom | Fix |
|---|---|
| `GPU not available (MLX missing)` | Not on Apple Silicon, or `pip install mlx` failed — the Wing tab still works |
| Port already in use | `./run.sh --port 8830` |
| 3D run very slow / Mac sluggish | Lower *Resolution*; never run two big 3D cases at once (each holds up to ~3 GB) |
| Airfoil “not found” | Use a name from the list (type to search) or add its `.dat` to `airfoils/` |

---

## Quick start

1. **Wing tab** → pick a preset (e.g. *Flying wing 1600 v2*) → edit sections, elevons, mass, battery →
   **Analyze wing**. The metrics row shows static margin, stall speed, best L/D, endurance; the 3D wing is
   coloured by section cl / cl_max at cruise (red = close to stall).
2. **Send to 3D flow** (or choose a body in the 3D Flow tab) → set airspeed, angle of attack, resolution →
   **Start**. Streamlines, particles and surface colours refresh while it runs; *Continue* adds more
   flow-throughs. Every 3D view and chart has a **PNG** button.
3. **Projects** → save the wing, flow settings and results to `projects/<name>.json`; saved projects also
   appear as wing presets.

---

## Accuracy

| Check | Result |
|---|---|
| VLM, elliptic wing AR 8 | span efficiency e = 1.01, lift slope within 3–5 % of lifting-surface theory |
| VLM, rectangular wings AR 4–40 | lift slope 5 % below Helmbold (thin-plate model, close to real airfoils) |
| LBM, sphere Re 100 | Cd 1.20 vs 1.09 reference (+10 %, staircase walls) |
| LBM, thin wings | **flow picture only** at the 10–20 cells per chord that fit a 1 m model: incidence < 1 cell, forces wrong |

The 3D grid is uniform with staircase walls, so bluff bodies are fine at ~25 cells across but thin wings need
50+ cells per chord. The UI flags under-resolved runs (*Incidence resolved*, *Cells per ref. length*).
**Use the Wing tab for wing lift, drag, stability and endurance numbers.** Planned: interpolated
(Bouzidi) bounce-back and local grid refinement.

---

## Project layout

| Path | Content |
|---|---|
| `core/lbm.py` | GPU lattice Boltzmann solver (Metal kernel source inside) |
| `core/case.py` | 3D case: orientation, domain, units, forces, coefficients |
| `core/voxel.py` | Mesh → solid mask |
| `core/viz.py` | Streamlines, surface values, slices, coarse particle field |
| `core/vlm.py` | Vortex lattice |
| `core/wing.py` | Wing geometry, analysis, trim, performance, mesh export, battery cells |
| `core/polar2d.py` | NeuralFoil (numpy) 2D viscous coefficients |
| `core/airfoil.py` | `.dat` parsing, NACA generators, blending, flap deflection, Kulfan fit |
| `server.py` | Standard-library HTTP server + JSON API ([API.md](API.md)) |
| `web/` | UI (vanilla JS + three.js r170) |
| `projects/` | Saved projects — e.g. `ucan_kanat_1600.json`, a printed 1.6 m long-endurance flying wing |
| `airfoils/` | Bundled airfoil coordinates |

**Extending:** new airfoil → `.dat` in `airfoils/`; new battery cell → `CELLS` in `core/wing.py`;
new wing preset → save a project.

## Credits

- [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) by Peter Sharpe (MIT) — network weights in `core/nf_weights/`
- [three.js](https://threejs.org) (MIT) — vendored in `web/vendor/`
- Airfoil coordinates from the UIUC Airfoil Coordinates Database
- [MLX](https://github.com/ml-explore/mlx) by Apple

## License

MIT — see [LICENSE](LICENSE). Bundled third-party parts keep their own licences (NeuralFoil weights: MIT,
`core/nf_weights/LICENSE-NeuralFoil.txt`; three.js: MIT; airfoil coordinates: UIUC Airfoil Coordinates Database).
