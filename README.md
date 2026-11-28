# Flow Analyzer

Local aerodynamic analysis tool for model aircraft and arbitrary bodies.
Python core on the Apple GPU (MLX + custom Metal kernel), web UI (three.js, no build step).

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install numpy mlx          # mlx = Apple GPU (needed for the 3D solver)
./run.sh                                 # -> http://127.0.0.1:8824/
```

The Wing tab works with numpy only. scipy is **not** used (it is broken on this Mac).

## What it does

### Wing tab — design numbers (fast, ~0.5 s)
- **Vortex lattice method** on the cambered mean surface (`core/vlm.py`): lift, induced drag
  (Trefftz plane), pitching / rolling / yawing moments, span loading, elevon deflection
  (normal rotation), sideslip.
- **Viscous profile drag per strip** with NeuralFoil (`core/polar2d.py`, XFoil-trained
  networks evaluated in plain numpy; skin friction + pressure drag, e^N transition), at the
  local Reynolds number and local cl, with the deflected elevon airfoil on elevon strips.
- **Stability & trim** (`core/wing.py`): neutral point, static margin, Cm0, CLα, Cnβ, Clβ,
  roll authority; trimmed angle of attack and elevon at every airspeed.
- **Performance** with an 18650 Li-ion pack: stall speed, best L/D, minimum power,
  endurance, range, current, sink rate; drag breakdown (profile / induced / extra).
- Airfoils: NACA 4/5-digit generators (5-digit with reflexed camber: `naca23112` = reflex)
  plus the 1665-airfoil library in `~/Documents/BMK_FF_Tools/airfoils/dat`
  (local `airfoils/*.dat` override it). Sections are shape-blended along the span.

### 3D Flow tab — flow field (GPU, minutes)
- **Lattice Boltzmann D3Q19** (`core/lbm.py`), one fused Metal kernel per step,
  ~300–450 M cell updates/s on the M4. Regularized BGK with Smagorinsky LES and a separate
  bulk relaxation (damps acoustic noise), half-way bounce-back walls, velocity inlet,
  absorbing sponge layers at inlet/outlet, periodic sides.
- Voxelizer (`core/voxel.py`): ray-parity cell-centre test for closed meshes, surface shell
  + flood fill for open meshes.
- Forces: momentum exchange (total), wetted-face pressure (pressure part), friction = rest;
  pitching moment about the CG. Time-averaged coefficients and fields.
- Display: streamlines (grid / vertical rake / horizontal rake seeds), moving particles,
  surface Cp or speed, colour slices (side / top / front).
- Bodies: current wing from the Wing tab, sphere, cylinder, any uploaded STL/OBJ
  (orientation and real size stored in `models/models.json`).

### Accuracy notes
- Sphere validation (Re 100, D = 24–34 cells): Cd 1.20 vs 1.09 reference (+10 %, staircase walls).
- VLM: elliptic wing e = 1.01, lift slope within 3–5 % of lifting-surface theory (thin plate).
- The 3D grid is uniform with staircase (half-way bounce-back) walls. Bluff bodies are fine at
  ~25+ cells across. Thin wings are **not** resolved at the 10–20 cells per chord that fit a 1 m
  model in 4.5 M cells: a 4° incidence moves the trailing edge by less than one cell, so the voxel
  wing is the same plate at every small angle and the lift / drag come out wrong (tested
  2026-11-28: rectangular AR 8 wing, CL ~0 at 0° and 4°, CD ~0.25). Use the 3D tab for the flow
  picture (streamlines, separation, pod / fin interference) and the Wing tab for numbers.
  The UI flags this ("Incidence resolved" < 2 cells, "Cells per ref. length" < 50).
  Planned fix: interpolated bounce-back (Bouzidi, sub-cell wall position) + local grid refinement.
- Thin bodies are voxelized with cell-centre parity + the surface shell, and staircase plates are
  sealed against D3Q19 diagonal leaks.
- Memory: ~0.7 GB per million cells; the cell cap is 4.5 M (16 GB machine). Run one case at a time.

## Layout

| Path | Content |
|---|---|
| `core/lbm.py` | GPU lattice Boltzmann solver (Metal kernel source inside) |
| `core/case.py` | 3D case: orientation, domain, units, forces, coefficients |
| `core/voxel.py` | Mesh → solid mask |
| `core/viz.py` | Streamlines, surface values, slices, coarse particle field |
| `core/vlm.py` | Vortex lattice |
| `core/wing.py` | Wing geometry, analysis, trim, performance, mesh export, battery cells |
| `core/polar2d.py` | NeuralFoil (numpy) 2D viscous coefficients; weights in `core/nf_weights` (MIT) |
| `core/airfoil.py` | .dat parsing, NACA generators, blending, flap deflection, Kulfan fit |
| `server.py` | Standard-library HTTP server + JSON API (`API.md`), one GPU worker thread |
| `web/` | UI; three.js r170 vendored in `web/vendor/` (MIT) |
| `projects/` | Saved projects (wing definition, flow settings, results) — also listed as wing presets |
| `models/` | Uploaded meshes (not in git) + `models.json` orientation/size |

## Adding things
- New airfoil: drop a Selig/Lednicer `.dat` into `airfoils/`.
- New battery cell: `CELLS` in `core/wing.py`.
- New wing preset: save a project from the UI (Projects tab).
