# Flow Analyzer API

All endpoints are JSON on `http://127.0.0.1:8824`.

| Method | Path | Body / result |
|---|---|---|
| GET | `/api/info` | backend, airfoil names, battery cells, wing presets (incl. saved projects), models |
| POST | `/api/wing/analyze` | `{wing}` → planform, mass, battery, stability, speeds[], best, cruise, spanload, mesh (base64 float32, aircraft axes) |
| POST | `/api/airfoil` | `{name, Re, n_crit}` → coords, polar (alpha, cl, cd, cm, transition), cl_max, ld_max, cm0 |
| POST | `/api/flow/start` | `{model:{type:'wing'|'sphere'|'cylinder'|'file', ...}, cfg:{speed_ms, aoa_deg, sideslip_deg, resolution, smagorinsky, ref_area_m2, ref_chord_m, moment_ref_m}, flow_throughs, run}` → summary, mesh, domain |
| GET | `/api/flow/status` | running, summary (mean coefficients over the last 25 %), history |
| POST | `/api/flow/control` | `{action:'pause'|'resume'|'stop', more}` |
| POST | `/api/flow/viz` | `{lines, seed, n, seed_pos, surface, slice, slice_pos, field}` → streamlines, surface values, slice, coarse field (float16) |
| POST | `/api/flow/upload` | raw STL/OBJ bytes, header `X-Filename` |
| POST | `/api/model/meta` | `{file, rot:[[axis,deg],…], size_m, title}` |
| GET | `/api/projects` · `/api/project?name=` | list / load |
| POST | `/api/project/save` | `{name, data}` |

Wing definition: see the docstring of `core/wing.py`. Flow axes: x stream, y up, z span.
Aircraft axes (wing): x aft, y right, z up.
