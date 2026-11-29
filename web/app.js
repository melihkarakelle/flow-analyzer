import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(d));

/* ------------------------------------------------------------------ api */
async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
let toastTimer = null;
function toast(msg, err = false) {
  const t = $('toast');
  t.textContent = msg; t.className = err ? 'err' : ''; t.style.display = 'block';
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.style.display = 'none'), err ? 6000 : 2500);
}
function b64f32(s) { const b = atob(s); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); }
function b64u8(s) { const b = atob(s); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }
function b64f16(s) {
  const u8 = b64u8(s); const h = new Uint16Array(u8.buffer); const out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const x = h[i], e = (x >> 10) & 31, m = x & 1023, sg = x & 32768 ? -1 : 1;
    out[i] = e === 0 ? sg * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : sg * Infinity) : sg * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

/* ------------------------------------------------------------- colours */
function turbo(t) {
  t = clamp(t, 0, 1);
  const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [clamp(r, 0, 1), clamp(g, 0, 1), clamp(b, 0, 1)];
}
const LN = 256, lutLin = new Float32Array(LN * 3), lutS = new Uint8Array(LN * 3);
{ const c = new THREE.Color(); for (let i = 0; i < LN; i++) { const [r, g, b] = turbo(i / (LN - 1)); lutS.set([r * 255, g * 255, b * 255], i * 3); c.setRGB(r, g, b, THREE.SRGBColorSpace); lutLin.set([c.r, c.g, c.b], i * 3); } }
const RANGES = { speed: { min: 0, max: 1.8, name: 'Speed |V| / V∞' }, cp: { min: -1.5, max: 1.0, name: 'Pressure coefficient Cp' }, clr: { min: 0, max: 1.1, name: 'Section cl / cl_max (cruise)' } };
const lutIdx = (v, key) => { const r = RANGES[key]; return Math.round(clamp((v - r.min) / (r.max - r.min), 0, 1) * (LN - 1)); };
function legend(key) {
  if (!key) { $('legend').style.display = 'none'; return; }
  const r = RANGES[key]; $('legend').style.display = 'block'; $('lname').textContent = r.name;
  const st = []; for (let i = 0; i <= 12; i++) { const [a, b, c] = turbo(i / 12); st.push(`rgb(${a * 255 | 0},${b * 255 | 0},${c * 255 | 0}) ${(i / 12 * 100).toFixed(1)}%`); }
  $('lbar').style.background = `linear-gradient(90deg,${st.join(',')})`;
  $('lticks').innerHTML = [0, 1, 2, 3, 4].map((i) => `<span>${(r.min + (r.max - r.min) * i / 4).toFixed(2)}</span>`).join('');
}

/* --------------------------------------------------------------- three */
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
view.prepend(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0f16);
const camera = new THREE.PerspectiveCamera(40, 1, 0.001, 1000);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x1a1f29, 0.9));
const dl = new THREE.DirectionalLight(0xffffff, 1.5); dl.position.set(-2, 3, 2); scene.add(dl);
const dl2 = new THREE.DirectionalLight(0x88aaff, 0.4); dl2.position.set(2, -1, -2); scene.add(dl2);
const wingGroup = new THREE.Group(), flowGroup = new THREE.Group();
scene.add(wingGroup, flowGroup);
const plainMat = new THREE.MeshStandardMaterial({ color: 0xb9c3cf, metalness: 0.3, roughness: 0.5, side: THREE.DoubleSide });
const colMat = new THREE.MeshStandardMaterial({ vertexColors: true, metalness: 0.05, roughness: 0.6, side: THREE.DoubleSide });
function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
addEventListener('resize', () => { resize(); redrawCharts(); });
function frameObject(obj, dir = [-1.1, 0.7, 1.5]) {
  const box = new THREE.Box3().setFromObject(obj); if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(c);
  camera.position.set(c.x + dir[0] * s * 0.75, c.y + dir[1] * s * 0.75, c.z + dir[2] * s * 0.75);
  camera.near = s / 500; camera.far = s * 50; camera.updateProjectionMatrix();
}
function meshFromPayload(m, swapYZ) {
  const p = b64f32(m.positions), n = b64f32(m.normals);
  if (swapYZ) for (let i = 0; i < p.length; i += 3) { let t = p[i + 1]; p[i + 1] = p[i + 2]; p[i + 2] = t; t = n[i + 1]; n[i + 1] = n[i + 2]; n[i + 2] = t; }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(p, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(n, 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(p.length).fill(0.7), 3));
  g.computeBoundingBox();
  return g;
}
function clearGroup(g) { for (const o of [...g.children]) { g.remove(o); o.geometry?.dispose(); if (o.material && o.material !== plainMat && o.material !== colMat) o.material.dispose?.(); } }

/* -------------------------------------------------------------- charts */
const charts = {};
function chartBox(id, title) {
  if (!charts[id]) {
    const d = document.createElement('div'); d.className = 'chart';
    d.innerHTML = `<h3><span></span><button title="Save chart as PNG">PNG</button></h3><canvas></canvas>`; $('charts').appendChild(d);
    d.querySelector('button').onclick = () => saveChartPNG(id);
    charts[id] = { el: d, cv: d.querySelector('canvas'), spec: null };
  }
  charts[id].el.querySelector('h3 span').textContent = title;
  return charts[id];
}
function download(url, name) {
  // save into the project (docs/img) and also offer a browser download
  fetch(url).then((r) => r.blob()).then((b) => fetch('/api/snapshot', { method: 'POST', headers: { 'X-Filename': name }, body: b }))
    .then((r) => r.json()).then((j) => toast(j.ok ? 'Saved ' + j.path : j.error, !j.ok)).catch((e) => toast(e.message, true));
  const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
}
function saveChartPNG(id) {
  // repaint at 2x on an opaque background so the PNG reads well outside the app
  const c = charts[id]; const cv = c.cv, W = cv.clientWidth, H = cv.clientHeight;
  const out = document.createElement('canvas'); out.width = W * 2; out.height = (H + 26) * 2;
  const g = out.getContext('2d'); g.fillStyle = '#101722'; g.fillRect(0, 0, out.width, out.height);
  g.fillStyle = '#c9d4e3'; g.font = '600 24px system-ui'; g.fillText(c.el.querySelector('h3 span').textContent, 16, 34);
  paintChart(c); g.drawImage(cv, 0, 52, W * 2, H * 2);
  download(out.toDataURL('image/png'), `flow-analyzer-${id}.png`);
}
function saveViewPNG() {
  const pr = renderer.getPixelRatio(); renderer.setPixelRatio(Math.max(2, pr)); resize();
  renderer.render(scene, camera); const url = renderer.domElement.toDataURL('image/png');
  renderer.setPixelRatio(pr); resize(); download(url, `flow-analyzer-${tab === 'flow' ? 'flow' : 'wing'}-3d.png`);
}
function clearCharts() { $('charts').innerHTML = ''; for (const k in charts) delete charts[k]; }
function drawChart(id, title, spec) { const c = chartBox(id, title); c.spec = spec; paintChart(c); }
function redrawCharts() { for (const k in charts) paintChart(charts[k]); }
function niceTicks(a, b, n = 5) {
  if (!(b > a)) { b = a + 1; }
  const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const t = []; for (let v = Math.ceil(a / st) * st; v <= b + 1e-9; v += st) t.push(+v.toFixed(10)); return t;
}
function paintChart(c) {
  const spec = c.spec; if (!spec) return;
  const cv = c.cv, dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const L = 46, R = spec.series.some((s) => s.axis === 'r') ? 46 : 12, T = 18, B = 30;
  const xs = spec.series.flatMap((s) => s.x).filter(Number.isFinite);
  let x0 = spec.xmin ?? Math.min(...xs), x1 = spec.xmax ?? Math.max(...xs);
  const rng = (ax) => { const v = spec.series.filter((s) => (s.axis || 'l') === ax).flatMap((s) => s.y).filter(Number.isFinite); if (!v.length) return null; let a = Math.min(...v), b = Math.max(...v); if (spec[ax + 'zero']) a = Math.min(0, a); const p = (b - a) * 0.06 || 1; return [a - (spec[ax + 'zero'] && a === 0 ? 0 : p), b + p]; };
  const yl = rng('l'), yr = rng('r');
  const X = (v) => L + (v - x0) / (x1 - x0 || 1) * (W - L - R);
  const Y = (v, r) => T + (1 - (v - r[0]) / (r[1] - r[0] || 1)) * (H - T - B);
  g.font = '10.5px system-ui'; g.strokeStyle = '#223047'; g.fillStyle = '#8798ad'; g.lineWidth = 1;
  for (const t of niceTicks(x0, x1)) { const x = X(t); g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke(); g.textAlign = 'center'; g.fillText(+t.toFixed(3), x, H - B + 12); }
  if (yl) for (const t of niceTicks(yl[0], yl[1])) { const y = Y(t, yl); g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.textAlign = 'right'; g.fillText(+t.toFixed(4), L - 4, y + 3); }
  if (yr) for (const t of niceTicks(yr[0], yr[1])) { const y = Y(t, yr); g.textAlign = 'left'; g.fillText(+t.toFixed(4), W - R + 4, y + 3); }
  g.textAlign = 'center'; g.fillText(spec.xlabel || '', (L + W - R) / 2, H - 4);
  for (const m of spec.marks || []) { if (!Number.isFinite(m.x)) continue; const x = X(m.x); g.strokeStyle = m.color || '#556'; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke(); g.setLineDash([]); g.fillStyle = m.color || '#8798ad'; g.textAlign = 'left'; g.fillText(m.label, x + 3, T + 22); }
  let lx = L + 4;
  for (const s of spec.series) {
    const r = (s.axis || 'l') === 'r' ? yr : yl; if (!r) continue;
    g.strokeStyle = s.color; g.lineWidth = s.width || 1.6; g.setLineDash(s.dash || []); g.beginPath(); let pen = false;
    for (let i = 0; i < s.x.length; i++) { if (!Number.isFinite(s.y[i]) || !Number.isFinite(s.x[i])) { pen = false; continue; } const x = X(s.x[i]), y = Y(s.y[i], r); pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }
    g.stroke(); g.setLineDash([]);
    g.fillStyle = s.color; g.textAlign = 'left'; g.fillText(s.label + (s.axis === 'r' ? ' (right)' : ''), lx, 11); lx += g.measureText(s.label + (s.axis === 'r' ? ' (right)' : '')).width + 14;
  }
}

/* ---------------------------------------------------------------- tabs */
let tab = 'wing';
document.querySelectorAll('.tabs button').forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
function setTab(t) {
  tab = t;
  document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === t));
  ['wing', 'flow', 'proj'].forEach((k) => $('tab-' + k).classList.toggle('hidden', k !== t));
  wingGroup.visible = t !== 'flow'; flowGroup.visible = t === 'flow';
  if (t === 'flow') { renderFlowResults(); legend(flowState.mesh ? $('dColor').value : null); }
  else { renderWingResults(); legend(wingState.res ? 'clr' : null); }
  if (t === 'proj') refreshProjects();
}

/* ================================================================ WING */
const wingState = { res: null, def: null };
let INFO = null;

function secRow(s) {
  const tr = document.createElement('tr');
  const f = (v, k, step = '1') => `<td><input data-k="${k}" type="number" step="${step}" value="${v}"></td>`;
  tr.innerHTML = f(Math.round(s.y * 1000), 'y') + f(Math.round(s.x_le * 1000), 'x_le') + f(Math.round((s.z || 0) * 1000), 'z') +
    f(Math.round(s.chord * 1000), 'chord') + f(s.twist || 0, 'twist', '0.1') +
    `<td><input data-k="airfoil" list="afList" value="${s.airfoil}"></td><td><button title="remove">×</button></td>`;
  tr.querySelector('button').onclick = () => { tr.remove(); };
  return tr;
}
function setWingForm(w) {
  $('wName').value = w.name || 'Wing';
  const tb = $('secTable').querySelector('tbody'); tb.innerHTML = '';
  for (const s of w.sections) tb.appendChild(secRow(s));
  const el = w.elevon || {};
  $('elY0').value = Math.round((el.y0 ?? 0) * 1000); $('elY1').value = Math.round((el.y1 ?? 0) * 1000);
  $('elH').value = Math.round((el.hinge ?? 0.78) * 100); $('elMax').value = el.max_deg ?? 18;
  $('mass').value = Math.round((w.mass_kg ?? 0.6) * 1000);
  $('cgx').value = w.cg_x === null || w.cg_x === undefined ? '' : Math.round(w.cg_x * 1000);
  $('sm').value = ((w.target_sm ?? 0.07) * 100).toFixed(1);
  $('xdrag').value = w.extra_drag_cm2 ?? 25;
  const bt = w.battery || {}; $('cell').value = bt.cell || 'Samsung 35E'; $('cs').value = bt.s ?? 3; $('cp').value = bt.p ?? 2;
  const pr = w.propulsion || {}; $('eta').value = pr.eta ?? 0.55; $('avw').value = pr.avionics_w ?? 2;
  $('vcr').value = w.cruise_ms ?? ''; $('ncrit').value = w.n_crit ?? 9;
  wingState.extra = { speeds: w.speeds, rho: w.rho, nu: w.nu, cg_z: w.cg_z };
}
function getWingForm() {
  const secs = [...$('secTable').querySelectorAll('tbody tr')].map((tr) => {
    const o = {}; tr.querySelectorAll('input').forEach((i) => { const k = i.dataset.k; o[k] = k === 'airfoil' ? i.value.trim() : parseFloat(i.value) || 0; });
    return { y: o.y / 1000, x_le: o.x_le / 1000, z: o.z / 1000, chord: o.chord / 1000, twist: o.twist, airfoil: o.airfoil };
  });
  const num = (id, d) => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : d; };
  const w = {
    name: $('wName').value, sections: secs,
    elevon: { y0: num('elY0', 0) / 1000, y1: num('elY1', 0) / 1000, hinge: num('elH', 78) / 100, max_deg: num('elMax', 18) },
    mass_kg: num('mass', 600) / 1000, cg_x: $('cgx').value === '' ? null : num('cgx', 0) / 1000,
    target_sm: num('sm', 7) / 100, extra_drag_cm2: num('xdrag', 25),
    battery: { cell: $('cell').value, s: num('cs', 3), p: num('cp', 2) },
    propulsion: { eta: num('eta', 0.55), avionics_w: num('avw', 2) },
    cruise_ms: $('vcr').value === '' ? null : num('vcr', 12), n_crit: num('ncrit', 9),
  };
  const ex = wingState.extra || {};
  for (const k of ['speeds', 'rho', 'nu', 'cg_z']) if (ex[k] !== undefined && ex[k] !== null) w[k] = ex[k];
  return w;
}
$('addSec').onclick = () => {
  const rows = $('secTable').querySelectorAll('tbody tr'); const last = rows[rows.length - 1];
  const s = { y: 0.1, x_le: 0, z: 0, chord: 0.15, twist: 0, airfoil: 'naca0012' };
  if (last) { const v = [...last.querySelectorAll('input')].map((i) => i.value); Object.assign(s, { y: (+v[0] + 50) / 1000, x_le: +v[1] / 1000, z: +v[2] / 1000, chord: +v[3] / 1000, twist: +v[4], airfoil: v[5] }); }
  $('secTable').querySelector('tbody').appendChild(secRow(s));
};
$('wPreset').onchange = () => { const w = INFO.wing_presets[$('wPreset').value]; if (w) { setWingForm(w); analyzeWing(); } };
$('wAnalyze').onclick = () => analyzeWing();

async function analyzeWing() {
  const w = getWingForm(); wingState.def = w;
  $('wAnalyze').disabled = true; $('viewMsg').textContent = 'Analyzing…';
  try {
    const res = await api('/api/wing/analyze', { wing: w });
    wingState.res = res;
    buildWingView(res);
    if (tab !== 'flow') renderWingResults();
    $('viewMsg').textContent = '';
  } catch (e) { toast(e.message, true); $('viewMsg').textContent = ''; }
  $('wAnalyze').disabled = false;
}

function buildWingView(res) {
  clearGroup(wingGroup);
  const g = meshFromPayload(res.mesh, true);
  // colour by cruise cl/clmax along the span (y in aircraft axes -> z in view)
  const sl = res.spanload, p = g.attributes.position.array, col = g.attributes.color.array;
  const ys = sl.y, ratio = sl.cl.map((c, i) => c / Math.max(1e-3, sl.clmax[i]));
  for (let i = 0; i < p.length; i += 3) {
    const y = Math.abs(p[i + 2]); let k = 0; while (k < ys.length - 1 && ys[k + 1] < y) k++;
    let r; if (y <= ys[0]) r = ratio[0]; else if (k >= ys.length - 1) r = ratio[ys.length - 1]; else { const t = (y - ys[k]) / (ys[k + 1] - ys[k]); r = ratio[k] * (1 - t) + ratio[k + 1] * t; }
    const li = lutIdx(r, 'clr'); col[i] = lutLin[li * 3]; col[i + 1] = lutLin[li * 3 + 1]; col[i + 2] = lutLin[li * 3 + 2];
  }
  const m = new THREE.Mesh(g, colMat); wingGroup.add(m);
  // CG and neutral point markers on the root chord line
  const st = res.stability, s = res.planform.b;
  const mk = (x, color) => { const o = new THREE.Mesh(new THREE.SphereGeometry(s * 0.012, 16, 12), new THREE.MeshBasicMaterial({ color })); o.position.set(x, 0.03 * s, 0); wingGroup.add(o); };
  mk(st.cg_x, 0xffb347); mk(st.x_np, 0x5fd38d);
  const pf = res.planform; const mac = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(pf.x_mac_le, 0.03 * s, pf.y_mac), new THREE.Vector3(pf.x_mac_le + pf.mac, 0.03 * s, pf.y_mac)]), new THREE.LineBasicMaterial({ color: 0x4cc3ff }));
  wingGroup.add(mac);
  if (!wingState.framed) { frameObject(wingGroup, [-0.6, 0.9, 0.9]); wingState.framed = true; }
  if (tab !== 'flow') legend('clr');
}

function card(k, v, cls = '') { return `<div class="card"><div class="k">${k}</div><div class="v ${cls}">${v}</div></div>`; }
function renderWingResults() {
  const res = wingState.res; if (!res) { $('metrics').innerHTML = '<div class="sub">Define a wing and press <b>Analyze wing</b>.</div>'; clearCharts(); return; }
  const pf = res.planform, st = res.stability, b = res.best, cr = res.cruise, ms = res.mass, bt = res.battery;
  const smc = st.static_margin < 0.02 ? 'bad' : st.static_margin < 0.04 || st.static_margin > 0.15 ? 'warn' : 'good';
  const mx = (r, k, d) => (r ? fmt(r[k], d) : '–');
  $('metrics').innerHTML = [
    card('Span / area', `${fmt(pf.b * 1000, 0)} mm · ${fmt(pf.S * 100, 2)} dm²`), card('AR / MAC', `${fmt(pf.AR, 2)} · ${fmt(pf.mac * 1000, 0)} mm`),
    card('Sweep c/4 / taper', `${fmt(pf.sweep_c4_deg, 1)}° · ${fmt(pf.taper, 2)}`),
    card('Mass (battery)', `${fmt(ms.total_kg * 1000, 0)} g (${fmt(ms.battery_kg * 1000, 0)})`), card('Wing loading', `${fmt(ms.wing_loading_gdm2, 1)} g/dm²`),
    card('Battery', `${bt.s}S${bt.p}P ${fmt(bt.Wh, 0)} Wh`),
    card('Static margin', `${fmt(st.static_margin * 100, 1)} %`, smc), card('NP / CG (from root LE)', `${fmt(st.x_np * 1000, 0)} / ${fmt(st.cg_x * 1000, 0)} mm`),
    card('Cm0 / CLα', `${fmt(st.Cm0, 4)} · ${fmt(st.CLa_per_rad, 2)}/rad`),
    card('Cnβ / Clβ (/rad)', `${fmt(st.Cn_beta_per_rad, 4)} · ${fmt(st.Cl_beta_per_rad, 3)}`, st.Cn_beta_per_rad <= 0 ? 'warn' : ''),
    card('Stall speed', `${fmt(b.v_stall, 1)} m/s`), card('Best L/D', `${mx(b.best_ld, 'LD', 1)} @ ${mx(b.best_ld, 'V', 1)} m/s`),
    card('Min power', `${mx(b.min_power, 'P_elec', 1)} W @ ${mx(b.min_power, 'V', 1)} m/s`),
    card('Max endurance', `${b.min_power ? fmt(b.min_power.endurance_min / 60, 2) : '–'} h`, 'good'),
    card('Max range', `${mx(b.max_range, 'range_km', 0)} km @ ${mx(b.max_range, 'V', 1)} m/s`),
    card(`Cruise ${fmt(cr.V, 1)} m/s`, `α ${fmt(cr.alpha, 1)}° · elevon ${fmt(cr.elevon, 1)}°`, cr.elevon_sat ? 'bad' : ''),
    card('Cruise power / current', `${fmt(cr.P_elec, 1)} W · ${fmt(cr.I_A, 2)} A`), card('Cruise endurance', `${fmt(cr.endurance_min / 60, 2)} h · ${fmt(cr.range_km, 0)} km`),
    card('Oswald e (cruise)', fmt(st.oswald_e, 3)), card('NeuralFoil confidence', fmt(cr.confidence, 2), cr.confidence < 0.6 ? 'warn' : ''),
  ].join('');
  const sp = res.speeds.filter((r) => !r.stall), V = sp.map((r) => r.V);
  const marks = [{ x: b.v_stall, label: 'stall', color: '#ff6b6b' }, { x: cr.V, label: 'cruise', color: '#4cc3ff' }];
  clearCharts();
  drawChart('ld', 'L/D and sink rate vs airspeed (trimmed)', { xlabel: 'V (m/s)', marks, series: [
    { x: V, y: sp.map((r) => r.LD), color: '#4cc3ff', label: 'L/D' }, { x: V, y: sp.map((r) => r.sink), color: '#ffb347', label: 'sink m/s', axis: 'r' }] });
  drawChart('pow', 'Electrical power and endurance vs airspeed', { xlabel: 'V (m/s)', marks, series: [
    { x: V, y: sp.map((r) => r.P_elec), color: '#ff6b6b', label: 'P elec (W)' }, { x: V, y: sp.map((r) => r.endurance_min / 60), color: '#5fd38d', label: 'endurance (h)', axis: 'r' }] });
  drawChart('cd', 'Drag breakdown vs airspeed', { xlabel: 'V (m/s)', marks, lzero: true, series: [
    { x: V, y: sp.map((r) => r.CD), color: '#ffffff', label: 'CD' }, { x: V, y: sp.map((r) => r.CDp), color: '#4cc3ff', label: 'profile' },
    { x: V, y: sp.map((r) => r.CDi), color: '#ffb347', label: 'induced' }, { x: V, y: sp.map((r) => r.CDx), color: '#a78bfa', label: 'extra', dash: [4, 3] }] });
  const sl = res.spanload, ymm = sl.y.map((y) => y * 1000);
  drawChart('span', `Span loading at cruise (${fmt(cr.V, 1)} m/s)`, { xlabel: 'y (mm)', lzero: true, series: [
    { x: ymm, y: sl.cl, color: '#4cc3ff', label: 'cl' }, { x: ymm, y: sl.clmax, color: '#ff6b6b', label: 'cl max', dash: [5, 3] },
    { x: ymm, y: sl.cl_c, color: '#5fd38d', label: 'cl·c (m)', axis: 'r' }, { x: ymm, y: sl.elliptic_cl_c, color: '#5fd38d', label: 'elliptic', axis: 'r', dash: [3, 3] }] });
  drawChart('trim', 'Trim: angle of attack and elevon', { xlabel: 'V (m/s)', marks, series: [
    { x: V, y: sp.map((r) => r.alpha), color: '#4cc3ff', label: 'α (°)' }, { x: V, y: sp.map((r) => r.elevon), color: '#ffb347', label: 'elevon (°, +down)' }] });
  drawChart('polar', 'Drag polar (trimmed)', { xlabel: 'CD', series: [{ x: sp.map((r) => r.CD), y: sp.map((r) => r.CL), color: '#4cc3ff', label: 'CL' }] });
}

/* ================================================================ FLOW */
const flowState = { mesh: null, info: null, viz: null, polling: false, particles: null, field: null, lastViz: 0, summary: null };
const pGeom = new THREE.BufferGeometry();
const dotTex = (() => { const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d'); const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.45, 'rgba(255,255,255,.65)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();
const pMat = new THREE.PointsMaterial({ size: 0.01, vertexColors: true, map: dotTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
const points = new THREE.Points(pGeom, pMat); points.frustumCulled = false;
let bodyMesh = null, linesObj = null, sliceObj = null, boxObj = null;

function modelSpec() {
  const v = $('fModel').value, size = parseFloat($('fSize').value);
  if (v === 'sphere' || v === 'cylinder') return { type: v, size_m: size || 0.2 };
  if (v === 'wing') { $('fDom').value = 'compact'; return { type: 'wing', wing: getWingForm() }; }
  return { type: 'file', file: v, size_m: size || undefined };
}
function flowCfg() {
  const n = (id) => { const x = parseFloat($(id).value); return Number.isFinite(x) ? x : null; };
  const cfg = { speed_ms: n('fV') ?? 15, aoa_deg: n('fAoa') ?? 0, sideslip_deg: n('fBeta') ?? 0, resolution: n('fRes') ?? 160, smagorinsky: n('fCs') ?? 0.16, domain: $('fDom').value };
  if (n('fAref')) cfg.ref_area_m2 = n('fAref');
  if (n('fCref')) { cfg.ref_chord_m = n('fCref'); cfg.ref_length_m = n('fCref'); }
  if ($('fModel').value === 'wing' && wingState.res) {
    const pf = wingState.res.planform; if (!cfg.ref_area_m2) cfg.ref_area_m2 = pf.S;
    if (!cfg.ref_chord_m) { cfg.ref_chord_m = pf.mac; cfg.ref_length_m = pf.mac; }
    cfg.moment_ref_m = [wingState.res.stability.cg_x, 0, 0];
  }
  return cfg;
}
function updateModelUI() {
  const v = $('fModel').value; $('rotBox').classList.toggle('hidden', ['sphere', 'cylinder', 'wing'].includes(v));
  const meta = INFO?.models?.[v]; if (meta?.size_m) $('fSize').value = meta.size_m;
  else if (v === 'sphere') $('fSize').value = 0.2; else if (v === 'cylinder') $('fSize').value = 0.1;
  $('fSize').disabled = v === 'wing';
  const n = (id) => parseFloat($(id).value) || 0, res = n('fRes');
  $('fEstimate').textContent = `About ${(res * res * res * 0.9 / 1e6).toFixed(1)}–${(res * res * res * 2.2 / 1e6).toFixed(1)} M cells (cap 4.5 M); ~320 M cell updates/s on this GPU.`;
}
$('fModel').onchange = updateModelUI; $('fRes').oninput = updateModelUI;
document.querySelectorAll('[data-rot]').forEach((b) => (b.onclick = async () => {
  const f = $('fModel').value; const meta = INFO.models[f] || {}; let rot = meta.rot || [];
  if (b.dataset.rot === 'reset') rot = []; else { const [ax, d] = b.dataset.rot.split(','); rot = [...rot, [ax, +d]]; }
  INFO.models = await api('/api/model/meta', { file: f, rot }); toast('Orientation saved: ' + (rot.map((r) => r.join('')).join(' ') || 'none') + ' — press Start');
}));
$('fUpload').onclick = () => $('fFile').click();
$('fFile').onchange = async () => {
  const f = $('fFile').files[0]; if (!f) return;
  const r = await fetch('/api/flow/upload', { method: 'POST', headers: { 'X-Filename': f.name }, body: await f.arrayBuffer() });
  const j = await r.json(); if (!r.ok) { toast(j.error, true); return; }
  INFO.models = j.models; fillModels(); $('fModel').value = j.file; updateModelUI(); toast('Uploaded ' + j.file); $('fFile').value = '';
};
$('wToFlow').onclick = () => { $('fModel').value = 'wing'; updateModelUI(); setTab('flow'); startFlow(); };
$('fStart').onclick = () => startFlow();
$('fPause').onclick = async () => { await api('/api/flow/control', { action: 'pause' }); };
$('fResume').onclick = async () => { await api('/api/flow/control', { action: 'resume', more: parseFloat($('fFt').value) || 2 }); poll(); };

async function startFlow() {
  $('fStart').disabled = true; $('viewMsg').textContent = 'Voxelizing and preparing the GPU lattice…';
  try {
    const r = await api('/api/flow/start', { model: modelSpec(), cfg: flowCfg(), flow_throughs: parseFloat($('fFt').value) || 3 });
    clearGroup(flowGroup); flowGroup.add(points);
    const g = meshFromPayload(r.mesh, false); bodyMesh = new THREE.Mesh(g, plainMat); flowGroup.add(bodyMesh);
    flowState.mesh = g; flowState.domain = r.domain; flowState.summary = r.summary; flowState.viz = null; flowState.field = null;
    const o = r.domain.origin, h = r.domain.h, s = r.domain.shape;
    const box = new THREE.Box3(new THREE.Vector3(...o), new THREE.Vector3(o[0] + s[0] * h, o[1] + s[1] * h, o[2] + s[2] * h));
    boxObj = new THREE.Box3Helper(box, 0x34465f); boxObj.visible = $('dBox').checked; flowGroup.add(boxObj);
    const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(o[0] + 2 * h, g.boundingBox.max.y + (g.boundingBox.max.y - g.boundingBox.min.y) * 0.6 + 0.02, (g.boundingBox.min.z + g.boundingBox.max.z) / 2), r.summary.L_ref_m * 0.6, 0x4cc3ff);
    flowGroup.add(arrow);
    frameObject(bodyMesh); resetParticles(); legend($('dColor').value);
    $('viewMsg').textContent = '';
    poll();
  } catch (e) { toast(e.message, true); $('viewMsg').textContent = ''; }
  $('fStart').disabled = false;
}

async function poll() {
  if (flowState.polling) return; flowState.polling = true;
  try {
    while (true) {
      const st = await api('/api/flow/status');
      flowState.status = st;
      if (tab === 'flow') renderFlowResults();
      if (!st.active) break;
      const now = performance.now();
      if (now - flowState.lastViz > 2500 || !st.running) { await refreshViz(); flowState.lastViz = performance.now(); }
      if (!st.running) { if (st.error) toast(st.error, true); break; }
      await new Promise((r) => setTimeout(r, 1000));
    }
  } catch (e) { toast(e.message, true); }
  flowState.polling = false;
}

async function refreshViz() {
  if (!flowState.mesh) return;
  try {
    const v = await api('/api/flow/viz', { lines: $('dLines').checked, seed: $('dSeed').value, n: +$('dN').value, seed_pos: +$('dSeedPos').value, surface: true, slice: $('dSlice').value, slice_pos: +$('dSlicePos').value, field: true });
    flowState.viz = v;
    if (v.field) { flowState.field = { data: b64f16(v.field.data), shape: v.field.shape, origin: v.field.origin, h: v.field.h }; }
    if (v.lines) flowState.lines = { pts: b64f32(v.lines.pts), speed: b64f32(v.lines.speed), cp: b64f32(v.lines.cp), counts: v.lines.counts };
    else flowState.lines = null;
    if (v.surface) flowState.surface = { speed: b64f32(v.surface.speed), cp: b64f32(v.surface.cp) };
    flowState.slice = v.slice || null;
    paintFlow();
  } catch (e) { toast(e.message, true); }
}

function paintFlow() {
  const key = $('dColor').value;
  // streamlines
  if (linesObj) { flowGroup.remove(linesObj); linesObj.geometry.dispose(); linesObj = null; }
  const L = flowState.lines;
  if (L && $('dLines').checked) {
    const seg = [], col = []; let o = 0; const val = key === 'cp' ? L.cp : L.speed;
    for (const n of L.counts) { for (let i = 0; i < n - 1; i++) { const a = o + i, b = a + 1; seg.push(L.pts[a * 3], L.pts[a * 3 + 1], L.pts[a * 3 + 2], L.pts[b * 3], L.pts[b * 3 + 1], L.pts[b * 3 + 2]); const ia = lutIdx(val[a], key), ib = lutIdx(val[b], key); col.push(lutLin[ia * 3], lutLin[ia * 3 + 1], lutLin[ia * 3 + 2], lutLin[ib * 3], lutLin[ib * 3 + 1], lutLin[ib * 3 + 2]); } o += n; }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    linesObj = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 })); flowGroup.add(linesObj);
  }
  // surface
  if (bodyMesh) {
    const S = flowState.surface;
    if (S && $('dSurface').checked) {
      const v = key === 'cp' ? S.cp : S.speed, c = flowState.mesh.attributes.color.array;
      for (let i = 0; i < v.length; i++) { const li = lutIdx(v[i], key); c[i * 3] = lutLin[li * 3]; c[i * 3 + 1] = lutLin[li * 3 + 1]; c[i * 3 + 2] = lutLin[li * 3 + 2]; }
      flowState.mesh.attributes.color.needsUpdate = true; bodyMesh.material = colMat;
    } else bodyMesh.material = plainMat;
  }
  // slice
  if (sliceObj) { flowGroup.remove(sliceObj); sliceObj.geometry.dispose(); sliceObj.material.map.dispose(); sliceObj.material.dispose(); sliceObj = null; }
  const sl = flowState.slice;
  if (sl) {
    const val = b64f32(key === 'cp' ? sl.cp : sl.speed), so = b64u8(sl.solid), d = new Uint8Array(sl.w * sl.h * 4);
    for (let i = 0; i < val.length; i++) { if (so[i]) { d.set([50, 56, 66, 255], i * 4); continue; } const li = lutIdx(val[i], key); d.set([lutS[li * 3], lutS[li * 3 + 1], lutS[li * 3 + 2], 230], i * 4); }
    const tex = new THREE.DataTexture(d, sl.w, sl.h, THREE.RGBAFormat); tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.LinearFilter; tex.needsUpdate = true;
    const { origin: o, h, shape: s } = flowState.domain; let geo;
    if (sl.axis === 'xy') { geo = new THREE.PlaneGeometry(s[0] * h, s[1] * h); }
    else if (sl.axis === 'xz') { geo = new THREE.PlaneGeometry(s[0] * h, s[2] * h); geo.rotateX(Math.PI / 2); }
    else { geo = new THREE.PlaneGeometry(s[2] * h, s[1] * h); geo.rotateY(-Math.PI / 2); }
    sliceObj = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, depthWrite: false }));
    const c = [o[0] + s[0] * h / 2, o[1] + s[1] * h / 2, o[2] + s[2] * h / 2];
    if (sl.axis === 'xy') c[2] = o[2] + (sl.index + 0.5) * h; else if (sl.axis === 'xz') c[1] = o[1] + (sl.index + 0.5) * h; else c[0] = o[0] + (sl.index + 0.5) * h;
    sliceObj.position.set(...c); flowGroup.add(sliceObj);
  }
}

/* particles */
function seedBox() {
  const bb = flowState.mesh.boundingBox, D = Math.max(bb.max.x - bb.min.x, bb.max.y - bb.min.y, bb.max.z - bb.min.z);
  const pad = 0.12 * D, mh = 0.35 * D; let y0 = bb.min.y - pad, y1 = bb.max.y + pad, z0 = bb.min.z - pad, z1 = bb.max.z + pad;
  if (y1 - y0 < mh) { const m = (y0 + y1) / 2; y0 = m - mh / 2; y1 = m + mh / 2; }
  if (z1 - z0 < mh) { const m = (z0 + z1) / 2; z0 = m - mh / 2; z1 = m + mh / 2; }
  return { x: bb.min.x - 0.35 * D, y0, y1, z0, z1, D, bb };
}
function seedParticle(P, i, spread) {
  const s = seedBox(), mode = $('dSeed').value, pos = +$('dSeedPos').value, r = Math.random;
  let y = s.y0 + r() * (s.y1 - s.y0), z = s.z0 + r() * (s.z1 - s.z0);
  if (mode === 'rake_v') z = s.bb.min.z + pos * (s.bb.max.z - s.bb.min.z) + (r() - 0.5) * s.D * 0.01;
  if (mode === 'rake_h') y = s.y0 + pos * (s.y1 - s.y0) + (r() - 0.5) * s.D * 0.01;
  P.pos[i * 3] = spread ? s.x + r() * s.D * 2.2 : s.x - r() * s.D * 0.15; P.pos[i * 3 + 1] = y; P.pos[i * 3 + 2] = z;
  P.age[i] = 0; P.life[i] = 3 + r() * 5;
}
function resetParticles() {
  const n = +$('dPN').value;
  const P = { n, pos: new Float32Array(n * 3), age: new Float32Array(n), life: new Float32Array(n) };
  pGeom.setAttribute('position', new THREE.BufferAttribute(P.pos, 3)); pGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  flowState.particles = P;
  if (flowState.mesh) { for (let i = 0; i < n; i++) seedParticle(P, i, true); pMat.size = seedBox().D * 0.006; }
}
function fieldAt(x, y, z, out) {
  const F = flowState.field; const [cx, cy, cz] = F.shape, o = F.origin, h = F.h;
  let gx = (x - o[0]) / h - 0.5, gy = (y - o[1]) / h - 0.5, gz = (z - o[2]) / h - 0.5;
  if (gx < 0 || gy < 0 || gz < 0 || gx > cx - 1.001 || gy > cy - 1.001 || gz > cz - 1.001) return false;
  const i = gx | 0, j = gy | 0, k = gz | 0, tx = gx - i, ty = gy - j, tz = gz - k, N = cx * cy * cz, sy = cz, sx = cy * cz;
  for (let d = 0; d < 3; d++) {
    const b = d * N + i * sx + j * sy + k, a = F.data;
    const c00 = a[b] * (1 - tz) + a[b + 1] * tz, c01 = a[b + sy] * (1 - tz) + a[b + sy + 1] * tz;
    const c10 = a[b + sx] * (1 - tz) + a[b + sx + 1] * tz, c11 = a[b + sx + sy] * (1 - tz) + a[b + sx + sy + 1] * tz;
    out[d] = (c00 * (1 - ty) + c01 * ty) * (1 - tx) + (c10 * (1 - ty) + c11 * ty) * tx;
  }
  return true;
}
const _v = [0, 0, 0];
function stepParticles(dt) {
  const P = flowState.particles;
  if (!P || !flowState.field || !$('dParticles').checked || tab !== 'flow') { points.visible = false; return; }
  points.visible = true;
  const col = pGeom.attributes.color.array, k = seedBox().D * 0.45 * dt, key = $('dColor').value;
  for (let i = 0; i < P.n; i++) {
    P.age[i] += dt;
    const ok = fieldAt(P.pos[i * 3], P.pos[i * 3 + 1], P.pos[i * 3 + 2], _v);
    const sp = Math.hypot(_v[0], _v[1], _v[2]);
    if (!ok || P.age[i] > P.life[i] || sp < 0.02) { seedParticle(P, i, false); continue; }
    P.pos[i * 3] += _v[0] * k; P.pos[i * 3 + 1] += _v[1] * k; P.pos[i * 3 + 2] += _v[2] * k;
    const li = lutIdx(key === 'cp' ? 1 - sp * sp : sp, key); col[i * 3] = lutLin[li * 3]; col[i * 3 + 1] = lutLin[li * 3 + 1]; col[i * 3 + 2] = lutLin[li * 3 + 2];
  }
  pGeom.attributes.position.needsUpdate = true; pGeom.attributes.color.needsUpdate = true;
}

function renderFlowResults() {
  const st = flowState.status;
  if (!st || !st.active) { $('metrics').innerHTML = '<div class="sub">Choose a body and press <b>Start</b>. The lattice Boltzmann solver runs on the GPU; results are averaged over the last quarter of the run. Uniform grid with staircase walls: for thin wings the forces need 50+ cells per chord and the chord must rise over several cells at the angle of attack, otherwise use this tab for the flow picture only. Wing lift / drag / stability numbers come from the Wing tab (VLM + NeuralFoil).</div>'; clearCharts(); return; }
  const s = st.summary, m = s.mean || {};
  $('metrics').innerHTML = [
    card('Status', st.running ? 'running' : (s.diverged ? 'diverged' : 'stopped'), st.running ? 'good' : s.diverged ? 'bad' : ''),
    card('Flow-throughs', `${fmt(s.flow_throughs, 2)} / ${fmt(st.target_flow_throughs, 1)}`), card('Grid', `${s.grid.join('×')} (${fmt(s.cells / 1e6, 2)} M)`),
    card('Cell size / voxels', `${fmt(s.h_mm, 2)} mm · ${s.voxel_method}`), card('GPU speed', `${fmt(s.mlups, 0)} MLUPS`), card('Reynolds', Number(s.Re).toExponential(2)),
    card('CL', fmt(m.CL, 4)), card('CD (total)', fmt(m.CD, 4)), card('CD pressure', fmt(m.CDp, 4)), card('CD friction', fmt(m.CDf, 4)),
    card('L/D', fmt(m.LD, 2)), card('Cm (ref)', fmt(m.Cm, 4)), card('Lift', `${fmt(m.lift_N, 2)} N`), card('Drag', `${fmt(m.drag_N, 3)} N`),
    card('Cells per ref. length', `${fmt(s.ref_cells, 1)}${s.ref_cells < 50 ? ' — forces qualitative' : ''}`, s.ref_cells < 50 ? 'warn' : 'good'),
    card('Incidence resolved', `${fmt(s.incidence_cells, 1)} cells${s.incidence_cells < 2 ? ' — lift not resolved' : ''}`, s.incidence_cells < 2 ? 'bad' : ''),
    card('Ref. area / length', `${fmt(s.A_ref_m2 * 1e4, 1)} cm² · ${fmt(s.L_ref_m * 1000, 0)} mm`), card('Speed / q', `${fmt(s.speed_ms, 1)} m/s · ${fmt(m.q_Pa, 1)} Pa`),
  ].join('');
  const h = st.history || []; if (!h.length) { clearCharts(); return; }
  const spf = s.steps / Math.max(1e-9, s.flow_throughs);
  const ft = h.map((r) => r.step / spf);
  clearCharts();
  drawChart('hist', 'Force coefficients during the run', { xlabel: 'flow-throughs', series: [
    { x: ft, y: h.map((r) => r.CL), color: '#4cc3ff', label: 'CL' }, { x: ft, y: h.map((r) => r.CD), color: '#ff6b6b', label: 'CD', axis: 'r' },
    { x: ft, y: h.map((r) => r.CDp), color: '#ffb347', label: 'CDp', axis: 'r', dash: [4, 3] }] });
  drawChart('cm', 'Pitching moment and side force', { xlabel: 'flow-throughs', series: [
    { x: ft, y: h.map((r) => r.Cm), color: '#a78bfa', label: 'Cm' }, { x: ft, y: h.map((r) => r.CY), color: '#5fd38d', label: 'CY', axis: 'r' }] });
}

$('snap').onclick = saveViewPNG;

/* display controls */
const outs = [['dSeedPos', 2], ['dN', 0], ['dPN', 0], ['dSlicePos', 2]];
for (const [id, d] of outs) { const el = $(id), o = $(id + 'V'); el.addEventListener('input', () => (o.textContent = (+el.value).toFixed(d))); }
$('dColor').onchange = () => { legend($('dColor').value); paintFlow(); };
['dLines', 'dSurface'].forEach((id) => ($(id).onchange = () => (flowState.lines || flowState.surface ? refreshViz() : null)));
$('dBox').onchange = () => { if (boxObj) boxObj.visible = $('dBox').checked; };
['dSeed', 'dSeedPos', 'dN'].forEach((id) => $(id).addEventListener('change', () => { refreshViz(); resetParticles(); }));
['dSlice', 'dSlicePos'].forEach((id) => $(id).addEventListener('change', () => refreshViz()));
$('dPN').addEventListener('change', resetParticles);

/* ============================================================ PROJECTS */
async function refreshProjects() {
  const list = await api('/api/projects');
  $('pList').innerHTML = list.length ? '' : '<div class="sub">No saved projects yet.</div>';
  for (const p of list) {
    const d = document.createElement('div'); d.className = 'proj';
    d.innerHTML = `<div><div class="t">${p.title}</div><div class="d">${p.saved || ''} ${p.notes ? '· ' + p.notes.replace(/</g, '&lt;') : ''}</div></div><button>Load</button>`;
    d.querySelector('button').onclick = () => loadProject(p.name); $('pList').appendChild(d);
  }
}
async function loadProject(name) {
  const d = await api('/api/project?name=' + encodeURIComponent(name));
  $('pName').value = name; $('pNotes').value = d.notes || '';
  if (d.wing) { setWingForm(d.wing); wingState.framed = false; }
  if (d.flow) { const f = d.flow; const set = (id, v) => { if (v !== undefined && v !== null) $(id).value = v; };
    set('fV', f.speed_ms); set('fAoa', f.aoa_deg); set('fBeta', f.sideslip_deg); set('fRes', f.resolution); set('fCs', f.smagorinsky); }
  toast('Loaded ' + name); setTab('wing'); analyzeWing();
}
$('pSave').onclick = async () => {
  const name = $('pName').value.trim() || $('wName').value || 'project';
  const wr = wingState.res;
  const data = { title: name, notes: $('pNotes').value, wing: getWingForm(), flow: flowCfg(),
    results: { wing: wr ? { planform: wr.planform, mass: wr.mass, battery: wr.battery, stability: wr.stability, best: wr.best, cruise: wr.cruise } : null,
      flow: flowState.status?.summary || null } };
  try { const r = await api('/api/project/save', { name, data }); toast('Saved projects/' + r.name + '.json'); refreshProjects(); } catch (e) { toast(e.message, true); }
};

/* ================================================================ init */
function fillModels() {
  const sel = $('fModel'), cur = sel.value; sel.innerHTML = '';
  const add = (v, t) => { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.appendChild(o); };
  add('wing', 'Current wing (Wing tab)'); add('sphere', 'Sphere'); add('cylinder', 'Cylinder (spanwise)');
  for (const [f, m] of Object.entries(INFO.models || {})) add(f, m.title || f);
  if (cur) sel.value = cur;
}
async function init() {
  resize();
  INFO = await api('/api/info');
  const b = INFO.backend; $('gpu').textContent = b.gpu ? `GPU: ${b.device} · MLX ${b.mlx}` : 'GPU not available (MLX missing)';
  $('afList').innerHTML = INFO.airfoils.map((a) => `<option value="${a}">`).join('');
  $('cell').innerHTML = INFO.cells.map((c) => `<option>${c}</option>`).join('');
  const ps = Object.keys(INFO.wing_presets); $('wPreset').innerHTML = ps.map((p) => `<option>${p}</option>`).join('');
  fillModels(); updateModelUI();
  const first = INFO.wing_presets[ps[0]]; setWingForm(first); analyzeWing();
  setTab('wing');
  const st = await api('/api/flow/status'); if (st.active) { flowState.status = st; }
}
let last = performance.now();
function loop(now) { const dt = Math.min(0.05, (now - last) / 1000); last = now; stepParticles(dt); controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); }
init().catch((e) => toast(e.message, true));
requestAnimationFrame(loop);
window.__fa = { wingState, flowState, camera, controls, api };
