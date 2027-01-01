// Runs one MaCE-Lenia world in the background and sends pictures of it. The rule itself is mace-live's sim.js (precise, the default) or gpu.js (faster, less precise).
"use strict";
importScripts("sim.js", "gpu.js", "mace-tools.js");
const T = self.MaceTools, CHUNK = 24;                                      // ms of computing before a picture is sent
let N = 160, START = null, MASS = null, job = null, sim = null, chip = false, rate = 60, paused = false, scale = null, whole = 1;
let debt = 0, clock = 0, count = 0, countFrom = 0, sps = null, dirty = false, t0 = 0;

class Precise {
  constructor(rule, A) { this.w = new self.MaCE.World(rule, N, A); }
  step(n, until) { let k = 0; while (k < n) { this.w.step(); k++; if (performance.now() > until) break; } return k; }
  read() { return this.w.A; }
  write() {}                                                               // read() gives the world itself
}
let glc = null;
class Chip {
  constructor(rule, A) {
    if (!glc) { const gl = new OffscreenCanvas(8, 8).getContext("webgl2", { antialias: false }); if (!self.MaCEGPU.supported(gl)) throw new Error("no graphics chip"); glc = { gl, w: new self.MaCEGPU.GPUWorld(gl, N) }; }
    this.w = glc.w; this.w.load(rule, A);
  }
  step(n, until) { let k = 0; while (k < n) { const m = Math.min(8, n - k); this.w.step(m); k += m; glc.gl.finish(); if (performance.now() > until) break; } return k; }
  read() { return this.w.read(); }
  write(A) {
    const gl = glc.gl, NN = N * N, px = new Float32Array(4 * NN);
    for (let i = 0; i < NN; i++) { for (let c = 0; c < 3; c++) px[4 * i + c] = A[c * NN + i]; px[4 * i + 3] = 1; }
    gl.bindTexture(gl.TEXTURE_2D, this.w.A[this.w.cur].t); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, N, N, gl.RGBA, gl.FLOAT, px);
  }
}

function brightness(A) { const s = []; for (let i = 0; i < A.length; i += 7) s.push(A[i]); s.sort((a, b) => a - b); return Math.max(s[Math.floor(0.995 * (s.length - 1))], 1e-6); }

function begin() {                                                         // the job's world, from its saved picture or from the start that all worlds share
  let A = START; scale = null; t0 = job.step;
  if (job.px) { const r = T.restore(job.px, MASS); A = r.A; scale = r.scale; }
  let why = null;
  try { sim = chip ? new Chip(job.rule, A) : new Precise(job.rule, A); } catch (e) { why = String(e.message || e); chip = false; sim = new Precise(job.rule, A); }
  whole = MASS[0] + MASS[1] + MASS[2]; debt = 0; clock = performance.now(); count = 0; countFrom = clock; sps = null; dirty = true;
  self.postMessage({ kind: "begun", id: job.id, chip, why });
}

function picture() {
  const A = sim.read(), NN = N * N, px = new Uint8ClampedArray(4 * NN), s = brightness(A);
  scale = scale === null ? s : 0.97 * scale + 0.03 * s;                    // starts at the saved picture's own brightness, so nothing jumps
  for (let i = 0; i < NN; i++) { for (let c = 0; c < 3; c++) px[4 * i + c] = Math.min(1, A[c * NN + i] / scale) * 255; px[4 * i + 3] = 255; }
  const m = T.amounts(A, NN);
  self.postMessage({ kind: "picture", id: job.id, px, step: t0, sps, matter: (m[0] + m[1] + m[2]) / whole, bad: !isFinite(m[0] + m[1] + m[2]) }, [px.buffer]);
  dirty = false;
}

function tick() {
  const now = performance.now();
  if (sim && !paused) {
    const v = job.hurry > t0 ? 5000 : rate;                                 // a world without a saved state is grown as fast as possible until its picture was taken
    debt = Math.min(debt + (now - clock) * v / 1000, Math.max(v / 10, 1));  // steps owed; a slow machine doesn't pile them up
    if (job.hurry > t0) debt = Math.min(debt, job.hurry - t0);
    if (debt >= 1) { const k = sim.step(Math.floor(debt), now + CHUNK); debt -= k; t0 += k; count += k; dirty = true; }
  }
  clock = now;
  if (now - countFrom > 700) { sps = count * 1000 / (now - countFrom); count = 0; countFrom = now; }
  if (sim && dirty) picture();
  setTimeout(tick, debt >= 1 && !paused ? 0 : 12);
}
tick();

self.onmessage = e => {
  const m = e.data;
  if (m.kind === "setup") { N = m.size; START = Float64Array.from(m.start); MASS = T.amounts(START, N * N); }
  else if (m.kind === "load") { job = m; begin(); }
  else if (m.kind === "again") { if (job) begin(); }
  else if (m.kind === "pause") { paused = m.on; debt = 0; clock = performance.now(); }
  else if (m.kind === "rate") { rate = m.rate; debt = 0; }
  else if (m.kind === "chip") {                                            // carry on with the same world on the other engine
    if (m.on === chip || !sim) { chip = m.on; return; }
    const A = Float64Array.from(sim.read()), rule = job.rule; let why = null;
    try { sim = m.on ? new Chip(rule, A) : new Precise(rule, A); chip = m.on; } catch (x) { why = String(x.message || x); }
    self.postMessage({ kind: "begun", id: job.id, chip, why }); dirty = true;
  } else if (m.kind === "brush" && sim) {
    const A = sim.read(), k = m.first ? 0.7 : 0.25;
    T.brush(A, N, m.brush, m.x, m.y, m.r, [0, 0, 0].map(() => k * scale * (0.5 + 0.5 * Math.random())));
    sim.write(A); dirty = true;
  }
};
