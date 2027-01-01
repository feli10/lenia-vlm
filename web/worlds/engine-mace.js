// The engine for MaCE-Lenia worlds. The page knows engines only by this shape, so another kind of world needs one more file like this and nothing else:
//   ENGINES[domain] = async (canvas, about, tell) => ({ brushes: [[key, name]...], speeds: [[name, value]...], chip: bool,
//     show(world, picture, step, hurry), again(), pause(on), speed(v), useChip(on), look(box), brush(key, fx, fy, r, first), radius(r) -> share of the canvas })
//   world: {id, rule}; picture: its saved state as a canvas-readable image, or null for "from the beginning"; hurry: grow as fast as possible up to this step; tell({step, sps, matter, chip, why, bad}) is called with every picture.
//   A kind of world without time (pictures, say) leaves brushes and speeds empty and only draws.
"use strict";
self.ENGINES = self.ENGINES || {};
self.ENGINES.mace = async (canvas, about, tell) => {
  const N = about.size, buf = await (await fetch(about.start)).arrayBuffer(), start = new Float32Array(buf);
  if (start.length !== 3 * N * N) throw new Error("the starting state has the wrong size");
  const worker = new Worker("mace-worker.js"), ctx = canvas.getContext("2d");
  const small = document.createElement("canvas"); small.width = small.height = N; const sctx = small.getContext("2d");
  let box = [N / 2, N / 2, N], n = 0, have = false, info = {};
  worker.postMessage({ kind: "setup", size: N, start });
  function draw() {
    const d = window.devicePixelRatio || 1, w = Math.max(1, Math.round(canvas.clientWidth * d));
    if (canvas.width !== w) { canvas.width = w; canvas.height = w; }
    if (!have) return;
    const [cx, cy, side] = box, k = w / side, x0 = cx - side / 2, y0 = cy - side / 2;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {             // the edges wrap: draw the neighbours too
      const x = (a * N - x0) * k, y = (b * N - y0) * k;
      if (x < w && y < w && x + N * k > 0 && y + N * k > 0) ctx.drawImage(small, x, y, N * k, N * k);
    }
  }
  worker.onerror = e => tell({ why: "The simulation stopped: " + (e.message || "unknown error") });
  worker.onmessage = e => {
    const m = e.data; if (m.id !== n) return;                                 // a picture of the world before this one
    if (m.kind === "begun") { info = { chip: m.chip, why: m.why }; tell(info); return; }
    sctx.putImageData(new ImageData(m.px, N, N), 0, 0); have = true; draw();
    tell({ ...info, step: m.step, sps: m.sps, matter: m.matter, bad: m.bad });
  };
  window.addEventListener("resize", draw);
  return {
    brushes: [["add", "Add"], ["delete", "Delete"], ["shuffle", "Shuffle"]], speeds: [["Slow", 15], ["Normal", 60], ["Fast", 2000]], chip: true,
    show(world, picture, step, hurry = 0) {
      let px = null;
      if (picture) { const c = document.createElement("canvas"); c.width = c.height = N; const x = c.getContext("2d", { willReadFrequently: true }); picture(x); px = x.getImageData(0, 0, N, N).data; }
      worker.postMessage({ kind: "load", id: ++n, rule: world.rule, px, step, hurry });
    },
    again() { worker.postMessage({ kind: "again" }); },
    pause(on) { worker.postMessage({ kind: "pause", on }); },
    speed(rate) { worker.postMessage({ kind: "rate", rate }); },
    useChip(on) { worker.postMessage({ kind: "chip", on }); },
    look(b) { box = b || [N / 2, N / 2, N]; draw(); },
    radius(r) { return r / box[2]; },
    brush(key, fx, fy, r, first) { const [cx, cy, side] = box; worker.postMessage({ kind: "brush", brush: key, x: cx + (fx - .5) * side - .5, y: cy + (fy - .5) * side - .5, r, first }); },
  };
};
