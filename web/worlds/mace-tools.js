// What the MaCE-Lenia engine needs besides the rule itself: a saved picture back into matter, and the three brushes. Pure functions, tested in tests/test_world_pack.py.
(function (root) {
  "use strict";

  // A saved moment (8 bits a colour, one colour a kind of matter) -> amounts of matter. The picture has lost three things: its brightness scale, everything brighter than
  // white, and the rounding down. The rule never makes or destroys matter, so the amount of each kind is known from the start every world shares; that gives them back:
  // +0.5 for the rounding, the scale from the kind that lost least, and what is missing of a kind goes to its white cells.
  function restore(px, mass) {                       // px: RGBA bytes, N x N; mass: [3] -> {A: (3, N, N), scale: the amount drawn as white}
    const NN = px.length / 4, A = new Float64Array(3 * NN), sum = [0, 0, 0], white = [0, 0, 0];
    for (let c = 0; c < 3; c++) for (let i = 0; i < NN; i++) {
      const v = px[4 * i + c], x = v === 0 ? 0 : v === 255 ? 255 : v + 0.5;
      A[c * NN + i] = x; sum[c] += x; if (v === 255) white[c]++;
    }
    let s = Infinity; for (let c = 0; c < 3; c++) if (sum[c] > 0) s = Math.min(s, mass[c] / sum[c]);
    if (!isFinite(s)) s = 1 / 255;
    for (let c = 0; c < 3; c++) {
      if (!sum[c]) continue;
      const more = (mass[c] - s * sum[c]) / Math.max(white[c], 1), k = white[c] ? s : mass[c] / sum[c];
      for (let i = 0; i < NN; i++) A[c * NN + i] = A[c * NN + i] * k + (white[c] && px[4 * i + c] === 255 ? more : 0);
    }
    return { A, scale: 255 * s };
  }

  function amounts(A, NN) { const m = [0, 0, 0]; for (let c = 0; c < 3; c++) for (let i = 0; i < NN; i++) m[c] += A[c * NN + i]; return m; }

  // Everything within r cells of (x, y); the edges of the world wrap. f(cell, 0 at the centre ... 1 at the rim)
  function within(N, x, y, r, f) {
    const k = Math.ceil(r), cx = Math.round(x), cy = Math.round(y);
    for (let dy = -k; dy <= k; dy++) for (let dx = -k; dx <= k; dx++) {
      const d = Math.sqrt(dx * dx + dy * dy); if (d > r || k > N / 2) continue;
      f((((cy + dy) % N + N) % N) * N + ((cx + dx) % N + N) % N, d / Math.max(r, 1e-9));
    }
  }

  const soft = u => { const v = 1 - u * u; return v * v; };                     // 1 in the middle, 0 at the rim

  // kind: "add" (amount: how much at the centre, one number a kind), "delete", "shuffle" (whole cells change places: every kind keeps its amount exactly)
  function brush(A, N, kind, x, y, r, amount, random = Math.random) {
    const NN = N * N;
    if (kind === "add") within(N, x, y, r, (i, u) => { for (let c = 0; c < 3; c++) A[c * NN + i] += amount[c] * soft(u); });
    else if (kind === "delete") within(N, x, y, r, (i, u) => { const k = u < 0.7 ? 0 : (u - 0.7) / 0.3; for (let c = 0; c < 3; c++) A[c * NN + i] *= k; });
    else if (kind === "shuffle") {
      const at = []; within(N, x, y, r, i => at.push(i));
      for (let j = at.length - 1; j > 0; j--) {
        const k = Math.floor(random() * (j + 1)), a = at[j], b = at[k];
        for (let c = 0; c < 3; c++) { const t = A[c * NN + a]; A[c * NN + a] = A[c * NN + b]; A[c * NN + b] = t; }
      }
    } else throw new Error("unknown brush " + kind);
  }

  const api = { restore, amounts, brush };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.MaceTools = api;
})(typeof self !== "undefined" ? self : this);
