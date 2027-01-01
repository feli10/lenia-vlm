"""world_pack.py and the viewer's engine (2027-01-01): on small made-up runs, every world file says what the run says and every picture is the right world's; similar worlds
end up next to each other; a saved picture turns back into the right amounts of matter; the brushes do what they say."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("src", "scripts", "tests")]
import asal_illum as AI  # noqa: E402
import long_score as LS  # noqa: E402
import test_long_crowd as TC  # noqa: E402
import world_pack as WP  # noqa: E402
import world_viewer as WV  # noqa: E402

LC = WP.LC
im = lambda f: np.asarray(Image.open(f).convert("RGB")).astype(float)       # noqa: E731


def test_neat():
    rng = np.random.default_rng(0)
    X = np.repeat(np.eye(8) * 10, 12, 0) + rng.normal(0, .3, (96, 8))
    kind, o = np.repeat(np.arange(8), 12), WP.neat(X, 12)
    assert sorted(o) == list(range(96))
    g = kind[o].reshape(8, 12)
    same = np.r_[(g[:, 1:] == g[:, :-1]).ravel(), (g[1:] == g[:-1]).ravel()].mean()
    assert same > .55, same                                                  # by chance 1 in 8; eight perfect blocks of 12 would give about .7
    D = WP.kinds_of(X, np.arange(96), 8)
    assert len({(a, b) for a, b in zip(kind, D.argmin(1))}) == 8
    assert sorted(WP.neat(X[:2], 12)) == [0, 1] and sorted(WP.neat(X[:29], 12)) == list(range(29))


def test_files(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    keep, TC.BP.CLEAN, LC.check, TC.BP.check = (TC.BP.CLEAN, LC.check, TC.BP.check), 0.6, (lambda R: None), (lambda R: None)      # as in test_long_crowd.py
    try:
        return files(tmp)
    finally:
        TC.BP.CLEAN, LC.check, TC.BP.check = keep


def files(tmp: Path) -> Path:
    TC.pilot_call("run", "--out", tmp / "pilot", "--like", TC.like(tmp), "--judge", "fake", "--tastes", "3,47,90", "--pool", 40, "--chunk", 20, "--offer", 3, "--gens", 1, "--children", 3, "--alone", 6, "--go-on")
    TC.pilot_call("cards", "--out", tmp / "pilot")
    TC.call("run", "--out", tmp / "long", "--pilot", tmp / "pilot", "--judge", "fake", "--tastes", "3,47,90", "--starts", 5, "--size", 12, "--at-once", 2, "--go-on")
    R = LC.Run(tmp / "long")
    (tmp / "map").mkdir()
    (tmp / "map" / "state.json").write_text(json.dumps({"args": {"gap": 20, "seed": 1, "init": 4, "init_seed": 4, "mut_scale": 3.0, "sim_batch": 16, **vars(R.ea)}}))
    TC.call("run", "--out", tmp / "illum", "--like", tmp / "map", "--clip", "fake", "--pop", 24, "--children", 32, "--snapshots", "37,389", "--starts", tmp / "long" / "starts.json", "--moments", "--budget", 389, main=AI.main)
    out = tmp / "score"
    out.mkdir()
    E = {m: LS.BR.Quick(e, m) for m, e in LS.embedders("fake", None).items()}
    LS.embed(out, LS.sources(tmp / "long", tmp / "illum"), E)
    last = [str(i) for i in AI.load_set(tmp / "illum", "389")["ids"]]
    (out / "count.json").write_text(json.dumps({"final": last[::2]}))
    (out / "old.json").write_text(json.dumps({"reach": {"siglip2": .01, "clip": .01}}))
    if any(i[0] == "s" for i in last):
        raise AssertionError("the made-up illumination kept a start: make its run longer")
    TC.call("long", "--long", tmp / "long", "--illum", tmp / "illum", "--score", out, "--work", tmp / "v", "--zip", tmp / "viewer.zip", main=WP.main)

    M, T = AI.read_members(tmp / "illum"), WP.THUMB
    S = LS.Scored.moments
    for name in ("long-crowd", "long-random", "long-illum"):
        d = tmp / "v" / "data" / name
        w, rules = json.loads((d / "world.json").read_text()), json.loads((d / "rules.json").read_text())
        W, arm, at = w["worlds"], name[5:], {x["id"]: n for n, x in enumerate(w["worlds"])}
        assert len(at) == len(W) == len(rules) and len(set(w["kept"])) == len(w["kept"])
        kept = {W[n]["id"] for n in w["kept"]}
        assert kept == (set(last) if arm == "illum" else set(R.shelf[arm][5:]))
        need = set()
        for i in kept:
            while i:
                need.add(i)
                i = (M[i] if arm == "illum" else R.world[i])["parent"]
        assert set(at) == need                                               # every world it came from, and no other
        thumbs, states = im(d / "t0.webp"), {}
        for n, x in enumerate(W):
            i, me = x["id"], (M if arm == "illum" else R.world)[x["id"]]
            assert (W[x["p"]]["id"] if x["p"] >= 0 else None) == me["parent"] and x["p"] < n and rules[n] == me["rule"]
            f = S(type("S", (), {"illum": tmp / "illum", "R": R})(), i, arm)
            crop = me["crop"] if arm != "illum" else WP.TS.crop_of(f)
            assert x["c"] == list(crop)
            y, c = n // WP.ACROSS * T, n % WP.ACROSS * T
            assert np.abs(thumbs[y:y + T, c:c + T] - WP.TR.tile(f[-1], crop, T)).mean() < 12, i
            k, s = n // WP.PACK, f.shape[-1]
            if k not in states:
                states[k] = im(d / f"s{k}.webp")
            assert np.array_equal(states[k][:, n % WP.PACK * s:(n % WP.PACK + 1) * s], np.moveaxis(f[-1], 0, -1)), i      # to the bit
            if arm == "illum":
                assert x.get("junk") == (int(i not in last[::2]) if i in kept else None) and x["g"] == -1
                continue
            v = R.world[i].get("visit")
            assert (x["g"] >= 0) == (v is not None)
            if v is not None:
                g, t = w["groups"][x["g"]], R.visit[arm, v]["taste"]
                assert g["prompt"] == (WP.TASTES[t] if arm == "crowd" else None) and g["label"].split()[1] == str(v + 1)
            if arm == "crowd" and i in R.likes:
                assert x["yes"] == sum(p > .5 for p in R.likes[i].values())
        for g in w["groups"]:
            v = int(g["label"].split()[1]) - 1
            k, pic, path = json.loads((d / f"k{g['kin']}.json").read_text()), im(d / f"k{g['kin']}.webp"), R.visit[arm, v]["path"]
            assert len(k["rows"]) == 4
            for y, r in enumerate(k["rows"]):
                assert (r["ids"][r["pick"]] if r["pick"] >= 0 else path[y]) == path[y + 1] and r["junk"] == [int(not R.clean(i)) for i in r["ids"]]
                assert all(R.world[i]["visit"] == v and R.world[i]["arm"] == arm and R.world[i]["rule"] == q and R.world[i]["parent"] == r["parent"] for i, q in zip(r["ids"], r["rules"]))
                for c, i in enumerate(r["ids"]):
                    K = WP.KID
                    assert np.abs(pic[y * K:(y + 1) * K, c * K:(c + 1) * K] - WP.TR.tile(R.moments(i)[-1], R.world[i]["crop"], K)).mean() < 12, i
    # the three compared: everything but junk, once, in the kind it is nearest to; the closest world of another search by hand
    c = json.loads((tmp / "v" / "data" / "compare-long.json").read_text())
    F = [json.loads((tmp / "v" / "data" / e / "world.json").read_text()) for e in c["of"]]
    L = [np.load(tmp / "v" / "data" / e / "looks.npz") for e in c["of"]]
    for s, e in enumerate(F):
        mine = [n for k in c["kinds"] for n in k[s]]
        good = {n for n in e["kept"] if not e["worlds"][n].get("junk")}
        assert len(mine) == c["count"][s] == len(good) and set(mine) == good == {int(n) for n in c["near"][s]}
    look = lambda s, n: L[s]["siglip2"][[str(i) for i in L[s]["ids"]].index(F[s]["worlds"][n]["id"])].astype(np.float32)      # noqa: E731
    some = next(n for n in F[0]["kept"])
    d = {n: np.linalg.norm(look(0, some) - look(2, n)) for n in F[2]["kept"] if not F[2]["worlds"][n]["junk"]}
    got = c["near"][0][str(some)]
    assert got[0] is None and abs(d[got[2][0]] - min(d.values())) < 1e-4 and abs(got[2][1] - min(d.values())) < 2e-3
    # unpacked, it is a complete website; a later zip adds to it
    shutil.rmtree(tmp / "site", ignore_errors=True)
    subprocess.run([sys.executable, "-S", str(ROOT / "scripts" / "world_viewer.py"), "--add", tmp / "viewer.zip", "--dir", tmp / "site", "--only-build"], check=True, capture_output=True)      # -S: nothing installed
    have = {f.name for f in (tmp / "site").iterdir()}
    assert have == {"data", *(f.name for f in WV.PARTS)}
    assert [e["id"] for e in json.loads((tmp / "site" / "data" / "index.json").read_text())["experiments"]] == ["long-crowd", "long-random", "long-illum"]
    return tmp / "site"


NODE = r"""
const T = require(process.argv[1] + "/web/worlds/mace-tools.js"), M = require(process.argv[1] + "/web/mace-live/sim.js"), assert = require("assert");
let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
const N = 64, NN = N * N, sum = (A, c) => { let t = 0; for (let i = 0; i < NN; i++) t += A[c * NN + i]; return t; };
// a world whose picture lost what ours lose: scale, the brightest cells, the rounding
const A = new Float64Array(3 * NN); for (let c = 0; c < 3; c++) for (let i = 0; i < NN; i++) { const y = Math.floor(i / N), x = i % N, d = Math.hypot(y - 30, x - 20 - 8 * c); A[c * NN + i] = d < 14 ? 1.7 * Math.pow(1 - d / 14, 2) * (c + 1) : 0; }
const white = 2.9, px = new Uint8ClampedArray(4 * NN); for (let i = 0; i < NN; i++) { for (let c = 0; c < 3; c++) px[4 * i + c] = Math.floor(Math.min(1, A[c * NN + i] / white) * 255); px[4 * i + 3] = 255; }
const mass = [0, 1, 2].map(c => sum(A, c)), R = T.restore(px, mass);
for (let c = 0; c < 3; c++) assert(Math.abs(sum(R.A, c) / mass[c] - 1) < 1e-9);
assert(Math.abs(R.scale / white - 1) < .03, "scale " + R.scale);
let e = 0; for (let i = 0; i < 3 * NN; i++) e += Math.abs(R.A[i] - A[i]); assert(e / (mass[0] + mass[1] + mass[2]) < .03, "error " + e / (mass[0] + mass[1] + mass[2]));
T.restore(new Uint8ClampedArray(4 * NN), mass);                                            // an empty picture doesn't break it
// brushes
const B = Float64Array.from({ length: 3 * NN }, rnd), C = Float64Array.from(B); T.brush(B, N, "shuffle", 1, 62, 9, null, rnd);
let moved = 0; for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = y * N + x, dx = Math.min(Math.abs(x - 1), N - Math.abs(x - 1)), dy = Math.min(Math.abs(y - 62), N - Math.abs(y - 62)), d = Math.hypot(dx, dy); if (B[i] !== C[i]) { moved++; assert(d <= 9); } }
assert(moved > 230); for (let c = 0; c < 3; c++) assert(Math.abs(sum(B, c) - sum(C, c)) < 1e-9);
const cells = A => Array.from({ length: NN }, (_, i) => [A[i], A[NN + i], A[2 * NN + i]].join()).sort().join("|"); assert(cells(B) === cells(C));      // whole cells changed places
T.brush(C, N, "delete", 30, 30, 8); assert(C[30 * N + 30] === 0 && C[NN + 30 * N + 33] === 0 && C[30 * N + 45] > 0);
const was = sum(C, 1); T.brush(C, N, "add", 30, 30, 8, [1, 2, 3]); assert(Math.abs(C[NN + 30 * N + 30] - 2) < 1e-12 && sum(C, 1) > was); assert.throws(() => T.brush(C, N, "paint", 1, 1, 1));
console.log("ok");
"""


def test_engine():
    if not shutil.which("node"):
        print("node is not installed: the engine's checks were left out")
        return
    r = subprocess.run(["node", "-e", NODE, str(ROOT)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


if __name__ == "__main__":
    test_neat()
    test_engine()
    print("ok", test_files())
