"""outside.py (12-29), offline (made-up models, 64 px worlds). The count on a small table worked out by hand; made-up searches at full size: equal ones are not
called different, planted kinds are; then the whole path on tiny runs, score to report, a stop halfway, and the damage the script must notice."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import asal_illum as AI                                            # noqa: E402
import beyond_random as BR                                         # noqa: E402
import outside as OU                                               # noqa: E402
import taste_search as TS                                          # noqa: E402
from test_beyond_random import DIMS, SD, call, made_up, stops      # noqa: E402
from test_word_map import like_run                                 # noqa: E402


def test_by_hand():
    known = np.array([[0., 0.]])
    X = np.array([[1., 0], [10, 0], [10, 1], [10, 2], [0, 20], [0, -10], [0, -10.5], [.5, 0]], np.float32)
    unit = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    d = OU.nearest(X, known)
    assert np.allclose(d, np.linalg.norm(X, axis=1), atol=1e-4)
    O = OU.Outside(X, unit, d, 3., 1)
    assert O.kinds(np.ones(8, bool)) == [4, 6, 3]                  # farthest first; everything within 3 of a first world belongs to it
    assert O.of([0]) == (2, 2) and O.of([1]) == (3, 3)                       # each search's kinds on its own worlds
    O = OU.Outside(X, unit, d, 3., 2)
    m = []
    assert O.kinds(np.ones(8, bool), m) == [6, 3] and [x.tolist() for x in m] == [[6, 5], [3, 2, 1]] and O.of([0]) == (1, 2) and O.of([1]) == (0, 3)       # a kind needs two worlds of the same search
    Y = np.array([[4., 0], [2.9, 0], [2.8, 0]], np.float32)
    assert OU.Outside(Y, np.zeros(3, int), OU.nearest(Y, known), 3., 2).of([0]) == (0, 1)          # its neighbours are not outside themselves: no kind
    assert OU.Outside(X, unit, d, 99.).of([0, 1]) == (0, 0)
    Y = np.array([[10., 0], [8, 0], [6, 0], [5, 0]], np.float32)                                      # (8, 0) is taken by the first kind, so it can't help the second
    assert OU.Outside(Y, np.zeros(4, int), OU.nearest(Y, known), 2.5, 3).of([0]) == (0, 2)
    A, B = np.arange(10.)[:, None].astype(np.float32), (np.arange(10.) + .25)[:, None].astype(np.float32)
    assert abs(OU.reach_of(A, B, 1.) - .25) < 1e-4
    far = np.array([[10., 0], [10.5, 0], [0, 4]], np.float32)
    z = OU.far_kinds(far, known.astype(np.float32), 4.)                                                # 1.5 reaches is 6: too close to (10, 0), so 9, 12, then 18
    assert np.allclose(z, [[18, 0], [0, 9]], atol=1e-3)


def test_one_strength():
    X = np.array([[3., 4], [.03, .04]])
    assert np.allclose(OU.one_strength(X, 1.), [[.6, .8], [.03, .04]])


def search(seed: int, **k) -> tuple:
    X, s = made_up(seed, **{"keep": .95, **k})                                                          # siblings that look alike
    return X.astype(np.float32), s


def add_kinds(X: np.ndarray, s: np.ndarray, n: int, seed: int) -> tuple:
    """n litters moved far from the usual worlds."""
    rng, X = np.random.default_rng([seed, 77]), X.copy()
    for _ in range(n):
        k = 8 * rng.integers(len(X) // 8)
        X[k:k + 8] += 1.6 * rng.normal(size=DIMS) * SD - X[k:k + 8].mean(0)
    return X.astype(np.float32), s


def test_full_size():
    r1, r2 = search(1001), search(2001)
    reach, equal, kinds = OU.reach_of(r1[0], r2[0]), [], []             # many more tries: see the project doc
    for i in range(4):
        x = OU.versus(search(i), r2, r1[0], reach, 60, i)
        equal.append(x["p"] <= .05)
        y = OU.versus(add_kinds(*search(i), 20, i), r2, r1[0], reach, 60, i)
        kinds.append(y["p"] <= .05 and y["a"] > x["a"] + 10)
    assert sum(equal) <= 1 and all(kinds)
    ill, other = search(9, wide=1.1)[0][::4], search(8)[0]
    step = np.repeat(np.arange(800), 8)
    pl = OU.planted(r1, r2, (step, step), OU.far_kinds(ill, np.concatenate([other, r1[0], r2[0]]), reach), np.concatenate([other, ill]), reach, 40)
    assert len(pl) == OU.TRIES and min(OU.seen_in(pl)) >= 4


def copied(a: Path, b: Path) -> Path:
    shutil.copytree(a, b)
    (b / "set_strong.npz").unlink()
    return b


def setup(tmp: Path) -> list:
    like_run(tmp / "full")
    st = json.loads((tmp / "full" / "state.json").read_text())
    st["settings"].update(max_texture=0, render=72)
    st["args"].update(size=64)
    (tmp / "full" / "state.json").write_text(json.dumps(st))
    argv = ["run", "--out", tmp / "illum", "--like", tmp / "full", "--clip", "fake", "--pop", 24, "--children", 8, "--budget", 64, "--snapshots", "32,64"]
    was = AI.eval_settings
    AI.eval_settings = lambda like, a: AI.argparse.Namespace(**st["settings"], axes=[])
    try:
        call(AI, *argv)
    finally:
        AI.eval_settings = was
    dry = ["--like", tmp / "illum", "--judge", "fake", "--gens", 2, "--children", 3, "--sessions", 8, "--at-once", 4, "--show", 2, "--tastes", "4,11,28,47,51,88,91,94"]
    for name, arm, seed in (("crowd", "crowd", 1), ("one", "one", 1), ("none", "none", 1), ("none2", "none", 2)):
        call(TS, "run", "--out", tmp / name, "--arm", arm, "--seed", seed, *dry)
    call(BR, "score", "--out", tmp / "beyond", *[x for k in ("crowd", "one", "none", "none2") for x in ("--run", f"{k}={tmp / k}")], "--like", tmp / "illum",
         "--nouns", tmp / "full" / "things_concepts.tsv", "--fm", "fake")
    return ["--illum", tmp / "illum", "--beyond", tmp / "beyond", "--fm", "fake", "--upto", 64]


def test_whole_path(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    base = setup(tmp)
    was = OU.PART, OU.PLANT, OU.TRIES
    OU.PART, OU.PLANT, OU.TRIES = 16, 2, 4
    try:
        whole_path(tmp, base)
    finally:
        OU.PART, OU.PLANT, OU.TRIES = was


def whole_path(tmp: Path, base: list) -> None:
    out = tmp / "outside"
    W = OU.bred_by(tmp / "illum", 64)
    m = AI.read_members(tmp / "illum")
    assert len(W) == 64 and sum(w["kept"] for w in W) == len(m) < 64 and [w["it"] for w in W] == sorted(w["it"] for w in W)
    assert [w["id"] for w in OU.bred_by(tmp / "illum", 32)] == [w["id"] for w in W[:32]]
    stops("no step that ends", OU, "score", "--out", tmp / "x0", *base[:-1], 30)

    call(OU, "score", "--out", out, *base)
    call(OU, "report", "--out", out, "--mixes", 20)
    D = OU.Data(out)
    assert not any(str(i).startswith("s") for v in D.ids.values() for i in v) and len(D.starts["clip"]["looks"]) == 16
    assert len(D.ids["illum"]) == sum(w["it"] > 0 for w in W)
    # a world by hand: grown again, drawn and described as beyond_random does it
    i = len(D.ids["illum"]) // 2
    w = {"id": str(D.ids["illum"][i])}
    ea = AI.ea_of(json.loads((tmp / "illum" / "state.json").read_text()))
    frames = TS.grow([OU.Rule.from_dict(next(x["rule"] for x in W if x["id"] == w["id"]))], ea)[0][0][TS.MOMENTS]
    assert np.abs(D.frames("illum", i).astype(int) - frames.reshape(5, 3, 32, 2, 32, 2).mean((3, 5))).max() <= 1
    old = AI.load_set(tmp / "illum", "64")
    if w["id"] in old["ids"]:
        assert np.abs(AI.final_img(frames[-1].astype(np.float32)).astype(int) - old["tiles"][old["ids"].index(w["id"])]).mean() < OU.SAME
    E = BR.embedders("fake", None)["siglip2"]
    tiles = np.stack([AI.final_img(x.astype(np.float32)) for x in frames])
    z = np.stack([E.images(list(BR.recolor(tiles, p))) for p in ("orig", "gbr", "brg")])
    assert np.allclose(D.view["illum"]["siglip2"]["change"][i], z.std(1).mean(0), atol=2e-3)
    # the crowd's pictures are found again too
    f = np.load(tmp / "crowd" / "frames" / f"{D.file['crowd'][0]}.npz")
    assert np.array_equal(D.frames("crowd", 0), f["frames"][list(map(str, f["ids"])).index(str(D.ids["crowd"][0]))])

    R = json.loads((out / "result.json").read_text())
    text = (out / "report.md").read_text()
    for v in OU.VIEWS:
        x = R["views"][v]["crowd"]["none2"]
        known = np.concatenate([D.starts["siglip2"][v], D.view["none"]["siglip2"][v], D.view["illum"]["siglip2"][v]])
        X = D.view["crowd"]["siglip2"][v]
        d = np.linalg.norm(X[:, None] - known[None], axis=2).min(1)
        assert x["out_a"] == (d > R["views"][v]["reach"]["siglip2"]).sum()                       # known = random 1, illumination and the starts, nothing else
        assert (out / "look" / f"{v}.png").exists() and f"## {v.capitalize()}" in text
    assert "What it says" in text

    # stopped halfway: the finished parts are kept, the report waits, the same command goes on
    p = sorted((out / "parts").glob("*.npz"))
    keep = p[0].read_bytes()
    p[-1].unlink()
    stops("parts are there", OU, "report", "--out", out)
    call(OU, "score", "--out", out, *base)
    assert p[0].read_bytes() == keep and p[-1].exists() and OU.Data(out).ids["illum"].tolist() == D.ids["illum"].tolist()
    call(OU, "report", "--out", out, "--mixes", 20)
    assert (out / "report.md").read_text() == text                                               # the same again

    # the verdict follows the marks
    vs, pl, fk = OU.versus, OU.planted, OU.far_kinds
    try:
        OU.planted = lambda *a: [{"p": .01, "a": 9, "b": 1}] * OU.TRIES
        OU.far_kinds = lambda X, *a: X[:OU.PLANT]
        for lead, ok, want in ((.01, .5, "yes, in looks and change"), (.2, .5, "**no.**"), (.01, .001, "nothing. Mend it")):
            OU.versus = lambda A, B, *a, p=lead, q=ok: {**vs(A, B, *a), "all": {"gap": 1, "a": 1, "b": 0}, "gap": 5, "p": p, "p_two_sided": q, "needed": 1.}      # noqa: B023
            call(OU, "report", "--out", out, "--mixes", 5)
            assert want in (out / "report.md").read_text(), want
    finally:
        OU.versus, OU.planted, OU.far_kinds = vs, pl, fk

    # random picking with illumination's mutation: only that and the seed may differ
    dry = ["--like", tmp / "illum", "--judge", "fake", "--gens", 2, "--children", 3, "--sessions", 8, "--at-once", 4, "--show", 2, "--tastes", "4,11,28,47,51,88,91,94", "--arm", "none"]
    call(TS, "run", "--out", tmp / "strong", "--seed", 3, "--mutation", "illumination", *dry)
    got = json.loads((tmp / "strong" / "state.json").read_text())["args"]
    assert got["sched"] == [3., 3.] and got["rings"] == 1. and "rings" not in json.loads((tmp / "none" / "state.json").read_text())["args"]
    call(OU, "mutation", "--out", out, "--strong", tmp / "strong", "--fm", "fake", "--mixes", 10)
    assert (out / "mutation.json").exists() and "By the marks" in (out / "mutation.md").read_text().replace("by the marks", "By the marks")
    stops("mutation and its --seed only", OU, "mutation", "--out", copied(out, tmp / "outside2"), "--strong", tmp / "none", "--fm", "fake")
    stops("was made from", OU, "mutation", "--out", out, "--strong", tmp / "none", "--fm", "fake")
    was = OU.versus, OU.Outside.kinds
    try:
        for n, p, want in ((12, .01, "mutation is enough"), (12, .2, "Open"), (9, .01, "Open"), (6, .01, "alone doesn't do it")):
            OU.Outside.kinds = lambda self, has, members=None, n=n: list(range(n))
            OU.versus = lambda *a, p=p: {"p": p, "a": 1, "b": 0, "out_a": 3, "out_b": 2, "all": {"a": 3, "b": 2}}
            call(OU, "mutation", "--out", out, "--strong", tmp / "strong", "--fm", "fake", "--mixes", 1)
            assert want in (out / "mutation.md").read_text(), want
    finally:
        OU.versus, OU.Outside.kinds = was

    # damage it must notice
    d = tmp / "other"
    shutil.copytree(tmp / "illum", d)
    s = json.loads((d / "state.json").read_text())
    s["settings"]["beta"] = 3.
    (d / "state.json").write_text(json.dumps(s))
    stops("differ in beta", OU, "score", "--out", tmp / "x2", "--illum", d, *base[2:])
    d = tmp / "parent"                                                                          # the log names another parent
    shutil.copytree(tmp / "illum", d)
    t = (d / "log.csv").read_text().splitlines()
    k = next(k for k, x in enumerate(t) if x.startswith("5,") and x.split(",")[1] in m)
    x = t[k].split(",")
    x[2] = "s001" if x[2] != "s001" else "s002"
    (d / "log.csv").write_text("\n".join([*t[:k], ",".join(x), *t[k + 1:]]) + "\n")
    stops("is not the world the run saved", OU, "score", "--out", tmp / "x4", "--illum", d, *base[2:])
    d = tmp / "texture"
    shutil.copytree(tmp / "illum", d)
    t = [x.split(",") for x in (d / "log.csv").read_text().splitlines()]
    (d / "log.csv").write_text("\n".join(",".join([*x[:4], x[4] if x[0] == "it" else "0.9", *x[5:]]) for x in t) + "\n")
    stops("another texture", OU, "score", "--out", tmp / "x5", "--illum", d, *base[2:])
    d = tmp / "swapped"
    shutil.copytree(tmp / "illum", d)
    for f in (d / "snapshots").glob("pop_*.npz"):
        x = np.load(f)
        AI.save_npz(f, ids=x["ids"], Z=x["Z"], tiles=255 - x["tiles"])
    stops("don't look like", OU, "score", "--out", tmp / "x3", "--illum", d, *base[2:])
    stops("other settings", OU, "score", "--out", out, *base[:-1], 32)


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
        print("\nok", f.__name__)
