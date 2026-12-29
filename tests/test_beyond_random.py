"""beyond_random.py (12-28), offline (made-up models, 64 px worlds). The measures on small tables worked out by hand; every world lands in its own
session; the whole path on tiny runs, score to verdict; the damage the script must notice; and made-up searches at full size: equal ones are not
called different, more worlds, wider ones and a narrow one are seen, and what the guard does about oddities."""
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

import asal_illum as AI                # noqa: E402
import beyond_random as BR             # noqa: E402
import taste_search as TS              # noqa: E402
import word_map as WM                  # noqa: E402
from test_word_map import like_run     # noqa: E402
from vocab_check import Fake           # noqa: E402


def call(mod, *argv) -> None:
    old = sys.argv
    try:
        sys.argv = ["x"] + [str(x) for x in argv]
        mod.main()
    finally:
        sys.argv = old


def stops(what: str, mod, *argv) -> None:
    try:
        call(mod, *argv)
    except SystemExit as e:
        assert what in str(e), str(e)
    else:
        raise AssertionError(f"should have stopped: {what}")


# ---------- the measures, by hand ----------

def slow_radius(X: np.ndarray, k: int) -> float:
    d = np.linalg.norm(X - X[0], axis=1)
    for _ in range(k - 1):
        d = np.minimum(d, np.linalg.norm(X - X[int(d.argmax())], axis=1))
    return float(d.max())


def test_spread():
    X = np.array([[0., 0], [10, 0], [0, 10], [1, 0], [0, 1]])
    C = BR.Cloud(X, np.arange(5))
    all_ = np.ones((1, 5), bool)
    assert [round(float(C.radius(all_, k)[0]), 4) for k in (1, 2, 3, 5)] == [10, 10, 1, 0]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 8))
    C = BR.Cloud(X, np.repeat(np.arange(40), 10))
    has = rng.random((5, 400)) < .5
    assert np.allclose(C.radius(has, 30, batch=2), [slow_radius(X[h], 30) for h in has], atol=1e-4)       # many sets at once = one by one
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    a, b = has[0], ~has[0]                                                # the two sides of a mix
    ka, kb = C.guard(a, b)
    far = np.where(a, np.sort(np.where(a[None], D, np.inf), axis=1)[:, BR.NTH], np.sort(np.where(b[None], D, np.inf), axis=1)[:, BR.NTH])   # column 0: the world itself
    keep = ka | kb
    assert keep.sum() == 380 and not (ka & b).any() and not (kb & a).any() and far[keep].max() <= far[~keep].min()     # the most isolated of both sides, one limit
    X[:16] *= 8                                                           # one side's oddities don't use up the other side's share, nor protect their own side
    C = BR.Cloud(X, np.repeat(np.arange(40), 10))
    ka, kb = C.guard(np.arange(400) < 200, np.arange(400) >= 200)
    assert not ka[:16].any() and (~ka[:200]).sum() + (~kb[200:]).sum() == 20
    far = lambda Y: np.sort(((Y[:, None] - Y[None]) ** 2).sum(-1), axis=1)[:, BR.NTH]            # noqa: E731
    A, B = rng.normal(size=(300, 8)), rng.normal(size=(500, 8)) * .1      # a wide side beside a dense one: hardly any looked-up neighbour is of the wide side
    C = BR.Cloud(np.concatenate([A, B]), np.zeros(800, int))
    a = np.arange(800) < 300
    assert (np.cumsum(a[C.nb[:300]], axis=1)[:, -1] < BR.NTH).any()
    assert np.allclose(C.lonely(a), far(A), rtol=1e-3) and np.allclose(C.lonely(~a), far(B), rtol=1e-2) and sum((~k).sum() for k in C.guard(a, ~a)) == 800 * 2 - 760
    curve = [(64., 1.), (128., 2.), (192., 3.)]
    assert BR.reach(curve, 2.5) == 160 and BR.reach(curve, 9) is None and BR.reach(curve, .5) == 64


def test_describe():
    e = np.eye(4)
    still, moves = np.stack([e[0]] * 5), np.stack([e[0], e[1], e[0], e[1], e[0]])
    d = BR.describe(np.stack([np.stack([x] * 3) for x in (still, moves)]))
    assert np.allclose(d["looks"][0], e[0]) and np.allclose(np.linalg.norm(d["looks"], axis=1), 1)
    assert np.allclose(d["change"][0], 0) and np.allclose(d["change"][1], [np.sqrt(.24)] * 2 + [0, 0])
    F = Fake(0)
    t = np.random.default_rng(0).integers(0, 256, (1, 5, 32, 32, 3), dtype=np.uint8)
    see = lambda t: BR.describe(BR.embed({"m": lambda x: F.images(list(x))}, np.stack([BR.recolor(t, p) for p in BR.PALETTES], 1))["m"])      # noqa: E731
    a, b = see(t), see(BR.recolor(t, "gbr"))
    assert all(np.allclose(a[k], b[k]) for k in a) and a["change"].max() > 0                     # the same world in other colours is the same world


def test_nouns():
    n = 12
    S, C = np.zeros((3, n)), np.zeros((3, n))
    S[0, :5] = [.9, .5, .4, .3, .2]; C[0, [0, 6, 7, 8, 9]] = .9           # noqa: E702   world 0: noun 0 in both lists
    S[1, [1, 2, 3, 4, 5]] = [.8, .7, .1, .1, .1]; C[1, [1, 6, 7, 8, 9]] = .9      # noqa: E702   world 1: noun 1 in both, noun 2 only SigLIP2
    S[2, [2, 6, 7, 8, 9]] = [.6, .1, .1, .1, .1]; C[2, [2, 6, 7, 8, 9]] = .9      # noqa: E702   world 2: noun 2 in both
    s = BR.Nouns(S, C, np.array([4, 4, 7]))
    v, u = (x.max(0) for x in s.row["siglip2"])
    assert np.allclose(v[:3], [.9, .8, .7]) and np.allclose(u[:3], [.9, .8, .6]) and set(np.nonzero(s.found())[0]) == {0, 1, 2, 6, 7, 8, 9}
    near = np.zeros((n, n), bool)
    near[0, 1] = near[1, 0] = True
    assert 0 in BR.distinct(s.found(), u, near) and 1 not in BR.distinct(s.found(), u, near)
    x = -np.inf
    g = BR.noun_gaps((np.array([[.5, .4, .1]]), np.array([[.5, .4, x]])), (np.array([[.3, .5, .3]]), np.array([[.3, x, .3]])))
    assert abs(g[0] + 0.1 / 3) < 1e-9 and abs(g[1] - .2) < 1e-9           # only noun 0 was found by both
    T = np.eye(5)
    T[1] = [.9, np.sqrt(1 - .81), 0, 0, 0]
    m = BR.near_words(T, 1)
    assert m[0, 1] and m[1, 0] and not m.diagonal().any() and (m == m.T).all()


def test_sessions_of():
    """Sessions 1 and 3 breed the same world, with another litter between them (as in the first round of crowd2-s4)."""
    ws = [{"id": f"k{i}", "parent": p} for i, p in enumerate(["a", "a", "b", "b", "c", "c", "b", "b"])]
    s = {"round": 0, "gen": 1, "worlds": ws, "sessions": [{"n": n} for n in range(4)]}
    at = {0: "a", 1: "b", 2: "c", 3: "b"}
    assert BR.sessions_of(s, at, 2, "x") == [0, 0, 1, 1, 2, 2, 3, 3]
    for bad in (ws[:-1], ws + [{"id": "k8", "parent": "b"}], ws[:-1] + [{"id": "k8", "parent": "z"}]):
        try:
            BR.sessions_of({**s, "worlds": bad}, at, 2, "x")
            raise AssertionError("should have stopped")
        except SystemExit:
            pass


# ---------- made-up searches at full size ----------

DIMS = 40
SD = np.linspace(1.5, .2, DIMS)


def made_up(seed: int, wide: float = 1.0, odd: float = 0.0, families=None, sessions: int = 100, keep: float = .7) -> tuple:
    """The search's own plan with random picks (sessions of 8 x 8, 10 at a time, one world published each) on inherited traits: a child keeps `keep` of its
    parent's traits and draws the rest. families: only so many starting worlds are ever used, as when one taste rules."""
    rng = np.random.default_rng([seed, 5])
    pool, X = list(np.random.default_rng(9).normal(size=(62, DIMS))[:families]), []
    if families:
        pool, keep = [p * .5 for p in pool], .9
    for _ in range(sessions // 10):
        new = []
        for _ in range(10):
            at, path = pool[rng.integers(len(pool))], []
            for _ in range(8):
                kids = keep * at + np.sqrt(1 - keep ** 2) * wide * rng.normal(size=(8, DIMS)) * (.6 if families else 1)
                X.append(kids)
                at = kids[rng.integers(8)]
                path.append(at)
            new.append(path[rng.integers(8)])
        pool += new
    X = np.concatenate(X) * SD
    X[rng.random(len(X)) < odd] *= 2
    return X, np.repeat(np.arange(sessions), 64)


def p_of(a: dict, b: dict, seed: int, mixes: int = 60) -> dict:
    A, B = made_up(2 * seed, **a), made_up(2 * seed + 1, **b)
    return BR.spread_test(*BR.together(*A, *B), mixes, seed)


def test_full_size():
    assert sum(p_of({}, {}, s)["p"] <= .05 for s in range(6)) <= 2                             # equal searches (many more tries: see the project doc)
    assert all(p_of(dict(wide=1.15), {}, s)["p"] <= .05 for s in range(2))                       # a wider one is seen
    assert all(p_of({}, dict(families=6), s)["p"] <= .05 for s in range(2))                      # check c: six families are less spread out
    A, B = made_up(1), made_up(2)
    X, ses = np.concatenate([A[0], B[0]]), np.concatenate([A[1], B[1] + 1000])
    pl = BR.planted(X, ses, 40)
    assert len(pl) == 9 and sum(x["p"] <= .05 for x in pl) >= 7                                  # check b
    was, BR.Cloud.radius = BR.Cloud.radius, lambda self, has, k=0, batch=0: (has.sum(1) * 7919 % 101).astype(float) * 0 + np.random.default_rng(has.sum()).random(len(has))
    try:
        assert sum(x["p"] <= .05 for x in BR.planted(X, ses, 40)) <= 4                           # a measure that sees nothing fails it
    finally:
        BR.Cloud.radius = was
    A, B = made_up(3, odd=.01), made_up(4)                                                      # 1% oddities: the bare radius jumps, the guarded one hardly
    C, n = BR.together(*A, *B)
    sides = [np.arange(n), np.arange(n, 2 * n)]
    bare, kept = C.of(sides, False), C.of(sides)
    assert bare[0] / bare[1] > 1.05 and kept[0] / kept[1] < 1 + (bare[0] / bare[1] - 1) / 2
    assert sum(p_of(dict(odd=.04), {}, s)["p"] <= .05 for s in range(20, 26)) <= 2               # and 4% oddities don't buy a win


# ---------- the whole path on tiny runs ----------

class Twin(Fake):
    """Two made-up models that mostly agree, so that nouns are found."""

    def __init__(self, off: int):
        super().__init__(0)
        self.P = self.P + .05 * np.random.default_rng(off).normal(size=self.P.shape)


def setup(tmp: Path) -> list:
    like_run(tmp / "like")
    st = json.loads((tmp / "like" / "state.json").read_text())
    st["settings"].update(max_texture=0, render=72)
    (tmp / "like" / "state.json").write_text(json.dumps(st))
    ea = AI.argparse.Namespace(**st["settings"], axes=[])
    (tmp / "like" / "snapshots").mkdir()
    ev = AI.evaluate(AI.seed_rules(ea), ea)                              # the starting worlds as the illumination run draws them
    AI.save_npz(tmp / "like" / "snapshots" / "pop_unselected.npz", ids=np.array([f"s{i:03d}" for i in range(len(ev))]),
                Z=np.zeros((len(ev), 4), np.float32), tiles=np.stack([e["img"] for e in ev]))
    dry = ["--like", tmp / "like", "--judge", "fake", "--gens", 2, "--children", 3, "--sessions", 8, "--at-once", 4, "--show", 2, "--tastes", "4,11,28,47,51,88,91,94"]
    for name, arm, seed in (("crowd", "crowd", 1), ("one", "one", 1), ("none", "none", 1), ("none2", "none", 2)):
        call(TS, "run", "--out", tmp / name, "--arm", arm, "--seed", seed, *dry)
    call(WM, "run", "--out", tmp / "wm", "--like", tmp / "like", "--clip", "fake", "--budget", 32, "--snapshots", "32")
    return ["--like", tmp / "like", "--nouns", tmp / "like" / "things_concepts.tsv", "--fm", "fake", "--wordmap", tmp / "wm", "--wordset", "32"]


def test_whole_path(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    base = setup(tmp)
    was = BR.embedders, BR.NEAR, BR.spread_test, BR.noun_test, BR.planted, BR.Nouns.recall
    BR.embedders, BR.NEAR = lambda fm, device: {"clip": Twin(1), "siglip2": Twin(2)}, 1      # 41 nouns: ten neighbours would merge them all
    try:
        whole_path(tmp, base)
    finally:
        BR.embedders, BR.NEAR, BR.spread_test, BR.noun_test, BR.planted, BR.Nouns.recall = was


def whole_path(tmp: Path, base: list) -> None:
    run = lambda *ks: [x for k in ks for x in ("--run", f"{k}={tmp / k}")]             # noqa: E731

    # every world in its own session: the script's reading against the run's own record
    for k in ("crowd", "none"):
        R = TS.Run(tmp / k)
        _, ws = BR.read_run(tmp / k, k)
        assert len(ws) == len(R.world) and sum(w["session"] < 0 for w in ws) == 16
        by = {w["id"]: w["session"] for w in ws}
        for n, s in R.sessions.items():
            assert {by[x["world"]] for x in s["path"][1:]} <= {n}
        assert np.bincount([w["session"] for w in ws if w["session"] >= 0]).tolist() == [6] * 8

    out = tmp / "beyond"
    call(BR, "score", "--out", out, *run("crowd", "one", "none"), *base)
    call(BR, "report", "--out", out, "--mixes", 20)
    text = (out / "report.md").read_text()
    assert "provisional" in text and "a. two random" not in text and "The crowd against" not in text      # nothing about the crowd against random yet
    stops("run `report` first", BR, "page", "--out", out)
    before = (out / "set_crowd.npz").read_bytes()
    call(BR, "score", "--out", out, *run("crowd", "one", "none", "none2"), *base)
    assert (out / "set_crowd.npz").read_bytes() == before                                                       # a scored run is not scored again
    D = BR.Data(out)
    assert {k: len(v) for k, v in D.ids.items() if k != "wordmap"} == {k: 48 for k in ("crowd", "one", "none", "none2")}       # no starting worlds
    assert not any(str(i).startswith("s") for v in D.ids.values() for i in v) and len(D.words) == 41

    # one world by hand: its moments, its looks and change, and its noun scores over the three colour versions of the last moment
    E = BR.embedders("fake", None)["siglip2"]
    f = np.load(tmp / "none" / "frames" / "r00_g1.npz")
    i = list(D.ids["none"]).index(str(f["ids"][0]))
    tiles = np.stack([AI.final_img(m.astype(np.float32)) for m in f["frames"][0]])
    z = np.stack([E.images(list(BR.recolor(tiles, p))) for p in ("orig", "gbr", "brg")])
    m = z.mean((0, 1))
    assert np.allclose(D.view["none"]["siglip2"]["looks"][i], m / np.linalg.norm(m), atol=2e-3)
    assert np.allclose(D.view["none"]["siglip2"]["change"][i], z.std(1).mean(0), atol=2e-3) and z.std(1).max() > .01
    T = np.load(out / "words.npz")["siglip2"][:41]
    want = np.mean([E.images([BR.recolor(tiles[-1:], p)[0]])[0] @ T.T for p in ("orig", "gbr", "brg")], 0)
    assert np.allclose(D.nouns["none"].S[i], want, atol=2e-3)

    call(BR, "report", "--out", out, "--mixes", 20)                       # made-up models give no result worth reading: from here on the checks are made to hold
    st, nt, rec = BR.spread_test, BR.noun_test, BR.Nouns.recall
    good = lambda x: {**x, "gap": .1, "p": .01, "p_two_sided": .5, "needed": 0., "clip_gap": .1}          # noqa: E731
    BR.spread_test = lambda *a: good(st(*a))
    BR.noun_test = lambda *a: {k: good(v) for k, v in nt(*a).items()}
    BR.planted = lambda *a, **k: [{"p": .01, "a": 1., "b": .5}] * 9
    BR.Nouns.recall = lambda self: 9. if len(self.row["siglip2"][0]) == 1 else rec(self)          # the word map has one row
    call(BR, "report", "--out", out, "--mixes", 20)
    c = json.loads((out / "checks.json").read_text())
    text = (out / "report.md").read_text()
    assert all(c["good"].values()) and c["crowd"]["looks"] and "More varied looks: yes" in text and "| more: change |" in text
    call(BR, "page", "--out", out)
    stops("page_key.json exists", BR, "page", "--out", out)
    K = json.loads((out / "page_key.json").read_text())
    assert "/*" not in (out / "page.html").read_text() and K["worlds"] and K["pairs"]
    line = lambda some: "Worlds: " + " ".join(f"{i + 1}{'Y' if some(x) else 'N'}" for i, x in enumerate(K["worlds"])) + " Pairs: " + " ".join(      # noqa: E731
        f"{i + 1}{x['crowd_side']}" for i, x in enumerate(K["pairs"]))
    was = BR.LEAST
    n = {v: sum(x["run"] == "crowd" and x["view"] == v for x in K["worlds"]) for v in BR.VIEWS}
    BR.LEAST = 1
    try:
        call(BR, "verdict", "--out", out, "--answers", line(lambda x: x["run"] == "crowd" and x["view"] == "looks"))
        text = (out / "verdict.md").read_text()
        assert f"**{n['looks']} of {n['looks']}**" in text and "yes, in looks.**" in text and f"**0 of {n['change']}**" in text      # each number on its own worlds
        assert f"preferred in {len(K['pairs'])} of {len(K['pairs'])}" in text
        call(BR, "verdict", "--out", out, "--answers", line(lambda x: False))
        assert "no claim.** The numbers said yes" in (out / "verdict.md").read_text()
    finally:
        BR.LEAST = was
    stops("missing", BR, "verdict", "--out", out, "--answers", line(lambda x: True).rsplit(" ", 1)[0])
    c["crowd"].update(looks=False, change=False, better=False)
    (out / "checks.json").write_text(json.dumps(c))
    (out / "page.html").unlink()
    call(BR, "page", "--out", out, "--force")
    assert not (out / "page.html").exists()                               # nothing said yes: nothing to ask Felix
    BR.spread_test = lambda *a: {**good(st(*a)), "p": .9}                 # the main number fails check c: the crowd isn't judged
    call(BR, "report", "--out", out, "--mixes", 20)
    assert "Stop: the main number" in (out / "report.md").read_text() and "The crowd against" not in (out / "report.md").read_text()

    # damage it must notice
    def broken(name: str, src: str, hurt) -> Path:
        d = tmp / name
        shutil.copytree(tmp / src, d)
        hurt(d)
        return d
    go = lambda *kv: ["score", "--out", tmp / f"x{len(list(tmp.iterdir()))}", *[x for k, v in kv for x in ("--run", f"{k}={v}")], *base]             # noqa: E731
    stops("not finished", BR, *go(("none", broken("cut", "none", lambda d: (d / "steps" / "r01_g2.json").unlink()))))
    stops("share", BR, *go(("none", tmp / "none"), ("none2", broken("same", "none", lambda d: None))))
    stops("not what", BR, *go(("crowd", tmp / "none")))

    def swap(d):                                                          # frames of another generation under this one's name
        shutil.copy(d / "frames" / "r01_g1.npz", d / "frames" / "r01_g2.npz")
    stops("does not hold the worlds", BR, *go(("none", broken("mixed", "none", swap))))

    def dim(d):                                                           # drawn another way
        f = d / "frames" / "r00_g0.npz"
        x = np.load(f)
        AI.save_npz(f, ids=x["ids"], frames=x["frames"][:, :, ::-1])
    stops("not drawn like", BR, *go(("none", broken("dim", "none", dim))))


def test_deck():
    """Full-size page from made-up searches: 16 worlds a side for each number, one per session, each beyond what the other side has; 20 pairs, sides even."""
    rng = np.random.default_rng(1)
    W = rng.normal(size=(DIMS, 300))

    class D:
        ids, session, view, nouns, near = {}, {}, {}, {}, np.zeros((300, 300), bool)
        pair = BR.Data.pair
    for i, k in enumerate(("crowd", "none", "none2")):
        X, s = made_up(i)
        D.ids[k], D.session[k], D.view[k] = np.arange(len(X)), s, {"siglip2": {"looks": X, "change": np.abs(X[:, ::-1])}}
        D.nouns[k] = BR.Nouns(X @ W + rng.normal(size=(len(X), 300)), X @ W + rng.normal(size=(len(X), 300)), s)
    D.pair = lambda a, b, view: BR.Data.pair(D, a, b, view)
    K = BR.deck(D, 0)
    w = K["worlds"]
    assert len(w) == 64 and all(sum(x["view"] == v and (x["run"] == "crowd") == c for x in w) == 16 for v in BR.VIEWS for c in (True, False))
    assert len({(x["view"], x["run"], int(D.session[x["run"]][x["world"]])) for x in w}) == 64
    assert {x["view"] for x in BR.deck(D, 0, ("change",), n_pairs=0)["worlds"]} == {"change"} and not BR.deck(D, 0, ("change",), n_pairs=0)["pairs"]
    for x in w:
        X, Y = (D.view[k]["siglip2"][x["view"]] for k in (x["run"], x["beyond"]))
        near = lambda i: np.linalg.norm(Y - X[i], axis=1).min()                                 # noqa: E731
        assert near(x["world"]) > np.median([near(i) for i in range(0, len(X), 160)])
    for r in ("none", "none2"):
        p = [x for x in K["pairs"] if x["run"] == r]
        assert len(p) == 10 and sum(x["crowd_side"] == "L" for x in p) == 5
    assert len({x["noun"] for x in K["pairs"]}) == 20 == len({x["crowd"] for x in K["pairs"]})
    assert json.dumps(K) == json.dumps(BR.deck(D, 0)) != json.dumps(BR.deck(D, 1))


def test_quick():
    """The quick way into the real models (untrained copies, if PyTorch is installed) gives what vocab_check's own way gives."""
    try:
        import torch
        import transformers as tf
    except ImportError:
        print("no PyTorch here: test_quick left out")
        return
    import vocab_check as VC
    from lenia.embed import ClipScorer
    small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    s = VC.Siglip2.__new__(VC.Siglip2)
    s.torch, s.device = torch, "cpu"
    s.m = tf.SiglipModel(tf.SiglipConfig(vision_config={**small, "image_size": 224, "patch_size": 16}, text_config=small)).eval()
    s.proc = tf.SiglipImageProcessor(size={"height": 224, "width": 224})
    c = VC.Clip.__new__(VC.Clip)
    c.s = ClipScorer.__new__(ClipScorer)
    c.s.model, c.s.device, c.s.torch = "x", "cpu", torch
    c.s.m = tf.CLIPModel(tf.CLIPConfig(vision_config={**small, "image_size": 224, "patch_size": 32}, text_config=small, projection_dim=32)).eval()
    c.s.proc = tf.CLIPImageProcessor(size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224})
    t = np.random.default_rng(0).integers(0, 256, (6, 28, 28, 3), dtype=np.uint8).repeat(8, 1).repeat(8, 2)
    for name, e in (("siglip2", s), ("clip", c)):
        q = BR.Quick(e, name)
        z = q(t)
        assert q.ok and np.allclose(z, e.images(list(t)), atol=2e-3), name
        q = BR.Quick(e, name)
        q.raw = lambda t: np.eye(32)[:len(t)]                             # a quick way that is wrong is noticed and not used
        assert np.allclose(q(t), e.images(list(t)), atol=1e-5) and q.ok is False


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
        print("\nok", f.__name__)
