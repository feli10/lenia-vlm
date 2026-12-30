"""long_crowd.py and long_audit.py (12-30), offline: small real worlds with the fake judge run through and resume to the same result; a full-size run on made-up
worlds keeps every rule and goes deep; the checker catches damage; illumination begins from the same starts and saves every world."""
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
import breed_pays as BP                # noqa: E402
import long_crowd as LC                # noqa: E402
from lenia.sim import Rule             # noqa: E402
from long_audit import audit           # noqa: E402
from test_breed_pays import call as pilot_call, like      # noqa: E402


def call(*argv, main=LC.main) -> None:
    old, sys.argv = sys.argv, ["x"] + [str(x) for x in argv]
    try:
        main()
    finally:
        sys.argv = old


def fails(f, word: str) -> None:
    try:
        f()
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"went on, although it should have stopped: {word}")


def test_offer():
    a = {"newest": 4, "any": 4, "takes": 3, "family": 2}
    root = {i: "ABC"[i % 3] if i > 5 else str(i) for i in range(20)}
    for k in range(200):
        o = LC.offer(list(range(20)), root, {19: 3, 18: 2}, a, np.random.default_rng(k))
        assert o[:4] == [18, 17, 16, 15] and 19 not in o and len(o) == len(set(o)) == 8
        assert max(sum(root[i] == r for i in o) for r in root.values()) <= 2
    seen = np.mean([[i in LC.offer(list(range(20)), root, {}, a, np.random.default_rng(k)) for i in range(6)] for k in range(2000)], 0)
    assert np.ptp(seen) < .06                                             # the random part favours nobody
    assert LC.offer([1, 2], {1: "a", 2: "b"}, {1: 3, 2: 3}, a, np.random.default_rng(0)) == []


def test_small_run(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    was, BP.CLEAN = BP.CLEAN, 0.6                                         # the fake judge answers at random: about 4 in 10 are clean then
    keep, LC.check, BP.check = (LC.check, BP.check), (lambda R: None), (lambda R: None)      # the checkers know only the real junk rule: tested below
    try:
        pilot_call("run", "--out", tmp / "pilot", "--like", like(tmp), "--judge", "fake", "--tastes", "3,47,90", "--pool", 40, "--chunk", 20, "--offer", 3, "--gens", 1, "--children", 3, "--alone", 6, "--go-on")
        pilot_call("cards", "--out", tmp / "pilot")
        go = ["run", "--out", tmp / "a", "--pilot", tmp / "pilot", "--judge", "fake", "--tastes", "3,47,90", "--starts", 5, "--size", 6, "--at-once", 2, "--go-on"]
        call(*go, "--visits", 2)
        assert len(LC.Run(tmp / "a").steps) == 5
        shutil.copytree(tmp / "a", tmp / "b")
        call(*go)
        A = LC.Run(tmp / "a")
        call("run", "--out", tmp / "b", "--visits", 4, "--go-on")
        for f in ("r001_g3", "r001_g4"):                                  # stopped in the middle of a round
            (tmp / "b" / "steps" / f"{f}.json").unlink()
        call("run", "--out", tmp / "b", "--go-on")
        B = LC.Run(tmp / "b")
        assert A.shelf == B.shelf and [[v["world"] for v in s["visits"]] for s in A.steps] == [[v["world"] for v in s["visits"]] for s in B.steps] and A.likes == B.likes
        assert len(A.steps) == 15 and len(A.world) == 5 + 6 * 2 * 4 * 8
        cards = {c[x] for c in json.loads((tmp / "pilot" / "cards_key.json").read_text()) for x in ("left", "right")}
        assert not cards & set(A.shelf["crowd"][:5]) and A.shelf["crowd"][:5] == A.shelf["random"][:5]
        for (k, n), v in A.visit.items():
            assert v["published"] is None or v["published"] in v["path"][1:] and A.clean(v["published"]) and (tmp / "a" / "films" / f"{v['published']}.npz").exists()
            if v["published"]:
                assert np.array_equal(np.load(tmp / "a" / "films" / f"{v['published']}.npz")["film"][LC.TS.MOMENTS], A.moments(v["published"]))
        a, b = A.visit["crowd", 0]["path"][1], A.visit["random", 0]["path"][1]
        assert A.world[a]["rule"] != A.world[b]["rule"]
        assert all(ok for k, ok, _ in audit(tmp / "a") if k == "frames")
        shutil.copytree(tmp / "a", tmp / "mixed")
        d = dict(np.load(tmp / "mixed" / "frames" / "r002_g4.npz"))
        AI.save_npz(tmp / "mixed" / "frames" / "r002_g4.npz", ids=d["ids"], frames=d["frames"][::-1])
        assert not all(ok for k, ok, _ in audit(tmp / "mixed") if k == "frames")
        for name, f, word in (("lost", "frames/r001_g2.npz", "missing or damaged"), ("gap", "steps/r001_g2.json", "missing")):
            shutil.copytree(tmp / "a", tmp / name)
            (tmp / name / f).unlink()
            fails(lambda: call("run", "--out", tmp / name, "--go-on"), word)      # noqa: B023
        (tmp / "a" / "frames" / "r001_g2.npz").write_bytes((tmp / "a" / "frames" / "r001_g2.npz").read_bytes()[:5000])       # half a file
        fails(lambda: call("run", "--out", tmp / "a", "--go-on"), "missing or damaged")
        illumination(tmp, tmp / "b")
    finally:
        BP.CLEAN = was
        LC.check, BP.check = keep


def illumination(tmp: Path, long: Path) -> None:
    ea = LC.Run(long).ea
    rules = [Rule.from_dict(w["rule"]) for w in json.loads((long / "starts.json").read_text())["worlds"]]
    one, five = AI.evaluate(rules, ea), AI.evaluate5(rules, ea)
    for x, y in zip(one, five):                                           # the same numbers as without the moments
        assert np.array_equal(x["img"], y["img"]) and all(x[k] == y[k] for k in ("bodies", "motion", "texture", "coverage"))
    (tmp / "map").mkdir()                                                 # as the full run's map folder: the settings are among its args
    base = {"gap": 20, "seed": 1, "init": 4, "init_seed": 4, "mut_scale": 3.0, "sim_batch": 16, **vars(ea)}
    (tmp / "map" / "state.json").write_text(json.dumps({"args": base}))
    try:
        go = ["run", "--like", tmp / "map", "--clip", "fake", "--pop", 12, "--children", 4, "--snapshots", "9,21", "--starts", long / "starts.json", "--moments"]
        call(*go, "--out", tmp / "i", "--budget", 21, main=AI.main)
        st = json.loads((tmp / "i" / "state.json").read_text())
        files = sorted((tmp / "i" / "moments").glob("i*.npz"))
        assert st["sims"] == 21 and len(files) == 5 and [len(np.load(f)["ids"]) for f in files] == [5, 4, 4, 4, 4]
        d = np.load(files[0])
        assert [json.loads(str(r)) for r in d["rule"]] == [json.loads(json.dumps(r.to_dict())) for r in rules] and d["frames"].shape[1:] == (5, 3, 64, 64)
        lg = LC.Run(long)
        mine = np.stack([lg.moments(i)[-1] for i in lg.shelf["crowd"][:5]]).astype(int)                   # the last moment of a start: the same body in both searches
        assert np.corrcoef(mine.ravel(), d["frames"][:, -1].astype(int).ravel())[0, 1] > .99
        (tmp / "map" / "state.json").write_text(json.dumps({"args": {**base, "beta": 3.0}}))
        fails(lambda: call(*go, "--out", tmp / "j", "--budget", 9, main=AI.main), "differently")
    finally:
        shutil.rmtree(tmp / "map")


class Made:
    """Made-up worlds. A world is 36 hidden numbers and a junk level; a child keeps less of its parent the stronger the mutation. A taste likes one direction."""

    def __init__(self, seed: int = 5, junk: float = -.5):
        self.rng, self.z, self.base = np.random.default_rng(seed), {}, junk
        self.dirs = np.random.default_rng(6).normal(size=(113, 36))
        self.dirs /= np.linalg.norm(self.dirs, axis=1, keepdims=True)

    def start(self, i: str) -> None:
        self.z[i] = self.rng.normal(size=36), -1.8

    def grown(self, rules, ids, extra, ea):
        worlds = []
        for i, r, x in zip(ids, rules, extra):
            k = np.exp(-.15 * LC.SCALES[int(i[5]) - 1])
            if x["parent"] not in self.z:
                self.start(x["parent"])
            p, q = self.z[x["parent"]]
            self.z[i] = k * p + np.sqrt(1 - k * k) * self.rng.normal(size=36), self.base + k * (q - self.base) + np.sqrt(1 - k * k) * self.rng.normal()
            worlds.append({"id": i, **x, "texture": 0.0, "noise": False, "crop": [80, 80, 64], "rule": r.to_dict()})
        return worlds, {i: np.zeros((25, 3, 4, 4), np.uint8) for i in ids}

    def ask(self, judge, wants, desc):
        def says(i, q):
            if i not in self.z:
                self.start(i)
            z, j = self.z[i]
            return np.exp(-1.32 + .44 * j) if q == "speckle" else .1 if q == "fades" else 1 / (1 + np.exp(.55 - .68 * (self.dirs[int(q[1:])] @ z)))
        return {i: {q: float(np.round(np.clip(says(i, q) + self.rng.normal(0, .036 if q[0] == "t" else .01), 0, 1), 2)) for q in qs} for i, (_, qs) in wants.items()}


def made_pilot(d: Path, n: int = 120) -> None:
    from lenia.prompts import TASTES
    ea = LC.argparse.Namespace(R=13, beta=2.0)
    for x in ("pool", "gens", "frames", "films"):
        (d / x).mkdir(parents=True)
    rules, ids = BP.pool_rules(ea, n), [f"f{i:04d}" for i in range(n)]
    p = {**{f"t{t}": .5 for t in BP.DRAWN}, "speckle": .1, "fades": .1}
    BP.dump(d / "pool" / "p00.json", {"worlds": [{"id": i, "parent": None, "root": i, "texture": 0.0, "noise": False, "crop": [80, 80, 64], "rule": r.to_dict(), "p": p} for i, r in zip(ids, rules)]})
    AI.save_npz(d / "frames" / "p00.npz", ids=np.array(ids), frames=np.zeros((n, 5, 3, 4, 4), np.uint8))
    for i in ids:
        AI.save_npz(d / "films" / f"{i}.npz", film=np.zeros((25, 3, 4, 4), np.uint8))
    BP.dump(d / "cards_key.json", [{"left": ids[k], "right": "g01_000"} for k in range(19)])
    assert len(TASTES) == 100
    BP.dump(d / "state.json", {"args": {"tastes": BP.DRAWN, "gens": 0, "clean": BP.CLEAN}, "settings": {"size": 160, "R": 13, "beta": 2.0, "max_texture": .3, "start_seed": 0, "warmup": 1500, "render": 1200}, "texts": {}})


def rehearse(tmp: Path, name: str, world: Made, *more) -> LC.Run:
    was = BP.TS.grown, BP.ask, BP.draw, LC.look
    BP.TS.grown, BP.ask, BP.draw, LC.look = world.grown, world.ask, (lambda *a: None), (lambda R: None)
    try:
        call("run", "--out", tmp / name, "--pilot", tmp / "pilot", "--judge", "fake", *more)
        return LC.Run(tmp / name)
    finally:
        BP.TS.grown, BP.ask, BP.draw, LC.look = was


def test_full_size(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    made_pilot(tmp / "pilot")
    R = rehearse(tmp, "full", Made())
    x = LC.numbers(R)
    print(json.dumps(x))
    assert len(R.world) == 62 + 2 * 500 * 32 and all(ok for _, ok, _ in audit(R.out)), audit(R.out)
    assert min(v["depth_late"] for v in x.values()) > 3 and x["crowd"]["biggest"] < 1 / 3 and max(R.taken["crowd"].values()) == 3
    # stops: a crowd whose children are nearly all junk
    fails(lambda: rehearse(tmp, "junk", Made(junk=3.), "--visits", 50), "are clean")
    fails(lambda: rehearse(tmp, "junk", Made(junk=3.)), "are clean")       # and the next cell doesn't simply go on

    def hurt(name: str, f) -> str:
        c = tmp / name
        shutil.copytree(R.out, c, ignore=shutil.ignore_patterns("ask_cache*"))
        f(c)
        broken = ", ".join(r for r, ok, _ in audit(c) if not ok)
        shutil.rmtree(c)
        return broken

    def edit(step: str, g):
        def f(c: Path) -> None:
            p = c / (step if step.endswith(".json") else f"steps/{step}.json")
            s = json.loads(p.read_text())
            g(s)
            p.write_text(json.dumps(s))
        return f
    early = [v["world"] for s in R.steps[:200] if s["gen"] == 0 for v in s["visits"] if v["arm"] == "crowd"]
    worn = next(i for i in early if early.count(i) == 3)                   # taken three times before round 40
    V = lambda s, k: next(v for v in s["visits"] if v["arm"] == k)         # noqa: E731

    def worse(s):                                                          # the crowd's agent takes the clean child it likes least
        v = V(s, "crowd")
        t = next(iter(set(next(w for w in s["worlds"] if w["visit"] == v["n"] and w["arm"] == "crowd")["p"]) - {"speckle", "fades"}))
        v["world"] = min((w for w in s["worlds"] if w["visit"] == v["n"] and w["arm"] == "crowd"), key=lambda w: w["p"][t])["id"]
    checks = {
        "choice": [("r007_g2", worse), ("r007_g0", lambda s: V(s, "crowd").update(world=min(V(s, "crowd")["offer"], key=lambda i: R.likes[i][f"t{V(s, 'crowd')['taste']}"]))),
                   ("r009_g3", lambda s: V(s, "random").update(world=next((w["id"] for w in s["worlds"] if w["arm"] == "random" and w["visit"] == V(s, "random")["n"] and not R.clean(w["id"])), "x")))],
        "offer": [("r030_g0", lambda s: V(s, "random")["offer"].reverse()), ("r030_g0", lambda s: V(s, "crowd")["offer"].pop()),
                  ("r040_g0", lambda s: V(s, "crowd")["offer"].__setitem__(-1, worn))],
        "publishing": [("r011_g4", lambda s: V(s, "random").update(published=next(w["id"] for w in s["worlds"] if w["id"] != V(s, "random")["world"])))],
        "mutation": [("r002_g4", lambda s: s["worlds"][0]["rule"]["kernels"][0].update(b=[.5, 1.])), ("r003_g2", lambda s: s["worlds"][5]["rule"].update(R=12))],
        "size": [("r005_g1", lambda s: s["worlds"].pop())],
        "answers": [("r005_g1", lambda s: s["worlds"][3]["p"].update(t1=.5)), ("r006_g4", lambda s: s["tastes"].popitem())],
        "starts": [("starts.json", lambda s: s["worlds"][3]["p"].update(speckle=.5)), ("starts.json", lambda s: s["worlds"][3].update(id="f0001", root="f0001"))],
        "plan": [("state.json", lambda s: s["args"].update(takes=5))],
    }
    for rule, cases in checks.items():
        for n, (step, g) in enumerate(cases):
            assert rule in hurt(f"d_{rule}{n}", edit(step, g)), (rule, n)
    assert "films" in hurt("d_film", lambda c: (c / "films" / f"{R.shelf['random'][-1]}.npz").unlink())
    assert "frames" in hurt("d_frame", lambda c: (c / "frames" / "r020_g2.npz").unlink())
    assert f"crowd {x['crowd']['depth_late']:.2f}, random {x['random']['depth_late']:.2f} visits deep" in dict((k, d) for k, _, d in audit(R.out))["size"]
    # mistakes in the script that only show in many choices together
    old = LC.any_of, LC.rng_of, LC.offer
    lazy = lambda shelf, root, taken, a, rng: old[2](shelf, root, taken, a, type("R", (), {"permutation": lambda self, n: np.arange(n)})())      # noqa: E731
    for name, k, f, rule in (("first", 0, lambda ids, rng: ids[0], "random"), ("seeds", 1, lambda a, what, arm, n, g=0: old[1](a, what, "crowd", n, g), "same random numbers"),
                             ("oldest", 2, lazy, "one end of the shelf")):
        setattr(LC, ("any_of", "rng_of", "offer")[k], f)
        try:
            fails(lambda: rehearse(tmp, name, Made(), "--visits", 150), rule)      # noqa: B023
        finally:
            LC.any_of, LC.rng_of, LC.offer = old
    # Jev can't be reached for a while: the step is done again
    tries, was = [], LC.PATIENCE
    LC.PATIENCE = (0, 0)

    def shaky():
        tries.append(1)
        if len(tries) < 3:
            raise LC.FatalAPIError("down") if len(tries) == 1 else SystemExit("STOPPED: Jev gave no answer for 9 of 10")
        return "done"
    assert LC.patient(shaky) == "done"
    fails(lambda: LC.patient(lambda: sys.exit("STOPPED: something else")), "something else")
    LC.PATIENCE = was
    was, LC.TAKES = LC.TAKES, 9                                            # the same mistake in the script: the checker has its own numbers
    try:
        fails(lambda: rehearse(tmp, "nine", Made(), "--visits", 50), "plan")
    finally:
        LC.TAKES = was


if __name__ == "__main__":
    for f in (test_offer, test_small_run, test_full_size):
        f()
        print("ok", f.__name__, flush=True)
