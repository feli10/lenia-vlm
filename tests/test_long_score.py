"""long_score.py (12-31), offline: the count worked out by hand; the marks on made-up answers with known truth; then the whole path on tiny real runs with made-up
picture models and the fake judge, a stop halfway, both pages, the verdict, and the damage it must notice."""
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

import asal_illum as AI                                                    # noqa: E402
import breed_pays as BP                                                    # noqa: E402
import long_crowd as LC                                                    # noqa: E402
import long_score as LS                                                    # noqa: E402
import outside as OU                                                       # noqa: E402
from test_beyond_random import call, stops                                 # noqa: E402
from test_breed_pays import call as pilot_call, like                       # noqa: E402
from test_long_crowd import call as go                                     # noqa: E402
from test_outside import setup                                             # noqa: E402


def test_candidates():
    X = np.array([[1., 0], [10, 0], [10, 1], [0, 9], [0, 20], [0, 21], [30, 0]], np.float32)
    known, C = np.zeros((1, 2), np.float32), X.copy()
    C[3] = 0                                                               # CLIP sees nothing special in the fourth
    ok = np.array([1, 1, 1, 1, 1, 1, 0], bool)                             # the last one is junk
    first, out = LS.candidates({"siglip2": X, "clip": C}, {"siglip2": known, "clip": known}, {"siglip2": 3., "clip": 5.}, ok)
    assert first == [5, 2] and out.tolist() == [False, True, True, False, True, True, False]          # alike ones once, the farthest stands for them


def fake_case(rng, lead: float, keep: tuple, base: float = 120., od: float = .25) -> tuple:
    """Two searches whose numbers of candidates differ by od between equal runs, spread over 62 families; what Felix keeps of 60 each."""
    roots, C, kept, n = {}, {"sides": {}}, {}, {}
    for k, s, q in (("crowd", lead ** .5, keep[0]), ("random", lead ** -.5, keep[1])):
        size = rng.poisson(base * s * np.exp(rng.normal(0, od / 2 ** .5)))
        ids = [f"{k}{i}" for i in range(size)]
        roots.update({i: int(r) for i, r in zip(ids, rng.integers(62, size=size))})
        C["sides"][k] = {"candidates": ids}
        n[k] = min(60, size)
        kept[k] = int(rng.binomial(n[k], q))
    return C, kept, n, roots


def passes(case: tuple) -> bool:
    C, kept, n, roots = case
    f = {k: len(C["sides"][k]["candidates"]) * kept[k] / n[k] for k in n}
    return kept["crowd"] >= LS.KEEP and f["crowd"] >= LS.RATIO * f["random"] and LS.redraws(C, kept, n, roots, LS.SPREAD, list(range(62)), 1000) >= LS.SURE


def test_odds():
    rng = np.random.default_rng(3)
    rate = lambda *a: np.mean([passes(fake_case(rng, *a)) for _ in range(300)])      # noqa: E731
    equal, twice, three = rate(1., (.35, .35)), rate(2., (.35, .35)), rate(3., (.35, .35))
    print(f"Test 2 passes: equal {equal:.0%}, twice {twice:.0%}, three times {three:.0%}")
    assert equal < .13 and .4 < twice < .8 and three > .8


def test_first_page():
    key = {"sheets": [{"order": o} for o in [["random", "crowd", "illum"], ["illum", "random", "crowd"], ["crowd", "illum", "random"]] * 10]}
    line = lambda f: "Long sheets: " + " ".join(f"{n}{f(s['order'])}" for n, s in enumerate(key["sheets"], 1))      # noqa: E731
    say = lambda most, fewest: lambda o: "ABC"[o.index(most)] + "ABC"[o.index(fewest)]                             # noqa: E731
    a = LS.test1(key, line(say("illum", "random")))
    assert a["crowd_over_random"] == 30 and a["crowd_over_illum"] == 0 and a["random_over_illum"] == 0 and a["says"] == "pass" and a["places"] == {"A": 10, "B": 10, "C": 10}
    a = LS.test1(key, line(say("random", "illum")))
    assert a["crowd_over_random"] == 0 and a["crowd_over_illum"] == 30 and a["says"] == "miss"
    for k, want in ((21, "pass"), (20, "close"), (16, "close"), (15, "miss")):
        x = line(say("crowd", "random")).split()[2:2 + k] + line(say("random", "crowd")).split()[2 + k:]
        a = LS.test1(key, "Long sheets: " + " ".join(x))
        assert a["crowd_over_random"] == k and a["says"] == want
    for bad in ("", "Long sheets: 1AB", line(lambda o: "AA")):
        try:
            LS.test1(key, bad)
        except SystemExit:
            continue
        raise AssertionError(bad)


def test_whole_path(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    keep = BP.CLEAN, LC.check, BP.check, OU.PART, OU.PLANT, OU.TRIES, LS.SCREENS, LS.SHOW, LS.REPEATS, LS.LATE
    BP.CLEAN, LC.check, BP.check, OU.PART, OU.PLANT, OU.TRIES = .6, (lambda R: None), (lambda R: None), 16, 2, 4
    LS.SCREENS, LS.SHOW, LS.REPEATS, LS.LATE = 6, {"crowd": 5, "random": 5, "illum": 3}, 2, 12
    try:
        whole_path(tmp)
    finally:
        BP.CLEAN, LC.check, BP.check, OU.PART, OU.PLANT, OU.TRIES, LS.SCREENS, LS.SHOW, LS.REPEATS, LS.LATE = keep


def whole_path(tmp: Path) -> None:
    (tmp / "o").mkdir()
    base = setup(tmp / "o")
    call(OU, "score", "--out", tmp / "old", *base)
    call(OU, "report", "--out", tmp / "old", "--mixes", 5)
    pilot_call("run", "--out", tmp / "pilot", "--like", like(tmp), "--judge", "fake", "--tastes", "3,47,90", "--pool", 40, "--chunk", 20, "--offer", 3, "--gens", 1, "--children", 3, "--alone", 6, "--go-on")
    pilot_call("cards", "--out", tmp / "pilot")
    go("run", "--out", tmp / "long", "--pilot", tmp / "pilot", "--judge", "fake", "--tastes", "3,47,90", "--starts", 5, "--size", 12, "--at-once", 2, "--go-on")
    ea = LC.Run(tmp / "long").ea
    (tmp / "map").mkdir()
    (tmp / "map" / "state.json").write_text(json.dumps({"args": {"gap": 20, "seed": 1, "init": 4, "init_seed": 4, "mut_scale": 3.0, "sim_batch": 16, **vars(ea)}}))
    illum = ["run", "--out", tmp / "illum", "--like", tmp / "map", "--clip", "fake", "--pop", 24, "--children", 32, "--snapshots", "37,389", "--starts", tmp / "long" / "starts.json", "--moments", "--budget", 389]
    go(*illum, main=AI.main)
    out, run = tmp / "score", ["score", "--out", tmp / "score", "--long", tmp / "long", "--illum", tmp / "illum", "--old", tmp / "old", "--fm", "fake"]
    # the models' own reach is about old, bigger worlds: take one at which some worlds are outside
    r = json.loads((tmp / "old" / "result.json").read_text())
    r["views"]["looks"]["reach"] = {"siglip2": .003, "clip": .003}
    (tmp / "old" / "result.json").write_text(json.dumps(r))

    was, n = LS.looks_of, []

    def dies(E, frames):
        n.append(1)
        if len(n) == 6:
            raise KeyboardInterrupt
        return was(E, frames)
    LS.looks_of = dies
    try:
        call(LS, *run)
    except KeyboardInterrupt:
        pass
    finally:
        LS.looks_of = was
    first = {f.name: f.stat().st_mtime_ns for f in (out / "parts").glob("*.npz")}
    assert len(first) == 5 and not (out / "count.json").exists()
    was, k = LS.loop, []

    def cut(*a):                                                            # goes on, and is cut off again while the pages are being made
        k.append(1)
        if len(k) == 20:
            raise KeyboardInterrupt
        return was(*a)
    LS.loop = cut
    try:
        call(LS, *run)
    except KeyboardInterrupt:
        pass
    finally:
        LS.loop = was
    assert not (out / "key.json").exists() and (out / "count.json").exists()
    call(LS, *run)
    assert all((out / "parts" / k).stat().st_mtime_ns == v for k, v in first.items())

    S, C, key = LS.Scored(out), json.loads((out / "count.json").read_text()), json.loads((out / "key.json").read_text())
    R = S.R
    assert len(S.ids["crowd"]) + sum(w["noise"] for w in R.world.values() if w.get("arm") == "crowd") == 12 * 32 and len(S.ids["illum"]) <= 384 and not any(i[0] == "s" for i in S.ids["illum"])
    # one side by hand: outside everything the other two bred and the starts, in both models, and clean
    reach = r["views"]["looks"]["reach"]
    for k in LC.ARMS:
        o = {"crowd": "random", "random": "crowd"}[k]
        far = np.array([R.clean(i) for i in S.ids[k]])
        for m in LS.MODELS:
            K = np.concatenate([S.X["starts"][m], S.X[o][m], S.X["illum"][m]])
            far &= np.linalg.norm(S.X[k][m][:, None] - K[None], axis=2).min(1) > reach[m]
        assert C["sides"][k]["outside"] == far.sum() and set(C["sides"][k]["candidates"]) <= {i for i, f in zip(S.ids[k], far) if f}
        assert (len(C["sides"][k]["candidates"]) > 0) == bool(far.any())
    # the embeddings belong to their worlds, in all three searches
    E = {m: LS.BR.Quick(e, m) for m, e in LS.embedders("fake", None).items()}
    for k in LS.SIDES:
        i = S.ids[k][len(S.ids[k]) // 3]
        z = LS.looks_of(E, S.moments(i, k)[None])
        assert np.allclose(z["siglip2_looks"][0], S.X[k]["siglip2"][S.ids[k].index(i)], atol=2e-3)
    assert all(S.moments(S.ids[k][0], k).base is None for k in LS.SIDES)     # holds one world, not its whole file
    assert set(C["final"]) <= set(AI.load_set(tmp / "illum", "389")["ids"])
    # pages
    late = {k: {R.visit[k, n]["published"] for n in range(12)} - {None} for k in LC.ARMS}
    for s in key["sheets"]:
        assert sorted(s["order"]) == sorted(LS.SIDES) and all(len(set(s["worlds"][k])) == 9 for k in LS.SIDES) and all(set(s["worlds"][k]) <= late[k] for k in LC.ARMS)
    assert sorted(sum((s["order"][:1] for s in key["sheets"]), [])) == sorted([*LS.SIDES] * 2)
    use = [i for s in key["sheets"][:1] for i in s["worlds"]["crowd"]]
    assert len(use) == 9
    html = [(out / f).read_text() for f in ("sheets.html", "finds.html")]
    for t in html:
        assert "/*" not in t and "crowd" not in t and not any(i in t for i in [x for _, x in key["finds"]] + use)            # nothing on a page gives a side away
    deck = key["finds"]
    assert key["repeats"] == 2 and all(x in deck[:-2] for x in deck[-2:]) and len({i for _, i in deck}) == len(deck) - 2
    # a world that comes out differently is shown as its five moments
    m = R.moments(S.ids["crowd"][0])
    film = np.zeros((25, *m.shape[1:]), np.uint8)
    film[LC.TS.MOMENTS] = m
    assert LS.same_film(film, m)
    film[LC.TS.MOMENTS[2]] = np.roll(m[2], 20, -1)
    assert not LS.same_film(film, m)
    stops("made already", LS, *run)

    # verdict
    sheets = "Long sheets: " + " ".join(f"{n}{'ABC'[s['order'].index('crowd')]}{'ABC'[s['order'].index('random')]}" for n, s in enumerate(key["sheets"], 1))
    finds = "Finds: " + " ".join(f"{n}{'y' if k == 'crowd' else 'n'}" for n, (k, _) in enumerate(deck, 1))
    stops("give Felix's two lines", LS, "verdict", "--out", out)
    stops("both lines", LS, "verdict", "--out", out, "--sheets", sheets)
    stops("second page", LS, "verdict", "--out", out, "--sheets", sheets, "--finds", finds[:-5])
    call(LS, "verdict", "--out", out, "--sheets", sheets, "--finds", finds)
    v = json.loads((out / "verdict.json").read_text())
    n = {k: sum(x == k for x, _ in deck[:-2]) for k in LS.SIDES}
    assert v["test1"]["crowd_over_random"] == 6 and v["test2"]["kept"] == {"crowd": n["crowd"], "random": 0, "illum": 0} and v["test2"]["same_again"] == [2, 2]
    assert v["test2"]["finds"]["crowd"] == len(C["sides"]["crowd"]["candidates"]) or not n["crowd"]
    text = (out / "verdict.md").read_text()
    for a, b, want in (("pass", "pass", "Repeat from two other"), ("pass", "miss", "not clearly more new"), ("miss", "pass", "odd worlds"), ("miss", "miss", "Don't repeat"), ("close", "pass", "look at the finds"), ("close", "miss", "Too close")):
        was = LS.test1, LS.test2
        LS.test1, LS.test2 = (lambda *x, a=a: {**v["test1"], "says": a}), (lambda *x, b=b: {**v["test2"], "says": b})      # noqa: B023
        try:
            call(LS, "verdict", "--out", out)
        finally:
            LS.test1, LS.test2 = was
        assert want in (out / "verdict.md").read_text().split("## Test 1")[0], (a, b)
    assert "says nothing about passing worlds along" in text                # a tiny run isn't four visits deep

    # damage it must notice
    def hurt(name: str, f, what: str, **more) -> None:
        c = {k: tmp / f"{name}_{k}" for k in ("long", "illum", "old")}
        for k, d in c.items():
            shutil.copytree(tmp / k, d)
        f(c)
        stops(what, LS, "score", "--out", tmp / f"{name}_out", *[x for k, d in c.items() for x in (f"--{k}", d)], "--fm", "fake")
    hurt("short", lambda c: (c["long"] / "steps" / "r005_g4.json").unlink(), "is not finished")
    st = json.loads((tmp / "illum" / "state.json").read_text())
    hurt("half", lambda c: (c["illum"] / "state.json").write_text(json.dumps({**st, "sims": 300})), "is not finished")
    hurt("lastset", lambda c: (c["illum"] / "snapshots" / "pop_389.npz").unlink(), "final set, is missing")
    hurt("moments", lambda c: (c["illum"] / "moments" / "i0003.npz").unlink(), "missing or empty")
    hurt("starts", lambda c: (c["illum"] / "state.json").write_text(json.dumps({**st, "starts": st["starts"][::-1]})), "same worlds")
    was = LS.pictures
    LS.pictures = lambda f: 255 - was(f)                                    # as if the models had changed since step 1
    try:
        hurt("models", lambda c: None, "other answers than in step 1")
    finally:
        LS.pictures = was


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
        print("\nok", f.__name__, flush=True)
