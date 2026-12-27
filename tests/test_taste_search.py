"""taste_search.py (12-26), offline (fake judge, 64 px worlds): the picture and crop of step 1; agents with the same parent get the
same litter and the best answer always becomes the parent; a stopped run resumes to the same result; cards, report and the three
search arms run through."""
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

import taste_search as TS              # noqa: E402
from test_word_map import like_run     # noqa: E402


def call(*argv) -> None:
    old = sys.argv
    try:
        sys.argv = ["x"] + [str(x) for x in argv]
        TS.main()
    finally:
        sys.argv = old


def test_picture():
    f = np.zeros((25, 3, 160, 160), np.uint8)
    f[:, 0, 150:, 40:60] = f[:, 0, :10, 40:60] = 200                     # a body across the top and bottom edge
    c = TS.crop_of(f)
    assert c[0] in (159, 0, 1) and abs(c[1] - 50) <= 1 and c[2] == 64
    im, mi = TS.picture(f[TS.MOMENTS], c), TS.picture(f[TS.MOMENTS], c, mirror=True)
    assert im.shape == mi.shape == (336, 1552, 3) and im[200, 152, 0] == 200
    assert np.array_equal(im[32:, :304], mi[32:, :304][:, ::-1]) and np.array_equal(im[:32], mi[:32])      # the numbers are not mirrored


def test_taste_search(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    st = json.loads((tmp / "like" / "state.json").read_text())
    st["settings"].update(max_texture=0, render=72)
    (tmp / "like" / "state.json").write_text(json.dumps(st))
    dry = ["--like", tmp / "like", "--judge", "fake", "--gens", 3, "--children", 4]
    out = tmp / "pilot"
    call("run", "--out", out, "--starts", "s000,s001", "--tastes", "4,11,28,47", *dry)
    R = TS.Run(out)
    assert len(R.steps) == 4 and len(R.sessions) == 8 and (out / "check.json").exists()
    g1 = R.steps[1]
    assert len(g1["worlds"]) == 8                                        # one shared litter per start, not one per agent
    for k, s in enumerate(R.steps[1:], 1):
        P = {(w, t): p for w, t, p in s["answers"]}
        for x in s["sessions"]:
            par = R.sessions[x["n"]]["path"][k - 1]["world"]
            kids = [w["id"] for w in s["worlds"] if w["parent"] == par]
            assert x["world"] in kids and x["p"] == max(P[w, x["taste"]] for w in kids)                 # always a child, the best one
            assert (out / "films" / f"{x['world']}.npz").exists()
    cut = tmp / "cut"                                                    # stopped after generation 1, a half-written step left behind
    shutil.copytree(out, cut)
    for f in ("r00_g2.json", "r00_g3.json"):
        (cut / "steps" / f).unlink()
    (cut / "check.json").unlink()
    (cut / "steps" / "r00_g2.tmp").write_text("{")
    call("run", "--out", cut)
    C = TS.Run(cut)
    assert {n: s["path"] for n, s in C.sessions.items()} == {n: s["path"] for n, s in R.sessions.items()}
    assert (cut / "check.json").read_text() == (out / "check.json").read_text()

    call("cards", "--out", out)
    key = json.loads((out / "cards_key.json").read_text())
    assert key and all(c["left"] != c["right"] and c["taste"] != c["against"] for c in key)
    fav = TS.by_start(R)
    assert all(c["left" if c["right_answer"] == "L" else "right"] == fav[c["start"]][c["taste"]] for c in key)
    call("report", "--out", out, "--answers", "Breeding cards: " + " ".join(f"{c['card']}{c['right_answer']}" for c in key))
    assert f"{len(key)} of {len(key)} cards" in (out / "report.md").read_text() and (out / "sheet.png").exists()

    worlds = {}
    for arm in ("crowd", "one", "none"):
        o = tmp / arm
        go = ["run", "--out", o, "--sessions", 4, "--at-once", 2, "--show", 3, "--arm", arm, "--tastes", "4,11,28,47", *dry]
        call(*go, "--rounds", 1)
        assert len(TS.Run(o).steps) == 4                                                   # paused after the first round ...
        call(*go)                                                                          # ... and goes on from there
        S = TS.Run(o)
        worlds[arm] = S
        assert len(S.steps) == 8 and len(S.world) == len(S.steps[0]["worlds"]) + 4 * 3 * 4
        seeds_ = [w["id"] for w in S.steps[0]["worlds"]]
        pub = [S.published(n) for n in range(4)]
        assert S.archive() == seeds_ + pub and len(set(pub)) == 4                          # one world per session, no rejects
        assert all(o in seeds_ + pub[:2] for x in S.steps[4]["sessions"] for o in x["options"])
        for n, s in S.sessions.items():
            kids = s["path"][1:]
            assert pub[n] == (kids[-1]["world"] if arm == "none" else max(kids, key=lambda x: x["p"])["world"])
        assert {s["taste"] for s in S.sessions.values()} == ({TS.ONE} if arm == "one" else {4, 11, 28, 47})
        assert all(len(x["options"]) == 3 for s in S.steps if s["gen"] == 0 for x in s["sessions"])
    assert not worlds["none"].steps[0]["answers"] and all(x["p"] is None for s in worlds["none"].sessions.values() for x in s["path"])
    assert [x["options"] for x in worlds["crowd"].steps[0]["sessions"]] == [x["options"] for x in worlds["one"].steps[0]["sessions"]]

    TS.SHEET, TS.PAIRS, was = 2, 6, (TS.SHEET, TS.PAIRS)                  # two worlds a sheet, six pairs per comparison
    try:
        c = tmp / "cmp"
        call("compare", "--out", c, "--embed", "fake", *[x for k in ("crowd", "one", "none") for x in ("--run", f"{k}={tmp / k}")])
        key = json.loads((c / "sheets_key.json").read_text())
        assert len(key) == 12 and all(sum(k["crowd"] == "L" for k in key if k["against"] == o) == 3 for o in ("one", "none"))
        pubs = {k: {S.published(n) for n in S.sessions} for k, S in worlds.items()}
        assert all(set(k["worlds"][x]) <= pubs[x] and len(set(k["worlds"][x])) == 2 for k in key for x in k["worlds"])
        flip = {"L": "R", "R": "L"}
        line = lambda key, keep: "Sheets: " + " ".join(f"{k['pair']}{k['crowd']}{k['crowd'] if n in keep else flip[k['crowd']]}" for n, k in enumerate(key))   # noqa: E731
        none = [n for n, k in enumerate(key) if k["against"] == "none"]
        call("verdict", "--out", c, "--answers", line(key, none[:4]))
        text = (c / "verdict.md").read_text()
        assert "| one taste | 6 of 6 (hoped for 6) | 0 of 6 (at least 1) | win: met; no clear loss: not met |" in text
        assert "| no taste | 6 of 6 (at least 1) | 4 of 6 (hoped for 6) | win: too close to call; no clear loss: met |" in text and "--draw 2" in text
        c2 = tmp / "cmp2"
        call("compare", "--out", c2, "--embed", "fake", "--draw", 2, *[x for k in ("crowd", "one", "none") for x in ("--run", f"{k}={tmp / k}")])
        key2 = json.loads((c2 / "sheets_key.json").read_text())
        assert [k["worlds"] for k in key2] != [k["worlds"] for k in key]
        call("verdict", "--out", c2, "--also", c, "--answers", line(key2, range(12)))
        text = (c2 / "verdict.md").read_text()
        assert "| no taste | 12 of 12 (at least 3) | 10 of 12 (hoped for 10) | win: met; no clear loss: met |" in text
        assert TS.needed(30) == 21 and TS.needed(60) == 39
    finally:
        TS.SHEET, TS.PAIRS = was


def test_audit_catches(tmp_path=None):
    """The checker must notice when a saved run breaks a rule: ten kinds of damage, one at a time."""
    from taste_audit import audit
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    st = json.loads((tmp / "like" / "state.json").read_text())
    st["settings"].update(max_texture=0.3, render=72)
    (tmp / "like" / "state.json").write_text(json.dumps(st))
    real = TS.grow

    def grow(rules, ea):                                                # quick made-up films, some of them speckled
        rng = np.random.default_rng(len(rules))
        return [(rng.integers(1, 255, (25, 3, 64, 64), dtype=np.uint8), float(0.31 * rng.random())) for _ in rules]
    TS.grow = grow
    try:
        for arm in ("crowd", "none"):
            call("run", "--out", tmp / arm, "--like", tmp / "like", "--judge", "fake", "--sessions", 12, "--at-once", 4, "--show", 5, "--gens", 3, "--arm", arm,
                 "--tastes", ",".join(map(str, list(TS.TASTES)[:12])))
    finally:
        TS.grow = real
    assert all(ok for _, ok, _ in audit(tmp / "crowd") + audit(tmp / "none"))

    def damage(name: str, arm: str, step: str, change) -> None:
        d = tmp / "hurt"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(tmp / arm, d)
        f = d / "steps" / f"{step}.json"
        s = json.loads(f.read_text())
        change(s, d)
        f.write_text(json.dumps(s))
        broken = {rule for rule, ok, _ in audit(d) if not ok}
        assert name in broken, (name, broken)

    def worst(s, d):                                                     # a session takes a child that was not the best
        x = s["sessions"][0]
        P = {w: p for w, t, p in s["answers"] if t == x["taste"]}
        x["world"] = min(P, key=P.get)

    def reject(s, d):                                                    # a world nobody published is offered
        s["sessions"][0]["options"][0] = next(w["id"] for w in json.loads((d / "steps" / "r00_g1.json").read_text())["worlds"] if w["id"] not in s["sessions"][0]["options"])

    def speckle(s, d):                                                   # the chosen world is really grid noise
        next(w for w in s["worlds"] if w["id"] == s["sessions"][0]["world"])["texture"] = 0.9

    def adopt(s, d):
        s["worlds"][0]["root"] = "s999"

    def ring(s, d):
        s["worlds"][0]["rule"]["kernels"][0]["b"] = [0.5, 1.0, 0.25]

    def kernel(s, d):
        s["worlds"][0]["rule"]["R"] = 99

    def lose(s, d):
        s["worlds"] = s["worlds"][1:]
    damage("choice", "crowd", "r00_g2", worst)
    damage("archive", "crowd", "r01_g0", reject)
    damage("archive", "none", "r02_g0", reject)
    damage("noise", "crowd", "r01_g1", speckle)
    damage("worlds", "crowd", "r00_g1", adopt)
    damage("mutation", "crowd", "r00_g1", ring)
    damage("mutation", "none", "r01_g2", kernel)
    damage("litters", "none", "r01_g3", lose)
    damage("answers", "crowd", "r00_g1", lambda s, d: s.update(answers=s["answers"][5:]))
    damage("tastes", "crowd", "r01_g1", lambda s, d: s["sessions"][0].update(taste=99))
    damage("films", "crowd", "r00_g0", lambda s, d: next((d / "films").glob("*.npz")).write_bytes(b"") or [f.write_bytes(b"") for f in (d / "films").glob("*.npz")])


def test_one_taste_wording():
    """The single taste is about being interesting, so its shared text must not forbid judging by that."""
    seen = []

    class J:
        def ask_many(self, qs, desc):
            seen.extend(qs)
            return [{k: 0.5 for k in q.questions} for q in qs]
    im = {"w": np.zeros((336, 1552, 3), np.uint8)}
    assert TS.ask(J(), {"w": [TS.ONE]}, im, "") == {("w", 0): 0.5} and TS.ask(J(), {"w": [4, 11]}, im, "") == {("w", 4): 0.5, ("w", 11): 0.5}
    assert "interesting in general" not in seen[0].about and "interesting in general" in seen[1].about
    assert "Judge only by that taste." in seen[0].about and "interesting as artificial life" in seen[0].questions["t0"]["instructions"]


if __name__ == "__main__":
    test_picture()
    test_one_taste_wording()
    test_audit_catches()
    test_taste_search()
    print("taste_search: ok")
