"""breed_pays.py (12-29), offline: small real worlds with the fake judge run through and resume to the same result; a full-size run on made-up worlds with a
known answer gets the right verdict; the checker catches damage."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import breed_pays as BP                # noqa: E402
import taste_search as TS              # noqa: E402
from breed_audit import audit          # noqa: E402
from test_word_map import like_run     # noqa: E402


def call(*argv) -> None:
    old, sys.argv = sys.argv, ["x"] + [str(x) for x in argv]
    try:
        BP.main()
    finally:
        sys.argv = old


def like(tmp: Path) -> Path:
    like_run(tmp / "like")
    st = json.loads((tmp / "like" / "state.json").read_text())
    st["settings"].update(max_texture=0, render=72)
    (tmp / "like" / "state.json").write_text(json.dumps(st))
    return tmp / "like"


def test_rules():
    assert [round(BP.scale_at(g), 3) for g in (1, 8, 9, 16)] == [2.0, 0.8, 0.8, 0.8] and np.isclose(BP.scale_at(4), TS.scale_at(4, 8))
    v = [5., 4., 4., 1., 0.]                                             # a pool of 5, draws of 2: the average of the best of every pair
    assert np.isclose(BP.fresh_value(v, 5, 2), np.mean([max(c) for c in combinations(v, 2)])) and BP.fresh_value(v, 5, 5) == 5
    assert np.isclose(BP.fresh_value([3.], 4, 1), 3) and abs(BP.t95(29) - 2.0452) < .001
    f = np.random.default_rng(0).integers(0, 255, (5, 3, 160, 160), np.uint8)
    im = [BP.draw(f, [80, 80, 100], ax)[32:, :304].astype(int) for ax in ((), (2,), (1,), (1, 2))]
    assert np.array_equal(im[1], im[0][:, ::-1]) and np.array_equal(im[2], im[0][::-1]) and np.array_equal(im[3], im[0][::-1, ::-1])
    assert np.array_equal(BP.draw(f, [80, 80, 100]), TS.picture(f, [80, 80, 100])) and np.array_equal(BP.draw(f, [80, 80, 100], (2,)), TS.picture(f, [80, 80, 100], True))
    ok, flat = (.05, .01, .09), (0, -.02, .02)
    say = lambda g, c=ok, own=ok, late=.7, share=.2, veto=False: BP.verdict(g, c, own, late, share, veto)[0]       # noqa: E731
    assert [say(ok), say(ok, flat), say(ok, own=flat), say(ok, own=(.02, -.01, .05)), say(ok, veto=True), say((.02, -.01, .05)), say(flat), say(flat, late=.1), say((.02, .01, .029)), say(ok, late=.1)] == [
        "pays", "clean", "clean", "pays", "vetoed", "undecided", "no", "junk", "no", "pays"]


def test_small_run(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    was, BP.CLEAN = BP.CLEAN, 0.6                                         # the fake judge answers at random: about 4 in 10 are clean then
    try:
        lk, out = like(tmp), tmp / "run"
        go = ["run", "--out", out, "--like", lk, "--judge", "fake", "--tastes", "3,47,90", "--pool", 24, "--chunk", 10, "--offer", 3, "--gens", 5, "--children", 3, "--alone", 6]
        try:
            call(*go)
            raise AssertionError("went on although the pool is too small")
        except SystemExit as e:
            assert "STOP" in str(e)
        BP.check, keep = (lambda R: None), BP.check                      # the checker knows only the real junk rule: tested below
        call(*go, "--go-on", "--stop", 2)
        cut = tmp / "cut"
        shutil.copytree(out, cut)
        assert len(BP.Run(out).gens) == 2 and not (out / "looks.json").exists()
        call(*go, "--go-on")
        (cut / "gens" / "g02.json").unlink()                              # stopped in the middle of generation 2
        (cut / "gens" / "g02.tmp").write_text("{")
        call("run", "--out", cut, "--go-on")
        A, B = BP.Run(out), BP.Run(cut)
        assert [g["chosen"] for g in A.gens] == [g["chosen"] for g in B.gens] and (out / "looks.json").read_text() == (cut / "looks.json").read_text()
        for n in range(3):
            assert A.result(n, 5) in A.shown(n, 5) and (out / "films" / f"{A.result(n, 5)}.npz").exists()
            assert all(A.world[w["id"]]["parent"] == A.parent(n, g["gen"]) for g in A.gens for w in g["worlds"] if w["agent"] == n)
        for name, f in (("lost", "frames/g03.npz"), ("gap", "gens/g02.json")):                         # what Drive may do to a finished run
            c = tmp / name
            shutil.copytree(out, c)
            (c / f).unlink()
            try:
                call("run", "--out", c, "--go-on")
                raise AssertionError("went on without " + f)
            except SystemExit as e:
                assert "STOPPED" in str(e)
        call("cards", "--out", out)
        key = json.loads((out / "cards_key.json").read_text())
        html = (out / "cards.html").read_text()
        assert key and "/*" not in html and not any(w in html for c in key for w in (f'"{c["left"]}"', f'"{c["right"]}"', '"bred"'))
        assert all(c["left" if c["bred"] == "L" else "right"] == A.result(c["agent"], 5) for c in key)
        for bad in ([], ["--answers", "Pilot cards: 1L"] if len(key) > 1 else []):
            try:
                call("report", "--out", out, *bad)
                raise AssertionError("reported before the cards")
            except SystemExit:
                pass
        call("report", "--out", out, "--answers", "Pilot cards: " + " ".join(f"{c['card']}{c['bred']}" for c in key))
        assert f"the bred one on {len(key)} of {len(key)} cards" in (out / "report.md").read_text()
        BP.check = keep
    finally:
        BP.CLEAN = was


class Made:
    """Made-up worlds with known answers. A world is 36 hidden numbers and a junk level. A child keeps `keep` of its parent's numbers and `kin` of its junk; the
    rest is drawn anew. A taste likes one direction among the numbers. About 1 fresh world in 5 is clean. Jev reads with noise."""

    def __init__(self, keep: float, kin: float, lift: float = 0., seed: int = 5):
        self.lift, self.keep, self.kin, self.rng, self.z = lift, keep, kin, np.random.default_rng(seed), {}
        self.dirs = np.random.default_rng(6).normal(size=(113, 36))
        self.dirs /= np.linalg.norm(self.dirs, axis=1, keepdims=True)

    def grown(self, rules, ids, extra, ea):
        worlds = []
        for i, r, x in zip(ids, rules, extra):
            z, j = self.rng.normal(size=36), self.rng.normal()
            if x["parent"]:
                p, q = self.z[x["parent"]]
                z, j = self.keep * p + .8 * z if self.keep else z, self.kin * q + np.sqrt(1 - self.kin ** 2) * j
            self.z[i] = z, j
            worlds.append({"id": i, **x, "texture": 0.0, "noise": False, "crop": [80, 80, 64], "rule": r.to_dict()})
        return worlds, {i: np.zeros((25, 3, 4, 4), np.uint8) for i in ids}

    def truth(self, i, q):
        z, j = self.z[i]
        up = self.lift * (i[0] == "g")                                    # bred worlds liked a bit more by every taste
        return np.exp(-1.32 + .44 * j) if q == "speckle" else .1 if q == "fades" else 1 / (1 + np.exp(.55 - up - .68 * (self.dirs[int(q[1:])] @ z)))

    def ask(self, judge, wants, desc):
        return {k: {q: float(np.round(np.clip(self.truth(k[1] if isinstance(k, tuple) else k, q) + self.rng.normal(0, .036 if q[0] == "t" else .01), 0, 1), 2))
                    for q in qs} for k, (_, qs) in wants.items()}


def rehearse(tmp: Path, name: str, world: Made) -> tuple:
    was = BP.TS.grown, BP.ask, BP.Run.picture, BP.sheet
    BP.TS.grown, BP.ask, BP.Run.picture, BP.sheet, BP.draw, d = world.grown, world.ask, (lambda *a: None), (lambda *a: None), (lambda *a: None), BP.draw
    try:
        out = tmp / name
        call("run", "--out", out, "--like", tmp / "like", "--judge", "fake", "--go-on")
        R = BP.Run(out)
        N = BP.numbers(R)
        return R, N, BP.verdict(BP.interval(N["gain"][16]), BP.interval(N["gain_clean"][16]), BP.interval(N["own"]), float(np.mean(N["clean"][-4:])), N["share"], False)[0]
    finally:
        BP.TS.grown, BP.ask, BP.Run.picture, BP.sheet, BP.draw = *was, d


def test_known_answers(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like(tmp)
    R, N, v = rehearse(tmp, "inherit", Made(.8, .9))                      # children take after their parents: breeding must win both comparisons
    assert v == "pays" and len(R.world) == 1024 + 30 * 128, (v, BP.interval(N["gain"][16]))
    assert all(ok for _, ok, _ in audit(R.out)), audit(R.out)
    _, N1, v1 = rehearse(tmp, "clean", Made(0., .9))                      # only cleanness is inherited: it must not pass for choosing by taste
    assert v1 in ("clean", "undecided") and np.mean(N1["gain"][16]) > .02 and abs(np.mean(N1["gain_clean"][16])) < .03, (v1, BP.interval(N1["gain_clean"][16]))
    _, N3, v3 = rehearse(tmp, "lift", Made(0., .9, lift=.6))              # bred worlds please everyone more: no win for taste (high answers have less room, so it is over-corrected)
    assert v3 == "clean" and np.mean(N3["gain_clean"][16]) > .08 and np.mean(N3["own"]) < .03, (v3, BP.interval(N3["own"]), BP.interval(N3["lift"]))
    _, N2, v2 = rehearse(tmp, "luck", Made(0., 0.))                       # children are strangers: breeding is only looking at more worlds
    assert v2 in ("no", "undecided", "junk") and abs(np.mean(N2["gain"][16])) < .03, (v2, BP.interval(N2["gain"][16]))
    # damage: the checker has to notice
    def hurt(name: str, f) -> str:
        c = tmp / name
        shutil.copytree(R.out, c)
        f(c)
        return ", ".join(r for r, ok, _ in audit(c) if not ok)

    def edit(f: Path, g) -> None:
        x = json.loads(f.read_text())
        g(x)
        f.write_text(json.dumps(x))
    other = lambda x: x["chosen"].__setitem__(0, min((w for w in x["worlds"] if w["agent"] == 0), key=lambda w: w["p"]["t3"])["id"])       # noqa: E731
    assert "choice" in hurt("d1", lambda c: edit(c / "gens" / "g05.json", other))
    assert "starts" in hurt("d2", lambda c: edit(c / "pool.json", lambda x: x["offers"][3].__setitem__(0, next(w["id"] for w in R.pool if not R.clean(w["id"])))))
    assert "mutation" in hurt("d3", lambda c: edit(c / "gens" / "g12.json", lambda x: [k.__setitem__("m", k["m"] + .05 * (-1) ** j) for w in x["worlds"] for j, k in enumerate(w["rule"]["kernels"])]))
    assert "looks" in hurt("d4", lambda c: edit(c / "looks.json", lambda x: x.__delitem__(slice(0, 40))))
    assert "starts" in hurt("d5", lambda c: edit(c / "pool.json", lambda x: x.update(looked=300)))
    assert "frames" in hurt("d7", lambda c: (c / "frames" / "g04.npz").unlink())
    assert "size" in hurt("d6", lambda c: edit(c / "gens" / "g03.json", lambda x: x["worlds"].pop()))


if __name__ == "__main__":
    test_rules()
    test_small_run()
    test_known_answers()
    print("ok")
