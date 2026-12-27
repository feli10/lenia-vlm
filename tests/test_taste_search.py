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
        call("run", "--out", o, "--sessions", 4, "--at-once", 2, "--show", 3, "--arm", arm, "--tastes", "4,11,28,47", *dry)
        S = TS.Run(o)
        worlds[arm] = S
        assert len(S.steps) == 8 and len(S.world) == len(S.steps[0]["worlds"]) + 4 * 3 * 4
        assert {s["taste"] for s in S.sessions.values()} == ({TS.ONE} if arm == "one" else {4, 11, 28, 47})
        assert all(len(x["options"]) == 3 for s in S.steps if s["gen"] == 0 for x in s["sessions"])
    assert not worlds["none"].steps[0]["answers"] and all(x["p"] is None for s in worlds["none"].sessions.values() for x in s["path"])
    assert [x["options"] for x in worlds["crowd"].steps[0]["sessions"]] == [x["options"] for x in worlds["one"].steps[0]["sessions"]]


if __name__ == "__main__":
    test_picture()
    test_taste_search()
    print("taste_search: ok")
