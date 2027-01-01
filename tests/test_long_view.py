"""long_view.py (12-31): on a small made-up run, the page's facts are the run's facts and every picture is the right world's."""
from __future__ import annotations

import base64
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts"), str(Path(__file__).resolve().parents[1] / "src")]
import long_view as LV  # noqa: E402
import test_long_crowd as TC  # noqa: E402

LC = LV.LC


def test_view(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    keep, TC.BP.CLEAN, LC.check, TC.BP.check = (TC.BP.CLEAN, LC.check, TC.BP.check), 0.6, (lambda R: None), (lambda R: None)      # as in test_long_crowd.py
    try:
        return view(tmp)
    finally:
        TC.BP.CLEAN, LC.check, TC.BP.check = keep


def view(tmp: Path) -> Path:
    TC.pilot_call("run", "--out", tmp / "pilot", "--like", TC.like(tmp), "--judge", "fake", "--tastes", "3,47,90", "--pool", 40, "--chunk", 20, "--offer", 3, "--gens", 1, "--children", 3, "--alone", 6, "--go-on")
    TC.pilot_call("cards", "--out", tmp / "pilot")
    TC.call("run", "--out", tmp / "a", "--pilot", tmp / "pilot", "--judge", "fake", "--tastes", "3,47,90", "--starts", 5, "--size", 24, "--at-once", 2, "--go-on")
    TC.call("--long", tmp / "a", "--out", tmp / "v", main=LV.main)
    TC.call("--long", tmp / "a", "--out", tmp / "v", "--side", "random", main=LV.main)
    R = LC.Run(tmp / "a")
    for side, f in (("crowd", "evolution.html"), ("random", "evolution_random.html")):
        D = {k: json.loads(x) for k, x in re.findall(r'<script type="application/json" id="(\w+)">(.*?)</script>', (tmp / "v" / f).read_text(), re.S)}
        F = D["facts"]
        assert len(F["visits"]) == 24 and set(F["shelf"]) == set(R.shelf[side]) == set(F["films"]) and len(F["films"]) == len(set(F["films"]))
        im = lambda b: np.asarray(Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")).astype(float)      # noqa: E731
        for k, v in enumerate(F["visits"]):
            path, pack, y = R.visit[side, v["n"]]["path"], D[f"v{k // LV.VISITS}"], k % LV.VISITS
            kids, way = im(pack["kids"]), im(pack["way"])
            assert v["from"] == path[0] and v["out"] == R.visit[side, v["n"]]["published"]
            for g, row in enumerate(v["gens"]):
                assert len(row["ids"]) == 8 and all(R.world[i]["visit"] == v["n"] and R.world[i]["arm"] == side for i in row["ids"])
                assert (row["ids"][row["pick"]] if row["pick"] >= 0 else path[g]) == path[g + 1]
                assert row["junk"] == [int(not R.clean(i)) for i in row["ids"]]
                for x, i in enumerate(row["ids"]):
                    K = LV.KID
                    assert np.abs(kids[(y * 4 + g) * K:(y * 4 + g + 1) * K, x * K:(x + 1) * K] - LV.last(R, i, K)).mean() < 12, i
                if row["pick"] >= 0:
                    assert np.abs(way[y * LV.WAY:(y + 1) * LV.WAY, g * LV.WAY:(g + 1) * LV.WAY] - LV.last(R, path[g + 1], LV.WAY)).mean() < 12
        for j, i in enumerate(F["films"]):                                   # the film's first picture is its own world's
            a = im(D[f"f{j // LV.FILMS}"][j % LV.FILMS])
            p = R.out / "films" / f"{i}.npz"
            film = np.load(p)["film"] if p.exists() else R.moments(i)
            assert np.abs(a - LV.TR.tile(film[0], R.world[i]["crop"], LV.FILM)).mean() < 12, i
        for i, s in F["shelf"].items():                                      # later = how many published worlds have it behind them
            def behind(w):
                while R.world[w].get("visit") is not None:
                    w = R.visit[side, R.world[w]["visit"]]["path"][0]
                    yield w
            assert s["later"] == sum(i in behind(w) for w in F["shelf"]) and s["depth"] == R.world[i]["depth"]
            if side == "crowd":
                assert s["yes"] == sum(x > .5 for x in R.likes[i].values())
    return tmp / "v"


if __name__ == "__main__":
    print("ok", test_view())
