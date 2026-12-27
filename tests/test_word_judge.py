"""word_judge.py (12-25), offline (fake CLIP, fake judge, 64 px worlds): with a floor nothing reaches it must reproduce
word_map.py exactly; with the judge on, no cell changes hands against its verdict, a resume matches an uninterrupted
run, and the paired check runs through to the decision rule."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import word_judge as WJ                # noqa: E402
import word_map as WM                  # noqa: E402
from test_word_grow import like_run    # noqa: E402

DRY = ["--clip", "fake", "--children", "8", "--snapshots", "96"]


def call(mod, argv: list) -> None:
    old = sys.argv
    try:
        sys.argv = ["x"] + [str(x) for x in argv]
        mod.main()
    finally:
        sys.argv = old


def cells(d: Path) -> dict:
    return json.loads((d / "snapshots" / "cells_96.json").read_text())


def test_word_judge(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like = tmp / "like"
    like_run(like)
    base = ["run", "--like", like, "--budget", 96]
    call(WM, base + ["--out", tmp / "f"] + DRY)
    call(WJ, base + ["--out", tmp / "off", "--judge", "fake", "--floor", 2] + DRY)       # a floor above 1: CLIP alone
    assert cells(tmp / "off") == cells(tmp / "f") and not WJ.read_duels(tmp / "off")

    on = ["--judge", "fake", "--floor", 0.001] + DRY
    call(WJ, base + ["--out", tmp / "j"] + on)
    D = WJ.read_duels(tmp / "j")
    assert {r["verdict"] for r in D} == {"accept", "reject"}
    wins = {(r["it"], r["cell"]): r["child"] for r in csv.DictReader(open(tmp / "j" / "wins.csv", newline=""))}
    first = {}
    for r in D:
        first.setdefault(r["cell"], int(r["it"]))
        assert (wins.get((r["it"], r["cell"])) == r["child"]) == (r["verdict"] == "accept")
        assert float(r["new_score"]) > float(r["old_score"])
    asked = {(r["it"], r["cell"]) for r in D}
    assert all((i, c) in asked for (i, c) in wins if c in first and int(i) >= first[c])   # once judged, always judged
    assert "## Duels" in (tmp / "j" / "progress.md").read_text()

    call(WJ, ["run", "--like", like, "--budget", 48, "--out", tmp / "r"] + on)            # interrupted, then resumed
    call(WJ, ["run", "--out", tmp / "r", "--budget", 96])
    assert cells(tmp / "r") == cells(tmp / "j") and WJ.read_duels(tmp / "r") == D

    call(WJ, base + ["--out", tmp / "cap", "--max-duels", 2] + on)
    H = json.loads((tmp / "cap" / "state.json").read_text())["history"]
    assert max(h["duels"] for h in H) == 2 and sum(h["over_cap"] for h in H) > 0

    out = tmp / "jc"
    call(WJ, ["pairs", "--out", out, "--set", 96, "--fm", "fake", "--pair", f"4:{tmp / 'j'}:{tmp / 'f'}",
              "--pair", f"5:{tmp / 'cap'}:{tmp / 'f'}"])
    M = json.loads((out / "pairs.json").read_text())
    d = np.load(out / "tiles.npz")
    T = dict(zip([str(k) for k in d["keys"]], d["tiles"]))
    assert M["human"] and all(not np.array_equal(T[p["J"]], T[p["F"]]) for p in M["pairs"])
    call(WJ, ["ask", "--out", out, "--judge", "fake"])
    ans = json.loads((out / "answers-fake.json").read_text())
    (out / "answers-luna.json").write_text(json.dumps({"p_J": {i: 0.9 for i in ans["p_J"]}}))
    call(WJ, ["report", "--out", out])
    assert "have no answer" not in (out / "report.md").read_text()
    (out / "answers-luna.json").write_text(json.dumps({"p_J": {i: None if k == 0 else 0.9 for k, i in enumerate(ans["p_J"])}}))
    call(WJ, ["report", "--out", out])                                                    # a failed call is reported
    assert f"1 of {len(M['pairs'])} pairs have no answer" in (out / "report.md").read_text()
    by = {p["id"]: p for p in M["pairs"]}
    pick = lambda i, who: "left" if by[i]["left"] == who else "right"                    # noqa: E731
    for who, verdict in (("J", "The judge in the loop helps."), ("F", "Not shown")):
        (out / "felix.json").write_text(json.dumps([{"id": i, "pick": pick(i, who), "note": ""} for i in M["human"]]))
        call(WJ, ["report", "--out", out])
        text = (out / "report.md").read_text()
        n = len(M["human"])
        assert f"Prefers J on {n if who == 'J' else 0} of {n} decided" in text
        assert (verdict if n >= 5 else "Not shown") in text


if __name__ == "__main__":
    test_word_judge()
    print("word_judge: ok")
