"""word_map.py (12-14): the vocabulary (catch-all words added once), the palette-averaged softmax score, and a tiny
offline run (fake CLIP, numpy, 64 px worlds) with a resume: cells, snapshots in vocab_check's format, goal-switch log."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import word_map as WM      # noqa: E402


def like_run(d: Path) -> None:
    d.mkdir(parents=True)
    st = {"settings": {"size": 64, "R": 5, "beta": 2.0, "warmup": 100, "render": 60, "gap": 20, "start_seed": 0,
                       "sim_batch": 16, "max_texture": 0.3, "mut_scale": 3.0, "init": 4, "init_seed": 4, "seed": 1},
          "args": {"children": 8, "budget": 32, "snapshots": "24,32"}}
    (d / "state.json").write_text(json.dumps(st))
    (d / "things_concepts.tsv").write_text("Word\tuniqueID\n" + "".join(f"noun{i}\tn{i}\n" for i in range(40))
                                           + "Pattern\tpattern\n")


def test_vocabulary_and_score(tmp_path=None):
    d = Path(tmp_path or tempfile.mkdtemp()) / "like"
    like_run(d)
    words, catch = WM.vocabulary(d / "things_concepts.tsv")
    assert len(words) == 45 and sum(catch) == 4 and "pattern" not in words       # THINGS' "Pattern" is not added again
    from lenia.embed import ClipScorer
    clip = ClipScorer("fake")
    T = np.stack([clip.text(w) for w in words])
    tiles = np.random.default_rng(0).integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    P, Z = WM.scores(clip, tiles, T)
    assert P.shape == (3, 45) and np.allclose(P.sum(1), 1) and Z.shape[0] == 3


def test_run_and_resume(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    out = tmp / "wm"
    argv = sys.argv
    try:
        sys.argv = ["word_map.py", "run", "--out", str(out), "--like", str(tmp / "like"), "--clip", "fake", "--budget", "24"]
        WM.main()
        st = json.loads((out / "state.json").read_text())
        assert st["sims"] == 24 and st["it"] == 2 and st["snaps"] == ["24"]
        sys.argv = ["word_map.py", "run", "--out", str(out), "--budget", "32"]       # resume, extended by --budget
        WM.main()
    finally:
        sys.argv = argv
    st = json.loads((out / "state.json").read_text())
    assert st["sims"] == 32 and st["snaps"] == ["24", "32"] and len(st["history"]) == 3
    d = np.load(out / "snapshots" / "pop_32.npz")
    cells = json.loads((out / "snapshots" / "cells_32.json").read_text())
    assert set(c["world"] for c in cells.values()) == set(str(x) for x in d["ids"])
    assert d["tiles"].shape[1:] == (224, 224, 3) and len(d["Z"]) == len(d["ids"])
    W = list(csv.DictReader(open(out / "wins.csv")))
    assert {r["kind"] for r in W} <= {"seed", "first", "refine", "switch"} and any(r["kind"] == "seed" for r in W)
    assert all(int(r["it"]) <= 2 for r in csv.DictReader(open(out / "log.csv")))
    rep = (out / "progress.md").read_text()
    assert "Goal switching" in rep and (out / "sheet_32.png").exists()
    assert st["args"]["parents"] == "cell" and "lineages" in st["history"][-1]


def test_lineage_parents(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    out = tmp / "wm-lin"
    argv = sys.argv
    try:
        sys.argv = ["word_map.py", "run", "--out", str(out), "--like", str(tmp / "like"), "--clip", "fake",
                    "--parents", "lineage"]
        WM.main()
    finally:
        sys.argv = argv
    st = json.loads((out / "state.json").read_text())
    assert st["args"]["parents"] == "lineage" and st["sims"] == 32
    L = list(csv.DictReader(open(out / "log.csv")))
    kids = [r for r in L if r["parent"]]
    held = {r["root"] for r in L if r["it"] == "0"}
    assert kids and {r["root"] for r in kids} <= held
    assert "Parents: lineage" in (out / "progress.md").read_text()


def test_init_seed(tmp_path=None):
    import argparse
    import asal_illum as AI
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    st = json.loads((tmp / "like" / "state.json").read_text())
    base = argparse.Namespace(**st["settings"], axes=[])
    other = argparse.Namespace(**{**st["settings"], "init_seed": 9}, axes=[])
    r0, r1 = AI.seed_rules(base), AI.seed_rules(other)
    assert len(r0) == len(r1) == 16
    same = [a.to_dict() == b.to_dict() for a, b in zip(r0, r1)]
    assert all(same[:12]) and not any(same[12:])              # founders kept, the other draws changed
    out = tmp / "wm-i9"
    argv = sys.argv
    try:
        sys.argv = ["word_map.py", "run", "--out", str(out), "--like", str(tmp / "like"), "--clip", "fake",
                    "--init-seed", "9", "--budget", "16"]
        WM.main()
    finally:
        sys.argv = argv
    assert json.loads((out / "state.json").read_text())["settings"]["init_seed"] == 9


if __name__ == "__main__":
    test_vocabulary_and_score()
    test_run_and_resume()
    test_lineage_parents()
    test_init_seed()
    print("ok")
