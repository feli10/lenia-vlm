"""word_grow.py (12-17): the fixed-background score equals word_map's softmax on background words; tiny offline runs
(fake CLIP, fake VLM, numpy, 64 px worlds): a VLM-grown run with a resume, its lookup pair, and arm H on a word map."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import word_grow as WG     # noqa: E402
import word_map as WM      # noqa: E402
from test_word_map import like_run as _like    # noqa: E402


def like_run(d: Path) -> None:
    """test_word_map's like run without the grid-noise rule: at 64 px most seeds are noise, and the namer needs 16."""
    _like(d)
    st = json.loads((d / "state.json").read_text())
    st["settings"]["max_texture"] = 0
    (d / "state.json").write_text(json.dumps(st))

DRY = ["--clip", "fake", "--vlm", "fake", "--size", "64", "--R", "5", "--warmup", "100", "--render", "60", "--gap", "20",
       "--init", "4", "--children", "8", "--every", "3", "--snapshots", "48,96"]


def main_with(argv: list) -> None:
    """word_grow.py with these arguments. Arm H shows 8 worlds a call here, not 16: a tiny word map holds about 17, and
    a rounding difference between platforms can take it below 16 (Colab, 12-25)."""
    old, show = sys.argv, WG.SHOW
    try:
        sys.argv = ["word_grow.py"] + argv
        WG.SHOW = 8 if argv[0] == "after" else show
        WG.main()
    finally:
        sys.argv, WG.SHOW = old, show


def test_score_matches_word_map(tmp_path=None):
    d = Path(tmp_path or tempfile.mkdtemp())
    like_run(d / "like")
    from lenia.embed import ClipScorer
    clip = ClipScorer("fake")
    W = WG.Words(clip, d / "like" / "things_concepts.tsv", d)
    tiles = np.random.default_rng(0).integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
    P0, _ = WM.scores(clip, tiles, W.TB)
    E, L = WG.embed(clip, tiles, W.TB)
    T, inb = W.vec(W.bg)
    assert inb.all() and np.allclose(WG.word_scores(E, L, T, inb), P0, atol=1e-6)
    T2, inb2 = W.vec(["spiral shell"])                    # a new word: background + itself
    P2 = WG.word_scores(E, L, T2, inb2)
    X = 100 * np.einsum("npd,d->np", E, T2[0])
    ref = (np.exp(X) / (np.exp(X) + np.exp(L))).mean(1)
    assert not inb2[0] and np.allclose(P2[:, 0], ref)


def test_grow_lookup_and_after(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    g = tmp / "g"
    main_with(["run", "--out", str(g), "--like", str(tmp / "like"), "--grow", "vlm", "--budget", "48"] + DRY)
    st = json.loads((g / "state.json").read_text())
    assert st["sims"] == 48 and st["snaps"] == ["48"]
    main_with(["run", "--out", str(g), "--budget", "96", "--vlm", "fake"])    # resume (budget is read from state)
    st = json.loads((g / "state.json").read_text())
    names = [json.loads(x) for x in open(g / "names.jsonl")]
    assert st["calls"] == len(names) >= 2 and [n["call"] for n in names] == list(range(len(names)))
    cells = json.loads((g / "snapshots" / "cells_48.json").read_text())
    assert cells and all(not c["things"] for c in cells.values())             # fake VLM words are not THINGS nouns
    lk = tmp / "l"
    main_with(["run", "--out", str(lk), "--like", str(tmp / "like"), "--grow", "lookup", "--pair", str(g),
               "--budget", "96"] + DRY)
    ln = [json.loads(x) for x in open(lk / "names.jsonl")]
    assert [(n["it"], len(n["added"])) for n in ln] == [(n["it"], len(n["added"])) for n in names]
    lc = json.loads((lk / "snapshots" / "cells_96.json").read_text())
    assert all(c["things"] for c in lc.values())
    WG.progress(type("A", (), {"out": str(g)}))
    assert (g / "progress.md").exists()
    wm = tmp / "wm"                                                          # a tiny word map for arm H
    import test_word_map  # noqa: F401
    old = sys.argv
    try:
        sys.argv = ["word_map.py", "run", "--out", str(wm), "--like", str(tmp / "like"), "--clip", "fake", "--budget", "160", "--snapshots", "160"]
        WM.main()
    finally:
        sys.argv = old
    h = tmp / "h"
    main_with(["after", "--map", str(wm), "--at", "160", "--out", str(h), "--clip", "fake", "--vlm", "fake", "--calls", "1"])
    hc = json.loads((h / "snapshots" / "cells_160.json").read_text())
    assert hc and (h / "snapshots" / "pop_160.npz").exists()


if __name__ == "__main__":
    test_score_matches_word_map()
    test_grow_lookup_and_after()
    print("word_grow: ok")
