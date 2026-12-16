"""word_verify.py (12-14): the question plan (claims on the menu, distractors outside both top-5 lists, controls use
another world's claims), Felix's sample, and build -> run (fake judge) -> report with a fake felix.json, on a tiny
synthetic run. numpy only (runs without PyTorch)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import word_verify as WV      # noqa: E402

NOUNS = [f"noun{i}" for i in range(60)]


def fake_run(d: Path, n: int = 50) -> None:
    rng = np.random.default_rng(2)
    (d / "snapshots").mkdir(parents=True)
    (d / "vocab").mkdir()
    ids = [f"w{i:03d}" for i in range(n)]
    np.savez_compressed(d / "snapshots" / "pop_30464.npz", ids=np.array(ids), Z=np.zeros((n, 4), np.float32),
                        tiles=rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8))
    top = lambda: {w: [NOUNS[j] for j in rng.choice(20, 5, replace=False)] for w in ids}   # noqa: E731
    vocab = {"dictionary": {"clip": {"worlds": top()}, "siglip2": {"worlds": top()}},
             "agreement": {"set": "30464", "entries": [{"world": ids[0], "nouns": ["noun1"]}]}}
    (d / "vocab" / "vocab.json").write_text(json.dumps(vocab))
    (d / "things_concepts.tsv").write_text("Word\tuniqueID\n" + "".join(f"{w}\t{w}\n" for w in NOUNS))


def test_plan(tmp_path=None):
    d = Path(tmp_path or tempfile.mkdtemp()) / "run"
    fake_run(d)
    vocab = json.loads((d / "vocab" / "vocab.json").read_text())
    C, S = vocab["dictionary"]["clip"]["worlds"], vocab["dictionary"]["siglip2"]["worlds"]
    qs = WV.plan(vocab, NOUNS, 0)
    assert len(qs) == 100 and sum(q["kind"] == "real" for q in qs) == 50
    for q in qs:
        assert len(q["nouns"]) == 4 == len(set(q["nouns"])) and sorted(q["order"]) == sorted(q["nouns"])
        src = q["source"]
        assert q["claims"] == {"clip": C[src][0], "siglip2": S[src][0]}
        assert set(q["claims"].values()) <= set(q["nouns"])
        banned = set(C[q["world"]] + S[q["world"]] + C[src] + S[src])
        assert not (set(q["nouns"]) - set(q["claims"].values())) & banned
        assert (src == q["world"]) == (q["kind"] == "real")
    h = WV.human_sample(qs, 0)
    kinds = [q["kind"] for q in qs if q["id"] in h]
    assert kinds.count("real") == 30 and kinds.count("control") == 10
    assert len({q["world"] for q in qs if q["id"] in h}) == 40


def test_end_to_end(tmp_path=None):
    d = Path(tmp_path or tempfile.mkdtemp()) / "run"
    fake_run(d)
    argv = sys.argv
    try:
        for cmd in (["build"], ["run", "--judge", "fake"]):
            sys.argv = ["word_verify.py", *cmd[:1], "--run", str(d), *cmd[1:]]
            WV.main()
        meta = json.loads((d / "wordcheck" / "questions.json").read_text())
        byid = {q["id"]: q for q in meta["questions"]}
        felix = [{"id": i, "pick": byid[i]["claims"]["clip"] if k % 2 else "none", "note": "a frog" if k == 0 else ""}
                 for k, i in enumerate(meta["human"])]
        (d / "wordcheck" / "felix.json").write_text(json.dumps(felix))
        sys.argv = ["word_verify.py", "report", "--run", str(d)]
        WV.main()
    finally:
        sys.argv = argv
    html = (d / "wordcheck" / "blind.html").read_text()
    assert "__DATA__" not in html and html.count('"id":') == 40
    res = json.loads((d / "wordcheck" / "results.json").read_text())
    assert len(res["answers"]) == 100 and all(abs(sum(x["probs"].values()) - 1) < 1e-6 for x in res["answers"])
    rep = (d / "wordcheck" / "report.md").read_text()
    assert "Felix's blind sample (40 of 40 answered)" in rep and "Pass" in rep and "a frog" in rep
    assert (d / "wordcheck" / "sheet_verified.png").exists()
    # colour check: three more renders (fake judge), a fake embedder rerun, then the comparison
    v = json.loads((d / "vocab" / "vocab.json").read_text())
    for r in ("gbr", "brg"):
        (d / f"vocab-{r}").mkdir()
        for m in ("clip", "siglip2"):
            v["dictionary"][m]["covered_nouns"] = 7
            W = v["dictionary"][m]["worlds"]
            W["w001"] = ["noun59"] + W["w001"][1:]            # one world's top noun changes when redrawn
        (d / f"vocab-{r}" / "vocab.json").write_text(json.dumps(v))
    v0 = json.loads((d / "vocab" / "vocab.json").read_text())
    for m in ("clip", "siglip2"):
        v0["dictionary"][m]["covered_nouns"] = 9
    (d / "vocab" / "vocab.json").write_text(json.dumps(v0))
    try:
        for r in ("gbr", "brg", "mass"):
            sys.argv = ["word_verify.py", "run", "--run", str(d), "--judge", "fake", "--render", r]
            WV.main()
    finally:
        sys.argv = argv
    for r in ("gbr", "brg", "mass"):
        assert (d / "wordcheck" / f"results-{r}.json").exists() and (d / "wordcheck" / f"judge_cache-{r}.sqlite").exists()
    col = (d / "wordcheck" / "colour.md").read_text()
    assert "palette-free (orig, gbr and brg)" in col and "orig and mass" in col and "noun59" not in col
    assert "| gbr | clip |" in col and "(orig 9)" in col


def test_sample(tmp_path=None):
    d = Path(tmp_path or tempfile.mkdtemp()) / "run"
    fake_run(d)
    argv = sys.argv
    try:
        sys.argv = ["word_verify.py", "build", "--run", str(d), "--out", str(d / "wc-s"), "--sample", "45"]
        WV.main()
    finally:
        sys.argv = argv
    meta = json.loads((d / "wc-s" / "questions.json").read_text())
    real = [q for q in meta["questions"] if q["kind"] == "real"]
    assert len(real) == 45 and len(meta["questions"]) == 90 and len(meta["human"]) == 40


def test_recolor():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    g, b = WV.recolor(t, "gbr"), WV.recolor(t, "brg")
    assert (g[..., 0] == t[..., 1]).all() and (g[..., 2] == t[..., 0]).all()
    assert (WV.recolor(g, "gbr") == b).all() and (WV.recolor(b, "gbr") == t).all()    # a 3-cycle
    m = WV.recolor(t, "mass")
    assert m.shape == t.shape and (m[..., 0] == m[..., 1]).all() and m.max() == 255
    s = t.astype(float).sum(-1)
    i, j = np.unravel_index(np.argmin(s[0]), s[0].shape)
    assert m[0, i, j, 0] == m[0].min()                                                   # darkest stays darkest


if __name__ == "__main__":
    test_plan()
    test_sample()
    test_recolor()
    test_end_to_end()
    print("ok")
