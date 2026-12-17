"""map_view.py (12-17): one illumination-like and one word-map-like fake run on a shared map; data.js holds every
world with its lineage, nouns, Jev pick and cells; missing vocab / Jev outputs are tolerated."""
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

import map_view as MV      # noqa: E402


def fake(d: Path, n: int, prefix: str, word_map: bool) -> None:
    rng = np.random.default_rng(len(prefix))
    (d / "snapshots").mkdir(parents=True)
    ids = [f"{prefix}{i:03d}" for i in range(n)]
    np.savez_compressed(d / "snapshots" / "pop_64.npz", ids=np.array(ids), Z=rng.normal(size=(n, 8)).astype(np.float32),
                        tiles=rng.integers(0, 256, (n, 24, 24, 3), dtype=np.uint8))
    (d / "members.jsonl").write_text("".join(json.dumps({"id": w, "root": i % 3}) + "\n" for i, w in enumerate(ids)))
    if word_map:
        (d / "snapshots" / "cells_64.json").write_text(json.dumps({f"noun{j}": {"world": ids[j % n], "score": 0.1 * j}
                                                                    for j in range(5)}))
        (d / "vocab").mkdir()
        top = {w: [f"noun{(i + k) % 9}" for k in range(5)] for i, w in enumerate(ids)}
        (d / "vocab" / "vocab.json").write_text(json.dumps({"agreement": {"set": "64"},
                                                            "dictionary": {"clip": {"worlds": top}, "siglip2": {"worlds": top}}}))
        (d / "wordcheck").mkdir()
        qs = [{"id": f"r{i}", "world": w, "kind": "real", "claims": {"clip": top[w][0], "siglip2": top[w][0]}}
              for i, w in enumerate(ids[:4])]
        (d / "wordcheck" / "questions.json").write_text(json.dumps({"set": "64", "questions": qs}))
        np.savez(d / "text_clip.npz", words=np.array([f"noun{j}" for j in range(9)]),
                 T=rng.normal(size=(9, 8)).astype(np.float32))
        (d / "wordcheck" / "results.json").write_text(json.dumps({"answers": [{"id": q["id"], "probs": {q["claims"]["clip"]: 0.7, "none": 0.3}} for q in qs]}))


def test_map_view(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    fake(tmp / "illum", 10, "i", False)
    fake(tmp / "wm", 12, "m", True)
    argv = sys.argv
    try:
        sys.argv = ["map_view.py", "--runs", str(tmp / "illum"), str(tmp / "wm") + ":64", "--out", str(tmp / "view"), "--px", "16",
                    "--sample", "8", "--layout", "pca", "--no-open"]
        MV.main()
    finally:
        sys.argv = argv
    js = (tmp / "view" / "data.js").read_text()
    runs = json.loads(js.split("const RUNS=")[1].split(";\n")[0])
    W = json.loads(js.split("const W=")[1].split(";\n")[0])
    assert [r["kind"] for r in runs] == ["illumination", "word map"] and len(W) == 22
    assert runs[0]["has_vocab"] is False and runs[1]["has_jev"] is True
    m0 = next(w for w in W if w["id"] == "m000")
    assert m0["jev"]["verified"] and m0["cells"] and m0["root"] == 0 and m0["clip"][0] == "noun0"
    assert all(0 <= w["x"] <= 1 and 0 <= w["y"] <= 1 for w in W)
    assert sum(w["s"] for w in W) == 16 and [r["ns"] for r in runs] == [8, 8]
    D = json.loads(js.split("const DICT=")[1].split(";\n")[0])
    assert D["words"] and set(D["best"]) == {"0", "1"} and all(len(v) == len(D["words"]) for v in D["best"].values())
    WV = json.loads(js.split("const WV=")[1].split(";\n")[0])
    assert len(WV["words"]) == 9 and WV["cats"] == ["other"] and set(WV["best"]) == {"0", "1"}
    assert all(0 <= b[1] <= 1 and W[b[0]]["s"] == 1 for b in WV["best"]["0"])
    i_s, _, i_f, _ = D["best"]["1"][0]
    assert W[i_s]["r"] == 1 and W[i_s]["s"] == 1 and W[i_f]["r"] == 1
    assert (tmp / "view" / "sheet_1.jpg").exists() and "function atlas" in (tmp / "view" / "index.html").read_text()


def test_discover(tmp_path=None):
    import os
    tmp = Path(tmp_path or tempfile.mkdtemp())
    fake(tmp / "asal-illum-x", 10, "i", False)
    fake(tmp / "word-map-x", 12, "m", True)
    (tmp / "other").mkdir()
    old, argv = os.environ.get("LENIA_RUNS"), sys.argv
    os.environ["LENIA_RUNS"] = str(tmp)
    try:
        assert [Path(p).name for p in MV.discover()] == ["asal-illum-x", "word-map-x"]
        sys.argv = ["map_view.py", "--px", "16", "--sample", "8", "--layout", "pca", "--no-open"]
        MV.main()
        sys.argv = ["map_view.py", "--runs", "word-map-x:64", "--out", str(tmp / "v2"), "--layout", "pca", "--no-open"]
        MV.main()
    finally:
        sys.argv = argv
        if old is None:
            os.environ.pop("LENIA_RUNS")
        else:
            os.environ["LENIA_RUNS"] = old
    assert (tmp / "map-view" / "index.html").exists() and (tmp / "v2" / "sheet_0.jpg").exists()


if __name__ == "__main__":
    test_map_view()
    test_discover()
    print("ok")
