"""vocab_check.py (12-12): noun list reading, size-matched recall, the agreement test, and an end-to-end run with fake
embedders on a tiny synthetic illumination run. numpy only (runs without PyTorch)."""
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

import vocab_check as VC      # noqa: E402


def fake_run(d: Path) -> None:
    rng = np.random.default_rng(1)
    (d / "snapshots").mkdir(parents=True)
    for name, n in (("unselected", 12), ("1344", 10), ("30464", 12)):
        ids = [f"s{i:03d}" for i in range(n)]
        if name == "1344":
            ids = ids[:8] + ids[:2]                    # seed copies, as early snapshots hold
        tiles = rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)
        np.savez_compressed(d / "snapshots" / f"pop_{name}.npz", ids=np.array(ids), Z=np.zeros((n, 4), np.float32),
                            tiles=tiles)


def test_read_nouns(tmp_path=None):
    tmp_path = Path(tmp_path or tempfile.mkdtemp())
    (tmp_path / "n.txt").write_text("apple\nbat\n\nBat\nzebra\n")
    assert VC.read_nouns(tmp_path / "n.txt") == ["apple", "bat", "zebra"]
    (tmp_path / "n.tsv").write_text("Word\tuniqueID\napple\tapple\nbat\tbat1\nbat\tbat2\n")
    assert VC.read_nouns(tmp_path / "n.tsv") == ["apple", "bat"]


def test_recall_and_shared():
    S = np.array([[0.1, 0.5], [0.3, 0.2]])
    assert abs(VC.recall(S) - 0.4) < 1e-9
    r = VC.recall_matched(np.random.default_rng(0).random((20, 5)), 10, np.random.default_rng(0), 50)
    assert r["lo"] <= r["mean"] <= r["hi"] and r["n"] == 10
    A, B = np.array([[1, 2, 3], [4, 5, 6]]), np.array([[3, 9, 1], [7, 8, 0]])
    assert VC.shared(A, B) == [[1, 3], []]


def test_end_to_end(tmp_path=None):
    tmp_path = Path(tmp_path or tempfile.mkdtemp())
    run = tmp_path / "run"
    fake_run(run)
    (tmp_path / "n.txt").write_text("\n".join(f"noun{i}" for i in range(30)))
    argv = sys.argv
    sys.argv = ["vocab_check.py", "--run", str(run), "--nouns", str(tmp_path / "n.txt"), "--fm", "fake", "--draws", "20"]
    try:
        VC.main()
    finally:
        sys.argv = argv
    js = json.loads((run / "vocab" / "vocab.json").read_text())
    assert js["sets"] == {"unselected": 12, "1344": 8, "30464": 12} and js["matched_size"] == 8
    assert set(js["recall"]) == {"clip", "siglip2"} and all(len(v) == 3 for v in js["recall"].values())
    ag = js["agreement"]
    assert ag["set"] == "30464" and 0 <= ag["agreed"] <= 12 and 0 < ag["p"] <= 1
    for f in ("report.md", "sheet_clip.png", "sheet_siglip2.png", "sheet_agreed.png"):
        assert (run / "vocab" / f).exists()
    sys.argv = ["vocab_check.py", "--run", str(run), "--nouns", str(tmp_path / "n.txt"), "--fm", "fake", "--draws", "20",
                "--render", "mass"]
    try:
        VC.main()
    finally:
        sys.argv = argv
    js2 = json.loads((run / "vocab-mass" / "vocab.json").read_text())
    assert js2["render"] == "mass" and js2["recall"] != js["recall"]
    sys.argv = ["vocab_check.py", "--run", str(run), "--nouns", str(tmp_path / "n.txt"), "--fm", "fake", "--draws", "20",
                "--upto", "1344"]
    try:
        VC.main()
    finally:
        sys.argv = argv
    js3 = json.loads((run / "vocab-upto1344" / "vocab.json").read_text())
    assert js3["sets"] == {"unselected": 12, "1344": 8} and js3["agreement"]["set"] == "1344"


if __name__ == "__main__":
    test_read_nouns()
    test_recall_and_shared()
    test_end_to_end()
    print("ok")
