"""--objective jev in scripts/asal_target.py (12-10): the judge's reference picture enters the cache key only when set,
the filmstrip layout, and a fake-judge run with a resume. Run: uv run python tests/test_jev_objective.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def test_ref_key():
    """The reference picture changes the cache key; without one the key is the old one (pinned in test_golden)."""
    from lenia.judge import Judge, Query
    from lenia.prompts import REPLICATE
    a, b, r, r2 = (np.full((8, 8, 3), v, np.uint8) for v in (10, 20, 30, 40))
    j = Judge("fake", {"backend": "fake", "model": "fake"}, Path(tempfile.mkdtemp()) / "c.sqlite", yes=True)
    k0, k1, k2 = (j.key(Query(REPLICATE, a, b, ref=x)) for x in (None, r, r2))
    assert len({k0, k1, k2}) == 3


def test_film_grid():
    import asal_target as AT
    g = AT.film_grid([np.full((224, 224, 3), 200, np.uint8)] * 6)
    assert g.shape == (452, 680, 3)
    assert (g[224:228] == 30).all() and (g[:, 224:228] == 30).all()


def test_fake_run():
    gif, members = ROOT / "runs" / "targets" / "urchin_2to4.gif", ROOT / "runs" / "asal-illum-s1" / "members.jsonl"
    if not (gif.exists() and members.exists()):
        print("skip test_fake_run: needs runs/targets/urchin_2to4.gif and runs/asal-illum-s1/members.jsonl")
        return
    with tempfile.TemporaryDirectory() as d:
        rule = next(json.loads(x)["rule"] for x in members.open() if '"i0004_09"' in x)    # the urchin runs' start world
        center = Path(d) / "center.json"
        center.write_text(json.dumps(rule))
        d = str(Path(d) / "run")
        base = [sys.executable, str(ROOT / "scripts" / "asal_target.py"), "run", "--out", d, "--fm", "fake",
                "--objective", "jev", "--judge", "fake"]
        r = subprocess.run(base + ["--target", f"urchin={gif}", "--center", str(center), "--size", "64", "--steps", "60", "--pop", "4",
                                   "--iters", "2", "--random", "0", "--render", "grey"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        r = subprocess.run(base + ["--iters", "3"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        st = json.loads((Path(d) / "state.json").read_text())
        assert st["it"] == 3 and st["settings"]["objective"] == "jev"
        assert (Path(d) / "jev_target.png").exists() and (Path(d) / "judge_cache.sqlite").exists()
        r = subprocess.run(base[:3] + ["--out", d + "x", "--fm", "fake", "--objective", "jev", "--target", f"urchin={gif}",
                                       "--center", str(center), "--random", "4"], capture_output=True, text=True)
        assert r.returncode != 0 and "--random 0" in r.stderr


if __name__ == "__main__":
    for f in (test_ref_key, test_film_grid, test_fake_run):
        f()
        print("ok", f.__name__)
