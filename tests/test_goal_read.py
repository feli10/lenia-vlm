"""goal_read.py (12-29), offline with small made-up worlds: ask, page and report run through; the favourites are the highest answers; the marks count what they say."""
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

import goal_read as GR                # noqa: E402


def call(*argv) -> None:
    old, sys.argv = sys.argv, ["x"] + [str(x) for x in argv]
    try:
        GR.main()
    finally:
        sys.argv = old


def world(tmp: Path, n: int = 60) -> None:
    rng = np.random.default_rng(0)
    GR.ROOT, GR.FILMS = tmp / "goal-read", tmp / "new40"
    GR.ROOT.mkdir(parents=True)
    GR.FILMS.mkdir()
    f = np.zeros((n - 10, 5, 3, 160, 160), np.uint8)
    for i in range(n - 10):
        f[i, :, :, 60:90, 60:90] = 90
        f[i, 1:, 0, 60:62 + i // 2, 60:90] = 255                         # world i changes more than world i - 2
    np.savez_compressed(GR.ROOT / "films.npz", frames=f, siblings=f[:16])
    np.savez_compressed(GR.FILMS / "films.npz", tiles=np.repeat(rng.integers(0, 40, (12, 1, 304, 304, 3), np.uint8), 5, 1), digits=np.zeros((5, 26, 26), np.uint8))
    key = [{"id": f"w{i}", "crop": [75, 75, 64]} for i in range(n - 10)] + [{"id": f"r{i}", "film": i + 1} for i in range(10)]
    (GR.ROOT / "key.json").write_text(json.dumps({"worlds": key, "siblings": [{"id": f"k{i}", "litter": f"p{i // 8}", "crop": [75, 75, 64]} for i in range(16)]}))


def test_goal_read(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    world(tmp)
    out, n = tmp / "out", 60
    call("ask", "--judge", "fake", "--out", out)
    res = json.loads((out / "answers.json").read_text())
    chg = np.array(res["change"])
    assert np.array(res["answers"]["A"]).shape == (2, n) and np.array(res["siblings"]["A"]).shape == (2, 16) and len(chg) == n and chg[49] > chg[20] > chg[3]
    x = np.random.default_rng(1).permutation(n) / n                      # A: unrelated to change; B: is the amount of change; C: always the same
    res["answers"].update(A=[x.tolist()] * 2, B=[(chg + np.arange(n) * 1e-9).tolist()] * 2, C=[np.full(n, .5).tolist()] * 2)
    y = np.arange(16) / 16
    res["siblings"].update(A=[y.tolist()] * 2, B=[y.tolist(), y[::-1].tolist()], C=[np.full(16, .5).tolist()] * 2)
    (out / "answers.json").write_text(json.dumps(res))
    call("page", "--out", out)
    k = json.loads((out / "page_key.json").read_text())
    S = k["sets"]
    top = lambda v: set(np.argsort(-v)[:10].tolist())                    # noqa: E731
    assert set(S["A"]) == top(x) and set(S["B"]) == top(chg)
    assert len(set(S["A partners"])) == 10 and max(x[S["A partners"]]) < .5 and np.abs(chg[S["A"]] - chg[S["A partners"]]).mean() < .3 * chg.std()
    first = k["deck"][:-5]
    assert len(set(first)) == len(first) == len(set().union(*map(set, S.values()))) and set(k["deck"][-5:]) <= set(first)
    html = (out / "page.html").read_text()
    assert "/*" not in html and html.count("data:image/webp") == len(first)
    for w in ("answers", "random", "favourite", "partner"):
        assert w not in html                                                 # nothing on the page says which world came from where
    a, b = set(S["A"]), set(S["B"])
    tick = lambda w: ("a" if w in a else "") + ("b" if w in b else "") or "-"             # noqa: E731
    line = "Goal page: " + " ".join(f"{i + 1}{tick(w)}" for i, w in enumerate(k["deck"]))
    call("report", "--out", out, "--labels", line)
    r = (out / "report.md").read_text()
    row = lambda h: next(z for z in r.splitlines() if z.startswith(f"| {h}")).split("|")[2:5]                 # noqa: E731
    assert "Take goal A." in r and "15 of 15 ticks" in r
    m = row("marks missed")
    assert m[0].strip() == "none" and m[1].strip() == "more than change" and "steady" in m[2] and "true" in m[2]      # B is only the amount of change
    assert "| A | 1.00 | 0.00 |" in r and "| C | 0.12 | 1.00 |" in r                    # siblings: always the same pick; always tied
    deck = line.split()[2:]
    flip = " ".join(["Goal page:"] + deck[:-5] + [f"{len(first) + i + 1}{'c' if 'c' not in z else '-'}" for i, z in enumerate(deck[-5:])])
    call("report", "--out", out, "--labels", flip)
    assert "Nothing is decided" in (out / "report.md").read_text()           # Felix disagrees with himself
    for bad in (line[:-4], line.replace(" 7", " 77", 1), line + " 1a", "nonsense"):
        try:
            call("report", "--out", out, "--labels", bad)
        except SystemExit:
            continue
        raise AssertionError("a broken line was accepted")


if __name__ == "__main__":
    test_goal_read()
    print("ok")
