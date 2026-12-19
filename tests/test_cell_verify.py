"""cell_verify.py (12-17): build, run (fake judge) and report on tiny offline runs of every arm (G, L, F, H)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cell_verify as CV          # noqa: E402
import word_map as WM             # noqa: E402
from test_word_grow import DRY, like_run, main_with     # noqa: E402


def call(mod, argv: list) -> None:
    old = sys.argv
    try:
        sys.argv = ["x"] + argv
        mod.main()
    finally:
        sys.argv = old


def test_build_run_report(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    like_run(tmp / "like")
    dry = [x if x != "48,96" else "96" for x in DRY]
    main_with(["run", "--out", str(tmp / "g"), "--like", str(tmp / "like"), "--grow", "vlm", "--budget", "96"] + dry)
    main_with(["run", "--out", str(tmp / "l"), "--like", str(tmp / "like"), "--grow", "lookup", "--pair", str(tmp / "g"),
               "--budget", "96"] + dry)
    call(WM, ["run", "--out", str(tmp / "f"), "--like", str(tmp / "like"), "--clip", "fake", "--budget", "96",
              "--snapshots", "96"])
    main_with(["after", "--map", str(tmp / "f"), "--at", "96", "--out", str(tmp / "h"), "--clip", "fake", "--vlm", "fake",
               "--calls", "1"])
    out = tmp / "cc"
    call(CV, ["build", "--out", str(out), "--set", "96", "--nouns", str(tmp / "like" / "things_concepts.tsv"), "--fm",
              "fake", "--pool", "24"] + sum([["--run", f"{a}:4:{tmp / d}"] for a, d in
                                             (("G", "g"), ("L", "l"), ("F", "f"), ("H", "h"))], []))
    meta = json.loads((out / "questions.json").read_text())
    qs = meta["questions"]
    assert {q["arm"] for q in qs} == {"G", "L", "F", "H"} and all(q["word"] in q["menu"] for q in qs)
    assert not any(q["word"].lower() in {w.lower() for w in WM.CATCH_ALL} for q in qs)
    assert all(len(set(x.lower() for x in q["menu"])) == 4 for q in qs) and meta["human"]
    call(CV, ["run", "--out", str(out), "--judge", "fake"])
    text = (out / "report.md").read_text()
    assert "| G4 |" in text and "G vs L" in text
    byid = {q["id"]: q for q in qs}                     # Felix's answers: the cell's word on every question
    (out / "felix.json").write_text(json.dumps([{"id": i, "pick": byid[i]["word"], "note": ""} for i in meta["human"]]))
    call(CV, ["report", "--out", str(out)])
    assert "the gate" in (out / "report.md").read_text()
    hard = tmp / "cc-hard"                               # hard distractors, plus another snapshot of F (budget test)
    call(CV, ["build", "--out", str(hard), "--set", "96", "--nouns", str(tmp / "like" / "things_concepts.tsv"), "--fm",
              "fake", "--pool", "24", "--distractors", "hard", "--run", f"G:4:{tmp / 'g'}", "--run", f"F:4:{tmp / 'f'}",
              "--run", f"F30:4:{tmp / 'f'}@96"])
    hq = json.loads((hard / "questions.json").read_text())
    assert hq["distractors"] == "hard" and {r["label"] for r in hq["runs"]} == {"G4", "F4", "F304"}
    assert all(len(set(x.lower() for x in q["menu"])) == 4 for q in hq["questions"])
    call(CV, ["run", "--out", str(hard), "--judge", "fake"])
    assert "F304 vs F4" in (hard / "report.md").read_text()


if __name__ == "__main__":
    test_build_run_report()
    print("cell_verify: ok")
