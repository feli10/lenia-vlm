"""Can Jev count cells? (12-10, ours.) Pixel counters failed on the urchin clip (project doc "NCA baseline -
results") and CLIP barely separates "one cell" from "two cells", so a decision model is tried as the division
measure. It is validated here on frames whose answer is known before it scores any run.

  python scripts/count_judge.py run --dry-run      # what would be asked and the estimated cost; no calls
  python scripts/count_judge.py run                # Jev, a few cents; stops at --max-usd (default 0.10)
  python scripts/count_judge.py run --judge fake --out /tmp/cj-fake   # offline dry run
  python scripts/count_judge.py report             # (also printed after run) -> runs/count-judge/report.md

Frames (ground truth from looking at them, 12-10):
  raw      the urchin clip as filmed (runs/targets/urchin_2to4.gif, 27 frames, 480 x 410 px): two cells in frames 0-9,
           four in 17-26 (the cleavage falls in 10-16, not scored)
  cleaned  the same frames through gif_target.clean (the runs' target: local contrast, 224 px), upscaled to 448 px
           (Jev needs 280-1568 px per side)
  asal     ASAL's Fig 4 row 1 (data/asal_fig4/row1.jpg, 348 px frames): one green cell at t = 32, 64; the green cell
           with a blue partner at t = 192, 224 (t = 96-160 in between, not scored)
Questions (lenia.prompts CELLS_MORE, CELLS_COUNT):
  duel   "which image shows more large, separate cells?", every pair asked in both orders.
         Test pairs: raw and cleaned, every frame of {0, 3, 6, 9} (2 cells) against every frame of {17, 20, 23, 26}
         (4 cells), 16 pairs each; asal, {32, 64} against {192, 224}, 4 pairs.
         Controls (same count, no right answer): raw and cleaned (0, 9), (3, 6), (17, 26), (20, 23); asal (192, 224).
  count  "how many large, separate cells?" 1 / 2 / 3 / 4 / 5 or more, one image per call: every raw frame,
         cleaned frames 0, 5, 10, 16, 21, 26, every asal frame.
Measures: duel accuracy with position bias removed, P(right) = (P(right | right one shown second) + P(right |
right one shown first)) / 2 per pair, averaged; controls: P(prefers the later frame), ideally 0.5; Jev's
position bias, the mean P(first). Count: the expected count (sum of n x P(n), "5 or more" as 5) and the most
likely answer per frame.
Pass, set before the run (ours): duel accuracy >= 0.8 on raw and on cleaned, and the most likely count right on
>= 80% of the scored raw frames (2 in 0-9, 4 in 17-26). If it passes, the count question can score runs
(division = the count rising between the halves).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, ChoiceQuery, Judge, Query, load_env
from lenia.prompts import CELLS_COUNT, CELLS_COUNT_OPTIONS, CELLS_MORE

GIF = REPO_ROOT / "runs" / "targets" / "urchin_2to4.gif"
TWO, FOUR = [0, 3, 6, 9], [17, 20, 23, 26]
SCORED_RAW = {**{i: 2 for i in range(0, 10)}, **{i: 4 for i in range(17, 27)}}
ASAL_ONE, ASAL_TWO = [32, 64], [192, 224]
CONTROLS = [(0, 9), (3, 6), (17, 26), (20, 23)]
CLEAN_COUNT = [0, 5, 10, 16, 21, 26]


def frames() -> dict:
    """{set: {frame: (H, W, 3) uint8}}."""
    import embedcheck as EC
    import fig4_score as FS
    import gif_target as G
    raw = [np.asarray(f) for f in EC.load_frames(EC.parse_gif(f"u={GIF}"))]
    up = lambda a: np.asarray(Image.fromarray(a).resize((448, 448), Image.BILINEAR))       # noqa: E731
    return {"raw": dict(enumerate(raw)), "cleaned": {i: up(G.clean(f)) for i, f in enumerate(raw)},
            "asal": FS.fig_frames("row1.jpg")}


def plan() -> tuple[list, list]:
    """-> (duels [(set, a, b, kind, truth)], counts [(set, frame)]); truth: the frame with more cells, or None."""
    duels = []
    for s in ("raw", "cleaned"):
        duels += [(s, a, b, "test", b) for a in TWO for b in FOUR]
        duels += [(s, a, b, "control", None) for a, b in CONTROLS]
    duels += [("asal", a, b, "test", b) for a in ASAL_ONE for b in ASAL_TWO]
    duels += [("asal", 192, 224, "control", None)]
    counts = [("raw", i) for i in range(27)] + [("cleaned", i) for i in CLEAN_COUNT] + [("asal", t) for t in range(0, 256, 32)]
    return duels, counts


def tokens(img: np.ndarray) -> float:
    return img.shape[0] * img.shape[1] / 18 ** 2                        # Jev bills about 1 token per 18 x 18 px


def run(a) -> None:
    F = frames()
    duels, counts = plan()
    est = sum((tokens(F[s][x]) + tokens(F[s][y]) + 400) * 2 for s, x, y, _, _ in duels) * JEV_USD_PER_TOKEN
    est += sum(tokens(F[s][i]) + 400 for s, i in counts) * JEV_USD_PER_TOKEN
    print(f"{2 * len(duels)} duel calls ({len(duels)} pairs, both orders), {len(counts)} count calls; "
          f"estimated ${est:.3f} on Jev (cap --max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        return
    if a.judge != "fake" and est > a.max_usd:
        sys.exit("estimate exceeds --max-usd; nothing called")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    per = est / max(1, 2 * len(duels) + len(counts))
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": per, "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "judge_cache.sqlite", yes=True)
    qs = []
    for s, x, y, _, _ in duels:
        qs += [Query(CELLS_MORE, F[s][x], F[s][y]), Query(CELLS_MORE, F[s][y], F[s][x])]
    v = judge.judge_many(qs, "cells duel")
    pr = judge.choose_many([ChoiceQuery(F[s][i], CELLS_COUNT, CELLS_COUNT_OPTIONS) for s, i in counts], "cells count")
    res = {"judge": a.judge, "model": judge.model, "snapshots": judge.cache.snapshots(), "spent_usd": judge.cache.total_cost(),
           "duels": [], "counts": []}
    for k, (s, x, y, kind, truth) in enumerate(duels):
        p_xy, p_yx = v[2 * k].p_first, v[2 * k + 1].p_first                 # P(first) in each order
        res["duels"].append({"set": s, "a": x, "b": y, "kind": kind, "truth": truth, "p_first_ab": p_xy, "p_first_ba": p_yx,
                             "p_b": None if None in (p_xy, p_yx) else ((1 - p_xy) + p_yx) / 2})   # P(b has more), unbiased
    for (s, i), p in zip(counts, pr):
        res["counts"].append({"set": s, "frame": i, "probs": p,
                              "expected": None if p is None else sum(int(o) * q for o, q in p.items()),
                              "argmax": None if p is None else int(max(p, key=p.get))})
    (out / "results.json").write_text(json.dumps(res, indent=1))
    report(a)


def report(a) -> None:
    out = Path(a.out)
    res = json.loads((out / "results.json").read_text())
    D, C = res["duels"], res["counts"]
    firsts = [d[k] for d in D for k in ("p_first_ab", "p_first_ba") if d[k] is not None]
    L = [f"# Can the judge count cells? (count_judge.py; judge {res['judge']}, model {res['model']}, "
         f"snapshots {res['snapshots']}, spent ${res['spent_usd']:.4f})", "",
         "Duel accuracy = P(picks the frame with more cells), position bias removed (both orders averaged). Controls: "
         "P(prefers the later frame) where both show the same count (0.5 = no preference). Position bias = mean "
         "P(first) over every duel call (0.5 = none).", "",
         f"Position bias: mean P(first) = {np.mean(firsts):.3f} over {len(firsts)} calls.", "",
         "| set | test pairs | duel accuracy | pairs right (P > 0.5) | controls: P(later) |", "|---|---|---|---|---|"]
    verdict = {}
    for s in ("raw", "cleaned", "asal"):
        t = [d["p_b"] for d in D if d["set"] == s and d["kind"] == "test" and d["p_b"] is not None]
        c = [d["p_b"] for d in D if d["set"] == s and d["kind"] == "control" and d["p_b"] is not None]
        acc = float(np.mean(t)) if t else float("nan")
        verdict[s] = acc
        L.append(f"| {s} | {len(t)} | {acc:.3f} | {sum(x > 0.5 for x in t)}/{len(t)} | "
                 f"{' '.join(f'{x:.2f}' for x in c)} |")
    L += ["", "Counts (expected count; most likely answer in brackets; truth where scored):", ""]
    for s in ("raw", "cleaned", "asal"):
        rows = [c for c in C if c["set"] == s]
        L.append(f"- {s}: " + ", ".join(f"{c['frame']}: {c['expected']:.2f} [{c['argmax']}]" if c["expected"] is not None
                                        else f"{c['frame']}: failed" for c in rows))
    sc = [c for c in C if c["set"] == "raw" and c["frame"] in SCORED_RAW and c["argmax"] is not None]
    right = sum(c["argmax"] == SCORED_RAW[c["frame"]] for c in sc)
    m2 = [c["expected"] for c in sc if SCORED_RAW[c["frame"]] == 2]
    m4 = [c["expected"] for c in sc if SCORED_RAW[c["frame"]] == 4]
    L += ["", f"Raw count, scored frames: most likely answer right on {right}/{len(sc)}; mean expected count "
          f"{np.mean(m2):.2f} on the 2-cell frames, {np.mean(m4):.2f} on the 4-cell frames.", ""]
    ok = verdict["raw"] >= 0.8 and verdict["cleaned"] >= 0.8 and len(sc) and right / len(sc) >= 0.8
    L.append(f"Pass (duel accuracy >= 0.8 on raw and cleaned, count right on >= 80% of scored raw frames): "
             f"{'YES' if ok else 'NO'}.")
    text = "\n".join(L) + "\n"
    (out / "report.md").write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--judge", default="jev")
    r.add_argument("--max-usd", type=float, default=0.10)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--config", default=None)
    r.add_argument("--out", default=str(REPO_ROOT / "runs" / "count-judge"))
    q = sub.add_parser("report")
    q.add_argument("--out", default=str(REPO_ROOT / "runs" / "count-judge"))
    a = p.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
