"""Score ASAL's own Figure 4 with the CLIP order measure used for our reproductions (12-10), so "reproduced" has a
reference number: how strongly do ASAL's published frames follow their prompts on this measure, and how does our best
reproduction (15h, nca_target.py --render learned) compare at the same times?

  python scripts/fig4_score.py --run RUNS/nca-asal-fig4-learned     # Colab GPU, a minute or two (CLIP download)
  Offline dry run (no downloads): python scripts/fig4_score.py --run ~/nca-dry-fifth --fm fake --device cpu
  (without --run only ASAL's rows are scored)

Frames: data/asal_fig4/row{1,2,3}.jpg, the three images embedded in the paper's PDF (arXiv 2412.17799v2, p. 9),
unchanged (data/asal_fig4/SOURCE.md); cut here at the measured black borders, 1 px inside each edge.

Measure (ours, as nca_target.eval_text): S[j, k] = mean CLIP similarity of the frames in prompt k's group to prompt j
(openai/clip-vit-base-patch32, unit vectors, image squashed to 224 px bilinear as ASAL's clip.py); match = mean of
the diagonal; order gain = match minus the mean off-diagonal entry (> 0: each group is closest to its own prompt).
Groups follow Figure 4's labels: rows 1 and 2, "one biological cell" over the frames at t = 32, 64, 96 and "two
biological cells" over t = 128, 160, 192, 224; row 3, four prompts over t = 32 | 64, 96 | 128, 160 | 192, 224. The
frame at t = 0 (the start) is not scored; its similarity to each prompt is reported as the prompt-bias reference.
Our run is scored the same way: frames at the same times from its best network, its 8 fixed eval starts and (for
--start mcircle) the 6-circle start, with the eval's seeds, drawn as in training (nearest-upscaled to 224 px).
Writes fig4_score.md and fig4_score.json into --run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import asal_target as AT

DATA = Path(__file__).resolve().parents[1] / "data" / "asal_fig4"
XS = [(5, 355), (360, 709), (714, 1064), (1069, 1419), (1423, 1773), (1778, 2128), (2133, 2482), (2487, 2837)]
Y = (5, 355)
TIMES = [32 * i for i in range(8)]
CELL = ["one biological cell", "two biological cells"]
ROWS = {
    "ASAL Fig 4 row 1": ("row1.jpg", CELL, [[32, 64, 96], [128, 160, 192, 224]]),
    "ASAL Fig 4 row 2 (other start)": ("row2.jpg", CELL, [[32, 64, 96], [128, 160, 192, 224]]),
    "ASAL Fig 4 row 3": ("row3.jpg", ["self-replicating molecules", "cells floating in primordial soup",
                                      "predator-prey dynamics", "alien animals roaming around"],
                         [[32], [64, 96], [128, 160], [192, 224]]),
}


def fig_frames(name: str) -> dict:
    """{t: (348, 348, 3) uint8} for t = 0, 32, ..., 224."""
    im = Image.open(DATA / name).convert("RGB")
    return {t: np.asarray(im.crop((x0 + 1, Y[0] + 1, x1 - 1, Y[1] - 1))) for t, (x0, x1) in zip(TIMES, XS)}


def order(S: np.ndarray) -> tuple[float, float]:
    n = len(S)
    d = float(np.diag(S).mean())
    return d, d - float(S[~np.eye(n, dtype=bool)].mean())


def score(fr: dict, groups: list, zt: np.ndarray, clip) -> dict:
    """fr {t: image}; groups [[t, ...] per prompt] -> S (prompt j, group k), match, order gain, per-frame sims."""
    ts = [t for g in groups for t in g]
    z = clip([fr[t] for t in ts])
    sim = zt @ z.T                                                        # (prompt, frame)
    S = np.stack([sim[:, [ts.index(t) for t in g]].mean(1) for g in groups], 1)
    m, og = order(S)
    bias = (zt @ clip([fr[0]]).T)[:, 0]
    return {"S": S, "match": m, "order_gain": og, "per_frame": {t: sim[:, i] for i, t in enumerate(ts)}, "start_bias": bias}


def text_vectors(prompts: list, fm: str, dev: str) -> np.ndarray:
    import nca_target as NT
    return NT.ClipLoss(fm, None, dev, prompts=prompts).zt[1:].cpu().numpy()


def our_rows(run: Path, fm: str, dev: str, clip) -> list:
    import torch
    import nca_target as NT
    st = json.loads((run / "state.json").read_text())
    s = st["settings"]
    rd = s.get("render", "grey")
    T, n = s["steps"], len(s["prompts"])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    groups = [[t for t in TIMES if t > 0 and min(t * n // T, n - 1) == k] for k in range(n)]   # Fig 4's grouping
    zt = text_vectors(s["prompts"], fm, dev)
    best = NT.load_net(run / "best.pt", s, dev)
    starts = NT.Starts(s, None, dev)
    sets = [(f"ours (15h best), {len(starts.evalset())} eval starts", starts.evalset())]
    if starts.kind == "mcircle":
        sets.append(("ours (15h best), 6-circle start", starts.multi(6)))
    out = []
    for name, X in sets:
        res = []
        for i in range(len(X)):
            fr = NT.frames(best, X[i], max(TIMES), lambda t: t % 32 == 0, rd, painter=best, seed=i)
            res.append(score({t: NT.show(fr[t], NT.disp(rd)) for t in TIMES}, groups, zt, clip))
        S = np.mean([r["S"] for r in res], 0)
        m, og = order(S)
        out.append({"name": name, "prompts": s["prompts"], "groups": groups, "S": S, "match": m, "order_gain": og,
                    "per_start": [r["order_gain"] for r in res],
                    "start_bias": np.mean([r["start_bias"] for r in res], 0), "iterations": st["best"]["it"]})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=None, help="an nca_target.py clip-text run folder to score the same way")
    p.add_argument("--fm", default="clip", help="clip, or fake (dry runs)")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    import nca_target as NT
    dev = NT.pick_device(a.device)
    clip = AT.AsalClip(a.fm)
    rows = []
    for name, (f, prompts, groups) in ROWS.items():
        r = score(fig_frames(f), groups, text_vectors(prompts, a.fm, dev), clip)
        rows.append({"name": name, "prompts": prompts, "groups": groups, **r})
    if a.run:
        rows += our_rows(Path(a.run).expanduser(), a.fm, dev, clip)
    L = ["# ASAL Figure 4 scored with our CLIP order measure (fig4_score.py)", "",
         f"fm = {a.fm}" + (" (FAKE: placeholders only)" if a.fm == "fake" else "") +
         ". Match = mean CLIP similarity of each prompt's frames to that prompt; order gain = match minus the mean "
         "similarity to the other prompts. Start bias = the t = 0 frame's similarity to each prompt (no dynamics yet).", "",
         "| frames | prompts | groups (t) | match | order gain | per prompt (own) | start bias | per start |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {' / '.join(r['prompts'])} | {' / '.join(','.join(map(str, g)) for g in r['groups'])} | "
                 f"{r['match']:.4f} | {r['order_gain']:+.4f} | {' '.join(f'{x:.3f}' for x in np.diag(r['S']))} | "
                 f"{' '.join(f'{x:.3f}' for x in r['start_bias'])} | "
                 f"{' '.join(f'{x:+.4f}' for x in r.get('per_start', []))} |")
    L += ["", "Similarity matrices S (rows: prompts, columns: prompt groups):", ""]
    for r in rows:
        L.append(f"- {r['name']}: " + "; ".join("[" + " ".join(f"{x:.3f}" for x in row) + "]" for row in r["S"]))
    text = "\n".join(L) + "\n"
    print(text)
    if a.run:
        run = Path(a.run).expanduser()
        (run / "fig4_score.md").write_text(text)
        js = [{k: (v.tolist() if isinstance(v, np.ndarray) else
                   {str(t): x.tolist() for t, x in v.items()} if isinstance(v, dict) else v) for k, v in r.items()}
              for r in rows]
        (run / "fig4_score.json").write_text(json.dumps({"fm": a.fm, "rows": js}, indent=1))


if __name__ == "__main__":
    main()
