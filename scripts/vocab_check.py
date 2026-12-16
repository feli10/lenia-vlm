"""Vocabulary check (12-12): the "free dictionary" an existing archive already holds, before any word-driven search is
built (project doc "Semantic library of ALife worlds - prior work scan").

In three sentences: every saved population of the ASAL illumination run is looked up against a fixed list of nouns
(THINGS, as in Sam's Semantic Recall), giving each noun its best-matching world and each world its best nouns. This
shows how much vocabulary MaCE can plausibly express with no word-chosen targets at all, whether illumination raised it
over unselected worlds, and what the bar is that a VLM-driven word library has to beat. Two embedders score it, the
search's own CLIP and a held-out SigLIP2, and a world only counts as a candidate entry when both put the same noun in
its top 5 (a shuffled pairing gives the chance level of that agreement).

  python scripts/vocab_check.py --run RUNS/asal-illum-s1 --nouns data/things_nouns.txt      # Colab, a few minutes
  Offline dry run (no downloads): python scripts/vocab_check.py --run DIR --nouns FILE --fm fake --device cpu

Input: <run>/snapshots/pop_<name>.npz (asal_illum.py run): the final frames as 224-px tiles, one set per snapshot
(unselected, 1344, 6464, 30464 simulations), first copies only (asal_illum.load_set). --nouns: a .txt (one noun per
line) or a .tsv / .csv with a "Word" column (THINGS' things_concepts.tsv); duplicates are dropped in order, so THINGS'
1,854 concepts become its distinct words (Sam reports 1,824). Nouns are embedded as written (--template "{}") unless
a template is given.

Measures (per embedder; unit vectors, cosine similarity S = images x nouns):
- Semantic Recall (Sam et al. 2026, Sec 4.1.1, with SigLIP2-B there): the mean over nouns of the best similarity to any
  world in the set. It grows with the set's size, so every set is scored on random subsets of the smallest set's size
  (--draws draws; mean and 2.5-97.5 percentiles).
- The dictionary (last snapshot): each noun's best world; each world's top nouns; how many distinct nouns are some
  world's top 1 (the vocabulary the set covers under that embedder).
- Agreement: a world whose CLIP top-5 and SigLIP2 top-5 share a noun. Chance level: the same count with the worlds'
  SigLIP2 lists shuffled across worlds (--draws shuffles), which keeps both models' liking for generic nouns.
Agreement between two embedders is not a check that a world looks like the noun; that needs a blind judge or Felix.
CLIP ViT-B/32 is the model the illumination search used for its novelty, so its scores are not independent of the
search; SigLIP2 is.

--render (12-14, Felix's colour question; ours): look the same worlds up drawn another way, from the stored tiles, to
see which nouns come from structure and which from our palette: gbr / brg swap the colours (exact: MaCE draws channel c
as colour c with one shared brightness scale), mass draws total mass in gray (see recolor). Default out <run>/vocab-<render>.

--upto N (12-15): only the snapshots up to N simulations, so the dictionary and agreement are those of snapshot N; used
to compare a short run with longer ones at the same budget. Default out <run>/vocab-upto<N>.

Writes <out> (default <run>/vocab): report.md, vocab.json, sheet_clip.png and sheet_siglip2.png (the 40 nouns with the
best match and their world, as Sam's Fig 2d), sheet_agreed.png (worlds both embedders name, with the shared noun).
From papers: Semantic Recall and THINGS (Earle et al. 2026). Ours: the set comparison, the agreement test, the sheets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import asal_illum as AI

CLIP_MODEL = AI.CLIP_MODEL                             # openai/clip-vit-base-patch32, the search's own
SIGLIP_MODEL = "google/siglip2-base-patch16-224"       # held out; Sam's paper used "SigLIP2-B"
TOPK = 5
RENDERS = ("orig", "gbr", "brg", "mass")


def recolor(tiles: np.ndarray, render: str) -> np.ndarray:
    """(N, H, W, 3) uint8 final-frame tiles -> the same worlds drawn another way (12-14, ours).
    MaCE draws channel c as colour c with one brightness scale shared by the channels (render.colorize via
    asal_illum.final_img, then a linear resize), so permuting the colour planes is an exact palette swap: gbr shows
    (G, B, R) as (R, G, B), brg (B, R, G). mass: total mass in gray with its own 99.5th-percentile scale, as final_img
    scales a frame; computed from the tiles as R + G + B, exact except where a channel was clipped (the top 0.5% of
    values) and for uint8 rounding."""
    t = np.asarray(tiles)
    if render == "orig":
        return t
    if render == "gbr":
        return np.ascontiguousarray(t[..., [1, 2, 0]])
    if render == "brg":
        return np.ascontiguousarray(t[..., [2, 0, 1]])
    if render == "mass":
        m = t.astype(np.float32).sum(-1)
        scale = np.maximum(np.percentile(m.reshape(len(m), -1), 99.5, axis=1), 1e-6)[:, None, None]
        g = (np.clip(m / scale, 0, 1) * 255).astype(np.uint8)
        return np.repeat(g[..., None], 3, -1)
    raise ValueError(f"unknown render {render!r}; choose from {RENDERS}")


# ---------- nouns and embedders ----------

def read_nouns(path: Path) -> list:
    if path.suffix.lower() in (".tsv", ".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
        col = next((c for c in rows[0] if c.strip().lower() == "word"), None) if rows else None
        if col is None:
            raise SystemExit(f"{path}: no 'Word' column")
        words = [r[col] for r in rows]
    else:
        words = path.read_text(encoding="utf-8").splitlines()
    seen, out = set(), []
    for w in (x.strip() for x in words):
        if w and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


class Fake:
    """No downloads: colour statistics through a fixed random projection; text from the noun's hash (tests, dry runs)."""

    def __init__(self, seed: int):
        self.seed = seed
        self.P = np.random.default_rng(seed).normal(size=(12, 32))

    def images(self, ims: list) -> np.ndarray:
        f = np.array([np.concatenate([a.reshape(-1, 3).mean(0) / 255, a.reshape(-1, 3).std(0) / 255,
                                      (a.reshape(-1, 3) > 128).mean(0), a[::8, ::8].reshape(-1, 3).max(0) / 255])
                      for a in (np.asarray(im, np.float32) for im in ims)])
        v = f @ self.P
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def texts(self, words: list) -> np.ndarray:
        v = np.array([np.random.default_rng(int(hashlib.sha1(f"{self.seed}:{w}".encode()).hexdigest()[:8], 16))
                      .normal(size=32) for w in words])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Clip:
    def __init__(self, device):
        from lenia.embed import ClipScorer
        self.s = ClipScorer(CLIP_MODEL, device=device)

    def images(self, ims: list) -> np.ndarray:
        return self.s.images(ims)

    def texts(self, words: list) -> np.ndarray:
        return np.stack([self.s.text(w) for w in words])


def _feat(out):
    """get_*_features returns a tensor in transformers 4 and a model output in 5."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out


class Siglip2:
    def __init__(self, device):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = AutoModel.from_pretrained(SIGLIP_MODEL).to(self.device).eval()
        self.proc = AutoProcessor.from_pretrained(SIGLIP_MODEL)

    def images(self, ims: list, batch: int = 64) -> np.ndarray:
        out = []
        for k in range(0, len(ims), batch):
            x = self.proc(images=[Image.fromarray(np.asarray(im, np.uint8)) for im in ims[k:k + batch]],
                          return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(_feat(self.m.get_image_features(**x)).float().cpu().numpy())
        v = np.concatenate(out)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def texts(self, words: list, batch: int = 256) -> np.ndarray:
        out = []
        for k in range(0, len(words), batch):        # SigLIP was trained on lower-case text padded to 64 tokens
            t = self.proc(text=[w.lower() for w in words[k:k + batch]], padding="max_length", max_length=64,
                          truncation=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(_feat(self.m.get_text_features(**t)).float().cpu().numpy())
        v = np.concatenate(out)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def embedders(fm: str, device) -> dict:
    if fm == "fake":
        return {"clip": Fake(0), "siglip2": Fake(1)}
    return {"clip": Clip(device), "siglip2": Siglip2(device)}


# ---------- measures ----------

def recall(S: np.ndarray) -> float:
    return float(S.max(0).mean())


def recall_matched(S: np.ndarray, m: int, rng, draws: int) -> dict:
    if len(S) <= m:
        r = recall(S)
        return {"mean": r, "lo": r, "hi": r, "n": len(S)}
    v = np.array([recall(S[rng.choice(len(S), m, replace=False)]) for _ in range(draws)])
    return {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": m}


def topk(S: np.ndarray, k: int = TOPK) -> np.ndarray:
    return np.argsort(-S, axis=1)[:, :k]


def shared(A: np.ndarray, B: np.ndarray) -> list:
    """Per world, the nouns in both top-k lists (A's order)."""
    return [[int(x) for x in a if x in set(b.tolist())] for a, b in zip(A, B)]


# ---------- sheets ----------

def sheet(tiles: list, labels: list, path: Path, cols: int = 8, px: int = 160) -> None:
    rows = max(1, -(-len(tiles) // cols))
    im = Image.new("RGB", (cols * px, rows * (px + 28)), "white")
    d = ImageDraw.Draw(im)
    for n, (t, lab) in enumerate(zip(tiles, labels)):
        x, y = (n % cols) * px, (n // cols) * (px + 28)
        im.paste(Image.fromarray(np.asarray(t, np.uint8)).resize((px, px), Image.BILINEAR), (x, y))
        for j, line in enumerate(lab.split("\n")[:2]):
            d.text((x + 3, y + px + 2 + 12 * j), line[:26], fill="black")
    im.save(path)


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="the ASAL illumination run (asal_illum.py run --out)")
    ap.add_argument("--nouns", required=True, help=".txt, or .tsv/.csv with a 'Word' column (THINGS)")
    ap.add_argument("--out", help="default <run>/vocab")
    ap.add_argument("--template", default="{}", help='e.g. "a photo of a {}"; default: the noun as written')
    ap.add_argument("--fm", default="real", choices=["real", "fake"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render", default="orig", choices=RENDERS, help="draw the worlds another way (see recolor)")
    ap.add_argument("--upto", type=int, default=None, help="only snapshots up to this many simulations")
    a = ap.parse_args()

    run = Path(a.run)
    out = Path(a.out) if a.out else run / ("vocab" + ("" if a.render == "orig" else f"-{a.render}")
                                           + ("" if a.upto is None else f"-upto{a.upto}"))
    out.mkdir(parents=True, exist_ok=True)
    nouns = read_nouns(Path(a.nouns))
    names = AI.snap_names(run)
    if a.upto is not None:
        names = [n for n in names if n == "unselected" or int(n) <= a.upto]
    if not names:
        raise SystemExit(f"{run}/snapshots has no pop_*.npz")
    sets = {n: AI.load_set(run, n) for n in names}
    for s in sets.values():
        s["tiles"] = recolor(s["tiles"], a.render)
    last = names[-1]
    m = min(len(s["ids"]) for s in sets.values())
    rng = np.random.default_rng(a.seed)
    E = embedders(a.fm, a.device)

    res = {"run": str(run), "nouns": len(nouns), "nouns_file": a.nouns, "template": a.template, "fm": a.fm,
           "render": a.render,
           "models": {"clip": CLIP_MODEL, "siglip2": SIGLIP_MODEL} if a.fm == "real" else "fake",
           "sets": {n: len(s["ids"]) for n, s in sets.items()}, "matched_size": m, "recall": {}, "dictionary": {}}
    S_last = {}
    for k, e in E.items():
        T = e.texts([a.template.format(w) for w in nouns])
        res["recall"][k] = {}
        for n, s in sets.items():
            S = e.images(list(s["tiles"])) @ T.T
            res["recall"][k][n] = recall_matched(S, m, rng, a.draws)
            if n == last:
                S_last[k] = S
        S = S_last[k]
        best_w = S.argmax(0)
        top1 = S.argmax(1)
        order = np.argsort(-S.max(0))
        res["dictionary"][k] = {
            "covered_nouns": int(len(set(top1.tolist()))),
            "top_nouns": [{"noun": nouns[j], "world": sets[last]["ids"][int(best_w[j])], "sim": round(float(S[best_w[j], j]), 4)}
                          for j in order[:40]],
            "worlds": {sets[last]["ids"][i]: [nouns[j] for j in topk(S)[i]] for i in range(len(S))}}
        sheet([sets[last]["tiles"][int(best_w[j])] for j in order[:40]],
              [f"{nouns[j]}\n{S[best_w[j], j]:.3f}" for j in order[:40]], out / f"sheet_{k}.png")

    A, B = topk(S_last["clip"]), topk(S_last["siglip2"])
    sh = shared(A, B)
    agreed = [i for i, x in enumerate(sh) if x]
    null = [sum(bool(x) for x in shared(A, B[rng.permutation(len(B))])) for _ in range(a.draws)]
    ids = sets[last]["ids"]
    res["agreement"] = {"set": last, "worlds": len(ids), "agreed": len(agreed),
                        "chance_mean": float(np.mean(null)), "chance_hi": float(np.percentile(null, 97.5)),
                        "p": float((1 + sum(x >= len(agreed) for x in null)) / (1 + len(null))),
                        "distinct_nouns": len({nouns[sh[i][0]] for i in agreed}),
                        "entries": [{"world": ids[i], "nouns": [nouns[j] for j in sh[i]]} for i in agreed]}
    sheet([sets[last]["tiles"][i] for i in agreed[:64]], [", ".join(nouns[j] for j in sh[i]) for i in agreed[:64]],
          out / "sheet_agreed.png")
    (out / "vocab.json").write_text(json.dumps(res, indent=1))
    report(out, res)
    print((out / "report.md").read_text())


def report(out: Path, r: dict) -> None:
    ag = r["agreement"]
    L = [f"# Vocabulary check: {Path(r['run']).name}\n",
         f"{r['nouns']} nouns ({Path(r['nouns_file']).name}, template `{r['template']}`); embedders: "
         f"{r['models'] if isinstance(r['models'], str) else ', '.join(r['models'].values())}.",
         f"Sets (worlds): {', '.join(f'{n} ({c})' for n, c in r['sets'].items())}; recall on random subsets of "
         f"{r['matched_size']}.\n",
         "## Semantic Recall (mean over nouns of the best similarity to any world; higher = more nouns have a close world)\n",
         "| set | " + " | ".join(r["recall"]) + " |", "|---|" + "---|" * len(r["recall"])]
    for n in r["sets"]:
        L.append(f"| {n} | " + " | ".join(f"{v[n]['mean']:.4f} ({v[n]['lo']:.4f}-{v[n]['hi']:.4f})"
                                         for v in r["recall"].values()) + " |")
    L += ["", f"## Dictionary of the last set ({ag['set']}, {ag['worlds']} worlds)\n"]
    for k, d in r["dictionary"].items():
        L.append(f"- **{k}:** {d['covered_nouns']} distinct nouns are some world's top 1. Best matches: "
                 + ", ".join(f"{t['noun']} {t['sim']:.3f}" for t in d["top_nouns"][:12]) + ". Sheet: `sheet_" + k + ".png`.")
    L += ["", "## Do the two embedders name the same thing?\n",
          f"- {ag['agreed']} of {ag['worlds']} worlds share a noun between CLIP's and SigLIP2's top {TOPK} "
          f"({ag['distinct_nouns']} distinct nouns). Shuffled pairing: {ag['chance_mean']:.1f} on average "
          f"(97.5th percentile {ag['chance_hi']:.0f}); p = {ag['p']:.3f}.",
          "- Agreed worlds: " + "; ".join(f"{e['world']} ({', '.join(e['nouns'])})" for e in ag["entries"][:30])
          + (" ..." if len(ag["entries"]) > 30 else "") + ". Sheet: `sheet_agreed.png`.",
          "", "Caveats: agreement between two embedders is not a check that a world looks like the noun (that needs a "
          "blind judge or Felix). CLIP ViT-B/32 drove the illumination's novelty, so its scores are not independent "
          "of the search; SigLIP2 is held out. Absolute recall is not comparable with Sam's (other images, SigLIP2 "
          "variant unknown); compare sets within this table."]
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
