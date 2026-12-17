"""Map viewer (12-17): the worlds of several runs (ASAL illumination, word map) in one browser page with three views.
No simulation, no API calls; numpy and Pillow, plus umap-learn or scikit-learn for the layout if installed.

In three sentences: every world in each run's snapshot gets a place on one 2D map of CLIP space shared by all runs, fitted
on an equal-size sample from each run (--sample, 256) so a large archive does not dominate it. Three views: Explore
(every world as a thumbnail, search by word, click for lineage, top nouns, Jev's pick and word cells), Atlas (ASAL's
figure 6 per run, side by side: the map cut into a grid, each tile showing the run's sampled world nearest its centre,
empty where the run has nothing) and Dictionary (Sam's Semantic Recall figure across runs: per word, each run's world
CLIP finds most like it, marked where Jev verified that word).

  python scripts/map_view.py                       # every asal-illum-* and word-map-* run in $LENIA_RUNS, then opens
  python scripts/map_view.py --runs asal-illum-s1:6464 word-map-s1:6464 asal-illum-i5 word-map-i5
  Set LENIA_RUNS once (the run folders' parent, e.g. in ~/.zshrc). A run is a folder there or a path, and can name its
  snapshot after a colon (default: its last numeric snapshot). --out defaults to $LENIA_RUNS/map-view; --no-open skips
  opening the page. The page stays there: rebuild only when runs change.

Per run it reads snapshots/pop_<snap>.npz (tiles, CLIP embeddings Z, ids), members.jsonl (seed lineage), and where
present snapshots/cells_<snap>.json (a word map's cells), the vocab_check output for that snapshot (vocab/ or
vocab-upto<snap>/) and the word_verify output (wordcheck/ or wordcheck-upto<snap>/); missing pieces show as missing.
- Layout (--layout auto): UMAP of the unit CLIP embeddings if umap-learn is installed (as ASAL's atlas and Sam's coverage
  maps), else t-SNE (scikit-learn), else PCA. Fitted on the sample; other worlds are placed with UMAP's transform, or at
  the mean position of their 5 nearest sampled worlds by CLIP cosine (t-SNE and PCA have no transform). A check on five
  runs (12-17): t-SNE keeps 38% of each world's 10 nearest CLIP neighbours among its 10 nearest on the map, PCA 5%.
- The equal sample of a run is Jev's (word_verify build --sample) where Jev checked only a sample, else random.
- Run labels: kind, start (the init_seed drawing the 52 non-founder seeds; the first runs used 4) and simulations, from
  the run's state.json; the folder name shows in the detail panel.
- Atlas: --grid tiles a side to start with (16; the page can change it and the panel size); a tile shows the sampled world nearest its centre, as ASAL's Fig. 6 ("grid sampled
  and the nearest simulation within that tile is shown"); runs are compared on equal-size samples.
- Dictionary: words = every noun Jev verified in any run; CLIP text embeddings from a word map's text_clip.npz (--text,
  default the first run that has one). For each word and run: the sampled world and the whole run's world with the
  highest CLIP cosine to the word, and whether Jev's pick on that world was the word.
- Words (12-17): the map is the nouns themselves, laid out by their CLIP text embeddings (the same layout method, fitted
  on the words; CLIP keeps text and images apart, the "modality gap", so one joint projection would just split them),
  coloured by THINGS' top-down category (manual selection; --things, default a things_concepts.tsv in the runs). At a
  word sits the chosen run's world with the highest CLIP zero-shot probability for it (softmax at CLIP's scale 100 over
  all the nouns, original palette only, so the same for every run), shown beside the word with a line to it where it
  passes the page's threshold, centred on the word, skipped where it would overlap a stronger one. Hovering or pinning a
  word shades every word by its CLIP cosine to that word's world (rank within the world: bright = closest), so distance
  between a world and all the words shows as colour, not position. "Colour words by: own world's top choice" shades
  every word by how near its world's top choice word is to it in CLIP text space: rank of the top choice among the
  word's nearest words, 0 when the world's top choice is the word itself (bright). In Explore, searching a noun shades the worlds the
  same way by closeness to it. Why not one joint map: CLIP's modality gap (Liang et al. 2022) puts images and text in
  separate regions; on our worlds (12-17) a joint t-SNE gives two islands with no word among any world's 10 nearest map
  neighbours, raw, centred or standardized. Leader lines and placing worlds at the mean of their top words were tried
  and dropped.
Writes <out>/index.html, <out>/data.js and one thumbnail sheet per run (<out>/sheet_<k>.jpg).
From papers: the atlas (Kumar et al. 2024, Fig. 6), the recall grid and uniform samples (Earle et al. 2026). Ours: the
viewer.
"""
from __future__ import annotations

import argparse
import json
import os
import webbrowser
from pathlib import Path

import numpy as np
from PIL import Image

COLOURS = ["#2b6cb0", "#c05621", "#2f855a", "#9b2c2c", "#6b46c1", "#b7791f", "#2c7a7b", "#97266d"]
COLS = 32


def snap_of(run: Path, snap: str | None) -> str:
    if snap:
        return snap
    nums = sorted(int(p.stem[4:]) for p in (run / "snapshots").glob("pop_*.npz") if p.stem[4:].isdigit())
    if not nums:
        raise SystemExit(f"{run}/snapshots has no pop_<n>.npz")
    return str(nums[-1])


def find_json(run: Path, snap: str, names: list, inner: str, key) -> dict | None:
    for n in names:
        f = run / n / inner
        if f.exists():
            d = json.loads(f.read_text())
            if str(key(d)) == snap:
                return d
    return None


def runs_dir() -> Path | None:
    v = os.environ.get("LENIA_RUNS")
    return Path(v).expanduser() if v else None


def resolve(path: str) -> Path:
    """A path as given, else a folder of that name under $LENIA_RUNS."""
    p = Path(path).expanduser()
    if p.exists() or runs_dir() is None:
        return p
    return runs_dir() / path


def discover() -> list:
    """Every asal-illum-* and word-map-* folder in $LENIA_RUNS with a numeric snapshot, illumination runs first."""
    R = runs_dir()
    if R is None:
        raise SystemExit("give --runs, or set LENIA_RUNS to the folder that holds the run folders")
    found = [p for pat in ("asal-illum-*", "word-map-*") for p in sorted(R.glob(pat))
             if any(q.stem[4:].isdigit() for q in (p / "snapshots").glob("pop_*.npz"))]
    if not found:
        raise SystemExit(f"no asal-illum-* or word-map-* runs with snapshots in {R}")
    return [str(p) for p in found]


def load_run(spec: str, k: int) -> dict:
    path, _, snap = spec.partition(":")
    run = resolve(path)
    snap = snap_of(run, snap or None)
    d = np.load(run / "snapshots" / f"pop_{snap}.npz")
    ids = [str(x) for x in d["ids"]]
    first = sorted({i: n for n, i in reversed(list(enumerate(ids)))}.values())      # seed copies in early snapshots
    ids, Z, T = [ids[n] for n in first], d["Z"][first].astype(np.float32), d["tiles"][first]
    roots = {}
    if (run / "members.jsonl").exists():
        for line in open(run / "members.jsonl"):
            x = json.loads(line)
            roots[x["id"]] = x.get("root")
    cells = {}
    cf = run / "snapshots" / f"cells_{snap}.json"
    if cf.exists():
        for w, c in json.loads(cf.read_text()).items():
            cells.setdefault(c["world"], []).append([w, round(c["score"], 3)])
        for v in cells.values():
            v.sort(key=lambda t: -t[1])
    vocab = find_json(run, snap, ["vocab", f"vocab-upto{snap}"], "vocab.json", lambda j: j["agreement"]["set"])
    jev, wc = {}, None
    for n in ("wordcheck", f"wordcheck-upto{snap}"):
        q = run / n / "questions.json"
        if q.exists() and json.loads(q.read_text()).get("set") == snap and (run / n / "results.json").exists():
            wc = run / n
            break
    if wc:
        meta = json.loads((wc / "questions.json").read_text())
        A = {a["id"]: a for a in json.loads((wc / "results.json").read_text())["answers"]}
        for q in meta["questions"]:
            if q["kind"] == "real" and A.get(q["id"], {}).get("probs"):
                p = A[q["id"]]["probs"]
                t = max(p, key=p.get)
                jev[q["world"]] = {"pick": t, "p": round(p[t], 2), "verified": t in set(q["claims"].values())}
    kind = "word map" if cells else "illumination"
    st = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else {}
    start = (st.get("settings") or {}).get("init_seed")
    extra = " · lineage parents" if (st.get("args") or {}).get("parents") == "lineage" else ""
    name = f"{kind}{extra} · start {start} · {int(snap):,} sims" if start is not None else f"{run.name} @ {int(snap):,}"
    return {"k": k, "dir": run, "folder": run.name, "name": name, "kind": kind,
            "ids": ids, "Z": Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9), "T": T, "roots": roots,
            "cells": cells, "vocab": vocab["dictionary"] if vocab else None, "jev": jev, "has_jev": bool(wc)}


def pick_layout(how: str) -> str:
    if how != "auto":
        return how
    for mod, name in (("umap", "umap"), ("sklearn", "tsne")):
        try:
            __import__(mod)
            return name
        except ImportError:
            pass
    print("neither umap-learn nor scikit-learn is installed: PCA layout, which keeps neighbours poorly "
          "(`uv pip install umap-learn`)")
    return "pca"


def layout(Z: np.ndarray, fit: np.ndarray, how: str) -> np.ndarray:
    """Z (n, d) unit rows; fit: boolean mask of the rows the projection is fitted on -> (n, 2) in [0, 1]."""
    F = Z[fit]
    P = np.zeros((len(Z), 2))
    if how == "umap":
        import umap
        m = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit(F)
        P[fit] = m.embedding_
        if (~fit).any():
            P[~fit] = m.transform(Z[~fit])
    else:
        if how == "tsne":
            from sklearn.manifold import TSNE
            Pf = TSNE(n_components=2, init="pca", perplexity=min(30, max(5, len(F) // 50)), random_state=0).fit_transform(F)
        else:
            mu = F.mean(0)
            Pf = (F - mu) @ np.linalg.svd(F - mu, full_matrices=False)[2][:2].T
        P[fit] = Pf
        rest = np.nonzero(~fit)[0]
        for s in range(0, len(rest), 2048):                # out-of-sample: mean of the 5 nearest fitted worlds
            idx = rest[s:s + 2048]
            nn = np.argsort(-(Z[idx] @ F.T), axis=1)[:, :5]
            P[idx] = Pf[nn].mean(1)
    P = P - P[fit].min(0)
    P = P / max(float(P[fit].max()), 1e-9)
    return np.clip(P, 0, 1)


def sheet(T: np.ndarray, px: int, path: Path) -> None:
    rows = -(-len(T) // COLS)
    im = Image.new("RGB", (COLS * px, max(1, rows) * px), "black")
    for n, t in enumerate(T):
        im.paste(Image.fromarray(np.asarray(t, np.uint8)).resize((px, px), Image.BILINEAR), ((n % COLS) * px, (n // COLS) * px))
    im.save(path, quality=82)


def dictionary(runs: list, text: Path | None, offs: list, samp: list) -> dict | None:
    if text is None:
        cands = [r["dir"] / "text_clip.npz" for r in runs if (r["dir"] / "text_clip.npz").exists()]
        text = cands[0] if cands else None
    if text is None or not Path(text).exists():
        print("no text_clip.npz (a word map's CLIP text embeddings): the Dictionary view is left out")
        return None
    d = np.load(text)
    vocab = [str(w) for w in d["words"]]
    Tt = d["T"].astype(np.float32)
    Tt /= np.linalg.norm(Tt, axis=1, keepdims=True)
    ver = {}
    for r in runs:
        for x in r["jev"].values():
            if x["verified"]:
                ver.setdefault(x["pick"], set()).add(r["k"])
    words = sorted((w for w in ver if w in vocab), key=lambda w: (-len(ver[w]), w))
    if not words:
        return None
    E = Tt[[vocab.index(w) for w in words]]
    best = {}
    for r, off, s in zip(runs, offs, samp):
        S = r["Z"] @ E.T                                    # (worlds, words)
        Ss = np.where(s[:, None], S, -9)
        bf, bs = S.argmax(0), Ss.argmax(0)
        best[r["k"]] = [[int(off + bs[j]), round(float(S[bs[j], j]), 3), int(off + bf[j]), round(float(S[bf[j], j]), 3)]
                        for j in range(len(words))]
    return {"words": words, "nruns": [len(ver[w]) for w in words], "best": best}


def categories(things: Path | None, words: list) -> tuple[list, list]:
    """-> (category names, category index per word): THINGS' top-down category (manual selection), first label,
    the 12 commonest kept, the rest "other"."""
    import csv
    lab = {}
    if things and Path(things).exists():
        for r in csv.DictReader(open(things, newline="", encoding="utf-8"), delimiter="\t"):
            c = (r.get("Top-down Category (manual selection)") or "").split(",")[0].strip().lower()
            lab.setdefault(r["Word"].strip().lower(), c)
    raw = [lab.get(w.lower(), "") for w in words]
    from collections import Counter
    keep = [c for c, _ in Counter(c for c in raw if c).most_common(12)]
    cats = keep + ["other"]
    return cats, [keep.index(c) if c in keep else len(keep) for c in raw]


def words_view(runs: list, text: Path | None, things: Path | None, offs: list, samp: list, how: str) -> dict | None:
    if text is None:
        cands = [r["dir"] / "text_clip.npz" for r in runs if (r["dir"] / "text_clip.npz").exists()]
        text = cands[0] if cands else None
    if text is None or not Path(text).exists():
        return None
    if things is None:
        cands = [r["dir"] / "things_concepts.tsv" for r in runs if (r["dir"] / "things_concepts.tsv").exists()]
        if not cands and runs_dir():
            cands = sorted(runs_dir().glob("*/things_concepts.tsv"))
        things = cands[0] if cands else None
    d = np.load(text)
    words = [str(w) for w in d["words"]]
    T = d["T"].astype(np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    XY = layout(T, np.ones(len(T), bool), how)
    cats, ci = categories(things, words)
    best = {}
    TT = T @ T.T                                          # word-to-word CLIP text cosine
    for r, off, sm in zip(runs, offs, samp):
        L = 100.0 * (r["Z"] @ T.T)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)                       # (worlds, words): CLIP zero-shot probability
        Ps = np.where(sm[:, None], P, -1)
        bs, bf = Ps.argmax(0), P.argmax(0)
        top = P.argmax(1)                                  # each world's top choice word
        nb = lambda j, k: int((TT[j] > TT[j, k]).sum()) - 1 if k != j else 0    # k's rank among j's nearest words
        best[r["k"]] = [[int(off + bs[j]), round(float(P[bs[j], j]), 4), int(off + bf[j]), round(float(P[bf[j], j]), 4),
                         int(top[bs[j]]), nb(j, int(top[bs[j]])), int(top[bf[j]]), nb(j, int(top[bf[j]]))]
                        for j in range(len(words))]
    import base64
    q8 = lambda M: base64.b64encode(np.clip(np.round(M / np.abs(M).max() * 127), -127, 127).astype(np.int8).tobytes()).decode()
    Zall = np.concatenate([r["Z"] for r in runs]).astype(np.float32)
    Zall /= np.linalg.norm(Zall, axis=1, keepdims=True)
    emb = {"dim": int(T.shape[1]), "T": q8(T), "Z": q8(Zall)}        # int8; only the order of cosines is used
    return {"emb": emb, "words": [{"w": w, "x": round(float(XY[j, 0]), 4), "y": round(float(XY[j, 1]), 4), "c": ci[j]}
                      for j, w in enumerate(words)], "cats": cats, "best": best,
            "things": Path(things).name if things else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=None, help="run folders (paths or names in $LENIA_RUNS), optionally "
                    "NAME:SNAPSHOT; default every asal-illum-* and word-map-* run in $LENIA_RUNS")
    ap.add_argument("--out", default=None, help="default $LENIA_RUNS/map-view")
    ap.add_argument("--no-open", action="store_true", help="don't open the page when done")
    ap.add_argument("--px", type=int, default=128, help="thumbnail size in the sheets")
    ap.add_argument("--layout", default="auto", choices=["auto", "umap", "tsne", "pca"])
    ap.add_argument("--sample", type=int, default=256, help="worlds per run the map is fitted on and the views compare")
    ap.add_argument("--grid", type=int, default=16, help="atlas tiles a side")
    ap.add_argument("--text", default=None, help="text_clip.npz with the nouns' CLIP embeddings (default: from a word map)")
    ap.add_argument("--things", default=None, help="things_concepts.tsv for word categories (default: found in the runs)")
    a = ap.parse_args()
    if a.out is None and runs_dir() is None:
        raise SystemExit("give --out, or set LENIA_RUNS")
    out = Path(a.out).expanduser() if a.out else runs_dir() / "map-view"
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(s, k) for k, s in enumerate(a.runs or discover())]
    how = pick_layout(a.layout)
    samp, offs, off = [], [], 0
    for r in runs:
        m = np.zeros(len(r["ids"]), bool)
        asked = [n for n, w in enumerate(r["ids"]) if w in r["jev"]]
        if a.sample <= len(asked) < len(m):                # Jev checked a sample: use it, so verdicts show
            m[np.random.default_rng(r["k"]).choice(asked, a.sample, replace=False)] = True
        else:
            m[np.random.default_rng(r["k"]).choice(len(m), min(a.sample, len(m)), replace=False)] = True
        samp.append(m)
        offs.append(off)
        off += len(m)
    P = layout(np.concatenate([r["Z"] for r in runs]), np.concatenate(samp), how)
    worlds = []
    for r, off, s in zip(runs, offs, samp):
        sheet(r["T"], a.px, out / f"sheet_{r['k']}.jpg")
        V = r["vocab"]
        for n, w in enumerate(r["ids"]):
            worlds.append({"r": r["k"], "id": w, "i": n, "x": round(float(P[off + n, 0]), 4), "y": round(float(P[off + n, 1]), 4),
                           "s": int(s[n]), "root": r["roots"].get(w), "clip": V["clip"]["worlds"].get(w) if V else None,
                           "sig": V["siglip2"]["worlds"].get(w) if V else None, "jev": r["jev"].get(w),
                           "cells": r["cells"].get(w, [])[:12], "ncells": len(r["cells"].get(w, []))})
    D = dictionary(runs, Path(a.text) if a.text else None, offs, samp)
    WV = words_view(runs, Path(a.text) if a.text else None, Path(a.things) if a.things else None, offs, samp, how)
    meta = [{"k": r["k"], "name": r["name"], "folder": r["folder"], "kind": r["kind"], "n": len(r["ids"]), "ns": int(s.sum()),
             "colour": COLOURS[r["k"] % len(COLOURS)], "has_vocab": r["vocab"] is not None, "has_jev": r["has_jev"]}
            for r, s in zip(runs, samp)]
    (out / "data.js").write_text(
        "const RUNS=" + json.dumps(meta) + ";\nconst W=" + json.dumps(worlds, separators=(",", ":")) + ";\nconst DICT="
        + json.dumps(D, separators=(",", ":")) + ";\nconst WV=" + json.dumps(WV, separators=(",", ":")) + f";\nconst PX={a.px}, COLS={COLS}, GRID={a.grid}, LAYOUT={json.dumps(how)};\n")
    (out / "index.html").write_text(PAGE)
    print(f"{len(worlds)} worlds from {len(runs)} runs, layout {how} fitted on {int(np.concatenate(samp).sum())} sampled "
          f"worlds; dictionary: {len(D['words']) if D else 0} words -> {out / 'index.html'}")
    for m in meta:
        print(f"  {m['name']} ({m['kind']}): {m['n']} worlds ({m['ns']} sampled); vocab "
              f"{'yes' if m['has_vocab'] else 'missing'}, Jev {'yes' if m['has_jev'] else 'missing'}")
    if not a.no_open:
        webbrowser.open((out / "index.html").resolve().as_uri())


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Word library: map of worlds</title>
<meta name="claude:search" content="An explorer for artificial-life worlds from several search runs, laid out on one shared map by their image embeddings. Explore pans and zooms over thumbnails by run with word search and a detail panel; Atlas shows one tiled grid per run side by side; Dictionary lists each run's best-matching world per word. Dark canvas with a side panel, like an embedding projector.">
<style>
:root{--bg:#0f1115;--panel:#181b21;--ink:#e6e6e6;--mute:#9aa0a6;--line:#2a2e36}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink);display:flex;height:100vh;overflow:hidden}
#side{width:340px;min-width:340px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column}
#side>div{padding:10px 14px;border-bottom:1px solid var(--line)}
h1{font-size:15px;margin:0 0 4px} .mute{color:var(--mute);font-size:12px}
.tabs{display:flex;gap:5px} .tabs button{flex:1;padding:7px 0;border:1px solid var(--line);border-radius:6px;background:#0f1115;color:var(--ink);font:inherit;cursor:pointer}
.tabs button.on{background:#2b6cb0;border-color:#2b6cb0}
label.run{display:flex;align-items:center;gap:6px;font-size:13px;margin:3px 0;cursor:pointer}
.sw{width:11px;height:11px;border-radius:2px;display:inline-block;flex:none}
input[type=text]{width:100%;padding:6px 8px;background:#0f1115;color:var(--ink);border:1px solid var(--line);border-radius:5px;font:inherit}
#detail{width:320px;min-width:320px;background:var(--panel);border-left:1px solid var(--line);overflow:auto;padding:12px 14px}
#side{overflow:auto} details summary{cursor:pointer;color:var(--mute);font-size:12px;margin-top:6px}
.cats{display:grid;grid-template-columns:1fr 1fr;gap:3px 10px;margin-top:4px}
.cats div{font-size:11px;color:var(--mute)} .cats i{display:block;height:4px;background:#262a33;border-radius:2px;margin-top:1px} .cats i b{display:block;height:4px;border-radius:2px}
.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:9px;margin:1px;background:#262a33}
.ok{background:#22543d} .no{background:#63171b}
#hits div{font-size:12px;margin:2px 0;cursor:pointer} #hits div:hover{text-decoration:underline}
#main{flex:1;position:relative;min-width:0}
canvas#c,canvas#cw{position:absolute;inset:0;width:100%;height:100%;cursor:grab}
#help{position:absolute;right:10px;bottom:8px;font-size:11px;color:var(--mute);background:#0f1115cc;padding:4px 8px;border-radius:5px}
#pane{position:absolute;inset:0;overflow:auto;padding:16px;display:none}
.atl{display:grid;grid-template-columns:repeat(auto-fill,var(--az,320px));gap:16px}      /* exact size; the pane scrolls past its width */
select{background:#0f1115;color:var(--ink);border:1px solid var(--line);border-radius:5px;font:inherit;padding:2px 4px}
.atl h3{font-size:13px;margin:0 0 6px;display:flex;align-items:center;gap:6px}
.atl canvas{width:100%;aspect-ratio:1;background:#080a0d;border-radius:6px;cursor:pointer;display:block}
table{border-collapse:collapse} th,td{padding:4px 6px;border-bottom:1px solid var(--line);vertical-align:middle}
th{position:sticky;top:-16px;background:var(--bg);text-align:left;font-weight:600;font-size:12px}
td.w{font-weight:600;white-space:nowrap}
.cell{display:flex;align-items:center;gap:6px;cursor:pointer} .cell .t{width:64px;height:64px;border-radius:4px;flex:none}
.cell small{color:var(--mute);font-size:11px;line-height:1.3}
</style></head><body>
<div id="side">
 <div><h1>Map of worlds</h1><div class="mute" id="sub"></div></div>
 <div class="tabs"><button data-v="explore" class="on">Explore</button><button data-v="atlas">Atlas</button><button data-v="dict">Dictionary</button><button data-v="words">Words</button></div>
 <div id="runs"></div>
 <div><input id="q" type="text" placeholder="Search a word (e.g. octopus, ring, egg)">
  <label class="run" style="margin-top:6px"><input type="checkbox" id="ver">only worlds Jev verified</label>
  <label class="run" id="fullbox" style="display:none"><input type="checkbox" id="full">whole runs, not equal samples</label>
  <div id="wordsbox" style="display:none;margin-top:6px"><div class="mute">run</div><div id="wr"></div>
   <label class="run">colour words by <select id="wc"><option value="cat">category</option><option value="own">own world's top choice</option></select></label>
   <label class="run">show worlds above p <input type="range" id="wt" min="0" max="100" value="40" style="flex:1"><span id="wtv" class="mute"></span></label>
   <div id="wstats" class="mute"></div></div>
  <div id="atlasbox" style="display:none;margin-top:6px"><label class="run">size <input type="range" id="az" min="200" max="2400" step="20" value="320" style="flex:1"><span id="azv" class="mute"></span></label>
   <label class="run">grid <select id="ag"><option>8</option><option>12</option><option selected>16</option><option>24</option><option>32</option></select> tiles a side</label></div>
  <div id="hits"></div><details id="about"><summary>About this view</summary><div class="mute" id="note"></div></details></div>
</div>
<div id="main"><canvas id="c"></canvas><canvas id="cw" style="display:none"></canvas><div id="help">drag: pan · scroll: zoom · click: pin · Esc: unpin</div><div id="pane"></div></div>
<div id="detail"><div id="info"><div class="mute">Hover or click a world.</div></div></div>
<script src="data.js"></script>
<script>
{
const cv=document.getElementById('c'), ctx=cv.getContext('2d'), pane=document.getElementById('pane');
const sheets=RUNS.map(r=>{const im=new Image(); im.src=`sheet_${r.k}.jpg`; im.onload=()=>{draw(); if(view==='atlas')atlas()}; return im});
const on=RUNS.map(()=>true);
{const g=document.getElementById('ag'); if(![...g.options].some(o=>+o.value===GRID))g.add(new Option(GRID)); g.value=String(GRID)}
let view='explore', cam={s:1,x:0,y:0}, hover=null, pinned=null, q='', onlyVer=false, matches=null, full=false;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.getElementById('sub').textContent=`${W.length.toLocaleString()} worlds, ${RUNS.length} runs · map: ${LAYOUT} of CLIP, fitted on equal samples`;
document.getElementById('runs').innerHTML=RUNS.map(r=>`<label class="run"><input type="checkbox" checked data-k="${r.k}"><span class="sw" style="background:${r.colour}"></span>${esc(r.name)} <span class="mute">${r.n}</span></label>`).join('');
document.querySelectorAll('[data-k]').forEach(b=>b.onchange=()=>{on[+b.dataset.k]=b.checked;refresh()});
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{view=b.dataset.v;document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x===b));refresh()});
const crop=(p,D)=>`background:url(sheet_${p.r}.jpg) ${-(p.i%COLS)*D}px ${-Math.floor(p.i/COLS)*D}px/${COLS*D}px auto no-repeat`;
function refresh(){ const ex=view==='explore', wd=view==='words'; cv.style.display=ex?'block':'none'; cw.style.display=wd?'block':'none';
 document.getElementById('help').style.display=ex||wd?'block':'none';
 pane.style.display=ex||wd?'none':'block'; document.getElementById('fullbox').style.display=view==='dict'||wd?'flex':'none';
 document.getElementById('wordsbox').style.display=wd?'block':'none'; document.getElementById('runs').style.display=wd?'none':'block';
 document.getElementById('atlasbox').style.display=view==='atlas'?'block':'none';
 document.getElementById('note').textContent=view==='atlas'?`Each tile shows the run's sampled world nearest its centre (ASAL's atlas); empty tiles: the run has nothing there. ${RUNS[0].ns} worlds per run (equal samples). Hover a tile to see it; drag the size slider to enlarge.`:
  view==='dict'?'Per word, each run\'s world most like it by CLIP; green: Jev verified that word on that world. Words: every noun Jev verified in some run.':
  wd?'The nouns laid out by CLIP text embedding, coloured by THINGS category. On a word: the run\'s world with the highest CLIP probability for it (among all nouns), where it passes the threshold and does not overlap a stronger one (zoom in for more); green outline: Jev verified that word on it. Hover or click a word: every word is shaded by CLIP closeness to that world (bright = closest; CLIP keeps images and words apart, so distance shows as colour, not position).':'';
 search(); if(view==='atlas')atlas(); if(view==='dict')dict(); if(wd){wsize()} }
function size(){cv.width=cv.clientWidth*devicePixelRatio;cv.height=cv.clientHeight*devicePixelRatio;draw()}
function base(){const m=40*devicePixelRatio; return {m,w:cv.width-2*m,h:cv.height-2*m}}
function pos(p){const b=base(); return [(b.m+p.x*b.w)*cam.s+cam.x,(b.m+(1-p.y)*b.h)*cam.s+cam.y]}
function visible(p){return on[p.r]&&(!onlyVer||(p.jev&&p.jev.verified))}
function tile(){return Math.max(10,Math.min(160,22*Math.sqrt(cam.s)))*devicePixelRatio}
let qpct=null;          // Explore: closeness of every world to a searched noun (rank, 1 = closest)
function draw(){ if(view!=='explore')return;
 ctx.fillStyle='#0f1115';ctx.fillRect(0,0,cv.width,cv.height); const t=tile();
 const order=qpct?W.map((p,k)=>k).sort((a,b)=>qpct[a]-qpct[b]):W.map((p,k)=>k);      // closest drawn last, on top
 for(const k of order){ const p=W[k]; if(!visible(p))continue; const [x,y]=pos(p); if(x<-t||y<-t||x>cv.width+t||y>cv.height+t)continue;
  const dim=!qpct&&matches&&!matches.has(p); ctx.globalAlpha=qpct?0.06+0.94*qpct[k]**4:(dim?0.12:1); const im=sheets[p.r];
  if(im.complete) ctx.drawImage(im,(p.i%COLS)*PX,Math.floor(p.i/COLS)*PX,PX,PX,x-t/2,y-t/2,t,t);
  ctx.strokeStyle=qpct?vir(qpct[k]**4):RUNS[p.r].colour; ctx.lineWidth=(matches&&matches.has(p)?3:1.5)*devicePixelRatio; ctx.strokeRect(x-t/2,y-t/2,t,t);}
 ctx.globalAlpha=1;
 for(const p of [hover,pinned]) if(p&&visible(p)){const [x,y]=pos(p);ctx.strokeStyle='#fff';ctx.lineWidth=3*devicePixelRatio;ctx.strokeRect(x-t/2-3,y-t/2-3,t+6,t+6)}}
function pick(ev){const r=cv.getBoundingClientRect(), mx=(ev.clientX-r.left)*devicePixelRatio, my=(ev.clientY-r.top)*devicePixelRatio, t=tile();
 let best=null,bd=1e18; for(const p of W){if(!visible(p)||(matches&&!matches.has(p)))continue; const [x,y]=pos(p); const d=(x-mx)**2+(y-my)**2; if(d<bd){bd=d;best=p}}
 return bd<(t*0.8)**2?best:null}
const words=a=>a?a.map(w=>`<span class="tag">${esc(w)}</span>`).join(''):'<span class="mute">not looked up</span>';
function show(p){ if(!p)return; const r=RUNS[p.r];
 const j=p.jev?`<span class="tag ${p.jev.verified?'ok':'no'}">${esc(p.jev.pick)} (${p.jev.p})${p.jev.verified?' verified':''}</span>`:`<span class="mute">${r.has_jev?'not asked':'no Jev check for this run'}</span>`;
 const cells=r.kind==='word map'?`<div style="margin-top:6px"><b>Word cells held:</b> ${p.ncells||0}<br>${p.cells.map(([w,s])=>`<span class="tag">${esc(w)} ${s}</span>`).join('')}${p.ncells>p.cells.length?' …':''}</div>`:'';
 document.getElementById('info').innerHTML=`<div style="display:flex;align-items:center;gap:6px"><span class="sw" style="background:${r.colour}"></span><b>${esc(r.name)}</b></div>
  <div class="mute">folder ${esc(r.folder)} · world ${esc(p.id)} · seed lineage ${p.root??'?'}${p.s?' · in the equal sample':''}</div><div style="width:310px;height:310px;margin:6px 0;border-radius:6px;${crop(p,310)}"></div>
  <div><b>CLIP top 5:</b><br>${words(p.clip)}</div><div style="margin-top:4px"><b>SigLIP2 top 5:</b><br>${words(p.sig)}</div>
  <div style="margin-top:4px"><b>Jev's pick:</b> ${j}</div>${cells}`;}
function search(){ q=document.getElementById('q').value.trim().toLowerCase(); onlyVer=document.getElementById('ver').checked; full=document.getElementById('full').checked;
 const H=document.getElementById('hits');
 if(view==='words'){H.innerHTML='';matches=null;wdraw();return}
 if(view==='dict'){H.innerHTML='';matches=null;dict();return}
 const wj=EMB&&q?WV.words.findIndex(o=>o.w.toLowerCase()===q):-1;
 qpct=wj>=0?ranks(sims(EMB.T,wj,EMB.Z,W.length)):null;
 if(!q){matches=null;H.innerHTML='';draw();if(view==='atlas')atlas();return}
 const has=p=>(p.clip||[]).some(w=>w.toLowerCase()===q)||(p.sig||[]).some(w=>w.toLowerCase()===q)||p.cells.some(([w])=>w.toLowerCase()===q)||(p.jev&&p.jev.pick.toLowerCase()===q);
 matches=new Set(W.filter(p=>visible(p)&&has(p)));
 H.innerHTML=RUNS.filter(r=>on[r.k]).map(r=>{const ms=[...matches].filter(p=>p.r===r.k);
  const cell=ms.find(p=>p.cells.some(([w])=>w.toLowerCase()===q)); const best=cell||ms.find(p=>p.clip&&p.clip[0].toLowerCase()===q)||ms[0];
  const sc=cell?` · cell score ${cell.cells.find(([w])=>w.toLowerCase()===q)[1]}`:'';
  return `<div data-w="${best?W.indexOf(best):-1}"><span class="sw" style="background:${r.colour}"></span> ${esc(r.name)}: ${ms.length} world${ms.length===1?'':'s'}${best?` · best ${esc(best.id)}${sc}`:''}</div>`}).join('')||'<div class="mute">no match</div>';
 if(qpct&&view==='explore')H.innerHTML+=`<div class="mute" style="margin-top:4px">Shaded by CLIP closeness to “${esc(q)}”: bright, yellow-edged = closest; thick edge = the word is in its labels.</div>`;
 H.querySelectorAll('[data-w]').forEach(d=>d.onclick=()=>{const i=+d.dataset.w; if(i>=0){pinned=W[i];show(pinned);if(view==='explore')center(pinned)}});
 draw(); if(view==='atlas')atlas()}
function center(p){const b=base(); cam.s=Math.max(cam.s,4); cam.x=cv.width/2-(b.m+p.x*b.w)*cam.s; cam.y=cv.height/2-(b.m+(1-p.y)*b.h)*cam.s; draw()}
// ---- atlas: ASAL's Fig. 6 per run, on the shared map
let tiles={};
function atlas(){ const rs=RUNS.filter(r=>on[r.k]), GRID=+document.getElementById('ag').value;
 pane.style.setProperty('--az',document.getElementById('az').value+'px'); document.getElementById('azv').textContent=document.getElementById('az').value+' px';
 pane.innerHTML=`<div class="atl">${rs.map(r=>`<div><h3><span class="sw" style="background:${r.colour}"></span>${esc(r.name)} <span class="mute" id="fill${r.k}"></span></h3><canvas data-a="${r.k}"></canvas></div>`).join('')}</div>`;
 for(const r of rs){ const c=pane.querySelector(`[data-a="${r.k}"]`), D=Math.min(4096,c.clientWidth*devicePixelRatio); c.width=c.height=D; const g=c.getContext('2d'), s=D/GRID;
  const best={}; for(const p of W){ if(p.r!==r.k||!p.s||(onlyVer&&!(p.jev&&p.jev.verified)))continue;
   const gx=Math.min(GRID-1,Math.floor(p.x*GRID)), gy=Math.min(GRID-1,Math.floor((1-p.y)*GRID)), key=gx+','+gy;
   const d=(p.x*GRID-gx-0.5)**2+((1-p.y)*GRID-gy-0.5)**2; if(!best[key]||d<best[key][1])best[key]=[p,d]}
  tiles[r.k]=best; g.fillStyle='#080a0d'; g.fillRect(0,0,D,D);
  for(const [key,[p]] of Object.entries(best)){ const [gx,gy]=key.split(',').map(Number); const dim=matches&&!matches.has(p);
   g.globalAlpha=dim?0.15:1; g.drawImage(sheets[r.k],(p.i%COLS)*PX,Math.floor(p.i/COLS)*PX,PX,PX,gx*s+1,gy*s+1,s-2,s-2);
   if(matches&&!dim){g.strokeStyle='#fff';g.lineWidth=2*devicePixelRatio;g.strokeRect(gx*s+1,gy*s+1,s-2,s-2)}}
  g.globalAlpha=1; document.getElementById('fill'+r.k).textContent=`${Object.keys(best).length} of ${GRID*GRID} tiles`;
  const at=e=>{const b=c.getBoundingClientRect(); return best[Math.floor((e.clientX-b.left)/b.width*GRID)+','+Math.floor((e.clientY-b.top)/b.height*GRID)]};
  c.onclick=e=>{const t=at(e); if(t){pinned=t[0];show(pinned)}};
  c.onmousemove=e=>{const t=at(e); if(t&&!pinned)show(t[0])}}}
// ---- dictionary: Sam's Semantic Recall grid across runs
function dict(){ if(!DICT){pane.innerHTML='<p class="mute">No CLIP text embeddings found (a word map\'s text_clip.npz), so no dictionary.</p>';return}
 const rs=RUNS.filter(r=>on[r.k]); let rows=DICT.words.map((w,j)=>({w,j,n:DICT.nruns[j]}));
 if(q) rows=rows.filter(o=>o.w.toLowerCase().includes(q));
 const cellOf=(r,j)=>{const b=DICT.best[r.k][j], p=W[full?b[2]:b[0]], sim=full?b[3]:b[1], ok=p.jev&&p.jev.verified&&p.jev.pick===DICT.words[j];
  if(onlyVer&&!ok)return '<td></td>';
  return `<td><div class="cell" data-w="${W.indexOf(p)}"><div class="t" style="${crop(p,64)};outline:${ok?'3px solid #38a169':'1px solid #333'}"></div><small>${sim.toFixed(3)}${ok?'<br>✓ Jev':p.jev?'<br>Jev: '+esc(p.jev.pick):''}</small></div></td>`};
 pane.innerHTML=`<p class="mute" style="margin-top:0">${rows.length} words${q?` matching "${esc(q)}"`:''}, sorted by how many runs Jev verified them in. Number: CLIP cosine of the run's best world${full?' (whole run)':' (equal sample)'}.</p>
  <table><thead><tr><th>word</th><th>runs</th>${rs.map(r=>`<th><span class="sw" style="background:${r.colour}"></span> ${esc(r.name)}</th>`).join('')}</tr></thead>
  <tbody>${rows.slice(0,300).map(o=>`<tr><td class="w">${esc(o.w)}</td><td>${o.n}</td>${rs.map(r=>cellOf(r,o.j)).join('')}</tr>`).join('')}</tbody></table>${rows.length>300?'<p class="mute">First 300 shown; search to narrow.</p>':''}`;
 pane.querySelectorAll('[data-w]').forEach(d=>d.onclick=()=>{pinned=W[+d.dataset.w];show(pinned)})}
document.getElementById('q').oninput=search; document.getElementById('ver').onchange=refresh; document.getElementById('full').onchange=refresh;
document.getElementById('az').oninput=atlas; document.getElementById('ag').onchange=atlas;
// ---- words: the nouns' CLIP text space, each run's best world placed at the words it expresses
const cw=document.getElementById('cw'), wx=cw.getContext('2d');
const CC=['#e53e3e','#dd6b20','#d69e2e','#38a169','#319795','#3182ce','#5a67d8','#805ad5','#d53f8c','#a0aec0','#f6ad55','#68d391','#4a5568'];
let wplaced=[], wcam={s:1,x:0,y:0}, wrun=Math.max(0,RUNS.findIndex(r=>r.kind==='word map')), whover=null, wpin=null;
const thr=()=>{const v=+document.getElementById('wt').value; return v===0?0:Math.pow(10,-3+3*v/100)};    // 0.001 .. 1, log
{const box=document.getElementById('wr'); box.innerHTML=RUNS.map(r=>`<label class="run"><input type="radio" name="wr" value="${r.k}"${r.k===wrun?' checked':''}><span class="sw" style="background:${r.colour}"></span>${esc(r.name)}</label>`).join('');
 box.querySelectorAll('input').forEach(b=>b.onchange=()=>{wrun=+b.value;wdraw()}); document.getElementById('wt').oninput=wdraw; document.getElementById('wc').onchange=wdraw;}
const wtop=(k,j)=>{const b=WV.best[k][j]; return full?[b[6],b[7]]:[b[4],b[5]]};      // [top choice word of the word's world, its rank among the word's neighbours]
const nearU=n=>1-Math.log1p(n)/Math.log(WV.words.length);
// closeness: int8 CLIP embeddings; only the order of cosines within one world (or one word) is shown
const EMB=WV&&WV.emb?(()=>{const d=WV.emb.dim, dec=b=>{const s=atob(b), a=new Int8Array(s.length); for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i)<<24>>24; return a};
 return {d, T:dec(WV.emb.T), Z:dec(WV.emb.Z)}})():null;
function ranks(v){const n=v.length, o=Array.from(v.keys()).sort((a,b)=>v[a]-v[b]), r=new Float32Array(n); o.forEach((k,i)=>r[k]=i/(n-1)); return r}
function sims(A,ia,B,nb){const d=EMB.d, v=new Float32Array(nb); for(let j=0;j<nb;j++){let s=0; for(let k=0;k<d;k++)s+=A[ia*d+k]*B[j*d+k]; v[j]=s} return v}
let wcache=[-1,null]; function wordPct(g){ if(wcache[0]!==g)wcache=[g,ranks(sims(EMB.Z,g,EMB.T,WV.words.length))]; return wcache[1]}
const vir=t=>{const a=[[40,44,90],[49,130,206],[72,187,120],[246,224,94]], x=Math.min(2.999,Math.max(0,t)*3), i=Math.floor(x), f=x-i;
 return `rgb(${a[i].map((c,k)=>Math.round(c+(a[i+1][k]-c)*f)).join(',')})`};
function wsize(){cw.width=cw.clientWidth*devicePixelRatio;cw.height=cw.clientHeight*devicePixelRatio;wdraw()}
function wbase(){const m=40*devicePixelRatio; return {m,w:cw.width-2*m,h:cw.height-2*m}}
function wpos(o){const b=wbase(); return [(b.m+o.x*b.w)*wcam.s+wcam.x,(b.m+(1-o.y)*b.h)*wcam.s+wcam.y]}
function wbest(k,j){const b=WV.best[k][j]; return full?[W[b[2]],b[3]]:[W[b[0]],b[1]]}
function wdraw(){ if(view!=='words')return; if(!WV){wx.clearRect(0,0,cw.width,cw.height);document.getElementById('wstats').textContent='No CLIP text embeddings (a word map\'s text_clip.npz) found.';return}
 const t0=thr(); document.getElementById('wtv').textContent=t0.toFixed(3);
 wx.fillStyle='#0f1115';wx.fillRect(0,0,cw.width,cw.height); const t=Math.max(12,Math.min(150,20*Math.sqrt(wcam.s)))*devicePixelRatio;
 const per=WV.cats.map(()=>[0,0]); const shown=[];
 const own=document.getElementById('wc').value==='own', fo=wpin||whover, fw=fo&&EMB?wbest(wrun,WV.words.indexOf(fo))[0]:null, pct=fw?wordPct(W.indexOf(fw)):null;
 WV.words.forEach((o,j)=>{ const [p,pr]=wbest(wrun,j); per[o.c][1]++; const ok=pr>=t0&&(!onlyVer||(p.jev&&p.jev.verified&&p.jev.pick===o.w)); if(ok)per[o.c][0]++;
  if(ok)shown.push([o,j,p,...wpos(o),q&&!o.w.toLowerCase().includes(q)]); });
 const dot=(o,j)=>{const [x,y]=wpos(o); if(x<-t||y<-t||x>cw.width+t||y>cw.height+t)return; const dim=q&&!o.w.toLowerCase().includes(q);
  if(pct){const u=pct[j]**4; wx.globalAlpha=dim?0.12:0.3+0.7*u; wx.fillStyle=vir(u); wx.beginPath(); wx.arc(x,y,(1.5+4*u)*devicePixelRatio,0,7); wx.fill()}
  else if(own){const u=nearU(wtop(wrun,j)[1]); wx.globalAlpha=dim?0.12:0.35+0.65*u; wx.fillStyle=vir(u**2); wx.beginPath(); wx.arc(x,y,(1.5+3*u**2)*devicePixelRatio,0,7); wx.fill()}
  else{wx.globalAlpha=dim?0.12:0.6; wx.fillStyle=CC[o.c%CC.length]; wx.beginPath(); wx.arc(x,y,2.5*devicePixelRatio,0,7); wx.fill()}};
 // each thumbnail sits on its word, strongest word first; one that would overlap a placed one is skipped (zoom in for more)
 if(!pct&&!own)WV.words.forEach(dot);
 shown.sort((a,b)=>wbest(wrun,b[1])[1]-wbest(wrun,a[1])[1]); wplaced=[];
 const G=new Map(), key=(i,k)=>i+','+k, g=t*1.1;
 const free=(cx,cy)=>{const i0=Math.floor((cx-g/2)/g),k0=Math.floor((cy-g/2)/g); for(let i=i0;i<=i0+1;i++)for(let k=k0;k<=k0+1;k++)for(const [ax,ay] of (G.get(key(i,k))||[]))
   if(Math.abs(ax-cx)<g&&Math.abs(ay-cy)<g)return false; return true};
 const put=(cx,cy)=>{const k=key(Math.floor(cx/g),Math.floor(cy/g)); if(!G.has(k))G.set(k,[]); G.get(k).push([cx,cy])};
 for(const [o,j,p,x,y,dim] of shown){ let spot=null;
  if(x<-t||y<-t||x>cw.width+t||y>cw.height+t||!free(x,y))continue; spot=[x,y]; put(x,y); const [cx,cy]=spot; wplaced.push([cx,cy,o]);
  const v=p.jev&&p.jev.verified&&p.jev.pick===o.w, col=v?'#38a169':CC[o.c%CC.length], hot=o===whover||o===wpin;
  wx.globalAlpha=dim?0.12:((pct||own)&&!hot?0.18:1); wx.drawImage(sheets[p.r],(p.i%COLS)*PX,Math.floor(p.i/COLS)*PX,PX,PX,cx-t/2,cy-t/2,t,t);
  wx.strokeStyle=col; wx.lineWidth=(v?3:1.5)*devicePixelRatio; wx.strokeRect(cx-t/2,cy-t/2,t,t);
  if(o===whover||o===wpin){wx.strokeStyle='#fff';wx.lineWidth=2*devicePixelRatio;wx.strokeRect(cx-t/2-3,cy-t/2-3,t+6,t+6)} }
 if(pct||own)WV.words.forEach(dot);               // shading on top of the faded thumbnails
 wx.globalAlpha=1; wx.font=`${11*devicePixelRatio}px system-ui`; wx.fillStyle='#e6e6e6';
 const top=pct?new Set(Array.from(pct.keys()).sort((a,b)=>pct[b]-pct[a]).slice(0,12)):null;
 WV.words.forEach((o,j)=>{ const lab=(wcam.s>=4)||(q&&o.w.toLowerCase().includes(q))||o===whover||o===wpin||(top&&top.has(j)); if(!lab)return; const [x,y]=wpos(o);
  if(x<0||y<0||x>cw.width||y>cw.height)return; wx.fillText(o.w,x+5*devicePixelRatio,y-5*devicePixelRatio)});
 for(const o of [whover,wpin]) if(o){const [x,y]=wpos(o); wx.strokeStyle='#fff'; wx.lineWidth=2*devicePixelRatio; wx.beginPath(); wx.arc(x,y,8*devicePixelRatio,0,7); wx.stroke()}
 const tot=per.reduce((a,b)=>a+b[0],0);
 const ns=WV.words.map((o,j)=>wtop(wrun,j)[1]), self=ns.filter(n=>n===0).length, near=ns.filter(n=>n>0&&n<=10).length;
 const ownline=`<div style="margin-top:4px">Own world's top choice: <b>${self}</b> words are the top choice of their own world, ${near} more get one of their 10 nearest words, ${WV.words.length-self-near} something farther.${own?' Bright = the word itself; dark = far.':''}</div>`;
 document.getElementById('wstats').innerHTML=`<b>${tot}</b> of ${WV.words.length} words reach p ≥ ${t0.toFixed(3)}${full?' (whole run)':' (equal sample)'}`+
  ownline+`<div class="cats">`+WV.cats.map((c,i)=>`<div>${esc(c)} ${per[i][0]}/${per[i][1]}<i><b style="width:${(100*per[i][0]/Math.max(1,per[i][1])).toFixed(0)}%;background:${CC[i%CC.length]}"></b></i></div>`).join('')+`</div>`;}
function wpick(e){const r=cw.getBoundingClientRect(), mx=(e.clientX-r.left)*devicePixelRatio, my=(e.clientY-r.top)*devicePixelRatio; let best=null,bd=1e18;
 const t=Math.max(12,Math.min(150,20*Math.sqrt(wcam.s)))*devicePixelRatio; for(const [cx,cy,o] of wplaced) if(Math.abs(cx-mx)<t/2&&Math.abs(cy-my)<t/2)return o;
 for(const o of WV.words){const [x,y]=wpos(o); const d=(x-mx)**2+(y-my)**2; if(d<bd){bd=d;best=o}} return bd<(18*devicePixelRatio)**2?best:null}
function wshow(o){ if(!o)return; const j=WV.words.indexOf(o), t0=thr();
 document.getElementById('info').innerHTML=`<div><b style="font-size:16px">${esc(o.w)}</b> <span class="tag" style="border-left:6px solid ${CC[o.c%CC.length]}">${esc(WV.cats[o.c])}</span></div>
  <div class="mute">Each run's world with the highest CLIP probability for this word${full?' (whole run)':' (equal sample)'}:</div>`+
  RUNS.map(r=>{const [p,pr]=wbest(r.k,j), v=p.jev&&p.jev.verified&&p.jev.pick===o.w;
   return `<div class="cell" data-w="${W.indexOf(p)}" style="margin:6px 0"><div class="t" style="${crop(p,64)};outline:${v?'3px solid #38a169':'1px solid #333'};${pr<t0?'opacity:.45':''}"></div>
    <small><span class="sw" style="background:${r.colour}"></span> ${esc(r.name)}<br>p = ${pr.toFixed(3)}${v?' · ✓ Jev':p.jev?' · Jev: '+esc(p.jev.pick):''}</small></div>`}).join('')+
  (EMB?(()=>{const p=wbest(wrun,j)[0], pc=wordPct(W.indexOf(p)), tw=Array.from(pc.keys()).sort((a,b)=>pc[b]-pc[a]).slice(0,12);
   const [tk,tn]=wtop(wrun,j);
   return `<div style="margin-top:8px"><b>Top choice of the ${esc(RUNS[wrun].name)} world:</b> ${tk===j?'the word itself':`“${esc(WV.words[tk].w)}”, the ${tn}${tn%10===1&&tn%100!==11?'st':tn%10===2&&tn%100!==12?'nd':tn%10===3&&tn%100!==13?'rd':'th'} nearest word to “${esc(o.w)}”`}</div>
   <div style="margin-top:8px"><b>Map shading:</b> every word by CLIP closeness to the ${esc(RUNS[wrun].name)} world for “${esc(o.w)}” (bright = closest). Closest 12:<br>${tw.map(k=>`<span class="tag">${esc(WV.words[k].w)}</span>`).join('')}</div>`})():'');
 document.querySelectorAll('#info [data-w]').forEach(d=>d.onclick=()=>{pinned=W[+d.dataset.w];show(pinned)})}
let wdrag=null;
cw.onmousedown=e=>{wdrag={x:e.clientX,y:e.clientY,vx:wcam.x,vy:wcam.y,moved:false};cw.style.cursor='grabbing'};
window.addEventListener('mouseup',e=>{ if(wdrag&&!wdrag.moved){wpin=wpick(e); if(wpin)wshow(wpin); wdraw()} wdrag=null;cw.style.cursor='grab'});
cw.onmousemove=e=>{ if(wdrag){const dx=e.clientX-wdrag.x,dy=e.clientY-wdrag.y; if(Math.abs(dx)+Math.abs(dy)>3)wdrag.moved=true;
  wcam.x=wdrag.vx+dx*devicePixelRatio;wcam.y=wdrag.vy+dy*devicePixelRatio;wdraw();return}
 const o=wpick(e); if(o!==whover){whover=o; if(!wpin&&o)wshow(o); wdraw()}};
cw.onwheel=e=>{e.preventDefault(); const r=cw.getBoundingClientRect(), mx=(e.clientX-r.left)*devicePixelRatio, my=(e.clientY-r.top)*devicePixelRatio;
 const f=Math.exp(-e.deltaY*0.0015), s=Math.min(80,Math.max(0.5,wcam.s*f)), g=s/wcam.s; wcam.x=mx-(mx-wcam.x)*g; wcam.y=my-(my-wcam.y)*g; wcam.s=s; wdraw()};
let drag=null;
cv.onmousedown=e=>{drag={x:e.clientX,y:e.clientY,vx:cam.x,vy:cam.y,moved:false};cv.style.cursor='grabbing'};
window.onmouseup=e=>{ if(drag&&!drag.moved&&view==='explore'){pinned=pick(e); if(pinned)show(pinned)} drag=null;cv.style.cursor='grab'};
cv.onmousemove=e=>{ if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y; if(Math.abs(dx)+Math.abs(dy)>3)drag.moved=true;
  cam.x=drag.vx+dx*devicePixelRatio;cam.y=drag.vy+dy*devicePixelRatio;draw();return}
 const p=pick(e); if(p!==hover){hover=p; if(!pinned&&p)show(p); draw()}};
cv.onwheel=e=>{e.preventDefault(); const r=cv.getBoundingClientRect(), mx=(e.clientX-r.left)*devicePixelRatio, my=(e.clientY-r.top)*devicePixelRatio;
 const f=Math.exp(-e.deltaY*0.0015), s=Math.min(60,Math.max(0.5,cam.s*f)), g=s/cam.s; cam.x=mx-(mx-cam.x)*g; cam.y=my-(my-cam.y)*g; cam.s=s; draw()};
window.onkeydown=e=>{if(e.key==='Escape'){pinned=null;wpin=null;draw();wdraw()}};
window.onresize=()=>{size(); if(view==='atlas')atlas(); if(view==='words')wsize()}; size();
}
</script></body></html>"""


if __name__ == "__main__":
    main()
