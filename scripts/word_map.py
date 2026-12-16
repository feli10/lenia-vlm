"""Word-cell MAP-Elites on MaCE-Lenia (12-14; Phase 2 of the word library, project doc "Word library - big picture and
plan"): an Innovation Engine (Nguyen, Yosinski & Clune 2015/2016) with CLIP and the THINGS nouns in place of an ImageNet
classifier, run at the ASAL illumination run's settings and budget so the two can be compared.

In three sentences: every noun is a cell holding the world that matches it best so far; each iteration mutates worlds
drawn from the occupied cells, scores each child against every noun at once, and lets it take any cell where it beats
the incumbent. The score is CLIP's zero-shot probability of the noun among all nouns (a softmax, as the Innovation
Engine's classifier) averaged over three palettes, so a word must hold whatever colours the channels are drawn in, and a
few catch-all words ("texture", "pattern", ...) sit in the softmax to absorb worlds that only look textured. Innovation
Engines predicts that this does about as well as novelty search (ASAL illumination is novelty search in CLIP space), so
this run is the search engine and a baseline for the open vocabulary, not the claim.

  python scripts/word_map.py run --out RUNS/word-map-s1 --like RUNS/asal-illum-s1 --backend auto    # Colab, ~8 h T4
  python scripts/word_map.py progress --out RUNS/word-map-s1                                          # anywhere
  Then, as for the illumination run: vocab_check.py --run RUNS/word-map-s1 --nouns ... (Colab), word_verify.py build /
  run (Mac), and compare the two reports.
  Offline dry run: run --out /tmp/wm-dry --like RUNS/asal-illum-s1 --clip fake --size 64 --R 5 --warmup 100 --render 60
                   --gap 20 --init 4 --children 8 --budget 48 --snapshots 32,48 --nouns <a short list>

Held at the illumination run's values (read from <like>/state.json): the 64 seeds, the start, rollout and final-frame
render, the mutation (asal_illum.child_of), the grid-noise rule, 32 children per iteration and 30,464 simulations; the
same snapshots (1,344, 6,464, 30,464). CLIP ViT-B/32, as the illumination's novelty used. Different: selection only.
- Cells: the THINGS words (as vocab_check reads them) plus CATCH_ALL, one elite each. Parents: a uniformly drawn
  occupied cell's elite (Innovation Engine / MAP-Elites), so a world holding many cells is drawn more often.
- Score of world w for noun j: mean over palettes p in (orig, gbr, brg) of softmax_j(100 * cos(CLIP(w_p), CLIP(j)));
  100 is CLIP's own logit scale. The palettes are vocab_check.recolor's exact colour swaps (Felix's colour check, 12-14).
- --parents lineage (12-15, ours; project doc "Word-cell MAP-Elites (Phase 2) - results"): draw a surviving seed
  lineage uniformly, then one of its cells, instead of a cell uniformly. In word-map-s1 (--parents cell) seed 40 started
  with the most cells and snowballed to 96% of them, while the other lineages' children won cells twice as often per
  child; balancing tests whether the word cells' vocabulary gain survives without that collapse.
- --init-seed (12-16): another draw of the 52 non-founder seeds (the 12 founders stay), for replicates from a
  different start; asal_illum.py run takes the same option, so both methods start from the same new seeds.
- --budget on a resume extends (or shortens) the run: a short run can be compared with the others at their 6,464
  snapshots, then resumed to 30,464 if worth it.
- Goal switching (the Innovation Engine's mechanism, journal version: 17.9% of new champions): every replacement is
  logged with the child's parent and the cell's previous elite (wins.csv); a switch is a new elite whose parent was not
  that cell's elite. progress reports switches per cell and the share of new elites that were switches.
Writes <out>: state.json, archive.npz (cells -> world, score; the elites' tiles and CLIP embeddings; saved every
--save-every iterations and at snapshots; a resume redoes the iterations after the last save, deterministically),
members.jsonl (the rule of every world that ever held a cell), log.csv (every child), wins.csv (every replacement),
snapshots/pop_<sims>.npz (the distinct elite worlds, in vocab_check's format) with snapshots/cells_<sims>.json, and
progress.md / sheet_<sims>.png.
From papers: the Innovation Engine (Nguyen et al. 2015, 2016), MAP-Elites (Mouret & Clune 2015), THINGS (Hebart et al.
2019), ASAL's settings (Kumar et al. 2024). Ours: the port to MaCE, the palette average, the catch-all words.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import asal_illum as AI
from lenia import backend
from lenia.sim import Rule
from vocab_check import read_nouns, recolor, sheet

CATCH_ALL = ("texture", "pattern", "noise", "abstract art", "cellular automaton")
PALETTES = ("orig", "gbr", "brg")
TEMP = 100.0                                        # CLIP ViT-B/32's logit scale


def vocabulary(path: Path) -> tuple[list, list]:
    """-> (words, catch-all flags): the noun list, then CATCH_ALL words it lacks."""
    words = read_nouns(path)
    low = {w.lower() for w in words}
    extra = [w for w in CATCH_ALL if w.lower() not in low]
    return words + extra, [False] * len(words) + [True] * len(extra)


def text_matrix(clip, words: list, out: Path) -> np.ndarray:
    f = out / "text_clip.npz"
    if f.exists():
        d = np.load(f)
        if [str(x) for x in d["words"]] == words:
            return d["T"]
    T = np.stack([clip.text(w) for w in words]).astype(np.float32)
    np.savez(f, words=np.array(words), T=T)
    return T


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def scores(clip, tiles: np.ndarray, T: np.ndarray, temp: float = TEMP) -> tuple[np.ndarray, np.ndarray]:
    """(n, H, W, 3) tiles -> (P (n, V): softmax probability per noun, averaged over PALETTES; Z: CLIP of the originals)."""
    P, Z = 0.0, None
    for p in PALETTES:
        E = clip.images(list(recolor(tiles, p))).astype(np.float32)
        Z = E if p == "orig" else Z
        P = P + softmax(temp * (E @ T.T))
    return P / len(PALETTES), Z


# ---------- run ----------

def load_archive(out: Path, V: int) -> dict:
    f = out / "archive.npz"
    if not f.exists():
        return {"cell": [None] * V, "score": np.full(V, -1.0), "tile": {}, "z": {}}
    d = np.load(f)
    ids = [str(x) for x in d["ids"]]
    cell = [None if x == "" else str(x) for x in d["cell"]]
    return {"cell": cell, "score": d["score"].astype(float), "tile": dict(zip(ids, d["tiles"])), "z": dict(zip(ids, d["Z"]))}


def save_archive(out: Path, A: dict) -> None:
    ids = sorted(A["tile"])
    AI.save_npz(out / "archive.npz", cell=np.array([c or "" for c in A["cell"]]), score=A["score"], ids=np.array(ids),
                tiles=np.stack([A["tile"][i] for i in ids]) if ids else np.zeros((0, AI.TPX, AI.TPX, 3), np.uint8),
                Z=np.stack([A["z"][i] for i in ids]) if ids else np.zeros((0, 1), np.float32))


def snapshot(out: Path, A: dict, words: list, sims: int) -> None:
    ids = sorted(A["tile"])
    AI.save_npz(out / "snapshots" / f"pop_{sims}.npz", ids=np.array(ids), Z=np.stack([A["z"][i] for i in ids]),
                tiles=np.stack([A["tile"][i] for i in ids]))
    cells = {w: {"world": c, "score": round(float(s), 5)} for w, c, s in zip(words, A["cell"], A["score"]) if c}
    (out / "snapshots" / f"cells_{sims}.json").write_text(json.dumps(cells, indent=1))


def trim_csv(path: Path, it: int) -> None:
    """Drop rows of iterations >= it (a resume redoes them)."""
    if not path.exists():
        return
    rows = list(csv.reader(open(path, newline="")))
    keep = [rows[0]] + [r for r in rows[1:] if int(r[0]) < it]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(keep)


def run(a) -> None:
    out = Path(a.out)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    backend.configure(a.backend)
    from lenia.embed import ClipScorer
    if (out / "state.json").exists():
        st = json.loads((out / "state.json").read_text())
        print(f"resuming {out} at iteration {st['it']} ({st['sims']:,} simulations)", file=sys.stderr)
        if a.budget is not None:                     # a resume may extend or shorten the run
            st["args"]["budget"] = a.budget
    else:
        like = json.loads((Path(a.like) / "state.json").read_text())
        settings = dict(like["settings"])
        for k in ("size", "warmup", "render", "gap", "init", "sim_batch", "init_seed"):
            if getattr(a, k) is not None:
                settings[k] = getattr(a, k)
        if a.R is not None:
            settings["R"] = a.R
        st = {"args": {"clip": a.clip, "children": a.children or like["args"]["children"],
                       "budget": a.budget or like["args"]["budget"],
                       "snapshots": a.snapshots or like["args"]["snapshots"], "temp": a.temp,
                       "nouns": str(a.nouns or Path(a.like) / "things_concepts.tsv"), "save_every": a.save_every,
                       "parents": a.parents},
              "settings": settings, "like": str(a.like), "it": 0, "sims": 0, "history": [], "snaps": []}
    ea = argparse.Namespace(**st["settings"], axes=[])
    if a.sim_batch:
        ea.sim_batch = a.sim_batch
    words, catch = vocabulary(Path(st["args"]["nouns"]))
    V, C, budget = len(words), st["args"]["children"], st["args"]["budget"]
    snaps = sorted(int(x) for x in str(st["args"]["snapshots"]).split(","))
    clip = ClipScorer("fake" if st["args"]["clip"] == "fake" else AI.CLIP_MODEL)
    T = text_matrix(clip, words, out)
    A = load_archive(out, V)
    members = AI.read_members(out) if (out / "members.jsonl").exists() else {}
    for f in ("log.csv", "wins.csv"):
        trim_csv(out / f, st["it"])
    st["history"] = [h for h in st["history"] if h["it"] < st["it"]]
    mf = open(out / "members.jsonl", "a")
    lf, wf = open(out / "log.csv", "a", newline=""), open(out / "wins.csv", "a", newline="")
    log, win = csv.writer(lf), csv.writer(wf)
    if lf.tell() == 0:
        log.writerow(["it", "id", "parent", "parent_cell", "root", "texture", "grid_noise", "cells_won", "best_noun",
                      "best_p"])
    if wf.tell() == 0:
        win.writerow(["it", "child", "parent", "parent_cell", "cell", "previous", "old_score", "new_score", "kind"])
    print(f"{V} cells ({sum(catch)} catch-all), {C} children per iteration, budget {budget:,}", file=sys.stderr)
    while st["sims"] < budget:
        it, t0 = st["it"], time.time()
        rng = np.random.default_rng([ea.seed, 719, it])
        if it == 0:
            cands = [(f"s{i:03d}", r, None, None, i) for i, r in enumerate(AI.seed_rules(ea))]
        else:
            occ = [j for j in range(V) if A["cell"][j]]
            by_root = {}
            for j in occ:
                by_root.setdefault(members[A["cell"][j]]["root"], []).append(j)
            roots = sorted(by_root)
            cands = []
            for n in range(C):
                if st["args"].get("parents", "cell") == "lineage":
                    pool = by_root[roots[int(rng.integers(len(roots)))]]
                    j = pool[int(rng.integers(len(pool)))]
                else:
                    j = occ[int(rng.integers(len(occ)))]
                p = A["cell"][j]
                cands.append((f"m{it:04d}_{n:02d}", AI.child_of(Rule.from_dict(members[p]["rule"]), rng, ea.mut_scale),
                              p, words[j], members[p]["root"]))
        evs = AI.evaluate([c[1] for c in cands], ea)
        ok = [n for n, e in enumerate(evs) if not (ea.max_texture > 0 and e["texture"] > ea.max_texture)]
        P, Z = (scores(clip, np.stack([evs[n]["img"] for n in ok]), T, st["args"]["temp"]) if ok else
                (np.zeros((0, V)), np.zeros((0, T.shape[1]), np.float32)))
        won = {n: [] for n in ok}
        n_rep = n_sw = n_first = 0
        for k, n in enumerate(ok):
            cid, _, par, pcell, _ = cands[n]
            better = np.nonzero(P[k] > A["score"])[0]
            for j in better:
                prev = A["cell"][j]
                kind = "seed" if par is None else "first" if prev is None else "refine" if prev == par else "switch"
                win.writerow([it, cid, par or "", pcell or "", words[j], prev or "", round(float(A["score"][j]), 6),
                              round(float(P[k, j]), 6), kind])
                n_rep += prev is not None
                n_sw += kind == "switch"
                n_first += kind == "first"
                A["cell"][j], A["score"][j] = cid, float(P[k, j])
                won[n].append(j)
            if better.size:
                A["tile"][cid], A["z"][cid] = evs[n]["img"], Z[k]
        held = set(A["cell"]) - {None}
        for i in list(A["tile"]):
            if i not in held:
                del A["tile"][i], A["z"][i]
        for n, (cid, rule, par, pcell, root) in enumerate(cands):
            e = evs[n]
            k = ok.index(n) if n in ok else None
            bj = int(P[k].argmax()) if k is not None else None
            log.writerow([it, cid, par or "", pcell or "", root, round(e["texture"], 4), int(k is None),
                          len(won.get(n, [])), words[bj] if bj is not None else "",
                          round(float(P[k, bj]), 5) if bj is not None else ""])
            if cid in held:
                members[cid] = {"id": cid, "it": it, "parent": par, "root": root, "rule": rule.to_dict()}
                mf.write(json.dumps(members[cid]) + "\n")
        st["sims"] += len(cands)
        filled = [j for j in range(V) if A["cell"][j]]
        rc = {}
        for j in filled:
            r = members[A["cell"][j]]["root"]
            rc[r] = rc.get(r, 0) + 1
        h = {"it": it, "sims": st["sims"], "cells": len(filled), "worlds": len(held), "lineages": len(rc),
             "top_lineage_share": round(max(rc.values()) / len(filled), 3) if rc else None,
             "mean_score": round(float(A["score"][filled].mean()), 5) if filled else None,
             "replaced": n_rep, "switches": n_sw, "first": n_first, "grid_noise": len(cands) - len(ok),
             "sec": round(time.time() - t0, 1)}
        st["history"].append(h)
        st["it"] = it + 1
        snap_now = [s for s in snaps if st["sims"] >= s and str(s) not in st["snaps"]]
        if snap_now or st["it"] % st["args"]["save_every"] == 0 or st["sims"] >= budget:
            mf.flush()
            lf.flush()
            wf.flush()
            for s in snap_now:
                snapshot(out, A, words, s)
                st["snaps"].append(str(s))
            save_archive(out, A)
            tmp = out / "state.tmp.json"
            tmp.write_text(json.dumps(st))
            tmp.replace(out / "state.json")
        print(f"it {it}: {st['sims']:,}/{budget:,} simulations, {h['cells']}/{V} cells held by {h['worlds']} worlds, "
              f"mean score {h['mean_score']}, {n_rep} replaced ({n_sw} switches), {n_first} first fills, "
              f"{h['grid_noise']} grid-noise, {h['sec']:.0f}s", file=sys.stderr, flush=True)
    mf.close()
    lf.close()
    wf.close()
    progress(a)


# ---------- progress ----------

def progress(a) -> None:
    out = Path(a.out)
    st = json.loads((out / "state.json").read_text())
    words, catch = vocabulary(Path(st["args"]["nouns"]))
    H = st["history"]
    L = [f"# Word-cell MAP-Elites on MaCE-Lenia: {out.name}\n",
         f"Settings from {st['like']}; {len(words)} cells ({sum(catch)} catch-all); {st['args']['children']} children per "
         f"iteration; {st['sims']:,} of {st['args']['budget']:,} simulations; snapshots {', '.join(st['snaps'])}.\n",
         "Score = CLIP's softmax probability of the noun among all cells, averaged over three palettes.\n",
         f"Parents: {st['args'].get('parents', 'cell')} (cell = a uniformly drawn occupied cell; lineage = a uniformly drawn "
         "seed lineage, then one of its cells).\n",
         "| iteration | simulations | cells held | distinct worlds | mean score | replaced | switches | seed lineages "
         "| largest lineage's share of cells |",
         "|---|---|---|---|---|---|---|---|---|"]
    step = max(1, len(H) // 25)
    for h in H[::step] + ([H[-1]] if H and (len(H) - 1) % step else []):
        L.append(f"| {h['it']} | {h['sims']:,} | {h['cells']} | {h['worlds']} | {h['mean_score']} | {h['replaced']} | "
                 f"{h['switches']} | {h.get('lineages', '')} | {h.get('top_lineage_share', '')} |")
    if (out / "wins.csv").exists():
        W = list(csv.DictReader(open(out / "wins.csv", newline="")))
        kinds = {k: sum(r["kind"] == k for r in W) for k in ("seed", "first", "refine", "switch")}
        new = kinds["refine"] + kinds["switch"]
        per = {}
        for r in W:
            if r["kind"] in ("refine", "switch"):
                d = per.setdefault(r["cell"], [0, 0])
                d[0] += 1
                d[1] += r["kind"] == "switch"
        L += ["", "## Goal switching (Innovation Engine, journal: 8.7 switches per class, 17.9% of new champions)", "",
              f"- Elites replaced: {new} ({kinds['switch']} switches, {kinds['refine']} refinements of the cell's own "
              f"elite); first fills {kinds['first']}; seed fills {kinds['seed']}.",
              f"- Switches are {kinds['switch'] / max(1, new):.1%} of replacements; per replaced cell, "
              f"{np.mean([d[0] for d in per.values()]) if per else 0:.1f} new elites and "
              f"{np.mean([d[1] for d in per.values()]) if per else 0:.1f} switches."]
    last = max((int(s) for s in st["snaps"] if s.isdigit()), default=None)
    if last:
        cells = json.loads((out / "snapshots" / f"cells_{last}.json").read_text())
        d = np.load(out / "snapshots" / f"pop_{last}.npz")
        tiles = dict(zip([str(x) for x in d["ids"]], d["tiles"]))
        hold = {}
        for w, c in cells.items():
            hold[c["world"]] = hold.get(c["world"], 0) + 1
        top = sorted(((w, c) for w, c in cells.items() if w not in CATCH_ALL), key=lambda t: -t[1]["score"])[:40]
        sheet([tiles[c["world"]] for _, c in top], [f"{w}\n{c['score']:.3f}" for w, c in top], out / f"sheet_{last}.png")
        ca = {w: cells[w] for w in CATCH_ALL if w in cells}
        L += ["", f"## Archive at {last:,} simulations", "",
              f"- {len(cells)} cells held by {len(hold)} worlds; the most cells one world holds: "
              f"{max(hold.values()) if hold else 0}; worlds holding one cell: {sum(v == 1 for v in hold.values())}.",
              "- Highest-scoring nouns (sheet `sheet_" + str(last) + ".png`): "
              + ", ".join(f"{w} {c['score']:.3f}" for w, c in top[:20]) + ".",
              "- Catch-all cells: " + (", ".join(f"{w} {c['score']:.3f} (its world holds {hold[c['world']]} cells)"
                                                for w, c in ca.items()) or "none held") + "."]
    (out / "progress.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--like", default=None, help="the ASAL illumination run whose settings, seeds and budget to use")
    r.add_argument("--nouns", default=None, help="default <like>/things_concepts.tsv")
    r.add_argument("--backend", default="numpy")
    r.add_argument("--clip", default="openai", help="openai (ViT-B/32) or fake (dry runs)")
    r.add_argument("--children", type=int, default=None)
    r.add_argument("--budget", type=int, default=None)
    r.add_argument("--snapshots", default=None)
    r.add_argument("--temp", type=float, default=TEMP)
    r.add_argument("--save-every", type=int, default=10, help="iterations between saves of the archive")
    r.add_argument("--parents", default="cell", choices=["cell", "lineage"],
                   help="cell: a uniformly drawn occupied cell (Innovation Engine); lineage: a uniformly drawn seed "
                        "lineage, then one of its cells (12-15)")
    for k in ("size", "warmup", "render", "gap", "init"):
        r.add_argument(f"--{k}", type=int, default=None, help="override (offline dry runs only)")
    r.add_argument("--R", type=float, default=None, help="override (offline dry runs only)")
    r.add_argument("--sim-batch", type=int, default=None, help="worlds simulated together (e.g. 128 on an L4 or A100)")
    r.add_argument("--init-seed", type=int, default=None, help="draw the 52 non-founder seeds with this seed instead of "
                   "the like run's (12-16: a replicate from another start; the 12 founders stay)")
    g = sub.add_parser("progress")
    g.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "run" and not a.like and not (Path(a.out) / "state.json").exists():
        sys.exit("--like (the ASAL illumination run) is needed for a new run")
    run(a) if a.cmd == "run" else progress(a)


if __name__ == "__main__":
    main()
