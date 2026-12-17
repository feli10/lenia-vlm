"""Open-vocabulary word map (12-17; Phase 3 of the word library, project doc "Open vocabulary (Phase 3) - design"): the
word-cell MAP-Elites of word_map.py, with a vocabulary that starts empty and grows during the run.

In three sentences: every 10 iterations, 16 worlds made since the last call (spread out in CLIP space) are shown to a
namer, and each new name becomes a cell, filled by the best world among the current elites and the worlds just made.
With --grow vlm the namer is a VLM (Gemini Pro, prompts.WORD_NAMER: the name a person would give each picture, or none);
with --grow lookup it is CLIP's top THINGS noun per shown world, adding exactly as many words, at the same iterations,
as the paired VLM run did from the same start, so the two differ only in where the words come from. Every word is scored against
one fixed background (the THINGS nouns and word_map's catch-alls), so a cell's score never changes when words arrive
and THINGS words score exactly as in word_map.py: the Phase 2 runs are the fixed-vocabulary arm as they are.

  python scripts/word_grow.py run --out RUNS/word-grow-vlm-s4 --like RUNS/asal-illum-s1 --grow vlm --backend auto
  python scripts/word_grow.py run --out RUNS/word-grow-look-s4 --like RUNS/asal-illum-s1 --grow lookup \\
      --pair RUNS/word-grow-vlm-s4 --backend auto                      # after the VLM run from the same start
  python scripts/word_grow.py after --map RUNS/word-map-s1 --at 6464 --out RUNS/word-after-s4 \\
      --pair RUNS/word-grow-vlm-s4                                     # arm H: the namer on a word map's archive; no simulation
  python scripts/word_grow.py progress --out RUNS/word-grow-vlm-s4
  Add --init-seed 5 (run) for the second start. Colab: colab/library.ipynb section 9 (~75 min per run on a T4).
  Offline dry run: python3 tests/test_word_grow.py (fake CLIP and VLM, 64 px worlds; its like run turns the grid-noise
  rule off, since at 64 px most seeds are noise and the namer needs 16 worlds); then --vlm fake --clip fake on any run.

Held from word_map.py (and so from the ASAL illumination run): settings, seeds and starts, mutation, grid-noise rule,
32 children per iteration, cell parents (a uniformly drawn occupied cell's elite), the three-palette average, CLIP
ViT-B/32 at logit scale 100. Different:
- Score of world w for word j, per palette: e^x_j / (e^x_j + sum over the background b != j of e^x_b), x = 100 cos;
  the mean over palettes. For a background word that is word_map's softmax; for any other word it is a softmax over
  the background plus that word alone. Catch-alls stay in the background but are never cells.
- Cells: none at the start. Naming at iterations 0, 10, 20, ... while at least --every iterations of budget remain
  (20 calls at 6,464 simulations). Each call shows 16 worlds chosen by farthest-point sampling in CLIP image space
  (original palette) among the children since the last call (the 64 seeds at iteration 0). A new word's cell takes the
  best world among the current elites and those children; the namer's own world need not win it.
- VLM names are lower-cased and kept as written otherwise, verbs included (Felix, 12-14); "none", repeats and names
  already in the vocabulary are skipped.
- after (arm H): the same namer, same number of calls (the pair's, default 20), on a word map's archive at a snapshot:
  16 worlds per call by farthest-point sampling among those not yet shown; each new word's entry is the archive's best
  world for it. Written in the same snapshot format, so cell_verify.py reads all arms alike.
Writes <out>: state.json, archive.npz (words, cells, scores; elites' tiles, palette embeddings and background
log-sum-exps), names.jsonl (every call: shown worlds, answers, words added), members.jsonl, log.csv, wins.csv (kind
birth / refine / switch), snapshots/pop_<sims>.npz and cells_<sims>.json (vocab_check's and word_map's formats),
progress.md, sheet_<sims>.png, describe_cache.sqlite (VLM).
State is saved after every naming iteration and at the end; a resume redoes the iterations since (deterministically,
VLM answers from the cache).
From papers: the Innovation Engine (Nguyen et al. 2015, 2016) and its unbuilt v2 (a classifier of what has been made
that seeks new types); LMA3's relabelling (Colas et al. 2023). Ours: the growing vocabulary, the fixed background, the
lookup and after-the-fact controls.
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
import word_map as WM
from lenia import backend
from lenia.sim import Rule
from vocab_check import recolor, sheet

SHOW = 16
VLM_EST_USD = 0.05                                  # one namer call: 16 pictures + the vocabulary (assumed; measure)


# ---------- the score ----------

def embed(clip, tiles, TB: np.ndarray, temp: float = WM.TEMP) -> tuple[np.ndarray, np.ndarray]:
    """(n, H, W, 3) tiles -> E (n, 3, d): CLIP of each palette (word_map.PALETTES), L (n, 3): the log of the sum over
    the background of e^(temp cos), per palette."""
    Es, Ls = [], []
    for p in WM.PALETTES:
        E = clip.images(list(recolor(np.asarray(tiles), p))).astype(np.float32)
        X = temp * (E @ TB.T)
        m = X.max(1)
        Ls.append(m + np.log(np.exp(X - m[:, None]).sum(1)))
        Es.append(E)
    return np.stack(Es, 1), np.stack(Ls, 1)


def word_scores(E: np.ndarray, L: np.ndarray, TW: np.ndarray, in_bg: np.ndarray, temp: float = WM.TEMP) -> np.ndarray:
    """-> P (n, K): each word's probability against the background, the mean over palettes. A background word's
    e^x is already in L (word_map's softmax); another word adds its own: e^x / (e^x + e^L) = sigmoid(x - L)."""
    if len(TW) == 0 or len(E) == 0:
        return np.zeros((len(E), len(TW)))
    D = temp * np.einsum("npd,kd->npk", E, TW) - L[:, :, None]
    P = np.where(np.asarray(in_bg)[None, None, :], np.exp(np.minimum(D, 0)), 0.5 * (1 + np.tanh(D / 2)))
    return P.mean(1)


def clean(name) -> str:
    s = " ".join(str(name or "").replace('"', " ").replace("'", " ").split()).strip(" .,;:!?").lower()
    return s


def fps(Z: np.ndarray, k: int, rng) -> list:
    """Farthest-point sampling (cosine) of k rows of unit vectors Z, from a random first row."""
    sel = [int(rng.integers(len(Z)))]
    d = 1 - Z @ Z[sel[0]]
    while len(sel) < min(k, len(Z)):
        j = int(np.argmax(d))
        sel.append(j)
        d = np.minimum(d, 1 - Z @ Z[j])
    return sel


class Words:
    """The background (THINGS + catch-alls, fixed) and the active words' text vectors."""

    def __init__(self, clip, nouns: Path, out: Path):
        self.bg, catch = WM.vocabulary(nouns)
        self.things = [w for w, c in zip(self.bg, catch) if not c]
        self.low = {w.lower(): j for j, w in enumerate(self.bg)}
        self.clip = clip
        self.TB = WM.text_matrix(clip, self.bg, out)

    def vec(self, words: list) -> tuple[np.ndarray, np.ndarray]:
        if not words:
            return np.zeros((0, self.TB.shape[1]), np.float32), np.zeros(0, bool)
        T = np.stack([self.TB[self.low[w.lower()]] if w.lower() in self.low else self.clip.text(w) for w in words])
        return T.astype(np.float32), np.array([w.lower() in self.low for w in words])


# ---------- the namers ----------

def describer(a, out: Path):
    from lenia.config import REPO_ROOT, load
    from lenia.describe import Describer
    from lenia.judge import load_env
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    vc = {**cfg["vlms"][a.vlm], "est_cost_per_call_usd": VLM_EST_USD}
    return Describer(a.vlm, vc, out / "describe_cache.sqlite", max_usd=a.max_vlm_usd)


def ask_vlm(d, tiles: list, vocab: list) -> tuple[list, dict]:
    """-> (16 cleaned answers, call info). Stops the run if the call failed (a resume retries it)."""
    from lenia.describe import Ask
    from lenia.prompts import WORD_NAMER
    text = "\n".join(vocab) if vocab else "(none yet)"
    [ans] = d.ask_many([Ask(WORD_NAMER, [np.asarray(t, np.uint8) for t in tiles], {"vocab": text})], "word namer")
    if not ans.ok:
        sys.exit(f"the namer call failed ({ans.raw[:300]}); re-run the same command to resume and retry it")
    return [clean(ans.data[f"t{i + 1}"]) for i in range(len(tiles))], {"cost": ans.cost, "cached": ans.cached,
                                                                       "usage": ans.usage, "version": ans.version}


def new_words(answers: list, vocab: list) -> list:
    """-> [(word, tile index)]: answers that are not none, not repeats, not in the vocabulary."""
    have, out = {w.lower() for w in vocab}, []
    for i, w in enumerate(answers):
        if w and w != "none" and w not in have:
            have.add(w)
            out.append((w, i))
    return out


def lookup_words(W: Words, E: np.ndarray, L: np.ndarray, vocab: list, k: int) -> list:
    """-> k [(THINGS noun, tile index)]: (world, noun) pairs of the shown worlds, most probable first, skipping nouns
    already in the vocabulary or already taken, so the count always matches the VLM run's."""
    if k <= 0:
        return []
    T, inb = W.vec(W.things)
    P = word_scores(E, L, T, inb)
    have, out = {w.lower() for w in vocab}, []
    for f in np.argsort(-P, axis=None):
        i, j = np.unravel_index(f, P.shape)
        w = W.things[j]
        if w.lower() not in have:
            have.add(w.lower())
            out.append((w, int(i)))
            if len(out) == k:
                break
    return out


def pair_counts(pair: Path) -> dict:
    """-> {iteration: words added} of the paired VLM run's naming calls."""
    return {int(r["it"]): len(r["added"]) for r in (json.loads(x) for x in open(pair / "names.jsonl"))}


# ---------- run ----------

def load_archive(out: Path) -> dict:
    f = out / "archive.npz"
    A = {"words": [], "cell": [], "score": [], "born": [], "tile": {}, "E": {}, "L": {}}
    if f.exists():
        d = np.load(f)
        ids = [str(x) for x in d["ids"]]
        A.update(words=[str(x) for x in d["words"]], cell=[str(x) for x in d["cell"]], score=[float(x) for x in d["score"]],
                 born=[int(x) for x in d["born"]], tile=dict(zip(ids, d["tiles"])), E=dict(zip(ids, d["E"])),
                 L=dict(zip(ids, d["L"])))
    return A


def save_archive(out: Path, A: dict) -> None:
    ids = sorted(A["tile"])
    z = lambda k, shape: np.stack([A[k][i] for i in ids]) if ids else np.zeros(shape, np.float32)  # noqa: E731
    AI.save_npz(out / "archive.npz", words=np.array(A["words"], dtype=str), cell=np.array(A["cell"], dtype=str),
                score=np.array(A["score"], float), born=np.array(A["born"], int), ids=np.array(ids, dtype=str),
                tiles=z("tile", (0, AI.TPX, AI.TPX, 3)).astype(np.uint8), E=z("E", (0, 3, 1)), L=z("L", (0, 3)))


def snapshot(out: Path, A: dict, W: Words, sims: int) -> None:
    held = sorted(set(A["cell"]))
    if not held:
        return
    AI.save_npz(out / "snapshots" / f"pop_{sims}.npz", ids=np.array(held), tiles=np.stack([A["tile"][i] for i in held]),
                Z=np.stack([A["E"][i][0] for i in held]))
    cells = {w: {"world": c, "score": round(float(s), 5), "born_it": b, "things": w.lower() in W.low}
             for w, c, s, b in zip(A["words"], A["cell"], A["score"], A["born"])}
    (out / "snapshots" / f"cells_{sims}.json").write_text(json.dumps(cells, indent=1))


def trim(path: Path, it: int, jsonl: bool = False) -> None:
    """Drop rows of iterations >= it (a resume redoes them)."""
    if not path.exists():
        return
    if jsonl:
        rows = [x for x in path.read_text().splitlines() if x.strip() and json.loads(x)["it"] < it]
        path.write_text("".join(r + "\n" for r in rows))
        return
    rows = list(csv.reader(open(path, newline="")))
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) < it])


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
        if a.grow == "lookup" and not a.pair:
            sys.exit("--grow lookup needs --pair: the VLM run from the same start, whose word counts it replays")
        like = json.loads((Path(a.like) / "state.json").read_text())
        settings = dict(like["settings"])
        for k in ("size", "warmup", "render", "gap", "init", "init_seed"):
            if getattr(a, k) is not None:
                settings[k] = getattr(a, k)
        if a.R is not None:
            settings["R"] = a.R
        st = {"args": {"grow": a.grow, "pair": str(a.pair) if a.pair else None, "clip": a.clip, "vlm": a.vlm,
                       "children": a.children or like["args"]["children"], "budget": a.budget or 6464,
                       "snapshots": a.snapshots, "every": a.every, "temp": WM.TEMP,
                       "nouns": str(a.nouns or Path(a.like) / "things_concepts.tsv")},
              "settings": settings, "like": str(a.like), "it": 0, "sims": 0, "calls": 0, "history": [], "snaps": []}
        if a.grow == "lookup":
            ps = json.loads((Path(a.pair) / "state.json").read_text())
            if ps["settings"].get("init_seed") != settings.get("init_seed"):
                sys.exit(f"--pair started from init seed {ps['settings'].get('init_seed')}, this run from "
                         f"{settings.get('init_seed')}: pair runs from the same start")
    g = st["args"]
    ea = argparse.Namespace(**st["settings"], axes=[])
    if a.sim_batch:
        ea.sim_batch = a.sim_batch
    C, budget, every = g["children"], g["budget"], g["every"]
    snaps = sorted(int(x) for x in str(g["snapshots"]).split(","))
    clip = ClipScorer("fake" if g["clip"] == "fake" else AI.CLIP_MODEL)
    W = Words(clip, Path(g["nouns"]), out)
    A = load_archive(out)
    members = AI.read_members(out) if (out / "members.jsonl").exists() else {}
    for f in ("log.csv", "wins.csv"):
        trim(out / f, st["it"])
    trim(out / "names.jsonl", st["it"], jsonl=True)
    st["history"] = [h for h in st["history"] if h["it"] < st["it"]]
    st["calls"] = sum(1 for _ in open(out / "names.jsonl")) if (out / "names.jsonl").exists() else 0
    counts = pair_counts(Path(g["pair"])) if g["grow"] == "lookup" else None
    d = describer(argparse.Namespace(**{**vars(a), "vlm": g["vlm"]}), out) if g["grow"] == "vlm" else None
    mf, nf = open(out / "members.jsonl", "a"), open(out / "names.jsonl", "a")
    lf, wf = open(out / "log.csv", "a", newline=""), open(out / "wins.csv", "a", newline="")
    log, win = csv.writer(lf), csv.writer(wf)
    if lf.tell() == 0:
        log.writerow(["it", "id", "parent", "parent_cell", "root", "texture", "grid_noise", "cells_won", "best_word", "best_p"])
    if wf.tell() == 0:
        win.writerow(["it", "child", "parent", "parent_cell", "cell", "previous", "old_score", "new_score", "kind"])
    print(f"grow {g['grow']}: {len(W.bg)} background words, naming every {every} iterations, {C} children per "
          f"iteration, budget {budget:,}", file=sys.stderr)
    buf = []                                          # the children since the last naming iteration (the namer's pool)

    def hold(cid: str, src: dict) -> None:
        A["tile"][cid], A["E"][cid], A["L"][cid] = src["tile"], src["E"], src["L"]
        if cid not in members:
            members[cid] = {"id": cid, "it": src["it"], "parent": src["parent"], "root": src["root"], "rule": src["rule"]}
            mf.write(json.dumps(members[cid]) + "\n")

    while st["sims"] < budget:
        it, t0 = st["it"], time.time()
        rng = np.random.default_rng([ea.seed, 719, it])
        if it == 0:
            cands = [(f"s{i:03d}", r, None, None, i) for i, r in enumerate(AI.seed_rules(ea))]
        else:
            occ = [j for j in range(len(A["words"]))]
            if not occ:
                sys.exit("no cells to draw parents from: the namer added no word at iteration 0")
            cands = []
            for n in range(C):
                j = occ[int(rng.integers(len(occ)))]
                p = A["cell"][j]
                cands.append((f"m{it:04d}_{n:02d}", AI.child_of(Rule.from_dict(members[p]["rule"]), rng, ea.mut_scale),
                              p, A["words"][j], members[p]["root"]))
        evs = AI.evaluate([c[1] for c in cands], ea)
        ok = [n for n, e in enumerate(evs) if not (ea.max_texture > 0 and e["texture"] > ea.max_texture)]
        E, L = embed(clip, np.stack([evs[n]["img"] for n in ok]), W.TB) if ok else (np.zeros((0, 3, W.TB.shape[1])),
                                                                                    np.zeros((0, 3)))
        TW, inb = W.vec(A["words"])
        P = word_scores(E, L, TW, inb)
        won = {n: 0 for n in ok}
        n_rep = n_sw = 0
        for k, n in enumerate(ok):
            cid, rule, par, pcell, root = cands[n]
            src = {"tile": evs[n]["img"], "E": E[k], "L": L[k], "it": it, "parent": par, "root": root,
                   "rule": rule.to_dict()}
            buf.append({"id": cid, **src})
            for j in np.nonzero(P[k] > np.array(A["score"]))[0] if len(A["score"]) else []:
                prev = A["cell"][j]
                kind = "refine" if prev == par else "switch"
                win.writerow([it, cid, par or "", pcell or "", A["words"][j], prev, round(A["score"][j], 6),
                              round(float(P[k, j]), 6), kind])
                n_rep += 1
                n_sw += kind == "switch"
                A["cell"][j], A["score"][j] = cid, float(P[k, j])
                won[n] += 1
            if won[n]:
                hold(cid, src)
        for n, (cid, rule, par, pcell, root) in enumerate(cands):
            k = ok.index(n) if n in ok else None
            bj = int(P[k].argmax()) if k is not None and P.shape[1] else None
            log.writerow([it, cid, par or "", pcell or "", root, round(evs[n]["texture"], 4), int(k is None),
                          won.get(n, 0), A["words"][bj] if bj is not None else "",
                          round(float(P[k, bj]), 5) if bj is not None else ""])
        st["sims"] += len(cands)
        added = []
        if counts is not None:                        # lookup: name exactly where the paired VLM run did
            due = it in counts
        else:                                         # only while the new words get at least `every` iterations
            due = it % every == 0 and st["sims"] + every * C <= budget
        if due:
            added = name(st, A, W, buf, d, counts, it, nf, win, hold, a)
        if it % every == 0:
            buf = []
        held = set(A["cell"])
        for i in list(A["tile"]):
            if i not in held:
                del A["tile"][i], A["E"][i], A["L"][i]
        roots = {}
        for c in A["cell"]:
            roots[members[c]["root"]] = roots.get(members[c]["root"], 0) + 1
        h = {"it": it, "sims": st["sims"], "words": len(A["words"]), "worlds": len(held), "lineages": len(roots),
             "top_lineage_share": round(max(roots.values()) / len(A["cell"]), 3) if roots else None,
             "mean_score": round(float(np.mean(A["score"])), 5) if A["score"] else None, "replaced": n_rep,
             "switches": n_sw, "added": len(added), "grid_noise": len(cands) - len(ok), "sec": round(time.time() - t0, 1)}
        st["history"].append(h)
        st["it"] = it + 1
        for s in [s for s in snaps if st["sims"] >= s and str(s) not in st["snaps"]]:
            snapshot(out, A, W, s)
            st["snaps"].append(str(s))
        if it % every == 0 or st["sims"] >= budget:
            for f in (mf, nf, lf, wf):
                f.flush()
            save_archive(out, A)
            tmp = out / "state.tmp.json"
            tmp.write_text(json.dumps(st))
            tmp.replace(out / "state.json")
        print(f"it {it}: {st['sims']:,}/{budget:,} simulations, {h['words']} words held by {h['worlds']} worlds, "
              f"mean score {h['mean_score']}, {n_rep} replaced ({n_sw} switches), +{len(added)} words"
              f"{' (' + ', '.join(added[:8]) + ('...' if len(added) > 8 else '') + ')' if added else ''}, "
              f"{h['grid_noise']} grid-noise, {h['sec']:.0f}s", file=sys.stderr, flush=True)
    for f in (mf, nf, lf, wf):
        f.close()
    progress(a)


def name(st, A, W, buf, d, counts, it, nf, win, hold, a) -> list:
    """One naming call on the children in buf: new words become cells, each filled by the best of the elites and buf."""
    call = st["calls"]
    if len(buf) < SHOW:
        print(f"it {it}: only {len(buf)} worlds to show (need {SHOW}); no naming call", file=sys.stderr)
        return []
    rng = np.random.default_rng([st["settings"]["seed"], 733, it])
    E = np.stack([b["E"] for b in buf])
    L = np.stack([b["L"] for b in buf])
    shown = fps(E[:, 0], SHOW, rng)
    info, answers = {}, None
    if st["args"]["grow"] == "vlm":
        answers, info = ask_vlm(d, [buf[i]["tile"] for i in shown], A["words"])
        new = new_words(answers, A["words"])
    else:
        k = counts.get(it, 0)
        new = lookup_words(W, E[shown], L[shown], A["words"], k)
    added = []
    if new:
        elites = sorted(set(A["cell"]))
        pool = [{"id": i, "tile": A["tile"][i], "E": A["E"][i], "L": A["L"][i]} for i in elites] + buf
        PE, PL = np.stack([p["E"] for p in pool]), np.stack([p["L"] for p in pool])
        TW, inb = W.vec([w for w, _ in new])
        P = word_scores(PE, PL, TW, inb)
        for k, (w, _) in enumerate(new):
            b = int(P[:, k].argmax())
            src = pool[b]
            A["words"].append(w)
            A["cell"].append(src["id"])
            A["score"].append(float(P[b, k]))
            A["born"].append(it)
            if src["id"] not in A["tile"]:
                hold(src["id"], src)
            win.writerow([it, src["id"], "", "", w, "", "", round(float(P[b, k]), 6), "birth"])
            added.append(w)
    nf.write(json.dumps({"call": call, "it": it, "sims": st["sims"], "grow": st["args"]["grow"],
                         "shown": [buf[i]["id"] for i in shown], "answers": answers,
                         "added": [{"word": w, "named_from": buf[i]["id"]} for w, i in new], **info}) + "\n")
    st["calls"] = call + 1
    return added


# ---------- after (arm H) ----------

def after(a) -> None:
    src, out = Path(a.map), Path(a.out)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    from lenia.embed import ClipScorer
    ms = json.loads((src / "state.json").read_text())
    nouns = Path(a.nouns or ms["args"]["nouns"])
    clip = ClipScorer("fake" if a.clip == "fake" else AI.CLIP_MODEL)
    W = Words(clip, nouns, out)
    s = AI.load_set(src, str(a.at))
    ids, tiles = s["ids"], s["tiles"]
    ef = out / "embed.npz"
    if ef.exists() and [str(x) for x in np.load(ef)["ids"]] == ids:
        E, L = np.load(ef)["E"], np.load(ef)["L"]
    else:
        E, L = embed(clip, tiles, W.TB)
        AI.save_npz(ef, ids=np.array(ids), E=E, L=L)
    calls = a.calls if a.calls else len(pair_counts(Path(a.pair))) if a.pair else 20
    d = describer(a, out)
    vocab, entries, rows, left = [], {}, [], list(range(len(ids)))
    for c in range(calls):
        if len(left) < SHOW:
            print(f"call {c}: only {len(left)} worlds left to show; stopping", file=sys.stderr)
            break
        sel = [left[i] for i in fps(E[left, 0], SHOW, np.random.default_rng([0, 757, c]))]
        answers, info = ask_vlm(d, [tiles[i] for i in sel], vocab)
        new = new_words(answers, vocab)
        if new:
            TW, inb = W.vec([w for w, _ in new])
            P = word_scores(E, L, TW, inb)
            for k, (w, _) in enumerate(new):
                b = int(P[:, k].argmax())
                vocab.append(w)
                entries[w] = {"world": ids[b], "score": round(float(P[b, k]), 5), "born_it": c,
                              "things": w.lower() in W.low}
        rows.append({"call": c, "it": c, "shown": [ids[i] for i in sel], "answers": answers,
                     "added": [{"word": w, "named_from": ids[sel[i]]} for w, i in new], **info})
        left = [i for i in left if i not in set(sel)]
        print(f"call {c}: +{len(new)} words ({', '.join(w for w, _ in new[:8])})", file=sys.stderr, flush=True)
    held = sorted({e["world"] for e in entries.values()})
    pos = {i: n for n, i in enumerate(ids)}
    if held:
        AI.save_npz(out / "snapshots" / f"pop_{a.at}.npz", ids=np.array(held),
                    tiles=np.stack([tiles[pos[i]] for i in held]), Z=np.stack([E[pos[i], 0] for i in held]))
    (out / "snapshots" / f"cells_{a.at}.json").write_text(json.dumps(entries, indent=1))
    (out / "names.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "state.json").write_text(json.dumps({"args": {"grow": "after", "map": str(src), "at": a.at, "calls": calls,
                                                         "vlm": a.vlm, "nouns": str(nouns)}, "snaps": [str(a.at)]}))
    spent = d.cache.total_cost()
    print(f"{len(entries)} words on {len(held)} worlds of {src.name} at {a.at:,} simulations; VLM ${spent:.3f} "
          f"-> {out}", file=sys.stderr)


# ---------- progress ----------

def progress(a) -> None:
    out = Path(a.out)
    st = json.loads((out / "state.json").read_text())
    H = st["history"]
    L = [f"# Open-vocabulary word map ({st['args']['grow']}): {out.name}\n",
         f"Settings from {st['like']} (init seed {st['settings'].get('init_seed')}); {st['args']['children']} children "
         f"per iteration; naming every {st['args']['every']} iterations ({st['calls']} calls); {st['sims']:,} of "
         f"{st['args']['budget']:,} simulations; snapshots {', '.join(st['snaps'])}.\n",
         "| iteration | simulations | words | distinct worlds | mean score | replaced | switches | words added | seed lineages "
         "| largest lineage's share |", "|---|---|---|---|---|---|---|---|---|---|"]
    step = max(1, len(H) // 25)
    for h in H[::step] + ([H[-1]] if H and (len(H) - 1) % step else []):
        L.append(f"| {h['it']} | {h['sims']:,} | {h['words']} | {h['worlds']} | {h['mean_score']} | {h['replaced']} | "
                 f"{h['switches']} | {h['added']} | {h['lineages']} | {h['top_lineage_share']} |")
    if (out / "wins.csv").exists():
        R = list(csv.DictReader(open(out / "wins.csv", newline="")))
        born = {r["cell"]: r["child"] for r in R if r["kind"] == "birth"}
        per = {}
        for r in R:
            if r["kind"] in ("refine", "switch"):
                x = per.setdefault(r["cell"], [0, 0])
                x[0] += 1
                x[1] += r["kind"] == "switch"
        A = load_archive(out)
        moved = sum(c != born.get(w) for w, c in zip(A["words"], A["cell"]))
        n_ref = sum(r["kind"] == "refine" for r in R)
        n_sw = sum(r["kind"] == "switch" for r in R)
        L += ["", "## Search toward the words", "",
              f"- {len(A['words'])} words; {sum(w.lower() in {x.lower() for x in WM.vocabulary(Path(st['args']['nouns']))[0]} for w in A['words'])} "
              "of them THINGS nouns.",
              f"- New elites after birth: {n_ref + n_sw} ({n_sw} switches, {n_ref} refinements); per word, "
              f"{(n_ref + n_sw) / max(1, len(A['words'])):.1f}. Words whose elite is no longer the world it was born "
              f"with: {moved} of {len(A['words'])}."]
    if (out / "names.jsonl").exists():
        rows = [json.loads(x) for x in open(out / "names.jsonl")]
        spent = sum(r.get("cost", 0) or 0 for r in rows)
        L += ["", f"## Naming calls ({len(rows)}; VLM ${spent:.3f})", ""]
        L += [f"- call {r['call']} (iteration {r['it']}): +{len(r['added'])}: "
              + ", ".join(x["word"] for x in r["added"]) for r in rows]
    last = max((int(s) for s in st["snaps"]), default=None)
    if last and (out / "snapshots" / f"cells_{last}.json").exists():
        cells = json.loads((out / "snapshots" / f"cells_{last}.json").read_text())
        dd = np.load(out / "snapshots" / f"pop_{last}.npz")
        tiles = dict(zip([str(x) for x in dd["ids"]], dd["tiles"]))
        top = sorted(cells.items(), key=lambda t: -t[1]["score"])[:40]
        sheet([tiles[c["world"]] for _, c in top], [f"{w}\n{c['score']:.3f}" for w, c in top], out / f"sheet_{last}.png")
        L += ["", f"## Archive at {last:,} simulations (sheet `sheet_{last}.png`)", "",
              "- Highest-scoring words: " + ", ".join(f"{w} {c['score']:.3f}" for w, c in top[:25]) + "."]
    (out / "progress.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--like", default=None, help="the ASAL illumination run whose settings and seeds to use")
    r.add_argument("--grow", choices=["vlm", "lookup"], default=None, help="where new words come from")
    r.add_argument("--pair", default=None, help="lookup: the VLM run from the same start (its word count per call)")
    r.add_argument("--nouns", default=None, help="the background; default <like>/things_concepts.tsv")
    r.add_argument("--backend", default="numpy")
    r.add_argument("--clip", default="openai", help="openai (ViT-B/32) or fake (dry runs)")
    r.add_argument("--children", type=int, default=None)
    r.add_argument("--budget", type=int, default=None, help="default 6464; on a resume, extends the run")
    r.add_argument("--snapshots", default="1344,6464")
    r.add_argument("--every", type=int, default=10, help="iterations between naming calls")
    for k in ("size", "warmup", "render", "gap", "init"):
        r.add_argument(f"--{k}", type=int, default=None, help="override (offline dry runs only)")
    r.add_argument("--R", type=float, default=None, help="override (offline dry runs only)")
    r.add_argument("--sim-batch", type=int, default=None, help="worlds simulated together (e.g. 128 on an L4 or A100)")
    r.add_argument("--init-seed", type=int, default=None, help="another draw of the 52 non-founder seeds (5: start 5)")
    f = sub.add_parser("after")
    f.add_argument("--map", required=True, help="a word_map.py run")
    f.add_argument("--at", type=int, default=6464, help="its snapshot (simulations)")
    f.add_argument("--out", required=True)
    f.add_argument("--pair", default=None, help="the VLM run from the same start: as many calls as it made")
    f.add_argument("--calls", type=int, default=None, help="default: the pair's number of calls, else 20")
    f.add_argument("--nouns", default=None)
    f.add_argument("--clip", default="openai")
    for s in (r, f):
        s.add_argument("--vlm", default="gemini-pro", help="configs/lenia.yaml vlms (gemini-pro-or: through OpenRouter; "
                       "fake: dry runs)")
        s.add_argument("--max-vlm-usd", type=float, default=3.0, help="hard cap on this run's VLM spend")
        s.add_argument("--config", default=None)
    g = sub.add_parser("progress")
    g.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "run" and not (Path(a.out) / "state.json").exists() and not (a.like and a.grow):
        sys.exit("a new run needs --like (the ASAL illumination run) and --grow")
    {"run": run, "after": after, "progress": progress}[a.cmd](a)


if __name__ == "__main__":
    main()
