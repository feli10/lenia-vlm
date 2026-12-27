"""Judged word map (12-25; word library, project doc "Judge in the loop (Phase 3b) - design"): word_map.py's fixed-vocabulary
search with one change. A decision model (Jev) has a veto on who holds a word's cell.

In three sentences: in word_map.py a child takes a word's cell whenever CLIP scores it above the holder, and Phase 3 found
that this raises CLIP's score much faster than it makes worlds recognisable. Here CLIP still proposes, but the child must
also win a duel, "which looks more like <word>?", asked of Jev in both orders. The same pairs of worlds (this run's holder
of a word against word_map's, same start and budget) are then put to judges that never steered it: Felix, blind, and Luna.

  python scripts/word_judge.py run --out RUNS/word-judge-s4 --like RUNS/asal-illum-s1 --backend auto            # Colab, ~2 h T4
  python scripts/word_judge.py run --out RUNS/word-judge-i5 --like RUNS/asal-illum-s1 --init-seed 5 --backend auto
  python scripts/word_judge.py progress --out RUNS/word-judge-s4
  python scripts/word_judge.py pairs --out RUNS/judgecheck-6464 --pair 4:RUNS/word-judge-s4:RUNS/word-map-s1 \\
      --pair 5:RUNS/word-judge-i5:RUNS/word-map-i5                       # the pairs and Felix's page (SigLIP2: Colab)
  python scripts/word_judge.py ask --out RUNS/judgecheck-6464 --judge luna [--dry-run]     # held out; about $0.25
  python scripts/word_judge.py ask --out RUNS/judgecheck-6464 --judge jev                  # not held out: agreement only
  python scripts/word_judge.py report --out RUNS/judgecheck-6464         # after felix.json is in that folder
  Offline dry run: python3 tests/test_word_judge.py (fake CLIP and judge, 64 px worlds).

Held from word_map.py (--parents cell): settings, seeds, vocabulary, CLIP score, parents, mutation and its random stream,
6,464 simulations. Iteration 0 is filled by CLIP alone, so both runs start from the same archive. Different:
- Per iteration and cell, the best child by CLIP that beats the holder is the challenger. It goes to Jev if its score is at
  least --floor (0.01, about 18 times an even share of the softmax) or if the cell has been to Jev before; otherwise
  CLIP decides, as in word_map. Below the floor neither world looks like the word (Phase 3: excess per cell 0.05-0.06 on
  the strict check), so a duel there would be paid noise.
- The challenger takes the cell if Jev's mean P(challenger) over the two orders is above 0.5. A failed call keeps the holder.
- --max-duels (64) caps the duels of one iteration (a random subset is asked, the rest keep their holder), so that a holder
  Jev likes but CLIP doesn't can't be challenged without limit. progress reports how often the cap was reached.
- Jev sees the final frame in the original colours at 448 px, as in word_verify.py and cell_verify.py.
Writes <out>: word_map.py's files (snapshots included), plus duels.csv (every duel) and judge_cache.sqlite. A resume redoes the
iterations since the last save; Jev's answers come from the cache.

pairs: words in play from a start = some child reached the floor in either run (a duel or a score >= the floor). That is
symmetric between the runs, unlike picking words by one run's final score. Words whose two holders are the same picture
are ties and are only counted. Felix gets 40 pairs, 20 per start.
Decision rule, set before the run: the judge helps if (1) Felix prefers the judged run's world on his decided pairs, one-sided
sign test p < 0.05, and (2) Luna's share for the judged run is above 0.5 from both starts, with the pooled 95% interval
(bootstrap over words) above 0.5. Felix alone or Luna alone is a hint, not a result: Luna has agreed with Jev more than
either agreed with Felix (11-06 audit). CLIP's and SigLIP2's preferences are reported beside them; CLIP should lose.
From papers: the Innovation Engine (Nguyen et al. 2015, 2016); fooling images as the reason for a second opinion (Nguyen
et al. 2015). Ours: the veto and the paired check.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
from PIL import Image

import asal_illum as AI
import word_map as WM
from lenia import backend
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, BudgetError, Judge, Query, load_env
from lenia.prompts import word_duel_prompt
from lenia.sim import Rule
from vocab_check import embedders
from word_verify import PX, b64png

FLOOR, MAX_DUELS, HUMAN_PER_START, N_BOOT = 0.01, 64, 20, 2000
CALL_USD = (2 * PX * PX / 18 ** 2 + 250) * JEV_USD_PER_TOKEN        # ~1 token per 18 x 18 px, plus the text
DUEL_COLS = ["it", "cell", "child", "parent", "holder", "old_score", "new_score", "p_child_first", "p_child_second",
             "p_child", "verdict"]


def up(t) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(t, np.uint8)).resize((PX, PX), Image.BILINEAR))


def make_judge(name: str, cache: Path, max_usd: float, config=None, quiet: bool = False) -> Judge:
    cfg = load(config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][name], "max_run_usd": max_usd}
    if name != "luna":                                   # Luna keeps its measured cost per call
        jc["est_cost_per_call_usd"] = 0.0 if name == "fake" else CALL_USD
    log = (lambda m: print(m, file=sys.stderr, flush=True) if "WARNING" in m or "failed" in m else None) if quiet else None
    return Judge(name, jc, cache, yes=True, log=log)


def duel(judge: Judge, items: list, desc: str) -> list:
    """items: [(word, a, b)], 448-px pictures -> [(P(a) with a first, P(a) with a second)], None where a call failed."""
    qs = []
    for w, a, b in items:
        pid = word_duel_prompt(w)
        qs += [Query(pid, a, b), Query(pid, b, a)]
    v = judge.judge_many(qs, desc) if qs else []
    return [(v[2 * k].p_first, None if v[2 * k + 1].p_first is None else 1 - v[2 * k + 1].p_first) for k in range(len(items))]


def mean2(p: tuple):
    return None if None in p else (p[0] + p[1]) / 2


def read_duels(out: Path) -> list:
    f = out / "duels.csv"
    return list(csv.DictReader(open(f, newline=""))) if f.exists() else []


# ---------- run ----------

def run(a) -> None:
    out = Path(a.out)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    backend.configure(a.backend)
    from lenia.embed import ClipScorer
    if (out / "state.json").exists():
        st = json.loads((out / "state.json").read_text())
        print(f"resuming {out} at iteration {st['it']} ({st['sims']:,} simulations)", file=sys.stderr)
        if a.budget is not None:
            st["args"]["budget"] = a.budget
    else:
        like = json.loads((Path(a.like) / "state.json").read_text())
        settings = dict(like["settings"])
        for k in ("size", "warmup", "render", "gap", "init", "init_seed", "R"):
            if getattr(a, k) is not None:
                settings[k] = getattr(a, k)
        st = {"args": {"clip": a.clip, "children": a.children or like["args"]["children"], "budget": a.budget or 6464,
                       "snapshots": a.snapshots, "temp": WM.TEMP, "save_every": a.save_every, "parents": "cell",
                       "nouns": str(a.nouns or Path(a.like) / "things_concepts.tsv"), "judge": a.judge,
                       "floor": a.floor, "max_duels": a.max_duels},
              "settings": settings, "like": str(a.like), "it": 0, "sims": 0, "history": [], "snaps": []}
    g = st["args"]
    ea = argparse.Namespace(**st["settings"], axes=[])
    if a.sim_batch:
        ea.sim_batch = a.sim_batch
    words, _ = WM.vocabulary(Path(g["nouns"]))
    V, C, budget = len(words), g["children"], g["budget"]
    snaps = sorted(int(x) for x in str(g["snapshots"]).split(","))
    judge = make_judge(g["judge"], out / "judge_cache.sqlite", a.max_usd, a.config, quiet=True)
    if g["judge"] != "fake" and not judge._key_value():
        sys.exit("TYPESAFE_API_KEY is not set (.env): stopping before any simulation")
    clip = ClipScorer("fake" if g["clip"] == "fake" else AI.CLIP_MODEL)
    T = WM.text_matrix(clip, words, out)
    A = WM.load_archive(out, V)
    members = AI.read_members(out) if (out / "members.jsonl").exists() else {}
    for f in ("log.csv", "wins.csv", "duels.csv"):
        WM.trim_csv(out / f, st["it"])
    at = {w: j for j, w in enumerate(words)}
    judged = np.zeros(V, bool)
    for r in read_duels(out):
        judged[at[r["cell"]]] = True
    mf = open(out / "members.jsonl", "a")
    lf, wf, df = (open(out / f, "a", newline="") for f in ("log.csv", "wins.csv", "duels.csv"))
    log, win, dw = csv.writer(lf), csv.writer(wf), csv.writer(df)
    if lf.tell() == 0:
        log.writerow(["it", "id", "parent", "parent_cell", "root", "texture", "grid_noise", "cells_won", "best_noun", "best_p"])
    if wf.tell() == 0:
        win.writerow(["it", "child", "parent", "parent_cell", "cell", "previous", "old_score", "new_score", "kind"])
    if df.tell() == 0:
        dw.writerow(DUEL_COLS)
    print(f"{V} cells, {C} children per iteration, budget {budget:,}; {g['judge']} decides challengers with CLIP >= "
          f"{g['floor']} (at most {g['max_duels']} duels an iteration)", file=sys.stderr)
    while st["sims"] < budget:
        it, t0 = st["it"], time.time()
        rng = np.random.default_rng([ea.seed, 719, it])            # word_map's stream: same parents, same mutations
        if it == 0:
            cands = [(f"s{i:03d}", r, None, None, i) for i, r in enumerate(AI.seed_rules(ea))]
        else:
            occ = [j for j in range(V) if A["cell"][j]]
            cands = []
            for n in range(C):
                j = occ[int(rng.integers(len(occ)))]
                p = A["cell"][j]
                cands.append((f"m{it:04d}_{n:02d}", AI.child_of(Rule.from_dict(members[p]["rule"]), rng, ea.mut_scale),
                              p, words[j], members[p]["root"]))
        evs = AI.evaluate([c[1] for c in cands], ea)
        ok = [n for n, e in enumerate(evs) if not (ea.max_texture > 0 and e["texture"] > ea.max_texture)]
        P, Z = (WM.scores(clip, np.stack([evs[n]["img"] for n in ok]), T, g["temp"]) if ok else
                (np.zeros((0, V)), np.zeros((0, T.shape[1]), np.float32)))
        take, ask, over, n_yes, n_failed = [], [], 0, 0, 0
        if ok:
            kb = P.argmax(0)                                       # per cell, the best child by CLIP
            sb = P[kb, np.arange(V)]
            chal = np.nonzero(sb > A["score"])[0]
            if it == 0:
                take = list(chal)
            else:
                need = (sb[chal] >= g["floor"]) | judged[chal]
                take, ask = list(chal[~need]), chal[need]
                if len(ask) > g["max_duels"]:
                    over = len(ask) - g["max_duels"]
                    pick = np.random.default_rng([ea.seed, 761, it]).permutation(len(ask))[:g["max_duels"]]
                    ask = ask[np.sort(pick)]
                big = {}
                pic = lambda key, t: big.setdefault(key, up(t))     # noqa: E731
                items = [(words[j], pic(("c", kb[j]), evs[ok[kb[j]]]["img"]), pic(("h", A["cell"][j]), A["tile"][A["cell"][j]]))
                         for j in ask]
                try:
                    ps = duel(judge, items, f"it {it}")
                except BudgetError as e:                           # the last save stands; paid answers are cached
                    sys.exit(f"stopped at iteration {it}: {e}")
                for j, p in zip(ask, ps):
                    m = mean2(p)
                    verdict = "failed" if m is None else "accept" if m > 0.5 else "reject"
                    cid, _, par, _, _ = cands[ok[kb[j]]]
                    dw.writerow([it, words[j], cid, par, A["cell"][j], round(float(A["score"][j]), 6), round(float(sb[j]), 6),
                                 *("" if x is None else round(x, 4) for x in (*p, m)), verdict])
                    judged[j] = True
                    n_yes += verdict == "accept"
                    n_failed += verdict == "failed"
                    if verdict == "accept":
                        take.append(j)
        won = {n: 0 for n in ok}
        n_rep = n_sw = n_first = 0
        for j in sorted(int(x) for x in take):
            k = int(kb[j])
            cid, _, par, pcell, _ = cands[ok[k]]
            prev = A["cell"][j]
            kind = "seed" if par is None else "first" if prev is None else "refine" if prev == par else "switch"
            win.writerow([it, cid, par or "", pcell or "", words[j], prev or "", round(float(A["score"][j]), 6),
                          round(float(sb[j]), 6), kind])
            n_rep += prev is not None
            n_sw += kind == "switch"
            n_first += kind == "first"
            A["cell"][j], A["score"][j] = cid, float(sb[j])
            A["tile"][cid], A["z"][cid] = evs[ok[k]]["img"], Z[k]
            won[ok[k]] += 1
        held = set(A["cell"]) - {None}
        for i in list(A["tile"]):
            if i not in held:
                del A["tile"][i], A["z"][i]
        for n, (cid, rule, par, pcell, root) in enumerate(cands):
            k = ok.index(n) if n in ok else None
            bj = int(P[k].argmax()) if k is not None else None
            log.writerow([it, cid, par or "", pcell or "", root, round(evs[n]["texture"], 4), int(k is None), won.get(n, 0),
                          words[bj] if bj is not None else "", round(float(P[k, bj]), 5) if bj is not None else ""])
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
             "mean_score": round(float(A["score"][filled].mean()), 5) if filled else None, "replaced": n_rep,
             "switches": n_sw, "first": n_first, "grid_noise": len(cands) - len(ok), "duels": len(ask), "accepted": n_yes,
             "failed": n_failed, "over_cap": over, "sec": round(time.time() - t0, 1)}
        st["history"].append(h)
        st["it"] = it + 1
        snap_now = [s for s in snaps if st["sims"] >= s and str(s) not in st["snaps"]]
        if snap_now or st["it"] % g["save_every"] == 0 or st["sims"] >= budget:
            for f in (mf, lf, wf, df):
                f.flush()
            for s in snap_now:
                WM.snapshot(out, A, words, s)
                st["snaps"].append(str(s))
            WM.save_archive(out, A)
            tmp = out / "state.tmp.json"
            tmp.write_text(json.dumps(st))
            tmp.replace(out / "state.json")
        print(f"it {it}: {st['sims']:,}/{budget:,} simulations, {h['worlds']} worlds, mean score {h['mean_score']}, "
              f"{n_rep} replaced, {len(ask)} duels ({n_yes} accepted{f', {n_failed} FAILED' if n_failed else ''}"
              f"{f', {over} over the cap' if over else ''}), judge ${judge.cache.total_cost():.3f}, {h['sec']:.0f}s",
              file=sys.stderr, flush=True)
    for f in (mf, lf, wf, df):
        f.close()
    progress(a)


def progress(a) -> None:
    out = Path(a.out)
    WM.progress(a)
    st = json.loads((out / "state.json").read_text())
    D = [r for r in read_duels(out) if int(r["it"]) < st["it"]]
    done = [r for r in D if r["verdict"] != "failed"]
    H = st["history"]
    L = ["", f"## Duels ({st['args']['judge']}; challengers with CLIP >= {st['args']['floor']})", ""]
    if done:
        ps = np.array([float(r["p_child"]) for r in done])
        flip = np.mean([(float(r["p_child_first"]) > 0.5) != (float(r["p_child_second"]) > 0.5) for r in done])
        gain = np.array([float(r["new_score"]) / max(float(r["old_score"]), 1e-9) for r in done])
        yes = ps > 0.5
        L += [f"- {len(D)} duels on {len({r['cell'] for r in D})} words; challenger accepted {yes.mean():.0%}; failed "
              f"{len(D) - len(done)}.",
              f"- Accepted when CLIP's gain is below x1.25: {yes[gain < 1.25].mean() if (gain < 1.25).any() else 0:.0%}; above "
              f"x2: {yes[gain > 2].mean() if (gain > 2).any() else 0:.0%}. If Jev agreed with CLIP this would rise with the gain.",
              f"- The two orders disagree on the winner in {flip:.0%} of duels; |P - 0.5| below 0.1 in "
              f"{np.mean(np.abs(ps - 0.5) < 0.1):.0%}.",
              f"- The cap on duels was reached in {sum(h['over_cap'] > 0 for h in H)} of {len(H)} iterations "
              f"({sum(h['over_cap'] for h in H)} challengers not asked)."]
    else:
        L.append("- none yet")
    text = "\n".join(L) + "\n"
    with open(out / "progress.md", "a") as f:
        f.write(text)
    print(text)


# ---------- the paired check ----------

def pairs(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pairs.json").exists() and not a.force:
        sys.exit(f"{out}/pairs.json exists (Felix's answers refer to it); --force makes new pairs")
    rng = np.random.default_rng(a.seed)
    catch = {w.lower() for w in WM.CATCH_ALL}
    P, info, tiles = [], [], {}
    for spec in a.pair:
        start, jp, fp = spec.split(":", 2)
        side = {}
        for name, path in (("J", Path(jp)), ("F", Path(fp))):
            s = AI.load_set(path, str(a.set))
            side[name] = (json.loads((path / "snapshots" / f"cells_{a.set}.json").read_text()), dict(zip(s["ids"], s["tiles"])))
        st = json.loads((Path(jp) / "state.json").read_text())
        n0, C = next(h["sims"] for h in st["history"] if h["it"] == 0), st["args"]["children"]
        duelled = {r["cell"] for r in read_duels(Path(jp)) if n0 + C * int(r["it"]) <= a.set}
        fl = st["args"]["floor"]
        (Jc, Jt), (Fc, Ft) = side["J"], side["F"]
        play = [w for w in Jc if w in Fc and w.lower() not in catch and
                (w in duelled or Jc[w]["score"] >= fl or Fc[w]["score"] >= fl)]
        same = 0
        for w in play:
            tj, tf = Jt[Jc[w]["world"]], Ft[Fc[w]["world"]]
            if np.array_equal(tj, tf):
                same += 1
                continue
            kj, kf = f"J{start}|{Jc[w]['world']}", f"F{start}|{Fc[w]['world']}"
            tiles[kj], tiles[kf] = tj, tf
            P.append({"id": f"p{len(P):04d}", "start": start, "word": w, "J": kj, "F": kf, "clip_J": Jc[w]["score"],
                      "clip_F": Fc[w]["score"], "left": "J" if rng.random() < 0.5 else "F"})
        info.append({"start": start, "J": jp, "F": fp, "in_play": len(play), "same_picture": same, "pairs": len(play) - same})
        print(f"start {start}: {len(play)} words in play, {same} with the same picture in both runs, {len(play) - same} pairs",
              file=sys.stderr)
    if not P:
        sys.exit("no pairs: the two runs hold the same picture for every word in play")
    keys = sorted(tiles)
    S = embedders(a.fm, a.device)["siglip2"]
    words = sorted({p["word"] for p in P})
    I, Tx = S.images([tiles[k] for k in keys]), S.texts(words)
    row, col = {k: i for i, k in enumerate(keys)}, {w: i for i, w in enumerate(words)}
    for p in P:
        t = Tx[col[p["word"]]]
        p["siglip_J"], p["siglip_F"] = (round(float(I[row[p[x]]] @ t), 5) for x in ("J", "F"))
    human = []
    for s in sorted({p["start"] for p in P}):                       # one word per picture, so no answer hints at another
        used, got = set(), 0
        ps = [p for p in P if p["start"] == s]
        for j in rng.permutation(len(ps)):
            p = ps[j]
            if got < HUMAN_PER_START and p["J"] not in used and p["F"] not in used:
                used |= {p["J"], p["F"]}
                human.append(p["id"])
                got += 1
    human = [human[j] for j in rng.permutation(len(human))]
    (out / "pairs.json").write_text(json.dumps({"set": a.set, "seed": a.seed, "starts": info, "human": human, "pairs": P}, indent=1))
    AI.save_npz(out / "tiles.npz", keys=np.array(keys), tiles=np.stack([tiles[k] for k in keys]))
    byid = {p["id"]: p for p in P}
    data = [{"id": i, "word": byid[i]["word"], "l": b64png(up(tiles[byid[i][byid[i]["left"]]])),
             "r": b64png(up(tiles[byid[i]["F" if byid[i]["left"] == "J" else "J"]]))} for i in human]
    (out / "blind.html").write_text(PAGE.replace("__SAVEAS__", f"{out.name}/").replace("__KEY__", f"wordjudge-{out.name}-{a.seed}")
                                    .replace("__DATA__", json.dumps(data)))
    print(f"{len(P)} pairs; Felix's page: {len(human)} pairs -> {out / 'blind.html'}")


def ask(a) -> None:
    out = Path(a.out)
    M = json.loads((out / "pairs.json").read_text())
    judge = make_judge(a.judge, out / f"judge_cache-{a.judge}.sqlite", a.max_usd, a.config)
    est = 2 * len(M["pairs"]) * float(judge.cfg.get("est_cost_per_call_usd", 0))
    print(f"{2 * len(M['pairs'])} calls ({len(M['pairs'])} pairs, both orders) on {a.judge}: estimated ${est:.3f} (cap "
          f"--max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        return
    d = np.load(out / "tiles.npz")
    big = {str(k): up(t) for k, t in zip(d["keys"], d["tiles"])}
    ps = duel(judge, [(p["word"], big[p["J"]], big[p["F"]]) for p in M["pairs"]], f"{a.judge} pairs")
    (out / f"answers-{a.judge}.json").write_text(json.dumps({"judge": a.judge, "model": judge.model, "spent_usd": judge.cache.total_cost(),
                                                             "p_J": {p["id"]: mean2(x) for p, x in zip(M["pairs"], ps)}}, indent=1))
    report(a)


def share(v: np.ndarray, rng) -> tuple:
    """Share of pairs won by the judged run (0.5 for an exact tie) with a 95% bootstrap interval over words."""
    b = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(N_BOOT)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def report(a) -> None:
    out = Path(a.out)
    M = json.loads((out / "pairs.json").read_text())
    P = M["pairs"]
    byid = {p["id"]: p for p in P}
    starts = [s["start"] for s in M["starts"]]
    win = lambda d: 1.0 if d > 0 else 0.0 if d < 0 else 0.5        # noqa: E731
    missing = {}
    V = {"CLIP (steered both runs)": {p["id"]: win(p["clip_J"] - p["clip_F"]) for p in P},
         "SigLIP2 (held out)": {p["id"]: win(p["siglip_J"] - p["siglip_F"]) for p in P}}
    for j, lab in (("jev", "Jev (steered the judged run)"), ("luna", "Luna (held out)"), ("fake", "fake")):
        f = out / f"answers-{j}.json"
        if f.exists():
            V[lab] = {i: win(x - 0.5) for i, x in json.loads(f.read_text())["p_J"].items() if x is not None}
            if len(V[lab]) < len(P):
                missing[lab] = len(P) - len(V[lab])
    rng = np.random.default_rng(0)
    L = [f"# Judged word map vs the CLIP-only word map: set {M['set']}, {len(P)} pairs", "",
         "Each pair: one word, its holder in the judged run (J) and in word_map's run from the same start (F). \"Which looks more "
         "like <word>?\" Shares are of pairs won by J; 0.5 = no difference (95% bootstrap over words).", "",
         "| start | words in play | same picture in both | pairs |", "|---|---|---|---|"]
    L += [f"| {s['start']} | {s['in_play']} | {s['same_picture']} | {s['pairs']} |" for s in M["starts"]]
    L += ["", "| who prefers J | pairs answered | " + " | ".join(f"start {s}" for s in starts) + " | pooled |",
          "|---|---|" + "---|" * (len(starts) + 1)]
    stat = {}
    for lab, d in V.items():
        per = {s: np.array([x for i, x in d.items() if byid[i]["start"] == s]) for s in starts}
        cells = [share(per[s], rng) if len(per[s]) else None for s in starts]
        pool = share(np.array(list(d.values())), rng)
        stat[lab] = (cells, pool)
        L.append(f"| {lab} | {len(d)} | " + " | ".join("–" if c is None else f"{c[0]:.2f} ({c[1]:.2f} to {c[2]:.2f})" for c in cells + [pool]) + " |")
    L += [f"\n**{lab}: {n} of {len(P)} pairs have no answer (failed calls).** Re-run its `ask` command: answers so far are "
          "cached, only the failed calls are repeated." for lab, n in missing.items()]
    p_f = None
    fp = out / "felix.json"
    if fp.exists():
        fx = {r["id"]: r for r in json.loads(fp.read_text()) if r.get("pick") and r["id"] in byid}
        dec = {i: (r["pick"] == "left") == (byid[i]["left"] == "J") for i, r in fx.items() if r["pick"] != "neither"}
        k, n = sum(dec.values()), len(dec)
        p_f = sum(comb(n, x) for x in range(k, n + 1)) / 2 ** n if n else 1.0
        L += ["", f"## Felix, blind ({len(fx)} of {len(M['human'])} answered, {len(fx) - n} \"neither\")", "",
              f"- Prefers J on {k} of {n} decided pairs (one-sided sign test p = {p_f:.3f}). By start: "
              + ", ".join(f"{s}: {sum(v for i, v in dec.items() if byid[i]['start'] == s)} of "
                          f"{sum(byid[i]['start'] == s for i in dec)}" for s in starts) + "."]
        for lab, d in V.items():
            c = [i for i in dec if i in d and d[i] != 0.5]
            if c:
                L.append(f"- {lab} agrees with him on {sum((d[i] == 1) == dec[i] for i in c)} of {len(c)}.")
        notes = [(byid[i], r) for i, r in fx.items() if (r.get("note") or "").strip()]
        L += [f"- Note, {p['word']} (start {p['start']}): {r['note'].strip()}" for p, r in notes]
    luna = stat.get("Luna (held out)")
    if p_f is not None and luna:
        ok_l = luna[1][1] > 0.5 and all(c is not None and c[0] > 0.5 for c in luna[0])
        L += ["", "## Decision rule (set before the run)", "",
              f"- Felix prefers J, p < 0.05: {'yes' if p_f < 0.05 else 'no'}. Luna above 0.5 from both starts, pooled interval "
              f"above 0.5: {'yes' if ok_l else 'no'}.",
              f"- **{'The judge in the loop helps.' if p_f < 0.05 and ok_l else 'Not shown: the judge in the loop did not clearly help.'}**"]
    else:
        L += ["", "Decision rule: waiting for " + " and ".join(x for x, miss in (("Felix's answers", p_f is None),
                                                                                    ("Luna's", not luna)) if miss) + "."]
    text = "\n".join(L) + "\n"
    (out / "report.md").write_text(text)
    print(text)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which looks more like it?</title><style>
body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}
main{max-width:980px;margin:auto;padding:16px}
.top{display:flex;justify-content:space-between;align-items:baseline}
.mute{color:#777;font-size:13px}
.w{font-size:24px;font-weight:600;text-align:center;margin:10px 0}
.two{display:flex;gap:12px}
.two button{flex:1;padding:6px;border:3px solid #ccc;border-radius:8px;background:#fff;cursor:pointer}
.two img{width:100%;display:block;border-radius:4px}
button.on{border-color:#2b6cb0!important}
#nb{display:block;margin:12px auto;font-size:16px;padding:9px 16px;border-radius:6px;border:3px solid #ccc;background:#fff;cursor:pointer}
textarea{width:100%;box-sizing:border-box;height:42px;font:inherit}
.bar{display:flex;gap:8px;justify-content:space-between;margin-top:10px}
.bar button{font-size:14px;padding:7px 12px}
</style></head><body><main>
<div class="top"><h3 style="margin:0">Which looks more like it?</h3><span id="prog" class="mute"></span></div>
<p class="mute">Judge only by how it looks, as a person glancing at it would: its shape and structure, not its colours. If neither looks like it, or you can't choose, pick neither. Keys: 1 left, 2 right, 3 neither; the arrow keys go back and forth. Answers stay in this browser until you download them.</p>
<div id="card"></div>
<div class="bar"><button id="prev">&larr; Back</button><button id="dl">Download answers</button><button id="next">Next &rarr;</button></div>
<p class="mute">When you're done: Download answers, then put the file, <code>felix.json</code>, in the folder this page is in (<code>__SAVEAS__</code>).</p>
</main><script>
const P=__DATA__, KEY="__KEY__", O=["left","right","neither"];
let A={}; try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;
const $=x=>document.getElementById(x), save=()=>{try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}};
function render(){
 const p=P[i], a=A[p.id]||{};
 $("prog").textContent=`${i+1} of ${P.length} · ${P.filter(q=>A[q.id]&&A[q.id].pick).length} answered`;
 $("card").innerHTML=`<div class="w"></div><div class="two"><button data-k="0"><img alt="left" src="data:image/png;base64,${p.l}"></button><button data-k="1"><img alt="right" src="data:image/png;base64,${p.r}"></button></div><button id="nb" data-k="2">Neither / can't choose</button><textarea id="note" placeholder="Optional note"></textarea>`;
 document.querySelector(".w").textContent=p.word;
 $("note").value=a.note||""; $("note").oninput=()=>{A[p.id]={...(A[p.id]||{}),note:$("note").value};save()};
 document.querySelectorAll("[data-k]").forEach(b=>{b.classList.toggle("on",a.pick===O[+b.dataset.k]);b.onclick=()=>pick(+b.dataset.k)});
}
function pick(k){const p=P[i];A[p.id]={...(A[p.id]||{}),pick:O[k]};save();if(i<P.length-1)i++;render()}
function go(d){i=Math.max(0,Math.min(P.length-1,i+d));render()}
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA")return;
 if(e.key>="1"&&e.key<="3")pick(+e.key-1);else if(e.key==="ArrowRight")go(1);else if(e.key==="ArrowLeft")go(-1)});
$("prev").onclick=()=>go(-1); $("next").onclick=()=>go(1);
$("dl").onclick=()=>{const o=P.map(p=>({id:p.id,pick:(A[p.id]||{}).pick||null,note:(A[p.id]||{}).note||""}));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{type:"application/json"}));a.download="felix.json";a.click()};
render();
</script></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--like", default=None, help="the ASAL illumination run whose settings and seeds to use")
    r.add_argument("--nouns", default=None, help="default <like>/things_concepts.tsv")
    r.add_argument("--judge", default="jev", help="configs/lenia.yaml judges (fake: dry runs). Not luna: it grades the result")
    r.add_argument("--max-usd", type=float, default=1.5, help="hard cap on this run's judge spend, across resumes")
    r.add_argument("--floor", type=float, default=FLOOR, help="CLIP score from which a challenger goes to the judge")
    r.add_argument("--max-duels", type=int, default=MAX_DUELS, help="most duels in one iteration")
    r.add_argument("--backend", default="numpy")
    r.add_argument("--clip", default="openai", help="openai (ViT-B/32) or fake (dry runs)")
    r.add_argument("--children", type=int, default=None)
    r.add_argument("--budget", type=int, default=None, help="default 6464; on a resume, extends the run")
    r.add_argument("--snapshots", default="1344,6464")
    r.add_argument("--save-every", type=int, default=10)
    for k in ("size", "warmup", "render", "gap", "init"):
        r.add_argument(f"--{k}", type=int, default=None, help="override (offline dry runs only)")
    r.add_argument("--R", type=float, default=None, help="override (offline dry runs only)")
    r.add_argument("--sim-batch", type=int, default=None)
    r.add_argument("--init-seed", type=int, default=None, help="another draw of the 52 non-founder seeds (5: start 5)")
    g = sub.add_parser("progress")
    g.add_argument("--out", required=True)
    b = sub.add_parser("pairs")
    b.add_argument("--out", required=True)
    b.add_argument("--pair", action="append", required=True, help="START:JUDGED_RUN:WORD_MAP_RUN")
    b.add_argument("--set", type=int, default=6464)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--fm", default="real", choices=["real", "fake"])
    b.add_argument("--device", default=None)
    b.add_argument("--force", action="store_true")
    q = sub.add_parser("ask")
    q.add_argument("--out", required=True)
    q.add_argument("--judge", default="luna", choices=["luna", "jev", "fake"])
    q.add_argument("--max-usd", type=float, default=0.5)
    q.add_argument("--dry-run", action="store_true")
    for s in (r, q):
        s.add_argument("--config", default=None)
    c = sub.add_parser("report")
    c.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "run" and a.judge == "luna":
        sys.exit("Luna grades the result, so it can't steer the run")
    if a.cmd == "run" and not a.like and not (Path(a.out) / "state.json").exists():
        sys.exit("--like (the ASAL illumination run) is needed for a new run")
    {"run": run, "progress": progress, "pairs": pairs, "ask": ask, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
