"""Cell verification (12-17; Phase 3 of the word library, project doc "Open vocabulary (Phase 3) - design"): does each
cell's world read as the cell's own word, to a judge that didn't steer the search? One check for every arm, whatever its
vocabulary (THINGS nouns or a VLM's names).

In three sentences: every cell (word -> elite world) of every run at one snapshot gets Jev's word_verify question
(prompts.WORD_PICK) with a menu of its word and three random THINGS nouns, plus "none"; the control asks the same menu
about a world from a common reference pool, so a word that fits any world (a vague VLM name) earns nothing. An arm's
score is its cells verified on their own world minus those picked on the control, summed over cells, with a bootstrap
interval; arms are compared per start and pooled. Felix answers a blind 40 (10 VLM-grown cells, 10 after-the-fact
names, 10 THINGS-word cells, 10 controls), which says whether Jev can judge the VLM's words at all.

  python scripts/cell_verify.py build --out RUNS/cellcheck-6464 --set 6464 --nouns RUNS/asal-illum-s1/things_concepts.tsv \\
      --run G:4:RUNS/word-grow-vlm-s4 --run G:5:RUNS/word-grow-vlm-i5 --run L:4:RUNS/word-grow-look-s4 \\
      --run L:5:RUNS/word-grow-look-i5 --run F:4:RUNS/word-map-s1 --run F:5:RUNS/word-map-i5 \\
      --run H:4:RUNS/word-after-s4 --run H:5:RUNS/word-after-i5          # Colab (CLIP, SigLIP2), a few minutes
  python scripts/cell_verify.py run --out RUNS/cellcheck-6464 --dry-run   # calls and estimated cost
  python scripts/cell_verify.py run --out RUNS/cellcheck-6464             # Jev, ~$0.9; stops at --max-usd (1.5)
  open RUNS/cellcheck-6464/blind.html                                     # Felix: answer, "Download answers", save the
                                                                          #   file as RUNS/cellcheck-6464/felix.json
  python scripts/cell_verify.py report --out RUNS/cellcheck-6464          # -> report.md (also printed after run)
  Offline dry run: build with --fm fake, run with --judge fake.

--distractors hard (12-19, after the first check; ours): the menu's other three nouns are the THINGS nouns the held-out
SigLIP2 ranks highest for the cell's own world (minus the word's 10 nearest nouns in SigLIP2's text space, so a
near-synonym never competes), so the word must be the world's best reading, not just a reading. A run spec may name
another snapshot, PATH@SET: F30:4:RUNS/word-map-s1@30464 is the budget test (the same fixed map at 5x the simulations).

Details (ours unless noted):
- Cells: each run's snapshots/cells_<set>.json and pop_<set>.npz (word_map.py, word_grow.py run and after), minus
  word_map's catch-all words. A word counts as THINGS if it is a THINGS noun (case ignored).
- Menu: the word and 3 random THINGS nouns, never the word's 10 nearest THINGS nouns in CLIP text space, so a VLM
  name never faces its own near-synonym. The same menu for the real question and its control.
- Control pool: --pool worlds drawn equally from the runs' distinct worlds, H runs excluded (H names F's worlds).
  Each cell's control picture is a random pool world other than its own.
- Jev: each question in a shuffled order and its reverse ("none" last), probabilities averaged (as word_verify).
- SigLIP2, held out: is the word in SigLIP2's top 5 among THINGS plus the word, for the real and the control picture.
- Felix: the first order only, blind to arm and to which noun is the cell's.
Measures per run: cells; verified (top choice = the word) on the own world and on the control; excess = the sum over
cells of (own - control), 95% bootstrap over cells; the same split into THINGS and other words; distinct worlds behind
verified cells (synonyms on one world count once); SigLIP2 top-5 own vs control. Comparisons (design doc): X beats Y if
the excess difference has the same sign from both starts and the pooled 95% interval excludes 0. Verifier gate: Jev and
Felix agree on the verdict on >= 70% of his questions on VLM words (G's non-THINGS words and H's).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import asal_illum as AI
import word_map as WM
from vocab_check import embedders, read_nouns, sheet
from word_verify import NONE, PAGE, PX, b64png

N_MENU, NEAR, N_DRAWS = 4, 10, 2000
HUMAN = {"G": 10, "H": 10, "things": 10, "control": 10}
GATE = 0.70


def parse_run(s: str, default_set) -> tuple:
    """ARM:START:PATH, optionally PATH@SET for another snapshot than --set (e.g. F30:4:RUNS/word-map-s1@30464)."""
    arm, start, path = s.split(":", 2)
    path, _, snap = path.partition("@")
    return arm, start, Path(path), int(snap or default_set)


def up(t) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(t, np.uint8)).resize((PX, PX), Image.BILINEAR))


# ---------- build ----------

def build(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "questions.json").exists() and not a.force:
        sys.exit(f"{out}/questions.json exists (Felix's answers refer to it); --force makes new questions")
    rng = np.random.default_rng(a.seed)
    things = read_nouns(Path(a.nouns))
    tlow = {w.lower() for w in things}
    catch = {w.lower() for w in WM.CATCH_ALL}
    runs, items, tiles = [], [], {}
    for spec in a.run:
        arm, start, path, snap = parse_run(spec, a.set)
        lab = f"{arm}{start}"
        cells = json.loads((path / "snapshots" / f"cells_{snap}.json").read_text())
        s = AI.load_set(path, str(snap))
        T = dict(zip(s["ids"], s["tiles"]))
        n = 0
        for w, c in cells.items():
            if w.lower() in catch:
                continue
            tiles.setdefault(f"{lab}|{c['world']}", T[c["world"]])
            items.append({"run": lab, "arm": arm, "start": start, "word": w, "world": f"{lab}|{c['world']}",
                          "score": c["score"], "things": w.lower() in tlow})
            n += 1
        runs.append({"arm": arm, "start": start, "label": lab, "path": str(path), "set": snap, "cells": n})
        print(f"{lab}: {n} cells on {len({i['world'] for i in items if i['run'] == lab})} worlds ({path})", file=sys.stderr)
    src = [r["label"] for r in runs if r["arm"] != "H"]
    per = a.pool // max(1, len(src))
    pool = []
    for lab in src:
        ws = sorted({i["world"] for i in items if i["run"] == lab})
        pool += [ws[j] for j in rng.permutation(len(ws))[:per]]
    E = embedders(a.fm, a.device)
    new = sorted({i["word"] for i in items if not i["things"]})
    clip_t = E["clip"].texts(things)
    clip_n = E["clip"].texts(new) if new else np.zeros((0, clip_t.shape[1]))
    vec = {w.lower(): v for w, v in zip(things + new, np.concatenate([clip_t, clip_n]))}
    S = E["siglip2"]
    allk = sorted(tiles)
    I = S.images([tiles[x] for x in allk])
    st = S.texts(things)
    sn = S.texts(new) if new else np.zeros((0, st.shape[1]))
    svec = {w.lower(): v for w, v in zip(things + new, np.concatenate([st, sn]))}
    pos = {x: n for n, x in enumerate(allk)}
    qs = []
    for k, it in enumerate(items):
        menu = [it["word"]]
        if a.distractors == "hard":           # the world's own best other readings, by held-out SigLIP2
            ban = {things[j].lower() for j in np.argsort(-(st @ svec[it["word"].lower()]))[:NEAR + 1]}
            ban |= {it["word"].lower()}
            for j in np.argsort(-(I[pos[it["world"]]] @ st.T)):
                if len(menu) == N_MENU:
                    break
                if things[j].lower() not in ban and things[j] not in menu:
                    menu.append(things[j])
        else:                                  # random THINGS nouns (the first check, 12-18)
            sim = clip_t @ vec[it["word"].lower()]
            ban = {things[j].lower() for j in np.argsort(-sim)[:NEAR + 1]} | {it["word"].lower()}
            while len(menu) < N_MENU:
                x = things[int(rng.integers(len(things)))]
                if x.lower() not in ban and x not in menu:
                    menu.append(x)
        ctrl = pool[int(rng.integers(len(pool)))]
        while ctrl == it["world"] and len(pool) > 1:
            ctrl = pool[int(rng.integers(len(pool)))]
        order = [menu[j] for j in rng.permutation(N_MENU)]
        for kind, pic in (("real", it["world"]), ("control", ctrl)):
            qs.append({"id": f"{it['run']}-{kind[0]}{k:05d}", "kind": kind, "cell": k, "picture": pic, "menu": menu,
                       "order": order, **{x: it[x] for x in ("run", "arm", "start", "word", "things", "score")},
                       "world": it["world"]})
    keys = sorted({q["picture"] for q in qs})
    Sth = I @ st.T
    for q in qs:
        r = pos[q["picture"]]
        s_w = float(I[r] @ svec[q["word"].lower()])
        q["siglip_rank"] = int((Sth[r] > s_w + 1e-7).sum())
        q["siglip_top5"] = q["siglip_rank"] < 5
    human = human_sample(qs, rng)
    meta = {"set": a.set, "seed": a.seed, "distractors": a.distractors, "nouns": str(a.nouns), "runs": runs,
            "pool": pool, "human": human,
            "questions": qs}
    (out / "questions.json").write_text(json.dumps(meta, indent=1))
    AI.save_npz(out / "tiles.npz", keys=np.array(keys), tiles=np.stack([tiles[x] for x in keys]))
    page(out, meta, {x: tiles[x] for x in keys})
    print(f"{len(qs)} questions ({len(items)} cells, real + control), pool {len(pool)} worlds; Felix's page: "
          f"{len(human)} pictures -> {out / 'blind.html'}")


def human_sample(qs: list, rng) -> list:
    """Felix's ids: real questions on G's non-THINGS words, on H's words, on THINGS words of F or L; controls."""
    groups = {"G": [q for q in qs if q["kind"] == "real" and q["arm"] == "G" and not q["things"]],
              "H": [q for q in qs if q["kind"] == "real" and q["arm"] == "H"],
              "things": [q for q in qs if q["kind"] == "real" and q["arm"][0] in ("F", "L") and q["things"]],
              "control": [q for q in qs if q["kind"] == "control"]}
    ids, used = [], set()
    for g, n in HUMAN.items():
        got = 0
        for j in rng.permutation(len(groups[g])):
            q = groups[g][j]
            if got == n:
                break
            if q["picture"] not in used:            # distinct pictures, so no answer hints at another
                used.add(q["picture"])
                ids.append(q["id"])
                got += 1
    return [ids[j] for j in rng.permutation(len(ids))]


def page(out: Path, meta: dict, tiles: dict) -> None:
    from lenia.prompts import WORD_PICK
    byid = {q["id"]: q for q in meta["questions"]}
    data = [{"id": i, "img": b64png(up(tiles[byid[i]["picture"]])), "options": byid[i]["order"]} for i in meta["human"]]
    question = WORD_PICK.replace(" The picture is {W}.", "")
    html = (PAGE.replace("__QUESTION__", question).replace("__SAVEAS__", f"{out.name}/")
            .replace("__KEY__", f"cellverify-{out.name}-{meta['seed']}").replace("__DATA__", json.dumps(data)))
    (out / "blind.html").write_text(html)


# ---------- run ----------

def run(a) -> None:
    from lenia.config import REPO_ROOT, load
    from lenia.judge import JEV_USD_PER_TOKEN, ChoiceQuery, Judge, load_env
    from lenia.prompts import WORD_PICK, WORD_PICK_NONE, WORD_PICK_NOUN
    out = Path(a.out)
    meta = json.loads((out / "questions.json").read_text())
    qs = meta["questions"]
    n = 2 * len(qs)
    est = n * (PX * PX / 18 ** 2 + 350) * JEV_USD_PER_TOKEN
    print(f"{n} calls ({len(qs)} questions, two option orders); estimated ${est:.3f} on Jev (cap --max-usd {a.max_usd})",
          file=sys.stderr)
    if a.dry_run:
        return
    if a.judge != "fake" and est > a.max_usd:
        sys.exit("estimate exceeds --max-usd; nothing called")
    d = np.load(out / "tiles.npz")
    F = {str(k): up(t) for k, t in zip(d["keys"], d["tiles"])}
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / n, "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "judge_cache.sqlite", yes=True)
    cq = []
    for q in qs:
        for order in (q["order"], q["order"][::-1]):
            opts = {f"n{q['menu'].index(x)}": WORD_PICK_NOUN.replace("{noun}", x) for x in order}
            opts[NONE] = WORD_PICK_NONE
            cq.append(ChoiceQuery(F[q["picture"]], WORD_PICK, opts))
    pr = judge.choose_many(cq, "cell pick")
    ans = []
    for k, q in enumerate(qs):
        got = [p for p in (pr[2 * k], pr[2 * k + 1]) if p is not None]
        name = lambda o: NONE if o == NONE else q["menu"][int(o[1:])]      # noqa: E731
        probs = None if not got else {name(o): float(np.mean([p[o] for p in got])) for o in got[0]}
        ans.append({"id": q["id"], "probs": probs, "tops": [name(max(p, key=p.get)) for p in got]})
    (out / "results.json").write_text(json.dumps({"judge": a.judge, "model": judge.model,
                                                  "snapshots": judge.cache.snapshots(),
                                                  "spent_usd": judge.cache.total_cost(), "answers": ans}, indent=1))
    report(a)


# ---------- report ----------

def boot_sum(d: np.ndarray, rng) -> np.ndarray:
    return np.array([d[rng.integers(len(d), size=len(d))].sum() for _ in range(N_DRAWS)]) if len(d) else np.zeros(N_DRAWS)


def report(a) -> None:
    out = Path(a.out)
    meta = json.loads((out / "questions.json").read_text())
    qs = meta["questions"]
    res = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else None
    top = {}
    if res:
        top = {x["id"]: (None if x["probs"] is None else max(x["probs"], key=x["probs"].get)) for x in res["answers"]}
    cells = {}
    for q in qs:
        c = cells.setdefault((q["run"], q["cell"]), {"run": q["run"], "arm": q["arm"], "start": q["start"],
                                                     "word": q["word"], "things": q["things"], "world": q["world"]})
        c[q["kind"]] = top.get(q["id"]) == q["word"] if top.get(q["id"]) is not None else None
        c[f"sig_{q['kind']}"] = q["siglip_top5"]
    rng = np.random.default_rng(0)
    L = [f"# Cell verification: set {meta['set']} ({len(cells)} cells, {len(qs)} questions)", "",
         "Per cell: Jev's top choice among the cell's word, 3 random THINGS nouns and none, on the cell's world (own) and "
         "on a common pool world (control). Excess = sum over cells of own - control (95% bootstrap over cells).", ""]
    if res:
        L[0] += f"; judge {res['judge']} ({res['model']}), spent ${res['spent_usd']:.4f}"
    L += ["| run | cells | own | control | excess (95%) | per cell | THINGS words: cells, excess | other words: cells, "
          "excess | distinct worlds verified | SigLIP2 top 5, own / control |", "|---|---|---|---|---|---|---|---|---|---|"]
    D, B = {}, {}
    for r in meta["runs"]:
        cs = [c for c in cells.values() if c["run"] == r["label"] and c.get("real") is not None and
              c.get("control") is not None]
        d = np.array([c["real"] - c["control"] for c in cs], float)
        D[r["label"]], B[r["label"]] = d, boot_sum(d, rng)
        lo, hi = np.percentile(B[r["label"]], [2.5, 97.5])
        part = lambda f: (lambda x: f"{len(x)}, {sum(c['real'] - c['control'] for c in x):+d}")(  # noqa: E731
            [c for c in cs if c["things"] == f])
        ver = {c["world"] for c in cs if c["real"]}
        L.append(f"| {r['label']} | {len(cs)} | {sum(c['real'] for c in cs)} | {sum(c['control'] for c in cs)} | "
                 f"{d.sum():+.0f} ({lo:+.0f} to {hi:+.0f}) | {d.mean() if len(d) else 0:+.3f} | {part(True)} | "
                 f"{part(False)} | {len(ver)} | {sum(c['sig_real'] for c in cs)} / {sum(c['sig_control'] for c in cs)} |")
    if res:
        arms = sorted({r["arm"] for r in meta["runs"]})
        starts = sorted({r["start"] for r in meta["runs"]})
        L += ["", "## Comparisons (difference in excess; X beats Y: same sign from every start and the pooled 95% "
              "interval excludes 0)", "", "| X vs Y | " + " | ".join(f"start {s}" for s in starts) + " | pooled | verdict |",
              "|---|" + "---|" * (len(starts) + 2)]
        for x, y in (("G", "L"), ("G", "H"), ("G", "F"), ("L", "F"), ("H", "F"), ("F30", "F")):
            if x not in arms or y not in arms:
                continue
            per, signs, pooled = [], [], np.zeros(N_DRAWS)
            pd = 0.0
            for s in starts:
                if f"{x}{s}" in D and f"{y}{s}" in D:
                    diff = D[f"{x}{s}"].sum() - D[f"{y}{s}"].sum()
                    bs = B[f"{x}{s}"] - B[f"{y}{s}"]
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    per.append(f"{diff:+.0f} ({lo:+.0f} to {hi:+.0f})")
                    signs.append(np.sign(diff))
                    pooled, pd = pooled + bs, pd + diff
                else:
                    per.append("–")
            lo, hi = np.percentile(pooled, [2.5, 97.5])
            same = len(signs) > 1 and len(set(signs)) == 1 and signs[0] != 0
            verdict = (f"{x} beats {y}" if same and lo > 0 else f"{y} beats {x}" if same and hi < 0 else "no difference")
            L.append(f"| {x} vs {y} | " + " | ".join(per) + f" | {pd:+.0f} ({lo:+.0f} to {hi:+.0f}) | {verdict} |")
        L += ["", "Paired on the words both runs hold, same start (excess per word; 95% bootstrap over words): the "
              "fair test of focus (L vs F) and of budget (F30 vs F).", ""]
        for x, y in (("G", "F"), ("L", "F"), ("H", "F"), ("F30", "F")):
            for s in starts:
                cx = {c["word"]: c for c in cells.values() if c["run"] == f"{x}{s}" and c.get("real") is not None
                      and c.get("control") is not None}
                cy = {c["word"]: c for c in cells.values() if c["run"] == f"{y}{s}" and c.get("real") is not None
                      and c.get("control") is not None}
                ws = sorted(set(cx) & set(cy))
                if not ws:
                    continue
                dx = np.array([cx[w]["real"] - cx[w]["control"] for w in ws], float)
                dy = np.array([cy[w]["real"] - cy[w]["control"] for w in ws], float)
                d = dx - dy
                bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(N_DRAWS)]
                L.append(f"- {x}{s} vs {y}{s}, {len(ws)} shared words: {dx.mean():.2f} vs {dy.mean():.2f}, difference "
                         f"{d.mean():+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f})")
        ver = sorted((c for c in cells.values() if c["arm"] == "G" and c.get("real") and not c["things"]),
                     key=lambda c: c["run"])
        L += ["", f"## G's verified words outside THINGS ({len(ver)})", "",
              ", ".join(f"{c['word']} ({c['run']}{'' if not c['control'] else ', control too'})" for c in ver) or "none"]
        try:
            d = np.load(out / "tiles.npz")
            T = dict(zip([str(k) for k in d["keys"]], d["tiles"]))
            sheet([T[c["world"]] for c in ver[:64]], [f"{c['word']}\n{c['run']}" for c in ver[:64]], out / "sheet_G_new.png")
        except Exception as e:                                       # the report stands without the sheet
            L.append(f"(sheet not drawn: {type(e).__name__}: {e})")
    fp = out / "felix.json"
    if fp.exists() and res:
        byid = {q["id"]: q for q in qs}
        fx = {r["id"]: r for r in json.loads(fp.read_text()) if r.get("pick")}
        L += ["", f"## Felix's blind sample ({len(fx)} of {len(meta['human'])} answered)", "",
              "| questions | n | same verdict (the cell's word picked or not) | Felix picks the word | Jev picks the word |",
              "|---|---|---|---|---|"]
        groups = {"VLM words (G outside THINGS, H): the gate": lambda q: q["kind"] == "real" and
                  (q["arm"] == "H" or (q["arm"] == "G" and not q["things"])),
                  "THINGS words (F, L)": lambda q: q["kind"] == "real" and q["arm"][0] in ("F", "L"),
                  "controls": lambda q: q["kind"] == "control", "all": lambda q: True}
        for g, f in groups.items():
            ids = [i for i in fx if i in byid and f(byid[i]) and top.get(i) is not None]
            fv = [fx[i]["pick"] == byid[i]["word"] for i in ids]
            jv = [top[i] == byid[i]["word"] for i in ids]
            agree = np.mean([x == y for x, y in zip(fv, jv)]) if ids else float("nan")
            L.append(f"| {g} | {len(ids)} | {agree:.0%} | {sum(fv)} | {sum(jv)} |")
            if g.endswith("the gate") and ids:
                L.append(f"| gate (>= {GATE:.0%}) | | {'PASS' if agree >= GATE else 'FAIL: rest the comparison on Felix + SigLIP2 and grow his sample'} | | |")
        notes = [(byid[i], r) for i, r in fx.items() if (r.get("note") or "").strip()]
        if notes:
            L += ["", "Felix's notes:", ""] + [f"- {q['run']} {q['kind']} \"{q['word']}\" (picked {r['pick']}): "
                                               f"{r['note'].strip()}" for q, r in notes]
    text = "\n".join(L) + "\n"
    (out / "report.md").write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--run", action="append", required=True, help="ARM:START:PATH, e.g. G:4:RUNS/word-grow-vlm-s4")
    b.add_argument("--set", type=int, default=6464, help="the snapshot (simulations)")
    b.add_argument("--nouns", required=True, help="THINGS (things_concepts.tsv)")
    b.add_argument("--pool", type=int, default=256, help="control pool size")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--fm", default="real", choices=["real", "fake"])
    b.add_argument("--device", default=None)
    b.add_argument("--force", action="store_true")
    b.add_argument("--distractors", default="random", choices=["random", "hard"],
                   help="random THINGS nouns (12-18), or hard: the 3 THINGS nouns SigLIP2 ranks highest for the cell's "
                        "own world, minus the word's 10 nearest nouns (12-19)")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--judge", default="jev")
    r.add_argument("--max-usd", type=float, default=1.5)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--config", default=None)
    g = sub.add_parser("report")
    g.add_argument("--out", required=True)
    a = p.parse_args()
    {"build": build, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
