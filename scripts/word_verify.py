"""Word verification (12-14; Phase 1 of the word library, project doc "Word library - big picture and plan"): does a
world read as the noun an embedder gave it, to a judge that didn't steer the search, and does Jev agree with Felix?

In three sentences: every world of an illumination run's last snapshot gets one question, "which of these does the
picture look most like?", whose menu holds the world's CLIP top noun, its SigLIP2 top noun and random THINGS nouns (four
nouns, shuffled) plus "none of these". A control asks the same question about the same picture with the nouns claimed
for a different world, so the rate at which a claim gets picked can be read against chance. Jev answers every question
in two option orders; Felix answers a blind sample of 40 (30 real, 10 control) on a page made for it, which says whether
Jev can stand in for him.

  python3 scripts/word_verify.py build --run RUNS/asal-illum-s1           # the questions and Felix's page; no calls
  open RUNS/asal-illum-s1/wordcheck/blind.html                            # answer, "Download answers", then save the
                                                                          #   file as RUNS/asal-illum-s1/wordcheck/felix.json
  python3 scripts/word_verify.py run --run RUNS/asal-illum-s1 --dry-run   # number of calls and estimated cost
  python3 scripts/word_verify.py run --run RUNS/asal-illum-s1             # Jev, about $0.05; stops at --max-usd (0.10)
  python3 scripts/word_verify.py report --run RUNS/asal-illum-s1          # (also printed after run) -> report.md
  Offline dry run: build, then run, with --out /tmp/wv-fake, and run with --judge fake.

--sample N on build (12-15): ask about a random N of the set's worlds only (the matched-size comparisons use 256), and
--vocab / --out to check another snapshot (vocab_check --upto writes <run>/vocab-upto<N>).

Colour (12-14, Felix's question; ours): do the picks come from structure or from our palette? The same 512 questions on
the same worlds drawn another way (vocab_check.recolor: gbr and brg swap the colours exactly, mass draws total mass in
gray), each in its own judge cache and results-<render>.json:
  python3 scripts/word_verify.py run --run RUNS/asal-illum-s1 --render gbr     # and brg, mass; about $0.045 each
  python3 scripts/word_verify.py colour --run RUNS/asal-illum-s1               # -> colour.md (also printed after a run)
colour.md compares the renders: Jev's claim rates (real, control); per world, whether a claim survives the swaps
("palette-free": a claim picked in orig, gbr and brg) or the gray mass; which nouns are lost; agreement with Felix's 40
(answered in the original colours) under each criterion; and, where <run>/vocab-<render>/vocab.json exists (Colab,
vocab_check.py --render), how many worlds keep their CLIP / SigLIP2 top noun when redrawn.

Input: <run>/snapshots/pop_<set>.npz (asal_illum.py run) and <run>/vocab/vocab.json (vocab_check.py: each world's CLIP
and SigLIP2 top-5 nouns); the noun list, default <run>/things_concepts.tsv. The set is vocab.json's last set.
Questions (lenia.prompts WORD_PICK): the final frame, upscaled from 224 to 448 px (Jev needs 280-1568 px per side).
- Menu: the claims (CLIP's top noun; SigLIP2's if different) plus random distractors up to four nouns. A distractor is
  never in either top 5 of the world nor, in a control, of the world the claims came from.
- Control: every world again with another world's claims (a fixed derangement): the same null as vocab_check's shuffled
  agreement, which keeps the models' liking for generic nouns.
- Jev: each question in a shuffled order and its reverse ("none" always last); probabilities averaged over the two.
- Felix: 40 worlds (30 real, 10 control), the first order only, blind to which nouns are claims. An optional note per
  picture ("what does it look like to you?") feeds the open vocabulary later.
Measures: per kind (real, control), how often the top choice is CLIP's claim, SigLIP2's claim, a distractor or none;
verified entries = real questions whose top choice is a claim, and their excess over control (paired by world,
bootstrap interval); Jev's option-slot bias and whether its top choice survives reversing the order; on Felix's 40,
Jev-Felix agreement on the top choice and on the verdict "a claim was picked".
Pass, set before the run (ours): Jev can stand in for Felix if their verdicts agree on >= 80% of his 40 questions (at
n = 40 that is +-12 points: a rough check) and Jev's claim rate on real questions beats control (interval above 0).
From papers: THINGS nouns as in Sam's Semantic Recall (Earle et al. 2026); fooling images as the reason to verify
(Nguyen et al. 2015). Ours: the design.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import asal_illum as AI
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, ChoiceQuery, Judge, load_env
from lenia.prompts import WORD_PICK, WORD_PICK_NONE, WORD_PICK_NOUN
from vocab_check import RENDERS, read_nouns, recolor, sheet

N_NOUNS, PX = 4, 448
HUMAN_REAL, HUMAN_CONTROL = 30, 10
NONE = "none"


def out_dir(a) -> Path:
    return Path(a.out) if a.out else Path(a.run) / "wordcheck"


def derangement(n: int, rng) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if n < 2 or not (p == np.arange(n)).any():
            return p


def plan(vocab: dict, nouns: list, seed: int) -> list:
    """-> [{id, world, kind, source, claims {clip, siglip2}, nouns [4], order [4]}], real questions first."""
    rng = np.random.default_rng(seed)
    C, S = vocab["dictionary"]["clip"]["worlds"], vocab["dictionary"]["siglip2"]["worlds"]
    worlds = list(C)
    perm = derangement(len(worlds), rng)
    qs = []
    for kind in ("real", "control"):
        for i, w in enumerate(worlds):
            src = w if kind == "real" else worlds[perm[i]]
            claims = {"clip": C[src][0], "siglip2": S[src][0]}
            menu = list(dict.fromkeys([claims["clip"], claims["siglip2"]]))
            banned = {x.lower() for x in C[w] + S[w] + C[src] + S[src]}
            while len(menu) < N_NOUNS:
                x = nouns[int(rng.integers(len(nouns)))]
                if x.lower() not in banned and x not in menu:
                    menu.append(x)
            qs.append({"id": f"{kind[0]}{i:03d}", "world": w, "kind": kind, "source": src, "claims": claims,
                       "nouns": menu, "order": [menu[j] for j in rng.permutation(N_NOUNS)]})
    return qs


def human_sample(qs: list, seed: int) -> list:
    """Felix's question ids: HUMAN_REAL real and HUMAN_CONTROL control questions on distinct worlds, shuffled."""
    rng = np.random.default_rng(seed + 1)
    worlds = [q["world"] for q in qs if q["kind"] == "real"]
    pick = [worlds[j] for j in rng.permutation(len(worlds))[:HUMAN_REAL + HUMAN_CONTROL]]
    real, ctrl = set(pick[:HUMAN_REAL]), set(pick[HUMAN_REAL:])
    ids = [q["id"] for q in qs if (q["kind"] == "real" and q["world"] in real) or
           (q["kind"] == "control" and q["world"] in ctrl)]
    return [ids[j] for j in rng.permutation(len(ids))]


def frames(run, set_name: str, render: str = "orig") -> dict:
    s = AI.load_set(Path(run), set_name)
    up = lambda t: np.asarray(Image.fromarray(np.asarray(t, np.uint8)).resize((PX, PX), Image.BILINEAR))  # noqa: E731
    return {w: up(t) for w, t in zip(s["ids"], recolor(s["tiles"], render))}


def tag(render: str) -> str:
    """File suffix: none for the original colours (the files of the first run), -<render> otherwise."""
    return "" if render == "orig" else f"-{render}"


def b64png(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------- build ----------

def build(a) -> None:
    out, run = out_dir(a), Path(a.run)
    out.mkdir(parents=True, exist_ok=True)
    qpath = out / "questions.json"
    if qpath.exists() and not a.force:
        meta = json.loads(qpath.read_text())
        print(f"{qpath} exists: kept (Felix's answers refer to it); only the page is rebuilt. --force makes new "
              "questions.", file=sys.stderr)
    else:
        vpath = Path(a.vocab) if a.vocab else run / "vocab" / "vocab.json"
        if not vpath.exists():
            sys.exit(f"{vpath} not found: run vocab_check.py on this run first (Colab, colab/library.ipynb)")
        vocab = json.loads(vpath.read_text())
        nfile = Path(a.nouns) if a.nouns else run / "things_concepts.tsv"
        nouns = read_nouns(nfile)
        if a.sample:
            for m in ("clip", "siglip2"):
                W = vocab["dictionary"][m]["worlds"]
                ks = list(W)
                keep = sorted(np.random.default_rng(a.seed + 7).choice(len(ks), min(a.sample, len(ks)), replace=False))
                vocab["dictionary"][m]["worlds"] = {ks[i]: W[ks[i]] for i in keep}
        qs = plan(vocab, nouns, a.seed)
        meta = {"set": vocab["agreement"]["set"], "seed": a.seed, "nouns_file": nfile.name, "n_nouns": len(nouns),
                "agreed_worlds": [e["world"] for e in vocab["agreement"]["entries"]],
                "human": human_sample(qs, a.seed), "questions": qs}
        qpath.write_text(json.dumps(meta, indent=1))
    F = frames(run, meta["set"])
    byid = {q["id"]: q for q in meta["questions"]}
    data = [{"id": i, "img": b64png(F[byid[i]["world"]]), "options": byid[i]["order"]} for i in meta["human"]]
    question = WORD_PICK.replace(" The picture is {W}.", "")
    assert question != WORD_PICK
    html = (PAGE.replace("__QUESTION__", question).replace("__SAVEAS__", f"{out.parent.name}/{out.name}/")
            .replace("__KEY__", f"wordverify-{meta['set']}-{meta['seed']}").replace("__DATA__", json.dumps(data)))
    (out / "blind.html").write_text(html)
    n_real = sum(q["kind"] == "real" for q in meta["questions"])
    print(f"{len(meta['questions'])} questions ({n_real} real, {len(meta['questions']) - n_real} control) -> {qpath}\n"
          f"Felix's page: {len(data)} pictures -> {out / 'blind.html'}")


# ---------- run ----------

def run(a) -> None:
    out = out_dir(a)
    meta = json.loads((out / "questions.json").read_text())
    qs = meta["questions"]
    n = 2 * len(qs)
    est = n * (PX * PX / 18 ** 2 + 350) * JEV_USD_PER_TOKEN       # ~1 token per 18 x 18 px, plus the text
    print(f"{n} calls ({len(qs)} questions, two option orders, render {a.render}); estimated ${est:.3f} on Jev "
          f"(cap --max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        return
    if a.judge != "fake" and est > a.max_usd:
        sys.exit("estimate exceeds --max-usd; nothing called")
    F = frames(a.run, meta["set"], a.render)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / n,
          "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / f"judge_cache{tag(a.render)}.sqlite", yes=True)
    cq = []
    for q in qs:
        for order in (q["order"], q["order"][::-1]):
            opts = {f"n{q['nouns'].index(x)}": WORD_PICK_NOUN.replace("{noun}", x) for x in order}
            opts[NONE] = WORD_PICK_NONE
            cq.append(ChoiceQuery(F[q["world"]], WORD_PICK, opts))
    pr = judge.choose_many(cq, "word pick")
    ans = []
    for k, q in enumerate(qs):
        name = lambda o: NONE if o == NONE else q["nouns"][int(o[1:])]      # noqa: E731
        got = [(order, p) for order, p in ((q["order"], pr[2 * k]), (q["order"][::-1], pr[2 * k + 1])) if p is not None]
        probs = None if not got else {name(o): float(np.mean([p[o] for _, p in got])) for o in got[0][1]}
        slots = [[p[f"n{q['nouns'].index(x)}"] for x in order] + [p[NONE]] for order, p in got]
        tops = [name(max(p, key=p.get)) for _, p in got]
        ans.append({"id": q["id"], "probs": probs, "slots": slots, "tops": tops})
    res = {"judge": a.judge, "model": judge.model, "render": a.render, "snapshots": judge.cache.snapshots(),
           "spent_usd": judge.cache.total_cost(), "answers": ans}
    (out / f"results{tag(a.render)}.json").write_text(json.dumps(res, indent=1))
    report(a) if a.render == "orig" else colour(a)


# ---------- report ----------

def role(q: dict, noun) -> str:
    if noun is None:
        return "unanswered"
    if noun == NONE:
        return "none"
    r = [k for k, v in q["claims"].items() if v == noun]
    return "+".join(r) if r else "distractor"


def rates(picks: list) -> dict:
    """picks: [(question, noun)] -> shares of the top choice."""
    rs = [role(q, x) for q, x in picks if x is not None]
    n = max(1, len(rs))
    return {"n": len(rs), "claim": sum(r not in ("none", "distractor") for r in rs) / n,
            "clip": sum("clip" in r for r in rs) / n, "siglip2": sum("siglip2" in r for r in rs) / n,
            "distractor": rs.count("distractor") / n, "none": rs.count("none") / n,
            "chance": float(np.mean([len(set(q["claims"].values())) / N_NOUNS for q, x in picks if x is not None]))
            if rs else 0.0}


def claimed(q: dict, noun) -> bool:
    return role(q, noun) not in ("none", "distractor", "unanswered")


def report(a) -> None:
    out = out_dir(a)
    meta = json.loads((out / "questions.json").read_text())
    byid = {q["id"]: q for q in meta["questions"]}
    res = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else None
    fpath = out / "felix.json"
    felix = {r["id"]: r for r in json.loads(fpath.read_text())} if fpath.exists() else {}
    L = [f"# Word verification: set {meta['set']} ({len(meta['questions'])} questions, seed {meta['seed']})", "",
         "Each question: one world's final frame and four nouns (the claims, CLIP's and SigLIP2's top nouns, plus random "
         "THINGS nouns) and \"none\". Control = the same picture with another world's claims. Shares are of the top "
         "choice; chance = the share a uniform pick among the four nouns would give the claims.", ""]
    head = ["| who | kind | n | a claim | CLIP's | SigLIP2's | distractor | none | chance (claim) |",
            "|---|---|---|---|---|---|---|---|---|"]
    row = lambda who, kind, r: (f"| {who} | {kind} | {r['n']} | {r['claim']:.2f} | {r['clip']:.2f} | "  # noqa: E731
                                f"{r['siglip2']:.2f} | {r['distractor']:.2f} | {r['none']:.2f} | {r['chance']:.2f} |")
    jtop = {}
    if res:
        A = {x["id"]: x for x in res["answers"]}
        jtop = {i: (None if x["probs"] is None else max(x["probs"], key=x["probs"].get)) for i, x in A.items()}
        L[0] += f"; judge {res['judge']} ({res['model']}, snapshots {res['snapshots']}), spent ${res['spent_usd']:.4f}"
        L += head
        for kind in ("real", "control"):
            L.append(row("Jev", kind, rates([(q, jtop.get(q["id"])) for q in meta["questions"] if q["kind"] == kind])))
        real = {q["world"]: claimed(q, jtop.get(q["id"])) for q in meta["questions"] if q["kind"] == "real"}
        ctrl = {q["world"]: claimed(q, jtop.get(q["id"])) for q in meta["questions"] if q["kind"] == "control"}
        d = np.array([real[w] - ctrl[w] for w in real if w in ctrl], float)
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)] if len(d) else [0.0]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        signal = lo > 0
        L += ["", f"Real minus control, claim picked (paired by world): {d.mean():+.3f} (95% bootstrap {lo:+.3f} to "
              f"{hi:+.3f}): {'above chance' if signal else 'not distinguishable from chance'}."]
        agreed = set(meta.get("agreed_worlds", []))
        for name, sel in (("CLIP-SigLIP2 agreed", lambda q: q["world"] in agreed),
                          ("not agreed", lambda q: q["world"] not in agreed)):
            r = rates([(q, jtop.get(q["id"])) for q in meta["questions"] if q["kind"] == "real" and sel(q)])
            L.append(f"- Real questions on {name} worlds ({r['n']}): a claim {r['claim']:.2f}, none {r['none']:.2f}.")
        sl = np.array([s for x in res["answers"] for s in x["slots"]])
        flips = [len(set(x["tops"])) > 1 for x in res["answers"] if len(x["tops"]) == 2]
        if len(sl):
            L.append(f"- Option-slot bias, mean P by position (1-4, then none): "
                     + ", ".join(f"{v:.3f}" for v in sl.mean(0)) + f". Top choice changes when the order is reversed "
                     f"on {np.mean(flips):.0%} of questions.")
        ver = [(q, jtop[q["id"]], A[q["id"]]["probs"][jtop[q["id"]]]) for q in meta["questions"]
               if q["kind"] == "real" and claimed(q, jtop.get(q["id"]))]
        ver.sort(key=lambda t: -t[2])
        L += ["", f"## Verified by Jev: {len(ver)} of {sum(q['kind'] == 'real' for q in meta['questions'])} worlds, "
              f"{len({n for _, n, _ in ver})} distinct nouns (sheet: `sheet_verified.png`)", "",
              "; ".join(f"{q['world']} {n} ({role(q, n)}, {p:.2f})" for q, n, p in ver), ""]
        try:
            F = frames(a.run, meta["set"])
            sheet([F[q["world"]] for q, _, _ in ver[:64]], [f"{n}\n{role(q, n)} {p:.2f}" for q, n, p in ver[:64]],
                  out / "sheet_verified.png")
        except Exception as e:                                       # the report stands without the sheet
            L.append(f"(sheet not drawn: {type(e).__name__}: {e})")
    if felix:
        hq = [byid[i] for i in meta["human"]]
        L += ["", f"## Felix's blind sample ({sum(felix.get(q['id'], {}).get('pick') is not None for q in hq)} of "
              f"{len(hq)} answered)", ""] + head
        for kind in ("real", "control"):
            L.append(row("Felix", kind, rates([(q, felix.get(q["id"], {}).get("pick")) for q in hq if q["kind"] == kind])))
            if res:
                L.append(row("Jev, same questions", kind, rates([(q, jtop.get(q["id"])) for q in hq if q["kind"] == kind])))
        if res:
            both = [q for q in hq if felix.get(q["id"], {}).get("pick") is not None and jtop.get(q["id"]) is not None]
            same = sum(felix[q["id"]]["pick"] == jtop[q["id"]] for q in both)
            fv = {q["id"]: claimed(q, felix[q["id"]]["pick"]) for q in both}
            jv = {q["id"]: claimed(q, jtop[q["id"]]) for q in both}
            agree = sum(fv[i] == jv[i] for i in fv)
            n = max(1, len(both))
            cell = lambda f, j: sum(fv[i] == f and jv[i] == j for i in fv)              # noqa: E731
            L += ["", f"- Same top choice: {same}/{len(both)} ({same / n:.0%}).",
                  f"- Same verdict (a claim picked or not): {agree}/{len(both)} ({agree / n:.0%}). Both claim "
                  f"{cell(True, True)}, Jev only {cell(False, True)}, Felix only {cell(True, False)}, neither "
                  f"{cell(False, False)}."]
            if res:
                ok = len(both) >= 30 and agree / n >= 0.8 and signal
                L.append(f"- Pass (verdicts agree on >= 80% of Felix's questions, and Jev's real claim rate beats "
                         f"control): {'YES' if ok else 'NO'}.")
        notes = [(byid[i], r) for i, r in felix.items() if (r.get("note") or "").strip()]
        if notes:
            L += ["", "Felix's notes (what it looks like to him):", ""]
            L += [f"- {q['world']} ({q['kind']}; picked {r.get('pick')}; claims {q['claims']['clip']} / "
                  f"{q['claims']['siglip2']}): {r['note'].strip()}" for q, r in notes]
    elif res:
        L += ["", f"Felix's answers not found ({fpath}); the Jev-Felix comparison is skipped."]
    text = "\n".join(L) + "\n"
    (out / "report.md").write_text(text)
    print(text)


# ---------- colour ----------

def colour(a) -> None:
    out, run = out_dir(a), Path(a.run)
    meta = json.loads((out / "questions.json").read_text())
    Q = meta["questions"]
    byid = {q["id"]: q for q in Q}
    R = {}
    for r in RENDERS:
        f = out / f"results{tag(r)}.json"
        if f.exists():
            ans = json.loads(f.read_text())["answers"]
            R[r] = {x["id"]: (None if x["probs"] is None else max(x["probs"], key=x["probs"].get)) for x in ans}
    if "orig" not in R:
        sys.exit(f"{out}/results.json not found: run the original colours first")
    ok = lambda r, i: claimed(byid[i], R[r].get(i))                                    # noqa: E731
    crit = {f"{r} alone": (lambda i, r=r: ok(r, i)) for r in R}
    if {"gbr", "brg"} <= set(R):
        crit["palette-free (orig, gbr and brg)"] = lambda i: ok("orig", i) and ok("gbr", i) and ok("brg", i)
    if "mass" in R:
        crit["orig and mass"] = lambda i: ok("orig", i) and ok("mass", i)
    L = [f"# Colour check: set {meta['set']}, Jev, renders {', '.join(R)}", "",
         "A claim = the top choice is CLIP's or SigLIP2's noun (the nouns were chosen on the original colours). gbr / brg "
         "swap the colours exactly; mass is total mass in gray. Felix answered in the original colours.", "",
         "| criterion | real | control | real - control | agreement with Felix (n) |", "|---|---|---|---|---|"]
    felix = {}
    if (out / "felix.json").exists():
        felix = {r["id"]: r["pick"] for r in json.loads((out / "felix.json").read_text()) if r.get("pick")}
    for name, f in crit.items():
        real = np.mean([f(q["id"]) for q in Q if q["kind"] == "real"])
        ctrl = np.mean([f(q["id"]) for q in Q if q["kind"] == "control"])
        hs = [i for i in meta["human"] if i in felix]
        ag = np.mean([f(i) == claimed(byid[i], felix[i]) for i in hs]) if hs else float("nan")
        L.append(f"| {name} | {real:.2f} | {ctrl:.2f} | {real - ctrl:+.2f} | {ag:.0%} ({len(hs)}) |")
    if len(R) > 1:
        L += ["", "Nouns Jev accepts in the original colours, by whether they survive each other render "
              "(kept / lost, over real questions):", ""]
        for r in [x for x in R if x != "orig"]:
            kept, lost = {}, {}
            for q in Q:
                if q["kind"] == "real" and ok("orig", q["id"]):
                    n = R["orig"][q["id"]]
                    (kept if ok(r, q["id"]) else lost)[n] = (kept if ok(r, q["id"]) else lost).get(n, 0) + 1
            fmt = lambda d: ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda t: -t[1]))   # noqa: E731
            L += [f"- **{r}:** kept on {sum(kept.values())}, lost on {sum(lost.values())}.",
                  f"  - kept: {fmt(kept)}", f"  - lost: {fmt(lost)}"]
    V = {}
    for r in RENDERS:
        f = run / ("vocab" if r == "orig" else f"vocab-{r}") / "vocab.json"
        if f.exists():
            V[r] = json.loads(f.read_text())["dictionary"]
    if "orig" in V and len(V) > 1:
        L += ["", "## The embedders on redrawn worlds (vocab_check --render)", "",
              "| render | model | top noun unchanged | original top noun still in top 5 | distinct top nouns |",
              "|---|---|---|---|---|"]
        for r in [x for x in V if x != "orig"]:
            for m in ("clip", "siglip2"):
                W0, W1 = V["orig"][m]["worlds"], V[r][m]["worlds"]
                ws = [w for w in W0 if w in W1]
                same = np.mean([W0[w][0] == W1[w][0] for w in ws])
                in5 = np.mean([W0[w][0] in W1[w] for w in ws])
                L.append(f"| {r} | {m} | {same:.2f} | {in5:.2f} | {V[r][m]['covered_nouns']} "
                         f"(orig {V['orig'][m]['covered_nouns']}) |")
        for m in ("clip", "siglip2"):
            stay, go = {}, {}
            swaps = [x for x in ("gbr", "brg") if x in V]
            for w, top in V["orig"][m]["worlds"].items():
                if swaps:
                    d = stay if all(V[x][m]["worlds"].get(w, [None])[0] == top[0] for x in swaps) else go
                    d[top[0]] = d.get(top[0], 0) + 1
            if swaps:
                L.append(f"- {m}, top nouns that stay under both colour swaps: "
                         + ", ".join(f"{k} {v}" for k, v in sorted(stay.items(), key=lambda t: -t[1])[:25])
                         + "; that change: " + ", ".join(f"{k} {v}" for k, v in sorted(go.items(), key=lambda t: -t[1])[:25]))
    text = "\n".join(L) + "\n"
    (out / "colour.md").write_text(text)
    print(text)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>What does it look like?</title><style>
body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}
main{max-width:720px;margin:auto;padding:16px}
.top{display:flex;justify-content:space-between;align-items:baseline}
img{display:block;margin:12px auto;width:448px;max-width:100%;border-radius:6px}
.q{color:#444;font-size:15px;line-height:1.4}
.opts{display:flex;flex-direction:column;gap:6px;margin:10px 0}
.opts button{font-size:16px;padding:9px 12px;text-align:left;border-radius:6px;border:1px solid #bbb;background:#fff;cursor:pointer}
.opts button.on{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
textarea{width:100%;box-sizing:border-box;height:46px;font:inherit}
.bar{display:flex;gap:8px;justify-content:space-between;margin-top:10px}
.bar button{font-size:14px;padding:7px 12px}
.mute{color:#777;font-size:13px}
</style></head><body><main>
<div class="top"><h3 style="margin:0">What does it look like?</h3><span id="prog" class="mute"></span></div>
<p class="q">__QUESTION__</p>
<p class="mute">Keys 1-5 pick an answer and move on; the arrow keys go back and forth. Answers stay in this browser until you download them.</p>
<div id="card"></div>
<div class="bar"><button id="prev">&larr; Back</button><button id="dl">Download answers</button><button id="next">Next &rarr;</button></div>
<p class="mute">When you're done: Download answers, then put the file, <code>felix.json</code>, in the folder this page is in (<code>__SAVEAS__</code>).</p>
</main><script>
const P=__DATA__, KEY="__KEY__";
let A={}; try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}};
const opts=p=>[...p.options,"none"];
function render(){
 const p=P[i], a=A[p.id]||{pick:null,note:""};
 const done=P.filter(q=>A[q.id]&&A[q.id].pick).length;
 document.getElementById("prog").textContent=`${i+1} of ${P.length} · ${done} answered`;
 const bs=opts(p).map((o,k)=>`<button data-k="${k}" class="${a.pick===o?'on':''}">${k+1}. ${o==="none"?"None of these: it doesn't clearly look like any of them":o}</button>`).join("");
 document.getElementById("card").innerHTML=`<img src="data:image/png;base64,${p.img}"><div class="opts">${bs}</div>
  <textarea id="note" placeholder="Optional: what does it look like to you, in a few words?"></textarea>`;
 const n=document.getElementById("note"); n.value=a.note||"";
 n.oninput=()=>{A[p.id]={...(A[p.id]||{pick:null}),note:n.value};save()};
 document.querySelectorAll("[data-k]").forEach(b=>b.onclick=()=>pick(+b.dataset.k));
}
function pick(k){const p=P[i]; A[p.id]={...(A[p.id]||{note:""}),pick:opts(p)[k]}; save(); if(i<P.length-1)i++; render();}
document.addEventListener("keydown",e=>{ if(e.target.tagName==="TEXTAREA")return;
 if(e.key>="1"&&e.key<="5")pick(+e.key-1);
 else if(e.key==="ArrowRight"){i=Math.min(P.length-1,i+1);render()}
 else if(e.key==="ArrowLeft"){i=Math.max(0,i-1);render()}});
document.getElementById("prev").onclick=()=>{i=Math.max(0,i-1);render()};
document.getElementById("next").onclick=()=>{i=Math.min(P.length-1,i+1);render()};
document.getElementById("dl").onclick=()=>{
 const out=P.map(p=>({id:p.id,pick:(A[p.id]||{}).pick||null,note:(A[p.id]||{}).note||""}));
 const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="felix.json"; a.click();};
render();
</script></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("build", "run", "report", "colour"):
        s = sub.add_parser(c)
        s.add_argument("--run", required=True, help="the ASAL illumination run (asal_illum.py run --out)")
        s.add_argument("--out", help="default <run>/wordcheck")
        if c == "build":
            s.add_argument("--vocab", help="default <run>/vocab/vocab.json")
            s.add_argument("--nouns", help="default <run>/things_concepts.tsv")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--force", action="store_true", help="make new questions (Felix's answers no longer match)")
            s.add_argument("--sample", type=int, default=None, help="ask about a random N worlds only")
        if c == "run":
            s.add_argument("--judge", default="jev")
            s.add_argument("--max-usd", type=float, default=0.10)
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--config", default=None)
            s.add_argument("--render", default="orig", choices=RENDERS,
                           help="draw the worlds another way (vocab_check.recolor); results-<render>.json")
    a = p.parse_args()
    {"build": build, "run": run, "report": report, "colour": colour}[a.cmd](a)


if __name__ == "__main__":
    main()
