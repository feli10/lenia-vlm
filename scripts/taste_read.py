"""Do different tastes make Jev pick different worlds? (12-26, ours; step 1 of the project doc "Crowd of tastes - design", after the
personalities in Sam's Picbreeder paper, arXiv 2605.23908.) 100 short tastes ("I like long, curved, worm-like bodies.") are each
asked about the same 60 worlds: would this person choose this world to breed from? All 100 questions go in ONE request per
picture, so the picture is sent and billed once.

  python scripts/taste_read.py ask --dry-run      # what would be asked and the estimated cost; no calls
  python scripts/taste_read.py ask                # Jev, about 7 cents; stops at --max-usd (default 0.25)
  python scripts/taste_read.py ask --judge fake --out /tmp/tr-fake     # offline dry run
  python scripts/taste_read.py cards              # Felix's page of blind cards; no calls. Do these before `report`
  python scripts/taste_read.py report             # no calls; uses labels.json (his cards) if it is there
  python scripts/taste_read.py one                # Jev, about 1 cent: can the single taste of taste_search.py's `one` arm be used? (one())
  python scripts/taste_read.py words              # Jev, about 1 cent: it couldn't, so which stricter wording can? (words())

Worlds (runs/taste-read/key.json): the 40 films Felix labelled for change_ask.py, 18 more drawn at random (seed 20261229) from the
regrown worlds nobody had judged, and the 2 spinners of change_read.py. 40 others are kept unused (`later`) to confirm on.
Requests:
  main    60 worlds x 2: all 100 tastes, five moments. The second time the pictures are mirrored and the questions shuffled,
          so that a taste's agreement with itself is not just the same picture read twice.
  alone   10 tastes x 10 worlds, one question per request: does asking 100 at once change the answers?
  paths   60 worlds, movement tastes only: the five moments with the path of the matter drawn as white lines.
  close   60 worlds, movement tastes only: the five moments, and below them five more only 50 steps apart.
The 26 tastes that reach beyond what these worlds do (71-100) are also asked as "how close does it come?", in case no world fits
and every yes/no answer sits at the bottom, where there would be nothing to climb.

Movement is measured from the simulation without looking for bodies (a body tracker failed on textured worlds): the pattern is
followed from sample to sample (5 steps, Lucas-Kanade) and points on the matter are carried along. On known shifts and turns of
real worlds it was right to about 11% where there is structure to see, and too low on smooth discs. speed: cells moved per 100
steps. turn: degrees the world turned about its middle over the film. outward: spreading (+) or gathering (-). together: 1 when
everything moves the same way. straight: 1 when paths are straight (blank when too little moves).

Marks (ours, written before the run). They say what to do next, they do not kill the idea:
  steady      a taste ranks the 60 worlds alike both times (rank correlation >= 0.5). Hope: at least 50 of 100.
  distinct    a taste's best match among all 100 second readings is itself. Hope: at least half of the steady ones (chance 1%).
  opposites   both tastes of a pair steady, and their rankings run opposite (correlation below 0). Hope: 3 in 4 of those pairs.
  sensible    Felix, blind, picks the world the taste favours on at least 20 of 30 cards (chance 15; 20 has odds of 5%).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import change_read as CR
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, AskQuery, Judge, load_env
from lenia.prompts import (TASTE_ABOUT, TASTE_ABOUT_ONE, TASTE_ASK, TASTE_CLOSE, TASTE_CLOSE_OPTIONS, TASTE_ONE, TASTE_ONE_WORDS, TASTE_OPPOSITES,
                           TASTE_VIEWS, TASTES)

ROOT = REPO_ROOT / "runs" / "taste-read"
FILMS_LABELS = REPO_ROOT / "runs" / "change-read" / "new40" / "labels.json"
IDS = list(TASTES)
REACH = [t for t in IDS if 71 <= t <= 100]
MOVING = [t for t in IDS if t > 100]
MOVE_ASKED = MOVING + [50, 51, 79, 80]            # asked again with paths and with close moments
ALONE_T = [2, 17, 28, 46, 51, 61, 74, 87, 103, 109]                                          # some of each group
ALONE_W = [3, 9, 14, 20, 23, 28, 31, 36, 45, 52]
KNOWN = {109: ("speed", 1), 110: ("speed", -1), 50: ("speed", 1), 51: ("speed", -1), 103: ("turn", 1), 104: ("turn", 1),
         105: ("outward", 1), 106: ("outward", -1), 107: ("together", 1), 108: ("together", -1), 101: ("straight", 1),
         102: ("straight", -1)}                   # taste -> (measure, sign)
STEADY = 0.5


def group(t: int) -> str:
    return "seen" if t <= 70 else "reach" if t <= 100 else "movement"


def tile(frame: np.ndarray, crop, px: int = 304) -> np.ndarray:
    """One moment, cropped to the world (cy, cx, side; the edges wrap) and enlarged as in change_read.py."""
    cy, cx, c = crop
    s = frame.shape[-1]
    lo = s // 2 - c // 2
    a = np.roll(frame, (s // 2 - cy, s // 2 - cx), (-2, -1))[..., lo:lo + c, lo:lo + c]
    return np.asarray(Image.fromarray(np.moveaxis(a, 0, -1)).resize((px, px), Image.BICUBIC))


def two_rows(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.concatenate([top, np.full((CR.GAP, top.shape[1], 3), 90, np.uint8), bottom])


def questions(tastes, close=(), shuffle=None) -> dict:
    q = {f"t{t}": {"type": "noul", "instructions": TASTE_ASK.replace("{T}", TASTES[t])} for t in tastes}
    q.update({f"c{t}": {"type": "choice", "instructions": TASTE_CLOSE.replace("{T}", TASTES[t]),
                        "criteria": dict(TASTE_CLOSE_OPTIONS)} for t in close})
    if shuffle is not None:
        k = list(q)
        random.Random(shuffle).shuffle(k)
        q = {i: q[i] for i in k}
    return q


def plan() -> tuple[list, list]:
    """-> (queries, tags [(set, world n, taste or None)])."""
    d = np.load(ROOT / "films.npz")                 # plain, close: (60, 5, 3, 160, 160); lines: (60, 5, 304, 304), 255 = white
    crops, digits = [w["crop"] for w in json.loads((ROOT / "key.json").read_text())["worlds"]], d["digits"]
    plain, near = ([np.stack([tile(f, c) for f in film]) for film, c in zip(d[k], crops)] for k in ("plain", "close"))
    paths = [np.round(p * (1 - m[..., None] / 255) + m[..., None].astype(float)).astype(np.uint8) for p, m in zip(plain, d["lines"])]
    order, qs, tags = [0, 1, 2, 3, 4], [], []
    about = {v: TASTE_ABOUT.replace("{VIEW}", x) for v, x in TASTE_VIEWS.items()}
    for i in range(len(plain)):
        a = CR.strip(plain[i], digits, order)
        qs += [AskQuery(a, about["plain"], questions(IDS, REACH)),
               AskQuery(CR.strip(plain[i][:, :, ::-1], digits, order), about["plain"], questions(IDS, REACH, shuffle=i)),
               AskQuery(CR.strip(paths[i], digits, order), about["paths"], questions(MOVE_ASKED)),
               AskQuery(two_rows(a, CR.strip(near[i], digits, order)), about["close"], questions(MOVE_ASKED))]
        tags += [("main1", i + 1, None), ("main2", i + 1, None), ("paths", i + 1, None), ("close", i + 1, None)]
    for w in ALONE_W:
        for t in ALONE_T:
            qs.append(AskQuery(CR.strip(plain[w - 1], digits, order), about["plain"], questions([t])))
            tags.append(("alone", w, t))
    return qs, tags


def ask(a) -> None:
    qs, tags = plan()
    est = sum(q.image.shape[0] * q.image.shape[1] / 18 ** 2 + len(json.dumps(q.questions)) / 4 + len(q.about) / 4 + 80
              for q in qs) * JEV_USD_PER_TOKEN                                                # about 4 characters a token
    print(f"{len(qs)} requests, {sum(len(q.questions) for q in qs):,} questions; estimated ${est:.3f} on Jev "
          f"(cap --max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        q = qs[0].questions
        print(json.dumps({"about": qs[0].about, "about, paths": qs[2].about, "about, close": qs[3].about,
                          "questions per picture": len(q), "first": q["t1"], "a closeness question": q["c71"]}, indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / len(qs), "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "ask_cache.sqlite", yes=True)
    res = judge.ask_many(qs, "taste")
    (out / "results.json").write_text(json.dumps({
        "judge": a.judge, "model": judge.model, "snapshots": judge.cache.snapshots(), "spent_usd": judge.cache.total_cost(),
        "answers": [{"set": s, "n": n, "taste": t, "answers": x} for (s, n, t), x in zip(tags, res)]}))
    bad = sum(x is None for x in res)
    print(f"Done: {len(qs) - bad} of {len(qs)} requests answered, spent ${judge.cache.total_cost():.4f}. Saved to {out / 'results.json'}."
          "\nNothing about the answers is printed here, so that the cards stay blind. Next: cards.")


# ---------- reading the answers ----------

def ranks(x) -> np.ndarray:
    x = np.asarray(x, float)
    u, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - (c - 1) / 2)[inv.reshape(-1)]


def rho(x, y) -> float:
    """Rank correlation; 0 when one of them never varies."""
    a, b = ranks(x), ranks(y)
    a, b = a - a.mean(), b - b.mean()
    n = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / n) if n > 0 else 0.0


def auc(p, n) -> float:
    p, n = np.array(p, float)[:, None], np.array(n, float)[None]
    return float((p > n).mean() + 0.5 * (p == n).mean()) if p.size and n.size else float("nan")


def table(out: Path):
    """-> (raw results, worlds used, scores {set: {taste: array over worlds}}, closeness {set: {taste: array}})."""
    res = json.loads((out / "results.json").read_text())
    A = {(x["set"], x["n"], x["taste"]): x["answers"] for x in res["answers"] if x["answers"]}
    worlds = [k["n"] for k in json.loads((ROOT / "key.json").read_text())["worlds"]
              if all((s, k["n"], None) in A for s in ("main1", "main2", "paths", "close"))]
    P = {s: {t: np.array([A[(s, w, None)][f"t{t}"] for w in worlds]) for t in (IDS if s.startswith("main") else MOVE_ASKED)}
         for s in ("main1", "main2", "paths", "close")}
    val = {o: i for i, o in enumerate(TASTE_CLOSE_OPTIONS)}
    Q = {s: {t: np.array([sum(p * val[o] for o, p in A[(s, w, None)][f"c{t}"].items()) for w in worlds]) for t in REACH}
         for s in ("main1", "main2")}
    return res, A, worlds, P, Q


def cards(a) -> None:
    """30 cards from steady tastes: the taste's favourite world against the favourite of another steady taste. 5 come back."""
    out = Path(a.out)
    _, _, worlds, P, _ = table(out)
    rng = random.Random(20261230)
    mean = {t: (P["main1"][t] + P["main2"][t]) / 2 for t in IDS}
    ok = [t for t in IDS if rho(P["main1"][t], P["main2"][t]) >= STEADY]
    if len(ok) < 10:
        print(f"Only {len(ok)} of {len(IDS)} tastes are steady: too few for cards. Run `report`.")
        return
    fav = {t: worlds[max(range(len(worlds)), key=lambda i: (mean[t][i], rng.random()))] for t in ok}
    want = {"seen": 18, "reach": 7, "movement": 5}
    chosen = []
    for g, n in want.items():
        pool = [t for t in ok if group(t) == g]
        chosen += rng.sample(pool, min(n, len(pool)))
    left = [t for t in ok if t not in chosen]
    rng.shuffle(left)
    chosen += left[:30 - len(chosen)]
    opp = {x: y for p in TASTE_OPPOSITES for x, y in (p, p[::-1])}
    deck = []
    for t in chosen:
        other = [o for o in ok if o != t and fav[o] != fav[t] and opp.get(t) != o]
        if other:
            deck.append([t, fav[t], fav[rng.choice(other)]])
    rng.shuffle(deck)
    side = [i % 2 == 0 for i in range(len(deck))]                              # the favourite is on the left in exactly half
    rng.shuffle(side)
    deck = [dict(card=i + 1, taste=t, left=x if s else y, right=y if s else x, favourite="left" if s else "right")
            for i, ((t, x, y), s) in enumerate(zip(deck, side))]
    again = [dict(d, card=len(deck) + 1 + i, repeat=d["card"], left=d["right"], right=d["left"],
                  favourite="right" if d["favourite"] == "left" else "left") for i, d in enumerate(rng.sample(deck, min(5, len(deck))))]
    (out / "cards_key.json").write_text(json.dumps(deck + again, indent=1))
    loops = json.loads((ROOT / "loops.json").read_text())
    use = sorted({d[s] for d in deck + again for s in ("left", "right")})
    page = PAGE.replace("/*CARDS*/", json.dumps([[TASTES[d["taste"]], d["left"], d["right"]] for d in deck + again])).replace(
        "/*LOOPS*/", json.dumps({w: loops[w - 1] for w in use}))
    (out / "cards.html").write_text(page)
    print(f"{len(deck)} cards and {len(again)} repeats from {len(ok)} steady tastes. Open {out / 'cards.html'}.\n"
          "The answers are in cards_key.json: don't open it before the cards are done.")


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which would they pick?</title>
<style>body{font:17px/1.5 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:20px;background:#fff;color:#111}
h1{font-size:18px;font-weight:600;margin:0 0 4px}#t{font-size:23px;margin:14px 0;min-height:68px}.p{display:flex;gap:16px}
.p button{flex:1;padding:8px;border:2px solid #bbb;border-radius:10px;background:#fff;color:#111;font:inherit;cursor:pointer}.p button:hover,.p button:focus-visible{border-color:#1560bd}
.p button.on{border-color:#1560bd;background:#e8f1fc}.p img{width:100%;display:block;border-radius:6px;background:#000}
.n{display:flex;gap:10px;margin:14px 0}.n button{padding:8px 14px;font:inherit}#o{width:100%;box-sizing:border-box;font:15px monospace}
@media(prefers-color-scheme:dark){body{background:#181818;color:#eee}.p button{background:#222;color:#eee;border-color:#555}.p button.on{background:#16304d}}</style>
<h1 id="c"></h1><div>Judge only by the taste, not by which world you like.</div><div id="t"></div>
<div class="p"><button id="a"><img id="ia" alt="world on the left"><span>Left (key 1)</span></button><button id="b"><img id="ib" alt="world on the right"><span>Right (key 2)</span></button></div>
<div class="n"><button id="x">Can't tell (key 0)</button><button id="k">Back</button></div>
<div id="d" hidden><p>Done. Copy this and paste it in the chat:</p><textarea id="o" rows="4" readonly></textarea><button id="cp">Copy</button></div>
<script>
const D=/*CARDS*/,W=/*LOOPS*/,$=i=>document.getElementById(i);let i=0,R=Array(D.length).fill("");
try{const s=JSON.parse(localStorage.getItem("taste-cards")||"null");if(s&&s.length===D.length){R=s;i=Math.max(0,R.indexOf(""));if(!R.includes(""))i=D.length-1}}catch(e){}
function show(){$("c").textContent="Card "+(i+1)+" of "+D.length;$("t").textContent="\\u201C"+D[i][0]+"\\u201D Which world would this person pick?";
for(const [q,j] of [["a",1],["b",2]]){$("i"+q).src="data:image/webp;base64,"+W[D[i][j]];$(q).classList.toggle("on",R[i]===(q==="a"?"L":"R"))}
const f=!R.includes("");$("d").hidden=!f;if(f)$("o").value="Taste cards: "+R.map((r,j)=>(j+1)+r).join(" ")}
function set(v){R[i]=v;try{localStorage.setItem("taste-cards",JSON.stringify(R))}catch(e){}if(i<D.length-1)i++;show()}
$("a").onclick=()=>set("L");$("b").onclick=()=>set("R");$("x").onclick=()=>set("?");$("k").onclick=()=>{if(i)i--;show()};
$("cp").onclick=()=>{$("o").select();document.execCommand("copy")};
addEventListener("keydown",e=>{if(e.key==="1")set("L");if(e.key==="2")set("R");if(e.key==="0")set("?")});show();
</script>"""


def report(a) -> None:
    out = Path(a.out)
    res, A, worlds, P, Q = table(out)
    key = {k["n"]: k for k in json.loads((ROOT / "key.json").read_text())["worlds"]}
    one, two = P["main1"], P["main2"]
    R = np.array([[rho(one[i], two[j]) for j in IDS] for i in IDS])
    self_, ix = np.diag(R), {t: i for i, t in enumerate(IDS)}
    steady = [t for t in IDS if self_[ix[t]] >= STEADY]
    off = R[~np.eye(len(IDS), dtype=bool)]
    best = [t for t in IDS if R[ix[t]].argmax() == ix[t]]
    mean = {t: (one[t] + two[t]) / 2 for t in IDS}
    fav = {t: worlds[int(mean[t].argmax())] for t in IDS}
    many = max(set(fav.values()), key=list(fav.values()).count)
    ev = np.clip(np.linalg.eigvalsh((R + R.T) / 2), 0, None)
    L = [f"# Do tastes change what Jev picks? (taste_read.py; judge {res['judge']}, model {res['model']}, snapshots {res['snapshots']}, "
         f"spent ${res['spent_usd']:.4f})", "", f"{len(worlds)} of {len(key)} worlds have every answer. Agreement is rank correlation: "
         "1 = the same order, 0 = unrelated, -1 = the opposite order.", "",
         "## The four marks", "", "| mark | result | hoped for |", "|---|---|---|",
         f"| steady tastes | {len(steady)} of {len(IDS)} | 50 or more |",
         f"| of those, its own best match | {sum(t in best for t in steady)} of {len(steady)} (chance about 1%) | at least half |"]
    pairs = [(x, y, (R[ix[x], ix[y]] + R[ix[y], ix[x]]) / 2) for x, y in TASTE_OPPOSITES]
    use = [p for p in pairs if p[0] in steady and p[1] in steady]
    L.append(f"| opposites run opposite | {sum(p[2] < 0 for p in use)} of {len(use)} pairs where both are steady | 3 in 4 |")
    lab = json.loads((out / "labels.json").read_text())["answers"] if (out / "labels.json").exists() else None
    if lab:
        ck = json.loads((out / "cards_key.json").read_text())
        said = {c["card"]: {"L": "left", "R": "right"}.get(lab[str(c["card"])]) for c in ck}
        main = [c for c in ck if "repeat" not in c]
        dec = [c for c in main if said[c["card"]]]
        hit = lambda cs: sum(said[c["card"]] == c["favourite"] for c in cs)                   # noqa: E731
        rep = [c for c in ck if "repeat" in c]
        first = {c["card"]: c for c in main}
        same = sum((said[c["card"]] == c["favourite"]) == (said[c["repeat"]] == first[c["repeat"]]["favourite"]) for c in rep)
        L.append(f"| Felix picks the taste's favourite | {hit(dec)} of {len(main)} cards ({len(main) - len(dec)} can't tell) | 20 of 30 |")
        L += ["", "By group: " + ", ".join(f"{g} {hit([c for c in dec if group(c['taste']) == g])} of "
                                           f"{sum(group(c['taste']) == g for c in main)}" for g in ("seen", "reach", "movement"))
              + f". Felix answered {same} of {len(rep)} repeated cards the same way."]
    else:
        L.append("| Felix picks the taste's favourite | cards not done | 20 of 30 |")
    L += ["", "## Steady, and different from each other?", "",
          "| tastes | how many | with itself (middle value) | with other tastes (average) | steady | own best match |", "|---|---|---|---|---|---|"]
    for g in ("seen", "reach", "movement", "all"):
        T = [t for t in IDS if g in (group(t), "all")]
        o = np.mean([R[ix[t], [j for j in range(len(IDS)) if j != ix[t]]].mean() for t in T])
        L.append(f"| {g} | {len(T)} | {np.median(self_[[ix[t] for t in T]]):.2f} | {o:.2f} | {sum(t in steady for t in T)} | {sum(t in best for t in T)} |")
    L += ["", f"- Favourite worlds: {len(set(fav.values()))} different ones among {len(IDS)} tastes; the most popular (world {many}) is the "
          f"favourite of {list(fav.values()).count(many)}.",
          f"- Effective number of different tastes: {ev.sum() ** 2 / (ev ** 2).sum():.1f} (1 = everybody agrees).",
          f"- Average agreement between two different tastes: {off.mean():.2f}. Highest pairs among steady tastes (near-duplicates):"]
    dup = sorted(((R[ix[x], ix[y]] + R[ix[y], ix[x]]) / 2, x, y) for i, x in enumerate(steady) for y in steady[i + 1:])[::-1][:12]
    L += [f"  - {r:.2f}: {x} \"{TASTES[x]}\" and {y} \"{TASTES[y]}\"" for r, x, y in dup]
    L += ["", "## Opposites", "", "| pair | agreement | each with itself |", "|---|---|---|"]
    L += [f"| {x} / {y}: {TASTES[x]} / {TASTES[y]} | {r:+.2f} | {self_[ix[x]]:.2f}, {self_[ix[y]]:.2f} |" for x, y, r in sorted(pairs, key=lambda p: p[2])]
    L += ["", "## Known answers", ""]
    if FILMS_LABELS.exists():
        F = {int(n): set(v) for n, v in json.loads(FILMS_LABELS.read_text())["labels"].items()}
        L += ["Ranking: how often a film Felix ticked scores above one he didn't (0.5 = guessing, 1 = perfect). His 40 films.", "",
              "| taste | Felix ticked | films | ranking |", "|---|---|---|---|"]
        for t, b, yes in ((46, "breaks", True), (47, "breaks", True), (66, "breaks", True), (48, "joins", True), (67, "joins", True),
                          (51, "still", True), (50, "still", False), (109, "still", False)):
            p = [mean[t][i] for i, w in enumerate(worlds) if w in F and (b in F[w]) == yes]
            n = [mean[t][i] for i, w in enumerate(worlds) if w in F and (b in F[w]) != yes]
            L.append(f"| {t} {TASTES[t]} | {'' if yes else 'not '}{b} | {len(p)} of {len(p) + len(n)} | {auc(p, n):.2f} |")
    L += ["", "Movement: agreement with what the simulation did (higher is better; the sign is already turned for tastes that want less).", "",
          "| taste | measure | five moments | with paths | with close moments |", "|---|---|---|---|---|"]
    tot = {"main": [], "paths": [], "close": []}
    for t, (m, sg) in KNOWN.items():
        i = [j for j, w in enumerate(worlds) if key[w]["movement"][m] is not None]
        y = [sg * key[worlds[j]]["movement"][m] for j in i]
        r = {"main": rho(mean[t][i], y), "paths": rho(P["paths"][t][i], y), "close": rho(P["close"][t][i], y)}
        for v in tot:
            tot[v].append(r[v])
        L.append(f"| {t} {TASTES[t]} | {m} | {r['main']:+.2f} | {r['paths']:+.2f} | {r['close']:+.2f} |")
    L += [f"| average | | {np.mean(tot['main']):+.2f} | {np.mean(tot['paths']):+.2f} | {np.mean(tot['close']):+.2f} |", "",
          "## Asking 100 at once against asking one", ""]
    pairs_ = [(A[("alone", w, t)][f"t{t}"], A[("main1", w, None)][f"t{t}"], A[("main2", w, None)][f"t{t}"])
              for w in ALONE_W for t in ALONE_T if w in worlds and ("alone", w, t) in A]
    x = np.array(pairs_)
    L += [f"{len(x)} answers: alone and together differ by {np.abs(x[:, 0] - x[:, 1]).mean():.3f} on average (same picture); the two readings of "
          f"the main set differ by {np.abs(x[:, 1] - x[:, 2]).mean():.3f} (mirrored picture). Agreement alone against together: {rho(x[:, 0], x[:, 1]):.2f}.", "",
          "## Tastes no world may fit (71-100): choose or how close?", ""]
    cs = {t: rho(Q["main1"][t], Q["main2"][t]) for t in REACH}
    L += [f"Steady when asked \"would they choose it\": {sum(t in steady for t in REACH)} of {len(REACH)} (middle value {np.median([self_[ix[t]] for t in REACH]):.2f}). "
          f"Asked \"how close does it come\": {sum(v >= STEADY for v in cs.values())} of {len(REACH)} (middle value {np.median(list(cs.values())):.2f}).", "",
          "## Every taste", "", "| taste | with itself | own best match | highest answer | average answer | favourite world | how close, with itself |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {t} {TASTES[t]} | {self_[ix[t]]:.2f}{'' if t in steady else ' (not steady)'} | {'yes' if t in best else 'no'} | {mean[t].max():.2f} | "
          f"{mean[t].mean():.2f} | {fav[t]} | {f'{cs[t]:.2f}' if t in cs else ''} |" for t in IDS]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def one(a) -> None:
    """The `one` arm of taste_search.py gives every agent the taste TASTE_ONE ("interesting as artificial life"). It was never read in step 1. If
    Jev can't use it, that arm picks at random in disguise and beating it means nothing. Same 60 worlds, plain and mirrored, 120 requests.
    Marks (ours, before the run): it ranks the worlds alike both times (>= 0.8; the 100 tastes: 0.67 to 0.98), and shown the same 8 random
    worlds twice it picks the same one at least as often as the lower quarter of the 100 tastes do."""
    out = Path(a.out)
    d = np.load(ROOT / "films.npz")
    key = json.loads((ROOT / "key.json").read_text())["worlds"]
    about = TASTE_ABOUT_ONE.replace("{VIEW}", TASTE_VIEWS["plain"])
    q = {"t0": {"type": "noul", "instructions": TASTE_ASK.replace("{T}", TASTE_ONE)}}
    qs = []
    for film, w in zip(d["plain"], key):
        t = np.stack([tile(f, w["crop"]) for f in film])
        qs += [AskQuery(CR.strip(x, d["digits"], [0, 1, 2, 3, 4]), about, q) for x in (t, t[:, :, ::-1])]
    usd = 7.5e-5                                                     # measured in step 1: one question about one picture
    print(f"{len(qs)} requests, estimated ${len(qs) * usd:.3f} on Jev (cap --max-usd {min(a.max_usd, 0.05)})", file=sys.stderr)
    if a.dry_run:
        print(json.dumps({"about": about, "question": q["t0"]}, indent=1))
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    judge = Judge(a.judge, {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": usd * (a.judge != "fake"),
                            "max_run_usd": min(a.max_usd, 0.05)}, out / "one_cache.sqlite", yes=True)
    r = judge.ask_many(qs, "one taste")
    if any(x is None for x in r):
        sys.exit(f"{sum(x is None for x in r)} requests failed: run the same command again, the others are cached")
    p = np.array([x["t0"] for x in r]).reshape(-1, 2).T
    (out / "one.json").write_text(json.dumps({"judge": a.judge, "model": judge.model, "spent_usd": judge.cache.total_cost(), "taste": TASTE_ONE,
                                              "about": about, "answers": p.tolist()}))
    rng = np.random.default_rng(0)
    litters = [rng.choice(len(key), 8, replace=False) for _ in range(2000)]

    def again(x, y) -> float:
        """How often the best of 8 is the same world both times (equals: a random one)."""
        jit = rng.random((2, len(x))) * 1e-6
        return float(np.mean([(x[i] + jit[0][i]).argmax() == (y[i] + jit[1][i]).argmax() for i in litters]))
    L = [f"# Can Jev use the single taste? ({judge.model}, ${judge.cache.total_cost():.4f})", "", f"\"{TASTE_ONE}\"", "",
         f"- Ranks the 60 worlds alike both times: {rho(p[0], p[1]):.2f} (needed: 0.8).",
         f"- Picks the same one of 8 worlds twice: {again(p[0], p[1]):.2f} (chance 0.12)."]
    if (Path(ROOT) / "results.json").exists():
        P = table(ROOT)[3]
        rep = np.array([again(P["main1"][t], P["main2"][t]) for t in IDS])
        m = p.mean(0)
        near = sorted(((rho(m, (P["main1"][t] + P["main2"][t]) / 2), t) for t in IDS), reverse=True)
        L += [f"  The 100 tastes: lower quarter {np.percentile(rep, 25):.2f}, middle {np.median(rep):.2f}. Needed: {np.percentile(rep, 25):.2f}.",
              f"- Answers: {m.min():.2f} to {m.max():.2f}, spread {m.std():.2f} (the 100 tastes, middle: "
              f"{np.median([((P['main1'][t] + P['main2'][t]) / 2).std() for t in IDS]):.2f}).",
              "- Most like: " + "; ".join(f"{TASTES[t]} ({x:+.2f})" for x, t in near[:4]),
              "- Least like: " + "; ".join(f"{TASTES[t]} ({x:+.2f})" for x, t in near[-3:])]
        ok = rho(p[0], p[1]) >= 0.8 and again(p[0], p[1]) >= np.percentile(rep, 25)
        L += ["", "**" + ("Usable: go on with the `one` arm." if ok else "Not good enough: reword the single taste before running the `one` arm.") + "**"]
    (out / "one.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def pick_quality(x, y, top: int = 30, k: int = 8, draws: int = 6000) -> tuple:
    """Among the `top` worlds of a taste (by both readings), shown k at random: how good is the one with the best answer in one reading,
    judged by the other? 0 = no better than a random one, 1 = the best there is. -> (that, how often the best answer is tied)."""
    rng = np.random.default_rng(1)
    L = np.array([rng.choice(np.argsort(-(x + y), kind="stable")[:top], k, replace=False) for _ in range(draws)])
    n, out, tied = np.arange(draws), [], []
    for a, b in ((x[L], y[L]), (y[L], x[L])):
        best = (a + rng.random(a.shape) * 1e-6).argmax(1)
        out.append((b[n, best] - b.mean(1)).mean() / max((b.max(1) - b.mean(1)).mean(), 1e-9))
        s = np.sort(a, 1)
        tied.append((s[:, -1] == s[:, -2]).mean())
    return float(np.mean(out)), float(np.mean(tied))


def words(a) -> None:
    """`one` said "not good enough" (12-27): the single taste repeats its order of the worlds (0.94) but squeezes it: nearly every world gets
    0.6 to 0.83, and among the better half the best of 8 is tied 4 times in 10. In the search that arm would choose with a blunt tool, and
    taste_audit.py would stop it for ties. So: the same taste in stricter words, all asked together about the same 60 worlds, plain and
    mirrored, 120 requests.
    The rule (ours, before the run; it never looks at WHICH worlds a wording likes). A wording is usable if
      - it ranks the worlds alike both times: >= 0.8, as `one` asked;
      - it is still the same taste: its order agrees with the first wording's: >= 0.6;
      - among its better half, its pick of 8 is at least as good as the lower quarter of the 100 tastes' (pick_quality);
      - there the best answer is tied at most 1 time in 4 (the audit stops a run at 0.4).
    The usable one with the best pick wins. None usable: stop and rethink, don't loosen this."""
    out = Path(a.out)
    d = np.load(ROOT / "films.npz")
    key = json.loads((ROOT / "key.json").read_text())["worlds"]
    about = TASTE_ABOUT_ONE.replace("{VIEW}", TASTE_VIEWS["plain"])
    q = [{f"w{i}": {"type": "noul", "instructions": TASTE_ASK.replace("{T}", t)} for i, t in (z[::-1] if back else z)}
         for z in [list(TASTE_ONE_WORDS.items())] for back in (False, True)]
    qs = []
    for film, w in zip(d["plain"], key):
        t = np.stack([tile(f, w["crop"]) for f in film])
        qs += [AskQuery(CR.strip(x, d["digits"], [0, 1, 2, 3, 4]), about, k) for x, k in zip((t, t[:, :, ::-1]), q)]
    usd = 7.5e-5 + (len(TASTE_ONE_WORDS) - 1) * 85 * JEV_USD_PER_TOKEN   # one question about one picture, and about 85 tokens per further question
    print(f"{len(qs)} requests, estimated ${len(qs) * usd:.3f} on Jev (cap --max-usd {min(a.max_usd, 0.05)})", file=sys.stderr)
    if a.dry_run:
        print(json.dumps({"about": about, "questions": q[0]}, indent=1))
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    judge = Judge(a.judge, {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": usd * (a.judge != "fake"),
                            "max_run_usd": min(a.max_usd, 0.05)}, out / "words_cache.sqlite", yes=True)
    r = judge.ask_many(qs, "wordings of the one taste")
    if any(x is None for x in r):
        sys.exit(f"{sum(x is None for x in r)} requests failed: run the same command again, the others are cached")
    p = {i: np.array([x[f"w{i}"] for x in r]).reshape(-1, 2).T for i in TASTE_ONE_WORDS}
    P = table(ROOT)[3]
    need = float(np.percentile([pick_quality(P["main1"][t], P["main2"][t])[0] for t in IDS], 25))
    (out / "words.json").write_text(json.dumps({"judge": a.judge, "model": judge.model, "spent_usd": judge.cache.total_cost(), "words": TASTE_ONE_WORDS,
                                                "about": about, "answers": {i: x.tolist() for i, x in p.items()}, "need": need}))
    L = [f"# Which wording of the single taste can Jev use? ({judge.model}, ${judge.cache.total_cost():.4f})", "",
         f"| | order alike twice (0.8) | like wording 1 (0.6) | pick among its better half ({need:.2f}) | tied there (at most 0.25) | answers | usable |",
         "|---|---|---|---|---|---|---|"]
    ok = {}
    for i, (x, y) in p.items():
        same, like, (good, tied) = rho(x, y), rho(x + y, p[1][0] + p[1][1]), pick_quality(x, y)
        fine = same >= 0.8 and like >= 0.6 and good >= need and tied <= 0.25
        if fine:
            ok[i] = good
        L.append(f"| {i} | {same:.2f} | {like:.2f} | {good:.2f} | {tied:.2f} | {(x + y).min() / 2:.2f} to {(x + y).max() / 2:.2f} | {'yes' if fine else 'no'} |")
    if (out / "one.json").exists():
        alone = np.array(json.loads((out / "one.json").read_text())["answers"])
        L += ["", f"Wording 1 asked alone and asked with the others: answers differ by {np.abs(alone - p[1]).mean():.3f} on average, order alike {rho(alone.mean(0), p[1].mean(0)):.2f}."]
    L += [""] + [f"{i}. {t}" for i, t in TASTE_ONE_WORDS.items()] + [""]
    best = max(ok, key=ok.get) if ok else None
    L.append(f"**Take wording {best}.** Paste this to Claude." if best else "**None is usable. Paste this to Claude; don't start the `one` arm.**")
    (out / "words.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ask", "cards", "report", "one", "words"])
    p.add_argument("--out", default=str(ROOT))
    p.add_argument("--judge", default="jev")
    p.add_argument("--config", default=None)
    p.add_argument("--max-usd", type=float, default=0.25)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    {"ask": ask, "cards": cards, "report": report, "one": one, "words": words}[a.cmd](a)


if __name__ == "__main__":
    main()
