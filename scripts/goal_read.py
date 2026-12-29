"""Which wording can be the goal that all agents of a second crowd share? (12-29, ours; project doc "Crowd of tastes - second try (open
design)".) Three short sentences (prompts.GOALS) are put to Jev in the form of a taste, about the same 109 worlds. Felix then looks at the
worlds that each sentence likes best, mixed with others, without knowing which is which.

  python scripts/goal_read.py ask --dry-run      # what would be asked and the estimated cost; no calls
  python scripts/goal_read.py ask                # Jev, about 3 cents; stops at --max-usd (default 0.06). Prints nothing about the answers
  python scripts/goal_read.py page               # Felix's page; no calls
  python scripts/goal_read.py report --labels "Goal page: 1ab 2- 3c ..."     # the line from the page; no calls
  python scripts/goal_read.py ask --judge fake --out /tmp/gr-fake            # offline dry run (then page and report with the same --out)

Worlds (runs/goal-read/key.json): the 64 random starting worlds of the crowd runs, the 40 films Felix labelled on 12-26 (drawn at random from
regrown worlds; 27 of them come from earlier searches), and 5 textured bred worlds. The 30 films hand-picked on 12-26 for an obvious event are left
out: they would make every sentence look good. The pictures are the saved ones, drawn as in taste_search.py.
Siblings: also the last litters of crowd2-none-s4, 10 parents with 8 children each, since a litter is what an agent chooses from. Jev only.
Requests: (109 + 80 worlds) x 2 = 378, 10 of them the same twice. The second time the pictures are mirrored and the questions reversed. Every request
holds the three goals and two lines about junk ("mostly just fade or smooth out", "mostly speckle or noise"), which decide nothing.
Page: for each goal Jev's 10 favourites and 10 partners, worlds from Jev's lower half for that goal that change about as much; and 20 drawn at random
from all 109. Each world once, plus 5 that come back. Felix ticks which of the three sentences are true of a world, whether it is junk, or none.
Amount of change: summed difference between the first and the last picture over their average light (free, no model).

Marks (ours, written before any answer). A goal is usable if all four hold:
  steady   Jev ranks the 109 worlds alike both times (rank correlation >= 0.8), and among its better half the best of 8 is tied at most 1 time in 4.
  true     Felix ticks the sentence on at least 8 of Jev's 10 favourites, and on at least 25 points more of them than of the 20 random worlds.
           If he ticks it on 15 or more of the 20 random ones the sentence is too easy: there is nothing to choose.
  more than change   he ticks it on at least 2 more of the favourites than of their partners. If no fair partners exist (pair by pair their change
           differs by more than half the spread among the 109 on average), the goal can't be told apart from amount of change here.
  no junk  he calls at most 2 of the 10 favourites junk.
Of several usable goals the one furthest ahead of the random worlds wins; if equal, the steadier one. None usable: look at what came out on top and
reword; a goal that misses only `true`, and by one tick, is a near miss, not a failure. If fewer than 12 of the 15 ticks on the 5 repeats come out
the same, nothing is decided.
Limits: one rater, ten worlds a goal. A pass is worth something, a miss is weak. A pass says that Jev's favourites among very different worlds fit the
sentence. It does not say that a crowd with this goal beats random picking, or stays varied: one shared taste did not.

Follow-up (12-29, 13:00, after the result: no goal usable, but Felix called 30 of 57 worlds junk and Jev's two junk lines seemed to see it).
Does that hold on worlds he hasn't ticked? No calls: Jev has answered for them already.
  python scripts/goal_read.py junk-page
  python scripts/goal_read.py junk-report --labels "Junk page: 1o 2s 3f ..."
Junk score = the larger of Jev's speckle answer and 0.36 x its fades answer. The 0.36 was chosen on the 57 ticked worlds (score there 0.85), before the
page existed. Page: the 52 worlds not on the first page, and from each of the 10 litters the child with the lowest and the one with the highest score;
one click each (something / speckle / fades), 5 repeats.
Marks, on the 52: how often a junk world scores above a good one (0.5 = guessing). 0.75 or more: confirmed. Below 0.65: dropped. Between: undecided.
Simulated with 45% junk: guessing reaches 0.75 in 0.2% of cases, a true 0.80 in 79%, a true 0.85 in 96%. Fewer than 4 of 5 repeats the same, or fewer
than 8 worlds of either kind: nothing is decided. The litters are described only: 10 pairs can't decide, but choosing among siblings is the real use.
Limits: one rater; the 52 are what no goal's favourites, partners or the random draw took, and 20 of them he saw on 12-26 (other question).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import change_read as CR
import taste_read as TR
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, AskQuery, Judge, load_env
from lenia.prompts import GOAL_JUNK, GOALS, TASTE_ABOUT, TASTE_ASK, TASTE_VIEWS

ROOT = REPO_ROOT / "runs" / "goal-read"
FILMS = REPO_ROOT / "runs" / "change-read" / "new40"
ASKED = {**GOALS, **GOAL_JUNK}
TOP, RANDOM, REPEATS = 10, 20, 5
AHEAD, FAIR, SAME = 2, 0.5, 12
FADES = 0.36                                                             # weight of "fades" in the junk score (docstring, follow-up)
JUNK_SAY = {"o": "Something: it is representative of an object or phenomenon.", "s": "Junk: it is mostly speckle or noise.", "f": "Junk: it mostly just fades or smooths out."}
SAY = {"a": "Something happens that I could describe in one sentence.", "b": "One thing turns into a different thing.",
       "c": "It is representative of an object or phenomenon.", "f": "Junk: it mostly just fades or smooths out.", "s": "Junk: it is mostly speckle or noise.", "-": "None of these."}


def worlds() -> tuple[list, np.ndarray, np.ndarray]:
    """-> (key, tiles (worlds, 5, 304, 304, 3), the numbers drawn above the moments)."""
    key = json.loads((ROOT / "key.json").read_text())["worlds"]
    frames, old = np.load(ROOT / "films.npz")["frames"], np.load(FILMS / "films.npz")
    tiles = [np.stack([TR.tile(f, k["crop"]) for f in frames[i]]) if "crop" in k else old["tiles"][k["film"] - 1] for i, k in enumerate(key)]
    return key, np.stack(tiles), old["digits"]


def change(tiles: np.ndarray) -> np.ndarray:
    """How much each world differs between its first and last moment: summed difference over the average amount of light."""
    a, b = tiles[:, 0].astype(np.float32), tiles[:, -1].astype(np.float32)
    ax = (1, 2, 3)
    return np.abs(a - b).sum(ax) / np.maximum((a.sum(ax) + b.sum(ax)) / 2, 1)


def litters() -> tuple[list, np.ndarray]:
    """-> (parent of each sibling, their tiles)."""
    key = json.loads((ROOT / "key.json").read_text())["siblings"]
    f = np.load(ROOT / "films.npz")["siblings"]
    return [k["litter"] for k in key], np.stack([np.stack([TR.tile(x, k["crop"]) for x in w]) for w, k in zip(f, key)])


def questions(back: bool) -> dict:
    q = {k: {"type": "noul", "instructions": TASTE_ASK.replace("{T}", t)} for k, t in ASKED.items()}
    return dict(reversed(list(q.items()))) if back else q


def ask(a) -> None:
    key, tiles, digits = worlds()
    par, kids = litters()
    about = TASTE_ABOUT.replace("{VIEW}", TASTE_VIEWS["plain"])
    qs = [AskQuery(CR.strip(t[:, :, ::-1] if m else t, digits, [0, 1, 2, 3, 4]), about, questions(bool(m))) for t in [*tiles, *kids] for m in (0, 1)]
    usd = 7.5e-5 + (len(ASKED) - 1) * 85 * JEV_USD_PER_TOKEN           # measured 12-27: one question about one picture, and 85 tokens per further one
    print(f"{len(qs)} requests, estimated ${len(qs) * usd:.3f} on Jev (cap --max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        print(json.dumps({"about": about, "questions": questions(False)}, indent=1))
        return
    out = Path(a.out)
    if a.judge == "fake" and out.resolve() == ROOT.resolve():
        sys.exit("made-up answers don't go into the real folder: give --out")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "page_key.json").exists() and not a.force:
        sys.exit("page_key.json exists: the page was made from the saved answers. --force asks again (then make a new page)")
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    judge = Judge(a.judge, {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": usd * (a.judge != "fake"),
                            "max_run_usd": a.max_usd}, out / "ask_cache.sqlite", yes=True)
    r = judge.ask_many(qs, "goals")
    if any(x is None for x in r):
        sys.exit(f"{sum(x is None for x in r)} requests failed: run the same command again, the others are cached")
    n = len(key)
    P = {k: np.array([x[k] for x in r]).reshape(-1, 2).T for k in ASKED}
    (out / "answers.json").write_text(json.dumps({"judge": a.judge, "model": judge.model, "snapshots": judge.cache.snapshots(), "spent_usd": judge.cache.total_cost(),
                                                  "about": about, "asked": ASKED, "ids": [k["id"] for k in key], "answers": {k: p[:, :n].tolist() for k, p in P.items()}, "litter": par,
                                                  "siblings": {k: p[:, n:].tolist() for k, p in P.items()}, "change": change(tiles).tolist()}))
    print(f"Done, spent ${judge.cache.total_cost():.4f}. Nothing about the answers is printed, so that the page stays blind. Next: page.")


def favourites(x: np.ndarray, rng) -> list:
    """The TOP highest; equals in random order."""
    return [int(i) for i in np.lexsort((rng.random(len(x)), -x))[:TOP]]


def partners(fav: list, x: np.ndarray, chg: np.ndarray) -> list:
    """For each favourite a world from the lower half of Jev's order that changes about as much (each used once, the closest pair first)."""
    low = [int(i) for i in np.argsort(x, kind="stable")[:len(x) // 2] if i not in fav]
    gap, got = np.abs(chg[fav][:, None] - chg[low][None]), {}
    while len(got) < len(fav):
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        got[int(i)] = low[int(j)]
        gap[i], gap[:, j] = np.inf, np.inf
    return [got[i] for i in range(len(fav))]


def loop(t: np.ndarray) -> str:
    import base64
    import io
    im, b = [Image.fromarray(x) for x in t], io.BytesIO()
    im[0].save(b, "WEBP", save_all=True, append_images=im[1:], duration=[450] * 4 + [1100], loop=0, quality=80, method=4)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


def page(a) -> None:
    out = Path(a.out)
    if (out / "page_key.json").exists() and not a.force:
        sys.exit("page_key.json exists (Felix's ticks refer to it); --force makes a new page")
    res = json.loads((out / "answers.json").read_text())
    key, tiles, _ = worlds()
    if [k["id"] for k in key] != res["ids"]:
        sys.exit("answers.json is about other worlds than key.json")
    rng = np.random.default_rng(1229)
    sets = {"random": sorted(int(i) for i in rng.choice(len(key), RANDOM, replace=False))}
    for g in GOALS:
        x = np.mean(res["answers"][g], 0)
        sets[g] = favourites(x, rng)
        sets[f"{g} partners"] = partners(sets[g], x, np.array(res["change"]))
    use = sorted(set().union(*sets.values()))
    deck = [int(i) for i in rng.permutation(use)]
    deck += [int(i) for i in rng.choice(deck[:len(deck) // 2], REPEATS, replace=False)]                # they come back at the end, from the first half
    (out / "page_key.json").write_text(json.dumps({"deck": deck, "repeats": REPEATS, "sets": sets}, indent=1))

    (out / "page.html").write_text(PAGE.replace("/*WORLDS*/", json.dumps({i: loop(tiles[i]) for i in use})).replace("/*DECK*/", json.dumps(deck))
                                   .replace("/*SAY*/", json.dumps(SAY)).replace("/*KEY*/", json.dumps(f"goal-page-{out.name}")))
    print(f"{len(use)} worlds and {REPEATS} repeats. Open {out / 'page.html'}; don't open page_key.json or answers.json before it's done.")


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>What is true of this world?</title>
<style>body{font:17px/1.45 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:20px;background:#fff;color:#111}#r{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start;margin-top:12px}
#r img{width:min(380px,92vw);border-radius:8px;background:#000}#q{flex:1;min-width:300px}label{display:block;padding:9px 12px;margin:6px 0;border:1px solid #999;border-radius:8px;cursor:pointer}
label.on{background:#e3effc;border-color:#1560bd}.j{margin-top:20px}button{font:inherit;padding:10px 20px;margin:12px 8px 0 0}textarea{width:100%;height:110px;font:14px monospace}
@media(prefers-color-scheme:dark){body{background:#181818;color:#eee}label.on{background:#16304d}}</style>
<div id="n"></div><div id="r"><img id="i" alt="five moments of one world"><div id="q"></div></div><div id="d"></div>
<script>
const W=/*WORLDS*/,D=/*DECK*/,S=/*SAY*/,KEY=/*KEY*/,$=x=>document.getElementById(x),C=Object.keys(S);let i=0,A=[];
try{const s=JSON.parse(localStorage.getItem(KEY)||'null');if(s&&s.D===JSON.stringify(D)){A=s.A;i=s.i}}catch(e){}
function keep(){try{localStorage.setItem(KEY,JSON.stringify({D:JSON.stringify(D),A:A,i:i}))}catch(e){}}
function show(){if(i>=D.length){$('n').textContent='Done. Copy this line into the chat:';$('r').style.display='none';
$('d').innerHTML='<textarea readonly onclick="this.select()"></textarea><br><button onclick="back()">Back</button>';$('d').querySelector('textarea').value='Goal page: '+A.map((x,k)=>(k+1)+x).join(' ');return}
$('r').style.display='';$('d').innerHTML='';$('n').textContent=(i+1)+' of '+D.length+'. Tick everything that is true of this world, or "None of these".';if($('i').dataset.w!==i+''){$('i').src=W[D[i]];$('i').dataset.w=i}
const cur=A[i]||'';$('q').innerHTML=C.map(c=>'<label class="'+(cur.includes(c)?'on ':'')+(c==='f'||c==='-'?'j':'')+'"><input type="checkbox" '+(cur.includes(c)?'checked ':'')+'onchange="flip(\\''+c+'\\')"> '+S[c]+'</label>').join('')
+'<button onclick="next()"'+(cur?'':' disabled')+'>Next</button>'+(i?'<button onclick="back()">Back</button>':'')+'<p>Five moments of one world, 300 steps apart, in a loop.</p>'}
function flip(c){const o=A[i]||'';A[i]=c==='-'?(o==='-'?'':'-'):C.filter(x=>x!=='-'&&(x===c?!o.includes(x):o.includes(x))).join('');keep();show()}
function next(){if(!A[i])return;i++;keep();show()}
function back(){if(i)i--;keep();show()}
show();
</script>"""


def read_labels(text: str, n: int) -> list:
    m = re.fullmatch(r"\s*Goal page:((?:\s+\d+(?:-|[abcfs]+))+)\s*", text or "")
    got = {int(re.match(r"\d+", x)[0]): set(re.sub(r"[\d-]", "", x)) for x in m[1].split()} if m else {}
    if sorted(got) != list(range(1, n + 1)) or len(m[1].split()) != n:
        sys.exit(f'paste the whole line from the page ({n} worlds): --labels "Goal page: 1ab 2- ..."')
    return [got[i + 1] for i in range(n)]


def report(a) -> None:
    out = Path(a.out)
    res, pk = json.loads((out / "answers.json").read_text()), json.loads((out / "page_key.json").read_text())
    if a.labels:
        (out / "labels.txt").write_text(a.labels.strip() + "\n")
    if not (out / "labels.txt").exists():
        sys.exit("no ticks yet: --labels with the line from the page")
    T = read_labels((out / "labels.txt").read_text(), len(pk["deck"]))
    main = len(pk["deck"]) - pk["repeats"]
    L_ = dict(zip(pk["deck"][:main], T))                                   # world -> ticks, first look
    key = json.loads((ROOT / "key.json").read_text())["worlds"]
    junk = lambda i: bool(L_[i] & {"f", "s"})                                                        # noqa: E731
    count = lambda name, c: sum(c in L_[i] for i in pk["sets"][name])                                # noqa: E731
    same = sum((c in L_[w]) == (c in t) for w, t in zip(pk["deck"][main:], T[main:]) for c in "abc")
    chg = np.array(res["change"])
    L = [f"# Which goal can the crowd share? (goal_read.py; {res['model']}, ${res['spent_usd']:.4f})", "",
         f"Felix looked at {main} worlds; {same} of {3 * pk['repeats']} ticks on the repeats came out the same ({SAME} needed).", "",
         "| | A | B | C |", "|---|---|---|---|"]
    rows, ok = {}, {}
    for g in GOALS:
        x, y = np.array(res["answers"][g])
        c, r, tied = g.lower(), TR.rho(x, y), TR.pick_quality(x, y, top=len(x) // 2)[1]
        t, rnd, ch, jk = count(g, c), count("random", c), count(f"{g} partners", c), sum(junk(i) for i in pk["sets"][g])
        off = np.abs(chg[pk["sets"][g]] - chg[pk["sets"][f"{g} partners"]]).mean() / chg.std()
        marks = {"steady": r >= 0.8 and tied <= 0.25, "true": t >= 8 and t / TOP >= rnd / RANDOM + 0.25 - 1e-9 and rnd < 15, "more than change": t >= ch + AHEAD and off <= FAIR, "no junk": jk <= 2}
        near = not marks["true"] and rnd < 15 and t + 1 >= 8 and (t + 1) / TOP >= rnd / RANDOM + 0.25 - 1e-9
        rows[g] = [f"{r:.2f}", f"{tied:.2f}", f"**{t} of {TOP}**", f"{rnd} of {RANDOM}", f"{ch} of {TOP}", f"{off:.2f}", f"{jk} of {TOP}",
                   f"{TR.rho(x + y, res['change']):+.2f}", f"{TR.auc([(x + y)[i] for i in pk['sets']['random'] if c in L_[i]], [(x + y)[i] for i in pk['sets']['random'] if c not in L_[i]]):.2f}",
                   ", ".join(k for k, v in marks.items() if not v) or "none", "**yes**" if all(marks.values()) else "near miss" if near and all(v for k, v in marks.items() if k != "true") else "no"]
        if all(marks.values()):
            ok[g] = (t * RANDOM - rnd * TOP, r)
    names = ["ranks the worlds alike twice (0.8)", "best of 8 tied (at most 0.25)", "Felix ticks it: Jev's 10 favourites (8)", "Felix ticks it: random worlds (fewer than 15, and 25 points behind)",
             "Felix ticks it: partners that change as much (at least 2 fewer)", "how much their change differs from the favourites' (at most 0.5 of the spread)", "junk among Jev's favourites (at most 2)", "Jev's order against amount of change (described only)",
             "Jev's order against Felix's ticks, random worlds only: 0.5 guessing, 1 perfect (described only)", "marks missed", "usable"]
    L += [f"| {n} | " + " | ".join(rows[g][k] for g in GOALS) + " |" for k, n in enumerate(names)]
    L += [""] + [f"{g}. {t}" for g, t in GOALS.items()]
    say = (f"Nothing is decided: the repeats came out the same on only {same} of {3 * pk['repeats']} ticks." if same < SAME else f"Take goal {max(ok, key=ok.get)}." if ok else
           "No goal is usable as worded. Look at the favourites before rewording.")
    L += ["", f"**{say}** Paste this to Claude.", "", "## Among siblings (Jev only, described only)", "",
          "Ten litters of 8. Same pick: how often the best of the 8 is the same child both times (chance 0.12). Spread: how far apart Jev's answers lie inside a litter, against all 109 worlds.", "",
          "| | same pick | best answer tied | spread inside a litter / among all |", "|---|---|---|---|"]
    lit = np.array(res["litter"])
    for g in GOALS:
        x, y = np.array(res["siblings"][g])
        own = [np.nonzero(lit == p)[0] for p in dict.fromkeys(res["litter"])]
        top = [[set(np.nonzero(z[o] == z[o].max())[0]) for o in own] for z in (x, y)]
        pick = np.mean([len(p & q) / len(p) / len(q) for p, q in zip(*top)])
        L.append(f"| {g} | {pick:.2f} | {np.mean([len(p) > 1 for z in top for p in z]):.2f} | {np.mean([(x + y)[o].std() for o in own]) / max(np.sum(res['answers'][g], 0).std(), 1e-9):.2f} |")
    L += ["", "## Junk", ""]
    for k, c in (("fades", "f"), ("speckle", "s")):
        s = np.mean(res["answers"][k], 0)
        L.append(f"- {k}: Felix ticked it on {sum(c in v for v in L_.values())} of {main} worlds; Jev's answers rank those above the others {TR.auc([s[i] for i in L_ if c in L_[i]], [s[i] for i in L_ if c not in L_[i]]):.2f} of the time.")
    L += ["", "## Favourites", "", "| | " + " | ".join(c for g in GOALS for c in (g, f"{g} partner")) + " |", "|---|" + 6 * "---|"]
    L += [f"| {k + 1} | " + " | ".join(f"{key[pk['sets'][s][k]]['id']} ({''.join(sorted(L_[pk['sets'][s][k]])) or '-'})" for g in GOALS for s in (g, f"{g} partners")) + " |" for k in range(TOP)]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


JUNK_PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Something or junk?</title>
<style>body{font:17px/1.45 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:20px;background:#fff;color:#111}#r{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start;margin-top:12px}
#r img{width:min(380px,92vw);border-radius:8px;background:#000}#q{flex:1;min-width:280px}button{font:inherit;padding:12px 16px;margin:6px 0;border:1px solid #999;border-radius:8px;background:#fff;color:#111;cursor:pointer}
#q button{display:block;width:100%;text-align:left}button.on{background:#e3effc;border-color:#1560bd}textarea{width:100%;height:110px;font:14px monospace}
@media(prefers-color-scheme:dark){body,button{background:#181818;color:#eee}button.on{background:#16304d}}</style>
<div id="n"></div><div id="r"><img id="i" alt="five moments of one world"><div id="q"></div></div><div id="d"></div><button id="b" onclick="back()">Back</button>
<script>
const W=/*WORLDS*/,D=/*DECK*/,S=/*SAY*/,KEY=/*KEY*/,$=x=>document.getElementById(x),C=Object.keys(S);let i=0,A=[];
try{const s=JSON.parse(localStorage.getItem(KEY)||'null');if(s&&s.D===JSON.stringify(D)){A=s.A;i=s.i}}catch(e){}
function keep(){try{localStorage.setItem(KEY,JSON.stringify({D:JSON.stringify(D),A:A,i:i}))}catch(e){}}
function show(){const end=i>=D.length;$('r').style.display=end?'none':'';$('b').style.display=i?'':'none';$('d').innerHTML='';
if(end){$('n').textContent='Done. Copy this line into the chat:';$('d').innerHTML='<textarea readonly onclick="this.select()"></textarea>';$('d').firstChild.value='Junk page: '+A.map((x,k)=>(k+1)+x).join(' ');return}
$('n').textContent=(i+1)+' of '+D.length+'. Pick what fits best: click, or press 1, 2 or 3.';$('i').src=W[D[i]];
$('q').innerHTML=C.map((c,k)=>'<button class="'+(A[i]===c?'on':'')+'" onclick="pick(\\''+c+'\\')">'+(k+1)+'. '+S[c]+'</button>').join('')+'<p>Five moments of one world, 300 steps apart, in a loop.</p>'}
function pick(c){if(i>=D.length)return;A[i]=c;i++;keep();show()}
function back(){if(i)i--;keep();show()}
document.addEventListener('keydown',e=>{if(!e.repeat&&!e.metaKey&&!e.ctrlKey&&C['123'.indexOf(e.key)])pick(C['123'.indexOf(e.key)])});
show();
</script>"""


def junk_score(ans: dict) -> np.ndarray:
    return np.maximum(np.mean(ans["speckle"], 0), FADES * np.mean(ans["fades"], 0))


def junk_page(a) -> None:
    out = Path(a.out)
    if (out / "junk_key.json").exists() and not a.force:
        sys.exit("junk_key.json exists (Felix's clicks refer to it); --force makes a new page")
    res, seen = json.loads((out / "answers.json").read_text()), set(json.loads((out / "page_key.json").read_text())["deck"])
    key, tiles, _ = worlds()
    par, kids = litters()
    if [k["id"] for k in key] != res["ids"] or par != res["litter"]:
        sys.exit("answers.json is about other worlds than key.json")
    n, s = len(key), junk_score(res["siblings"])
    new = [i for i in range(n) if i not in seen]
    own = [[i for i, p in enumerate(par) if p == q] for q in dict.fromkeys(par)]
    pairs = [[n + min(o, key=lambda i: s[i]), n + max(o, key=lambda i: s[i])] for o in own]              # numbers from n on are siblings
    rng = np.random.default_rng(1230)
    deck = [int(i) for i in rng.permutation(new + sum(pairs, []))]
    deck += [int(i) for i in rng.choice(deck[:len(deck) // 2], REPEATS, replace=False)]
    (out / "junk_key.json").write_text(json.dumps({"deck": deck, "repeats": REPEATS, "worlds": n, "new": new, "pairs": pairs}, indent=1))
    show = [int(x) for x in rng.permutation(len(set(deck)))]                                            # the numbers in the page's code say nothing
    name = dict(zip(sorted(set(deck)), show))
    (out / "junk_page.html").write_text(JUNK_PAGE.replace("/*WORLDS*/", json.dumps({name[i]: loop(tiles[i] if i < n else kids[i - n]) for i in sorted(name)}))
                                        .replace("/*DECK*/", json.dumps([name[i] for i in deck])).replace("/*SAY*/", json.dumps(JUNK_SAY)).replace("/*KEY*/", json.dumps(f"junk-page-{out.name}")))
    print(f"{len(new)} worlds, {len(pairs)} pairs of siblings and {REPEATS} repeats. Open {out / 'junk_page.html'}; don't open junk_key.json before it's done.")


def junk_report(a) -> None:
    out = Path(a.out)
    res, pk = json.loads((out / "answers.json").read_text()), json.loads((out / "junk_key.json").read_text())
    if a.labels:
        text, n = a.labels.strip(), len(pk["deck"])
        if not re.fullmatch(r"Junk page:(\s+\d+[osf])+", text) or [int(x[:-1]) for x in text.split()[2:]] != list(range(1, n + 1)):
            sys.exit(f'paste the whole line from the page ({n} worlds): --labels "Junk page: 1o 2s ..."')
        (out / "junk_labels.txt").write_text(text + "\n")
    if not (out / "junk_labels.txt").exists():
        sys.exit("no clicks yet: --labels with the line from the page")
    T = [x[-1] for x in (out / "junk_labels.txt").read_text().split()[2:]]
    main, s = len(T) - pk["repeats"], np.concatenate([junk_score(res["answers"]), junk_score(res["siblings"])])
    say = dict(zip(pk["deck"][:main], T))
    same = sum((say[w] == "o") == (t == "o") for w, t in zip(pk["deck"][main:], T[main:]))
    bad, good = [i for i in pk["new"] if say[i] != "o"], [i for i in pk["new"] if say[i] == "o"]
    r = TR.auc(s[bad], s[good]) if bad and good else float("nan")
    v = (f"Nothing is decided: only {same} of {pk['repeats']} repeats came out the same." if same < 4 else
         f"Nothing is decided: {len(bad)} junk and {len(good)} good worlds, 8 of each needed." if min(len(bad), len(good)) < 8 else
         "Confirmed: Jev's junk score holds on new worlds." if r >= 0.75 else "Dropped: it doesn't hold on new worlds." if r < 0.65 else "Undecided: between the two marks.")
    half = sorted(pk["new"], key=lambda i: s[i])[:len(pk["new"]) // 2]
    split = [(lo, hi) for lo, hi in pk["pairs"] if (say[lo] == "o") != (say[hi] == "o")]
    L = [f"# Does Jev see Felix's junk on new worlds? (goal_read.py junk-report; {res['model']}, no calls)", "", f"**{v}**", "",
         f"- A junk world scores above a good one {r:.2f} of the time (0.75 confirmed, below 0.65 dropped).",
         f"- Repeats the same: {same} of {pk['repeats']}. Junk: {len(bad)} of {len(pk['new'])} new worlds ({sum(say[i] == 's' for i in bad)} speckle, {sum(say[i] == 'f' for i in bad)} fades).",
         f"- Junk in the half with the lowest score: {sum(say[i] != 'o' for i in half)} of {len(half)}; in the other half: {len(bad) - sum(say[i] != 'o' for i in half)} of {len(pk['new']) - len(half)} (described only).", "",
         "## Siblings (described only)", "",
         f"{len(split)} of {len(pk['pairs'])} pairs were split; in {sum(say[hi] != 'o' for _, hi in split)} of those the junk one had the higher score. Both good: {sum(say[lo] == say[hi] == 'o' for lo, hi in pk['pairs'])}; both junk: {sum(say[lo] != 'o' and say[hi] != 'o' for lo, hi in pk['pairs'])}.", "",
         "| litter | lowest score | Felix | highest score | Felix |", "|---|---|---|---|---|"]
    L += [f"| {res['litter'][lo - pk['worlds']]} | {s[lo]:.2f} | {say[lo]} | {s[hi]:.2f} | {say[hi]} |" for lo, hi in pk["pairs"]]
    (out / "junk_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ask", "page", "report", "junk-page", "junk-report"])
    p.add_argument("--out", default=str(ROOT))
    p.add_argument("--judge", default="jev", choices=["jev", "fake"])
    p.add_argument("--config", default=None)
    p.add_argument("--max-usd", type=float, default=0.06)
    p.add_argument("--labels", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    {"ask": ask, "page": page, "report": report, "junk-page": junk_page, "junk-report": junk_report}[a.cmd](a)


if __name__ == "__main__":
    main()
