"""Does breeding pay if it goes on longer? (12-29, ours; the pilot in the project doc "Second crowd - design".)
In the first crowd, an agent that bred 64 worlds got one that fitted its taste hardly better than the best of 60 worlds nobody bred for it
(+0.020 [-0.004, +0.045]). Here 30 agents, one taste each, breed for 16 generations, and the same agents choose among as many FRESH worlds (new
random recipes). Only if breeding wins is a second breeding crowd worth building.

  python scripts/breed_pays.py run --out RUNS/breed-pays --like RUNS/asal-illum-s1 --stop pool --backend auto --sim-batch 80      # 1. the pool
  python scripts/breed_pays.py run --out RUNS/breed-pays --stop 2 --backend auto --sim-batch 80                                   # 2. two generations
  python scripts/breed_pays.py run --out RUNS/breed-pays --backend auto --sim-batch 80                                            # 3. the rest
  python scripts/breed_pays.py cards --out RUNS/breed-pays                                      # Felix's blind cards; no calls. Before `report`
  python scripts/breed_pays.py report --out RUNS/breed-pays --answers "Pilot cards: 1L 2R ..."  # no calls
  Offline dry run: python3 tests/test_breed_pays.py (fake judge, 64 px worlds). A stopped run goes on with the same command.

Junk rule: junk score = the larger of Jev's speckle answer and 0.36 x its fades answer (goal_read.py). Clean = 0.18 or less, first reading. Of the
worlds Felix rated, 37 pass and 4 of them are junk to him. Grid noise (texture > max_texture) is never shown to anyone, as always.
Pool: 1,024 fresh worlds from a seed never used before. One request each: all 30 tastes and the two junk lines.
Bred: each agent starts from its favourite of 20 clean pool worlds; 8 children a generation; the best CLEAN child is always the next parent, or the
  least junky one if none is clean. Mutation 2.0 to 0.8 over the first 8 generations, then 0.8 (scale_at below: taste_search.py's would stretch over 16).
  Its result: the clean world it likes best of all it was shown (children and starts).
Fresh: the clean world the same agent likes best among pool worlds. Not one draw but the average over all possible draws, worked out exactly
  (fresh_value). Two sizes, for two questions:
  same worlds   as many pool worlds as the bred side cost: 16 x 8 children plus the pool worlds it takes to find 20 clean ones. Does breeding pay?
  same clean    as many CLEAN pool worlds as the agent was shown clean worlds. Does choosing by taste pay? Needed because junk runs in families:
                children of a clean world mostly stay clean, so breeding wins the first comparison even if they inherit nothing the taste asks
                for (found in the rehearsal: 9 times in 10).
Second looks: the first answers did the choosing and are too high. Each agent's results (after 4, 8, 12 and 16 generations) and its 16 best clean pool
  worlds are asked about four more times (mirrored, upside down, both, and as it was with the questions in another order). Only those count.

Marks (ours, set before the run). Gain = bred minus fresh after 16 generations, averaged over the tastes, with its 95% interval.
  breeding pays       same worlds: gain 0.03 or more and the whole interval above 0 (0.03: about what twice as many fresh worlds add),
                      and same clean: the whole interval above 0, and still 0.01 or more on average after taking off what the other
                      tastes gain; unless Felix vetoes
  taste not shown     the first, but not the second: a cheap way to clean worlds; whether taste adds anything stays open
  it doesn't          same worlds: the whole interval below 0.03
  undecided           anything else
  no verdict          it didn't win, and the last 4 litters are clearly junkier than fresh worlds (their clean share is under two thirds of the pool's)
How often "pays" comes out (a separate reviewer's simulation with the real links between the tastes, 100 pilots each, so about +-5 points): children keep
0.4 to 0.5 of their parent's lead (the first crowd: about 0.45) 83 to 92%; 0.3 58%; nothing 2%; nothing, but everyone likes bred worlds a bit more 9 to 13%.
The intervals treat the tastes as independent and should be 1.2 to 1.4 times wider.
What every other taste gains: the final results are also shown to all 30 tastes, asked as the pool was. If bred worlds are simply liked more by everyone
(children's beta varies, fresh worlds all have 2), the other tastes gain too, and that is not coming closer to a taste. A real gain lifts
related tastes too, so asking for a whole interval above 0 here would throw away about half of the real wins.
Felix's cards, up to 20: a taste, the bred result, the best of one fixed draw of fresh worlds. Only a veto: 15 or more for the fresh one (2% by
guessing) and a win by Jev doesn't count. Never a confirmation: a gap this small is hard to see.
Stops after the pool if fewer than 120 worlds are clean, if fresh worlds already fit at 0.85 on average (no room), or if the junk score of 50 worlds
moves by more than 0.01 on average when they are asked the way children are (many worlds sit just above the line).

Tastes: drawn (seed 1231) from the 53 that are steady (0.8 or more over two readings) and that none of step 1's 60 worlds fitted at 0.80 or more. A win
holds for such tastes only. 14 are about looks, 16 about events; event tastes may be reading looks, so they are reported apart.
Limits: one line per taste, one pool, one starting noise. Fitting a taste is not being worth keeping.

Writes <out>: state.json, pool/, pool.json, gens/ (a generation counts once its .json exists), frames/ (five moments of every world), films/ (25 moments of
clean pool worlds and of results), looks.json, ask_cache.sqlite. breed_audit.py, written apart, works out every decision again after each step.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import asal_illum as AI
import change_read as CR
import taste_read as TR
import taste_search as TS
from breed_audit import audit
from lenia import backend
from lenia.judge import JEV_USD_PER_TOKEN, AskQuery, BudgetError, FatalAPIError
from lenia.mace import mutate
from lenia.prompts import GOAL_JUNK, TASTE_ABOUT, TASTE_ASK, TASTE_VIEWS, TASTES
from lenia.sample import sample
from lenia.sim import Rule, with_flow

DRAWN = [3, 10, 12, 17, 19, 22, 37, 41, 43, 47, 49, 53, 60, 61, 67, 69, 71, 75, 77, 81, 83, 87, 90, 93, 99, 100, 102, 103, 107, 109]
LOOKS = set(range(1, 46)) | {86, 87, 88, 89, 90, 91, 93, 94, 96, 97, 98, 99, 100}
POOL, POOL_SEED, CHUNK, OFFER, GENS, CHILDREN = 1024, 20261229, 128, 20, 16, 8
CLEAN, FADES, TOP, ALONE = 0.18, 0.36, 16, 50
WORTH, MIN_CLEAN, FULL, SHIFT, CARDS, VETO, JUNKIER, OWN = 0.03, 120, 0.85, 0.01, 20, 15, 2 / 3, 0.01
AT = 4                                                                        # results are looked at again after every 4th generation
PICTURE_TOKENS, QUESTION_TOKENS = 1552 * 336 / 18 ** 2 + 95, 85               # step 1: $0.000075 for one question about one picture
VIEWS = [((2,), ("speckle", "fades", "taste")), ((1,), ("fades", "taste", "speckle")), ((1, 2), ("taste", "fades", "speckle")), ((), ("speckle", "taste", "fades"))]


# ---------- small rules ----------

def scale_at(g: int) -> float:
    return TS.SCHED[0] * (TS.SCHED[1] / TS.SCHED[0]) ** (min(g - 1, 7) / 7)


def junk_of(p: dict) -> float:
    return max(p["speckle"], FADES * p["fades"])


def pool_rules(ea, n: int) -> list:
    """n random recipes, made like the 64 old seeds (asal_illum.seed_rules), from a seed of their own."""
    return [with_flow(r, "mace", ea.beta) for r in sample("multichannel", n, seed=POOL_SEED, R=ea.R, channels=3, self_k=1, cross_k=1)]


def children_of(parent: dict, g: int, n: int, a: dict) -> list:
    """Agent n's litter in generation g; taste_search.litter's mutation with this run's schedule."""
    rng = np.random.default_rng([a["seed"], 878, g, n, zlib.crc32(parent["id"].encode())])
    s, par, out = scale_at(g), Rule.from_dict(parent["rule"]), []
    for _ in range(a["children"]):
        m = mutate(par, rng, s, 0.0)
        m.flow = "mace"
        m.beta = float(np.clip(par.beta * np.exp(rng.normal(0, 0.1 * min(1.0, s / 3.0))), 0.5, 4.0))
        out.append(m)
    return out


def best(ids: list, score, rng) -> str:
    """The highest score; a random one of equals."""
    top = max(score(i) for i in ids)
    top = [i for i in ids if score(i) == top]
    return top[int(rng.integers(len(top)))]


def fresh_value(ranked: list, n_pool: int, n_draw: int) -> float:
    """ranked: the second-look values of an agent's best clean pool worlds, favourite first. -> what it gets on average if it looks at n_draw of the
    n_pool worlds and takes its favourite among the clean ones: the k-th favourite wins when it is drawn and the k-1 before it are not. The rare draws
    that hold none of the ranked worlds count as the last of them."""
    left, out = 1.0, 0.0                                                      # left: chance that none so far was drawn
    for k, v in enumerate(ranked):
        p = min(1.0, n_draw / (n_pool - k))
        out += left * p * v
        left *= 1 - p
    return out + left * ranked[-1]


# ---------- the run's files ----------

def dump(f: Path, x) -> None:
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(x))
    tmp.replace(f)


class Run:
    def __init__(self, out):
        self.out = Path(out)
        st = json.loads((self.out / "state.json").read_text())
        self.a, self.ea, self.texts = st["args"], argparse.Namespace(**st["settings"]), st["texts"]
        self.tastes = self.a["tastes"]
        parts = [json.loads(f.read_text()) for f in sorted((self.out / "pool").glob("p*.json"))]
        self.pool = [w for p in parts for w in p["worlds"]]
        self.info = json.loads((self.out / "pool.json").read_text()) if (self.out / "pool.json").exists() else None
        self.world = {w["id"]: {**w, "file": f"p{i:02d}"} for i, p in enumerate(parts) for w in p["worlds"]}
        self.gens = []
        for k, f in enumerate(sorted((self.out / "gens").glob("g*.json")), 1):
            if f.name != f"g{k:02d}.json":
                sys.exit(f"STOPPED: gens/g{k:02d}.json is missing, although later ones are there. Show this to Claude.")
            self.take(json.loads(f.read_text()))

    def take(self, g: dict) -> None:
        self.gens.append(g)
        for w in g["worlds"]:
            self.world[w["id"]] = {**w, "file": f"g{g['gen']:02d}"}

    def ok(self, i: str) -> bool:
        """Can be shown and has its answers."""
        return not self.world[i]["noise"] and self.world[i]["p"] is not None

    def clean(self, i: str) -> bool:
        return self.ok(i) and junk_of(self.world[i]["p"]) <= CLEAN

    def likes(self, t: int):
        return lambda i: self.world[i]["p"][f"t{t}"]

    def parent(self, n: int, g: int) -> str:
        """Agent n's parent in generation g."""
        return self.info["starts"][n] if g == 1 else self.gens[g - 2]["chosen"][n]

    def shown(self, n: int, upto: int) -> list:
        return self.info["offers"][n] + [w["id"] for g in self.gens[:upto] for w in g["worlds"] if w["agent"] == n]

    def result(self, n: int, upto: int) -> str:
        """The clean world agent n likes best of all it was shown up to a generation (the first of equals)."""
        return max((i for i in self.shown(n, upto) if self.clean(i)), key=self.likes(self.tastes[n]))

    def ranked(self, n: int, k: int = TOP) -> list:
        """Agent n's favourite clean pool worlds, best first; equals in random order."""
        ids = [w["id"] for w in self.pool if self.clean(w["id"])]
        r, f = np.random.default_rng([self.a["seed"], 71, n]).random(len(ids)), self.likes(self.tastes[n])
        return [ids[i] for i in np.lexsort((r, [-f(i) for i in ids]))][:k]

    def picture(self, i: str, axes: tuple = ()) -> np.ndarray:
        """The picture Jev sees, with each moment mirrored (2), upside down (1) or both."""
        return draw(self.frames(self.world[i]["file"])[i], self.world[i]["crop"], axes)

    @lru_cache(maxsize=4)
    def frames(self, file: str) -> dict:
        d = np.load(self.out / "frames" / f"{file}.npz")
        return dict(zip([str(i) for i in d["ids"]], d["frames"]))

    def film(self, i: str) -> np.ndarray:
        return np.load(self.out / "films" / f"{i}.npz")["film"]


def draw(frames: np.ndarray, crop: list, axes: tuple = ()) -> np.ndarray:
    t = np.stack([TR.tile(f, crop) for f in frames])
    return CR.strip(np.flip(t, axes) if axes else t, TS.DIGITS, [0, 1, 2, 3, 4])


def ask(judge, wants: dict, desc: str) -> dict:
    """wants: {key: (picture, [question ids in order])} -> {key: {question id: P(this person would choose it)}}. What fails is asked twice more; what
    still fails is left out. Answers that came are in the cache and not paid again."""
    text = lambda k: GOAL_JUNK[k] if k in GOAL_JUNK else TASTES[int(k[1:])]        # noqa: E731
    about = TASTE_ABOUT.replace("{VIEW}", TASTE_VIEWS["plain"])
    qs = {k: AskQuery(im, about, {q: {"type": "noul", "instructions": TASTE_ASK.replace("{T}", text(q))} for q in ids}) for k, (im, ids) in wants.items()}
    if not qs:
        return {}
    judge.cfg["est_cost_per_call_usd"] = 0.0 if judge.name == "fake" else (PICTURE_TOKENS + QUESTION_TOKENS * max(len(ids) for _, ids in wants.values())) * JEV_USD_PER_TOKEN
    got = {k: r for k, r in zip(qs, judge.ask_many(list(qs.values()), desc)) if r}
    for wait in TS.WAITS:
        left = [k for k in qs if k not in got]
        if not left:
            break
        time.sleep(wait)
        try:
            got.update({k: r for k, r in zip(left, judge.ask_many([qs[k] for k in left], f"{desc}, again")) if r})
        except FatalAPIError:
            pass
    if len(qs) - len(got) > max(1, 0.01 * len(qs)):
        sys.exit(f"STOPPED: Jev gave no answer for {len(qs) - len(got)} of {len(qs)} pictures in three tries ({desc}). Nothing of this step was saved. Run the "
                 "same cell again later: paid answers are kept.")
    return got


# ---------- run ----------

def texts_of(tastes: list) -> dict:
    return {"about": TASTE_ABOUT, "view": TASTE_VIEWS["plain"], "ask": TASTE_ASK, "junk": GOAL_JUNK, "tastes": {str(t): TASTES[t] for t in tastes}}


def new_run(a, out: Path) -> None:
    if not a.like:
        sys.exit("a new run needs --like (the ASAL illumination run whose settings to use)")
    s = dict(json.loads((Path(a.like) / "state.json").read_text())["settings"])
    tastes = [int(t) for t in a.tastes.split(",")] if a.tastes else DRAWN
    for d in ("pool", "gens", "frames", "films"):
        (out / d).mkdir(parents=True, exist_ok=True)
    dump(out / "state.json", {"args": {"tastes": tastes, "pool": a.pool, "chunk": a.chunk, "offer": a.offer, "gens": a.gens, "children": a.children,
                                       "alone": a.alone, "seed": a.seed, "judge": a.judge, "clean": CLEAN, "fades": FADES, "pool_seed": POOL_SEED},
                              "settings": s, "like": str(a.like), "texts": texts_of(tastes)})


def grown(R: Run, name: str, rules: list, ids: list, extra: list, judge, questions, desc: str) -> tuple:
    """Grow, save the five moments, ask. -> (worlds with their answers in "p", {id: film})."""
    worlds, films = TS.grown(rules, ids, extra, R.ea)
    AI.save_npz(R.out / "frames" / f"{name}.npz", ids=np.array(ids), frames=np.stack([films[i][TS.MOMENTS] for i in ids]))
    P = ask(judge, {w["id"]: (draw(films[w["id"]][TS.MOMENTS], w["crop"]), questions(w)) for w in worlds if not w["noise"]}, desc)
    for w in worlds:
        w["p"] = P.get(w["id"])
    return worlds, films


def make_pool(R: Run, judge) -> None:
    a = R.a
    rules, qs = pool_rules(R.ea, a["pool"]), [f"t{t}" for t in R.tastes] + ["speckle", "fades"]
    for i, k in enumerate(range(0, a["pool"], a["chunk"])):
        if (R.out / "pool" / f"p{i:02d}.json").exists():
            continue
        t0, ids = time.time(), [f"f{j:04d}" for j in range(k, min(k + a["chunk"], a["pool"]))]
        worlds, films = grown(R, f"p{i:02d}", [rules[int(j[1:])] for j in ids], ids, [{"parent": None, "root": j} for j in ids], judge, lambda w: qs, f"pool {i + 1}")
        for w in worlds:
            if w["p"] and junk_of(w["p"]) <= CLEAN:
                AI.save_npz(R.out / "films" / f"{w['id']}.npz", film=films[w["id"]])
        dump(R.out / "pool" / f"p{i:02d}.json", {"worlds": worlds})
        print(f"pool, part {i + 1}: {len(worlds)} worlds, {sum(w['noise'] for w in worlds)} grid noise, judge ${judge.cache.total_cost():.3f}, "
              f"{time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    R.__init__(R.out)
    ids = [w["id"] for w in R.pool]
    clean, usable = [i for i in ids if R.clean(i)], [i for i in ids if R.ok(i)]
    if len(clean) < max(a["offer"], 2):
        sys.exit(f"STOP: only {len(clean)} clean worlds in the pool, {a['offer']} are needed for one agent. Show this to Claude.")
    rng = np.random.default_rng([a["seed"], 73])
    alone = [str(x) for x in rng.choice(usable, min(a["alone"], len(usable)), replace=False)]
    want = {i: (R.picture(i), [f"t{R.tastes[k % len(R.tastes)]}", "speckle", "fades"]) for k, i in enumerate(alone)}         # as a child is asked about
    P = ask(judge, want, "50 worlds asked alone")
    pair = [(junk_of(P[i]), junk_of(R.world[i]["p"]), P[i][want[i][1][0]], R.world[i]["p"][want[i][1][0]]) for i in alone if i in P]
    offers = [[str(x) for x in np.random.default_rng([a["seed"], 53, n]).choice(clean, a["offer"], replace=False)] for n in range(len(R.tastes))]
    starts = [best(o, R.likes(t), np.random.default_rng([a["seed"], 59, n])) for n, (o, t) in enumerate(zip(offers, R.tastes))]
    looked = round(a["offer"] * len(ids) / len(clean)) + a["gens"] * a["children"]
    fit = float(np.mean([fresh_value([R.likes(t)(i) for i in R.ranked(n)], len(ids), looked) for n, t in enumerate(R.tastes)]))
    c = np.array(pair)
    why = [m for bad, m in ((len(clean) < MIN_CLEAN, f"only {len(clean)} clean worlds, {MIN_CLEAN} needed"),
                            (fit >= FULL, f"fresh worlds already fit at {fit:.2f} on average: no room for breeding to win"),
                            (abs(float((c[:, 0] - c[:, 1]).mean())) > SHIFT, "the junk score moves when worlds are asked the way children are"),
                            (looked > len(ids), f"the fair number of fresh worlds ({looked}) is larger than the pool")) if bad]
    dump(R.out / "pool.json", {"clean": len(clean), "usable": len(usable), "looked": looked, "fresh_fit": round(fit, 4), "offers": offers, "starts": starts, "alone": alone,
                               "junk_shift": round(float((c[:, 0] - c[:, 1]).mean()), 4), "junk_apart": round(float(np.abs(c[:, 0] - c[:, 1]).mean()), 4),
                               "same_verdict": int(((c[:, 0] <= CLEAN) == (c[:, 1] <= CLEAN)).sum()), "asked_alone": len(c),
                               "taste_shift": round(float((c[:, 2] - c[:, 3]).mean()), 4), "stop": why})
    R.info = json.loads((R.out / "pool.json").read_text())
    sheet(R, [str(x) for x in rng.choice(clean, min(20, len(clean)), replace=False)], "pool_clean.png")
    sheet(R, [str(x) for x in rng.choice([i for i in usable if i not in clean], min(20, len(usable) - len(clean)), replace=False)], "pool_junk.png")


def sheet(R: Run, ids: list, name: str, px: int = 220, cols: int = 10) -> None:
    if not ids:
        return
    im = Image.new("RGB", (cols * px, -(-len(ids) // cols) * (px + 18)), "white")
    d = ImageDraw.Draw(im)
    for k, i in enumerate(ids):
        x, y = k % cols * px, k // cols * (px + 18)
        im.paste(Image.fromarray(TR.tile(R.frames(R.world[i]["file"])[i][-1], R.world[i]["crop"], px - 6)), (x + 3, y + 16))
        d.text((x + 4, y + 2), i, fill="black")
    im.save(R.out / name)


def generation(R: Run, judge, g: int) -> None:
    a, t0 = R.a, time.time()
    rules, ids, extra = [], [], []
    for n in range(len(R.tastes)):
        par = R.world[R.parent(n, g)]
        for m in children_of(par, g, n, a):
            ids.append(f"g{g:02d}_{len(ids):03d}")
            rules.append(m)
            extra.append({"parent": par["id"], "root": par["root"], "agent": n})
    worlds, films = grown(R, f"g{g:02d}", rules, ids, extra, judge, lambda w: [f"t{R.tastes[w['agent']]}", "speckle", "fades"], f"generation {g}")
    before = [R.result(n, g - 1) for n in range(len(R.tastes))]
    R.take({"gen": g, "worlds": worlds, "chosen": []})
    for n, t in enumerate(R.tastes):
        kids = [w["id"] for w in worlds if w["agent"] == n and R.ok(w["id"])]
        clean, rng = [i for i in kids if R.clean(i)], np.random.default_rng([a["seed"], 61, n, g])
        R.gens[-1]["chosen"].append(best(clean, R.likes(t), rng) if clean else best(kids, lambda i: -junk_of(R.world[i]["p"]), rng) if kids else R.parent(n, g))
        r = R.result(n, g)
        if r != before[n] and r in films:
            AI.save_npz(R.out / "films" / f"{r}.npz", film=films[r])
    R.gens[-1].update(sec=round(time.time() - t0, 1), spent_usd=round(judge.cache.total_cost(), 5))
    dump(R.out / "gens" / f"g{g:02d}.json", R.gens[-1])
    print(f"generation {g} of {a['gens']}: {len(worlds)} worlds, {sum(w['noise'] for w in worlds)} grid noise, judge ${judge.cache.total_cost():.3f}, "
          f"{time.time() - t0:.0f} s", file=sys.stderr, flush=True)


def milestones(a: dict) -> list:
    return sorted({*range(AT, a["gens"], AT), a["gens"]})


def second_looks(R: Run, judge) -> None:
    """Four more answers for every world that can count, the same way for both sides."""
    want = sorted({(n, i) for n in range(len(R.tastes)) for i in R.ranked(n) + [R.result(n, g) for g in milestones(R.a)]}, key=lambda x: (R.world[x[1]]["file"], x))
    P = {}
    for k in range(0, len(want), 100):                                        # 400 pictures at a time, for the memory
        P.update(ask(judge, {(n, i, v): (R.picture(i, axes), [f"t{R.tastes[n]}" if q == "taste" else q for q in order])
                             for n, i in want[k:k + 100] for v, (axes, order) in enumerate(VIEWS)}, f"second looks {k // 100 + 1} of {-(-len(want) // 100)}"))
    if any(sum((n, i, v) in P for v in range(len(VIEWS))) < len(VIEWS) - 1 for n, i in want):
        sys.exit("STOPPED: a world got fewer than three of its four second looks. Run the same cell again: paid answers are kept.")
    dump(R.out / "looks.json", [[n, i, [P[n, i, v][f"t{R.tastes[n]}"] for v in range(len(VIEWS)) if (n, i, v) in P],
                                 [junk_of(P[n, i, v]) for v in range(len(VIEWS)) if (n, i, v) in P]] for n, i in want])


def all_tastes(R: Run, judge) -> None:
    """The final bred results shown to every taste, asked exactly as the pool was."""
    ids = sorted({R.result(n, R.a["gens"]) for n in range(len(R.tastes))} - {w["id"] for w in R.pool})
    P = ask(judge, {i: (R.picture(i), [f"t{t}" for t in R.tastes] + ["speckle", "fades"]) for i in ids}, "results, all tastes")
    if len(P) < len(ids):
        sys.exit("STOPPED: a result got no answer. Run the same cell again: paid answers are kept.")
    dump(R.out / "others.json", {**P, **{i: R.world[i]["p"] for i in {R.result(n, R.a["gens"]) for n in range(len(R.tastes))} & {w["id"] for w in R.pool}}})


def files_ok(R: Run) -> None:
    """Every finished step still has all its pictures (Drive can lose the large file of a pair when a session ends)."""
    want = {f"p{i:02d}": [w["id"] for w in R.pool if R.world[w["id"]]["file"] == f"p{i:02d}"] for i in range(len(list((R.out / "pool").glob("p*.json"))))}
    want.update({f"g{g['gen']:02d}": [w["id"] for w in g["worlds"]] for g in R.gens})
    for name, ids in want.items():
        try:
            d = np.load(R.out / "frames" / f"{name}.npz")
            good = [str(i) for i in d["ids"]] == ids and len(d["frames"]) == len(ids)
        except Exception:                                                     # noqa: BLE001 (any unreadable file is the finding)
            good = False
        if not good:
            sys.exit(f"STOPPED: frames/{name}.npz is missing or damaged, although that step was finished. Nothing was asked or grown. Show this to Claude: that step "
                     "and all later ones have to be moved away and done again.")


def check(R: Run) -> None:
    broken = [f"{rule}: {what}" for rule, ok, what in audit(R.out) if not ok]
    if broken:
        sys.exit("STOPPED: the saved run breaks its own rules. Show this to Claude.\n  " + "\n  ".join(broken))


def run(a) -> None:
    out = Path(a.out)
    if not (out / "state.json").exists():
        new_run(a, out)
    backend.configure(a.backend)
    R = Run(out)
    if a.sim_batch:
        R.ea.sim_batch = a.sim_batch
    if R.texts != json.loads(json.dumps(texts_of(R.tastes))) or (R.a["clean"], R.a["fades"], R.a["pool_seed"]) != (CLEAN, FADES, POOL_SEED):
        sys.exit("STOPPED: the words Jev gets or the junk rule have changed since this run started. Put them back or start a new folder. Nothing was asked.")
    files_ok(R)
    judge = TS.make_judge(R.a["judge"], out / "ask_cache.sqlite", a.max_usd, a.config)
    if R.a["judge"] != "fake" and not judge._key_value():
        sys.exit("TYPESAFE_API_KEY is not set: stopping before any simulation")
    try:
        if R.info is None:
            make_pool(R, judge)
        i = R.info
        print(f"Pool: {i['clean']} of {len(R.pool)} worlds are clean ({MIN_CLEAN} needed). An agent's fair number of fresh worlds: {i['looked']}. Fresh worlds fit at "
              f"{i['fresh_fit']:.2f} on average (below {FULL} needed). Asked the way children are: junk score {i['junk_shift']:+.3f} on average (at most {SHIFT}), the "
              f"same verdict for {i['same_verdict']} of {i['asked_alone']}, taste answers {i['taste_shift']:+.3f}.")
        check(R)
        if i["stop"] and not a.go_on:
            sys.exit("STOP: " + "; ".join(i["stop"]) + ". Show this to Claude.")
        if a.stop == "pool":
            print("Stopped after the pool, as asked. Every rule held.")
            return
        last = min(int(a.stop), R.a["gens"]) if a.stop else R.a["gens"]
        for g in range(len(R.gens) + 1, last + 1):
            generation(R, judge, g)
            check(R)
        if len(R.gens) < R.a["gens"]:
            print(f"Stopped after generation {len(R.gens)} of {R.a['gens']}, as asked. Every rule held, ${judge.cache.total_cost():.3f}. The same command without "
                  "--stop goes on from here.")
            return
        if not (out / "looks.json").exists():
            second_looks(R, judge)
        if not (out / "others.json").exists():
            all_tastes(R, judge)
        check(R)
    except BudgetError as e:
        sys.exit(f"stopped: {e}")
    print(f"Finished: {len(R.world):,} worlds, ${judge.cache.total_cost():.3f}. Nothing about the result is printed, so that the cards stay blind. Next: cards.")


# ---------- Felix's cards ----------

def one_draw(R: Run, n: int) -> str:
    """Agent n's favourite clean world in one fixed draw of the fair size."""
    ids = [w["id"] for w in R.pool]
    got = set(np.random.default_rng([R.a["seed"], 79, n]).choice(ids, min(R.info["looked"], len(ids)), replace=False).tolist())
    return next((i for i in R.ranked(n, len(ids)) if i in got), None)


def cards(a) -> None:
    R = Run(a.out)
    if not (R.out / "others.json").exists():
        sys.exit("finish the run first")
    if (R.out / "cards_key.json").exists() and not a.force:
        sys.exit("cards_key.json exists (Felix's answers refer to it); --force makes new cards")
    rng = random.Random(20261230)
    deck = [(n, R.result(n, R.a["gens"]), one_draw(R, n)) for n in range(len(R.tastes))]
    deck = [d for d in deck if d[2] and d[1] != d[2]]
    rng.shuffle(deck)
    deck = deck[:CARDS]
    side = [i % 2 == 0 for i in range(len(deck))]
    rng.shuffle(side)
    key = [{"card": i + 1, "agent": n, "taste": R.tastes[n], "left": b if s else f, "right": f if s else b, "bred": "L" if s else "R"} for i, ((n, b, f), s) in enumerate(zip(deck, side))]
    dump(R.out / "cards_key.json", key)
    worlds = sorted({c[x] for c in key for x in ("left", "right")})
    rng.shuffle(worlds)
    use = {w: k for k, w in enumerate(worlds)}                                # the numbers in the page's code say nothing
    page = TR.PAGE.replace("/*CARDS*/", json.dumps([[TASTES[c["taste"]], use[c["left"]], use[c["right"]]] for c in key])).replace(
        "/*LOOPS*/", json.dumps({k: TS.loop(R.film(w), R.world[w]["crop"]) for w, k in use.items()})).replace(
        '"taste-cards"', json.dumps(f"pilot-cards-{R.out.name}")).replace("Taste cards: ", "Pilot cards: ")
    (R.out / "cards.html").write_text(page)
    print(f"{len(key)} cards. Open {R.out / 'cards.html'}; don't open cards_key.json or run `report` before they are done.")


# ---------- report ----------

def t95(df: int) -> float:
    """Student's t, 97.5% point (series in 1/df; 2.045 at 29)."""
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def interval(d) -> tuple:
    d = np.asarray(d, float)
    h = t95(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def verdict(worlds: tuple, clean: tuple, own: tuple, late: float, share: float, veto: bool) -> tuple:
    """worlds, clean: gain and interval against as many fresh worlds and as many clean ones; own: clean, less what the other tastes gain. late, share: clean share of the last litters and of the pool."""
    m, lo, hi = worlds
    if m >= WORTH and lo > 0:
        if veto:
            return "vetoed", "Jev says breeding pays, but Felix clearly prefers the fresh worlds. The win doesn't count; talk before anything bigger."
        if clean[1] > 0 and own[0] >= OWN:
            return "pays", "Breeding pays, and not only because children of clean worlds stay clean: they come closer to the taste. Build the second crowd."
        return "clean", ("Breeding pays, but it isn't shown that choosing by taste adds anything: a cheap way to clean worlds, and not yet a case for a crowd that breeds "
                         "by taste. Talk; the second and third lines say how open it is.")
    if late < JUNKIER * share:
        return "junk", "No verdict: breeding didn't win, but the bred lines turned junkier than fresh worlds, so this says nothing about breeding itself. Look first."
    if hi < WORTH:
        return "no", "Breeding doesn't pay: looking at more fresh worlds is as good. No breeding crowd in this kind of world."
    return "undecided", "Undecided. Talk: more tastes, or stop."


def numbers(R: Run) -> dict:
    """Everything the report needs, per agent."""
    V = {(n, i): float(np.mean(v)) for n, i, v, _ in json.loads((R.out / "looks.json").read_text()) if v}
    J = {(n, i): float(np.mean(j)) for n, i, _, j in json.loads((R.out / "looks.json").read_text()) if j}
    A, M, extra = range(len(R.tastes)), len(R.pool), R.info["looked"] - R.a["gens"] * R.a["children"]
    rank = [[V[n, i] for i in R.ranked(n) if (n, i) in V] for n in A]
    fresh = lambda n, N: fresh_value(rank[n], M, min(N, M))                                # noqa: E731
    n_clean = sum(R.clean(w["id"]) for w in R.pool)
    seen = lambda n, g: sum(R.clean(i) for i in R.shown(n, g))                              # noqa: E731
    out = {"gain": {}, "bred": {}, "fresh": {}, "fresh_clean": {}, "gain_clean": {}}
    for g in milestones(R.a):
        N = extra + g * R.a["children"]
        out["bred"][g], out["fresh"][g] = [V[n, R.result(n, g)] for n in A], [fresh(n, N) for n in A]
        out["fresh_clean"][g] = [fresh_value(rank[n], n_clean, min(seen(n, g), n_clean)) for n in A]
        out["gain"][g] = [b - f for b, f in zip(out["bred"][g], out["fresh"][g])]
        out["gain_clean"][g] = [b - f for b, f in zip(out["bred"][g], out["fresh_clean"][g])]
    others = json.loads((R.out / "others.json").read_text())
    rest = lambda p, n: float(np.mean([p[f"t{t}"] for m, t in enumerate(R.tastes) if m != n]))                                # noqa: E731
    out["lift"] = [rest(others[R.result(n, R.a["gens"])], n) - fresh_value([rest(R.world[i]["p"], n) for i in R.ranked(n) if (n, i) in V], n_clean,
                                                                           min(seen(n, R.a["gens"]), n_clean)) for n in A]
    out["own"] = [x - y for x, y in zip(out["gain_clean"][R.a["gens"]], out["lift"])]
    out["seen"] = [seen(n, R.a["gens"]) for n in A]
    out["share"], out["n_clean"] = n_clean / M, n_clean
    end = R.a["gens"]
    mean = lambda N: float(np.mean([fresh(n, N) for n in A]))                               # noqa: E731
    out["worth"] = next((N for N in range(1, M + 1) if mean(N) >= np.mean(out["bred"][end])), None)
    out["double"] = mean(min(2 * R.info["looked"], M)) - mean(R.info["looked"])
    out["clean"] = [float(np.mean([R.clean(w["id"]) for w in g["worlds"]])) for g in R.gens]
    out["mean"] = [float(np.mean([w["p"][f"t{R.tastes[w['agent']]}"] for w in g["worlds"] if w["p"]])) for g in R.gens]
    out["still"] = [float(np.mean([J[n, R.result(n, end)] <= CLEAN for n in A])), float(np.mean([J[n, R.ranked(n)[0]] <= CLEAN for n in A if (n, R.ranked(n)[0]) in J]))]
    out["start"] = sum(R.result(n, end) in R.info["offers"][n] for n in A)
    return out


def report(a) -> None:
    R = Run(a.out)
    if not (R.out / "others.json").exists():
        sys.exit("finish the run first")
    ans, f = None, R.out / "answers.json"
    if a.answers:
        key = json.loads((R.out / "cards_key.json").read_text())
        got = {x[:-1]: x[-1] for x in a.answers.split(":")[-1].split()}
        if sorted(got) != sorted(str(c["card"]) for c in key) or not set(got.values()) <= set("LR?"):
            sys.exit(f"expected the page's line with {len(key)} answers (1L 2R 3? ...), got {len(got)}: paste it whole. Nothing is shown before that.")
        dump(f, got)
    if f.exists():
        got, key = json.loads(f.read_text()), json.loads((R.out / "cards_key.json").read_text())
        ans = [sum(got[str(c["card"])] == c["bred"] for c in key), sum(got[str(c["card"])] not in (c["bred"], "?") for c in key), len(key)]
    elif not a.without_cards:
        sys.exit("do the cards first, so that they stay blind (or --without-cards)")
    N, end = numbers(R), R.a["gens"]
    g, late = interval(N["gain"][end]), float(np.mean(N["clean"][-4:]))
    c = interval(N["gain_clean"][end])
    own, lift = interval(N["own"]), interval(N["lift"])
    _, say = verdict(g, c, own, late, N["share"], bool(ans and ans[1] >= VETO))
    d, looks = np.array(N["gain"][end]), np.array([t in LOOKS for t in R.tastes])
    L = [f"# Does breeding pay if it goes on longer? (breed_pays.py; {R.a['judge']}, ${R.gens[-1]['spent_usd']:.3f} before the second looks)", "", f"**{say}**", "",
         f"- **Against as many fresh worlds: {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]**, bred {np.mean(N['bred'][end]):.3f}, fresh {np.mean(N['fresh'][end]):.3f} "
         f"({len(d)} tastes; higher for {(d > 0).sum()}, lower for {(d < 0).sum()}). Does breeding pay?",
         f"- **Against as many clean fresh worlds: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]**, fresh {np.mean(N['fresh_clean'][end]):.3f}. An agent was shown "
         f"{np.mean(N['seen']):.0f} clean worlds on average" + (f"; for {sum(x > N['n_clean'] for x in N['seen'])} agents that is more than the pool's {N['n_clean']}, which then all count" if
                                                                max(N["seen"]) > N["n_clean"] else "") + ". Does choosing by taste pay?",
         f"- **The same, less what the other tastes gain from these worlds: {own[0]:+.3f} [{own[1]:+.3f}, {own[2]:+.3f}]**. The others gain {lift[0]:+.3f} [{lift[1]:+.3f}, "
         f"{lift[2]:+.3f}]. Is it the taste, or are bred worlds liked more by everyone?",
         "- The intervals treat the tastes as independent; they should be 1.2 to 1.4 times wider (reviewer's simulation).",
         f"- Both sides looked at {R.info['looked']} worlds. The bred results are worth " + (f"the best of about {N['worth']} fresh ones." if N["worth"] else f"more than the best of all {len(R.pool)} fresh ones.")
         + f" Looking at {'twice as many' if 2 * R.info['looked'] <= len(R.pool) else 'the whole pool'} adds {N['double']:+.3f}.",
         "- Felix: " + (f"the bred one on {ans[0]} of {ans[2]} cards, the fresh one on {ans[1]}, can't tell {ans[2] - ans[0] - ans[1]}. " + (f"VETO ({VETO} or more)." if ans[1] >= VETO else "No veto.")
                        if ans else "cards not done: no veto possible yet."), "",
         "Second looks only. By generation:", "", "| after generation | bred | fresh, as many worlds | gain | fresh, as many clean ones | gain |", "|---|---|---|---|---|---|"]
    for k in milestones(R.a):
        (m, lo, hi), (m2, lo2, hi2) = interval(N["gain"][k]), interval(N["gain_clean"][k])
        L.append(f"| {k} | {np.mean(N['bred'][k]):.3f} | {np.mean(N['fresh'][k]):.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {np.mean(N['fresh_clean'][k]):.3f} | "
                 f"{m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] |")
    L += ["", "Described only:", ""]
    for name, q in (("looks", looks), ("events and movement", ~looks)):
        if q.sum() > 1:
            (m, lo, hi), (m2, lo2, hi2) = interval(d[q]), interval(np.array(N["gain_clean"][end])[q])
            L.append(f"- {name}, {q.sum()} tastes: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; against clean ones {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]")
    L += [f"- Share of clean children by generation: {' '.join(f'{x:.2f}' for x in N['clean'])} (last four {late:.2f}; fresh worlds {N['share']:.2f})",
          f"- Average first answer of all children by generation: {' '.join(f'{x:.2f}' for x in N['mean'])}",
          f"- Still clean on the second looks: {N['still'][0]:.0%} of the bred results, {N['still'][1]:.0%} of the agents' first pool favourites.",
          f"- {N['start']} of {len(d)} agents ended with one of their starts.", "",
          "| taste | bred | fresh | gain | fresh, clean | gain |", "|---|---|---|---|---|---|"]
    L += [f"| {R.tastes[n]}. {TASTES[R.tastes[n]]} | {N['bred'][end][n]:.2f} | {N['fresh'][end][n]:.2f} | {d[n]:+.2f} | {N['fresh_clean'][end][n]:.2f} | {N['gain_clean'][end][n]:+.2f} |" for n in np.argsort(-d)]
    (R.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--like", default=None)
    r.add_argument("--stop", default=None, help="'pool', or a generation to stop after; the run is the same and goes on when run again")
    r.add_argument("--go-on", action="store_true", help="breed although the pool said stop (talk first)")
    r.add_argument("--judge", default="jev", choices=["jev", "fake"])
    r.add_argument("--max-usd", type=float, default=0.95, help="hard cap on this run's Jev spend, across resumes")
    r.add_argument("--backend", default="numpy")
    r.add_argument("--sim-batch", type=int, default=None)
    r.add_argument("--config", default=None)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--tastes", default=None, help="other tastes (dry runs)")
    for k, v in (("pool", POOL), ("chunk", CHUNK), ("offer", OFFER), ("gens", GENS), ("children", CHILDREN), ("alone", ALONE)):
        r.add_argument(f"--{k}", type=int, default=v, help="override (dry runs only)")
    c = sub.add_parser("cards")
    c.add_argument("--out", required=True)
    c.add_argument("--force", action="store_true")
    q = sub.add_parser("report")
    q.add_argument("--out", required=True)
    q.add_argument("--answers", default=None, help='the line from the cards page: "Pilot cards: 1L 2R 3? ..."')
    q.add_argument("--without-cards", action="store_true")
    a = p.parse_args()
    {"run": run, "cards": cards, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
