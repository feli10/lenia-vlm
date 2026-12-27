"""Breeding by taste (12-26, ours; step 2 of the project doc "Crowd of tastes - design", after the personalities in Sam's
Picbreeder paper, arXiv 2605.23908). An agent has one short taste (lenia.prompts.TASTES). It starts from a world and breeds: Jev
says how likely this person would be to choose each child, and the child it likes best becomes the next parent. Nothing is thrown out.

  python scripts/taste_search.py run --out RUNS/taste-pilot --like RUNS/asal-illum-s1 --starts s044,s048 --backend auto     # pilot
  python scripts/taste_search.py cards --out RUNS/taste-pilot            # Felix's blind page; no calls. Before `report`
  python scripts/taste_search.py report --out RUNS/taste-pilot --answers "Breeding cards: 1L 2R ..."                        # no calls
  python scripts/taste_search.py run --out RUNS/crowd-s4 --like RUNS/asal-illum-s1 --sessions 100 --arm crowd               # step 2
  Offline dry run: python3 tests/test_taste_search.py (fake judge, 64 px worlds).

Two ways to run
  --starts    PILOT. Every taste of --tastes breeds from every start, and all agents are offered the same children as long as they
              have the same parent. So what differs between two agents from one start can only come from their choices.
  --sessions  SEARCH. Sessions run --at-once at a time. Each agent sees --show random worlds of everything made so far (the 64 seeds
              at first) and starts from the one it likes best. --arm crowd: a different taste per session; one: every agent has the
              single taste prompts.TASTE_ONE; none: starts and parents are picked at random, no judge.
Both: 8 generations of 8 children.

Breeding rule: not the design's first version ("keep the best child or the parent", mutation 3.0). Our own October runs had shown
that it stalls: children of a well-liked world scored no better than children of the start, so nothing beat the parent again
(project doc "Stage 1 - expedition v3"). Taken over from what those runs settled on ("Stage 1 - CLIP bench"):
  - the best child ALWAYS replaces the parent, even if the parent scored higher (comma selection, Rechenberg; Schwefel);
  - mutation shrinks from 2.0 to 0.8 over the session, without ring edits;
  - every world grows from the same smoothed noise (not from its parent's body).
Because a parent can be worse than its own parent, a session's result is its FAVOURITE: the world on its path with the highest answer.
Kept from the other searches: the grid-noise rule (texture > max_texture is never shown to anyone), the 64 seeds, 2,700 steps.

Jev sees exactly step 1's picture (taste_read.py): five moments, 300 steps apart, cropped to the world. One request per world, with
one question for each agent that is choosing among its litter; about $0.000075 for one question.
After a pilot, the starts and favourites are asked about once more, mirrored and by all the pilot's tastes (`check.json`): the
answers that did the choosing are too high for the worlds they chose, a second reading is not.

Pilot marks (ours, set before the run)
  by eye     Felix, blind: a taste and the favourites of two agents from the same start, "which would this person pick?" He picks the
             right agent's world on at least 28 of 40 cards (chance 20; odds of 0.8% if the cards were independent. They are not
             quite: each agent is the right answer on two cards. In the worst case that makes it 6%).
  by Jev     on the second reading, an agent's favourite is the best of the ten for its own taste in at least 8 of 20 sessions
             (chance 2). Jev did the choosing, so this only shows that the choices were more than reading noise.
  Both: run the six searches. Only by Jev: the pull is real but too weak to see; breed longer or with larger litters. Neither: look at
  the litters first, siblings may be too alike or too random to choose from.
The children's average answer per generation is reported too: it is not inflated by choosing, so it shows whether breeding builds up.

Pilot tastes: chosen by rule from step 1, before breeding anything: "breaks into many pieces" and "settles" (events Jev's answers
matched with Felix's), plus the eight tastes about looks whose rankings agreed least with each other. Left out: tastes that depend on
the crop (14, 15, 44), or that Felix or an earlier check found loose (21, 34, 97, 98), or that no world fitted (best answer < 0.6).

Writes <out>: state.json (settings), steps/rRR_gG.json (worlds with their rules, every answer, every choice; a step counts once this
file exists, so a stopped run resumes at the last whole generation), frames/ (the five moments), films/ (25 moments of
every chosen child, and of a pilot's starts), ask_cache.sqlite.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import asal_illum as AI
import change_read as CR
import taste_read as TR
from lenia import backend, seeds
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, AskQuery, BudgetError, Judge, load_env
from lenia.mace import mutate, texture
from lenia.prompts import TASTE_ABOUT, TASTE_ASK, TASTE_ONE, TASTE_VIEWS, TASTES
from lenia.sim import Rule

PILOT = [4, 11, 28, 29, 42, 47, 51, 88, 91, 94]
GENS, CHILDREN, SHOW, AT_ONCE = 8, 8, 20, 10
SCHED = (2.0, 0.8)                                                  # mutation scale, first to last generation
N_FILM, MOMENTS = 25, [0, 6, 12, 18, 24]                            # a film every 50 steps; Jev sees every sixth
CALL_USD = (1552 * 336 / 18 ** 2 + 180) * JEV_USD_PER_TOKEN         # measured in step 1: $0.000075
ONE = 0                                                             # taste number of the `one` arm
DIGITS = np.frombuffer(zlib.decompress(base64.b64decode(  # "1".."5" as drawn on step 1's pictures
    "eNrt1l1IU2EYB/DXnK5EtHSQzqmTMiRDxCyw1oViil0YRImC2E1fRBADvRIvEhr0AaLQhYagEYk3EmSKohIWiiGkLgfrohosNV1fy3RT1t8Upuzs/8KE4cXyf3l+8DzPeXjPyxFiRxOea+yaB7L9pRIbIVI+3nDhDJX1ZOxKEEWFzewPVEItx6p7P/xZND9MUYLeuwDnOYWkmu8XpUdpq2axpOdFs1y4J+k3hH6JdGCAwx4bGrhchyeLv9UimihoP2JMzUAzjak4BgfewXqQQcxbfNIxiB6BPY3BvleYO8JA3YeFTDqvYesgfg5UQi6xZU8mv7ttzwx+8tS7grtKaXx8MTNaUzAMXOJF905jSNLPhBmJ3IGFg2ocj+joed2wJfo9Prw+s7tFK7hgooJ2iTvR7EG1ZDYjljSS/QGFXOKBEi618PiOffT1zZwEVayhFWhXfGybB/F5lK+EnTSN2Fd/W9oKxX+RSAtwi0odJJK+bP3JZRBnHVQuo1NQiV9warm0wSio5GNSRUVt/XtKUKlHq6CS4f6m4dKDq4LL+61bDI4AxRuHZNfBlpDJDe8+7duRN9JqwRWHedk59SBZOrWzVClVzcWpkbprs3BJfvuSv+KFpF8NXGoup4E0qei3WU03h5e+Tw6N3j6eEJF0ZQauHHb1/8uv88oyuabRLys/xuoTd/7QrAEIXoaO")), np.uint8).reshape(5, 26, 26)


def text_of(t: int) -> str:
    return TASTE_ONE if t == ONE else TASTES[t]


# ---------- growing and drawing ----------

def crop_of(film: np.ndarray) -> list:
    """(moments, C, S, S) uint8 -> [cy, cx, side]: the smallest box (the edges wrap) around everything the world ever covers, one per
    film, at least 64 cells. The rule behind step 1's pictures."""
    s = film.shape[-1]
    m = film.astype(np.float32).sum(1).max(0) > 0.12 * 255

    def span(v):
        i = np.nonzero(v)[0]
        if len(i) == 0:
            return 0, s
        gap = np.diff(np.r_[i, i[0] + s])
        j = int(gap.argmax())
        return int(i[(j + 1) % len(i)]), s - int(gap[j]) + 1
    (a, h), (b, w) = span(m.any(1)), span(m.any(0))
    return [int(a + h / 2) % s, int(b + w / 2) % s, int(min(s, max(64, max(h, w) + 8)))]


def grow(rules: list, ea) -> list:
    """Every rule from the one fixed start -> [(film (25, 3, S, S) uint8 on one brightness scale, texture of the last moment)]."""
    shape, total, every = (ea.size, ea.size), ea.warmup + ea.render, ea.render // (N_FILM - 1)
    A0 = seeds.smooth_noise(ea.R, shape, 3, seed=ea.start_seed, size_r=3.0)
    out = []
    for k in range(0, len(rules), ea.sim_batch):
        rr = rules[k:k + ea.sim_batch]
        b, A, keep = backend.make_batch(rr, shape), backend.to_device(np.stack([A0] * len(rr))), []
        for t in range(1, total + 1):
            A = b.step(A)
            if t >= total - every * (N_FILM - 1) and (total - t) % every == 0:
                keep.append(backend.to_numpy(A).copy())
        for f in np.stack(keep, 1):
            scale = max(float(np.percentile(f, 99.5)), 1e-6)
            out.append(((np.clip(f / scale, 0, 1) * 255).astype(np.uint8), float(texture(f[-1]))))
    return out


def picture(frames: np.ndarray, crop: list, mirror: bool = False) -> np.ndarray:
    """Five moments -> the picture Jev sees, the same pixels as in step 1."""
    t = np.stack([TR.tile(f, crop) for f in frames])
    return CR.strip(t[:, :, ::-1] if mirror else t, DIGITS, [0, 1, 2, 3, 4])


def scale_at(g: int, gens: int) -> float:
    return SCHED[0] * (SCHED[1] / SCHED[0]) ** ((g - 1) / max(gens - 1, 1))


def litter(parent: dict, g: int, salt: int, a: dict) -> list:
    """The children of a world in generation g: the same ones whoever breeds it, unless salt differs."""
    rng = np.random.default_rng([a["seed"], 877, g, salt, zlib.crc32(parent["id"].encode())])
    s, out = scale_at(g, a["gens"]), []
    par = Rule.from_dict(parent["rule"])
    for _ in range(a["children"]):
        m = mutate(par, rng, s, 0.0)
        m.flow = "mace"
        m.beta = float(np.clip(par.beta * np.exp(rng.normal(0, 0.1 * min(1.0, s / 3.0))), 0.5, 4.0))
        out.append(m)
    return out


# ---------- the run's files ----------

class Run:
    def __init__(self, out: Path):
        self.out = Path(out)
        st = json.loads((self.out / "state.json").read_text())
        self.a, self.ea = st["args"], argparse.Namespace(**st["settings"])
        self.steps = [json.loads(f.read_text()) for f in sorted((self.out / "steps").glob("r*_g*.json"))]
        self.world, self.sessions = {}, {}
        for s in self.steps:
            self.take(s)

    def take(self, s: dict) -> None:
        for w in s["worlds"]:
            self.world[w["id"]] = {**w, "file": f"r{s['round']:02d}_g{s['gen']}"}
        for x in s["sessions"]:
            S = self.sessions.setdefault(x["n"], {"n": x["n"], "taste": x["taste"], "path": []})
            S["path"].append({k: x[k] for k in ("world", "p", "mean", "asked")})

    def save(self, s: dict, films: dict) -> None:
        name = f"r{s['round']:02d}_g{s['gen']}"
        if s["worlds"]:
            AI.save_npz(self.out / "frames" / f"{name}.npz", ids=np.array([w["id"] for w in s["worlds"]]),
                        frames=np.stack([films[w["id"]][MOMENTS] for w in s["worlds"]]))
        for x in s["sessions"]:
            f = self.out / "films" / f"{x['world']}.npz"
            if x["world"] in films and not f.exists():
                AI.save_npz(f, film=films[x["world"]])
        tmp = self.out / "steps" / f"{name}.tmp"
        tmp.write_text(json.dumps(s))
        tmp.replace(self.out / "steps" / f"{name}.json")
        self.steps.append(s)
        self.take(s)

    @lru_cache(maxsize=24)
    def _frames(self, file: str) -> dict:
        d = np.load(self.out / "frames" / f"{file}.npz")
        return dict(zip([str(i) for i in d["ids"]], d["frames"]))

    def pic(self, wid: str, mirror: bool = False) -> np.ndarray:
        w = self.world[wid]
        return picture(self._frames(w["file"])[wid], w["crop"], mirror)

    def favourite(self, n: int) -> dict:
        """The world on the session's path with the highest answer (the first of equals)."""
        return max(self.sessions[n]["path"], key=lambda x: -1 if x["p"] is None else x["p"])


def make_judge(name: str, cache: Path, max_usd: float, config=None) -> Judge:
    cfg = load(config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][name], "max_run_usd": max_usd,
          "est_cost_per_call_usd": 0.0 if name == "fake" else CALL_USD}
    return Judge(name, jc, cache, yes=True, log=lambda m: print(m, file=sys.stderr, flush=True) if "WARNING" in m or "failed" in m else None)


def ask(judge: Judge, wants: dict, pics: dict, desc: str) -> dict:
    """wants: {world: [tastes]} -> {(world, taste): P(this person would choose it)}; a failed request leaves its answers out."""
    about = TASTE_ABOUT.replace("{VIEW}", TASTE_VIEWS["plain"])
    ids = [w for w in wants if wants[w]]
    qs = [AskQuery(pics[w], about, {f"t{t}": {"type": "noul", "instructions": TASTE_ASK.replace("{T}", text_of(t))} for t in wants[w]})
          for w in ids]
    return {(w, int(k[1:])): p for w, r in zip(ids, judge.ask_many(qs, desc) if qs else []) if r for k, p in r.items()}


# ---------- run ----------

def start_state(a) -> dict:
    like = json.loads((Path(a.like) / "state.json").read_text())
    s = dict(like["settings"])
    for k in ("size", "warmup", "render", "init", "init_seed", "R"):
        if getattr(a, k) is not None:
            s[k] = getattr(a, k)
    tastes = [int(t) for t in a.tastes.split(",")] if a.tastes else PILOT if a.starts else list(TASTES)
    if a.starts and a.arm != "crowd":
        sys.exit("--starts compares tastes with each other, so it needs --arm crowd")
    return {"args": {"arm": a.arm, "starts": a.starts.split(",") if a.starts else None, "sessions": None if a.starts else a.sessions,
                     "tastes": tastes, "gens": a.gens, "children": a.children, "show": a.show, "at_once": a.at_once, "seed": a.seed,
                     "judge": a.judge, "sched": list(SCHED)}, "settings": s, "like": str(a.like)}


def plan(a: dict) -> list:
    """-> rounds of sessions [(n, taste, start or None)]."""
    if a["starts"]:
        return [[(i, t, s) for i, (s, t) in enumerate((s, t) for s in a["starts"] for t in a["tastes"])]]
    order = [a["tastes"][i] for i in np.random.default_rng([a["seed"], 31]).permutation(len(a["tastes"]))]
    ss = [(n, ONE if a["arm"] == "one" else order[n % len(order)], None) for n in range(a["sessions"])]
    return [ss[i:i + a["at_once"]] for i in range(0, len(ss), a["at_once"])]


def run(a) -> None:
    out = Path(a.out)
    if not (out / "state.json").exists():
        if not a.like or bool(a.starts) == bool(a.sessions):
            sys.exit("a new run needs --like, and either --starts (pilot) or --sessions (search)")
        for d in ("steps", "frames", "films"):
            (out / d).mkdir(parents=True, exist_ok=True)
        (out / "state.json").write_text(json.dumps(start_state(a), indent=1))
    backend.configure(a.backend)
    R = Run(out)
    g, ea = R.a, R.ea
    if a.sim_batch:
        ea.sim_batch = a.sim_batch
    judged = g["arm"] != "none"
    judge = make_judge(g["judge"], out / "ask_cache.sqlite", a.max_usd, a.config)
    if judged and g["judge"] != "fake" and not judge._key_value():
        sys.exit("TYPESAFE_API_KEY is not set (.env): stopping before any simulation")
    rounds = plan(g)
    n_all = sum(map(len, rounds))
    print(f"{n_all} sessions of {g['gens']} generations x {g['children']} children, at most {n_all * g['gens'] * g['children']:,} new "
          f"worlds; mutation {SCHED[0]} to {SCHED[1]}; {ea.warmup + ea.render} steps, {ea.size} px, grid noise above {ea.max_texture}; "
          f"judge: {g['judge'] if judged else 'none'}, about ${n_all * g['gens'] * g['children'] * CALL_USD * judged:.2f}, stops at "
          f"${a.max_usd}; {len(R.steps)} generations done already", file=sys.stderr)
    done = {(s["round"], s["gen"]) for s in R.steps}
    seed_rule = {f"s{i:03d}": r for i, r in enumerate(AI.seed_rules(ea))}
    for r, group in enumerate(rounds):
        for gen in range(g["gens"] + 1):
            if (r, gen) in done:
                continue
            t0 = time.time()
            try:
                s, films = (first if gen == 0 else generation)(R, judge if judged else None, r, gen, group, seed_rule)
            except BudgetError as e:                                      # whole generations stand; paid answers are cached
                sys.exit(f"stopped in round {r}, generation {gen}: {e}")
            s["sec"], s["spent_usd"] = round(time.time() - t0, 1), round(judge.cache.total_cost(), 5)
            R.save(s, films)
            miss = sum(x["asked"][0] - x["asked"][1] for x in s["sessions"])
            print(f"round {r + 1} of {len(rounds)}, generation {gen} of {g['gens']}: {len(s['worlds'])} worlds grown "
                  f"({sum(w['noise'] for w in s['worlds'])} grid noise), {len(R.world):,} in all, judge ${s['spent_usd']:.3f}, "
                  f"{s['sec']:.0f} s{f', {miss} ANSWERS MISSING' if miss else ''}", file=sys.stderr, flush=True)
    if g["starts"] and not (out / "check.json").exists():
        second_reading(R, judge)
    print(f"Finished: {len(R.world):,} worlds, ${judge.cache.total_cost():.3f}. Nothing about the choices is printed, so that the cards "
          "stay blind.")


def grown(rules: list, ids: list, extra: list, ea) -> tuple:
    """-> (world records, {id: film})."""
    worlds, films = [], {}
    for i, rule, x, (film, tex) in zip(ids, rules, extra, grow(rules, ea) if rules else []):
        films[i] = film
        worlds.append({"id": i, **x, "texture": round(tex, 4), "noise": bool(ea.max_texture > 0 and tex > ea.max_texture),
                       "crop": crop_of(film), "rule": rule.to_dict()})
    return worlds, films


def pick(cands: list, ps: dict, rng) -> tuple:
    """The candidate with the highest answer (a random one of equals; random altogether without answers) -> (id, p, mean p)."""
    if not ps:
        return cands[int(rng.integers(len(cands)))], None, None
    best = max(ps.values())
    top = [c for c in cands if ps.get(c) == best]
    return top[int(rng.integers(len(top)))], best, round(float(np.mean(list(ps.values()))), 4)


def first(R: Run, judge, r: int, gen: int, group: list, seed_rule: dict) -> tuple:
    """Generation 0: where each session of the round starts."""
    g = R.a
    need = [] if r else (g["starts"] or list(seed_rule))
    worlds, films = grown([seed_rule[i] for i in need], need, [{"parent": None, "root": i} for i in need], R.ea)
    if g["starts"] and any(w["noise"] for w in worlds):
        sys.exit(f"a start is grid noise under this run's rule: {[w['id'] for w in worlds if w['noise']]}")
    here = {w["id"]: w for w in worlds}
    pool = [i for i, w in {**R.world, **here}.items() if not w["noise"]]
    options = {}
    for n, t, s in group:
        rng = np.random.default_rng([g["seed"], 53, n])
        options[n] = [s] if s else [pool[i] for i in rng.choice(len(pool), min(g["show"], len(pool)), replace=False)]
    P = {}
    if judge:
        wants = {}
        for n, t, _ in group:
            for w in options[n]:
                wants.setdefault(w, [])
                if t not in wants[w]:
                    wants[w].append(t)
        P = ask(judge, wants, {w: picture(films[w][MOMENTS], here[w]["crop"]) if w in here else R.pic(w) for w in wants}, "starts")
    ss = []
    for n, t, s in group:
        ps = {w: P[w, t] for w in options[n] if (w, t) in P}
        w, p, mean = pick(options[n], ps, np.random.default_rng([g["seed"], 59, n]))
        ss.append({"n": n, "taste": t, "world": w, "p": p, "mean": mean, "asked": [len(options[n]) * bool(judge), len(ps)], "options": options[n]})
    return {"round": r, "gen": 0, "worlds": worlds, "answers": [[w, t, p] for (w, t), p in P.items()], "sessions": ss}, films


def generation(R: Run, judge, r: int, gen: int, group: list, seed_rule: dict) -> tuple:
    g = R.a
    kids, rules, ids, extra = {}, [], [], []
    for n, _, s in group:
        par = R.sessions[n]["path"][gen - 1]["world"]
        k = (par, 0 if s else n + 1)
        if k not in kids:
            kids[k] = []
            for m in litter(R.world[par], gen, k[1], g):
                i = f"r{r:02d}g{gen}_{len(ids):03d}"
                kids[k].append(i)
                ids.append(i)
                rules.append(m)
                extra.append({"parent": par, "root": R.world[par]["root"]})
    worlds, films = grown(rules, ids, extra, R.ea)
    here = {w["id"]: w for w in worlds}
    mine = {n: [i for i in kids[R.sessions[n]["path"][gen - 1]["world"], 0 if s else n + 1] if not here[i]["noise"]] for n, _, s in group}
    P = {}
    if judge:
        wants = {}
        for n, t, _ in group:
            for i in mine[n]:
                wants.setdefault(i, [])
                if t not in wants[i]:
                    wants[i].append(t)
        P = ask(judge, wants, {i: picture(films[i][MOMENTS], here[i]["crop"]) for i in wants}, f"generation {gen}")
    ss = []
    for n, t, _ in group:
        ps = {i: P[i, t] for i in mine[n] if (i, t) in P}
        last = R.sessions[n]["path"][gen - 1]
        if mine[n] and (ps or not judge):
            w, p, mean = pick(mine[n], ps, np.random.default_rng([g["seed"], 61, n, gen]))
        else:                                                             # a whole litter of grid noise or failed calls: breed the parent again
            w, p, mean = last["world"], last["p"], None
        ss.append({"n": n, "taste": t, "world": w, "p": p, "mean": mean, "asked": [len(mine[n]) * bool(judge), len(ps)]})
    return {"round": r, "gen": gen, "worlds": worlds, "answers": [[w, t, p] for (w, t), p in P.items()], "sessions": ss}, films


def second_reading(R: Run, judge) -> None:
    """The starts and favourites once more, mirrored, with every pilot taste asked in another order."""
    ids = sorted({R.favourite(n)["world"] for n in R.sessions} | set(R.a["starts"]))
    wants = {w: random.Random(f"{w}-second").sample(R.a["tastes"], len(R.a["tastes"])) for w in ids}
    P = ask(judge, wants, {w: R.pic(w, mirror=True) for w in ids}, "second reading")
    if len(P) < len(ids) * len(R.a["tastes"]):
        print(f"WARNING: {len(ids) * len(R.a['tastes']) - len(P)} answers of the second reading are missing; run the same command again",
              file=sys.stderr)
        return
    (R.out / "check.json").write_text(json.dumps([[w, t, p] for (w, t), p in P.items()]))


# ---------- the pilot's cards and report ----------

def loop(film: np.ndarray, crop: list, px: int = 250) -> str:
    fr = [Image.fromarray(TR.tile(f, crop, px)) for f in film]
    b = io.BytesIO()
    fr[0].save(b, "WEBP", save_all=True, append_images=fr[1:], duration=[140] * (len(fr) - 1) + [900], loop=0, quality=62, method=4)
    return base64.b64encode(b.getvalue()).decode()


def by_start(R: Run) -> dict:
    """-> {start: {taste: favourite world id}}"""
    out = {}
    for n, S in R.sessions.items():
        out.setdefault(S["path"][0]["world"], {})[S["taste"]] = R.favourite(n)["world"]
    return out


def cards(a) -> None:
    R = Run(a.out)
    if not R.a["starts"]:
        sys.exit("cards are for a pilot (--starts)")
    if len(R.steps) < R.a["gens"] + 1:
        sys.exit(f"the run has {len(R.steps)} of {R.a['gens'] + 1} generations: finish it first")
    if (R.out / "cards_key.json").exists() and not a.force:
        sys.exit("cards_key.json exists (Felix's answers refer to it); --force makes new cards")
    rng = random.Random(20261231)
    films = lambda w: np.load(R.out / "films" / f"{w}.npz")["film"]        # noqa: E731
    deck, skipped = [], 0
    for s, fav in by_start(R).items():
        ring = rng.sample(sorted(fav), len(fav))                          # each agent is right on two cards and wrong on about two
        for off in (1, 3):
            for i, t in enumerate(ring):
                other = next((ring[(i + off + k) % len(ring)] for k in range(len(ring))
                              if ring[(i + off + k) % len(ring)] != t and not np.array_equal(films(fav[ring[(i + off + k) % len(ring)]]), films(fav[t]))), None)
                if other is None:
                    skipped += 1
                else:
                    deck.append((s, t, other, fav[t], fav[other]))
    rng.shuffle(deck)
    side = [i % 2 == 0 for i in range(len(deck))]
    rng.shuffle(side)
    key = [{"card": i + 1, "start": s, "taste": t, "against": o, "left": x if l else y, "right": y if l else x, "right_answer": "L" if l else "R"}
           for i, ((s, t, o, x, y), l) in enumerate(zip(deck, side))]
    (R.out / "cards_key.json").write_text(json.dumps(key, indent=1))
    use = {w: k for k, w in enumerate(sorted({c[x] for c in key for x in ("left", "right")}))}
    page = TR.PAGE.replace("/*CARDS*/", json.dumps([[TASTES[c["taste"]], use[c["left"]], use[c["right"]]] for c in key])).replace(
        "/*LOOPS*/", json.dumps({k: loop(films(w), R.world[w]["crop"]) for w, k in use.items()})).replace(
        '"taste-cards"', json.dumps(f"breeding-cards-{R.out.name}")).replace("Taste cards: ", "Breeding cards: ")
    (R.out / "cards.html").write_text(page)
    print(f"{len(key)} cards ({skipped} left out: the agent's world was the same as everyone else's). Open {R.out / 'cards.html'}; "
          "don't open cards_key.json or run `report` before they are done.")


def sheet(R: Run, fav: dict) -> None:
    """Every start, and what each taste made of it (the last of the five moments)."""
    px, cols, top = 220, 6, 40
    font = ImageFont.load_default(size=13)
    rows = []
    for s, f in fav.items():
        cells = [("Start " + s, s)] + [(TASTES[t].replace("I like it when ", "").replace("I like ", "").rstrip("."), w) for t, w in sorted(f.items())]
        for i in range(0, len(cells), cols):
            im = Image.new("RGB", (cols * px, px + top), (255, 255, 255))
            d = ImageDraw.Draw(im)
            for k, (name, w) in enumerate(cells[i:i + cols]):
                words, lines = name.split(), [""]
                for x in words:
                    if d.textlength(f"{lines[-1]} {x}", font=font) > px - 10:
                        lines.append("")
                    lines[-1] = f"{lines[-1]} {x}".strip()
                d.multiline_text((k * px + 4, 3), "\n".join(lines[:2]), fill=(0, 0, 0), font=font, spacing=2)
                im.paste(Image.fromarray(TR.tile(R._frames(R.world[w]["file"])[w][-1], R.world[w]["crop"], px - 6)), (k * px + 3, top))
            rows.append(np.asarray(im))
    Image.fromarray(np.concatenate(rows)).save(R.out / "sheet.png")


def report(a) -> None:
    R = Run(a.out)
    g, T = R.a, R.a["tastes"]
    fav = by_start(R)
    P = {(w, t): p for w, t, p in json.loads((R.out / "check.json").read_text())}
    Q = {s: np.array([[P[fav[s][u], t] for u in T] for t in T]) for s in fav}          # [taste asking, agent that bred it]
    adv = lambda q: float(np.mean([q[i, i] - np.delete(q[i], i).mean() for i in range(len(q))]))    # noqa: E731
    best = {s: [bool(q[i, i] > np.delete(q[i], i).max()) for i in range(len(q))] for s, q in Q.items()}      # a tie is not a win
    rng, obs = np.random.default_rng(0), np.mean([adv(q) for q in Q.values()])
    null = [np.mean([adv(q[:, rng.permutation(len(q))]) for q in Q.values()]) for _ in range(5000)]
    n_best, n_all = sum(map(sum, best.values())), len(T) * len(fav)
    L = [f"# Does breeding by taste work? ({R.out.name}; judge {g['judge']}, ${R.steps[-1]['spent_usd']:.3f} before the second reading)", "",
         f"{n_all} sessions from {len(fav)} starts, {len(R.world):,} worlds.", "", "## The two marks", "", "| mark | result | hoped for |", "|---|---|---|"]
    ans, key = {}, []
    f = R.out / "answers.json"
    if a.answers:
        got, n = {x[:-1]: x[-1] for x in a.answers.split(":")[-1].split()}, len(json.loads((R.out / "cards_key.json").read_text()))
        if len(got) != n or not set(got.values()) <= set("LR?"):
            sys.exit(f"expected the page's line with {n} answers (1L 2R 3? ...), got {len(got)}: paste it whole. Nothing is shown before that.")
        f.write_text(json.dumps(got))
    if f.exists():
        ans, key = json.loads(f.read_text()), json.loads((R.out / "cards_key.json").read_text())
        ok = {c["card"]: ans.get(str(c["card"])) == c["right_answer"] for c in key}
        L.append(f"| Felix picks the right agent's world | {sum(ok.values())} of {len(key)} cards ({sum(v == '?' for v in ans.values())} can't tell) | "
                 "28 of 40 (chance 20) |")
    else:
        L.append("| Felix picks the right agent's world | cards not done | 28 of 40 (chance 20) |")
    L += [f"| an agent's favourite is the best of the {len(T)} for its own taste, second reading | {n_best} of {n_all} | 8 of 20 (chance 2) |", "",
          f"Second reading: a favourite's answer for its own taste is {obs:+.2f} above the other agents' favourites from the same start "
          f"(shuffled agents: {np.mean(null):+.2f}, 95% below {np.percentile(null, 95):+.2f}; p = {(1 + sum(x >= obs for x in null)) / 5001:.4f}).", "",
          "## Does breeding build up?", "",
          "Average answer of ALL children for the taste that is breeding them. Not inflated by choosing: a rise means that children inherit.", "",
          "| generation | " + " | ".join(str(k) for k in range(g["gens"] + 1)) + " |", "|---" * (g["gens"] + 2) + "|"]
    for s in fav:
        rows = [S["path"] for S in R.sessions.values() if S["path"][0]["world"] == s]
        m = lambda k, f_: "–" if not [r[k][f_] for r in rows if r[k][f_] is not None] else f"{np.mean([r[k][f_] for r in rows if r[k][f_] is not None]):.2f}"   # noqa: E731
        L += [f"| {s}, all children | " + " | ".join(m(k, "mean") for k in range(g["gens"] + 1)) + " |",
              f"| {s}, the chosen one | " + " | ".join(m(k, "p") for k in range(g["gens"] + 1)) + " |"]
    L += ["", "## Every session", "", "Answers for the agent's own taste. The last two columns are the second reading.", "",
          "| start | taste | start's answer | favourite's | from generation | Felix | second: start | second: favourite | best of all? |", "|---" * 9 + "|"]
    for n, S in sorted(R.sessions.items()):
        t, s = S["taste"], S["path"][0]["world"]
        fx = "".join("✓" if ok[c["card"]] else "?" if ans.get(str(c["card"])) == "?" else "✗" for c in key if (c["start"], c["taste"]) == (s, t)) if key else ""
        x = R.favourite(n)
        L.append(f"| {s} | {t} {TASTES[t]} | {S['path'][0]['p']} | {x['p']} | {S['path'].index(x)} | {fx} | {P[s, t]} | {P[x['world'], t]} | "
                 f"{'yes' if best[s][T.index(t)] else ''} |")
    noise = sum(w["noise"] for w in R.world.values())
    L += ["", f"Grid noise: {noise} of {len(R.world)} worlds. Different favourites per start: "
          + ", ".join(f"{s} {len(set(v.values()))} of {len(v)}" for s, v in fav.items()) + "."]
    (R.out / "report.md").write_text("\n".join(L) + "\n")
    sheet(R, fav)
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--like", default=None, help="the ASAL illumination run whose settings and seeds to use")
    r.add_argument("--starts", default=None, help="pilot: seeds every taste breeds from, e.g. s044,s048")
    r.add_argument("--tastes", default=None, help="taste numbers; default: the ten pilot tastes, or all 100 in a search")
    r.add_argument("--sessions", type=int, default=None, help="search: how many sessions")
    r.add_argument("--arm", default="crowd", choices=["crowd", "one", "none"])
    r.add_argument("--gens", type=int, default=GENS)
    r.add_argument("--children", type=int, default=CHILDREN)
    r.add_argument("--show", type=int, default=SHOW, help="search: worlds an agent chooses its start from")
    r.add_argument("--at-once", type=int, default=AT_ONCE, help="search: sessions run together")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--judge", default="jev", choices=["jev", "fake"])
    r.add_argument("--max-usd", type=float, default=0.3, help="hard cap on this run's Jev spend, across resumes (a search needs about 0.8)")
    r.add_argument("--backend", default="numpy")
    r.add_argument("--sim-batch", type=int, default=None)
    r.add_argument("--init-seed", type=int, default=None, help="another draw of the 52 non-founder seeds (5: start 5)")
    for k in ("size", "warmup", "render", "init"):
        r.add_argument(f"--{k}", type=int, default=None, help="override (offline dry runs only)")
    r.add_argument("--R", type=float, default=None, help="override (offline dry runs only)")
    r.add_argument("--config", default=None)
    c = sub.add_parser("cards")
    c.add_argument("--out", required=True)
    c.add_argument("--force", action="store_true")
    q = sub.add_parser("report")
    q.add_argument("--out", required=True)
    q.add_argument("--answers", default=None, help='the line from the cards page, e.g. "Breeding cards: 1L 2R 3? ..."')
    a = p.parse_args()
    {"run": run, "cards": cards, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
