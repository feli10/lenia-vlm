"""The longer crowd (12-30, ours; project doc "Longer crowd - final design"): many agents, each with its own taste, pull the same worlds one after another. Beside
it, visit by visit, the same search with random choices. Does the crowd find worlds that are better than random's, and unlike anything random picking or ASAL's
illumination finds?

  python scripts/long_crowd.py run --out RUNS/long-s1 --pilot RUNS/breed-pays --visits 50 --backend auto --sim-batch 80      # the first 50 visits of each side
  python scripts/long_crowd.py run --out RUNS/long-s1 --backend auto --sim-batch 80                                          # the rest; also after a stop
  python scripts/long_audit.py RUNS/long-s1                                                                                  # written apart: did it follow its rules?
  Illumination from the same starts: asal_illum.py run --out RUNS/long-illum-s1 --like RUNS/full-s1/map --starts RUNS/long-s1/starts.json --moments ...
  Offline: python3 tests/test_long_crowd.py (fake judge; a full-size run on made-up worlds).

Words. VISIT: one agent takes a world, breeds it for 4 generations of 8 children and publishes one. SHELF: the 62 starting worlds and everything a side has
  published so far; each side has its own. CLEAN: a world whose junk score is 0.18 or less (breed_pays.py: the larger of Jev's speckle answer and 0.36 x its fades
  answer). FAMILY: all descendants of one starting world. DEPTH: visits behind a world, its own included; 0 for a start.
Starts. 62 of the pilot's clean fresh worlds, drawn at random, without those Felix saw on his cards. The same for both sides and for illumination.
A visit, for both sides:
  offer      from the side's shelf as it was when the round began: the 20 newest, then 20 at random. A world already taken 3 times is not offered, and at most 3
             worlds of one family are
  takes      crowd: the one its taste likes best. random: any of them
  breeds     4 generations of 8. Mutation 3.0 with ring edits in the first, then 2.0, 1.26, 0.8 without: a leap, then refining. Same rules of growing as always
  parent     crowd: the clean child its taste likes best. random: any clean child. None clean: the least junky one, on both sides
  publishes  crowd: of the clean children that were chosen on the way, the one its taste likes best. random: any of them. None clean: nothing
10 visits at a time (a round). A round's agents don't see each other's worlds, but they do count towards the 3 times. Crowd: every visit draws one of the 100 tastes
at random, so a taste comes back about 5 times.
What Jev is asked. A child: speckle, fades and, in the crowd, its agent's taste. A start or a world the crowd published: all 100 tastes, once.

Why the mutation leaps first (12-30, Claude; this departs from the mark in outside.py, which says to keep the sessions' mutation). Random picking with
illumination's mutation had about twice as many outside worlds as gentle random picking (641 against 245; 689 against 365), but only 2 kinds of its own against
illumination's 23. So strong mutation gets out and something has to build on what it finds. The first crowd, with gentle mutation, hardly got out. The mix
hasn't been tried before; both sides use it.
If Jev can't be reached, a step is tried again after 5, 15 and 30 minutes.

Stops, by the first 50 visits of each side (later the same numbers are only reported; a separate checker also works out every decision again, every 5 rounds):
  under a third of a side's children clean; one family with more than a third of the crowd's published worlds; more than 1% of answers missing.

Writes <out>: state.json, starts.json, steps/rRRR_gG.json (worlds with rules and answers, every choice; a step counts once this file exists), frames/ (five moments
of every world), films/ (25 moments of every start and published world), look/ (for Claude; Felix shouldn't open it, he judges these worlds later), ask_cache.sqlite.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import asal_illum as AI
import breed_pays as BP
import taste_read as TR
import taste_search as TS
from long_audit import audit
from lenia import backend
from lenia.judge import BudgetError, FatalAPIError
from lenia.mace import mutate
from lenia.prompts import GOAL_JUNK, TASTES
from lenia.sim import Rule

ARMS = ("crowd", "random")
STARTS, VISITS, AT_ONCE, GENS, CHILDREN = 62, 500, 10, 4, 8
NEWEST, ANY, TAKES, FAMILY = 20, 20, 3, 3
SCALES, RINGS = [3.0, 2.0, 1.26, 0.8], [1.0, 0.0, 0.0, 0.0]
FIRST, MIN_CLEAN, MAX_FAMILY, CHECK_EVERY, SPACE = 50, 1 / 3, 1 / 3, 5, 3e9      # bytes the whole run needs (70 KB a world, 350 KB a film), with some to spare
PATIENCE = (300, 900, 1800)
JUNK = ["speckle", "fades"]


class Run:
    def __init__(self, out):
        self.out = Path(out)
        st = json.loads((self.out / "state.json").read_text())
        self.a, self.ea, self.texts = st["args"], argparse.Namespace(**st["settings"]), st["texts"]
        self.world, self.visit, self.likes, self.steps = {}, {}, {}, []
        self.shelf, self.taken, self.films = {k: [] for k in ARMS}, {k: {} for k in ARMS}, {}
        self.started = (self.out / "starts.json").exists()
        if self.started:
            self.begin(json.loads((self.out / "starts.json").read_text()))
        files = sorted((self.out / "steps").glob("r*_g*.json"))
        want = [name(r, g) for r in range(self.rounds) for g in range(self.a["gens"] + 1)][:len(files)]
        if [f.stem for f in files] != want:
            sys.exit(f"STOPPED: a step is missing in {self.out}/steps although later ones are there. Show this to Claude.")
        for f in files:
            self.take(json.loads(f.read_text()))

    @property
    def rounds(self) -> int:
        return -(-self.a["visits"] // self.a["at_once"])

    def begin(self, s: dict) -> None:
        for w in s["worlds"]:
            self.world[w["id"]] = {**w, "file": "starts", "depth": 0}
            for k in ARMS:
                self.shelf[k].append(w["id"])
        self.likes.update(s["tastes"])

    def take(self, s: dict) -> None:
        """A saved step becomes part of the run."""
        self.steps.append(s)
        for w in s["worlds"]:
            self.world[w["id"]] = {**w, "file": name(s["round"], s["gen"])}
        for v in s["visits"]:
            key = v["arm"], v["n"]
            if s["gen"] == 0:
                self.visit[key] = {"taste": v["taste"], "path": [v["world"]], "published": None}
                self.taken[v["arm"]][v["world"]] = self.taken[v["arm"]].get(v["world"], 0) + 1
            else:
                self.visit[key]["path"].append(v["world"])
            if v.get("published"):
                self.visit[key]["published"] = v["published"]
                self.world[v["published"]]["depth"] = self.world[self.visit[key]["path"][0]]["depth"] + 1
                self.shelf[v["arm"]].append(v["published"])                  # in the order of the visits; seen from the next round on
        self.likes.update(s.get("tastes", {}))

    def ok(self, i: str) -> bool:
        """Can be shown and has its answers."""
        return not self.world[i]["noise"] and self.world[i]["p"] is not None

    def junk(self, i: str) -> float:
        return BP.junk_of(self.world[i]["p"])

    def clean(self, i: str) -> bool:
        return self.ok(i) and self.junk(i) <= self.a["clean"]

    @lru_cache(maxsize=6)
    def frames(self, file: str) -> dict:
        d = np.load(self.out / "frames" / f"{file}.npz")
        return dict(zip([str(i) for i in d["ids"]], d["frames"]))

    def moments(self, i: str) -> np.ndarray:
        return self.frames(self.world[i]["file"])[i]

    def picture(self, i: str) -> np.ndarray:
        return BP.draw(self.moments(i), self.world[i]["crop"])


def name(r: int, g: int) -> str:
    return f"r{r:03d}_g{g}"


def rng_of(a: dict, what: int, arm: str, n: int, g: int = 0):
    return np.random.default_rng([a["seed"], what, ARMS.index(arm), n, g])


# ---------- the rules ----------

def offer(shelf: list, root: dict, taken: dict, a: dict, rng) -> list:
    """What one agent is shown: the newest of the shelf, then random ones, never one that was taken too often or too many of one family."""
    out, fam = [], {}

    def add(order, k: int) -> None:
        for i in order:
            if k == 0:
                return
            if i not in out and taken.get(i, 0) < a["takes"] and fam.get(root[i], 0) < a["family"]:
                out.append(i)
                fam[root[i]] = fam.get(root[i], 0) + 1
                k -= 1
    add(reversed(shelf), a["newest"])
    add([shelf[j] for j in rng.permutation(len(shelf))], a["any"])
    return out


def litter(parent: dict, arm: str, n: int, g: int, a: dict) -> list:
    """The children of one visit's generation. taste_search.litter's mutation with this run's strengths."""
    rng, s, par, out = rng_of(a, 877, arm, n, g), a["scales"][g - 1], Rule.from_dict(parent["rule"]), []
    for _ in range(a["children"]):
        m = mutate(par, rng, s, a["rings"][g - 1])
        m.flow = "mace"
        m.beta = float(np.clip(par.beta * np.exp(rng.normal(0, 0.1 * min(1.0, s / 3.0))), 0.5, 4.0))
        out.append(m)
    return out


def any_of(ids: list, rng) -> str:
    return ids[int(rng.integers(len(ids)))]


# ---------- the steps ----------

def new_run(a, out: Path) -> None:
    if not a.pilot:
        sys.exit("a new run needs --pilot (the breed_pays.py run whose clean fresh worlds are the starts)")
    st = json.loads((Path(a.pilot) / "state.json").read_text())
    tastes = [int(t) for t in a.tastes.split(",")] if a.tastes else sorted(TASTES)
    for d in ("steps", "frames", "films", "look"):
        (out / d).mkdir(parents=True, exist_ok=True)
    BP.dump(out / "state.json", {"args": {"tastes": tastes, "starts": a.starts, "visits": a.size, "at_once": a.at_once, "gens": GENS, "children": CHILDREN, "newest": NEWEST, "any": ANY,
                                          "takes": TAKES, "family": FAMILY, "scales": SCALES, "rings": RINGS, "clean": BP.CLEAN, "fades": BP.FADES, "seed": a.seed, "judge": a.judge},
                                 "settings": st["settings"], "pilot": str(a.pilot), "texts": BP.texts_of(tastes)})


def make_starts(R: Run, judge, pilot: Path) -> None:
    """Draw the starts from the pilot's clean fresh worlds, copy their pictures and films, ask about all tastes."""
    P, a = BP.Run(pilot), R.a
    seen = {c[x] for c in json.loads((pilot / "cards_key.json").read_text()) for x in ("left", "right")}
    clean = [w["id"] for w in P.pool if P.clean(w["id"])]
    can = [i for i in clean if i not in seen]
    if len(can) < a["starts"]:
        sys.exit(f"STOPPED: only {len(can)} clean worlds in {pilot} that Felix hasn't seen, {a['starts']} are needed")
    ids = sorted(str(x) for x in np.random.default_rng([a["seed"], 73]).choice(can, a["starts"], replace=False))
    np.random.default_rng([a["seed"], 74]).shuffle(ids)                      # their order on the shelf: "newest" means nothing among the starts
    frames = np.stack([P.frames(P.world[i]["file"])[i] for i in ids])
    films = {i: P.film(i) for i in ids}
    if any(not np.array_equal(films[i][TS.MOMENTS], f) for i, f in zip(ids, frames)):
        sys.exit("STOPPED: a start's film is not the film of its pictures. Show this to Claude.")
    AI.save_npz(R.out / "frames" / "starts.npz", ids=np.array(ids), frames=frames)
    for i in ids:
        AI.save_npz(R.out / "films" / f"{i}.npz", film=films[i])
    worlds = [{**{k: P.world[i][k] for k in ("id", "texture", "noise", "crop", "rule")}, "parent": None, "root": i, "p": {q: P.world[i]["p"][q] for q in JUNK}} for i in ids]
    got = all_tastes(R, judge, {w["id"]: BP.draw(films[w["id"]][TS.MOMENTS], w["crop"]) for w in worlds}, "starts, all tastes")
    BP.dump(R.out / "starts.json", {"worlds": worlds, "tastes": got, "clean": len(clean), "seen": len(seen & set(clean))})
    R.__init__(R.out)
    print(f"{len(ids)} starts from {len(clean)} clean fresh worlds ({len(seen & set(clean))} left out because Felix saw them), judge ${judge.cache.total_cost():.3f}", file=sys.stderr, flush=True)


def all_tastes(R: Run, judge, pics: dict, desc: str) -> dict:
    """{world: {taste: answer}}: what every taste says about a world on the shelf. Nobody can choose without it, so all have to be there."""
    got = BP.ask(judge, {i: (im, [f"t{t}" for t in R.a["tastes"]]) for i, im in pics.items()}, desc)
    if len(got) < len(pics):
        sys.exit(f"STOPPED: Jev gave no answer about {len(pics) - len(got)} of {len(pics)} worlds ({desc}). This step was not saved. Run the same cell again later: paid answers are kept.")
    return got


def visits_of(R: Run, r: int) -> list:
    return [(k, n) for n in range(r * R.a["at_once"], min((r + 1) * R.a["at_once"], R.a["visits"])) for k in ARMS]


def takes(R: Run, r: int) -> dict:
    """Generation 0: which world every visit of the round takes. Nothing is grown or asked."""
    a, taken, out = R.a, {k: dict(R.taken[k]) for k in ARMS}, []
    root = {i: w["root"] for i, w in R.world.items()}
    for k, n in visits_of(R, r):
        ids = offer(R.shelf[k], root, taken[k], a, rng_of(a, 53, k, n))
        if not ids:
            sys.exit(f"STOPPED: nothing left to offer to visit {n} of {k}. Show this to Claude.")
        t = a["tastes"][int(rng_of(a, 31, k, n).integers(len(a["tastes"])))] if k == "crowd" else None
        w = BP.best(ids, lambda i: R.likes[i][f"t{t}"], rng_of(a, 59, k, n)) if k == "crowd" else any_of(ids, rng_of(a, 59, k, n))      # noqa: B023
        taken[k][w] = taken[k].get(w, 0) + 1
        out.append({"arm": k, "n": n, "taste": t, "offer": ids, "world": w})
    return {"round": r, "gen": 0, "worlds": [], "visits": out}


def breeds(R: Run, judge, r: int, g: int) -> dict:
    """Generation g of every visit of the round."""
    a, rules, ids, extra, out = R.a, [], [], [], []
    for k, n in visits_of(R, r):
        par = R.world[R.visit[k, n]["path"][-1]]
        for j, m in enumerate(litter(par, k, n, g, a)):
            ids.append(f"{k[0]}{n:03d}g{g}_{j}")
            rules.append(m)
            extra.append({"parent": par["id"], "root": par["root"], "arm": k, "visit": n})
    want = lambda w: ([f"t{R.visit['crowd', w['visit']]['taste']}"] if w["arm"] == "crowd" else []) + JUNK        # noqa: E731
    worlds, films = BP.grown(R, name(r, g), rules, ids, extra, judge, want, f"round {r + 1}, generation {g}")
    R.world.update({w["id"]: {**w, "file": name(r, g)} for w in worlds})
    for k, n in visits_of(R, r):
        v = R.visit[k, n]
        kids = [w["id"] for w in worlds if w["arm"] == k and w["visit"] == n and R.ok(w["id"])]
        good, rng = [i for i in kids if R.clean(i)], rng_of(a, 61, k, n, g)
        like = lambda i: R.world[i]["p"][f"t{v['taste']}"]                   # noqa: B023, E731
        w = ((BP.best(good, like, rng) if k == "crowd" else any_of(good, rng)) if good
             else BP.best(kids, lambda i: -R.junk(i), rng) if kids else v["path"][-1])      # nothing usable: the parent breeds again
        out.append({"arm": k, "n": n, "world": w})
        if g == a["gens"]:
            mine = [i for i in dict.fromkeys(v["path"][1:] + [w]) if i != v["path"][0] and R.clean(i)]
            rng = rng_of(a, 67, k, n)
            out[-1]["published"] = (BP.best(mine, like, rng) if k == "crowd" else any_of(mine, rng)) if mine else None
    step = {"round": r, "gen": g, "worlds": worlds, "visits": out}
    R.films.update({v["world"]: films[v["world"]] for v in out if v["world"] in films})       # of the chosen ones, in case they are published
    if g == a["gens"]:
        new = [v["published"] for v in out if v["published"]]
        again = [i for i in new if i not in R.films]                         # after a stop in the middle of a round: the film is grown again, and may drift from the
        if again:                                                             # five saved moments, which are what everyone chose by
            R.films.update({i: f[0] for i, f in zip(again, TS.grow([Rule.from_dict(R.world[i]["rule"]) for i in again], R.ea))})
            step["filmed_again"] = again
        for i in new:
            AI.save_npz(R.out / "films" / f"{i}.npz", film=R.films[i])
        step["tastes"] = all_tastes(R, judge, {i: R.picture(i) for i in new if R.world[i]["arm"] == "crowd"}, f"round {r + 1}, what the crowd published")
        R.films.clear()
    return step


def files_ok(R: Run) -> None:
    """Every finished step still has all its pictures (Drive can lose the large file of a pair when a session ends). Reads only the head of each file."""
    want = {"starts": [w for w in R.shelf["crowd"] if R.world[w]["file"] == "starts"]} if R.started else {}
    want.update({name(s["round"], s["gen"]): [w["id"] for w in s["worlds"]] for s in R.steps if s["worlds"]})
    for f, ids in want.items():
        path = R.out / "frames" / f"{f}.npz"
        try:
            with zipfile.ZipFile(path) as z, z.open("frames.npy") as x:
                np.lib.format.read_magic(x)
                n = np.lib.format.read_array_header_1_0(x)[0][0]
            good = n == len(ids) and [str(i) for i in np.load(path)["ids"]] == ids
        except Exception:                                                     # noqa: BLE001 (any unreadable file is the finding)
            good = False
        if not good:
            sys.exit(f"STOPPED: frames/{f}.npz is missing or damaged, although that step was finished. Nothing was asked or grown. Show this to Claude.")


def numbers(R: Run, upto: int = 10 ** 9) -> dict:
    """How the run went (its first `upto` visits a side). Nothing here says which side is better."""
    out = {}
    for k in ARMS:
        all_ = [w for w in R.world.values() if w.get("arm") == k and w["visit"] < upto]
        kids = [w["id"] for w in all_ if not w["noise"]]
        done = [v["published"] for (arm, n), v in sorted(R.visit.items()) if arm == k and n < upto and len(v["path"]) == R.a["gens"] + 1]
        new = [i for i in done if i]
        fam = np.unique([R.world[i]["root"] for i in new], return_counts=True)[1] if new else np.array([0])
        late = new[len(new) // 2:]
        out[k] = {"visits": len(done), "published": len(new), "children": len(kids), "clean": float(np.mean([R.clean(i) for i in kids])) if kids else 1.0,
                  "missing": sum(R.world[i]["p"] is None for i in kids), "families": len(fam), "biggest": float(fam.max() / max(len(new), 1)),
                  "depth_late": float(np.mean([R.world[i]["depth"] for i in late])) if late else 0.0, "noise": sum(w["noise"] for w in all_)}
    return out


def stops(R: Run) -> list:
    """The stops, always by the first 50 visits: later on they are only reported."""
    x = numbers(R, FIRST)
    return ([f"only {v['clean']:.0%} of the children of {k} are clean" for k, v in x.items() if v["clean"] < MIN_CLEAN]
            + ([f"one family holds {x['crowd']['biggest']:.0%} of what the crowd published"] if x["crowd"]["biggest"] > MAX_FAMILY else [])
            + [f"{v['missing']} of {v['children']} children of {k} have no answer" for k, v in x.items() if v["missing"] > max(1, 0.01 * v["children"])])


def tell(R: Run, judge) -> None:
    x = numbers(R)
    print("\n".join(f"  {'ok    ' if ok else 'BROKEN'} {rule:10} {what}" for rule, ok, what in audit(R.out)))
    print("| | visits | published | children clean | grid noise | families | biggest family | visits deep, later half |\n|---|---|---|---|---|---|---|---|")
    for k, v in x.items():
        print(f"| {k} | {v['visits']} | {v['published']} | {v['clean']:.0%} | {v['noise']} | {v['families']} | {v['biggest']:.0%} | {v['depth_late']:.2f} |")
    print(f"Judge ${judge.cache.total_cost():.3f}. Pictures for Claude are in {R.out / 'look'}; Felix, please don't open them.")


def look(R: Run, px: int = 150) -> None:
    """For Claude: the last 24 worlds each side published, and the ways of the six deepest, start to end."""
    for k in ARMS:
        new = R.shelf[k][R.a["starts"]:]
        by = {v["published"]: v for (arm, _), v in R.visit.items() if arm == k and v["published"]}
        rows = [new[-24:][i:i + 8] for i in range(0, min(24, len(new)), 8)]
        for w in sorted(new, key=lambda i: -R.world[i]["depth"])[:6]:
            way = [w]
            while way[0] in by:
                way.insert(0, by[way[0]]["path"][0])
            rows.append(way[-8:])
        im = Image.new("RGB", (8 * px, max(1, len(rows)) * (px + 16)), "white")
        d = ImageDraw.Draw(im)
        for y, row in enumerate(rows):
            for x, i in enumerate(row):
                im.paste(Image.fromarray(TR.tile(R.moments(i)[-1], R.world[i]["crop"], px - 6)), (x * px + 3, y * (px + 16) + 15))
                d.text((x * px + 4, y * (px + 16) + 1), f"{i} d{R.world[i]['depth']}", fill="black")
        im.save(R.out / "look" / f"{k}_{len(R.steps) // (R.a['gens'] + 1) * R.a['at_once']:03d}.png")


def patient(step):
    """Do a step; if Jev can't be reached, wait and do it again. Whatever was paid for is in the cache."""
    for wait in (*PATIENCE, None):
        try:
            return step()
        except (FatalAPIError, SystemExit) as e:
            if wait is None or isinstance(e, SystemExit) and "Jev gave no answer" not in str(e):
                raise
            print(f"{str(e)[:300]}\nTrying this step again in {wait // 60} minutes.", file=sys.stderr, flush=True)
            time.sleep(wait)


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
    if R.texts != json.loads(json.dumps(BP.texts_of(R.a["tastes"]))) or (R.a["clean"], R.a["fades"]) != (BP.CLEAN, BP.FADES):
        sys.exit("STOPPED: the words Jev gets or the junk rule have changed since this run started. Put them back or start a new folder. Nothing was asked.")
    files_ok(R)
    free, need = shutil.disk_usage(out).free, SPACE * max(.05, 1 - len(R.steps) / (R.rounds * (R.a["gens"] + 1)))
    print(f"{free / 1e9:.1f} GB free where the run is saved; the rest of it needs about {need / 1e9:.1f}, illumination 1.2 more", file=sys.stderr, flush=True)
    if free < need and not a.space_ok:
        sys.exit("STOPPED: not enough space. Free some on Drive, or add --space-ok if this number is wrong.")
    judge = TS.make_judge(R.a["judge"], out / "ask_cache.sqlite", a.max_usd, a.config)
    if R.a["judge"] != "fake" and not judge._key_value():
        sys.exit("TYPESAFE_API_KEY is not set: stopping before any simulation")
    last = min(R.a["visits"], a.visits or R.a["visits"])
    try:
        if not R.started:
            patient(lambda: make_starts(R, judge, Path(json.loads((out / "state.json").read_text())["pilot"])))
        if R.steps:
            check(R)
            if len(R.steps) * R.a["at_once"] >= FIRST * (R.a["gens"] + 1) and stops(R) and not a.go_on:
                sys.exit("STOP: " + "; ".join(stops(R)) + ". Show this to Claude before going on.")
        per = R.a["gens"] + 1
        for k in range(len(R.steps), -(-last // R.a["at_once"]) * per):
            r, g, t0 = k // per, k % per, time.time()
            s = takes(R, r) if g == 0 else patient(lambda: breeds(R, judge, r, g))      # noqa: B023
            s.update(sec=round(time.time() - t0, 1), spent_usd=round(judge.cache.total_cost(), 5))
            BP.dump(out / "steps" / f"{name(r, g)}.json", s)
            R.take(s)
            if g == R.a["gens"]:
                print(f"round {r + 1} of {R.rounds}: {len(R.world):,} worlds, judge ${s['spent_usd']:.3f}, last generation {s['sec']:.0f} s", file=sys.stderr, flush=True)
                if (r + 1) % CHECK_EVERY == 0:
                    check(R)
    except BudgetError as e:
        sys.exit(f"stopped: {e}")
    check(R)
    look(R)
    tell(R, judge)
    if stops(R) and not a.go_on:
        sys.exit("STOP: " + "; ".join(stops(R)) + ". Show this to Claude before going on.")
    print("Every rule held. " + (f"Paused after {last} of {R.a['visits']} visits on each side, as asked. Show this to Claude, then run the next cell." if last < R.a["visits"] else
                                 "Finished. Next: illumination from the same starts, then the scoring."))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    r = ap.add_subparsers(dest="cmd", required=True).add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--pilot", default=None, help="the breed_pays.py run (new runs only)")
    r.add_argument("--visits", type=int, default=None, help="pause after this many visits on each side")
    r.add_argument("--size", type=int, default=VISITS, help="visits on each side in the whole run (new runs only)")
    r.add_argument("--at-once", type=int, default=AT_ONCE)
    r.add_argument("--starts", type=int, default=STARTS)
    r.add_argument("--tastes", default=None, help="offline tests only")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--judge", default="jev")
    r.add_argument("--max-usd", type=float, default=3.5)
    r.add_argument("--backend", default="numpy")
    r.add_argument("--sim-batch", type=int, default=None)
    r.add_argument("--go-on", action="store_true", help="although a stop was reached")
    r.add_argument("--space-ok", action="store_true", help="although little space seems to be free")
    r.add_argument("--config", default=None)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
