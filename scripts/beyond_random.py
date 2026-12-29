"""Beyond random (12-28, ours; project doc "Beyond random - yardstick test (design)"): is a search more varied, or does it find better examples, than
random picking with the same number of worlds? First on finished runs, so that the next crowd has a tested yardstick.

In three sentences: MORE is how far a search's worlds spread, measured with the covering radius of Sam's paper (arXiv 2605.23908, "Visual Coverage"),
once for how worlds look and once for how they change over the five saved moments. BETTER is his Semantic Recall, how well the best world fits each
everyday noun. Each number must first pass checks on cases where we know the answer; only then is the crowd held against two random runs.

  python scripts/beyond_random.py score  --out RUNS/beyond-s4 --nouns RUNS/asal-illum-s1/things_concepts.tsv --like RUNS/asal-illum-s1 \\
      --run crowd=RUNS/crowd2-s4 --run one=RUNS/crowd2-one-s4 --run none=RUNS/crowd2-none-s4 --wordmap RUNS/word-map-s1     # Colab, GPU
  python scripts/beyond_random.py report --out RUNS/beyond-s4        # without the second random run: only the checks that don't need it
  python scripts/beyond_random.py score  --out RUNS/beyond-s4 ... --run none2=RUNS/crowd2-none-s4-b                          # adds the new run
  python scripts/beyond_random.py report --out RUNS/beyond-s4        # all checks; the crowd only for the numbers whose checks hold
  python scripts/beyond_random.py page   --out RUNS/beyond-s4        # Felix's blind page
  python scripts/beyond_random.py verdict --out RUNS/beyond-s4 --answers "Worlds: 1Y 2N ... Pairs: 1L 2R ..."
  Offline dry run: python3 tests/test_beyond_random.py (made-up models, no downloads). No judge calls anywhere, so no cost but Colab time.

What is scored. All worlds a run bred; the 64 starting worlds and speckled ones are left out of every set. SigLIP2 decides, CLIP is the second opinion.
Neither took part in breeding the crowd. Each of the five moments (300 steps apart, the ones Jev saw) is drawn alone, as the word map's tiles were
(asal_illum.final_img), in three palettes (vocab_check.recolor), and embedded. Palettes are averaged, because our colours are arbitrary.
  LOOKS   a world's average embedding over the five moments.
  CHANGE  how much each feature of the embedding varies over the five moments (its standard deviation). Partly how strongly it changes,
          which is reported beside it. Closest to SemanticMoments (Huberman 2026);
          in a rough trial in December look plus variation described behaviour better than the last frame, and a path worse. It ignores order: a split
          and a merge look alike. Five stills can't show spinning or crawling.
MORE. The covering radius: pick 100 worlds far apart (greedy farthest point), then the distance from the worst-covered world to the nearest of them.
  Larger = more spread out. No word list, so a kind of world without a name counts too.
  The guard (ours): spread can't tell new from weird; in made-up searches 1% extreme oddities were enough to win. So the 5% most isolated worlds of both
  sides together (distance to the 5th nearest world of their own side) are left out first, in every mix again. It doesn't catch everything, hence Felix's
  page. Its price: a kind of world with five members or fewer doesn't count.
BETTER. Semantic Recall: the last moment, similarities averaged over the palettes; the score of the best world for each
  THINGS noun, averaged over nouns. It also rises when a search merely finds more, so it is counted again over the nouns both searches found (at least one
  world has it in the top 5 of both models). "Better" needs both rows.
All numbers grow with the number of worlds: they compare only searches of the same size and are no bar for a crowd of 500 sessions.

The shuffle test. The sessions of two runs (100 + 100) are mixed at random many times and split in two again; a gap counts if it is larger than 95% of the
  mixed gaps. Whole sessions move, never single worlds, because the 64 worlds of a session are relatives. Sessions still aren't quite independent (later
  ones start from what earlier ones published); the test file measures what that does.

The yardstick (set before looking). Each number needs its own checks; one that fails is not used, and without LOOKS nothing goes on.
  LOOKS   a  the two random runs are not told apart        b  three quarters of the random sessions are told apart from the last quarter, in most of 9 splits
          c  one taste is less spread out than the crowd (Felix saw that blind in 27 of 30 pairs, and it kept 6 seed families against 36)
  CHANGE  a and b
  BETTER  a, and d  the word map's kept worlds, bred for nouns, score better than each random run, by more than the random runs differ. They are only
          about 930 worlds against 6,300, which works against them; so random is also shown after the word map's own keep rule, to read a failure.
  Check a is two-sided at 5% shared by the three numbers (1.7% each), so that equal runs pass all three about 95% of the time.
Then the crowd: "yes" means beyond 95% of the mixes against EACH random run, and CLIP's gap has the same sign.

Felix, blind, only for a number that said yes: 32 worlds that stretch one side's range beyond the other's (16 crowd, 16 random), as loops of the five moments:
"something there" or "just a mess"? The yes stands if the crowd's worlds get at least 5 yeses and trail random's by at most 3. If he sees something in
40 to 80% of both, that passes 79 to 94% of the time (in 30%: 54%); if the crowd's are clearly messier (20 against 60%), 8%; if somewhat (40 against 60%), 52%. Then, if "better" said yes, 20 pairs, the crowd's and random's best
world for the same noun; those are only reported.

Writes <out>: words.npz, set_<name>.npz (embeddings, one per run; a finished one is not computed again), runs.json, checks.json, report.md, page.html,
page_key.json (don't open before the page is done), verdict.md.
From papers: the covering radius, Semantic Recall, THINGS. Ours: the two world descriptions, the guard, the shuffle test, the checks, the page.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import asal_illum as AI
from lenia import render
from vocab_check import TOPK, _feat, embedders, read_nouns, recolor, topk
from word_map import TEMP, softmax, vocabulary

MOMENTS, PALETTES = 5, ("orig", "gbr", "brg")          # a run's embeddings: (worlds, palettes, moments, dims)
NEAR = 10                                              # near-synonyms: a noun's 10 nearest words (cell_verify.py)
K, ISOLATED, NTH, POOL = 100, 0.05, 5, 100             # covering radius; the guard: share left out, neighbour that counts, neighbours looked up
ARMS = {"crowd": "crowd", "one": "one", "none": "none", "none2": "none"}
RANDOM = ("none", "none2")
LEVEL, EPS, SPLITS = 0.05, 1e-12, 9
MIXES = 500
VIEWS = ("looks", "change")
EACH, FEWER, LEAST = 16, 3, 5                          # Felix's page, for each number: worlds a side; the crowd's yeses may trail random's by FEWER; at least LEAST
NAME = {"looks": "more: looks", "change": "more: change", "better": "better, all nouns", "better_shared": "better, nouns both found",
        "one": "one taste", "crowd": "the crowd", "none": "random 1", "none2": "random 2"}


# ---------- score ----------

def read_run(path: Path, name: str) -> tuple:
    """-> (state, worlds in the order grown [{id, session, round, parent, root, noise, file}]). Stops if the run is unfinished or the files disagree."""
    st = json.loads((path / "state.json").read_text())
    a = st["args"]
    if a["arm"] != ARMS[name] or a["starts"]:
        sys.exit(f"{path} is a run with --arm {a['arm']}, not what {name} needs")
    steps = sorted((json.loads(f.read_text()) for f in (path / "steps").glob("r*_g*.json")), key=lambda s: (s["round"], s["gen"]))
    want = -(-a["sessions"] // a["at_once"]) * (a["gens"] + 1)
    if len(steps) != want:
        sys.exit(f"{path} is not finished: {len(steps)} of {want} generations. Run it again, it resumes")
    worlds, at = [], {}
    for s in steps:
        of = sessions_of(s, at, a["children"], path)
        for w, n in zip(s["worlds"], of):                              # in the file's order, which is also the pictures' order
            worlds.append({"id": w["id"], "session": n, "round": s["round"], "parent": w["parent"], "root": w["root"], "noise": w["noise"], "rule": w["rule"],
                           "file": f"r{s['round']:02d}_g{s['gen']}"})
        mine = {w["id"]: n for w, n in zip(s["worlds"], of)}
        for x in s["sessions"]:
            if s["gen"] and x["world"] != at[x["n"]] and mine.get(x["world"]) != x["n"]:
                sys.exit(f"{path}: session {x['n']} went on from {x['world']}, which is not among its own children (round {s['round']}, generation {s['gen']})")
            at[x["n"]] = x["world"]
    n = sum(w["session"] >= 0 for w in worlds)
    if n != a["sessions"] * a["gens"] * a["children"]:
        sys.exit(f"{path}: {n} bred worlds, not {a['sessions'] * a['gens'] * a['children']}")
    return st, worlds


def sessions_of(s: dict, at: dict, children: int, path) -> list:
    """The session of each world of one step, in the file's order; -1 for the starting worlds. A session's children have the world it was at as their parent.
    Two sessions at the same world have a litter each, in session order, and other litters can lie between them."""
    who, seen, out = {}, {}, []
    for x in s["sessions"] if s["gen"] else ():
        who.setdefault(at[x["n"]], []).append(x["n"])
    for w in s["worlds"]:
        p = w["parent"]
        k = seen[p] = seen.get(p, -1) + 1
        if p is None:
            out.append(-1)
        elif k // children >= len(who.get(p, ())):
            sys.exit(f"{path}: {w['id']} is one child of {p} too many (round {s['round']}, generation {s['gen']})")
        else:
            out.append(who[p][k // children])
    short = [p for p, n in who.items() if seen.get(p, -1) + 1 != len(n) * children]
    if short:
        sys.exit(f"{path}: children of {short[0]} are missing (round {s['round']}, generation {s['gen']})")
    return out


def same_order(path: Path, worlds: list) -> None:
    """Every picture file holds the worlds of its step file, in that order. Checked for the whole run before anything is scored."""
    files = {}
    for w in worlds:
        files.setdefault(w["file"], []).append(w["id"])
    for f, ids in files.items():
        with np.load(path / "frames" / f"{f}.npz") as d:
            if [str(i) for i in d["ids"]] != ids:
                sys.exit(f"{path}/frames/{f}.npz does not hold the worlds of its step file, in that order")


def drawn(path: Path, worlds: list):
    """Yields (worlds of one file, their pictures (worlds, palettes, moments, 224, 224, 3))."""
    files = {}
    for w in worlds:
        files.setdefault(w["file"], []).append(w)
    for f, ws in files.items():
        d = np.load(path / "frames" / f"{f}.npz")
        if [str(i) for i in d["ids"]] != [w["id"] for w in ws]:
            sys.exit(f"{path}/frames/{f}.npz does not hold the worlds of its step file, in that order")
        if d["frames"].shape[1] != MOMENTS:
            sys.exit(f"{path}/frames/{f}.npz holds {d['frames'].shape[1]} moments, not {MOMENTS}")
        t = np.stack([[AI.final_img(m.astype(np.float32)) for m in x] for x in d["frames"]])
        yield ws, np.stack([recolor(t, p) for p in PALETTES], 1)


class Quick:
    """vocab_check's embedder without its slow picture preparation: our tiles already have the models' 224 pixels, so only the brightness is rescaled.
    The first pictures go through both; if the two ways differ, the original is used."""

    def __init__(self, e, name: str):
        self.e, self.name, self.ok = e, name, None
        self.m = getattr(e, "m", None) or getattr(getattr(e, "s", None), "m", None)
        if self.m is None:                                             # made-up models (tests)
            self.ok = False

    def raw(self, t: np.ndarray) -> np.ndarray:
        import torch
        dev = next(self.m.parameters()).device
        mean, std = ((.5,) * 3, (.5,) * 3) if self.name == "siglip2" else ((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))
        mean, std, out = torch.tensor(mean, device=dev).view(1, 3, 1, 1), torch.tensor(std, device=dev).view(1, 3, 1, 1), []
        with torch.no_grad():
            for k in range(0, len(t), 128):
                x = torch.from_numpy(np.ascontiguousarray(t[k:k + 128])).to(dev).permute(0, 3, 1, 2).float() / 255
                x = (x - mean) / std
                z = _feat(self.m.get_image_features(pixel_values=x)) if self.name == "siglip2" else self.m.visual_projection(self.m.vision_model(pixel_values=x).pooler_output)
                out.append(z.float().cpu().numpy())
        z = np.concatenate(out)
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    def __call__(self, t: np.ndarray) -> np.ndarray:
        if self.ok is None:
            a, b = self.e.images(list(t[:32])), self.raw(t[:32])
            low = float((a * b).sum(1).min())
            self.ok = low > 0.9995
            print(f"{self.name}: quick way {'agrees with' if self.ok else 'DIFFERS FROM'} the original (lowest similarity {low:.5f})" + ("" if self.ok else ", using the original"), file=sys.stderr)
        return self.raw(t) if self.ok else self.e.images(list(t))


def embed(E: dict, pics: np.ndarray) -> dict:
    """{model: (worlds, palettes, moments, dims)}, unit vectors."""
    return {k: np.asarray(e(pics.reshape(-1, *pics.shape[3:])), np.float32).reshape(*pics.shape[:3], -1) for k, e in E.items()}


def score(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(x.split("=", 1) for x in a.run)
    if set(runs) - set(ARMS):
        sys.exit(f"--run NAME=folder, NAME one of {', '.join(ARMS)}")
    S = {k: read_run(Path(p), k) for k, p in runs.items()}
    for k, (_, ws) in S.items():
        if not (out / f"set_{k}.npz").exists():
            same_order(Path(runs[k]), ws)
            print(f"{k}: files checked", file=sys.stderr, flush=True)
    info = json.loads((out / "runs.json").read_text()) if (out / "runs.json").exists() else {}
    for k, (st, ws) in S.items():                                      # what the comparison leans on, against every run scored so far
        rules = [hashlib.sha1(json.dumps(w["rule"], sort_keys=True).encode()).hexdigest()[:12] for w in ws]
        me = {"path": runs[k], "seed": st["args"]["seed"],
              "settings": {**{x: st["args"][x] for x in ("sessions", "gens", "children", "show", "at_once", "sched")}, **{x: v for x, v in st["settings"].items() if x != "sim_batch"}},
              "seeds": [r for r, w in zip(rules, ws) if w["session"] < 0], "bred": sorted({r for r, w in zip(rules, ws) if w["session"] >= 0})}
        if (out / f"set_{k}.npz").exists() and info.get(k, {}).get("path", runs[k]) != runs[k]:
            sys.exit(f"{out}/set_{k}.npz was made from {info[k]['path']}. Use a new --out")
        for o, x in info.items():
            if o not in (k, "wordmap") and (x["settings"] != me["settings"] or x["seeds"] != me["seeds"]):
                sys.exit(f"{k} and {o} don't have the same settings and starting worlds")
        info[k] = me
    if {"none", "none2"} <= set(info):
        both = set(info["none"]["bred"]) & set(info["none2"]["bred"])
        if both or info["none"]["seed"] == info["none2"]["seed"]:
            sys.exit(f"the two random runs share {len(both)} worlds or a --seed ({info['none']['seed']}, {info['none2']['seed']}): they are not independent")
    models = embedders(a.fm, a.device)
    E = {k: Quick(e, k) for k, e in models.items()}
    words, catch = vocabulary(Path(a.nouns))                           # THINGS, then the word map's catch-all words (only for its keep rule)
    if (out / "words.npz").exists():
        d = np.load(out / "words.npz")
        if [str(x) for x in d["words"]] != words or str(d["fm"]) != a.fm:
            sys.exit(f"{out}/words.npz holds other nouns or models. Use a new --out")
    else:
        AI.save_npz(out / "words.npz", words=np.array(words), catch=np.array(catch), fm=np.array(a.fm),
                    **{k: e.texts(words).astype(np.float32) for k, e in models.items()})
    for k, (st, ws) in S.items():
        if (out / f"set_{k}.npz").exists():
            print(f"{k}: already scored", file=sys.stderr)
            continue
        t0, Z, order = time.time(), {m: [] for m in E}, []
        for part, pics in drawn(Path(runs[k]), ws):
            if part[0]["session"] < 0:
                same_pictures(Path(a.like), part, pics[:, 0, -1])
            for m, z in embed(E, pics).items():
                Z[m].append(z.astype(np.float16))
            order += part
            if len(order) % 800 < 80 or len(order) == len(ws):
                print(f"{k}: {len(order):,} of {len(ws):,} worlds, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
        AI.save_npz(out / f"set_{k}.npz", ids=np.array([w["id"] for w in order]), session=np.array([w["session"] for w in order]),
                    noise=np.array([w["noise"] for w in order]), where=np.array([w["file"] for w in order]), **{m: np.concatenate(z) for m, z in Z.items()})
        (out / "runs.json").write_text(json.dumps(info))
    if a.wordmap and not (out / "set_wordmap.npz").exists():
        s = AI.load_set(Path(a.wordmap), a.wordset)
        keep = [i for i, w in enumerate(s["ids"]) if not re.fullmatch(r"s\d+", w)]
        Z = {m: [] for m in E}
        for i in range(0, len(keep), 80):
            t = s["tiles"][keep[i:i + 80]]
            for m, z in embed(E, np.stack([recolor(t, p) for p in PALETTES], 1)[:, :, None]).items():
                Z[m].append(z.astype(np.float16))
        AI.save_npz(out / "set_wordmap.npz", ids=np.array([s["ids"][i] for i in keep]), noise=np.zeros(len(keep), bool), **{m: np.concatenate(z) for m, z in Z.items()})
        info["wordmap"] = {"path": f"{a.wordmap}@{a.wordset}"}
        print(f"wordmap: {len(keep)} worlds", file=sys.stderr)
    (out / "runs.json").write_text(json.dumps(info))
    print("Scored: " + ", ".join(sorted(f.stem[4:] for f in out.glob("set_*.npz"))) + ". Next: report.")


def same_pictures(like: Path, seeds: list, tiles: np.ndarray) -> None:
    """The starting worlds were also drawn for the illumination run, whose tiles are drawn like the word map's. If ours differ, the word map's
    worlds and the runs' worlds are not scored on the same kind of picture."""
    s = AI.load_set(like, "unselected")
    old = dict(zip(s["ids"], s["tiles"]))
    d = [float(np.abs(old[w["id"]].astype(int) - t).mean()) for w, t in zip(seeds, tiles) if w["id"] in old]
    if len(d) < 10 or max(d) > 3:
        sys.exit(f"STOPPED: the saved frames are not drawn like {like}'s tiles ({len(d)} starting worlds compared, largest mean difference "
                 f"{max(d, default=0):.1f} of 255). Show this to Claude.")
    print(f"pictures: {len(d)} starting worlds match the old tiles (largest mean difference {max(d):.2f} of 255)", file=sys.stderr)


# ---------- more: how far the worlds spread ----------

def describe(Z: np.ndarray) -> dict:
    """(worlds, palettes, moments, dims) unit embeddings -> {view: (worlds, dims)}. Averaged over the palettes, because which matter is drawn in which
    colour is our choice. Worlds that differ only by moving every colour one on get the same description; swapping just two colours still counts a little."""
    m = Z.mean((1, 2))
    return {"looks": m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9), "change": Z.std(2).mean(1)}


class Cloud:
    """Worlds of two searches together, with each world's nearest neighbours, so that the guard and the radius are quick for any choice of sessions."""

    def __init__(self, X: np.ndarray, unit: np.ndarray):
        self.X, self.unit, self.q = np.ascontiguousarray(X, np.float32), np.asarray(unit), (X.astype(np.float32) ** 2).sum(1)
        n = min(POOL, len(X) - 1)
        self.nb, self.nd = np.empty((len(X), n), np.int32), np.empty((len(X), n), np.float32)
        for a in range(0, len(X), 1000):
            D = self.q[a:a + 1000, None] + self.q[None] - 2 * self.X[a:a + 1000] @ self.X.T
            D[np.arange(len(D)), np.arange(a, a + len(D))] = np.inf
            i = np.argpartition(D, n - 1, axis=1)[:, :n]
            d = np.take_along_axis(D, i, 1)
            o = np.argsort(d, axis=1)
            self.nb[a:a + 1000], self.nd[a:a + 1000] = np.take_along_axis(i, o, 1), np.take_along_axis(d, o, 1)

    def lonely(self, has: np.ndarray) -> np.ndarray:
        """Each of these worlds' (squared) distance to the NTH nearest of them."""
        w = np.nonzero(has)[0]
        c = np.cumsum(has[self.nb[w]], axis=1) >= NTH
        far, few = self.nd[w, c.argmax(1)], np.nonzero(~c.any(1))[0]
        for a in range(0, len(few), 500):                              # fewer than NTH of its looked-up neighbours are in this set (a narrow search beside it): all distances
            i = w[few[a:a + 500]]
            D = self.q[i][:, None] + self.q[w][None] - 2 * self.X[i] @ self.X[w].T
            D[np.arange(len(i)), few[a:a + 500]] = np.inf
            far[few[a:a + 500]] = np.partition(D, NTH - 1, axis=1)[:, NTH - 1] if len(w) > NTH else np.inf
        return far

    def guard(self, *sides) -> list:
        """The sides without the most isolated worlds: the ISOLATED share of all of them, by one limit for all sides. (A limit for each side let
        oddities buy a win: they used up their own side's share, so its ordinary outliers stayed while the other side's went.)"""
        far = [self.lonely(h) for h in sides]
        all_ = np.sort(np.concatenate(far))
        cut, out = all_[max(0, int(np.ceil(len(all_) * (1 - ISOLATED))) - 1)], []
        for h, f in zip(sides, far):
            keep = np.zeros(len(h), bool)
            keep[np.nonzero(h)[0][f <= cut]] = True
            out.append(keep)
        return out

    def radius(self, has: np.ndarray, k: int = K, batch: int = 64) -> np.ndarray:
        """(sets, worlds) bool -> each set's covering radius with k centres (Sam's compute_k_covering, many sets at once)."""
        out = []
        for a in range(0, len(has), batch):
            h = has[a:a + batch]
            c, D = h.argmax(1), np.where(h, np.inf, -1).astype(np.float32)
            for _ in range(k):
                D = np.minimum(D, np.maximum(self.q[None] + self.q[c][:, None] - 2 * self.X[c] @ self.X.T, 0))
                c = D.argmax(1)
            out.append(np.sqrt(np.maximum(D.max(1), 0)))
        return np.concatenate(out)

    def of(self, units: list, guard: bool = True) -> np.ndarray:
        """[array of units] -> each one's radius, on its own."""
        has = [np.isin(self.unit, u) for u in units]
        return self.radius(np.stack([self.guard(h)[0] for h in has] if guard else has))


def spread_test(C: Cloud, n: int, mixes: int, seed: int) -> dict:
    """Units 0..n-1 against the units after them: the gap in radius and how many random mixes reach it."""
    N, rng, r, left = int(C.unit.max()) + 1, np.random.default_rng(seed), [], None
    order = [np.arange(N)] + [rng.permutation(N) for _ in range(mixes)]
    for i in range(0, len(order), 64):
        has = []
        for q in order[i:i + 64]:
            pair = [np.isin(C.unit, q[:n]), np.isin(C.unit, q[n:])]
            has += C.guard(*pair)
            left = left or [int(a.sum() - b.sum()) for a, b in zip(pair, has[:2])]
        r.append(C.radius(np.stack(has)))
    r = np.concatenate(r)
    return tested(r[0] - r[1], r[2::2] - r[3::2], a=float(r[0]), b=float(r[1]), left_out=left)


def tested(gap: float, null: np.ndarray, **more) -> dict:
    m = len(null)
    return {"gap": float(gap), **more, **({"p": float((1 + (null >= gap - EPS).sum()) / (1 + m)), "p_two_sided": float((1 + (np.abs(null) >= abs(gap) - EPS).sum()) / (1 + m)),
                                          "needed": float(np.quantile(null, 1 - LEVEL))} if m else {})}


def together(A: np.ndarray, sa: np.ndarray, B: np.ndarray, sb: np.ndarray) -> tuple:
    """Two searches' worlds and session numbers -> (cloud with sessions 0.. of A and then of B, sessions of A)."""
    ua, ub = np.unique(sa, return_inverse=True), np.unique(sb, return_inverse=True)
    return Cloud(np.concatenate([A, B]), np.concatenate([ua[1], len(ua[0]) + ub[1]])), len(ua[0])


def planted(X: np.ndarray, session: np.ndarray, mixes: int, seed: int = 0) -> list:
    """Three quarters of these sessions against the last quarter: [p for each split]. To be shuffled like two runs, the larger part goes in as units of
    three sessions, as many units as the smaller part has sessions."""
    names, inv = np.unique(session, return_inverse=True)
    n, C, out = len(names) // 4, Cloud(X, inv), []
    for i in range(SPLITS):
        q = np.random.default_rng([seed, 41, i]).permutation(len(names))
        unit = np.full(len(names), -1)
        unit[q[:3 * n]], unit[q[3 * n:4 * n]] = np.arange(3 * n) // 3, n + np.arange(n)
        C.unit = unit[inv]
        out.append(spread_test(C, n, mixes, i))
    return out


def growth(X: np.ndarray, session: np.ndarray, steps: tuple, draws: int = 10, seed: int = 0) -> list:
    """[(worlds, radius)] for random samples of growing numbers of sessions."""
    names, inv = np.unique(session, return_inverse=True)
    C, rng, out = Cloud(X, inv), np.random.default_rng(seed), []
    for k in [k for k in steps if k < len(names)] + [len(names)]:
        u = [rng.choice(len(names), k, replace=False) for _ in range(draws if k < len(names) else 1)]
        out.append((float(np.mean([np.isin(inv, x).sum() for x in u])), float(C.of(u).mean())))
    return out


def reach(curve: list, value: float):
    """Worlds at which the growing random sample first reaches the value (straight lines between the points); None if it never does."""
    if value <= curve[0][1]:
        return curve[0][0]
    for (n0, a), (n1, b) in zip(curve, curve[1:]):
        if b >= value:
            return n0 + (n1 - n0) * (value - a) / (b - a) if b > a else n1
    return None


# ---------- better: how well the best world fits each noun ----------

def near_words(T: np.ndarray, k: int) -> np.ndarray:
    """(nouns, nouns) bool: one is among the other's k nearest words. Symmetric."""
    s = T @ T.T
    np.fill_diagonal(s, -np.inf)
    k = min(k, len(T) - 1)
    n = np.zeros(s.shape, bool)
    np.put_along_axis(n, np.argsort(-s, axis=1)[:, :k], True, axis=1)
    return n | n.T


class Nouns:
    """One search against the nouns, boiled down to one row per session: for each noun the session's best score, and the best score among its worlds that
    have the noun in both models' top 5 (-inf if none has; then it isn't found). Any group of sessions is the maximum over its rows."""

    def __init__(self, sig: np.ndarray, clip: np.ndarray, session: np.ndarray):
        self.S = sig
        tS, tC = topk(sig), topk(clip)
        self.both = np.zeros(sig.shape, bool)
        for r in range(TOPK):
            j = tC[:, r]
            self.both[np.arange(len(sig)), j] = (tS == j[:, None]).any(1)
        rows = [np.nonzero(session == n)[0] for n in np.unique(session)]
        self.row = {m: (np.stack([X[r].max(0) for r in rows]), np.stack([np.where(self.both[r], X[r], -np.inf).max(0) for r in rows]))
                    for m, X in (("siglip2", sig), ("clip", clip))}

    def recall(self) -> float:
        return float(self.row["siglip2"][0].max(0).mean())

    def found(self) -> np.ndarray:
        return np.isfinite(self.row["siglip2"][1].max(0))


def noun_gaps(A: tuple, B: tuple) -> np.ndarray:
    """Rows of two searches -> gaps in Semantic Recall over all nouns, and over the nouns both found."""
    (a, fa), (b, fb) = ((x[0].max(0), np.isfinite(x[1].max(0))) for x in (A, B))
    c = fa & fb
    return np.array([a.mean() - b.mean(), (a[c] - b[c]).mean() if c.any() else 0.0])


def noun_test(A: Nouns, B: Nouns, mixes: int, seed: int) -> dict:
    X, n, rng = tuple(np.concatenate([a, b]) for a, b in zip(A.row["siglip2"], B.row["siglip2"])), len(A.row["siglip2"][0]), np.random.default_rng(seed)
    gap, null = noun_gaps(A.row["siglip2"], B.row["siglip2"]), np.empty((mixes, 2))
    for i in range(mixes):
        q = rng.permutation(len(X[0]))
        null[i] = noun_gaps(tuple(x[q[:n]] for x in X), tuple(x[q[n:]] for x in X))
    clip = noun_gaps(A.row["clip"], B.row["clip"])
    return {k: tested(gap[i], null[:, i], clip_gap=float(clip[i])) for i, k in enumerate(("better", "better_shared"))}


def distinct(found: np.ndarray, value: np.ndarray, near: np.ndarray) -> list:
    """The found nouns, highest value first, skipping near-synonyms of one already taken."""
    out, blocked = [], np.zeros(len(found), bool)
    for x in np.nonzero(found)[0][np.argsort(-value[found], kind="stable")]:
        if not blocked[x]:
            out.append(int(x))
            blocked |= near[x]
    return out


# ---------- report ----------

class Data:
    def __init__(self, out: Path):
        self.out = out
        d = np.load(out / "words.npz")
        real = ~d["catch"]
        self.words, self.all_clip = [str(w) for w in d["words"][real]], d["clip"]
        T = {m: d[m][real] for m in ("siglip2", "clip")}
        self.near = near_words(T["siglip2"], NEAR)
        self.nouns, self.ids, self.file, self.session, self.view, self.keep_rule = {}, {}, {}, {}, {}, {}
        for f in sorted(out.glob("set_*.npz")):
            k, s = f.stem[4:], np.load(f)
            run = "session" in s
            ok = ~s["noise"] & (s["session"] >= 0 if run else True)
            Z = {m: s[m][ok].astype(np.float32) for m in T}
            sims = {m: Z[m][:, :, -1].mean(1) @ T[m].T for m in T}                       # the last moment, mean over the palettes
            self.ids[k], self.session[k] = s["ids"][ok], s["session"][ok] if run else np.zeros(ok.sum(), int)
            self.nouns[k] = Nouns(sims["siglip2"], sims["clip"], self.session[k])
            if run:
                self.file[k], self.view[k] = s["where"][ok], {m: describe(Z[m]) for m in T}
            if k in RANDOM:                                                            # the word map's keep rule on a random run
                kept = np.unique(sum(softmax(TEMP * (Z["clip"][:, p, -1] @ self.all_clip.T)) for p in range(len(PALETTES))).argmax(0))
                self.keep_rule[k] = (len(kept), float(sims["siglip2"][kept].max(0).mean()))

    def random(self, view: str, m: str = "siglip2") -> tuple:
        """All random worlds together, with session numbers that don't clash."""
        R = [k for k in RANDOM if k in self.view]
        return np.concatenate([self.view[k][m][view] for k in R]), np.concatenate([self.session[k] + 1000 * i for i, k in enumerate(R)])

    def pair(self, a: str, b: str, view: str, m: str = "siglip2") -> tuple:
        return together(self.view[a][m][view], self.session[a], self.view[b][m][view], self.session[b])

    def count(self, k: str) -> int:
        n = self.nouns[k]
        return len(distinct(n.found(), n.row["siglip2"][1].max(0), self.near))


def p_text(p: float) -> str:
    return f"{p:.3f}"


def report(a) -> None:
    out, t0 = Path(a.out), time.time()
    D = Data(out)
    need = {"crowd", "one", "none", "wordmap"} - set(D.ids)
    if need:
        sys.exit(f"score these first: {', '.join(sorted(need))}")
    full, R = "none2" in D.ids, [k for k in RANDOM if k in D.ids]
    say = lambda x: print(f"{time.time() - t0:.0f} s: {x}", file=sys.stderr, flush=True)      # noqa: E731
    few = max(100, a.mixes // 5)
    ok, rows, hold = {v: [] for v in (*VIEWS, "better")}, [], lambda x: "**holds**" if x else "**FAILS**"
    if full:
        rr = {v: spread_test(*D.pair("none", "none2", v), a.mixes, 1) for v in VIEWS}
        say("random against random")
        nn = noun_test(D.nouns["none"], D.nouns["none2"], a.mixes, 1)
        rr["better"] = {**nn["better"], "p_two_sided": min(x["p_two_sided"] for x in nn.values()), "a": D.nouns["none"].recall(), "b": D.nouns["none2"].recall()}   # both of its rows
        for v, x in rr.items():
            ok[v].append(x["p_two_sided"] > LEVEL / 3)
            rows.append(f"| {NAME[v]} | a. two random runs are not told apart | {x['a']:.4f} and {x['b']:.4f}, p {p_text(x['p_two_sided'])} (must be above {LEVEL / 3:.3f}) | {hold(ok[v][-1])} |")
    n = sum(len(np.unique(D.session[k])) for k in R) // 4
    for v in VIEWS:
        pl = planted(*D.random(v), few)
        seen = sum(x["p"] <= LEVEL for x in pl)
        ok[v].append(2 * seen > SPLITS)
        rows.append(f"| {NAME[v]} | b. {3 * n} random sessions are told apart from {n} | {np.mean([x['a'] for x in pl]):.4f} against {np.mean([x['b'] for x in pl]):.4f}, seen in {seen} of "
                    f"{SPLITS} splits (most needed) | {hold(ok[v][-1])} |")
        say(f"{v}: planted difference")
    x = spread_test(*D.pair("crowd", "one", "looks"), a.mixes, 2)
    ok["looks"].append(x["p"] <= LEVEL)
    rows.append(f"| {NAME['looks']} | c. one taste is less spread out than the crowd | p {p_text(x['p'])} (0.05 or less needed) | {hold(ok['looks'][-1])} |")
    luck = abs(D.nouns["none"].recall() - D.nouns["none2"].recall()) if full else 0.0
    w = D.nouns["wordmap"].recall()
    ok["better"].append(all(w - D.nouns[k].recall() > luck for k in R))
    rows.append(f"| {NAME['better']} | d. the word map scores better than random | {w:.4f} against " + " and ".join(f"{D.nouns[k].recall():.4f}" for k in R)
                + (f"; the lead must be larger than {luck:.4f}, the gap between the random runs" if full else "; provisional") + f" | {hold(ok['better'][-1])} |")
    good = {v: all(x) for v, x in ok.items()}
    rows.sort(key=lambda r: [NAME[v] for v in (*VIEWS, "better")].index(r.split("|")[1].strip()))
    L = ["# Beyond random: " + ("the yardstick, then the crowd" if full else "the checks that don't need the second random run"), "",
         f"{a.mixes:,} random mixes of whole sessions per test. Spread: covering radius with {K} centres, after leaving out the {ISOLATED:.0%} most isolated worlds of both sides together.", "",
         "## The yardstick", "", "| Number | Check | Result | |", "|---|---|---|---|", *rows, "",
         f"- To read check d: the word map kept {len(D.ids['wordmap']):,} worlds, random has {len(D.ids['none']):,}. After the word map's own keep rule: "
         + "; ".join(f"{NAME[k]} {r:.4f} with {m:,} worlds" for k, (m, r) in D.keep_rule.items()) + ". If d fails but the word map beats these, the number of worlds is the likely reason.",
         "- Usable: " + (", ".join(NAME[v] for v, x in good.items() if x) or "nothing") + "."]
    res = {"checks": {v: [bool(y) for y in x] for v, x in ok.items()}, "good": good, "full": full, "mixes": a.mixes}
    if not good["looks"]:
        L += ["", "**Stop: the main number does not pass its checks,** so the crowd is not judged." + ("" if full else " Don't start the second random run.") + " Show this to Claude."]
    elif not full:
        L += ["", "Next: the second random run, then `score --run none2=...` and `report` again. Nothing about the crowd against random is shown before that."]
    else:
        vs = {v: {} for v in (*VIEWS, "better", "better_shared")}
        for k in RANDOM:
            for v in VIEWS:
                if good[v]:
                    vs[v][k] = {**spread_test(*D.pair("crowd", k, v), a.mixes, 3), "clip_gap": spread_test(*D.pair("crowd", k, v, "clip"), 0, 3)["gap"]}
                    say(f"the crowd against {NAME[k]}: {v}")
            if good["better"]:
                for v, x in noun_test(D.nouns["crowd"], D.nouns[k], a.mixes, 3).items():
                    vs[v][k] = x
        ahead = lambda x: x["p"] <= LEVEL and x["clip_gap"] > 0                               # noqa: E731
        yes = {v: bool(x) and all(map(ahead, x.values())) for v, x in vs.items()}
        res["crowd"] = {"against": vs, "looks": yes["looks"], "change": yes["change"], "better": yes["better"] and yes["better_shared"]}
        L += ["", "## The crowd against each random run", "", "| Number | Against | Gap | Needed | p | CLIP's gap | |", "|---|---|---|---|---|---|---|"]
        L += [f"| {NAME[v]} | {NAME[k]} | {x['gap']:+.4f} | {x['needed']:+.4f} | {p_text(x['p'])} | {x['clip_gap']:+.4f} | {'ahead' if ahead(x) else 'not ahead'} |" for v, y in vs.items() for k, x in y.items()]
        L.append("")
        for v in VIEWS:
            if good[v]:
                at = growth(*D.random(v), (10, 25, 50, 75, 100, 125, 150, 175))
                r = vs[v]["none"]["a"]
                g = reach(at, r)
                L.append(f"- {NAME[v]}: random worlds needed for the crowd's spread ({r:.4f}): " + (f"about {g:,.0f}" if g else f"more than the {at[-1][0]:,.0f} there are") + f"; it has {len(D.ids['crowd']):,}."
                         + " The guard left out " + " and ".join(f"{x['left_out'][0]} of the crowd's worlds against {x['left_out'][1]} of {NAME[k]}'s" for k, x in vs[v].items())
                         + ". Many more on one side means rare worlds the number doesn't count: oddities, or a few new kinds.")
        L.append("- How strongly worlds change on average (decides nothing; a wider spread of change can simply be some worlds changing more): "
                 + ", ".join(f"{NAME[k]} {np.linalg.norm(D.view[k]['siglip2']['change'], axis=1).mean():.4f}" for k in ("crowd", "one", *RANDOM)) + ".")
        alone = {k: float(Cloud(D.view[k]["siglip2"]["looks"], np.zeros(len(D.ids[k]), int)).of([np.array([0])], False)[0]) for k in ("crowd", "one", *RANDOM)}
        L += ["- Without the guard, as in Sam's paper (looks, decides nothing; another model than his, so not comparable with his table): " + ", ".join(f"{NAME[k]} {x:.4f}" for k, x in alone.items()) + ".",
              "- Different nouns found (at least one world with the noun in both models' top 5, near-synonyms once; decides nothing): "
              + ", ".join(f"{NAME[k]} {D.count(k)}" for k in ("crowd", "one", *RANDOM)) + ".",
              "", "## Verdict by the marks set beforehand", "",
              *[f"- **{t}: {'not judged' if not good[v] else 'yes' if res['crowd'][v] else 'no'}.**" for v, t in (("looks", "More varied looks"), ("change", "More varied change"), ("better", "Better examples of everyday things"))],
              "- " + ("A yes on looks or change stands only after Felix's page (`page`, then `verdict`)." if yes["looks"] or yes["change"] else "No yes on looks or change, so Felix's page isn't needed for them."),
              "- One start and one crowd run: a yes means \"repeat from the other start\". A no means the crowd isn't broadly wider. A few new kinds of world would hardly show, "
              "and all bred worlds count, also those an agent didn't choose.",
              "- The numbers grow with the number of worlds. They are no bar for a crowd of another size."]
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------- Felix's page ----------

def stretching(D: Data, side: str, other: str, view: str, n: int, taken: set) -> list:
    """The n worlds of one side that stretch its range most beyond the other's: each the farthest from everything the other side has and from those
    picked before, after the guard, one per session."""
    C, m = D.pair(side, other, view)
    mine = C.guard(C.unit < m, C.unit >= m)[0]
    d = np.full(len(C.X), np.inf)
    theirs = np.nonzero(C.unit >= m)[0]
    for a in range(0, len(theirs), 1000):
        d = np.minimum(d, (C.q[:, None] + C.q[theirs[a:a + 1000]][None] - 2 * C.X @ C.X[theirs[a:a + 1000]].T).min(1))
    d = np.where(mine, np.maximum(d, 0), -1)
    out = []
    for i in range(len(D.ids[side])):
        if (side, int(D.session[side][i])) in taken:
            d[i] = -1
    while len(out) < n and d.max() > 0:
        i = int(d.argmax())                                            # the side's worlds come first in the cloud
        out.append(i)
        taken.add((side, int(D.session[side][i])))
        d = np.where(d < 0, -1, np.minimum(d, np.maximum(C.q + C.q[i] - 2 * C.X @ C.X[i], 0)))
        d[:len(D.ids[side])][D.session[side] == D.session[side][i]] = -1
    return out


def deck(D: Data, seed: int, views: tuple = VIEWS, each: int = EACH, n_pairs: int = 20) -> dict:
    rng, worlds = np.random.default_rng([seed, 1228]), []
    for view in views:
        taken = set()
        for r in RANDOM:
            for side, other in (("crowd", r), (r, "crowd")):
                worlds += [{"run": side, "beyond": other, "view": view, "world": i} for i in stretching(D, side, other, view, each // 2, taken)]
    pairs = []
    best = lambda k, j: int(np.where(D.nouns[k].both[:, j], D.nouns[k].S[:, j], -np.inf).argmax())      # noqa: E731
    for r in RANDOM if n_pairs else ():
        c = D.nouns["crowd"].found() & D.nouns[r].found()
        js, mine = distinct(c, D.nouns["crowd"].row["siglip2"][1].max(0) + D.nouns[r].row["siglip2"][1].max(0), D.near) if c.any() else [], []
        for i in rng.permutation(len(js)):                             # no noun and no world twice
            p = {"noun": js[i], "crowd": best("crowd", js[i]), "run": r, "random": best(r, js[i])}
            old = pairs + mine
            if len(mine) < n_pairs // 2 and not any(D.near[p["noun"], q["noun"]] or p["noun"] == q["noun"] or p["crowd"] == q["crowd"] for q in old) and p["random"] not in {q["random"] for q in mine}:
                mine.append(p)
        for i, p in zip(rng.permutation(len(mine)), mine):             # the crowd is left in half the pairs of each random run
            p["crowd_side"] = "L" if i % 2 == 0 else "R"
        pairs += mine
    return {"worlds": [worlds[i] for i in rng.permutation(len(worlds))], "pairs": [pairs[i] for i in rng.permutation(len(pairs))]}


def page(a) -> None:
    out = Path(a.out)
    if (out / "page_key.json").exists() and not a.force:
        sys.exit("page_key.json exists (Felix's answers refer to it); --force makes a new page")
    c = json.loads((out / "checks.json").read_text()) if (out / "checks.json").exists() else {}
    if "crowd" not in c:
        sys.exit("run `report` first; the page is only for a yardstick that holds")
    views = tuple(v for v in VIEWS if c["crowd"][v])
    if not views and not c["crowd"]["better"]:
        print("No number said yes, so there is nothing for Felix to confirm: no page needed.")
        return
    D, paths = Data(out), {k: v["path"] for k, v in json.loads((out / "runs.json").read_text()).items()}
    K_ = deck(D, a.seed, views, n_pairs=20 if c["crowd"]["better"] else 0)
    cache = {}

    def frames(k: str, w: int) -> np.ndarray:
        f = str(D.file[k][w])
        if (k, f) not in cache:
            d = np.load(Path(paths[k]) / "frames" / f"{f}.npz")
            cache[k, f] = dict(zip([str(i) for i in d["ids"]], d["frames"]))
        return cache[k, f][str(D.ids[k][w])]

    def loop(k: str, w: int) -> str:
        ims = [Image.fromarray(render.colorize(m.astype(np.float32) / 255)).resize((320, 320), Image.BILINEAR) for m in frames(k, w)]
        b = io.BytesIO()
        ims[0].save(b, "WEBP", save_all=True, append_images=ims[1:], duration=[450] * (len(ims) - 1) + [1100], loop=0, quality=80, method=4)
        return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()

    def still(k: str, w: int) -> str:
        b = io.BytesIO()
        Image.fromarray(AI.final_img(frames(k, w)[-1].astype(np.float32))).save(b, "PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    pairs = []
    for p in K_["pairs"]:
        x = (still("crowd", p["crowd"]), still(p["run"], p["random"]))
        pairs.append([D.words[p["noun"]], *(x if p["crowd_side"] == "L" else x[::-1])])
        p["word"] = D.words[p["noun"]]
    (out / "page_key.json").write_text(json.dumps(K_, indent=1))
    (out / "page.html").write_text(PAGE.replace("/*WORLDS*/", json.dumps([loop(x["run"], x["world"]) for x in K_["worlds"]])).replace("/*PAIRS*/", json.dumps(pairs))
                                   .replace("/*KEY*/", json.dumps(f"beyond-{out.name}-{a.seed}-{len(K_['worlds'])}")))
    print(f"{len(K_['worlds'])} worlds ({2 * EACH * len(views)} planned) and {len(pairs)} pairs ({20 if c['crowd']['better'] else 0} planned). Open {out / 'page.html'}; don't open page_key.json before it's done.")


def verdict(a) -> None:
    out = Path(a.out)
    key, c = json.loads((out / "page_key.json").read_text()), json.loads((out / "checks.json").read_text())
    m = re.fullmatch(r"\s*Worlds:((?:\s+\d+[YN])*)\s+Pairs:((?:\s+\d+[LR])*)\s*", a.answers or "")
    if not m:
        sys.exit('paste the whole line from the page: --answers "Worlds: 1Y 2N ... Pairs: 1L 2R ..."')
    wa, pa = ({int(x[:-1]): x[-1] for x in g.split()} for g in m.groups())
    if sorted(wa) != list(range(1, len(key["worlds"]) + 1)) or sorted(pa) != list(range(1, len(key["pairs"]) + 1)):
        sys.exit("some answers are missing")
    yes = lambda f: (sum(wa[i + 1] == "Y" for i, x in enumerate(key["worlds"]) if f(x)), sum(map(f, key["worlds"])))      # noqa: E731
    L, stand = ["# Beyond random: with Felix's look", ""], []
    for v in VIEWS:
        x, y = yes(lambda w: w["view"] == v and w["run"] == "crowd"), yes(lambda w: w["view"] == v and w["run"] != "crowd")
        if x[1]:
            ok = x[0] >= max(LEAST, y[0] - FEWER)
            stand += [v] * ok
            L.append(f"- {NAME[v]}: something there in **{x[0]} of {x[1]}** of the crowd's farthest worlds and {y[0]} of {y[1]} of random's ({max(LEAST, y[0] - FEWER)} needed): {'stands' if ok else 'does not stand'}.")
    if key["pairs"]:
        L.append(f"- Pairs for the same noun: the crowd's world preferred in {sum(pa[i + 1] == p['crowd_side'] for i, p in enumerate(key['pairs']))} of {len(key['pairs'])}; "
                 f"left chosen {sum(x == 'L' for x in pa.values())} times. Reported only.")
    said = [v for v in VIEWS if c["crowd"][v]]
    L += ["", "## Result", "",
          "- **More varied: " + (f"yes, in {' and '.join(stand)}.** Repeat from the other start before calling it a finding." if stand else
                                 "no claim.** The numbers said yes, but the crowd's extra range looks like a mess to Felix." if said else "no.**"),
          f"- **Better examples of everyday things: {'yes' if c['crowd']['better'] else 'no' if c['good']['better'] else 'not judged'}.**"]
    (out / "verdict.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Is something there?</title>
<style>body{font:17px system-ui;margin:0 auto;max-width:900px;padding:24px;background:#fff;color:#111}img{width:min(400px,44vw);border-radius:8px}
button{font:inherit;padding:10px 22px;margin:6px;border:1px solid #888;border-radius:8px;background:#f4f4f4;color:#111;cursor:pointer}.pick{padding:4px;border:0;background:none}
#row{display:flex;gap:16px;justify-content:center;margin:18px 0}h1{font-size:24px;text-align:center}#n{color:#555;text-align:center}#b{text-align:center}
textarea{width:100%;height:90px;font:14px monospace}</style><p id="n"></p><h1 id="q"></h1><div id="row"></div><div id="b"></div>
<script>
const W=/*WORLDS*/,P=/*PAIRS*/,KEY=/*KEY*/;let A=[];try{A=JSON.parse(localStorage.getItem(KEY)||'[]')}catch(e){}
const el=i=>document.getElementById(i),N=W.length+P.length,im=x=>'<img src="'+x+'">';
function keep(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}show()}
function say(x){A.push(x);keep()}function back(){A.pop();keep()}
function show(){const i=A.length,bk=i?'<br><button onclick="back()">Back</button>':'';if(i>=N){el('n').textContent='Done. Copy this line into the chat:';el('q').textContent='';el('row').innerHTML='';
el('b').innerHTML='<textarea readonly onclick="this.select()"></textarea>'+bk;el('b').querySelector('textarea').value='Worlds: '+A.slice(0,W.length).map((x,k)=>(k+1)+x).join(' ')+' Pairs: '+A.slice(W.length).map((x,k)=>(k+1)+x).join(' ');return}
el('n').textContent=(i+1)+' of '+N;if(i<W.length){el('q').textContent='Is something there, or is it just a mess?';el('row').innerHTML=im(W[i]);
el('b').innerHTML='<button onclick="say(\\'Y\\')">Something there</button><button onclick="say(\\'N\\')">Just a mess</button><br>Five moments of one world, 300 steps apart, in a loop.'+bk}else{const p=P[i-W.length];el('q').textContent='Which looks more like: '+p[0]+'?';
el('row').innerHTML='<button class="pick" onclick="say(\\'L\\')">'+im(p[1])+'</button><button class="pick" onclick="say(\\'R\\')">'+im(p[2])+'</button>';el('b').innerHTML='Click a picture.'+bk}}
show();
</script>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--run", action="append", required=True, help="NAME=folder; NAME: crowd, one, none, none2 (the second random run)")
    s.add_argument("--wordmap", default=None, help="a word_map.py run")
    s.add_argument("--wordset", default="6464", help="its snapshot with the same number of simulations")
    s.add_argument("--like", required=True, help="the ASAL illumination run with the same starting worlds, to check that the pictures match")
    s.add_argument("--nouns", required=True, help="THINGS' things_concepts.tsv")
    s.add_argument("--fm", default="real", choices=["real", "fake"])
    s.add_argument("--device", default=None)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--mixes", type=int, default=MIXES)
    g = sub.add_parser("page")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--force", action="store_true")
    v = sub.add_parser("verdict")
    v.add_argument("--out", required=True)
    v.add_argument("--answers", required=True)
    a = p.parse_args()
    {"score": score, "report": report, "page": page, "verdict": verdict}[a.cmd](a)


if __name__ == "__main__":
    main()
