"""Outside (12-29, ours; step 1 of the project doc "Longer crowd - design"): which kinds of world does a search find that neither random picking nor ASAL's
illumination finds with the same number of worlds? First on finished runs, to test the count before anything is spent on a new crowd.

"Outside illumination" alone proves nothing: random worlds are outside it too. So the crowd is held against a second random run, both looked at from the same
place: the worlds of the first random run and of illumination.

  python scripts/outside.py score  --out RUNS/outside-s4 --illum RUNS/asal-illum-s1 --beyond RUNS/beyond-s4 --backend auto --sim-batch 80     # Colab, GPU
  python scripts/outside.py report --out RUNS/outside-s4                                                                                     # minutes, no GPU
  Offline dry run: python3 tests/test_outside.py (made-up models and worlds). No judge calls anywhere, so no cost but Colab time.

  python scripts/outside.py mutation --out RUNS/outside-s4 --strong RUNS/crowd2-none-s4-strong      # after `report`: is it illumination's mutation? (below)

Which worlds. The crowd, one taste and two random runs were scored on 12-28 (beyond_random.py score; its set_*.npz are read, not made again). Illumination is
  new here: every world it bred in its first --upto simulations is grown again, drawn and embedded exactly as the others were. It saved only the worlds it kept
  (1,538 of 6,464); the others are rebuilt from the log, and every saved rule has to come out the same. The 64 starting worlds count as known to everyone.
  Speckle is left out. Two descriptions per world, from beyond_random.py: LOOKS (average over the five moments), CHANGE (how much each feature varies over them).
KINDS. A world is OUTSIDE if its nearest known world is farther away than the reach. The reach is set by the two random runs alone: 95% of the worlds of
  one have a world of the other within it. Outside worlds are gathered into kinds: the farthest one takes every outside world within the reach, then the farthest
  one left does the same, and so on. A kind counts if at least 5 worlds are in it. One litter is enough for that; single oddities are not.
The test. Crowd against random 2, known = random 1 + illumination + starts; then with the random runs swapped. The sessions of the two are mixed at random
  500 times (whole sessions, because the 64 worlds of a session are relatives); a lead counts if it is larger than 95% of the mixed ones.

Marks (set before looking; revised 12-29 after a separate review, still before any real number). A description is used only if its checks hold:
  a  the two random runs are not told apart (known = the crowd + illumination + starts, as many worlds as in the test itself): two-sided p above 0.025
  b  planted kinds are seen (same known worlds): 20 litters of a random run moved to places where nobody has anything (beyond illumination's farthest worlds);
     p 0.05 or less in most of 5 tries in each of the two random runs. Whether 10 are seen as well is reported
Then "ahead" means, against each random run: p 0.05 or less; still a lead when single oddities count too (else tighter litters alone can win); the same sign with
CLIP (SigLIP2 decides); and for CHANGE also p 0.05 or less when every world's change is scaled to one strength (else simply changing more can win;
worlds stiller than the stillest fifth of random's are not blown up).
  ahead          the old crowd already has kinds of its own. Felix looks at them, blind, before anything is claimed; then the new crowd
  not ahead      expected. The count works and random's number is the bar for the new crowd
  a check fails  the count is mended before a new crowd is run. If a fails, look first at how strongly the two random runs change
How often, in made-up searches of the real size, both random runs as opponents: an equal crowd comes out ahead in 0 of 60 tries; one with 20 kinds of its own in 3, 10 and
  11 of 12, with 10 in 0, 2 and 5 of 12 (siblings very unlike, middling, very alike; without the last two conditions). So "not ahead" can't rule out ten new kinds.
Reported beside it, deciding nothing: other reaches (90 and 98%), the count without illumination, how alike siblings are, how strongly outside worlds change,
illumination's own kinds.
Limits: one start and one crowd run; kinds in the eyes of two picture models; sessions aren't quite independent; the number grows with the number of worlds and
shrinks with the number of known ones, so it compares only searches of the same size seen from the same place. Illumination also mutates harder (3.0, with ring
edits) than the sessions (2.0 to 0.8), so part of being outside it is the mutation. That doesn't touch crowd against random.

MUTATION (12-29, after the first report: 23 kinds in looks that neither random run has for illumination, 4 for the crowd). Illumination mutates at 3.0 with ring edits,
the sessions at 2.0 down to 0.8 without. So: random picking once more, the same in everything but illumination's mutation (taste_search.py run --mutation
illumination). Marks, set before that run. Looks decide, in kinds that neither random run has:
  12 or more (half of illumination's), and p 0.05 or less against each random run    the mutation is enough. The new crowd and its random twin use it
  6 or fewer                                                                          the mutation alone doesn't do it; the crowd keeps the sessions' mutation. (Illumination also breeds one child
                                                                                      at a time from 256 parents, so this isn't proof for its way of choosing)
  anything else                                                                       open. Partly the mutation; talk
How many of illumination's kinds are left once the strong random run is known too is reported beside it.

Writes <out>: parts/ (illumination's worlds, their five moments at half size and their embeddings; a part counts once its file exists, so a stopped run goes on), info.json,
result.json, report.md, look/ (pictures for Claude; Felix shouldn't open them, he may rate these worlds later).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import asal_illum as AI
import beyond_random as BR
import taste_search as TS
from lenia import backend
from lenia.sim import Rule
from vocab_check import embedders, recolor

REACH, OTHERS, LEAST, MIXES, LEVEL = 0.95, (0.90, 0.98), 5, 500, 0.05
PLANT, TRIES, FAR, STILL = 20, 10, 1.5, 0.2             # check b: kinds put in, tries, how many reaches away from every random world; "one strength": the stillest share
PART, SAME, DIFFER, TEXTURE = 160, 3.0, 0.40, 0.02      # worlds per file; replay: mean difference per tile (of 255), share that may differ; texture against the log
                                                        # (worlds are chaotic: on a CPU 5 of 32 real ones drift that far; a wrong rebuild would throw off most)
VIEWS, MODELS = BR.VIEWS, ("siglip2", "clip")
NAME = {"crowd": "the crowd", "one": "one taste", "none": "random 1", "none2": "random 2", "illum": "illumination"}


# ---------- score: illumination's worlds, seen as the others were ----------

def bred_by(illum: Path, upto: int) -> list:
    """Every world the run bred within its first `upto` simulations, in order, also those it threw out at once: only the rules of the ones it kept were saved,
    but each child follows from the seed, the iteration and its parent, and the log names every parent. Checked against every saved rule."""
    st, saved = json.loads((illum / "state.json").read_text()), AI.read_members(illum)
    log = {}
    for row in csv.DictReader(open(illum / "log.csv", newline="")):          # an iteration done twice after a stop has the same rows twice
        log[row["id"]] = row
    rows = {}
    for x in log.values():
        rows.setdefault(int(x["it"]), []).append(x)
    ea, pop, n, out, checked = AI.ea_of(st), st["args"]["pop"], 0, [], 0
    for h in st["history"]:
        it, n = h["it"], n + h["children"]
        if n > upto:
            break
        rs = sorted(rows.get(it, []), key=lambda x: x["id"])
        if len(rs) != h["children"]:
            sys.exit(f"{illum}/log.csv has {len(rs)} of the {h['children']} worlds of iteration {it}")
        if it == 0:
            rules = AI.seed_rules(ea)
        else:
            rng = np.random.default_rng([ea.seed, 717, it])
            for _ in rs:                                                      # the run drew all parents first
                rng.integers(pop)
            rules = [AI.child_of(Rule.from_dict(saved[x["parent"]]["rule"]), rng, ea.mut_scale) for x in rs]
        for x, rule in zip(rs, rules):
            rule = json.loads(json.dumps(rule.to_dict()))
            if x["id"] in saved:
                checked += 1
                if saved[x["id"]]["rule"] != rule:
                    sys.exit(f"STOPPED: {x['id']} of {illum}, rebuilt from its parent, is not the world the run saved. Show this to Claude.")
            out.append({"id": x["id"], "it": it, "rule": rule, "kept": x["id"] in saved, "texture": float(x["texture"])})
    if len(out) != upto:
        sys.exit(f"{illum} has no step that ends at {upto:,} simulations (nearest below: {len(out):,})")
    print(f"illumination: {len(out):,} worlds bred in {upto:,} simulations, {len(out) - checked:,} rebuilt; all {checked:,} saved ones came out the same", file=sys.stderr, flush=True)
    return out


def replayed(illum: Path, ids: list, tiles: np.ndarray) -> list:
    """Mean difference between each regrown world's last picture and the one the run saved, where it saved one."""
    old = {}
    for name in AI.snap_names(illum):
        s = AI.load_set(illum, name)
        old.update(zip(s["ids"], s["tiles"]))
    return [(i, float(np.abs(old[i].astype(int) - t).mean())) for i, t in zip(ids, tiles) if i in old]


def small(frames: np.ndarray) -> np.ndarray:
    """Half the size, for looking only (a quarter of the space on Drive). The embeddings are made from the full pictures."""
    f = frames.astype(np.uint16)
    return ((f[..., ::2, ::2] + f[..., 1::2, ::2] + f[..., ::2, 1::2] + f[..., 1::2, 1::2]) // 4).astype(np.uint8)


def score(a) -> None:
    out, illum, beyond = Path(a.out), Path(a.illum), Path(a.beyond)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    st = json.loads((illum / "state.json").read_text())
    runs = json.loads((beyond / "runs.json").read_text())
    ea = AI.ea_of(st)
    for k in ("crowd", "one", "none", "none2"):
        if not (beyond / f"set_{k}.npz").exists():
            sys.exit(f"{beyond}/set_{k}.npz is missing: run beyond_random.py score first")
        s = runs[k]["settings"]
        bad = [x for x in ("size", "R", "beta", "warmup", "render", "start_seed", "max_texture", "init", "init_seed") if s.get(x) != st["settings"].get(x)]
        if bad:
            sys.exit(f"STOPPED: {k} and illumination differ in {', '.join(bad)}, so they are not the same kind of search")
    W = bred_by(illum, a.upto)
    sims = {k: len(runs[k]["bred"]) + len(runs[k]["seeds"]) for k in ("crowd", "none", "none2")}
    info = {"illum": str(illum), "beyond": str(beyond), "upto": a.upto, "worlds": len(W), "fm": a.fm, "others": sims}
    f = out / "info.json"
    if f.exists() and json.loads(f.read_text()) != info:
        sys.exit(f"{out} was started with other settings. Use a new --out")
    f.write_text(json.dumps(info))
    todo = [k for k in range(0, len(W), PART) if not (out / "parts" / f"p{k // PART:03d}.npz").exists()]
    print(f"{len(todo)} of {-(-len(W) // PART)} parts to do", file=sys.stderr, flush=True)
    if todo:
        backend.configure(a.backend)
        if a.sim_batch:
            ea.sim_batch = a.sim_batch
        E, t0, diffs = {k: BR.Quick(e, k) for k, e in embedders(a.fm, a.device).items()}, time.time(), []
        off = []
        for n, k in enumerate(todo, 1):
            ws = W[k:k + PART]
            grown = TS.grow([Rule.from_dict(w["rule"]) for w in ws], ea)
            frames = np.stack([g[0][TS.MOMENTS] for g in grown])
            t = np.stack([[AI.final_img(m.astype(np.float32)) for m in x] for x in frames])                   # beyond_random.drawn, for frames that aren't in a file
            diffs += replayed(illum, [w["id"] for w in ws], t[:, -1])
            far = [i for i, d in diffs if d > SAME]
            off += [abs(g[1] - w["texture"]) > TEXTURE for g, w in zip(grown, ws)]        # the log has the texture of every world, also of those thrown out
            if sum(off) > max(1, DIFFER * len(off)):
                sys.exit(f"STOPPED: {sum(off)} of {len(off)} regrown worlds have another texture than the log says. Show this to Claude. Nothing of this part was saved.")
            if n == 1 and k == 0 and len(diffs) < 10 or len(far) > max(1, DIFFER * len(diffs)):
                sys.exit(f"STOPPED: {len(far)} of {len(diffs)} regrown worlds don't look like the run's own pictures of them. Show this to Claude. Nothing of this part was saved.")
            Z = BR.embed(E, np.stack([recolor(t, p) for p in BR.PALETTES], 1))
            AI.save_npz(out / "parts" / f"p{k // PART:03d}.npz", ids=np.array([w["id"] for w in ws]), it=np.array([w["it"] for w in ws]), kept=np.array([w["kept"] for w in ws]), frames=small(frames), texture=np.array([g[1] for g in grown]),
                        noise=np.array([bool(ea.max_texture > 0 and g[1] > ea.max_texture) for g in grown]), **{m: z.astype(np.float16) for m, z in Z.items()})
            print(f"part {n} of {len(todo)}: {time.time() - t0:.0f} s; {len(diffs)} compared with the run's own pictures, {len(far)} differ; texture differs from the log in {sum(off)} of {len(off)}; middle difference "
                  f"{np.median([d for _, d in diffs]) if diffs else float('nan'):.2f} of 255", file=sys.stderr, flush=True)
    print(f"Scored: {len(W):,} worlds of illumination. Next: report.")


# ---------- the count ----------

def nearest(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Each world's distance to the nearest of Y."""
    out, qy = [], (Y ** 2).sum(1)
    for a in range(0, len(X), 1000):
        x = X[a:a + 1000]
        out.append(((x ** 2).sum(1)[:, None] + qy[None] - 2 * x @ Y.T).min(1))
    return np.sqrt(np.maximum(np.concatenate(out), 0))


class Outside:
    """The worlds of one or two searches seen from the same known worlds: which are outside, and how many kinds they make for any choice of sessions."""

    def __init__(self, X: np.ndarray, unit: np.ndarray, d: np.ndarray, reach: float, least: int = LEAST):
        self.unit, self.least = unit, least
        o = np.nonzero(d > reach)[0]
        self.out = o[np.argsort(-d[o], kind="stable")]                       # farthest first
        x, q = X[self.out], (X[self.out] ** 2).sum(1)
        self.near = np.zeros((len(x), len(x)), bool)                          # which outside worlds lie within the reach of each other
        for a in range(0, len(x), 1000):
            self.near[a:a + 1000] = q[a:a + 1000, None] + q[None] - 2 * x[a:a + 1000] @ x.T <= reach ** 2
        np.fill_diagonal(self.near, True)

    def kinds(self, has: np.ndarray, members: list = None) -> list:
        """has: worlds of one search -> the first world of each of its kinds, farthest first. self.all: how many there are with single oddities."""
        mine = has[self.out]
        free, firsts, self.all = mine.copy(), [], 0
        for i in np.nonzero(mine)[0]:
            if free[i]:
                kind = self.near[i] & free                                     # a world belongs to one kind only
                free &= ~kind
                self.all += 1
                if kind.sum() >= self.least:
                    firsts.append(int(self.out[i]))
                    if members is not None:
                        members.append(self.out[kind])
        return firsts

    def of(self, units) -> tuple:
        """(kinds, kinds and single oddities) of the worlds of these sessions."""
        return len(self.kinds(np.isin(self.unit, units))), self.all


def one_strength(X: np.ndarray, least: float) -> np.ndarray:
    """Every world's change scaled to one strength; those that change less than `least` are only divided by it (a tiny change has no direction worth comparing)."""
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), least)


def reach_of(A: np.ndarray, B: np.ndarray, share: float = REACH) -> float:
    """The distance within which this share of each random run's worlds has a world of the other (mean of the two directions)."""
    return float((np.quantile(nearest(A, B), share) + np.quantile(nearest(B, A), share)) / 2)


def versus(A: tuple, B: tuple, known: np.ndarray, reach: float, mixes: int, seed: int, least: int = LEAST) -> dict:
    """A and B: (worlds, sessions). Kinds outside the known worlds, A's lead over B, and how many random mixes of their sessions reach it. The same for single
    outside worlds counted as kinds (`all`)."""
    ua, ub = np.unique(A[1], return_inverse=True), np.unique(B[1], return_inverse=True)
    n, N = len(ua[0]), len(ua[0]) + len(ub[0])
    X = np.concatenate([A[0], B[0]])
    d = nearest(X, known)
    O = Outside(X, np.concatenate([ua[1], n + ub[1]]), d, reach, least)
    a, b = O.of(np.arange(n)), O.of(np.arange(n, N))
    rng, null = np.random.default_rng([seed, 1229]), []
    for _ in range(mixes):
        q = rng.permutation(N)
        null.append(np.subtract(O.of(q[:n]), O.of(q[n:])))
    null = np.array(null, float).reshape(-1, 2)
    one = BR.tested(a[1] - b[1], null[:, 1], a=a[1], b=b[1])
    return BR.tested(a[0] - b[0], null[:, 0], a=a[0], b=b[0], out_a=int((d[:len(A[0])] > reach).sum()), out_b=int((d[len(A[0]):] > reach).sum()), all=one)


def planted(A: tuple, B: tuple, files: tuple, new: np.ndarray, known: np.ndarray, reach: float, mixes: int, n: int = None) -> list:
    """Check b: n new kinds put into as many sessions of one random run, in turn B and A -> [its lead over the other for each try]. new: first worlds far from
    everything anyone has. A kind is a real litter of the run (up to 8 siblings, as alike as they are), moved there. files: which step each world is from."""
    n, out = n or PLANT, []
    for i in range(TRIES):
        rng, (host, file, other) = np.random.default_rng([i, 1230]), ((B, files[1], A), (A, files[0], B))[i % 2]
        X, names = host[0].copy(), np.unique(host[1])
        for s, z in zip(rng.choice(names, n, replace=False), new[rng.choice(len(new), n, replace=False)]):
            mine = host[1] == s
            at = np.nonzero(mine & (file == rng.choice(np.unique(file[mine]))))[0]
            X[at] = z + host[0][at] - host[0][at].mean(0)
        out.append(versus((X, host[1]), other, known, reach, mixes, i))
    return out


def seen_in(tries: list) -> list:
    """[tries that saw the planted kinds in random 2, in random 1]."""
    return [sum(x["p"] <= LEVEL for x in tries[i::2]) for i in (0, 1)]


def alike(A: tuple, file: np.ndarray) -> float:
    """The middle distance between two siblings (neighbours in the same session and step)."""
    X, s = A
    same = (s[1:] == s[:-1]) & (file[1:] == file[:-1])
    return float(np.median(np.linalg.norm(X[1:] - X[:-1], axis=1)[same]))


def far_kinds(X: np.ndarray, known: np.ndarray, reach: float, n: int = 100) -> np.ndarray:
    """Up to n made-up first worlds of kinds nobody has: each of X's worlds, farthest first, is pushed straight away from its nearest other known world, FAR
    reaches and up to three times that, until it is clearly outside (0.8 FAR from all known worlds and from X, and from the kinds before it)."""
    got, q, all_ = [], (known ** 2).sum(1), np.concatenate([known, X])
    for i in np.argsort(-nearest(X, known), kind="stable"):
        y = known[int((q - 2 * known @ X[i]).argmin())]
        away = (X[i] - y) / max(float(np.linalg.norm(X[i] - y)), 1e-9)
        for f in (1, 1.5, 2, 3):
            z = y + f * FAR * reach * away
            if nearest(z[None], all_)[0] >= .8 * FAR * reach and (not got or nearest(z[None], np.stack(got))[0] >= .8 * FAR * reach):
                got.append(z)
                break
        if len(got) == n:
            break
    return np.stack(got).astype(np.float32) if got else np.zeros((0, X.shape[1]), np.float32)


# ---------- report ----------

class Data:
    """{search: {model: {view: (worlds, dims)}}}, sessions, where each world's pictures are; the starting worlds apart."""

    def __init__(self, out: Path):
        self.out, self.info = out, json.loads((out / "info.json").read_text())
        beyond = Path(self.info["beyond"])
        self.view, self.session, self.ids, self.file, self.starts = {}, {}, {}, {}, None
        for k in ("crowd", "one", "none", "none2"):
            s = np.load(beyond / f"set_{k}.npz")
            ok, first = ~s["noise"] & (s["session"] >= 0), ~s["noise"] & (s["session"] < 0)
            self.view[k] = {m: BR.describe(s[m][ok].astype(np.float32)) for m in MODELS}
            self.session[k], self.ids[k], self.file[k] = s["session"][ok], s["ids"][ok], s["where"][ok]
            if k == "none":
                self.starts = {m: BR.describe(s[m][first].astype(np.float32)) for m in MODELS}
        parts = sorted((out / "parts").glob("p*.npz"))
        if len(parts) != -(-self.info["worlds"] // PART):
            sys.exit(f"{out}: {len(parts)} of {-(-self.info['worlds'] // PART)} parts are there. Run `score` again, it goes on")
        P = [{x: d[x] for x in ("ids", "it", "kept", "noise", *MODELS)} for d in map(np.load, parts)]
        ids = np.concatenate([p["ids"] for p in P])
        ok = ~np.concatenate([p["noise"] for p in P]) & ~np.char.startswith(ids, "s")
        self.view["illum"] = {m: BR.describe(np.concatenate([p[m] for p in P])[ok].astype(np.float32)) for m in MODELS}
        self.ids["illum"], self.file["illum"] = ids[ok], np.concatenate([[f.stem] * len(p["ids"]) for f, p in zip(parts, P)])[ok]
        self.session["illum"] = np.concatenate([p["it"] for p in P])[ok]           # an iteration's children stand in for a session (only counted, never mixed)
        self.kept = np.concatenate([p["kept"] for p in P])[ok]
        self.paths = {k: v["path"] for k, v in json.loads((beyond / "runs.json").read_text()).items() if k in self.view}

    def side(self, k: str, view: str, m: str = "siglip2") -> tuple:
        return self.view[k][m][view], self.session[k]

    def known(self, view: str, *ks, m: str = "siglip2") -> np.ndarray:
        return np.concatenate([self.starts[m][view], *[self.view[k][m][view] for k in ks]])

    def frames(self, k: str, i: int) -> np.ndarray:
        f = self.out / "parts" / f"{self.file[k][i]}.npz" if k == "illum" else Path(self.paths[k]) / "frames" / f"{self.file[k][i]}.npz"
        d = np.load(f)
        return d["frames"][[str(x) for x in d["ids"]].index(str(self.ids[k][i]))]


def sheet(D: Data, picks: list, name: str, px: int = 150) -> None:
    """One row per world: its five moments."""
    im = Image.new("RGB", (5 * px + 170, max(1, len(picks)) * (px + 4)), "white")
    d = ImageDraw.Draw(im)
    for r, (k, i) in enumerate(picks):
        d.text((4, r * (px + 4) + 60), f"{NAME[k]}\n{D.ids[k][i]}", fill="black")
        for c, m in enumerate(D.frames(k, i)):
            im.paste(Image.fromarray(AI.final_img(m.astype(np.float32))).resize((px, px)), (170 + c * px, r * (px + 4)))
    (D.out / "look").mkdir(exist_ok=True)
    im.save(D.out / "look" / name)


def report(a) -> None:
    out, t0 = Path(a.out), time.time()
    D = Data(out)
    say = lambda x: print(f"{time.time() - t0:.0f} s: {x}", file=sys.stderr, flush=True)      # noqa: E731
    picks = {}
    few, res, R = max(100, a.mixes // 5), {"mixes": a.mixes, "views": {}}, ("none", "none2")
    L = ["# Outside: kinds of world that neither random picking nor illumination finds", "",
         f"Illumination: {len(D.ids['illum']):,} bred worlds in {D.info['upto']:,} simulations, {int(D.kept.sum()):,} of them ever kept. The others: " + ", ".join(f"{NAME[k]} {len(D.ids[k]):,}" for k in ("crowd", "one", *R))
         + f" bred worlds each run. {a.mixes:,} random mixes of whole sessions per test."]
    for v in VIEWS:
        reach = {m: reach_of(D.view["none"][m][v], D.view["none2"][m][v]) for m in MODELS}
        rr = versus(D.side("none", v), D.side("none2", v), D.known(v, "crowd", "illum"), reach["siglip2"], a.mixes, 1)
        say(f"{v}: random against random")
        both = D.known(v, *R)
        new = far_kinds(D.view["illum"]["siglip2"][v], D.known(v, "crowd", *R), reach["siglip2"])
        pl, half = [planted(D.side("none", v), D.side("none2", v), (D.file["none"], D.file["none2"]), new, D.known(v, "crowd", "illum"), reach["siglip2"], few, n) if len(new) >= n else [] for n in (PLANT, PLANT // 2)]
        say(f"{v}: planted kinds")
        seen = seen_in(pl)
        ok = [rr["p_two_sided"] > LEVEL / len(VIEWS), all(4 * x > TRIES for x in seen)]
        V = {"reach": reach, "random": rr, "planted": pl, "planted_half": half, "new_kinds_available": len(new), "checks": ok, "good": all(ok), "crowd": {}}
        L += ["", f"## {v.capitalize()}", "", "| Check | Result | |", "|---|---|---|",
              f"| a. two random runs are not told apart | {rr['a']} and {rr['b']} kinds, p {rr['p_two_sided']:.3f} (must be above {LEVEL / len(VIEWS):.3f}) | {'**holds**' if ok[0] else '**FAILS**'} |",
              f"| b. {PLANT} planted kinds are seen | " + (f"{np.mean([x['a'] for x in pl]):.0f} against {np.mean([x['b'] for x in pl]):.0f} kinds, seen in {seen[0]} of {len(pl[::2])} tries in random 2 and {seen[1]} of {len(pl[1::2])} in random 1 (most of each needed)" if pl else
                                                            f"not possible: only {len(new)} such kinds could be made")
              + f" | {'**holds**' if ok[1] else '**FAILS**'} |", ""]
        if not all(ok):
            L.append(f"**{v.capitalize()} is not used: a check failed.** The numbers below are only described.")
        L.append(f"- {PLANT // 2} planted kinds are seen in {sum(seen_in(half))} of {TRIES} tries (decides nothing).")
        for ref, other in (R, R[::-1]):
            known = {m: D.known(v, ref, "illum", m=m) for m in MODELS}
            x = versus(D.side("crowd", v), D.side(other, v), known["siglip2"], reach["siglip2"], a.mixes, 3)
            c = versus(D.side("crowd", v, "clip"), D.side(other, v, "clip"), known["clip"], reach["clip"], 0, 3)
            x.update(clip_gap=c["gap"], clip=[c["a"], c["b"]], one=versus(D.side("one", v), D.side(other, v), known["siglip2"], reach["siglip2"], 0, 3)["a"])
            y = versus(D.side("crowd", v), D.side(other, v), D.known(v, ref), reach["siglip2"], 0, 3)
            x["without_illumination"] = [y["a"], y["b"]]
            if v == "change":                                                       # the same with every world's change scaled to one strength
                low = float(np.quantile(np.concatenate([np.linalg.norm(D.view[k]["siglip2"][v], axis=1) for k in R]), STILL))
                U = {k: one_strength(D.view[k]["siglip2"][v], low) for k in ("crowd", *R)}
                y = versus((U["crowd"], D.session["crowd"]), (U[other], D.session[other]), one_strength(known["siglip2"], low), reach_of(U["none"], U["none2"]), a.mixes, 3)
                x["one_strength"] = {k: y[k] for k in ("a", "b", "p")}
            x["other_reach"] = {}
            for s in OTHERS:
                y = versus(D.side("crowd", v), D.side(other, v), known["siglip2"], reach_of(D.view["none"]["siglip2"][v], D.view["none2"]["siglip2"][v], s), few, 3)
                x["other_reach"][str(s)] = {k: y[k] for k in ("a", "b", "p")}
            x["ahead"] = bool(x["p"] <= LEVEL and x["all"]["gap"] > 0 and x["clip_gap"] > 0 and x.get("one_strength", x)["p"] <= LEVEL)
            V["crowd"][other] = x
            say(f"{v}: the crowd against {NAME[other]}")
        ill = {k: versus(D.side(k, v), D.side("one", v), both, reach["siglip2"], 0, 3)["a"] for k in ("illum", "crowd")}
        V["against_both_random"] = ill
        V["ahead"] = bool(all(ok) and all(x["ahead"] for x in V["crowd"].values()))
        res["views"][v] = V
        L += ["", "| Known worlds | Kinds: the crowd | Kinds: the other random run | Lead needed | p | With single oddities | " + ("One strength, p | " if v == "change" else "") + "CLIP: crowd, random | |", "|" + "---|" * (9 if v == "change" else 8)]
        for ref, other in (R, R[::-1]):
            x = V["crowd"][other]
            L.append(f"| {NAME[ref]} + illumination + starts | **{x['a']}** ({x['out_a']} worlds outside) | **{x['b']}** ({x['out_b']}) | {x['needed']:+.0f} | {x['p']:.3f} | {x['all']['a']} against {x['all']['b']} | "
                     + (f"{x['one_strength']['a']} against {x['one_strength']['b']}, {x['one_strength']['p']:.3f} | " if v == "change" else "") + f"{x['clip'][0]}, {x['clip'][1]} | "
                     f"{'not judged' if not all(ok) else 'ahead' if x['ahead'] else 'not ahead'} |")
        y = V["crowd"]["none2"]
        L += ["", "- Other reaches, first row: " + "; ".join(f"{float(s):.0%}: {z['a']} against {z['b']}, p {z['p']:.3f}" for s, z in y["other_reach"].items())
              + f". One taste: {y['one']}.",
              f"- Without illumination among the known worlds, first row: {y['without_illumination'][0]} against {y['without_illumination'][1]}. If that is hardly more, illumination adds little to what random 1 already reaches.",
              f"- Known = both random runs + starts: illumination has {ill['illum']} kinds of its own, the crowd {ill['crowd']}.",
              "- How strongly worlds change on average: " + ", ".join(f"{NAME[k]} {np.linalg.norm(D.view[k]['siglip2']['change'], axis=1).mean():.4f}" for k in ("crowd", *R, "illum")) + "."]
        L.append("- Litters (tighter ones make kinds more easily): middle distance between siblings, in reaches: " + ", ".join(f"{NAME[k]} {alike(D.side(k, v), D.file[k]) / reach['siglip2']:.2f}" for k in ("crowd", *R)) + ".")
        for k, ks in (("crowd", R), ("none2", ("none",)), ("illum", R)):       # what the numbers point at
            X, u = D.side(k, v)
            O, m = Outside(X, u, nearest(X, D.known(v, *ks, *(() if k == "illum" else ("illum",)))), reach["siglip2"]), []
            got = O.kinds(np.ones(len(X), bool), m)
            picks[v] = picks.get(v, []) + [(k, i) for i in got[:10]]
            V[f"look_{k}"] = [str(D.ids[k][i]) for i in got]
            if got:
                L.append(f"- {NAME[k].capitalize()}, outside {'both random runs' if k != 'none2' else 'random 1'}{' and illumination' if k != 'illum' else ''}: {len(got)} kinds, {np.mean([len(np.unique(u[x])) == 1 for x in m]):.0%} of them from a single "
                         f"{'step' if k == 'illum' else 'session'}, {len(np.unique(u[np.concatenate(m)]))} {'steps' if k == 'illum' else 'sessions'} in all. Strength of change of these worlds: "
                         f"{np.linalg.norm(D.view[k]['siglip2']['change'][np.concatenate(m)], axis=1).mean():.4f}.")
    good, ahead = [v for v in VIEWS if res["views"][v]["good"]], [v for v in VIEWS if res["views"][v]["ahead"]]
    res["good"], res["ahead"] = good, ahead
    L += ["", "## What it says, by the marks set beforehand", "",
          "- The count can be used for: " + (" and ".join(good) or "**nothing. Mend it before a new crowd is run**") + ".",
          "- The old crowd has more kinds of its own than random picking: " + (f"**yes, in {' and '.join(ahead)}.** Felix looks at them blind before anything is claimed. One start and one run: no finding." if ahead else
                                                                              "**no.** That was expected. " + (("The bar for the new crowd is random's number." if good else ""))),
          "- Whether such kinds are worth anything, no number here says."]
    (out / "result.json").write_text(json.dumps(res, indent=1))
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        for v, x in picks.items():
            sheet(D, x, f"{v}.png")
    except OSError as e:                                                             # the runs' folders aren't where they were when they were scored
        print(f"No pictures for Claude: {e}. The report is complete.", file=sys.stderr)


def mutation(a) -> None:
    out, path = Path(a.out), Path(a.strong)
    info, f = json.loads((out / "info.json").read_text()), out / "set_strong.npz"
    beyond = Path(info["beyond"])
    if not f.exists():
        st, ws = BR.read_run(path, "none")
        old = json.loads((beyond / "runs.json").read_text())["none"]
        now = {**{x: st["args"][x] for x in ("sessions", "gens", "children", "show", "at_once", "sched")}, **{x: v for x, v in st["settings"].items() if x != "sim_batch"}}
        off = [k for k in now if k != "sched" and now[k] != old["settings"].get(k)]
        if off or not st["args"].get("rings") or st["args"]["seed"] == old["seed"]:
            sys.exit(f"{path} should differ from the first random run in its mutation and its --seed only" + (f", not in {', '.join(off)}" if off else ""))
        BR.same_order(path, ws)
        E, t0, order, Z = {k: BR.Quick(e, k) for k, e in embedders(a.fm, a.device).items()}, time.time(), [], {m: [] for m in MODELS}
        for part, pics in BR.drawn(path, ws):
            if part[0]["session"] < 0:
                BR.same_pictures(Path(info["illum"]), part, pics[:, 0, -1])
            for m, z in BR.embed(E, pics).items():
                Z[m].append(z.astype(np.float16))
            order += part
            if len(order) % 800 < 80:
                print(f"{len(order):,} of {len(ws):,} worlds, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
        AI.save_npz(f, ids=np.array([w["id"] for w in order]), session=np.array([w["session"] for w in order]), noise=np.array([w["noise"] for w in order]),
                    where=np.array([w["file"] for w in order]), made_from=np.array(str(path)), **{m: np.concatenate(z) for m, z in Z.items()})
    D, s, R = Data(out), np.load(f), ("none", "none2")
    if str(s["made_from"]) != str(path):
        sys.exit(f"{f} was made from {s['made_from']}")
    ok = ~s["noise"] & (s["session"] >= 0)
    D.view["strong"], D.session["strong"] = {m: BR.describe(s[m][ok].astype(np.float32)) for m in MODELS}, s["session"][ok]
    D.ids["strong"], D.file["strong"], D.paths["strong"] = s["ids"][ok], s["where"][ok], str(path)
    NAME["strong"], res, picks = "strong random", {}, {}
    L = ["# Is it illumination's mutation?", "", f"Random picking with illumination's mutation: {int(ok.sum()):,} bred worlds, {np.mean(s['noise']):.0%} speckled (random 1: {np.mean(np.load(beyond / 'set_none.npz')['noise']):.0%})."]
    for v in VIEWS:
        reach = {m: reach_of(D.view["none"][m][v], D.view["none2"][m][v]) for m in MODELS}
        own = lambda k, *more, m="siglip2": len(Outside(D.view[k][m][v], D.session[k], nearest(D.view[k][m][v], D.known(v, *R, *more, m=m)), reach[m]).kinds(np.ones(len(D.view[k][m][v]), bool)))      # noqa: B023, E731
        n = {k: own(k) for k in ("strong", "illum", "crowd", "one")}
        t = {o: versus(D.side("strong", v), D.side(o, v), D.known(v, ref), reach["siglip2"], a.mixes, 5) for ref, o in (R, R[::-1])}
        x = res[v] = {"kinds": n, "clip": {k: own(k, m="clip") for k in ("strong", "illum")}, "against": t, "illum_left": own("illum", "strong"), "strong_left": own("strong", "illum")}
        L += ["", f"## {v.capitalize()}", "", "| Kinds that neither random run has | |", "|---|---|", *[f"| {NAME[k]} | **{c}** |" for k, c in n.items()], "",
              *[f"- Against {NAME[o]}, seen from the other random run: {y['a']} kinds against {y['b']}, p {y['p']:.3f} (outside worlds {y['out_a']} against {y['out_b']}; with single oddities {y['all']['a']} against {y['all']['b']})." for o, y in t.items()],
              f"- Illumination keeps {x['illum_left']} of its {n['illum']} when the strong random run is known too; the strong run keeps {x['strong_left']} of {n['strong']} when illumination is.",
              f"- By CLIP: strong random {x['clip']['strong']}, illumination {x['clip']['illum']}."]
        O = Outside(D.view["strong"]["siglip2"][v], D.session["strong"], nearest(D.view["strong"]["siglip2"][v], D.known(v, *R)), reach["siglip2"])
        picks[v] = [("strong", i) for i in O.kinds(np.ones(int(ok.sum()), bool))[:12]]
    n, sure = res["looks"]["kinds"]["strong"], all(y["p"] <= LEVEL for y in res["looks"]["against"].values())
    res["verdict"] = "mutation" if n >= 12 and sure else "choosing" if n <= 6 else "open"
    L += ["", "## What it says, by the marks set beforehand", "", {"mutation": "**The mutation is enough** to get to kinds the gentle random runs never reach. The new crowd and its random twin use it.",
                                                                 "choosing": "**The mutation alone doesn't do it.** Look first whether the strong run's worlds are speckled or scattered (above). If not, the new crowd keeps the gentler mutation.",
                                                                 "open": "**Open:** partly the mutation. Talk before choosing for the new crowd."}[res["verdict"]]]
    (out / "mutation.json").write_text(json.dumps(res, indent=1))
    (out / "mutation.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        for v, x in picks.items():
            sheet(D, x, f"strong_{v}.png")
    except OSError as e:
        print(f"No pictures for Claude: {e}. The report is complete.", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--illum", required=True, help="the ASAL illumination run from the same starting worlds")
    s.add_argument("--beyond", required=True, help="the folder of beyond_random.py score, with crowd, one, none and none2")
    s.add_argument("--upto", type=int, default=6464, help="illumination's worlds from its first this many simulations")
    s.add_argument("--fm", default="real", choices=["real", "fake"])
    s.add_argument("--device", default=None)
    s.add_argument("--backend", default="auto")
    s.add_argument("--sim-batch", type=int, default=None)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--mixes", type=int, default=MIXES)
    m = sub.add_parser("mutation")
    m.add_argument("--out", required=True)
    m.add_argument("--strong", required=True, help="random picking with illumination's mutation")
    m.add_argument("--mixes", type=int, default=MIXES)
    m.add_argument("--fm", default="real", choices=["real", "fake"])
    m.add_argument("--device", default=None)
    a = p.parse_args()
    {"score": score, "report": report, "mutation": mutation}[a.cmd](a)


if __name__ == "__main__":
    main()
