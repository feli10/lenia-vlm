"""Judging the longer crowd (12-31, ours; project doc "Longer crowd - final design", marks set there on 12-30, before anything here saw a number).

  python scripts/long_score.py score --out RUNS/long-score-s1 --long RUNS/long-s1 --illum RUNS/long-illum-s1 --old RUNS/outside-s4      # Colab, GPU; about 3.5 hours, 5 cents
  python scripts/long_score.py verdict --out RUNS/long-score-s1 --sheets "..." --finds "..."                                        # Felix's two lines; seconds
  Offline: python3 tests/test_long_score.py (made-up models and worlds; known answers).

`score` does these in order, each once (a stopped run goes on):
  same    the picture models still say what they said in step 1: worlds of an old run are embedded again and must come out the same
  old     step 1's finished runs, counted as the new ones will be: how far do two equal random runs differ? SPREAD = the larger of 25% and that
  embed   every world the three searches bred, 48,000, drawn and embedded as in step 1 (beyond_random.py)
  count   candidates (below) of every search; Jev's junk answers about illumination's, which it never gave
  films   candidates without a film are grown again. Shown as a film only if all five saved moments come out the same, otherwise as those five moments
  pages   sheets.html (Test 1) and finds.html (Test 2), and what is behind them in key.json. Felix opens only the two pages

Test 1, better than random: 30 screens with three sheets (crowd, random, illumination), nine looping worlds each, places shuffled. Which has the most DIFFERENT worlds
  he'd keep, which the fewest? Crowd and random: published in the last 300 visits, drawn at random, each used once (if fewer than 270 were published, some come
  twice). Illumination: its final set without what Jev calls junk; it repeats across screens, so its place decides nothing.
  Pass: the crowd's sheet above random's on 21 or more of 30.
Test 2, outside the others: a CANDIDATE is a clean world that a search bred, published or not, and that is farther than the reach from every world the other two
  bred and from the starts, by SigLIP2 and by CLIP. The reach is step 1's (outside-s4/result.json, looks). Candidates within the reach of each other count once: the
  farthest one stands for them. 60 of the crowd's and of random's and 20 of illumination's are shown one by one, mixed, with 10 repeats: would he keep it?
  FINDS = candidates x the share he keeps. Pass, all three: he keeps at least 10 of the crowd's; its finds are at least 1.5 times random's; and they are still
  more than random's in 95% of redraws (whole families and his answers drawn again; two equal searches assumed to differ by SPREAD at least).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

import asal_illum as AI
import beyond_random as BR
import breed_pays as BP
import long_crowd as LC
import outside as OU
import taste_search as TS
from lenia import backend
from lenia.sim import Rule
from vocab_check import embedders, recolor

MODELS, SIDES = ("siglip2", "clip"), ("crowd", "random", "illum")
NAME = {"crowd": "the crowd", "random": "random picking", "illum": "illumination"}
SCREENS, SHEET, LATE, NEED1, CLOSE1 = 30, 9, 300, 21, 16
SHOW, REPEATS, ASK = {"crowd": 60, "random": 60, "illum": 20}, 10, 200           # ASK: how many of illumination's candidates Jev is asked about
KEEP, RATIO, SURE, SPREAD, DEEP = 10, 1.5, 0.95, 0.25, 4
PER, SAME, REDRAWS = 5, 3.0, 20000                                              # iterations of illumination in one part; film check: mean difference of 255


# ---------- embed ----------

def pictures(frames: np.ndarray) -> np.ndarray:
    """As beyond_random.drawn: (worlds, palettes, moments, 224, 224, 3)."""
    t = np.stack([[AI.final_img(m.astype(np.float32)) for m in x] for x in frames])
    return np.stack([recolor(t, p) for p in BR.PALETTES], 1)


def looks_of(E: dict, frames: np.ndarray) -> dict:
    return {f"{m}_{v}": z.astype(np.float16) for m, Z in BR.embed(E, pictures(frames)).items() for v, z in BR.describe(Z).items()}


def sources(long: Path, illum: Path) -> dict:
    """{part: [files]}; the whole of both runs has to be there."""
    R = LC.Run(long)
    if len(R.steps) != R.rounds * (R.a["gens"] + 1):
        sys.exit(f"{long} is not finished ({len(R.steps)} steps): run section 18's second cell again, it goes on")
    LC.files_ok(R)
    LC.check(R)
    st = json.loads((illum / "state.json").read_text())
    if st["sims"] < st["args"]["budget"]:
        sys.exit(f"{illum} is not finished ({st['sims']:,} of {st['args']['budget']:,}): run section 18's last cell again, it goes on")
    S = json.loads((long / "starts.json").read_text())["worlds"]
    if st.get("starts") != [w["rule"] for w in S]:
        sys.exit("the crowd and illumination don't start from the same worlds")
    n = [len([w for w in R.world.values() if w.get("arm") == k]) for k in LC.ARMS] + [st["sims"] - len(S)]
    if len(set(n)) != 1:
        sys.exit(f"the three searches bred different numbers of worlds: {n}")
    out = {"starts": [long / "frames" / "starts.npz"]}
    out.update({LC.name(s["round"], s["gen"]): [long / "frames" / f"{LC.name(s['round'], s['gen'])}.npz"] for s in R.steps if s["worlds"]})
    its = [illum / "moments" / f"i{h['it']:04d}.npz" for h in st["history"] if h["it"] > 0]
    gone = [f.name for f in its if not f.exists() or f.stat().st_size < 10000]
    if gone:
        sys.exit(f"STOPPED: {len(gone)} of illumination's files are missing or empty ({', '.join(gone[:5])}). Show this to Claude.")
    last_set(illum)
    out.update({f"illum{k // PER:03d}": its[k:k + PER] for k in range(0, len(its), PER)})
    return out


def embed(out: Path, src: dict, E: dict) -> None:
    (out / "parts").mkdir(exist_ok=True)
    todo, t0 = [p for p in src if not (out / "parts" / f"{p}.npz").exists()], time.time()
    print(f"embedding: {len(todo)} of {len(src)} parts to do", file=sys.stderr, flush=True)
    for n, p in enumerate(todo, 1):
        D = [np.load(f) for f in src[p]]
        ids, tex = np.concatenate([d["ids"] for d in D]), np.concatenate([d["texture"] if "texture" in d.files else np.zeros(len(d["ids"])) for d in D])
        AI.save_npz(out / "parts" / f"{p}.npz", ids=ids, texture=tex, **looks_of(E, np.concatenate([d["frames"] for d in D])))
        if n % 5 == 0 or n in (1, len(todo)):
            s = (time.time() - t0) / n
            print(f"part {n} of {len(todo)}: {time.time() - t0:.0f} s, about {s * (len(todo) - n) / 60:.0f} minutes left", file=sys.stderr, flush=True)


def models_same(E: dict, beyond: Path) -> float:
    """The first file of the old random run, embedded again, against what was saved on 12-28 -> lowest similarity."""
    s = np.load(beyond / "set_none.npz")
    f = next(str(x) for x, n in zip(s["where"], s["session"]) if n >= 0)
    d = np.load(Path(json.loads((beyond / "runs.json").read_text())["none"]["path"]) / "frames" / f"{f}.npz")
    at = np.nonzero(s["where"] == f)[0][:16]
    ix = [[str(i) for i in d["ids"]].index(str(s["ids"][k])) for k in at]
    new = BR.embed(E, pictures(d["frames"][ix]))
    low = min(float((BR.describe(new[m])["looks"] * BR.describe(s[m][at].astype(np.float32))["looks"]).sum(1).min()) for m in MODELS)
    if low < 0.999:
        sys.exit(f"STOPPED: the picture models give other answers than in step 1 (lowest similarity {low:.4f}), so its reach doesn't fit. Show this to Claude.")
    return low


# ---------- the count ----------

def candidates(X: dict, known: dict, reach: dict, ok: np.ndarray) -> tuple:
    """X, known: {model: (worlds, dims)}. -> (first worlds, farthest first, of the groups of alike worlds outside; which worlds are outside at all). Only ok ones."""
    d = {m: OU.nearest(X[m], known[m]) for m in MODELS}
    out = ok & (d["siglip2"] > reach["siglip2"]) & (d["clip"] > reach["clip"])
    O = OU.Outside(X["siglip2"], np.zeros(len(ok), int), np.where(out, d["siglip2"], 0.0), reach["siglip2"], 1)
    return O.kinds(np.ones(len(ok), bool)), out


def old_runs(old: Path) -> dict:
    """Step 1's runs, counted the new way (no junk rule: it didn't exist)."""
    D = OU.Data(old)
    reach = json.loads((old / "result.json").read_text())["views"]["looks"]["reach"]
    far = lambda k, o: len(candidates({m: D.view[k][m]["looks"] for m in MODELS}, {m: D.known("looks", o, "illum", m=m) for m in MODELS}, reach, np.ones(len(D.ids[k]), bool))[0])      # noqa: E731
    a, b = far("none", "none2"), far("none2", "none")
    return {"reach": reach, "random 1": a, "random 2": b, "crowd (random 1 known)": far("crowd", "none"), "crowd (random 2 known)": far("crowd", "none2"),
            "spread": max(SPREAD, abs(float(np.log(max(a, .5) / max(b, .5)))))}


class Scored:
    """All worlds with their embeddings and what the runs know about them."""

    def __init__(self, out: Path):
        self.out, self.info = out, json.loads((out / "info.json").read_text())
        self.R, self.illum = LC.Run(Path(self.info["long"])), Path(self.info["illum"])
        st, P = json.loads((self.illum / "state.json").read_text()), {}
        for f in sorted((out / "parts").glob("*.npz")):
            k = "starts" if f.stem == "starts" else "illum" if f.stem.startswith("illum") else "long"
            d = np.load(f)
            P.setdefault(k, []).append({x: d[x] for x in ("ids", "texture", *(f"{m}_looks" for m in MODELS))})
        P = {k: {x: np.concatenate([p[x] for p in v]) for x in v[0]} for k, v in P.items()}
        W, ids = self.R.world, [str(i) for i in P["long"]["ids"]]
        arm, noise = np.array([W[i]["arm"] for i in ids]), np.array([W[i]["noise"] for i in ids])
        look = lambda p, q: {m: p[f"{m}_looks"][q].astype(np.float32) for m in MODELS}      # noqa: E731
        self.ids, self.X = {}, {}
        for k in LC.ARMS:
            q = (arm == k) & ~noise
            self.ids[k], self.X[k] = [i for i, y in zip(ids, q) if y], look(P["long"], q)
        q = ~(P["illum"]["texture"] > st["settings"]["max_texture"]) if st["settings"]["max_texture"] > 0 else np.ones(len(P["illum"]["ids"]), bool)
        self.ids["illum"], self.X["illum"] = [str(i) for i in P["illum"]["ids"][q]], look(P["illum"], q)
        self.X["starts"] = look(P["starts"], slice(None))
        self.root = {**{i: W[i]["root"] for k in LC.ARMS for i in self.ids[k]}}

    def known_to(self, k: str) -> dict:
        return {m: np.concatenate([self.X["starts"][m], *[self.X[o][m] for o in SIDES if o != k]]) for m in MODELS}

    def depth(self, i: str) -> int:
        w = self.R.world[i]
        return self.R.world[self.R.visit[w["arm"], w["visit"]]["path"][0]]["depth"] + 1

    def moments(self, i: str, k: str) -> np.ndarray:
        if k != "illum":
            return self.R.moments(i).copy()                                 # a view would keep the whole file in memory
        d = np.load(self.illum / "moments" / f"i{'0000' if i[0] == 's' else i[1:5]}.npz")
        return d["frames"][[str(x) for x in d["ids"]].index(i)].copy()

    def rule(self, i: str, k: str) -> Rule:
        if k != "illum":
            return Rule.from_dict(self.R.world[i]["rule"])
        d = np.load(self.illum / "moments" / f"i{'0000' if i[0] == 's' else i[1:5]}.npz")
        return Rule.from_dict(json.loads(str(d["rule"][[str(x) for x in d["ids"]].index(i)])))


def count(S: Scored, judge) -> dict:
    old, rng, res = json.loads((S.out / "old.json").read_text()), np.random.default_rng([1231, 1]), {"sides": {}}
    for k in SIDES:
        ok = np.array([S.R.clean(i) for i in S.ids[k]]) if k != "illum" else np.ones(len(S.ids[k]), bool)
        first, out = candidates(S.X[k], S.known_to(k), old["reach"], ok)
        x = {"worlds": len(ok), "clean": int(ok.sum()), "outside": int(out.sum()), "candidates": [S.ids[k][i] for i in first]}
        if k == "illum":                                                    # its candidates may be junk: ask about some, and take that share off
            some = [x["candidates"][i] for i in sorted(rng.permutation(len(first))[:ASK])]
            good = clean_of(S, judge, some, "illumination's candidates")
            x.update(asked=len(some), all=len(first), candidates=[i for i in some if i in good], estimate=len(first) * len(good) / max(len(some), 1))
        res["sides"][k] = x
        print(f"counted: {NAME[k]} (the numbers are in count.json, not here: they are half of Test 2)", file=sys.stderr, flush=True)
    last = AI.load_set(S.illum, last_set(S.illum))["ids"]
    good = clean_of(S, judge, last, "illumination's final set")
    res["final"] = [i for i in last if i in good]
    res["final_size"], res["spent"] = len(last), judge.cache.total_cost()
    return res


def last_set(illum: Path) -> str:
    """The name of its final set, which has to be there (not an earlier one)."""
    want = str(json.loads((illum / "state.json").read_text())["args"]["budget"])
    if want not in AI.snap_names(illum):
        sys.exit(f"STOPPED: {illum}/snapshots/pop_{want}.npz, illumination's final set, is missing. Show this to Claude.")
    return want


def clean_of(S: Scored, judge, ids: list, desc: str) -> set:
    F = {i: S.moments(i, "illum") for i in ids}
    p = BP.ask(judge, {i: (BP.draw(f, TS.crop_of(f)), LC.JUNK) for i, f in F.items()}, desc)
    return {i for i in ids if i in p and BP.junk_of(p[i]) <= BP.CLEAN}


# ---------- films and pages ----------

def same_film(film: np.ndarray, moments: np.ndarray) -> bool:
    im = lambda f: np.stack([AI.final_img(m.astype(np.float32)) for m in f]).astype(int)      # noqa: E731
    return bool(np.abs(im(film[TS.MOMENTS]) - im(moments)).mean((1, 2, 3)).max() <= SAME)


def films(S: Scored, want: list) -> dict:
    """{(side, id): (frames, crop, is it a film)}. Published worlds have one; the others are grown again."""
    out, grow = {}, []
    for k, i in want:
        f = S.R.out / "films" / f"{i}.npz"
        if k != "illum" and f.exists():
            film = np.load(f)["film"]
            out[k, i] = film, S.R.world[i]["crop"], True
        else:
            grow.append((k, i))
    print(f"{len(out)} films are there, growing {len(grow)}", file=sys.stderr, flush=True)
    for (k, i), (film, _) in zip(grow, TS.grow([S.rule(i, k) for k, i in grow], S.R.ea) if grow else []):
        m = S.moments(i, k)
        good = same_film(film, m)
        out[k, i] = (film if good else m), TS.crop_of(film if good else m), good
    return out


def shown(S: Scored, C: dict) -> dict:
    """What goes on the two pages: {"sheets": [{place: side}, {side: [ids]}], "finds": [[side, id], ...]}. Decided by fixed seeds, before any film is made."""
    rng = np.random.default_rng([1231, 2])
    visits = S.R.a["visits"]
    late = {k: [S.R.visit[k, n]["published"] for n in range(max(0, visits - LATE), visits) if S.R.visit[k, n]["published"]] for k in LC.ARMS}

    def nines(pool: list) -> list:                                          # one shuffle after another, never the same world twice on a sheet
        if len(pool) < SHEET:
            sys.exit(f"only {len(pool)} worlds for the sheets of one side")
        left, out = [], []
        while len(out) < SCREENS:
            if len(left) < SHEET:
                more = [pool[i] for i in rng.permutation(len(pool))]
                left += [i for i in more if i not in left] + [i for i in more if i in left]
            out.append(left[:SHEET])
            left = left[SHEET:]
        return out
    sheets = {"crowd": nines(late["crowd"]), "random": nines(late["random"]), "illum": nines(C["final"])}
    orders = [[SIDES[i] for i in p] for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))] * -(-SCREENS // 6)
    order = [orders[i] for i in rng.permutation(len(orders))[:SCREENS]]
    finds = [[k, i] for k in SIDES for i in [C["sides"][k]["candidates"][j] for j in rng.permutation(len(C["sides"][k]["candidates"]))[:SHOW[k]]]]
    finds = [finds[i] for i in rng.permutation(len(finds))]
    early = finds[:len(finds) // 2]
    finds += [early[i] for i in rng.permutation(len(early))[:REPEATS]]
    return {"sheets": [{"order": o, "worlds": {k: sheets[k][n] for k in SIDES}} for n, o in enumerate(order)], "finds": finds, "repeats": min(REPEATS, len(early)),
            "late": {k: len(v) for k, v in late.items()}}


def pages(S: Scored, C: dict) -> None:
    key = shown(S, C)
    want = list(dict.fromkeys([(k, i) for s in key["sheets"] for k in SIDES for i in s["worlds"][k]] + [(k, i) for k, i in key["finds"]]))
    F = films(S, want)
    key["as_film"] = {i: F[k, i][2] for k, i in want}
    rng = np.random.default_rng([1231, 3])
    num = {w: int(n) for w, n in zip(want, rng.permutation(len(want)))}      # numbers that don't give the side away

    def loops(ws, px: int) -> str:
        return json.dumps({n: loop(F[w][0], F[w][1], px) for n, w in sorted((num[w], w) for w in set(ws))})
    sh = [(k, i) for s in key["sheets"] for k in SIDES for i in s["worlds"][k]]
    write = lambda name, text: ((S.out / f"{name}.tmp").write_text(text), (S.out / f"{name}.tmp").replace(S.out / name))      # noqa: E731
    write("sheets.html", SHEETS.replace("/*SCREENS*/", json.dumps([[[num[k, i] for i in s["worlds"][k]] for k in s["order"]] for s in key["sheets"]]))
                                       .replace("/*STORE*/", json.dumps(f"long-sheets-{S.out.name}")).replace("/*LOOPS*/", loops(sh, 126)))
    fi = [(k, i) for k, i in key["finds"]]
    write("finds.html", FINDS.replace("/*DECK*/", json.dumps([num[w] for w in fi])).replace("/*STORE*/", json.dumps(f"long-finds-{S.out.name}"))
                                      .replace("/*LOOPS*/", loops(fi, 300)))
    BP.dump(S.out / "key.json", key)                                         # last: only once it exists do the pages count as made
    for f in ("sheets.html", "finds.html"):
        print(f"{f}: {(S.out / f).stat().st_size / 1e6:.0f} MB", file=sys.stderr)
    n = sum(not v for (k, i), v in ((w, F[w][2]) for w in fi))
    print(f"{n} of {len(set(fi))} single worlds came out differently when grown again and are shown as their five saved moments.", file=sys.stderr)


def loop(film: np.ndarray, crop: list, px: int) -> str:
    """taste_search.loop; five moments are held longer, so both take about as long."""
    import base64
    import io
    from PIL import Image
    import taste_read as TR
    fr = [Image.fromarray(TR.tile(f, crop, px)) for f in film]
    b = io.BytesIO()
    fr[0].save(b, "WEBP", save_all=True, append_images=fr[1:], duration=[140 if len(fr) > 5 else 700] * (len(fr) - 1) + [900], loop=0, quality=50, method=4)
    return base64.b64encode(b.getvalue()).decode()


def score(a) -> None:
    out, long, illum, old = Path(a.out), Path(a.long), Path(a.illum), Path(a.old)
    out.mkdir(parents=True, exist_ok=True)
    info = {"long": str(long), "illum": str(illum), "old": str(old), "fm": a.fm}
    f = out / "info.json"
    if f.exists() and json.loads(f.read_text()) != info:
        sys.exit(f"{out} was started with other runs. Use a new --out")
    src = sources(long, illum)
    BP.dump(f, info)
    if (out / "key.json").exists():
        sys.exit("The pages are made already (Felix's answers refer to them). Next: he rates.")
    judge = TS.make_judge(LC.Run(long).a["judge"], out / "ask_cache.sqlite", a.max_usd, a.config)
    if judge.name != "fake" and not judge._key_value():
        sys.exit("TYPESAFE_API_KEY is not set: stopping before anything is computed")
    if not (out / "count.json").exists():
        E = {k: BR.Quick(e, k) for k, e in embedders(a.fm, a.device).items()}
        beyond = Path(json.loads((old / "info.json").read_text())["beyond"])
        print(f"the picture models answer as in step 1 (lowest similarity {models_same(E, beyond):.5f})", file=sys.stderr, flush=True)
        if not (out / "old.json").exists():
            BP.dump(out / "old.json", old_runs(old))
        print("step 1's runs, counted the new way: " + json.dumps(json.loads((out / "old.json").read_text())), file=sys.stderr, flush=True)
        embed(out, src, E)
        del E
        BP.dump(out / "count.json", LC.patient(lambda: count(Scored(out), judge)))
    S = Scored(out)
    backend.configure(a.backend)
    if a.sim_batch:
        S.R.ea.sim_batch = a.sim_batch
    pages(S, json.loads((out / "count.json").read_text()))
    print(f"Done. Judge ${judge.cache.total_cost():.3f}. Download {out / 'sheets.html'} and {out / 'finds.html'} from Drive and open them in a browser, sheets first. "
          "Please don't open key.json, count.json or the `look` folder of the run before both are done.")


# ---------- verdict ----------

def luck(k: int, n: int) -> float:
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def test1(key: dict, line: str) -> dict:
    m = re.fullmatch(r"\s*Long sheets:((?:\s+\d+[ABC][ABC])+)\s*", line)
    got = {int(x[:-2]): x[-2:] for x in m[1].split()} if m else {}
    if sorted(got) != list(range(1, SCREENS + 1)) or any(x[0] == x[1] for x in got.values()):
        sys.exit(f"expected the first page's line with {SCREENS} answers (Long sheets: 1AB 2CA ...), found {len(got)}: paste it whole. Nothing is shown before that.")
    rank = []                                                                # per screen {side: 0 most .. 2 fewest}
    for n, s in enumerate(key["sheets"], 1):
        most, fewest = (s["order"]["ABC".index(c)] for c in got[n])
        rank.append({k: 0 if k == most else 2 if k == fewest else 1 for k in SIDES})
    above = lambda x, y: sum(r[x] < r[y] for r in rank)                      # noqa: E731
    n = above("crowd", "random")
    return {"crowd_over_random": n, "crowd_over_illum": above("crowd", "illum"), "random_over_illum": above("random", "illum"), "most": {k: sum(r[k] == 0 for r in rank) for k in SIDES},
            "places": {c: sum(x[0] == c for x in got.values()) for c in "ABC"}, "says": "pass" if n >= NEED1 else "close" if n >= CLOSE1 else "miss"}


def redraws(C: dict, kept: dict, n: dict, roots: dict, spread: float, all_roots: list, draws: int = REDRAWS) -> float:
    """How often the crowd still has more finds than random when whole families and Felix's answers are drawn again."""
    rng, logs = np.random.default_rng([1231, 4]), {}
    for k in LC.ARMS:
        per = np.array([sum(roots[i] == r for i in C["sides"][k]["candidates"]) for r in all_roots])
        logs[k] = np.log(np.maximum(per[rng.integers(len(per), size=(draws, len(per)))].sum(1), .5))
    gap = logs["crowd"] - logs["random"]
    gap = gap + rng.normal(0, max(0.0, spread ** 2 - gap.var()) ** .5, draws)
    share = {k: rng.beta(kept[k] + .5, n[k] - kept[k] + .5, draws) for k in LC.ARMS}
    return float(np.mean(gap + np.log(share["crowd"]) - np.log(share["random"]) > 0))


def test2(S: Scored, C: dict, key: dict, line: str, spread: float) -> dict:
    deck, m = key["finds"], re.fullmatch(r"\s*Finds:((?:\s+\d+[yn])+)\s*", line)
    got = {int(x[:-1]): x[-1] == "y" for x in m[1].split()} if m else {}
    if sorted(got) != list(range(1, len(deck) + 1)):
        sys.exit(f"expected the second page's line with {len(deck)} answers (Finds: 1y 2n ...), found {len(got)}: paste it whole. Nothing is shown before that.")
    firsts = deck[:len(deck) - key["repeats"]]
    said = {i: got[n] for n, (_, i) in enumerate(firsts, 1)}
    again = [said[i] == got[len(firsts) + 1 + n] for n, (_, i) in enumerate(deck[len(firsts):])]
    n, kept = {k: sum(s == k for s, _ in firsts) for k in SIDES}, {k: sum(said[i] for s, i in firsts if s == k) for k in SIDES}
    size = {k: C["sides"][k].get("estimate", len(C["sides"][k]["candidates"])) for k in SIDES}
    finds = {k: size[k] * kept[k] / max(n[k], 1) for k in SIDES}
    p = redraws(C, kept, n, S.root, spread, [w for w in S.R.shelf["crowd"][:S.R.a["starts"]]]) if n["crowd"] and n["random"] else float(n["crowd"] > 0)
    marks = [kept["crowd"] >= KEEP, finds["crowd"] >= RATIO * finds["random"], p >= SURE]
    deep = {y: [S.depth(i) for s, i in firsts if s == "crowd" and said[i] == y] for y in (True, False)}
    return {"shown": n, "kept": kept, "candidates": size, "finds": finds, "redraws": p, "marks": marks, "same_again": [sum(again), len(again)],
            "depth_kept": float(np.mean(deep[True])) if deep[True] else None, "depth_not": float(np.mean(deep[False])) if deep[False] else None, "says": "pass" if all(marks) else "miss"}


MEANS = {("pass", "pass"): "What we want. Repeat from two other sets of starts, with a second person judging. Only then a claim.",
         ("pass", "miss"): "The crowd picks better worlds, but not clearly more new ones. Look at the finds it has, then talk. A smaller claim.",
         ("miss", "pass"): "It has odd worlds worth keeping, but its worlds as a whole aren't better. Look at the finds together, then decide.",
         ("miss", "miss"): "Don't repeat this crowd in this kind of world. Find out why (\"If it fails\" in the design)."}


def verdict(a) -> None:
    out = Path(a.out)
    f = out / "answers.json"
    if a.sheets or a.finds:
        if not (a.sheets and a.finds):
            sys.exit("give both lines, --sheets and --finds: nothing is shown before both pages are done")
        BP.dump(f, {"sheets": a.sheets, "finds": a.finds})
    if not f.exists():
        sys.exit("give Felix's two lines first (--sheets, --finds)")
    ans, key, C, old = (json.loads((out / x).read_text()) for x in ("answers.json", "key.json", "count.json", "old.json"))
    S = Scored(out)
    A = test1(key, ans["sheets"])
    B = test2(S, C, key, ans["finds"], old["spread"])
    N = LC.numbers(S.R)
    deep = N["crowd"]["depth_late"]
    text = "Too close to call. Talk first; a repeat costs a full run and would need 39 of all 60." + (" Test 2 passed: look at the finds together." if B["says"] == "pass" else "") if A["says"] == "close" else MEANS[A["says"], B["says"]]
    y = lambda q: "yes" if q else "**no**"      # noqa: E731
    L = ["# The longer crowd: verdict", "", f"**Test 1: {A['says'].replace('close', 'too close to call')}. Test 2: {B['says']}.** {text}", ""]
    if deep < DEEP:
        L += [f"The crowd's later worlds are only {deep:.1f} visits deep ({DEEP} hoped for), so this says nothing about passing worlds along. The offers get fixed before any repeat.", ""]
    L += ["## Test 1: better than random picking? (Felix, blind, 30 screens)", "",
          f"- The crowd's sheet above random's on **{A['crowd_over_random']} of {SCREENS}** ({NEED1} needed). Two equal searches reach that or more in {luck(A['crowd_over_random'], SCREENS):.0%} of cases if screens were independent; related worlds make it more.",
          f"- Deciding nothing: the crowd above illumination {A['crowd_over_illum']}, random above illumination {A['random_over_illum']}. Most: " + ", ".join(f"{NAME[k]} {v}" for k, v in A["most"].items())
          + ". Places chosen as most: " + ", ".join(f"{k} {v}" for k, v in A["places"].items()) + ".", "",
          "## Test 2: worlds outside what the other two found? (Felix, blind, one by one)", "",
          "| | outside, all alike ones counted once | shown | kept | finds |", "|---|---|---|---|---|",
          *[f"| {NAME[k]} | {B['candidates'][k]:.0f} | {B['shown'][k]} | {B['kept'][k]} | {B['finds'][k]:.0f} |" for k in SIDES], "",
          f"- At least {KEEP} of the crowd's kept: {y(B['marks'][0])}. At least {RATIO} times random's finds: {y(B['marks'][1])}. Still more than random's in {SURE:.0%} of redraws: {y(B['marks'][2])} ({B['redraws']:.0%}).",
          f"- Two equal searches are taken to differ by {old['spread']:.0%} at least (step 1's two random runs: {old['random 1']} and {old['random 2']}).",
          f"- Felix gave the same answer to {B['same_again'][0]} of {B['same_again'][1]} repeats.",
          "- The crowd's finds are " + (f"{B['depth_kept']:.1f} visits deep, the ones he didn't keep {B['depth_not']:.1f}" if B["depth_kept"] and B["depth_not"] else "not comparable in depth") + " (a hint about passing on, no test).", "",
          "## How the run went", "", "| | published | children clean | families | biggest family | visits deep, later half |", "|---|---|---|---|---|---|",
          *[f"| {k} | {v['published']} | {v['clean']:.0%} | {v['families']} | {v['biggest']:.0%} | {v['depth_late']:.2f} |" for k, v in N.items()], "",
          "One run per search and one person judging: a pass is a reason to repeat, not a finding. Before rating, Felix had seen that the crowd's worlds come from fewer families (39 against 50), "
          "so sheets with more look-alikes could have hinted at it."]
    (out / "verdict.md").write_text("\n".join(L) + "\n")
    BP.dump(out / "verdict.json", {"test1": A, "test2": B, "run": N, "spread": old["spread"]})
    print("\n".join(L))


CSS = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:17px/1.45 system-ui,sans-serif;max-width:1280px;margin:0 auto;padding:14px;background:#fff;color:#111}h1{font-size:17px;font-weight:600;margin:0}
.p{display:flex;gap:22px;margin:10px 0}.s{flex:1;padding:6px;border:3px solid transparent;border-radius:10px}.g{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}.s b{display:block;text-align:center;margin-bottom:4px}
img{width:100%;aspect-ratio:1;display:block;background:#000;border-radius:4px}button{font:inherit;padding:9px 20px;margin:4px 8px 4px 0;border:2px solid #bbb;border-radius:8px;background:#fff;color:#111;cursor:pointer}
button.on{border-color:#1560bd;background:#e8f1fc}button:disabled{opacity:.35;cursor:default}.q{padding:4px 10px;border-left:4px solid transparent}.q.now{border-color:#1560bd}#o{width:100%;box-sizing:border-box;font:15px monospace}
@media(prefers-color-scheme:dark){body{background:#181818;color:#eee}button{background:#222;color:#eee;border-color:#555}button.on{background:#16304d}}</style>"""

SHEETS = CSS + """<title>Three sheets of worlds</title>
<h1 id="c"></h1><div>Nine worlds on each sheet. Count near-copies as one world. If it's close, go with your first feeling. A few worlds may run in five steps instead of smoothly; that means nothing.</div>
<div class="p" id="p"></div>
<div class="q" id="q0">Which sheet has the <b>most</b> different worlds you'd keep? <span></span></div>
<div class="q" id="q1">Which has the <b>fewest</b>? <span></span></div>
<div><button id="k">Back</button></div>
<div id="d" hidden><p>Done. Copy this and paste it in the chat, then do the second page:</p><textarea id="o" rows="4" readonly></textarea><button id="cp">Copy</button></div>
<script>
const D=/*SCREENS*/,W=/*LOOPS*/,S=/*STORE*/,$=i=>document.getElementById(i);let i=0,R=D.map(()=>["",""]);
try{const s=JSON.parse(localStorage.getItem(S)||"null");if(s&&s.length===D.length){R=s;i=R.findIndex(r=>!r[0]||!r[1]);if(i<0)i=D.length-1}}catch(e){}
const now=()=>!R[i][0]?0:!R[i][1]?1:-1;
for(const q of [0,1])for(const v of "ABC"){const b=document.createElement("button");b.textContent=v;b.dataset.v=v;b.onclick=()=>set(q,v);$("q"+q).querySelector("span").append(b)}
function marks(){for(const q of [0,1]){$("q"+q).classList.toggle("now",now()===q);for(const b of $("q"+q).querySelectorAll("button")){b.classList.toggle("on",R[i][q]===b.dataset.v);b.disabled=q===1&&(!R[i][0]||R[i][0]===b.dataset.v)}}
const f=R.every(r=>r[0]&&r[1]);$("d").hidden=!f;if(f)$("o").value="Long sheets: "+R.map((r,j)=>(j+1)+r[0]+r[1]).join(" ")}
function show(){$("c").textContent="Screen "+(i+1)+" of "+D.length;$("p").innerHTML=D[i].map((s,j)=>'<div class="s"><b>'+"ABC"[j]+'</b><div class="g">'+s.map((w,k)=>'<img alt="world '+(k+1)+'" src="data:image/webp;base64,'+W[w]+'">').join("")+"</div></div>").join("");marks()}
function set(q,v){if(q<0||q===1&&(!R[i][0]||R[i][0]===v))return;R[i][q]=v;if(q===0)R[i][1]="";try{localStorage.setItem(S,JSON.stringify(R))}catch(e){}if(R[i][0]&&R[i][1]&&i<D.length-1){i++;show()}else marks()}
$("k").onclick=()=>{if(i){i--;R[i]=["",""];show()}};$("cp").onclick=()=>{$("o").select();document.execCommand("copy")};
addEventListener("keydown",e=>{if(e.repeat)return;const v={1:"A",2:"B",3:"C",a:"A",b:"B",c:"C"}[e.key.toLowerCase()];if(v&&!e.metaKey&&!e.ctrlKey)set(now(),v)});show();
</script>"""

FINDS = CSS + """<title>One world at a time</title>
<div style="max-width:560px;margin:0 auto"><h1 id="c"></h1><div>Would you keep this world? If it's close, go with your first feeling. A few run in five steps instead of smoothly; that means nothing.</div>
<div class="p"><img id="w" alt="one world"></div><div><button id="y">Keep (1)</button><button id="n">Don't keep (2)</button><button id="k">Back</button></div>
<div id="d" hidden><p>Done. Copy this and paste it in the chat:</p><textarea id="o" rows="6" readonly></textarea><button id="cp">Copy</button></div></div>
<script>
const D=/*DECK*/,W=/*LOOPS*/,S=/*STORE*/,$=i=>document.getElementById(i);let i=0,R=D.map(()=>"");
try{const s=JSON.parse(localStorage.getItem(S)||"null");if(s&&s.length===D.length){R=s;i=R.findIndex(r=>!r);if(i<0)i=D.length-1}}catch(e){}
function show(){$("c").textContent="World "+(i+1)+" of "+D.length;$("w").src="data:image/webp;base64,"+W[D[i]];marks()}
function marks(){$("y").classList.toggle("on",R[i]==="y");$("n").classList.toggle("on",R[i]==="n");const f=R.every(r=>r);$("d").hidden=!f;if(f)$("o").value="Finds: "+R.map((r,j)=>(j+1)+r).join(" ")}
function set(v){R[i]=v;try{localStorage.setItem(S,JSON.stringify(R))}catch(e){}if(i<D.length-1){i++;show()}else marks()}
$("y").onclick=()=>set("y");$("n").onclick=()=>set("n");$("k").onclick=()=>{if(i){i--;show()}};$("cp").onclick=()=>{$("o").select();document.execCommand("copy")};
addEventListener("keydown",e=>{if(e.repeat||e.metaKey||e.ctrlKey)return;if(e.key==="1")set("y");if(e.key==="2")set("n")});show();
</script>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for x in ("--out", "--long", "--illum", "--old"):
        s.add_argument(x, required=True)
    s.add_argument("--fm", default="real", help="fake: made-up picture models (tests)")
    s.add_argument("--device", default=None)
    s.add_argument("--backend", default="numpy")
    s.add_argument("--sim-batch", type=int, default=None)
    s.add_argument("--max-usd", type=float, default=0.25)
    s.add_argument("--config", default=None)
    v = sub.add_parser("verdict")
    v.add_argument("--out", required=True)
    v.add_argument("--sheets", default="")
    v.add_argument("--finds", default="")
    a = ap.parse_args()
    {"score": score, "verdict": verdict}[a.cmd](a)


if __name__ == "__main__":
    main()
