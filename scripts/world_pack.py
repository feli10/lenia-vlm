"""World files for the viewer (ours, 2027-01-01; project doc "World viewer - design"): what a search kept and how every kept world came about, in one format for
every experiment, so that the page (web/worlds) never has to change for a new one.

  python scripts/world_pack.py long --long RUNS/long-s1 --illum RUNS/long-illum-s1 --score RUNS/long-score-s1 --work /content/viewer --zip RUNS/viewer.zip     # Colab, no GPU
  python3 scripts/world_viewer.py ...                                                                                                                          # then look at it
  Test: tests/test_world_pack.py (small made-up runs).

It only reads finished (or paused) runs: nothing is grown, nothing is asked.

THE FORMAT. data/<experiment>/
  world.json  id, name, domain (which engine runs it), about, order (place among the tabs), columns, thumb (px), sheet (thumbs across, thumbs a file), pack (states a file),
              engine (what the engine needs: here size and the start every world grows from), step (the moment the pictures show), ask (the full question, if there was one), sorts [[key, name]]
              worlds: [{id, p (its parent's place in this list, or -1), g (place in groups, or -1), c (crop: centre y, centre x, side), n (a note), junk, and any sorting numbers}]
              kept: places of the worlds the search kept, in gallery order (similar worlds next to each other)
              groups: [{label, prompt, kin}]: steps that one agent made; kin: number of its file of brothers and sisters
  rules.json  the rule of every world, same order
  t<k>.webp   thumbnails.    s<k>.webp   saved states, lossless, <pack> next to each other: the engine starts a world from these
  k<n>.json/.webp  all children one agent bred: rows of {parent, ids, fit, junk, pick, rules} and their pictures
  looks.npz   what a picture model (SigLIP2) says about the kept worlds: for sorting and comparing; the page doesn't read it
data/compare-<name>.json  worlds of several experiments of one domain sorted together into kinds of look, and the most similar world in each other experiment.

STATES. A state is the last saved moment of a run, 8 bits a colour: exactly the picture the judge saw. Started from it, a world looks the same for the first hundred steps or so and then
goes its own way in the details, not in kind (checked on 9 worlds, 2027-01-01). Kept in full it would be about 12 times
larger (before packing) and would have to be grown again, which came out as another picture for 1 of the same 9 worlds."""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asal_illum as AI  # noqa: E402
import long_crowd as LC  # noqa: E402
import taste_read as TR  # noqa: E402
import taste_search as TS  # noqa: E402
import world_viewer as WV  # noqa: E402
from lenia import seeds  # noqa: E402
from lenia.prompts import TASTE_ASK, TASTES  # noqa: E402

THUMB, ACROSS, PER_SHEET, PACK, KID, COLUMNS, KINDS = 96, 20, 400, 8, 84, 12, 20


# ---------- similar next to similar ----------

def pcs(X: np.ndarray, n: int) -> np.ndarray:
    X = X.astype(np.float64) - X.mean(0)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    return (u * s)[:, :n]


def neat(X: np.ndarray, columns: int, seed: int = 0) -> np.ndarray:
    """An order that, laid out in rows of `columns`, puts similar rows of X next to each other (a self-sorting map: pairs of worlds change places whenever that brings
    both closer to what surrounds them, over a wide and then ever narrower neighbourhood)."""
    n = len(X)
    if n < 3:
        return np.arange(n)
    Y, rng = pcs(X, min(32, n)), np.random.default_rng(seed)
    order = np.argsort(-Y[:, 0], kind="stable")
    for r in range(0, n, columns):                                           # a first guess: the main difference down, the second across
        row = order[r:r + columns]
        order[r:r + columns] = row[np.argsort(Y[row, 1], kind="stable")]
    rows = -(-n // columns)
    full = np.zeros((rows * columns, 1))
    full[:n] = 1

    def blur(a, width):
        for ax, m in ((0, rows), (1, columns)):
            d = np.arange(m)[:, None] - np.arange(m)[None]
            k = np.exp(-d ** 2 / (2 * width ** 2))
            a = np.moveaxis(np.tensordot(k, a, (1, ax)), 0, ax)
        return a
    for width in np.geomspace(max(rows, columns) / 4, 0.5, 60):
        g = np.zeros((rows * columns, Y.shape[1]))
        for _ in range(12):
            g[:n] = Y[order]
            near = (blur(g.reshape(rows, columns, -1), width) / blur(full.reshape(rows, columns, 1), width)).reshape(rows * columns, -1)[:n]
            p = rng.permutation(n)
            a, b = p[:n // 2], p[n // 2:n // 2 * 2]
            d = lambda i, j: ((Y[order[i]] - near[j]) ** 2).sum(1)           # noqa: B023, E731
            q = d(a, b) + d(b, a) < d(a, a) + d(b, b)
            order[a[q]], order[b[q]] = order[b[q]], order[a[q]]
    return order


def kinds_of(X: np.ndarray, fit: np.ndarray, k: int, seed: int = 0, tries: int = 20) -> np.ndarray:
    """k kinds of look: k-means, made on the rows `fit` only, best of `tries`. -> distance of every row to every kind."""
    Y = pcs(X, min(50, len(X)))
    F, best = Y[fit], None
    far = lambda A, C: ((A[:, None] - C[None]) ** 2).sum(2)                  # noqa: E731
    for t in range(tries):
        rng = np.random.default_rng([seed, t])
        C = F[rng.integers(len(F))][None]
        while len(C) < k:
            p = far(F, C).min(1)
            C = np.concatenate([C, F[rng.choice(len(F), p=p / p.sum())][None]])
        for _ in range(100):
            at = far(F, C).argmin(1)
            new = np.stack([F[at == j].mean(0) if (at == j).any() else C[j] for j in range(k)])
            if np.allclose(new, C):
                break
            C = new
        cost = far(F, C).min(1).sum()
        if best is None or cost < best[0]:
            best = cost, C
    C = best[1][neat(best[1], 1)]                                            # similar kinds under each other
    return np.sqrt(far(Y, C))


# ---------- one experiment ----------

class Pack:
    def __init__(self, data: Path, id: str, **head):
        self.dir, self.head = data / id, {"id": id, **head}
        self.dir.mkdir(parents=True, exist_ok=True)
        self.worlds, self.rules, self.at, self.groups, self.group_at, self.drawn = [], [], {}, [], {}, set()
        self.kin = {}

    def add(self, id: str, parent, rule: dict, crop, group=None, **more) -> int:
        """Parents first."""
        if id in self.at:
            return self.at[id]
        self.at[id] = len(self.worlds)
        self.worlds.append({"id": id, "p": self.at[parent] if parent else -1, "g": self.group_at[group] if group is not None else -1, "c": crop and [int(x) for x in crop], **more})
        self.rules.append(rule)
        return self.at[id]

    def group(self, key, label: str, prompt=None) -> None:
        if key not in self.group_at:
            self.group_at[key] = len(self.groups)
            self.groups.append({"label": label, "prompt": prompt, "kin": None})

    def draw(self, id: str, frames: np.ndarray) -> None:
        """The five saved moments of a world that is in the pack."""
        n = self.at[id]
        if n in self.drawn:
            return
        if not self.drawn:
            size = -(-len(self.worlds) // ACROSS) * THUMB
            self.t, self.s = np.zeros((size, ACROSS * THUMB, 3), np.uint8), np.zeros((len(self.worlds), *frames.shape[-2:], 3), np.uint8)
        w = self.worlds[n]
        w["c"] = w["c"] or TS.crop_of(frames)
        y, x = n // ACROSS * THUMB, n % ACROSS * THUMB
        self.t[y:y + THUMB, x:x + THUMB] = TR.tile(frames[-1], w["c"], THUMB)
        self.s[n] = np.moveaxis(frames[-1], 0, -1)
        self.drawn.add(n)

    def child(self, key, g: int, x: int, frames: np.ndarray, crop, gens: int, wide: int) -> None:
        im = self.kin.setdefault(key, np.zeros((gens * KID, wide * KID, 3), np.uint8))
        im[g * KID:(g + 1) * KID, x * KID:(x + 1) * KID] = TR.tile(frames[-1], crop, KID)

    def brood(self, key, rows: list) -> None:
        """Everything one agent bred is drawn: write its file."""
        n = self.groups[self.group_at[key]]["kin"] = self.group_at[key]
        Image.fromarray(self.kin.pop(key)).save(self.dir / f"k{n}.webp", quality=55, method=4)
        (self.dir / f"k{n}.json").write_text(WV.dumps({"px": KID, "rows": rows}))

    def finish(self, kept: list, looks: np.ndarray, cols: int = COLUMNS) -> None:
        gone = [w["id"] for n, w in enumerate(self.worlds) if n not in self.drawn]
        if gone or self.kin:
            sys.exit(f"STOPPED: {len(gone)} worlds have no picture ({gone[:5]}), {len(self.kin)} agents' children were not written. Show this to Claude.")
        per = PER_SHEET // ACROSS * THUMB
        for k in range(-(-len(self.worlds) // PER_SHEET)):
            Image.fromarray(self.t[k * per:(k + 1) * per]).save(self.dir / f"t{k}.webp", quality=72, method=4)
        for k in range(-(-len(self.worlds) // PACK)):
            Image.fromarray(np.concatenate(list(self.s[k * PACK:(k + 1) * PACK]), 1)).save(self.dir / f"s{k}.webp", lossless=True, quality=60, method=4)
        order = neat(looks, cols)
        AI.save_npz(self.dir / "looks.npz", ids=np.array([kept[i] for i in order]), siglip2=looks[order].astype(np.float16))
        (self.dir / "rules.json").write_text(WV.dumps(self.rules))
        (self.dir / "world.json").write_text(WV.dumps({**self.head, "columns": cols, "thumb": THUMB, "sheet": [ACROSS, PER_SHEET], "pack": PACK, "worlds": self.worlds, "kept": [self.at[kept[i]] for i in order],
                                                      "groups": self.groups}))
        print(f"{self.head['name']}: {len(kept)} kept worlds, {len(self.worlds)} with everything they came from", file=sys.stderr, flush=True)


def compare(data: Path, name: str, title: str, of: list, reach: float, k: int = KINDS, draws: int = 200) -> dict:
    """Worlds of several experiments sorted together into kinds of look (SigLIP2: none of our searches chose by it). Junk is left out. The kinds are made on equal numbers of each.
    near: for every world, the most similar one in each other experiment and how far it is; closer than `reach` we call a look-alike."""
    E = [json.loads((data / e / "world.json").read_text()) for e in of]
    if len({e["domain"] for e in E}) != 1:
        sys.exit("only experiments of one domain can be compared")
    X, side, place = [], [], []
    for s, e in enumerate(E):
        d, at = np.load(data / e["id"] / "looks.npz"), {w["id"]: n for n, w in enumerate(e["worlds"])}
        for i, x in zip(d["ids"], d["siglip2"].astype(np.float32)):
            if not e["worlds"][at[str(i)]].get("junk"):
                X.append(x)
                side.append(s)
                place.append(at[str(i)])
    X, side, rng = np.stack(X), np.array(side), np.random.default_rng([101, 1])
    n = int(np.bincount(side).min())
    k = min(k, max(2, n // 2))
    D = kinds_of(X, np.concatenate([rng.choice(np.nonzero(side == s)[0], n, replace=False) for s in range(len(E))]), k)
    kind = D.argmin(1)
    got = [[len(set(kind[rng.choice(np.nonzero(side == s)[0], n, replace=False)])) for _ in range(draws)] for s in range(len(E))]
    cells = [[[place[i] for i in sorted(np.nonzero((side == s) & (kind == j))[0], key=lambda i: D[i, j])] for s in range(len(E))] for j in range(k)]      # noqa: B023
    near = [{} for _ in E]
    for i in range(len(X)):
        d = np.sqrt(((X - X[i]) ** 2).sum(1))
        best = [None if s == side[i] else min(np.nonzero(side == s)[0], key=lambda j: d[j]) for s in range(len(E))]      # noqa: B023
        near[side[i]][place[i]] = [None if j is None else [place[j], round(float(d[j]), 3)] for j in best]
    out = {"id": name, "name": title, "of": of, "reach": reach, "near": near, "count": [int((side == s).sum()) for s in range(len(E))], "sample": n, "reached": [round(float(np.mean(g)), 1) for g in got], "kinds": cells}
    (data / f"compare-{name}.json").write_text(WV.dumps(out))
    print(f"compare {name}: {k} kinds; on equal samples of {n} worlds " + ", ".join(f"{e['name']} reaches {r}" for e, r in zip(E, out["reached"])), file=sys.stderr, flush=True)
    return out


# ---------- our long runs ----------

def looks_of(score: Path, where: dict) -> dict:
    """{world: part} -> {world: what SigLIP2 says about it}"""
    out, by = {}, {}
    for i, p in where.items():
        by.setdefault(p, []).append(i)
    for p, ids in sorted(by.items()):
        d = np.load(score / "parts" / f"{p}.npz")
        at, x = {str(i): n for n, i in enumerate(d["ids"])}, d["siglip2_looks"]
        out.update({i: x[at[i]] for i in ids})
    return out


def engine(data: Path, ea) -> dict:
    """What the page's engine needs to grow a world from the beginning: the start is a file of its own."""
    f = f"start-mace-{ea.size}-{ea.R}-{ea.start_seed}.bin"
    data.mkdir(parents=True, exist_ok=True)
    (data / f).write_bytes(seeds.smooth_noise(ea.R, (ea.size, ea.size), 3, seed=ea.start_seed, size_r=3.0).astype("<f4").tobytes())
    return {"size": ea.size, "start": f"data/{f}"}


def crowds(data: Path, long: Path, score: Path) -> None:
    R, t0 = LC.Run(long), time.time()
    eng, gens, wide = engine(data, R.ea), R.a["gens"], R.a["children"]
    about = {"crowd": "100 AI agents with different tastes. One after another they take a world, breed it for 4 generations and publish one. Every agent can build on what others published.",
             "random": "The same search with random choices instead of tastes: which world to take, which child to keep, which one to publish."}
    P = {}
    for o, k in enumerate(LC.ARMS):
        p = P[k] = Pack(data, f"long-{k}", name={"crowd": "Crowd", "random": "Random"}[k], domain="mace", about=about[k], order=10 + o, engine=eng, step=R.ea.warmup + R.ea.render,
                        sorts=[["yes", "Liked by most agents"]] if k == "crowd" else [], **({"ask": TASTE_ASK} if k == "crowd" else {}))

        def put(i, p=p, k=k):                                                # a world after everything it came from
            way = []
            while i and i not in p.at:
                way.append(i)
                i = R.world[i].get("parent")
            for i in reversed(way):
                w, n = R.world[i], R.world[i].get("visit")
                if n is not None:
                    t = R.visit[k, n]["taste"]
                    p.group(n, f"Agent {n + 1}" if k == "crowd" else f"Visit {n + 1}", TASTES[t] if t is not None else None)
                likes = [x for x in R.likes.get(i, {}).values() if x is not None] if k == "crowd" else []
                p.add(i, w.get("parent"), w["rule"], w["crop"], n, **({"yes": sum(x > .5 for x in likes)} if likes else {}))
        for i in R.shelf[k][R.a["starts"]:]:
            put(i)
    kids = {}
    for w in R.world.values():
        if "arm" in w:
            kids.setdefault((w["arm"], w["visit"], w["file"]), []).append(w["id"])
    for i, f in R.frames("starts").items():
        for p in P.values():
            if i in p.at:
                p.draw(i, f)
    made = {k: {n for n in P[k].group_at} for k in P}
    for r in sorted({n // R.a["at_once"] for k in made for n in made[k]}):
        rows = {}
        for g in range(1, gens + 1):
            file = LC.name(r, g)
            F = R.frames(file)
            for k, n in LC.visits_of(R, r):
                if n not in made[k]:                                         # nothing of this visit is part of a kept world's path
                    continue
                v, t, ids = R.visit[k, n], R.visit[k, n]["taste"], sorted(kids[k, n, file], key=lambda i: int(i.split("_")[1]))
                for x, i in enumerate(ids):
                    P[k].child(n, g - 1, x, F[i], R.world[i]["crop"], gens, wide)
                    if i in P[k].at:
                        P[k].draw(i, F[i])
                fit = [round(100 * R.world[i]["p"][f"t{t}"]) if t is not None and R.ok(i) else None for i in ids]
                rows.setdefault((k, n), []).append({"parent": R.world[ids[0]]["parent"], "ids": ids, "fit": fit if t is not None else None, "junk": [int(not R.clean(i)) for i in ids],
                                                    "pick": ids.index(v["path"][g]) if v["path"][g] in ids else -1, "rules": [R.world[i]["rule"] for i in ids]})
        for (k, n), x in rows.items():
            P[k].brood(n, x)
        R.frames.cache_clear()
        if r % 5 == 4:
            print(f"crowd and random: round {r + 1} of {R.rounds}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    for k, p in P.items():
        ids = R.shelf[k][R.a["starts"]:]
        X = looks_of(score, {i: R.world[i]["file"] for i in ids})
        p.finish(ids, np.stack([X[i] for i in ids]))


def illum(data: Path, run: Path, score: Path) -> None:
    st, M = json.loads((run / "state.json").read_text()), AI.read_members(run)
    ea, clean = argparse.Namespace(**st["settings"]), set(json.loads((score / "count.json").read_text())["final"])
    last = [str(i) for i in AI.load_set(run, str(st["args"]["budget"]))["ids"]]
    p = Pack(data, "long-illum", name="Illumination", domain="mace", order=12, engine=engine(data, ea), step=ea.warmup + ea.render, sorts=[],
             about="ASAL's illumination search from the same starting worlds. No judge: it keeps the 256 worlds whose pictures look least alike to a picture model (CLIP). Worlds that Jev calls junk are marked.")
    for i in last:
        way = []
        while i and i not in p.at:
            way.append(i)
            i = M[i]["parent"]
        for i in reversed(way):
            p.add(i, M[i]["parent"], M[i]["rule"], None, n="Starting world" if M[i]["it"] == 0 else f"Round {M[i]['it']} of {st['it'] - 1}")
    for i in last:
        p.worlds[p.at[i]]["junk"] = int(i not in clean)
    files, t0 = {}, time.time()
    for i in p.at:
        files.setdefault("i0000" if i[0] == "s" else i[:5], []).append(i)
    for n, (f, ids) in enumerate(sorted(files.items()), 1):
        d = np.load(run / "moments" / f"{f}.npz")
        at, F = {str(i): k for k, i in enumerate(d["ids"])}, d["frames"]
        for i in ids:
            if json.loads(str(d["rule"][at[i]])) != M[i]["rule"]:
                sys.exit(f"STOPPED: {i}'s picture belongs to another rule. Show this to Claude.")
            p.draw(i, F[at[i]])
        if n % 50 == 0:
            print(f"illumination: file {n} of {len(files)}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    X = looks_of(score, {i: f"illum{(M[i]['it'] - 1) // 5:03d}" for i in last if M[i]["it"] > 0})
    if len(X) < len(last):
        sys.exit("STOPPED: a starting world is still in illumination's final set; its looks are in another file. Show this to Claude.")
    p.finish(last, np.stack([X[i] for i in last]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("long", help="the longer crowd, its random twin and illumination, and the three compared")
    for x in ("--long", "--illum", "--score", "--work", "--zip"):
        a.add_argument(x, required=True, type=Path)
    a = ap.parse_args()
    data, t0 = a.work / "data", time.time()
    crowds(data, a.long, a.score)
    illum(data, a.illum, a.score)
    c = compare(data, "long", "Compare", ["long-crowd", "long-random", "long-illum"], json.loads((a.score / "old.json").read_text())["reach"]["siglip2"])
    WV.site(a.work)
    with zipfile.ZipFile(f"{a.zip}.tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(a.work))
    Path(f"{a.zip}.tmp").replace(a.zip)
    print(f"Done in {(time.time() - t0) / 60:.0f} minutes: {a.zip}, {a.zip.stat().st_size / 1e6:.0f} MB, {sum(len(x) for k in c['kinds'] for x in k)} worlds compared. Tell Claude it is there.")


if __name__ == "__main__":
    main()
