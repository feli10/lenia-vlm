"""Did a long_crowd.py run follow its rules? (12-30, ours.) Written apart from it and importing nothing from it: it reads the saved files and works out every
decision again from the project doc "Longer crowd - final design". Says whether each rule held, never which side is ahead. No calls.

  python scripts/long_audit.py RUNS/long-s1      # also halfway through a run. Exit code 1 if a rule was broken
"""
from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lenia.mace import texture                                                # noqa: E402 (a measure, not a rule)

PLAN = {"at_once": 10, "gens": 4, "children": 8, "newest": 20, "any": 20, "takes": 3, "family": 3, "scales": [3.0, 2.0, 1.26, 0.8], "rings": [1.0, 0.0, 0.0, 0.0], "clean": 0.18, "fades": 0.36}
KERNEL = ("m", "s", "r", "h")


def audit(run: Path) -> list:
    """-> [(rule, held, detail)]"""
    run = Path(run)
    st = json.loads((run / "state.json").read_text())
    a, sim, bad, out = st["args"], st["settings"], {}, []

    def fail(rule: str, what: str) -> None:
        bad.setdefault(rule, []).append(what)

    def say(rule: str, detail: str) -> None:
        b = bad.get(rule, [])
        out.append((rule, not b, detail if not b else f"{len(b)} broken, first: {b[0]}"))

    for k, v in PLAN.items():
        if a[k] != v:
            fail("plan", f"{k} is {a[k]}, should be {v}")
    if a["judge"] != "fake" and (len(a["tastes"]) != 100 or a["starts"] != 62 or a["visits"] != 500):
        fail("plan", f"{len(a['tastes'])} tastes, {a['starts']} starts, {a['visits']} visits")
    say("plan", "the settings of the design")
    S = json.loads((run / "starts.json").read_text())
    world = {w["id"]: dict(w, born=-1) for w in S["worlds"]}
    say_of = dict(S["tastes"])
    junk = lambda i: max(world[i]["p"]["speckle"], 0.36 * world[i]["p"]["fades"])            # noqa: E731
    shown = lambda i: not world[i]["noise"] and world[i]["p"] is not None                    # noqa: E731
    clean = lambda i: shown(i) and junk(i) <= 0.18                                           # noqa: E731
    names = {f"t{t}" for t in a["tastes"]}
    if len(world) != a["starts"] or len({json.dumps(w["rule"], sort_keys=True) for w in S["worlds"]}) != a["starts"]:
        fail("starts", f"{len(world)} starts, or the same twice")
    for i, w in world.items():
        if w["parent"] is not None or w["root"] != i or not clean(i) or set(say_of.get(i, {})) != names:
            fail("starts", f"{i} has a parent, isn't clean or was not shown to every taste")
    pilot = Path(st["pilot"]) / "cards_key.json"
    if pilot.exists() and {c[x] for c in json.loads(pilot.read_text()) for x in ("left", "right")} & set(world):
        fail("starts", "a start was on Felix's cards")
    say("starts", f"{len(world)} different clean fresh worlds, none from Felix's cards")
    steps = sorted((json.loads(f.read_text()) for f in (run / "steps").glob("r*_g*.json")), key=lambda s: (s["round"], s["gen"]))
    if [(s["round"], s["gen"]) for s in steps] != [(i // 5, i % 5) for i in range(len(steps))]:
        fail("size", "a step is missing or there twice")
    shelf = {k: [w["id"] for w in S["worlds"]] for k in ("crowd", "random")}
    used, now, way, taste = {k: Counter() for k in shelf}, {}, {}, {}
    drawn, picks, move, rings, changed, missing, n_kids, nothing = [], [], {g: [] for g in (1, 2, 3, 4)}, Counter(), [], 0, 0, 0
    kid, any_, luck, depth, came = [], [], {}, {w["id"]: 0 for w in S["worlds"]}, {}          # rank of random's child among the clean ones; of the randomly offered on the shelf
    frames = {"starts": [w["id"] for w in S["worlds"]]}
    def step(s: dict) -> None:
        nonlocal now, missing, n_kids, nothing
        r, g = s["round"], s["gen"]
        want = {(k, n) for k in shelf for n in range(r * 10, min(r * 10 + 10, a["visits"]))}
        if {(v["arm"], v["n"]) for v in s["visits"]} != want or len(s["visits"]) != len(want):
            fail("size", f"round {r}, generation {g} has other visits")
        if g == 0:
            now = {}
            for v in sorted(s["visits"], key=lambda v: v["n"]):
                k, o, t = v["arm"], v["offer"], v["taste"]
                can, fam = [i for i in shelf[k] if used[k][i] < 3], Counter(world[i]["root"] for i in o)
                if len(set(o)) != len(o) or not set(o) <= set(can) or max(fam.values()) > 3:
                    fail("offer", f"{k} {v['n']}: a world twice, one taken 3 times already, one not on the shelf, or more than 3 of a family")
                newest, f2 = [], Counter()
                for i in can[::-1]:
                    if len(newest) < 20 and f2[world[i]["root"]] < 3:
                        newest.append(i)
                        f2[world[i]["root"]] += 1
                if o[:len(newest)] != newest:
                    fail("offer", f"{k} {v['n']}: the first worlds are not the newest")
                rest = [i for i in can if i not in newest]
                if len(rest) >= 60:
                    any_.extend(rest.index(i) / (len(rest) - 1) for i in o[len(newest):] if i in rest)
                left = [i for i in can if i not in o and fam[world[i]["root"]] < 3]
                if len(o) > 40 or len(o) < 40 and left:
                    fail("offer", f"{k} {v['n']}: {len(o)} worlds offered although {len(left)} more could be")
                if v["world"] not in o:
                    fail("choice", f"{k} {v['n']} took a world it wasn't offered")
                if k == "crowd":
                    drawn.append(t)
                    if t not in a["tastes"] or say_of[v["world"]][f"t{t}"] != max(say_of[i][f"t{t}"] for i in o):
                        fail("choice", f"crowd {v['n']} didn't take its favourite")
                else:
                    picks.append(o.index(v["world"]) / max(len(o) - 1, 1))
                    if t is not None:
                        fail("choice", f"random {v['n']} has a taste")
                used[k][v["world"]] += 1
                now[k, v["n"]], way[k, v["n"]], taste[k, v["n"]], came[k, v["n"]] = v["world"], [], t, v["world"]
            if s["worlds"]:
                fail("size", f"round {r}: worlds before the first generation")
            return
        litters = {}
        for w in s["worlds"]:
            i, key = w["id"], (w["arm"], w["visit"])
            if i in world:
                fail("size", f"{i} made twice")
            world[i] = dict(w, born=g)
            litters.setdefault(key, []).append(i)
            if w["parent"] != now.get(key) or w["root"] != world[w["parent"]]["root"]:
                fail("choice", f"{i} has the wrong parent or family")
            if w["noise"] != (0 < sim["max_texture"] < w["texture"]) and abs(w["texture"] - sim["max_texture"]) > 1e-4:
                fail("noise", i)
            n_kids += not w["noise"]
            missing += not w["noise"] and w["p"] is None
            if w["p"] is not None and (w["noise"] or set(w["p"]) != {"speckle", "fades"} | ({f"t{taste[key]}"} if key[0] == "crowd" else set())):
                fail("answers", f"{i} was asked something else")
            p, q = world[w["parent"]]["rule"], w["rule"]
            if any(p[x] != q[x] for x in ("R", "T", "channels", "kn", "gn", "flow")):
                fail("mutation", f"{i} changed something that mutation must not touch")
            for c, (u, v) in enumerate(zip(p["kernels"], q["kernels"])):
                if u["r"] != v["r"] and 0.3 < v["r"] < 1:
                    luck.setdefault((w["visit"], g, i[-1], c), {})[w["arm"]] = v["r"] - u["r"]
                diff = any(u[x] != v[x] for x in KERNEL)
                changed.append(diff)
                rings[g] += u["b"] != v["b"]
                rings[g, "all"] += 1
                if diff and 0.1 < u["m"] < 0.55 and 0.05 < v["m"] < 0.6:
                    move[g].append((v["m"] - u["m"]) / 0.01)
        if set(litters) != want or any(len(x) != 8 for x in litters.values()):
            fail("size", f"round {r}, generation {g}: not 8 children everywhere")
        frames[f"r{r:03d}_g{g}"] = [w["id"] for w in s["worlds"]]
        for v in s["visits"]:
            key, c = (v["arm"], v["n"]), v["world"]
            kids = [i for i in litters.get(key, []) if shown(i)]
            good, like = [i for i in kids if clean(i)], lambda i: world[i]["p"][f"t{taste[key]}"]                    # noqa: B023, E731
            if good:
                if c not in good or key[0] == "crowd" and like(c) != max(map(like, good)):
                    fail("choice", f"{key}, generation {g}: not {'its favourite' if key[0] == 'crowd' else 'a'} clean child")
                way[key].append(c)
                if key[0] == "random" and len(good) > 1:
                    kid.append(good.index(c) / (len(good) - 1))
            elif kids and (c not in kids or junk(c) != min(map(junk, kids))):
                fail("choice", f"{key}, generation {g}: no clean child, and not the least junky one")
            elif not kids and c != now[key]:
                fail("choice", f"{key}, generation {g}: no usable child, and the parent wasn't kept")
            now[key] = c
        if g == 4:
            for v in sorted(s["visits"], key=lambda v: v["n"]):
                key, p = (v["arm"], v["n"]), v["published"]
                if not way[key]:
                    nothing += 1
                    if p is not None:
                        fail("publishing", f"{key} published {p} without a clean child")
                    continue
                if p not in way[key] or key[0] == "crowd" and world[p]["p"][f"t{taste[key]}"] != max(world[i]["p"][f"t{taste[key]}"] for i in way[key]):
                    fail("publishing", f"{key} published {p}, which is not {'its favourite of the' if key[0] == 'crowd' else 'one of the'} clean worlds on its way")
                    continue
                if not (run / "films" / f"{p}.npz").exists():
                    fail("films", f"{p} has no film")
                depth[p] = depth.get(came[key], 0) + 1
                shelf[key[0]].append(p)
            say_of.update(s["tastes"])
            if set(s["tastes"]) != {v["published"] for v in s["visits"] if v["arm"] == "crowd" and v["published"]} or any(set(x) != names for x in s["tastes"].values()):
                fail("answers", f"round {r}: what the crowd published was not shown to every taste")

    for s in steps:
        try:
            step(s)
        except (KeyError, StopIteration, TypeError, ValueError) as e:         # a file so wrong that nothing after it can be worked out
            fail("reading", f"round {s['round']}, generation {s['gen']}: can't go on ({type(e).__name__} {e})")
            break
    if "reading" in bad:
        say("reading", "")
    for f, ids in frames.items():
        try:
            with zipfile.ZipFile(run / "frames" / f"{f}.npz") as z, z.open("ids.npy") as x:
                same = [str(i) for i in np.load(x)] == ids and "frames.npy" in z.namelist()
        except Exception:                                                     # noqa: BLE001 (any unreadable file is the finding)
            same = False
        if not same:
            fail("frames", f"{f} has no pictures, or those of other worlds")
    say("size", f"{len(steps)} steps, {len(shelf['crowd']) - a['starts']} worlds published by the crowd and {len(shelf['random']) - a['starts']} by random; {nothing} visits published nothing; later half: "
        + ", ".join(f"{k} {np.mean([depth[i] for i in x[a['starts']:][(len(x) - a['starts']) // 2:]]):.2f}" for k, x in shelf.items() if len(x) > a["starts"]) + " visits deep")
    if len(picks) >= 100 and not 0.35 < np.mean(picks) < 0.65:
        fail("offer", f"random's picks lean to one end of what it was offered ({np.mean(picks):.2f}, should be about 0.5)")
    if len(any_) >= 1000 and not 0.3 < np.mean(any_) < 0.7:
        fail("offer", f"the randomly offered worlds come from one end of the shelf ({np.mean(any_):.2f}, should be about 0.5)")
    say("offer", f"newest first, at most 3 of a family, nothing taken more than 3 times (most: {max([0, *used['crowd'].values(), *used['random'].values()])})")
    if len(drawn) >= 100 and len(a["tastes"]) == 100 and not 45 < len(set(drawn[:100])) < 80:
        fail("choice", f"{len(set(drawn[:100]))} different tastes in the first 100 visits: not drawn at random")
    if len(kid) >= 100 and not 0.35 < np.mean(kid) < 0.65:
        fail("choice", f"random leans to one end of its clean children ({np.mean(kid):.2f}, should be about 0.5)")
    say("choice", f"favourites in the crowd, the least junky child if none is clean; {len(set(drawn))} tastes so far")
    say("publishing", "clean worlds from the visit's own way only")
    for g in move:
        if len(move[g]) > 300 and abs(np.std(move[g]) / PLAN["scales"][g - 1] - 1) > 0.15:
            fail("mutation", f"generation {g}: strength {np.std(move[g]):.2f}, should be {PLAN['scales'][g - 1]}")
        if g > 1 and rings[g] or g == 1 and rings[1, "all"] > 2000 and not 0.04 < rings[1] / rings[1, "all"] < 0.12:
            fail("mutation", f"generation {g}: {rings[g]} ring edits in {rings[g, 'all']} kernels")
    if len(changed) > 2000 and not 0.45 < np.mean(changed) < 0.55:
        fail("mutation", f"{np.mean(changed):.0%} of kernels change, should be half")
    both = [x for x in luck.values() if len(x) == 2]
    if len(both) > 100 and np.mean([abs(x["crowd"] - x["random"]) < 1e-9 for x in both]) > 0.05:
        fail("mutation", "both sides got the same random numbers")
    say("mutation", "strengths " + ", ".join(f"{np.std(m):.2f}" if len(m) > 1 else "–" for m in move.values()) + " (3.00, 2.00, 1.26, 0.80), ring edits only in the first")
    say("noise", "speckled worlds shown to nobody")
    if missing > max(1, 0.01 * n_kids) + len(steps):
        fail("answers", f"{missing} of {n_kids} children have no answer")
    say("answers", f"{missing} of {n_kids} children without an answer; everyone was asked what the design says")
    say("films", "everything published has a film")
    last = next((s for s in steps[::-1] if s["worlds"]), None)             # the newest pictures belong to their worlds: the texture comes out again
    if last and "frames" not in bad:
        F, ws = np.load(run / "frames" / f"r{last['round']:03d}_g{last['gen']}.npz")["frames"], last["worlds"]
        t = np.array([[texture(F[j, -1]), w["texture"]] for j, w in enumerate(ws)])
        fit = np.corrcoef(t.T)[0, 1] if min(t.std(0)) > 0.005 else 1.0
        if fit < 0.4:                                                         # mixed up: about 0. Right: 0.88 on the first real run (pictures cut off the brightest spots, so not 1)
            fail("frames", f"round {last['round']}, generation {last['gen']}: the pictures are not of the worlds they are saved under (fit {fit:.2f})")
    say("frames", "every step has its pictures, and the newest belong to their worlds")
    return out


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    res = audit(Path(sys.argv[1]))
    for rule, ok, detail in res:
        print(f"  {'ok    ' if ok else 'BROKEN'} {rule:10} {detail}")
    broken = sum(not ok for _, ok, _ in res)
    print("Every rule held." if not broken else f"{broken} RULES BROKEN: stop and show this to Claude.")
    sys.exit(bool(broken))


if __name__ == "__main__":
    main()
