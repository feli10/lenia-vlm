"""Did a breed_pays.py run follow its rules? (12-29, ours.) Written apart from it and importing nothing from it: it reads the saved files and works out
every decision again from the project doc "Second crowd - design". Says whether each rule held, never who is ahead. No calls.

  python scripts/breed_audit.py RUNS/breed-pays      # also halfway through a run. Exit code 1 if a rule was broken
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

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

    pool = [w for f in sorted((run / "pool").glob("p*.json"), key=lambda f: int(f.stem[1:])) for w in json.loads(f.read_text())["worlds"]]
    gens = [json.loads(f.read_text()) for f in sorted((run / "gens").glob("g*.json"))]
    world = {w["id"]: w for w in pool}
    junk = lambda w: max(world[w]["p"]["speckle"], 0.36 * world[w]["p"]["fades"])             # noqa: E731
    shown = lambda w: not world[w]["noise"] and world[w]["p"] is not None                    # noqa: E731
    clean = lambda w: shown(w) and junk(w) <= 0.18                                           # noqa: E731
    tastes = a["tastes"]
    if len(pool) != a["pool"] or len(world) != len(pool) or any(w["parent"] for w in pool):
        fail("pool", f"{len(pool)} worlds of {a['pool']}, or some have a parent")
    if len({json.dumps(w["rule"], sort_keys=True) for w in pool}) != len(pool):
        fail("pool", "the same recipe twice")
    for w in pool:
        if not w["noise"] and w["p"] is not None and set(w["p"]) != {f"t{t}" for t in tastes} | {"speckle", "fades"}:
            fail("answers", f"{w['id']} was not asked everything")
    ok = [w["id"] for w in pool if clean(w["id"])]
    say("pool", f"{len(pool)} different fresh recipes, {len(ok)} clean")
    info = json.loads((run / "pool.json").read_text()) if (run / "pool.json").exists() else None
    if info is None:
        return out
    for n, (o, s) in enumerate(zip(info["offers"], info["starts"])):
        if len(set(o)) != a["offer"] or not set(o) <= set(ok):
            fail("starts", f"agent {n} was offered a world that isn't clean, or one twice")
        if s not in o or world[s]["p"][f"t{tastes[n]}"] != max(world[w]["p"][f"t{tastes[n]}"] for w in o):
            fail("starts", f"agent {n} didn't start from its favourite")
    if len(info["starts"]) != len(tastes) or info["clean"] != len(ok) or info["looked"] != round(a["offer"] * len(pool) / len(ok)) + a["gens"] * a["children"]:
        fail("starts", "the number of agents, clean worlds or fair number of fresh worlds is wrong")
    say("starts", f"{len(info['starts'])} agents, each from its favourite of {a['offer']} clean worlds; fair number of fresh worlds {info['looked']}")
    parent, changed, rings, late, missing, n_shown = list(info["starts"]), [], 0, [], 0, 0
    best = [world[s]["p"][f"t{t}"] for s, t in zip(parent, tastes)]
    for k, g in enumerate(gens, 1):
        if g["gen"] != k or len(g["worlds"]) != len(tastes) * a["children"] or len(g["chosen"]) != len(tastes):
            fail("size", f"generation {k} has {len(g['worlds'])} worlds")
        move = []
        for w in g["worlds"]:
            if w["id"] in world:
                fail("size", f"{w['id']} made twice")
            world[w["id"]] = w
            if w["noise"] != (0 < sim["max_texture"] < w["texture"]) and abs(w["texture"] - sim["max_texture"]) > 1e-4:
                fail("noise", w["id"])
            n_shown += not w["noise"]
            missing += not w["noise"] and w["p"] is None
            if w["p"] is not None and set(w["p"]) != {f"t{tastes[w['agent']]}", "speckle", "fades"}:
                fail("answers", f"{w['id']} was asked something else")
            if w["parent"] != parent[w["agent"]]:
                fail("choice", f"generation {k}: {w['id']} has the wrong parent")
            p, q = world[w["parent"]]["rule"], w["rule"]
            if any(p[x] != q[x] for x in ("R", "T", "channels", "kn", "gn", "flow")):
                fail("mutation", f"{w['id']} changed something that mutation must not touch")
            for u, v in zip(p["kernels"], q["kernels"]):
                diff = any(u[x] != v[x] for x in KERNEL)
                changed.append(diff)
                rings += u["b"] != v["b"]
                if diff and 0.06 < v["m"] < 0.59:
                    move.append((v["m"] - u["m"]) / 0.01)
        plan = 2.0 * 0.4 ** (min(k - 1, 7) / 7)
        if len(move) > 200 and abs(np.std(move) / plan - 1) > 0.2:
            fail("mutation", f"generation {k}: strength {np.std(move):.2f}, should be {plan:.2f}")
        if k > 8 and len(move) > 200:
            late.append(np.std(move))
        for n, c in enumerate(g["chosen"]):
            kids = [w["id"] for w in g["worlds"] if w["agent"] == n]
            if len(kids) != a["children"]:
                fail("size", f"generation {k}: agent {n} has {len(kids)} children")
            kids = [w for w in kids if shown(w)]
            good, like = [w for w in kids if clean(w)], lambda w: world[w]["p"][f"t{tastes[n]}"]                    # noqa: B023, E731
            if good and (c not in good or like(c) != max(map(like, good))):
                fail("choice", f"generation {k}: agent {n} didn't take its favourite clean child")
            elif kids and not good and (c not in kids or junk(c) != min(map(junk, kids))):
                fail("choice", f"generation {k}: agent {n} had no clean child and didn't take the least junky")
            elif not kids and c != parent[n]:
                fail("choice", f"generation {k}: agent {n} had no usable child and didn't keep its parent")
            if good and like(c) > best[n]:                                    # a new best result: its film is needed for the cards
                best[n] = like(c)
                if not any((run / "films" / f"{w}.npz").exists() for w in good if like(w) == like(c)):
                    fail("films", f"{c} has no film")
            parent[n] = c
    for name, ids in [(f.stem, [w["id"] for w in json.loads(f.read_text())["worlds"]]) for f in (run / "pool").glob("p*.json")] + [
            (f"g{g['gen']:02d}", [w["id"] for w in g["worlds"]]) for g in gens]:
        try:
            same = [str(i) for i in np.load(run / "frames" / f"{name}.npz")["ids"]] == ids
        except Exception:                                                     # noqa: BLE001 (any unreadable file is the finding)
            same = False
        if not same:
            fail("frames", f"{name} has no pictures, or those of other worlds")
    say("frames", "every step has its pictures")
    say("size", f"{len(gens)} of {a['gens']} generations, {len(tastes)} x {a['children']} children each")
    say("choice", "always the favourite clean child, or the least junky if none is clean")
    if changed and not 0.4 < np.mean(changed) < 0.6:
        fail("mutation", f"{np.mean(changed):.0%} of kernels change, should be half")
    if rings:
        fail("mutation", f"{rings} ring edits, should be none")
    say("mutation", "as planned, no ring edits" + (f"; {np.mean(late):.2f} after generation 8 (0.80)" if late else ""))
    say("noise", "speckled worlds shown to nobody")
    if missing > max(1, 0.01 * n_shown) + len(gens):
        fail("answers", f"{missing} of {n_shown} children have no answer")
    say("answers", f"{missing} of {n_shown} children without an answer")
    say("films", "every new best result has a film")
    if (run / "looks.json").exists():
        L = json.loads((run / "looks.json").read_text())
        per = {n: [x for x in L if x[0] == n] for n in range(len(tastes))}
        for n, xs in per.items():
            f = lambda w: world[w]["p"][f"t{tastes[n]}"]                      # noqa: B023, E731
            have, want = {x[1] for x in xs}, min(16, len(ok))
            cut = sorted(map(f, ok), reverse=True)[want - 1]
            if not {w for w in ok if f(w) > cut} <= have or sum(w in have for w in ok) < want:
                fail("looks", f"agent {n}: not all of its {want} best clean pool worlds were looked at again")
            mine = [w for w in info["offers"][n]] + [w["id"] for g in gens for w in g["worlds"] if w["agent"] == n and clean(w["id"])]
            if not any(w in have and f(w) == max(map(f, mine)) for w in mine):
                fail("looks", f"agent {n}: its result was not looked at again")
        few = sum(len(x[2]) < 4 for x in L)
        if few > max(1, 0.04 * len(L)):
            fail("looks", f"{few} worlds have fewer than four second looks")
        v = [y for x in L for y in x[2]]
        if a["judge"] != "fake" and np.std(v) < 0.01 or any(math.isnan(y) for y in v):
            fail("looks", "the answers don't differ")
        say("looks", f"{len(L)} worlds, {few} with fewer than four looks")
    return out


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    res = audit(Path(sys.argv[1]))
    for rule, ok, detail in res:
        print(f"  {'ok    ' if ok else 'BROKEN'} {rule:9} {detail}")
    broken = sum(not ok for _, ok, _ in res)
    print("Every rule held." if not broken else f"{broken} RULES BROKEN: stop and show this to Claude.")
    sys.exit(bool(broken))


if __name__ == "__main__":
    main()
