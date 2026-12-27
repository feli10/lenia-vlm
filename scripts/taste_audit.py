"""Did a taste_search.py run follow its rules? (12-27, ours.) Written apart from taste_search.py and importing nothing from it: it reads the
run's saved files and works out every decision again from the rules in the project doc "Crowd of tastes - design". It prints whether each
rule held, never how the arms compare, so Felix's sheets stay blind. No calls, a few seconds.

  python scripts/taste_audit.py RUNS/crowd-s4 RUNS/crowd-one-s4 RUNS/crowd-none-s4      # also halfway through a run
Exit code 1 if any rule was broken.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np


def audit(run: Path) -> list:
    """-> [(rule, held, detail)]"""
    st = json.loads((run / "state.json").read_text())
    a, sim = st["args"], st["settings"]
    steps = sorted((json.loads(f.read_text()) for f in (run / "steps").glob("*.json")), key=lambda s: (s["round"], s["gen"]))
    out, world, bad = [], {}, {}
    pilot, judged = bool(a["starts"]), a["arm"] != "none"

    def fail(rule: str, what: str) -> None:
        bad.setdefault(rule, []).append(what)

    def say(rule: str, detail: str = "") -> None:
        b = bad.get(rule, [])
        out.append((rule, not b, detail if not b else f"{len(b)} broken, first: {b[0]}"))

    # 1. size and order
    per_round = len(a["starts"]) * len(a["tastes"]) if pilot else a["at_once"]
    n_sess = per_round if pilot else a["sessions"]
    want = math.ceil(n_sess / per_round) * (a["gens"] + 1)
    for i, s in enumerate(steps):
        if (s["round"], s["gen"]) != divmod(i, a["gens"] + 1):
            fail("size", f"generation {i} is round {s['round']} generation {s['gen']}")
    path, taste, published, archive = {}, {}, {}, []
    drift = {g: [] for g in range(1, a["gens"] + 1)}
    changed, rings, beta, place, place0, tied, answers = [], 0, {g: [] for g in drift}, [], [], [], []
    missing = 0
    for s in steps:
        r, g = s["round"], s["gen"]
        P = {(w, t): p for w, t, p in s["answers"]}
        answers += list(P.values())
        for w in s["worlds"]:
            if w["id"] in world:
                fail("worlds", f"{w['id']} made twice")
            world[w["id"]] = w
            if w["noise"] != (0 < sim["max_texture"] < w["texture"]) and abs(w["texture"] - sim["max_texture"]) > 1e-4:     # 0: rule off
                fail("noise", w["id"])
        if g == 0:
            if r == 0:
                archive = [w["id"] for w in s["worlds"] if not w["noise"]]
                if any(w["parent"] for w in s["worlds"]) or (not pilot and len(s["worlds"]) != 12 + sim["init"]):
                    fail("worlds", "the first round should hold only the seeds")
            elif s["worlds"]:
                fail("worlds", f"round {r} grew worlds before breeding")
        parent_of = {y["n"]: path[y["n"]][-1][0] for y in s["sessions"]} if g else {}
        for x in s["sessions"]:
            n, t = x["n"], x["taste"]
            if taste.setdefault(n, t) != t:
                fail("tastes", f"session {n} changed its taste")
            if g == 0:
                opt = x["options"]
                if not pilot and (len(set(opt)) != min(a["show"], len(archive)) or not set(opt) <= set(archive)):
                    fail("archive", f"session {n} was offered worlds that are not in the archive")
                pool = opt
            else:
                par = parent_of[n]
                pool = [w["id"] for w in s["worlds"] if w["parent"] == par]
                if not pilot:                                         # sessions breeding the same parent have litters of their own, in order
                    twins = [y["n"] for y in s["sessions"] if parent_of[y["n"]] == par]
                    k = twins.index(n)
                    if len(pool) != a["children"] * len(twins):
                        fail("litters", f"round {r} generation {g} session {n}: {len(pool)} children for {len(twins)} sessions")
                    pool = pool[k * a["children"]:(k + 1) * a["children"]]
                elif len(pool) != a["children"]:
                    fail("litters", f"generation {g} session {n}: {len(pool)} children")
                pool = [w for w in pool if not world[w]["noise"]]
            ps = {w: P[w, t] for w in pool if (w, t) in P}
            if judged:
                missing += len(pool) - len(ps)
            if pool and (ps or not judged):
                if x["world"] not in pool:
                    fail("choice", f"round {r} generation {g} session {n} took {x['world']}, which it was not offered")
                elif judged and (x["world"] not in ps or ps[x["world"]] != max(ps.values()) or x["p"] != max(ps.values())):
                    fail("choice", f"round {r} generation {g} session {n} did not take the world with the best answer")
                elif not judged:
                    (place if g else place0).append((pool.index(x["world"]) + 0.5) / len(pool))
                if judged and len(ps) > 1:
                    v = sorted(ps.values())
                    tied.append(v[-1] == v[-2])
            elif g and x["world"] != path[n][-1][0]:
                fail("choice", f"round {r} generation {g} session {n}: no usable child, so it should breed the same parent again")
            path.setdefault(n, []).append((x["world"], x["p"]))
        for w in s["worlds"]:                                         # 2. mutation
            if w["parent"]:
                p, q = world[w["parent"]]["rule"], w["rule"]
                if w["root"] != world[w["parent"]]["root"]:
                    fail("worlds", f"{w['id']} is in another family than its parent")
                if any(p[k] != q[k] for k in ("R", "T", "channels", "kn", "gn", "flow")):
                    fail("mutation", f"{w['id']} changed something that mutation must not touch")
                for u, v in zip(p["kernels"], q["kernels"]):
                    diff = any(u[k] != v[k] for k in ("m", "s", "r", "h"))
                    changed.append(diff)
                    rings += u["b"] != v["b"]
                    if diff and 0.051 < v["m"] < 0.599:
                        drift[g].append(v["m"] - u["m"])
                if 0.501 < q["beta"] < 3.999:
                    beta[g].append(math.log(q["beta"] / p["beta"]))
        if g == a["gens"]:                                            # 3. publishing
            for x in s["sessions"]:
                kids = [(w, p) for w, p in path[x["n"]][1:] if w != path[x["n"]][0][0]]
                if kids:
                    published[x["n"]] = kids[-1][0] if not judged else max(kids, key=lambda y: -1 if y[1] is None else y[1])[0]
            if not pilot:
                archive += [published[x["n"]] for x in s["sessions"] if published.get(x["n"]) and published[x["n"]] not in archive]

    say("size", f"{len(steps)} of {want} generations, {len(world):,} worlds, {len(path)} of {n_sess} sessions")
    if len(path) == n_sess and a["arm"] == "crowd" and not pilot and sorted(taste.values()) != sorted((a["tastes"] * n_sess)[:n_sess]):
        fail("tastes", "not every taste was used once")
    if a["arm"] == "one" and set(taste.values()) != {0}:
        fail("tastes", f"tastes {sorted(set(taste.values()))} in the one-taste arm")
    say("tastes", f"{len(set(taste.values()))} different" if judged else "not used")
    say("worlds", "seeds first, every child in its parent's family")
    say("noise", f"{sum(w['noise'] for w in world.values())} speckled worlds, none offered to anyone")
    if not pilot:
        say("archive", f"offers came only from the seeds and earlier published worlds ({len(archive)} now)")
    say("litters", f"{a['children']} children each")
    say("choice", "always the best answer" if judged else "always one of the offered worlds")
    for g, d in drift.items():
        if len(d) > 100:
            scale, plan = np.std(d) / 0.01, a["sched"][0] * (a["sched"][1] / a["sched"][0]) ** ((g - 1) / max(a["gens"] - 1, 1))
            if abs(scale / plan - 1) > 0.2:
                fail("mutation", f"generation {g}: strength {scale:.2f}, should be {plan:.2f}")
    if changed and not 0.4 < np.mean(changed) < 0.6:
        fail("mutation", f"{np.mean(changed):.0%} of kernels change, should be half")
    if rings:
        fail("mutation", f"{rings} ring edits, should be none")
    ends = [np.std(drift[g]) / 0.01 for g in drift if len(drift[g]) > 100]
    say("mutation", f"strength {ends[0]:.2f} to {ends[-1]:.2f} measured, no ring edits" if ends else "too few worlds to measure")
    if judged:
        if missing > 0.01 * max(len(answers), 1):
            fail("answers", f"{missing} missing")
        if answers and (np.std(answers) < 0.05 or np.mean(tied) > 0.4):
            fail("answers", f"they hardly tell worlds apart: spread {np.std(answers):.2f}, best answer tied in {np.mean(tied):.0%}")
        say("answers", f"{len(answers):,} answers, {missing} missing, best answer tied in {np.mean(tied):.0%} of choices" if answers else "none yet")
        db = run / "ask_cache.sqlite"
        if a["judge"] != "fake" and db.exists():
            snap = dict(sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("select snapshot, count(*) from snapshots group by snapshot").fetchall())
            if len(snap) != 1:
                fail("model", str(snap))
            say("model", f"one version throughout: {', '.join(map(str, snap))}; ${steps[-1]['spent_usd']:.2f}")
    else:
        for name, v in (("children", place), ("starts", place0)):     # evenly spread over the offered worlds?
            if len(v) >= 40:
                z = (np.mean(v) - 0.5) / math.sqrt(1 / 12 / len(v))
                if abs(z) > 4:
                    fail("random", f"{name}: average position {np.mean(v):.2f}, should be 0.50")
        if answers:
            fail("random", "the no-taste arm has answers from a judge")
        say("random", f"picks are spread evenly ({len(place)} children, {len(place0)} starts)")
    if (run / "films").is_dir():
        for w in set(published.values()):
            f = run / "films" / f"{w}.npz"
            try:
                film = np.load(f)["film"]
                if film.shape != (25, 3, sim["size"], sim["size"]) or not film.any():
                    fail("films", f"{w}: shape {film.shape}")
            except Exception as e:                                    # noqa: BLE001 (any unreadable file is the finding)
                fail("films", f"{w}: {type(e).__name__}")
        say("films", f"all {len(set(published.values()))} results have a readable film")
    return out


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    broken = 0
    for p in sys.argv[1:]:
        print(f"\n{Path(p).name}")
        for rule, ok, detail in audit(Path(p)):
            broken += not ok
            print(f"  {'ok    ' if ok else 'BROKEN'} {rule:9} {detail}")
    print(f"\n{'Every rule held.' if not broken else f'{broken} RULES BROKEN: stop and show this to Claude.'}")
    sys.exit(bool(broken))


if __name__ == "__main__":
    main()
