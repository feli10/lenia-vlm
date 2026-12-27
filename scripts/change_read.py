"""Can Jev name what happens in a world from its keyframes? (12-26, ours; Felix's idea.) A hand-made counter of bodies
failed to see a ring break apart (project doc "Behavior paths - verdict and plan"), so a decision model is tried: it sees
moments of one world in time order and picks the change from a menu.

  python scripts/change_read.py run --dry-run     # what would be asked and the estimated cost; no calls
  python scripts/change_read.py run               # Jev, about 2 cents; stops at --max-usd (default 0.10)
  python scripts/change_read.py run --judge fake --out /tmp/cr-fake   # offline dry run
  python scripts/change_read.py report --drop 4,17   # leave out films Felix says are not obvious; no calls
  python scripts/change_read.py menus             # the same films with three other menus, about 4 cents (see menus())

Films (runs/change-read/films.npz, key.json with each film's rule and answer): 30 MaCE worlds regrown on 12-26, chosen by
Claude by eye because one thing clearly happens (20 films) or nothing one-way does (4 churn, 4 almost still, 2 rotate).
Felix checked the first 28 and left out 3 and 7; 29, 30, 32 and 33 were added for his two extra choices (arms grow out,
rotation), after he left out 31 and 34.
Steps 1,500 to 2,700, moments 300 steps apart, cropped to the world (one crop per film), 304 px a moment.
Asked of every film:
  views   five moments / first and last only / the last moment only (control: is a still enough?)
  order   as grown, and the same moments reversed. "Breaks apart" must become "joins", and so on.
  menu    in two orders, probabilities averaged (position bias).
  30 films x 3 views x 2 orders x 2 menus = 360 calls.
A film counts as right when the most likely answer is right in BOTH orders. Churning, still
and rotating films must keep their answer.
Pass, set before the run (ours): five moments right on >= 15 of the 20 one-way films (75%), AND at least 5 films more than the
last moment alone. The second part matters because the reversed film also ends differently, so a judge that only looks at
the end could flip its answer too. The films were picked for being clear, so a pass shows it can work, not that it works on
ordinary worlds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, ChoiceQuery, Judge, load_env
from lenia.prompts import CHANGE_LAST, CHANGE_MENUS, CHANGE_OPTIONS, CHANGE_READ

OPPOSITE = {"breaks": "joins", "joins": "breaks", "opens": "closes", "closes": "opens", "extends": "retracts",
            "retracts": "extends", "grows": "shrinks", "shrinks": "grows", "turns": "turns", "churns": "churns",
            "still": "still"}
VIEWS = {"five moments": [0, 1, 2, 3, 4], "first and last": [0, 4], "last only": [4]}
NAMES = list(VIEWS)
GAP = 8


def films(path: Path) -> tuple[list, np.ndarray, np.ndarray]:
    """-> (key: one dict per film, tiles (films, 5, 304, 304, 3), digits (5, 26, 26))."""
    d = np.load(path / "films.npz")
    return json.loads((path / "key.json").read_text()), d["tiles"], d["digits"]


def strip(tiles: np.ndarray, digits: np.ndarray, order: list) -> np.ndarray:
    """The moments side by side on black, numbered 1, 2, ... above (no number on a single moment)."""
    s, top = tiles.shape[1], digits.shape[1] + 6
    out = np.zeros((s + top, len(order) * s + (len(order) - 1) * GAP, 3), np.uint8)
    for k, i in enumerate(order):
        x = k * (s + GAP)
        out[top:, x:x + s] = tiles[i]
        if len(order) > 1:
            g = digits[k]
            x0 = x + (s - g.shape[1]) // 2
            out[3:3 + g.shape[0], x0:x0 + g.shape[1]] = g[..., None]
            out[:, x + s:x + s + GAP] = 90
    return out


def plan(key: list, tiles: np.ndarray, digits: np.ndarray) -> tuple[list, list]:
    """-> (queries, tags [(film, view, reversed, menu order)])."""
    q, tags = [], []
    menus = [dict(CHANGE_OPTIONS), dict(reversed(list(CHANGE_OPTIONS.items())))]
    for f in range(len(key)):
        for v, idx in VIEWS.items():
            for rev in (0, 1):
                order = [4 - i for i in idx] if rev else idx                  # reversed: [4..0], [4, 0], [0]
                img = strip(tiles[f], digits, order)
                text = CHANGE_LAST if len(idx) == 1 else CHANGE_READ.replace("{N}", str(len(idx)))
                for m, opts in enumerate(menus):
                    q.append(ChoiceQuery(img, text, opts))
                    tags.append((f, v, rev, m))
    return q, tags


def run(a) -> None:
    key, tiles, digits = films(Path(a.films))
    q, tags = plan(key, tiles, digits)
    est = sum(x.image.shape[0] * x.image.shape[1] / 18 ** 2 + 500 for x in q) * JEV_USD_PER_TOKEN    # 1 token per 18 x 18 px
    print(f"{len(q)} calls on {len(key)} films; estimated ${est:.3f} on Jev (cap --max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        return
    if a.judge != "fake" and est > a.max_usd:
        sys.exit("estimate exceeds --max-usd; nothing called")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / len(q),
          "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "judge_cache.sqlite", yes=True)
    pr = judge.choose_many(q, "change")
    res = {"judge": a.judge, "model": judge.model, "snapshots": judge.cache.snapshots(), "spent_usd": judge.cache.total_cost(),
           "answers": [{"film": key[f]["id"], "view": v, "reversed": r, "menu": m, "probs": p}
                       for (f, v, r, m), p in zip(tags, pr)]}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    report(a)


def report(a) -> None:
    out = Path(a.out)
    key, res = json.loads((Path(a.films) / "key.json").read_text()), json.loads((out / "results.json").read_text())
    drop = {int(x) for x in a.drop.split(",") if x.strip()}
    P = {}
    for r in res["answers"]:
        P.setdefault((r["film"], r["view"], r["reversed"]), []).append(r["probs"])
    pick, sure = {}, {}
    for k, ps in P.items():
        if any(p is None for p in ps):
            continue                                                         # failed calls: the film is left out below
        m = {o: float(np.mean([p[o] for p in ps])) for o in CHANGE_OPTIONS}
        pick[k] = max(m, key=m.get)
        sure[k] = m[pick[k]]
    use = [k for k in key if k["n"] not in drop]
    lost = [k["n"] for k in use if any((k["id"], v, r) not in pick for v in VIEWS for r in (0, 1))]
    use = [k for k in use if k["n"] not in lost]
    ok = lambda k, v, r: pick[(k["id"], v, r)] in ([OPPOSITE[x] for x in k["answer"]] if r else k["answer"])   # noqa: E731
    one, ctl = [k for k in use if k["kind"] == "one-way"], [k for k in use if k["kind"] != "one-way"]
    both = {v: [ok(k, v, 0) and ok(k, v, 1) for k in one] for v in VIEWS}
    L = [f"# Can the judge name a change from keyframes? (change_read.py; judge {res['judge']}, model {res['model']}, "
         f"snapshots {res['snapshots']}, spent ${res['spent_usd']:.4f})", "",
         f"{len(one)} one-way films, {len(ctl)} controls. Dropped by hand: {sorted(drop) or 'none'}. Failed calls: {lost or 'none'}.", "",
         "| view | films right in both orders | as grown | reversed | churning, still and rotating films right in both orders |", "|---|---|---|---|---|"]
    for v in VIEWS:
        c = sum(ok(k, v, 0) and ok(k, v, 1) for k in ctl)
        L.append(f"| {v} | {sum(both[v])}/{len(one)} | {sum(ok(k, v, 0) for k in one)}/{len(one)} | "
                 f"{sum(ok(k, v, 1) for k in one)}/{len(one)} | {c}/{len(ctl)} |")
    five, last = sum(both[NAMES[0]]), sum(both[NAMES[2]])
    need = int(np.ceil(0.75 * len(one)))
    a_, b_ = five >= need, five - last >= 5
    L += ["", f"**Bar (set before the run):** five moments right on at least {need} of {len(one)}: {'yes' if a_ else 'no'} ({five}). "
          f"At least 5 more than the last moment alone: {'yes' if b_ else 'no'} ({five - last:+d}). "
          f"**{'PASS' if a_ and b_ else 'NOT PASSED'}.**", "",
          "| # | film | true (as grown) | " + " | ".join(f"{v}: grown / reversed" for v in VIEWS) + " |",
          "|---|---|---|" + "---|" * len(VIEWS)]
    for k in use:
        cells = []
        for v in VIEWS:
            cells.append(" / ".join(f"{pick[(k['id'], v, r)]} {sure[(k['id'], v, r)]:.2f}{'' if ok(k, v, r) else ' ✗'}" for r in (0, 1)))
        L.append(f"| {k['n']} | {k['id']} | {' or '.join(k['answer'])} | " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved to {out / 'report.md'}")


# ---------- other menus (12-26, after the first run missed its bar: 13 of 20) ----------

ARGUABLE = {14}      # a piece also breaks off as the hole closes: left out of the false-claim count


def menus(a) -> None:
    """The same 30 films with the menus in lenia.prompts.CHANGE_MENUS, five moments and first-and-last only (the last
    moment alone got 0 of 20 and is not repeated): 30 x 2 views x 2 orders x 2 menu orders x 3 menus = 720 calls.
    This CHOOSES a menu on films already seen; it tests nothing. The chosen one must then be tested once on new films.
    Choice, set before the run: among menus and views (the first run's included) with at least 10 of the 11 break/join films right in both orders,
    the one with the fewest false claims of breaking or joining; ties go to more of the other films right."""
    key, tiles, digits = films(Path(a.films))
    views = {v: VIEWS[v] for v in NAMES[:2]}
    q, tags = [], []
    for name, menu in CHANGE_MENUS.items():
        for f in range(len(key)):
            for v, idx in views.items():
                for rev in (0, 1):
                    img = strip(tiles[f], digits, [4 - i for i in idx] if rev else idx)
                    for m, opts in enumerate((dict(menu), dict(reversed(list(menu.items()))))):
                        q.append(ChoiceQuery(img, CHANGE_READ.replace("{N}", str(len(idx))), opts))
                        tags.append((name, key[f]["id"], v, rev, m))
    est = sum(x.image.shape[0] * x.image.shape[1] / 18 ** 2 + 450 for x in q) * JEV_USD_PER_TOKEN
    print(f"{len(q)} calls, {len(CHANGE_MENUS)} menus on {len(key)} films; estimated ${est:.3f} on Jev "
          f"(cap --max-usd {a.max_usd}, counting the first run)", file=sys.stderr)
    if a.dry_run:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / len(q), "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "judge_cache.sqlite", yes=True)
    pr = judge.choose_many(q, "menus")
    ans = [dict(zip(("menu_name", "film", "view", "reversed", "menu"), t), probs=p) for t, p in zip(tags, pr)]
    first = out / "results.json"                                              # the first run's menu, for comparison
    if first.exists():
        ans = [{**x, "menu_name": "first run"} for x in json.loads(first.read_text())["answers"] if x["view"] in views] + ans
    (out / "results_menus.json").write_text(json.dumps({"judge": a.judge, "model": judge.model,
                                                         "spent_usd": judge.cache.total_cost(), "answers": ans}, indent=1))
    report_menus(a)


def report_menus(a) -> None:
    out = Path(a.out)
    key, res = json.loads((Path(a.films) / "key.json").read_text()), json.loads((out / "results_menus.json").read_text())
    P = {}
    for x in res["answers"]:
        P.setdefault((x["menu_name"], x["view"], x["film"], x["reversed"]), []).append(x["probs"])
    pick, sure = {}, {}
    for k, ps in P.items():
        ps = [p for p in ps if p]
        m = {o: float(np.mean([p[o] for p in ps])) for o in ps[0]} if ps else {"FAILED": 0.0}
        pick[k] = max(m, key=m.get)
        sure[k] = m[pick[k]]
    names = list(dict.fromkeys(k[0] for k in P))
    group = lambda k: ("hole" if k["answer"][0] in ("opens", "closes") else "split" if k["answer"][0] in ("breaks", "joins")   # noqa: E731
                       else "other one-way" if k["kind"] == "one-way" else k["kind"])
    G = {}
    for k in key:
        G.setdefault(group(k), []).append(k)

    def right(name, v, k, r):
        want = [OPPOSITE[x] for x in k["answer"]] if r else list(k["answer"])
        got = pick[(name, v, k["id"], r)]
        if name == "short":
            return got == want[0] if want[0] in ("breaks", "joins") else got == "neither"
        return got in want or (name != "first run" and group(k) == "hole" and got == "other")

    L = [f"# Which menu reads changes best? (change_read.py menus; judge {res['judge']}, model {res['model']}; spent so far "
         f"${res['spent_usd']:.4f}, first run included)", "",
         "Films right in both orders. With no hole choices on the menu, the right answer for the 6 hole films is \"other\" "
         "(\"neither\" on the short menu, which also covers every film without a break or join). False claims: answers \"breaks\" "
         "or \"joins\" on films where neither happens, out of both orders (film 14 left out, a piece does break off).", "",
         "| menu | view | breaks / joins | false claims | arms, size | holes | churning | still | rotating | said churns | other | unsure |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rank = []
    quiet = [k for k in key if group(k) != "split" and k["n"] not in ARGUABLE]
    for name in names:
        for v in NAMES[:2]:
            both = {g: sum(right(name, v, k, 0) and right(name, v, k, 1) for k in ks) for g, ks in G.items()}
            false = sum(pick[(name, v, k["id"], r)] in ("breaks", "joins") for k in quiet for r in (0, 1))
            said = [pick[(name, v, k["id"], r)] for k in key for r in (0, 1)]
            L.append(f"| {name} | {v} | {both['split']}/{len(G['split'])} | {false}/{2 * len(quiet)} | " + " | ".join(
                f"{both[g]}/{len(G[g])}" for g in ("other one-way", "hole", "churns", "still", "turns")) +
                f" | {said.count('churns')} | {said.count('other') + said.count('none') + said.count('neither')} | {said.count('unsure')} |")
            if both["split"] >= 10:
                rank.append((false, -sum(both[g] for g in both if g != "split"), name, v))
    rank.sort()
    L += ["", "**Chosen by the rule set before the run:** " +
          (f"{rank[0][2]}, {rank[0][3]} ({rank[0][0]} false claims)." if rank else "none; no menu got 10 of the 11 break/join films.") +
          " It was chosen on these films, so it still has to be tested on new ones.", "",
          "| # | film | true (as grown) | " + " | ".join(f"{n}, {v}" for n in names[1:] for v in NAMES[:2]) + " |",
          "|---|---|---|" + "---|" * (2 * len(names[1:]))]
    for k in key:
        L.append(f"| {k['n']} | {k['id']} | {' or '.join(k['answer'])} | " + " | ".join(" / ".join(
            f"{pick[(n, v, k['id'], r)]} {sure[(n, v, k['id'], r)]:.2f}{'' if right(n, v, k, r) else ' ✗'}" for r in (0, 1))
            for n in names[1:] for v in NAMES[:2]) + " |")
    (out / "report_menus.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved to {out / 'report_menus.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "report", "menus", "report-menus"])
    p.add_argument("--films", default=str(REPO_ROOT / "runs" / "change-read"))
    p.add_argument("--out", default=str(REPO_ROOT / "runs" / "change-read"))
    p.add_argument("--judge", default="jev")
    p.add_argument("--config", default=None)
    p.add_argument("--max-usd", type=float, default=0.10)
    p.add_argument("--drop", default="", help="film numbers to leave out of the report, e.g. 4,17")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    {"run": run, "report": report, "menus": menus, "report-menus": report_menus}[a.cmd](a)


if __name__ == "__main__":
    main()
