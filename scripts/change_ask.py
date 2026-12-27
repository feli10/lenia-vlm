"""One yes/no question per behavior, asked of Jev about a world's keyframes (12-26, ours; follows scripts/change_read.py).
With a pick-one menu Jev never said "almost nothing changes", yet it rated that highest on the films where it was true. So
each behavior gets its own question, all in ONE request per picture: the picture is sent and billed once.

  python scripts/change_ask.py ask --dry-run      # what would be asked and the estimated cost; no calls
  python scripts/change_ask.py ask                # Jev, about 4 cents; stops at --max-usd (default 0.15)
  python scripts/change_ask.py ask --judge fake --out /tmp/ca-fake --labels /tmp/x.json     # offline dry run
  python scripts/change_ask.py report             # needs runs/change-read/new40/labels.json (Felix's ticks); no calls

Films: the 30 of change_read.py (hand-picked, one known main change each) and 40 new ones (runs/change-read/new40): drawn at
random (seed 20261228) from the 106 regrown worlds not shown to Felix or Jev: random rules, asal-illum-s1, the seed-1 map.
Each film is sent as five moments and as first and last only, as grown and reversed: 70 x 2 x 2 = 280 requests. Every request
holds 11 yes/no questions (prompts.CHANGE_YESNO) and two pick-one menus, each in two orders, for comparison.
Score of a behavior on a film: the mean of P(yes) as grown and P(yes) for its opposite when reversed.
Felix labels the 40 new films by ticking everything that happens, before anyone sees Jev's answers for them; `ask` prints
nothing about them. Five films come back at the end of his page, to measure how consistent he is.
Methods compared on breaking and joining (five moments), fixed before the run:
  yes/no      the score, with one cutoff for breaks and joins chosen on the 30 old films
  menu        the first menu's pick, as grown (the winner of change_read.py menus)
  short+flip  the short menu's pick, counted only if the reversed film gives the opposite
Pass, set before the run (ours), for each method: of the breaks and joins Felix ticks it finds >= 75%, and it claims one he
did not tick on <= 10% of the rest. With fewer than 8 ticks the test is too small to tell. Added when the labels came in, before
any answer existed: Felix ticked both in 9 of his 13 break/join films, and a pick-one menu can name only one, so the menus
can find at most 13 of his 22 ticks. The fair comparison of all three is per film: does anything break or join? Other behaviors use a cutoff of 0.5
and are only described; nothing is claimed for one with fewer than 5 films.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import change_read as CR
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, AskQuery, Judge, load_env
from lenia.prompts import CHANGE_ABOUT, CHANGE_ASK, CHANGE_MENUS, CHANGE_OPTIONS, CHANGE_READ, CHANGE_YESNO

ROOT = REPO_ROOT / "runs" / "change-read"
SETS = {"old": ROOT, "new": ROOT / "new40"}
VIEWS = {v: CR.VIEWS[v] for v in CR.NAMES[:2]}
MENUS = {"menu": CHANGE_OPTIONS, "short": CHANGE_MENUS["short"]}
OPP = CR.OPPOSITE
BJ = ("breaks", "joins")
SCORED = [b for b in CHANGE_YESNO if b not in ("opens", "closes")]     # holes dropped before the labels came in: no size in
                                                                         # the question, and Felix could not judge it either


def questions(n: int) -> dict:
    q = {f"ask_{b}": {"type": "noul", "instructions": CHANGE_ASK + t} for b, t in CHANGE_YESNO.items()}
    text = CHANGE_READ.replace("{N}", str(n)).replace("{W}", "`world`")
    for name, m in MENUS.items():
        q[f"{name}_0"] = {"type": "choice", "instructions": text, "criteria": dict(m)}
        q[f"{name}_1"] = {"type": "choice", "instructions": text, "criteria": dict(reversed(list(m.items())))}
    return q


def ask(a) -> None:
    qs, tags = [], []
    for s, path in SETS.items():
        key, tiles, digits = CR.films(path)
        for f, k in enumerate(key):
            for v, idx in VIEWS.items():
                for rev in (0, 1):
                    img = CR.strip(tiles[f], digits, [4 - i for i in idx] if rev else idx)
                    qs.append(AskQuery(img, CHANGE_ABOUT.replace("{N}", str(len(idx))), questions(len(idx))))
                    tags.append((s, k["id"], v, rev))
    text = sum(len(json.dumps(x)) for x in questions(5).values()) / 4                       # about 4 characters a token
    est = sum(q.image.shape[0] * q.image.shape[1] / 18 ** 2 + text + 80 for q in qs) * JEV_USD_PER_TOKEN
    print(f"{len(qs)} requests ({len(questions(5))} questions each); estimated ${est:.3f} on Jev (cap --max-usd {a.max_usd})",
          file=sys.stderr)
    if a.dry_run:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / len(qs), "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "ask_cache.sqlite", yes=True)
    res = judge.ask_many(qs, "ask")
    (out / "results_ask.json").write_text(json.dumps({
        "judge": a.judge, "model": judge.model, "snapshots": judge.cache.snapshots(), "spent_usd": judge.cache.total_cost(),
        "answers": [{"set": s, "film": i, "view": v, "reversed": r, "answers": x} for (s, i, v, r), x in zip(tags, res)]}, indent=1))
    bad = sum(x is None for x in res)
    print(f"Done: {len(qs) - bad} of {len(qs)} requests answered, spent ${judge.cache.total_cost():.4f}. Saved to "
          f"{out / 'results_ask.json'}.\nThe answers for the 40 new films stay unread until Felix's labels are in.")


def auc(p, n) -> float:
    p, n = np.array(p)[:, None], np.array(n)[None]
    return float((p > n).mean() + 0.5 * (p == n).mean()) if p.size and n.size else float("nan")


def report(a) -> None:
    out = Path(a.out)
    res = json.loads((out / "results_ask.json").read_text())
    A = {(x["set"], x["film"], x["view"], x["reversed"]): x["answers"] for x in res["answers"] if x["answers"]}
    old, new = (json.loads((SETS[s] / "key.json").read_text()) for s in ("old", "new"))
    lab = json.loads(Path(a.labels).read_text())                                # {"labels": {n: [behaviors]}, "repeats": {n: [...]}}
    L_ = {int(n): set(x) for n, x in lab["labels"].items()}
    skip = [n for n, x in L_.items() if "cant" in x]
    use = [k for k in new if k["n"] in L_ and k["n"] not in skip and all(("new", k["id"], v, r) in A for v in VIEWS for r in (0, 1))]
    score = lambda s, i, v, b: (A[(s, i, v, 0)][f"ask_{b}"] + A[(s, i, v, 1)][f"ask_{OPP[b]}"]) / 2          # noqa: E731

    def picked(s, i, v, r, name):
        m0, m1 = A[(s, i, v, r)][f"{name}_0"], A[(s, i, v, r)][f"{name}_1"]
        return max(m0, key=lambda o: m0[o] + m1[o])

    L = [f"# Yes/no questions per behavior (change_ask.py; judge {res['judge']}, model {res['model']}, snapshots "
         f"{res['snapshots']}, spent ${res['spent_usd']:.4f})", "",
         f"40 new random films; {len(use)} used. Felix couldn't tell on {sorted(skip) or 'none'}.", ""]
    rep = {int(n): set(x) for n, x in lab.get("repeats", {}).items()}
    if rep:
        same = [np.mean([(b in L_[n]) == (b in rep[n]) for b in SCORED]) for n in rep]
        L += [f"Felix's own consistency on {len(rep)} repeated films: {np.mean(same):.0%} of ticks the same; breaks/joins the same "
              f"on {sum(all((b in L_[n]) == (b in rep[n]) for b in BJ) for n in rep)} of {len(rep)}.", ""]
    L += ["## Breaking and joining", "", "| method | view | found | false claims | bar |", "|---|---|---|---|---|"]
    pos = [(k, b) for k in use for b in BJ if b in L_[k["n"]]]
    neg = [(k, b) for k in use for b in BJ if b not in L_[k["n"]]]
    fpos, fneg = [k for k in use if L_[k["n"]] & set(BJ)], [k for k in use if not L_[k["n"]] & set(BJ)]
    film_rows = []
    for v in VIEWS:
        op = [score("old", k["id"], v, b) for k in old for b in BJ if b == k["answer"][0]]
        on = [score("old", k["id"], v, b) for k in old for b in BJ if k["answer"][0] not in BJ and k["n"] != 14]
        cut = max(np.arange(0.05, 0.96, 0.01), key=lambda t: np.mean(np.array(op) >= t) - np.mean(np.array(on) >= t))
        said = {f"yes/no (cutoff {cut:.2f})": lambda k, b: score("new", k["id"], v, b) >= cut,
                "menu": lambda k, b: picked("new", k["id"], v, 0, "menu") == b,
                "short+flip": lambda k, b: picked("new", k["id"], v, 0, "short") == b and picked("new", k["id"], v, 1, "short") == OPP[b]}
        for name, f in said.items():
            hit, fa = sum(f(k, b) for k, b in pos), sum(f(k, b) for k, b in neg)
            bar = ("too few to tell" if len(pos) < 8 else "PASS" if hit >= 0.75 * len(pos) and fa <= 0.10 * len(neg) else "not passed")
            L.append(f"| {name} | {v} | {hit}/{len(pos)} | {fa}/{len(neg)} | {bar if v == 'five moments' else '(' + bar + ')'} |")
            fh, ff = sum(f(k, "breaks") or f(k, "joins") for k in fpos), sum(f(k, "breaks") or f(k, "joins") for k in fneg)
            bar = "PASS" if fh >= 0.75 * len(fpos) and ff <= 0.10 * len(fneg) else "not passed"
            film_rows.append(f"| {name} | {v} | {fh}/{len(fpos)} | {ff}/{len(fneg)} | {bar if v == 'five moments' else '(' + bar + ')'} |")
    L += ["", "The bar is judged on five moments. A menu can name only one of the two, so it can find at most "
          f"{sum(bool(L_[k['n']] & set(BJ)) for k in use)} here.", "", "## Does anything break or join? (per film, fair to all three)", "",
          "| method | view | found | false claims | bar |", "|---|---|---|---|---|"] + film_rows
    L += ["", "## Every behavior (yes/no, cutoff 0.5 except breaks and joins as above)", "",
          "Ranking: how often a film with the behavior scores above one without it (0.5 guessing, 1 perfect).", "",
          "| behavior | films Felix ticked | view | found | false claims | ranking |", "|---|---|---|---|---|---|"]
    for b in SCORED:
        for v in VIEWS:
            p = [score("new", k["id"], v, b) for k in use if b in L_[k["n"]]]
            n = [score("new", k["id"], v, b) for k in use if b not in L_[k["n"]]]
            L.append(f"| {b} | {len(p)} | {v} | {sum(x >= 0.5 for x in p)}/{len(p)} | {sum(x >= 0.5 for x in n)}/{len(n)} | "
                     f"{auc(p, n):.2f}{' (few)' if len(p) < 5 else ''} |")
    L += ["", "## Film by film (five moments; yes/no scores of 0.5 or more, highest first)", "", "| # | film | Felix | Jev |", "|---|---|---|---|"]
    for k in use:
        sc = sorted(((score("new", k["id"], "five moments", b), b) for b in SCORED), reverse=True)
        L.append(f"| {k['n']} | {k['id']} | {', '.join(b for b in SCORED + ['other'] if b in L_[k['n']]) or 'nothing ticked'} | "
                 f"{', '.join(f'{b} {x:.2f}' for x, b in sc if x >= 0.5) or 'none above 0.5'} |")
    (out / "report_ask.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ask", "report"])
    p.add_argument("--out", default=str(ROOT / "new40"))
    p.add_argument("--labels", default=str(ROOT / "new40" / "labels.json"))
    p.add_argument("--judge", default="jev")
    p.add_argument("--config", default=None)
    p.add_argument("--max-usd", type=float, default=0.15)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    {"ask": ask, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
