"""How does a world react to a poke, read by Jev from two still pictures (12-26, ours; Felix labelled the same 60 clips first).
Each world was grown to step 1,500, poked, and run on beside an untouched copy. Pokes: cut in half, a copy of itself placed
beside it, its middle scooped out, its central area scrambled, or fed until it holds four times the matter. Jev sees the two
end pictures side by side and answers the questions Felix answered, by the same rules. It is not told which poke it was.

  python scripts/poke_ask.py ask --dry-run      # what would be asked and the estimated cost; no calls
  python scripts/poke_ask.py ask                # Jev, about 1 to 2 cents; stops at --max-usd (default 0.10)
  python scripts/poke_ask.py ask --judge fake --out /tmp/pa-fake     # offline dry run
  python scripts/poke_ask.py report             # against runs/poke-read/labels.json; no calls

Pictures (runs/poke-read/films.npz): `main`, the framing Felix saw; `shifted`, the same worlds with the picture's border moved to
the emptiest place, a check that the wrapping edge is not what Jev reacts to; `control`, 12 worlds beside a shifted copy of
themselves, where the right answers are known (same kind, about the same number of pieces). 60 + 60 + 12 = 132 requests.
Questions (prompts.POKE_*): kind (same / different) and pieces (more / same / fewer); for scooped worlds also the hole (closed /
open). Each is asked with its options in two orders and the two are averaged; the most probable option is the answer.
Pass, set before the run (ours), on `main`, for "different kind" and for "more pieces" separately: Jev finds >= 75% of those
Felix marked and claims it on <= 10% of the rest; not judged with fewer than 8 on either side. His "can't tell" clips are left
out. The hole is only described. If moving the border changes Jev's answer on more than 6 of 60 clips, that question is not
trusted. For comparison: the free measures in key.json, and two rules that ignore the picture ("different" when it was fed,
"more" when it was cut).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import change_read as CR
from lenia.config import REPO_ROOT, load
from lenia.judge import JEV_USD_PER_TOKEN, AskQuery, Judge, load_env
from lenia.prompts import POKE_ABOUT, POKE_ASK

ROOT = REPO_ROOT / "runs" / "poke-read"
DIGITS = REPO_ROOT / "runs" / "change-read" / "films.npz"   # the panel numbers drawn for change_read.py
SETS = ("main", "shifted", "control")
SIDE = 480                                        # each panel, in pixels (484 is the size validated for Jev's duels)
CLAIM = {"kind": "d", "pieces": "m"}              # the answer each bar is about, in Felix's letters
LETTER = {"same": "s", "different": "d", "more": "m", "about": "e", "fewer": "f", "closed": "h", "open": "o"}


def picture(pair: np.ndarray, digits: np.ndarray) -> np.ndarray:
    big = np.stack([np.asarray(Image.fromarray(x).resize((SIDE, SIDE), Image.BICUBIC)) for x in pair])
    return CR.strip(big, digits, [0, 1])


def questions(hole: bool) -> dict:
    q = {}
    for name, (text, options) in POKE_ASK.items():
        if name != "hole" or hole:
            q[f"{name}_0"] = {"type": "choice", "instructions": text, "criteria": dict(options)}
            q[f"{name}_1"] = {"type": "choice", "instructions": text, "criteria": dict(reversed(list(options.items())))}
    return q


def ask(a) -> None:
    films, key = np.load(ROOT / "films.npz"), json.loads((ROOT / "key.json").read_text())
    digits = np.load(DIGITS)["digits"]
    qs, tags = [], []
    for s in SETS:
        for i, pair in enumerate(films[s]):
            hole = s != "control" and key["clips"][i]["poke"] == "core"
            qs.append(AskQuery(picture(pair, digits), POKE_ABOUT, questions(hole)))
            tags.append((s, i + 1))
    est = sum(q.image.shape[0] * q.image.shape[1] / 18 ** 2 + len(json.dumps(q.questions)) / 4 + len(q.about) / 4 + 80
              for q in qs) * JEV_USD_PER_TOKEN
    print(f"{len(qs)} requests; estimated ${est:.3f} on Jev (cap --max-usd {a.max_usd})", file=sys.stderr)
    if a.dry_run:
        print(json.dumps({"about": POKE_ABOUT, "questions": questions(True)}, indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(a.config)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][a.judge], "est_cost_per_call_usd": est / len(qs), "max_run_usd": a.max_usd}
    judge = Judge(a.judge, jc, out / "ask_cache.sqlite", yes=True)
    res = judge.ask_many(qs, "poke")
    (out / "results.json").write_text(json.dumps({
        "judge": a.judge, "model": judge.model, "snapshots": judge.cache.snapshots(), "spent_usd": judge.cache.total_cost(),
        "answers": [{"set": s, "n": n, "answers": x} for (s, n), x in zip(tags, res)]}, indent=1))
    bad = sum(x is None for x in res)
    print(f"Done: {len(qs) - bad} of {len(qs)} requests answered, spent ${judge.cache.total_cost():.4f}. Saved to {out / 'results.json'}.")


def auc(p, n) -> float:
    p, n = np.array(p, float)[:, None], np.array(n, float)[None]
    return float((p > n).mean() + 0.5 * (p == n).mean()) if p.size and n.size else float("nan")


def report(a) -> None:
    out = Path(a.out)
    res = json.loads((out / "results.json").read_text())
    key, lab = json.loads((ROOT / "key.json").read_text()), json.loads((ROOT / "labels.json").read_text())
    A = {(x["set"], x["n"]): x["answers"] for x in res["answers"] if x["answers"]}

    def prob(s, n, name):                         # option -> probability, averaged over the two option orders
        x = A[(s, n)]
        return {LETTER[o]: (x[f"{name}_0"][o] + x[f"{name}_1"][o]) / 2 for o in x[f"{name}_0"]}

    def top(s, n, name):
        p = prob(s, n, name)
        return max(p, key=p.get)

    clips = {c["n"]: c for c in key["clips"] if all((s, c["n"]) in A for s in SETS[:2])}
    felix = {int(n): dict(zip(("kind", "pieces", "hole"), v)) for n, v in lab["labels"].items()}
    L = [f"# Reactions to a poke, Jev against Felix (poke_ask.py; judge {res['judge']}, model {res['model']}, snapshots "
         f"{res['snapshots']}, spent ${res['spent_usd']:.4f})", "", f"{len(clips)} of {len(key['clips'])} clips have every answer.", "",
         "Ranking: how often a clip Felix marked scores above one he didn't (0.5 guessing, 1 perfect).", ""]
    for name, word, rule in (("kind", "different kind", "feed"), ("pieces", "more pieces", "cut")):
        c0 = CLAIM[name]
        use = [n for n in clips if felix[n][name] not in ("u", "v")]
        pos, neg = [n for n in use if felix[n][name] == c0], [n for n in use if felix[n][name] != c0]
        flips = sum(top("main", n, name) != top("shifted", n, name) for n in clips)
        L += [f"## {word.capitalize()} ({len(pos)} clips yes, {len(neg)} no)", "", "| | found | false claims | ranking | bar |", "|---|---|---|---|---|"]

        def row(label, said, score, ps, ns, bar=False):
            h, f = sum(map(said, ps)), sum(map(said, ns))
            few = min(len(ps), len(ns)) < 8
            v = "" if not bar else "too few to tell" if few else "PASS" if h >= 0.75 * len(ps) and f <= 0.10 * len(ns) else "not passed"
            L.append(f"| {label} | {h}/{len(ps)} | {f}/{len(ns)} | {auc([score(n) for n in ps], [score(n) for n in ns]):.2f} | {v} |")

        jev = {s: (lambda n, s=s: top(s, n, name) == c0, lambda n, s=s: prob(s, n, name)[c0]) for s in SETS[:2]}
        row("**Jev, as Felix saw it**", *jev["main"], pos, neg, True)
        row("Jev, border moved", *jev["shifted"], pos, neg)
        clean = [n for n in use if not clips[n]["at_border"]]
        row("Jev, only clips with nothing at the border", *jev["main"], [n for n in clean if n in pos], [n for n in clean if n in neg])
        no = [n for n in use if clips[n]["poke"] != rule]
        row(f"Jev, without the {rule} clips", *jev["main"], [n for n in no if n in pos], [n for n in no if n in neg])
        row(f"rule: always yes for {rule}", lambda n: clips[n]["poke"] == rule, lambda n: float(clips[n]["poke"] == rule), pos, neg)
        s = [clips[n]["free"][name] for n in neg]
        cut = sorted(s)[-(int(0.10 * len(neg)) + 1)]
        row("free measure (cutoff set on these clips, so flattered)", lambda n: clips[n]["free"][name] > cut, lambda n: clips[n]["free"][name], pos, neg)
        L += ["", f"Moving the border changed Jev's answer on {flips} of {len(clips)} clips"
              + (": more than 6, so this question is not trusted." if flips > 6 else "."), ""]
        L += ["| poke | Felix yes | Jev yes | same answer |", "|---|---|---|---|"]
        for p in ("cut", "meet", "core", "scramble", "feed"):
            q = [n for n in use if clips[n]["poke"] == p]
            L.append(f"| {p} | {sum(n in pos for n in q)}/{len(q)} | {sum(top('main', n, name) == c0 for n in q)}/{len(q)} | "
                     f"{sum((top('main', n, name) == c0) == (n in pos) for n in q)}/{len(q)} |")
        L.append("")
    ctl = [n for s, n in A if s == "control"]
    L += ["## Known answers (a world beside a shifted copy of itself)", "",
          f"Said \"same kind\" on {sum(top('control', n, 'kind') == 's' for n in ctl)} of {len(ctl)} and \"about the same\" pieces on "
          f"{sum(top('control', n, 'pieces') == 'e' for n in ctl)} of {len(ctl)}.", "", "## The hole (scooped worlds, described only)", ""]
    h = [n for n in clips if clips[n]["poke"] == "core" and felix[n]["hole"] in ("h", "o")]
    L += [f"Same answer as Felix on {sum(top('main', n, 'hole') == felix[n]['hole'] for n in h)} of {len(h)} "
          f"(he saw {sum(felix[n]['hole'] == 'o' for n in h)} still open).", "", "## Clip by clip", "",
          "| clip | poke | film | Felix kind, pieces | Jev kind, pieces | P(different) | P(more) |", "|---|---|---|---|---|---|---|"]
    for n, c in clips.items():
        L.append(f"| {n} | {c['poke']} | {c['film']} | {felix[n]['kind']} {felix[n]['pieces']} | {top('main', n, 'kind')} {top('main', n, 'pieces')} | "
                 f"{prob('main', n, 'kind')['d']:.2f} | {prob('main', n, 'pieces')['m']:.2f} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ask", "report"])
    p.add_argument("--out", default=str(ROOT))
    p.add_argument("--judge", default="jev")
    p.add_argument("--config", default=None)
    p.add_argument("--max-usd", type=float, default=0.10)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    {"ask": ask, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
