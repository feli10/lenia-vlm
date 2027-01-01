"""The evolution viewer (ours, 12-31): one web page that shows how every world the longer crowd published came about, generation by generation.

It only reads a finished (or paused) long_crowd.py run: nothing is grown, nothing is asked, no GPU. It writes one file, evolution.html, which opens in any browser
without a connection. In it: the crowd's top worlds (most tastes would choose it, most built on by others, longest line) and, for each, every visit back to its starting
world, with the 8 children of each generation, how well each fits the agent's taste by Jev, which are junk, and which one was chosen.

  python scripts/long_view.py --long runs/long-s1 --out runs/long-view-s1            # about 10 minutes from Drive, a guess
  python scripts/long_view.py --long runs/long-s1 --out runs/long-view-s1 --side random   # the same for random picking (no tastes, so no top rated)

Test: tests/test_long_view.py (a small made-up run)."""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_crowd as LC  # noqa: E402
import taste_read as TR  # noqa: E402
from lenia.prompts import TASTES  # noqa: E402

KID, WAY, FILM = 84, 200, 220                                                # pixels: a child, a chosen child, a film
VISITS, FILMS = 20, 25                                                       # per pack; the page opens a pack when it is needed


def b64(im, **how) -> str:
    b = io.BytesIO()
    im.save(b, "WEBP", method=4, **how)
    return base64.b64encode(b.getvalue()).decode()


def film(frames: np.ndarray, crop: list) -> str:
    fr = [Image.fromarray(TR.tile(f, crop, FILM)) for f in frames]
    return b64(fr[0], save_all=True, append_images=fr[1:], duration=[140] * (len(fr) - 1) + [900], loop=0, quality=40)


def last(R: LC.Run, i: str, px: int) -> np.ndarray:
    return TR.tile(R.moments(i)[-1], R.world[i]["crop"], px)


def facts(R: LC.Run, side: str) -> dict:
    """What the page knows about every visit and every world on the shelf, without pictures."""
    starts = R.shelf[side][:R.a["starts"]]
    done = {n: v for (k, n), v in sorted(R.visit.items()) if k == side and len(v["path"]) == R.a["gens"] + 1}
    kids = {}
    for w in R.world.values():
        if w.get("arm") == side:
            kids.setdefault((w["visit"], w["file"]), []).append(w["id"])
    visits = []
    for n, v in done.items():
        r, rows, t = n // R.a["at_once"], [], v["taste"]
        for g in range(1, R.a["gens"] + 1):
            ids = sorted(kids[n, LC.name(r, g)], key=lambda i: int(i.split("_")[1]))
            fit = [round(100 * R.world[i]["p"][f"t{t}"]) if t is not None and R.world[i]["p"] and R.ok(i) else None for i in ids]
            rows.append({"ids": ids, "fit": fit, "junk": [int(not R.clean(i)) for i in ids], "pick": ids.index(v["path"][g]) if v["path"][g] in ids else -1})
        visits.append({"n": n, "taste": TASTES[t] if t is not None else None, "from": v["path"][0], "gens": rows, "out": v["published"]})
    shelf, made = {}, {v["out"]: v for v in visits if v["out"]}
    for i in [*starts, *made]:
        p = [x for x in R.likes.get(i, {}).values() if x is not None] if side == "crowd" else []
        shelf[i] = {"visit": made[i]["n"] if i in made else None, "root": R.world[i]["root"], "depth": R.world[i]["depth"],
                    "yes": sum(x > .5 for x in p) if p else None, "mean": round(float(np.mean(p)), 4) if p else None, "later": 0}
    for i in made:                                                           # every world on the way gets a point for what was made from it
        j = made[i]["from"]
        while True:
            shelf[j]["later"] += 1
            if j not in made:
                break
            j = made[j]["from"]
    return {"side": side, "asked": len(R.a["tastes"]), "visits": visits, "shelf": shelf}


def order(F: dict) -> list:
    """Films in the order people are likely to open them: top rated first, then the rest, the starts last."""
    return sorted(F["shelf"], key=lambda i: (F["shelf"][i]["visit"] is None, -(F["shelf"][i]["yes"] or 0), -(F["shelf"][i]["mean"] or 0), i))


def packs(R: LC.Run, F: dict):
    """(name, content), one at a time. Visits are taken in order, so that each frames file is read once or twice."""
    V, t0 = F["visits"], time.time()
    for p in range(0, len(V), VISITS):
        some, gens, wide = V[p:p + VISITS], R.a["gens"], R.a["children"]
        kid = np.zeros((len(some) * gens * KID, wide * KID, 3), np.uint8)
        way = np.zeros((len(some) * WAY, gens * WAY, 3), np.uint8)
        for g in range(gens):                                                # one generation after the other: a file holds a whole round's
            for y, v in enumerate(some):
                row = v["gens"][g]
                for x, i in enumerate(row["ids"]):
                    kid[(y * gens + g) * KID:(y * gens + g + 1) * KID, x * KID:(x + 1) * KID] = last(R, i, KID)
                if row["pick"] >= 0:
                    way[y * WAY:(y + 1) * WAY, g * WAY:(g + 1) * WAY] = last(R, row["ids"][row["pick"]], WAY)
        yield f"v{p // VISITS}", {"kids": b64(Image.fromarray(kid), quality=45), "way": b64(Image.fromarray(way), quality=45)}
        print(f"visits {p + len(some)} of {len(V)}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    O = F["films"]
    for p in range(0, len(O), FILMS):
        out = []
        for i in O[p:p + FILMS]:
            f = R.out / "films" / f"{i}.npz"
            out.append(film(np.load(f)["film"] if f.exists() else R.moments(i), R.world[i]["crop"]))
        yield f"f{p // FILMS}", out
        print(f"films {min(p + FILMS, len(O))} of {len(O)}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--long", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", default="crowd", choices=LC.ARMS)
    a = ap.parse_args()
    R, out = LC.Run(Path(a.long)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    F = facts(R, a.side)
    F["films"] = order(F)
    name = "evolution.html" if a.side == "crowd" else f"evolution_{a.side}.html"
    page = (Path(__file__).resolve().parent / "long_view.html").read_text()
    safe = lambda x: json.dumps(x, separators=(",", ":")).replace("</", "<\\/")      # noqa: E731
    with open(out / f"{name}.tmp", "w") as f:
        head, tail = page.split("<!--DATA-->")
        f.write(head + f'<script type="application/json" id="facts">{safe({**F, "per": [VISITS, FILMS], "px": [KID, WAY]})}</script>\n')
        for k, x in packs(R, F):
            f.write(f'<script type="application/json" id="{k}">{safe(x)}</script>\n')
        f.write(tail)
    (out / f"{name}.tmp").replace(out / name)
    print(f"Done: {len(F['visits'])} visits, {(out / name).stat().st_size / 1e6:.0f} MB. Download {out / name} from Drive and open it in a browser.")


if __name__ == "__main__":
    main()
