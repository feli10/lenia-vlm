"""Clean a GIF target with one standard filter (11-30, ours, agreed with Felix): local contrast, so the real footage reads
like what a MaCE world shows in grey (bright cell edges and inner structure on a dark background) without changing
what is in it. No per-frame fitting, no counts, nothing drawn by hand.

  build (anywhere with scipy; seconds):
    python scripts/gif_target.py build --gif "urchin=RUNS/targets/urchin_2to4.gif" --out RUNS/targets/urchin_2to4_lc.gif
  check (Colab, ~10 min, no search): do the cleaned keyframes carry the 2 -> 4 change more clearly than the raw ones,
    and how do a finished run's worlds score against them?
    python scripts/gif_target.py check --raw "urchin=RUNS/targets/urchin_2to4.gif" --lc RUNS/targets/urchin_2to4_lc.gif \\
           --run RUNS/asal-target-urchin --backend auto
  Then the target search on it: asal_target.py run --target "urchin_lc=RUNS/targets/urchin_2to4_lc.gif" --render grey
  Offline dry run: check ... --fm fake --draws 2

The filter, per frame: grey -> local standard deviation over a Gaussian neighbourhood (sigma 3 px on the 480-px frame:
sqrt(blur(g^2) - blur(g)^2)) -> centre square of the frame -> 224 px -> divided by its 99.5th percentile and clipped,
the rule the world's grey render uses (asal_target.grey_world). Measured 11-30 on the urchin keyframes: mean brightness
0.18 and 59% of the view above 0.1, against 0.13-0.16 and 39-58% for MaCE worlds in grey, so the amount of "mass" in
view is comparable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

TPX = 224
SIGMA = 3.0


def local_contrast(g: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    from scipy import ndimage as ndi
    g = np.asarray(g, np.float64)
    return np.sqrt(np.maximum(ndi.gaussian_filter(g * g, sigma) - ndi.gaussian_filter(g, sigma) ** 2, 0))


def clean(frame: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    """RGB or grey frame (uint8) -> the cleaned 224-px grey frame as RGB uint8."""
    g = np.asarray(Image.fromarray(np.asarray(frame, np.uint8)).convert("L"), np.float32) / 255
    e = local_contrast(g, sigma)
    h, w = e.shape
    s = min(h, w)
    e = e[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    e = np.asarray(Image.fromarray(e.astype(np.float32), mode="F").resize((TPX, TPX), Image.BILINEAR))
    e = np.clip(e / max(float(np.percentile(e, 99.5)), 1e-9), 0, 1)
    return np.repeat((e * 255).astype(np.uint8)[..., None], 3, -1)


def build(a) -> None:
    import embedcheck as EC
    frames = [np.asarray(f) for f in EC.load_frames(EC.parse_gif(a.gif))]
    out = [Image.fromarray(clean(f, a.sigma)) for f in frames]
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(p, save_all=True, append_images=out[1:], duration=120, loop=0)
    m = np.stack([np.asarray(x, np.float32)[..., 0] / 255 for x in out])
    p.with_suffix(".json").write_text(json.dumps({"source": a.gif, "filter": "local standard deviation", "sigma_px": a.sigma,
                                                  "crop": "centre square", "size": TPX, "scale": "99.5th percentile",
                                                  "frames": len(out), "mean_brightness": round(float(m.mean()), 3),
                                                  "area_above_0.1": round(float((m > 0.1).mean()), 3)}, indent=1))
    print(f"{p}: {len(out)} frames; mean brightness {m.mean():.3f}, area above 0.1 {(m > 0.1).mean():.2f}")


def check(a) -> None:
    import asal_target as AT
    import embedcheck as EC
    from lenia import backend
    from lenia.embed import Embedder
    out = Path(a.out) if a.out else Path(a.lc).with_suffix("") / "check"
    out.mkdir(parents=True, exist_ok=True)
    backend.configure(a.backend)
    run_dir = Path(a.run)
    st = json.loads((run_dir / "state.json").read_text())
    s = st["settings"]
    fm = a.fm or s["fm"]
    geno, clip = AT.setup(st, fm)[:2]
    raw_all = [np.asarray(f) for f in EC.load_frames(EC.parse_gif(a.raw))]
    lc_all = [np.asarray(f.convert("RGB")) for f in ImageSequence.Iterator(Image.open(a.lc))]
    idx = [int(round(x)) for x in np.linspace(0, len(lc_all) - 1, s["K"])]          # as asal_target.keyframes
    raw, lc = [AT.styled_target(raw_all[i], "grey") for i in idx], [lc_all[i] for i in idx]
    dino = Embedder("fake" if fm == "fake" else "dinov2_vitb14")

    def emb(m, ims):
        if m == "clip":
            return clip(ims)
        if m == "dino":
            v = dino([Image.fromarray(np.asarray(x, np.uint8)).resize((TPX, TPX)) for x in ims])
        else:
            v = np.stack([np.asarray(Image.fromarray(np.asarray(x, np.uint8)).convert("L").resize((32, 32)), np.float32).ravel()
                          for x in ims])
            v = v - v.mean(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    L = [f"# Cleaned-target check: {Path(a.lc).name} vs raw, and the worlds of {run_dir.name} (fm = {fm}"
         + (", FAKE: placeholders only" if fm == "fake" else "") + ")", "", f"Keyframes: frames {idx}.", "",
         "## 1. The keyframes alone",
         "Off-diagonal = mean similarity between different keyframes (lower = the change is more visible). Frozen = the "
         "best a world showing one keyframe at every step could score (1.00 = perfect copy). Softmax = ASAL's loss "
         "(temperature 0.01) for a perfect copy / that frozen world / the clip played backwards.", "",
         "| model | target | off-diagonal | first 3 vs last 3 | frozen match | softmax: perfect / frozen / backwards |",
         "|---|---|---|---|---|---|"]
    k1 = {}
    for m in ("clip", "dino", "pixels"):
        for name, ims in (("raw (grey)", raw), ("local contrast", lc)):
            Z = emb(m, ims)
            S = Z @ Z.T
            fz = S.mean(1)
            j = int(fz.argmax())
            r = {"off": float(S[~np.eye(len(S), dtype=bool)].mean()), "halves": float(S[:3, 3:].mean()), "frozen": float(fz[j]),
                 "sm": [AT.softmax_loss(Z, Z), AT.softmax_loss(np.tile(Z[j:j + 1], (len(Z), 1)), Z), AT.softmax_loss(Z[::-1], Z)]}
            k1[f"{m}|{name}"] = r
            L.append(f"| {m} | {name} | {r['off']:.2f} | {r['halves']:.2f} | {r['frozen']:.2f} | "
                     + " / ".join(f"{x:.2f}" for x in r["sm"]) + " |")
    worlds = {"start": np.zeros(geno.n), "ES best": np.load(run_dir / "best.npz")["genome"].astype(np.float64)}
    if s.get("random") and (run_dir / "random_best.npz").exists():
        worlds["random best"] = np.load(run_dir / "random_best.npz")["genome"].astype(np.float64)
    rng = np.random.default_rng(a.seed)
    for i in range(a.draws):
        worlds[f"draw {i + 1}"] = rng.normal(0, 0.1, geno.n)
    names, wins = list(worlds), []
    for k in range(0, len(names), a.batch):
        pairs = [geno.express(worlds[n]) for n in names[k:k + a.batch]]
        F = AT.rollout([r for r, _ in pairs], np.stack([w for _, w in pairs]), s["steps"], s["K"], s["size"])
        wins += [[AT.window(x, s["crop"]) for x in f] for f in F]
    L += ["", "## 2. The run's worlds against each target (CLIP; world rendered as grey mass, asal_target --render grey)", "",
          "| target | start | ES best | ES gain | draws: median (range) | ES order gain |", "|---|---|---|---|---|---|"]
    res, sheet = {}, [("raw (grey)", raw), ("local contrast", lc)]
    for name, tg in (("raw (grey)", raw), ("local contrast", lc)):
        zt = clip(tg)
        res[name] = {}
        for n, ws in zip(names, wins):
            ims = [AT.rgb3(AT.grey_world(w)) for w in ws]
            S = zt @ clip(ims).T
            d = float(np.diag(S).mean())
            res[name][n] = {"match": round(d, 4), "order_gain": round(d - float(S[~np.eye(len(S), dtype=bool)].mean()), 4)}
            if name == "raw (grey)" and n in ("start", "ES best"):
                sheet.append((f"world: {n}", ims))
        r = res[name]
        dr = [r[n]["match"] for n in names if n.startswith("draw")]
        L.append(f"| {name} | {r['start']['match']:.3f} | {r['ES best']['match']:.3f} | "
                 f"{r['ES best']['match'] - r['start']['match']:+.3f} | "
                 + (f"{np.median(dr):.3f} ({min(dr):.3f}-{max(dr):.3f})" if dr else "-") + f" | {r['ES best']['order_gain']:+.3f} |")
    AT.strip(sheet, out / "sheet.png", px=112)
    L += ["", "Reading: part 1, lower off-diagonal and first-vs-last, a lower frozen match and a costlier backwards clip mean "
          "the cleaned target carries the division more clearly. Part 2: where existing worlds start from.",
          "", "Pictures: sheet.png (both targets and two worlds in grey)."]
    (out / "check.json").write_text(json.dumps({"keyframes": k1, "worlds": res, "names": names, "fm": fm}, indent=1))
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gif", required=True, help="GIF spec name=path[:crop_top=N] (as embedcheck.py)")
    b.add_argument("--out", required=True, help="the cleaned GIF (a .json with the settings goes beside it)")
    b.add_argument("--sigma", type=float, default=SIGMA)
    c = sub.add_parser("check")
    c.add_argument("--raw", required=True, help="the original GIF spec")
    c.add_argument("--lc", required=True, help="the cleaned GIF from build")
    c.add_argument("--run", required=True, help="a finished asal_target.py run (its worlds are scored)")
    c.add_argument("--out", default=None, help="default: <cleaned GIF without .gif>/check")
    c.add_argument("--draws", type=int, default=8)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--fm", default=None, choices=("real", "fake"))
    c.add_argument("--backend", default=None)
    a = ap.parse_args()
    {"build": build, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
