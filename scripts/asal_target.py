"""ASAL's supervised target search on MaCE-Lenia, with frames of a real GIF as the targets (11-24): the baseline for
the GIF-mimicry project (project doc "Target candidates - real biological GIFs"; plan agreed 11-21).

In three sentences: ASAL's target search (Kumar et al. 2024, Eq. 2) asks Sep-CMA-ES for genomes that make a world
whose K evenly spaced frames match K targets in CLIP space. Here the targets are K keyframes of a GIF (ASAL used text
prompts), the world is MaCE-Lenia, and everything else is copied from github.com/SakanaAI/asal (main_opt.py,
asal_metrics.py, rollout.py, substrates/lenia.py; commit 677ba0e, read 11-24) and from evosax 0.1.6, the version ASAL
pins. A random-search control (ASAL's own random-genome sampler) runs alongside on the same budget.

  python scripts/asal_target.py run  --out RUNS/asal-target-urchin --target "urchin=RUNS/targets/urchin_2to4.gif" \\
         --center RUNS/asal-illum-s1:i0004_09 --backend auto                     # Colab, ~6-8 h on a T4 (resumes)
  python scripts/asal_target.py eval --out RUNS/asal-target-urchin --backend auto  # Colab, ~10 min
  python scripts/asal_target.py escheck                                          # Colab: our Sep-CMA-ES vs evosax 0.1.6
  Offline dry run (no PyTorch): run --out ~/at-dry --target "urchin=RUNS/targets/urchin_2to4.gif"
      --center RUNS/asal-illum-s1:i0004_09 --fm fake --size 64 --steps 60 --pop 4 --iters 3 --random 4 --ckpt 2
      then eval --out ~/at-dry --fm fake

COPIED FROM ASAL (main_opt.py defaults unless said otherwise):
  objective   asal_metrics.calc_supervised_target_score: loss = -mean_k <z_target_k, z_world_k>, unit CLIP vectors,
              with image targets in place of text prompts (z_txt -> CLIP image embeddings of the keyframes).
  frames      rollout.py time_sampling=(K, True): K states at the ends of K equal chunks (t = T/K, 2T/K, ..., T),
              rendered at 224 px. coef_softmax = coef_oe = 0 (their defaults), bs = 1 (MaCE has no randomness).
  CLIP        foundation_models/clip.py: openai/clip-vit-base-patch32, image squashed to 224x224 (bilinear, no
              centre crop), normalised with CLIP's mean and std, image features unit-normalised. Theirs is the Flax
              model; this is the PyTorch model with the same weights.
  genome      substrates/lenia.py: the dynamics (growth centre m, width s, weight h of every kernel) and the starting
              pattern, each as an offset in inverse-sigmoid space from a known world: value = sigmoid(logit(base) +
              offset), base clipped to [1e-6, 1-1e-6]; dynamics offsets clipped to [-1, 1] (clip1 = 1), pattern
              offsets unclipped (clip2 = inf). Kernel shapes (rings b, radius r), R, T are not in the genome. As
              in ASAL, cells at exactly 0 sit at logit -13.8 and stay empty at sigma 0.1, so the pattern can
              reshape but not spread.
  optimiser   evosax 0.1.6 Sep_CMA_ES(popsize=16, sigma_init=0.1), mean starting at offset 0 (the known world),
              1,000 iterations (16,000 simulations); the result is es_state.best_member, the best genome ever
              evaluated. Ported to numpy line for line (class SepCMAES; `escheck` compares it with evosax). Port note:
              in 0.1.6, tell() never recomputes D from C (diag_eigen_decomp returns the old D), so sampling stays
              isotropic with only the global step size adapting. That is what ASAL ran, so it is kept.
  random      substrate.default_params: offsets ~ N(0, 0.1^2) per dimension, i.e. ASAL's random genome.
  softmax     --coef-softmax (default 0, as main_opt.py): adds asal_metrics.calc_supervised_target_softmax_score
              (temperature 0.01), which their comment calls "not part of the original ASAL": it pays only when frame k
              matches keyframe k better than the other keyframes. Their notebook's temporal example uses 0.1.
  Softmax arm (11-28):  run --out RUNS/asal-target-urchin-sm ... --coef-softmax 0.1 --random 0
  Greymatch arm (11-30, ours): run --out RUNS/asal-target-urchin-gm ... --render greymatch: the world's total mass in
      grey, its grey levels remapped to the six keyframes' pooled histogram, against the keyframes in grey, so the
      search cannot buy score with palette (render check: two-thirds of the rgb run's gain was colour). eval then
      scores every model in that render; rendercheck --run gives the rgb view for comparison with the baseline.
  MSE arm (12-01, ours, Tim's question: is CLIP the right yardstick for recreating?): run ... --objective mse
      --render grey on the cleaned target: pixel-wise squared error at 64 px between the world's grey mass and each
      keyframe, at the keyframe times, fixed position and orientation. The loss Growing NCA uses (Mordvintsev et al.
      2020: reduce_mean(square(rgba - target)) at the final step); here at 6 times and optimised with Sep-CMA-ES.
  Normalised-MSE arm (12-01, ours): --objective nmse. The plain-MSE run (14h) found the blur shortcut: a dim haze
      at the target's average brightness plus a small bright core (MSE 0.024, below a uniform fog's 0.027, no
      division). Standardising both images (minus mean, divided by standard deviation) makes the loss 2 x (1 -
      pixel correlation): a uniform haze scores 2.0, like an unrelated image, so only structure in the right place helps.
  Normalised MSE + order arm (12-02, ours): --objective nmse --coef-softmax 1 --temp-softmax 0.1. The NMSE run (14i)
      found one static cell-shaped mass (NMSE 1.11, no division): nothing in the loss asks the world to change. This
      adds ASAL's softmax term with pixels in place of CLIP: each frame, grey at 64 px and standardised, is a unit
      vector (pixel_vectors), so the dot products are pixel correlations and softmax_loss runs unchanged. A static
      world scores at least log(6)/2 on it whatever it looks like. Temperature 0.1 puts the pixel term on the scale
      ASAL's 0.01 gives the CLIP term (a perfect copy 0.19 here vs about 0.15 there; a frozen keyframe 2.8-3.1 vs
      about 3.0); coef 1 because both terms then span about 0 (perfect) to 2-3 (static or unrelated). Both are ours.
  Render check (11-28, ours): rendercheck --run RUNS/asal-target-urchin --backend auto   # Colab, ~10 min; no search.
      Re-scores finished worlds with colour removed (grey, grey + histogram matched to the keyframes, edges) and with
      channel order averaged out; dry run: rendercheck --run ~/at-dry/run --fm fake --draws 2

CHANGED FOR MACE, AND WHY:
  substrate   MaCE-Lenia (9 kernels, 3 channels, 160 x 160, R 13) instead of LeniaBreeder Lenia: the domain of the
              project. Genome: 27 dynamics numbers (m, s, h x 9) + the 39 x 39 x 3 starting patch (4,590 numbers;
              ASAL's Lenia has 45 + 32 x 32 x 3 = 3,117). MaCE's beta, like ASAL's T, is held fixed.
  known world ASAL starts from Chan's 5N7KKM creature. Ours: --center, a world from the illumination run; default
              i0004_09, the closest CLIP match to the urchin clip among 512 (doc "Embedding check on first targets",
              11-24), with the fixed start every MaCE world grows from (smooth noise, seed 0, 3R wide).
  rollout     --steps 2,700 (our standard 1,500 + 1,200) instead of their Lenia's 256: MaCE moves about one cell per
              step, and divisions in our runs take hundreds of steps. Substrate default, as in ASAL.
  render      ASAL shows a 64 x 64 window of the 128 world centred on the centre of mass, channels as RGB, nearest-
              upscaled to 224. Same here with an 80 x 80 window (half our 160 world), centred by circular mean on
              the torus; channels as RGB (lenia.render.colorize), scaled by the window's 99.5th percentile because
              MaCE values exceed 1 (Chan Lenia is clipped to [0, 1]).
  targets     --keyframes K (default 6) GIF frames, evenly spaced over the clip (first and last included).
  Jev arm (12-10, ours; prompt replicate_target_v1 approved by Felix): run ... --objective jev --random 0 --ref "urchin=RUNS/
      targets/urchin_2to4.gif". No CLIP in the loop: each iteration, every ES candidate is compared with the incumbent
      (the best world so far, at first the start world) by Jev, shown three filmstrips: the clip as filmed (--ref, 6
      keyframes, 2 x 3) and the two worlds' 6 keyframe tiles in the run's render. Both orders; the loss is 1 - P(candidate
      is further along replicating the clip). Sep-CMA-ES uses only the ranking within an iteration, so a duel against a
      moving incumbent is enough; a candidate with P > 0.5 becomes the incumbent (best.npz). ~32 calls per iteration
      (~$0.004); --max-usd caps the run (stops cleanly; paid answers are cached, so a resume re-asks nothing). jevcheck
      (no GPU) checks the judge first: clip vs start world, clip forward vs backward, pairs of earlier runs' best worlds.
      Dry run: run ... --objective jev --random 0 --judge fake (with the usual --fm fake --size 64 ... settings).
OURS (not in ASAL): the random control run in the same batches, the eval command (held-out DINOv2 and pixel similarity,
an order check, persistence past the clip, films).

Outputs in --out: state.json (settings, progress), es.npz (optimiser state), log.csv (one row per iteration),
best.npz / random_best.npz (genome, loss, keyframe tiles), strip.png (targets / start / best / random best), and from
`eval`: eval.json, report.md, persist.png, films/*.gif.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLIP_MODEL = "openai/clip-vit-base-patch32"
TPX = 224


# ---------- Sep-CMA-ES, evosax 0.1.6, ported to numpy ----------

class SepCMAES:
    """evosax 0.1.6 Sep_CMA_ES with default params, elite_ratio 0.5, mean_decay 0, no fitness shaping, minimising.
    Every formula below is theirs (strategies/sep_cma_es.py, strategy.py, utils/helpers.py, utils/eigen_decomp.py)."""

    KEYS = ("p_sigma", "p_c", "C", "D", "mean", "sigma", "sigma_scale", "best_member", "best_fitness", "gen_counter")

    def __init__(self, popsize: int, num_dims: int, sigma_init: float, elite_ratio: float = 0.5):
        self.popsize, self.n = popsize, num_dims
        self.elite = max(1, int(popsize * elite_ratio))
        wp = np.array([np.log(self.elite + 1) - np.log(i + 1) for i in range(self.elite)])
        self.weights = wp / wp.sum()
        self.weights_truncated = np.zeros(popsize)
        self.weights_truncated[:self.elite] = self.weights
        mds = min(num_dims, 40000)                                   # their max_dims_sq (not squared)
        mu_eff = 1 / np.sum(self.weights ** 2)
        c_1 = 2 / ((mds + 1.3) ** 2 + mu_eff)
        c_mu_full = 2 / mu_eff / ((mds + np.sqrt(2)) ** 2) + (1 - 1 / mu_eff) * min(1, (2 * mu_eff - 1) / ((mds + 2) ** 2 + mu_eff))
        self.p = dict(mu_eff=mu_eff, c_1=c_1, c_mu=(num_dims + 2) / 3 * c_mu_full,
                      c_sigma=(mu_eff + 2) / (num_dims + mu_eff + 3), c_c=4 / (num_dims + 4), c_m=1.0)
        self.p["d_sigma"] = 1 + 2 * max(0, np.sqrt((mu_eff - 1) / (num_dims + 1)) - 1) + self.p["c_sigma"]
        self.p["chi_n"] = np.sqrt(num_dims) * (1.0 - 1.0 / (4.0 * num_dims) + 1.0 / (21.0 * mds ** 2))
        self.s = dict(p_sigma=np.zeros(num_dims), p_c=np.zeros(num_dims), C=np.ones(num_dims), D=np.ones(num_dims),
                      mean=np.zeros(num_dims), sigma=np.ones(num_dims) * sigma_init, sigma_scale=float(sigma_init),
                      best_member=np.zeros(num_dims), best_fitness=float(np.finfo(np.float32).max), gen_counter=0)

    def ask(self, rng) -> np.ndarray:
        z = rng.standard_normal((self.n, self.popsize))
        return self.s["mean"] + self.s["sigma_scale"] * (self.s["D"][:, None] * z).T

    def tell(self, x: np.ndarray, fitness: np.ndarray) -> None:
        s, p = self.s, self.p
        order = np.argsort(fitness, kind="stable")
        x_k = x[order]
        y_k = (x_k - s["mean"]) / s["sigma"]
        y_w = (y_k.T * self.weights_truncated).sum(1)
        mean = s["mean"] + p["c_m"] * s["sigma"] * y_w
        D = s["D"]                                                    # diag_eigen_decomp(C, D) returns D as is
        p_sigma = (1 - p["c_sigma"]) * s["p_sigma"] + np.sqrt(p["c_sigma"] * (2 - p["c_sigma"]) * p["mu_eff"]) * (y_w / D)
        gen = s["gen_counter"] + 1
        norm_ps = np.linalg.norm(p_sigma)
        h_sigma = 1.0 * (norm_ps / np.sqrt(1 - (1 - p["c_sigma"]) ** (2 * gen)) < (1.4 + 2 / (self.n + 1)) * p["chi_n"])
        p_c = (1 - p["c_c"]) * s["p_c"] + h_sigma * np.sqrt(p["c_c"] * (2 - p["c_c"]) * p["mu_eff"]) * y_w
        delta_h = (1 - h_sigma) * p["c_c"] * (2 - p["c_c"])
        rank_mu = sum(w * y ** 2 for w, y in zip(self.weights, y_k))
        C = ((1 + p["c_1"] * delta_h - p["c_1"] - p["c_mu"] * self.weights.sum()) * s["C"]
             + p["c_1"] * p_c ** 2 + p["c_mu"] * rank_mu)
        sigma_scale = s["sigma_scale"] * np.exp((p["c_sigma"] / p["d_sigma"]) * (norm_ps / p["chi_n"] - 1))
        i = int(np.argmin(fitness))
        if fitness[i] < s["best_fitness"]:
            s["best_fitness"], s["best_member"] = float(fitness[i]), x[i].copy()
        s.update(mean=mean, p_sigma=p_sigma, C=C, D=D, p_c=p_c, sigma_scale=float(sigma_scale),
                 sigma=sigma_scale * D, gen_counter=gen)

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **{k: np.asarray(self.s[k]) for k in self.KEYS})
        tmp.replace(path)

    def load(self, path: Path) -> None:
        d = np.load(path)
        for k in self.KEYS:
            v = d[k]
            self.s[k] = v if v.ndim else (int(v) if k == "gen_counter" else float(v))


# ---------- the genome (ASAL substrates/lenia.py, on MaCE) ----------

def logit(x):
    x = np.clip(np.asarray(x, np.float64), 1e-6, 1 - 1e-6)
    return np.log(x) - np.log1p(-x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Genome:
    """offsets (n,) -> (rule, starting world). Base: the --center world's m, s, h per kernel and the fixed start patch."""

    def __init__(self, rule, size: int, R: float, start_seed: int, clip1: float = 1.0):
        from lenia import seeds
        self.rule, self.size, self.clip1 = rule, size, clip1
        n = max(4, int(round(3.0 * R)))                              # seeds.smooth_noise's patch width at size_r=3
        self.patch = seeds.smooth_noise(R, (n, n), 3, seed=start_seed, size_r=3.0)   # (3, n, n), the fixed start
        k = rule.kernels
        self.base_dyn = logit(np.array([[x.m for x in k], [x.s for x in k], [x.h for x in k]]).ravel())
        self.base_init = logit(self.patch.ravel())
        self.n_dyn = self.base_dyn.size
        self.n = self.n_dyn + self.base_init.size

    def express(self, g: np.ndarray):
        import copy
        from lenia.sim import place
        dyn = sigmoid(self.base_dyn + np.clip(g[:self.n_dyn], -self.clip1, self.clip1)).reshape(3, -1)
        cells = sigmoid(self.base_init + g[self.n_dyn:]).reshape(self.patch.shape)
        r = copy.deepcopy(self.rule)
        for i, kk in enumerate(r.kernels):
            kk.m, kk.s, kk.h = float(dyn[0, i]), float(dyn[1, i]), float(dyn[2, i])
        return r, place(cells.astype(np.float32), (self.size, self.size), 3)


# ---------- rollout, render, embed ----------

def view(A: np.ndarray, crop: int) -> np.ndarray:
    """(C, H, W) -> (224, 224, 3) uint8: a crop x crop window centred on the centre of mass (circular mean on the
    torus), channels as RGB scaled by the window's 99.5th percentile, nearest-upscaled (ASAL's render_state)."""
    from lenia import render
    m = A.sum(0)
    H, W = m.shape
    tot = max(float(m.sum()), 1e-12)

    def centre(w, n):
        th = 2 * np.pi * np.arange(n) / n
        return int(round((np.angle((w * np.exp(1j * th)).sum() / tot) % (2 * np.pi)) * n / (2 * np.pi))) % n

    cy, cx = centre(m.sum(1), H), centre(m.sum(0), W)
    A = np.roll(A, (H // 2 - cy, W // 2 - cx), axis=(-2, -1))
    y0, x0 = H // 2 - crop // 2, W // 2 - crop // 2
    win = A[:, y0:y0 + crop, x0:x0 + crop]
    scale = max(float(np.percentile(win, 99.5)), 1e-6)
    return np.asarray(Image.fromarray(render.colorize(np.clip(win / scale, 0, 1))).resize((TPX, TPX), Image.NEAREST))


def rollout(rules: list, worlds: np.ndarray, steps: int, K: int, size: int, upto: int | None = None) -> np.ndarray:
    """Run one batch; return the states at chunk ends t = c, 2c, ... (c = steps // K) up to `upto` (default steps):
    (B, n_samples, C, H, W). rollout.py's time_sampling=(K, True)."""
    from lenia import backend
    c = steps // K
    keep = set(range(c, (upto or steps) + 1, c))
    b = backend.make_batch(rules, (size, size))
    A = backend.to_device(worlds)
    out = []
    for t in range(1, max(keep) + 1):
        A = b.step(A)
        if t in keep:
            out.append(backend.to_numpy(A).copy())
    return np.stack(out, 1)


class AsalClip:
    """foundation_models/clip.py's embed_img in PyTorch; fm='fake': a fixed random projection of 8x8 colour thumbnails."""

    def __init__(self, fm: str):
        self.fake = fm == "fake"
        if self.fake:
            self.P = np.random.default_rng(0).normal(size=(192, 64))
            return
        import torch
        from transformers import CLIPImageProcessor, CLIPModel
        from lenia.embed import _device
        self.torch, self.dev = torch, _device()
        self.m = CLIPModel.from_pretrained(CLIP_MODEL).to(self.dev).eval()
        pr = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
        self.mean = torch.tensor(pr.image_mean).view(1, 3, 1, 1).to(self.dev)
        self.std = torch.tensor(pr.image_std).view(1, 3, 1, 1).to(self.dev)

    def __call__(self, imgs: list, batch: int = 64) -> np.ndarray:
        sq = [np.asarray(Image.fromarray(np.asarray(im, np.uint8)).resize((TPX, TPX), Image.BILINEAR)) if
              np.asarray(im).shape[:2] != (TPX, TPX) else np.asarray(im, np.uint8) for im in imgs]
        if self.fake:
            v = np.stack([np.asarray(Image.fromarray(x).resize((8, 8), Image.BILINEAR), np.float32).ravel() / 255
                          for x in sq]) @ self.P
        else:
            out = []
            for k in range(0, len(sq), batch):
                x = self.torch.from_numpy(np.stack(sq[k:k + batch]).astype(np.float32) / 255).permute(0, 3, 1, 2).to(self.dev)
                with self.torch.no_grad():                 # towers + projection (get_image_features changed in transformers 5)
                    po = self.m.vision_model(pixel_values=(x - self.mean) / self.std).pooler_output
                    out.append(self.m.visual_projection(po).float().cpu().numpy())
            v = np.concatenate(out)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def target_loss(z: np.ndarray, zt: np.ndarray) -> float:
    """asal_metrics.calc_supervised_target_score with image targets: z (T, D) world frames, zt (T2, D) targets."""
    T, T2 = len(z), len(zt)
    assert T % T2 == 0
    zt = np.tile(zt, (T // T2, 1))
    return float(-np.diag(zt @ z.T).mean())


def softmax_loss(z: np.ndarray, zt: np.ndarray, temp: float = 0.01) -> float:
    """asal_metrics.calc_supervised_target_softmax_score ("not part of the original ASAL", their comment): frame k must
    match keyframe k better than the other keyframes (rows) and better than the other frames (columns). Same maths
    as theirs, written with log-sum-exp instead of log(softmax) for numerical safety."""
    T, T2 = len(z), len(zt)
    assert T % T2 == 0
    S = np.tile(zt, (T // T2, 1)) @ z.T / temp
    d = np.diag(S)
    l1 = -(d - (S.max(1) + np.log(np.exp(S - S.max(1, keepdims=True)).sum(1))))
    l2 = -(d - (S.max(0) + np.log(np.exp(S - S.max(0, keepdims=True)).sum(0))))
    return float((l1.mean() + l2.mean()) / 2)


MSE_PX = 64     # --objective mse: both images in grey at 64 px (at 224 px MSE mostly measures grain and exact pixel positions)


def grey_px(im: np.ndarray, px: int = MSE_PX) -> np.ndarray:
    """An RGB view (224 px) -> grey in [0, 1] at px x px (PIL's bilinear resize averages when it shrinks)."""
    return np.asarray(Image.fromarray(np.asarray(im, np.uint8)).convert("L").resize((px, px), Image.BILINEAR),
                      np.float32) / 255


def mse_loss(ims: list, tg: np.ndarray) -> float:
    """Pixel-wise squared error, averaged over pixels and the K keyframes (Growing NCA's loss, Mordvintsev et al.
    2020, applied at each keyframe time): world frame k against keyframe k, fixed position and orientation."""
    return float(np.mean([np.mean((grey_px(im) - t) ** 2) for im, t in zip(ims, tg)]))


def standardise(g: np.ndarray) -> np.ndarray:
    """Subtract the image's mean, divide by its standard deviation (a flat image stays 0)."""
    return (g - g.mean()) / max(float(g.std()), 1e-6)


def nmse_loss(ims: list, tg: np.ndarray) -> float:
    """Normalised MSE (12-01, ours, after the plain-MSE run found the blur shortcut): the squared error between the two
    images after standardising both, written as 2 x (1 - pixel correlation), the same for any image with contrast. A
    flat image has no correlation with anything (0), so a uniform haze scores 2.0 like an unrelated image; only
    structure in the right place scores below. tg: the keyframes already standardised."""
    return float(np.mean([2 * (1 - np.mean(standardise(grey_px(im)) * t)) for im, t in zip(ims, tg)]))


PIXEL_TEMP = 0.1   # eval reports the pixel softmax loss at this temperature (see the order arm in the docstring)


def pixel_vectors(ims: list) -> np.ndarray:
    """K views -> (K, 4096) unit vectors: grey at 64 px, standardised, divided by 64 (= sqrt of the pixel count), so
    the dot product of two is their pixel correlation. A flat image is the zero vector (correlation 0 with anything)."""
    return np.stack([standardise(grey_px(im)).ravel() / MSE_PX for im in ims])


def objective(ims: list, s: dict, zt: np.ndarray, clip) -> tuple[float, float, float]:
    """The run's loss for one world's K views: (total, main part, softmax part). --objective clip (default, every run
    before 12-01): ASAL's CLIP loss (+ softmax); mse: mse_loss against the keyframes in grey at 64 px; nmse: nmse_loss,
    + coef_softmax x ASAL's softmax loss on pixel vectors when coef_softmax is set (12-02)."""
    if s.get("objective") == "jev":                                # scored by duels in run() (jev_losses)
        return 0.0, 0.0, 0.0
    if s.get("objective", "clip") in ("mse", "nmse"):
        m = (mse_loss if s["objective"] == "mse" else nmse_loss)(ims, zt)
        c = s.get("coef_softmax", 0.0)
        if s["objective"] == "nmse" and c:                         # zt: the standardised keyframes (K, 64, 64)
            ls = softmax_loss(pixel_vectors(ims), zt.reshape(len(zt), -1) / MSE_PX, s.get("temp_softmax", 0.01))
            return m + c * ls, m, ls
        return m, m, 0.0
    return total_loss(clip(ims), zt, s)


def total_loss(z: np.ndarray, zt: np.ndarray, s: dict) -> tuple[float, float, float]:
    """main_opt.py: loss = coef_prompt * prompt loss + coef_softmax * softmax loss (coef_prompt = 1, coef_oe = 0).
    Runs started before 11-28 have no coef_softmax in their settings: 0, i.e. the prompt loss alone."""
    lp = target_loss(z, zt)
    c = s.get("coef_softmax", 0.0)
    ls = softmax_loss(z, zt, s.get("temp_softmax", 0.01)) if c else 0.0
    return lp + c * ls, lp, ls


# ---------- setup shared by run and eval ----------

def load_center(spec: str, a) -> tuple:
    """'DIR:ID' (a run folder with members.jsonl, and state.json for size, R and start seed) or a rule .json."""
    from lenia.sim import Rule
    p = Path(spec)
    if p.suffix == ".json" and p.exists():
        return Rule.from_dict(json.loads(p.read_text())), {"size": a.size or 160, "R": 13, "start_seed": 0}, p.stem
    d, _, wid = spec.rpartition(":")
    d = Path(d)
    rule = None
    for line in open(d / "members.jsonl"):
        x = json.loads(line)
        if x["id"] == wid:
            rule = x["rule"]                                     # a repeated id rewrites the same rule: keep the last
    if rule is None:
        sys.exit(f"{wid} not in {d / 'members.jsonl'}")
    st = json.loads((d / "state.json").read_text())["settings"]
    return Rule.from_dict(rule), {k: st[k] for k in ("size", "R", "start_seed")}, wid


def keyframes(target: str, K: int) -> tuple[list, list]:
    import embedcheck as EC
    frames = EC.load_frames(EC.parse_gif(target))
    idx = [int(round(x)) for x in np.linspace(0, len(frames) - 1, K)]
    return [np.asarray(frames[i]) for i in idx], idx


def setup(st: dict, fm: str):
    from lenia.sim import Rule
    s = st["settings"]
    geno = Genome(Rule.from_dict(st["center_rule"]), s["size"], s["R"], s["start_seed"], s["clip1"])
    clip = AsalClip(fm)
    kf, _ = keyframes(st["args"]["target"], s["K"])
    rw, tf = renderer(s, kf)
    if s.get("objective") == "jev":                               # the judge sees filmstrips (jev_setup)
        return geno, clip, kf, None, rw, tf
    if s.get("objective", "clip") == "mse":                       # the keyframes in grey at 64 px
        return geno, clip, kf, np.stack([grey_px(tf(im)) for im in kf]), rw, tf
    if s.get("objective", "clip") == "nmse":                      # ... and standardised
        return geno, clip, kf, np.stack([standardise(grey_px(tf(im))) for im in kf]), rw, tf
    return geno, clip, kf, clip([tf(im) for im in kf]), rw, tf


def renderer(s: dict, kf: list) -> tuple:
    """(world state -> 224-px image, GIF frame -> image) for the run's --render. rgb (ASAL's way, and every run before
    11-30): view() and the raw frame. grey / greymatch / edges (ours, 11-30, after the render check): the rendercheck
    styles on both sides; greymatch remaps the world's grey levels to the six keyframes' pooled histogram."""
    r = s.get("render", "rgb")
    if r == "rgb":
        return (lambda A: view(A, s["crop"])), (lambda im: im)
    ref = np.sort(np.concatenate([grey_target(im).ravel() for im in kf]))
    return (lambda A: styled_world(window(A, s["crop"]), r, ref)[0]), (lambda im: styled_target(im, r))


def evaluate(G: np.ndarray, geno: Genome, clip: AsalClip, zt: np.ndarray, s: dict, batch: int, rw) -> tuple:
    """Genomes (B, n) -> losses (B, 3: total, prompt, softmax), keyframe tiles (B, K, 224, 224, 3)."""
    losses, tiles = [], []
    for k in range(0, len(G), batch):
        pairs = [geno.express(g) for g in G[k:k + batch]]
        F = rollout([r for r, _ in pairs], np.stack([w for _, w in pairs]), s["steps"], s["K"], s["size"])
        for f in F:
            t = [rw(x) for x in f]
            losses.append(objective(t, s, zt, clip))
            tiles.append(np.stack(t))
    return np.array(losses), np.stack(tiles)


def outlines(A: np.ndarray, R: float) -> int:
    """Separate bodies by their outline (11-28): total mass blurred by R/2 cells, cells above 10% of its 99.5th
    percentile, torus components of at least (R/2)^2 cells. mace_qd.n_bodies counts the bright spots inside a body
    too (the urchin run's ES best: one body, 1-6 'bodies'); this counts only what is separated by empty space."""
    from lenia import seeds
    m = seeds._blur(A.sum(0).astype(np.float64), R / 2)
    mask = m > 0.1 * max(float(np.percentile(m, 99.5)), 1e-9)
    if not mask.any():
        return 0
    from lenia.mace import bodies
    lab = bodies(mask)
    _, area = np.unique(lab[mask], return_counts=True)
    return int((area >= (R / 2) ** 2).sum())


def strip(rows: list, path: Path, px: int = 112) -> None:
    """rows: [(label, [images])] -> one PNG, a labelled row per entry."""
    lab = 150
    n = max(len(r[1]) for r in rows)
    W, H = lab + n * (px + 4), len(rows) * (px + 4)
    out = Image.new("RGB", (W, H), (30, 30, 30))
    d = ImageDraw.Draw(out)
    for i, (name, ims) in enumerate(rows):
        d.text((6, i * (px + 4) + px // 2 - 12), name, fill=(230, 230, 230))
        for j, im in enumerate(ims):
            out.paste(Image.fromarray(np.asarray(im, np.uint8)).resize((px, px), Image.BILINEAR),
                      (lab + j * (px + 4), i * (px + 4)))
    out.save(path)


def save_npz(path: Path, **kw) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


# ---------- run ----------

# ---------- --objective jev (12-10, ours): Jev judges which world is further along replicating the clip ----------

SEP = 4   # px between the filmstrip's frames


def film_grid(tiles, cols: int = 3) -> np.ndarray:
    """K tiles (224 x 224 x 3) -> one picture, frames in reading order, rows of `cols`, 4-px dark gaps (2 x 3 for K = 6:
    680 x 452 px, inside Jev's 280-1568 px)."""
    tiles = [np.asarray(t, np.uint8) for t in tiles]
    rows = (len(tiles) + cols - 1) // cols
    h, w = tiles[0].shape[:2]
    out = np.full((rows * h + (rows - 1) * SEP, cols * w + (cols - 1) * SEP, 3), 30, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        out[r * (h + SEP):r * (h + SEP) + h, c * (w + SEP):c * (w + SEP) + w] = t
    return out


def ref_strip(ref: str, K: int) -> np.ndarray:
    """The reference clip (the GIF as filmed, in colour) at the run's K keyframes, squashed to 224 px as AsalClip."""
    kf, _ = keyframes(ref, K)
    return film_grid([styled_target(im, "rgb") for im in kf])


def start_tiles(out: Path) -> np.ndarray:
    return np.load(out / "start.npz")["tiles"]


def make_judge(name: str, out: Path, max_usd: float, est: float):
    from lenia.config import REPO_ROOT, load
    from lenia.judge import Judge, load_env
    cfg = load(None)
    load_env(REPO_ROOT / ".env")
    jc = {**cfg["judges"]["defaults"], **cfg["judges"][name], "est_cost_per_call_usd": est, "max_run_usd": max_usd}
    return Judge(name, jc, out / "judge_cache.sqlite", yes=True)


def jev_cost(img: np.ndarray) -> float:
    from lenia.judge import JEV_USD_PER_TOKEN
    return (3 * img.shape[0] * img.shape[1] / 18 ** 2 + 400) * JEV_USD_PER_TOKEN     # three pictures + the text


def jev_setup(st: dict, s: dict, out: Path, a):
    ref = ref_strip(s["ref"], s["K"])
    Image.fromarray(ref).save(out / "jev_target.png")
    return make_judge(s["judge"], out, a.max_usd, jev_cost(ref)), ref


def jev_losses(judge, ref: np.ndarray, tiles: np.ndarray, inc_tiles: np.ndarray, desc: str) -> np.ndarray:
    """Each candidate against the incumbent, in both orders -> 1 - P(candidate further along), order bias removed. A
    failed call counts as a tie (0.5)."""
    from lenia.judge import Query
    from lenia.prompts import REPLICATE
    inc = film_grid(inc_tiles)
    qs = []
    for t in tiles:
        c = film_grid(t)
        qs += [Query(REPLICATE, c, inc, ref=ref), Query(REPLICATE, inc, c, ref=ref)]
    v = judge.judge_many(qs, desc)
    pf = [x.p_first if x.ok else 0.5 for x in v]
    p = np.array([(pf[2 * k] + 1 - pf[2 * k + 1]) / 2 for k in range(len(tiles))])
    return 1 - p


def jevcheck(a) -> None:
    """Sanity check before a jev run (12-10, ours; no GPU, a few cents): the target clip in grey (as the worlds are
    shown) against the start world; the clip forward against the clip backward; every pair among the start world
    and the best worlds of earlier runs (their stored keyframe tiles). Both orders throughout."""
    from lenia.judge import Query
    from lenia.prompts import REPLICATE
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = ref_strip(a.ref, a.keyframes)
    Image.fromarray(ref).save(out / "jev_target.png")
    kf, _ = keyframes(a.target, a.keyframes)
    clip_grey = [styled_target(im, "grey") for im in kf]
    worlds = {}
    runs = [Path(r) for r in a.runs.split(",") if r]
    if runs:
        worlds["start world"] = np.load(runs[0] / "start.npz")["tiles"]
    for r in runs:
        worlds[f"{r.name} best"] = np.load(r / "best.npz")["tiles"]
    pairs = [("clip (grey)", "start world", film_grid(clip_grey), film_grid(worlds["start world"]))] if runs else []
    pairs.append(("clip forward", "clip backward", film_grid(clip_grey), film_grid(clip_grey[::-1])))
    names = list(worlds)
    pairs += [(x, y, film_grid(worlds[x]), film_grid(worlds[y])) for i, x in enumerate(names) for y in names[i + 1:]]
    judge = make_judge(a.judge, out, a.max_usd, jev_cost(ref))
    qs = []
    for _, _, ix, iy in pairs:
        qs += [Query(REPLICATE, ix, iy, ref=ref), Query(REPLICATE, iy, ix, ref=ref)]
    v = judge.judge_many(qs, "jevcheck")
    L = [f"# Jev sanity check for --objective jev (judge {a.judge}, spent ${judge.cache.total_cost():.4f})", "",
         "P(x) = probability Jev picks x as further along replicating the target, both orders averaged; "
         "'x first' / 'x second' are the two orders.", "",
         "| x | y | P(x) | P(x) with x first | P(x) with x second |", "|---|---|---|---|---|"]
    for k, (x, y, _, _) in enumerate(pairs):
        a1, a2 = v[2 * k], v[2 * k + 1]
        p1 = a1.p_first if a1.ok else float("nan")
        p2 = 1 - a2.p_first if a2.ok else float("nan")
        L.append(f"| {x} | {y} | {(p1 + p2) / 2:.3f} | {p1:.3f} | {p2:.3f} |")
    strip([(n, worlds[n]) for n in names] + [("clip (grey)", clip_grey)], out / "jevcheck_worlds.png")
    text = "\n".join(L) + "\n"
    (out / "jevcheck.md").write_text(text)
    print(text)


def run(a) -> None:
    from lenia import backend
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend.configure(a.backend)
    if (out / "state.json").exists():
        st = json.loads((out / "state.json").read_text())
        if a.iters:
            st["args"]["iters"] = a.iters                          # a resume may extend the run
        print(f"resuming {out} at iteration {st['it']} ({st['sims']:,} simulations)", file=sys.stderr)
    else:
        if not (a.target and a.center):
            sys.exit("--target and --center are needed for a new run")
        rule, cs, wid = load_center(a.center, a)
        s = {"size": a.size or cs["size"], "R": cs["R"], "start_seed": cs["start_seed"], "steps": a.steps,
             "K": a.keyframes, "crop": a.crop if a.crop else (a.size or cs["size"]) // 2, "pop": a.pop,
             "sigma": a.sigma, "clip1": 1.0, "random": a.random, "seed": a.seed, "fm": a.fm,
             "coef_softmax": a.coef_softmax, "temp_softmax": a.temp_softmax, "render": a.render,
             "objective": a.objective}
        if a.objective == "jev":
            if a.random:
                sys.exit("--objective jev runs without the random control (--random 0); a random-only control can run later")
            if a.coef_softmax:
                sys.exit("--coef-softmax does not apply to --objective jev")
            s.update(judge=a.judge, ref=a.ref or a.target)
        if a.objective == "mse" and a.coef_softmax:
            sys.exit("--coef-softmax works with --objective clip (CLIP vectors) or nmse (pixel vectors), not mse")
        st = {"args": {"target": a.target, "center": a.center, "iters": a.iters or 1000}, "settings": s,
              "center_id": wid, "center_rule": rule.to_dict(), "it": 0, "sims": 0}
    s, iters = st["settings"], st["args"]["iters"]
    if a.fm != s["fm"]:
        sys.exit(f"this run was started with --fm {s['fm']}")
    geno, clip, kf, zt, rw, tf = setup(st, s["fm"])
    _, kidx = keyframes(st["args"]["target"], s["K"])
    es = SepCMAES(s["pop"], geno.n, s["sigma"])
    rng = np.random.default_rng(s["seed"])
    if (out / "es.npz").exists():
        es.load(out / "es.npz")
        rng.bit_generator.state = st["rng"]
        best, rbest = dict(np.load(out / "best.npz")), dict(np.load(out / "random_best.npz"))
    else:
        l0, t0 = evaluate(np.zeros((1, geno.n)), geno, clip, zt, s, 1, rw)
        save_npz(out / "start.npz", genome=np.zeros(geno.n), loss=l0[0][0], parts=l0[0], tiles=t0[0])
        best = {"genome": np.zeros(geno.n), "loss": np.float64(np.inf), "parts": l0[0], "tiles": t0[0]}
        rbest = dict(best)
        st["start_loss"] = float(l0[0][0])
        st["start_parts"] = [float(x) for x in l0[0]]
        st["keyframe_index"] = kidx
        print(f"genome: {geno.n_dyn} dynamics + {geno.n - geno.n_dyn} pattern numbers; start world loss "
              f"{l0[0][0]:.4f} (prompt {l0[0][1]:.4f}, softmax {l0[0][2]:.4f} x {s.get('coef_softmax', 0)}); "
              f"{iters} iterations x ({s['pop']} + {s['random']} random) simulations", file=sys.stderr)
    judge, ref_img = jev_setup(st, s, out, a) if s.get("objective") == "jev" else (None, None)
    if judge is not None and "jev_start" not in st:
        st["jev_start"] = True                                   # the start world is the first incumbent
        best = {"genome": np.zeros(geno.n), "loss": np.float64(0.5), "parts": np.array([0.5, 0.5, 0.0]),
                "tiles": start_tiles(out)}
        st["incumbent_changes"] = []
    # the log lives in state.json and is rewritten to log.csv at every checkpoint (11-28: the urchin run's appended
    # log.csv lost iterations 1-910 on a Drive resume; appending also repeated rows after a resume)
    st.setdefault("log", [])
    del st["log"][st["it"]:]                                   # rows after the last checkpoint are redone
    head = ["it", "sims", "es_min", "es_mean", "es_best", "random_min", "random_best", "sigma_scale", "sec"]
    start0 = np.load(out / "start.npz")

    def checkpoint():
        es.save(out / "es.npz")
        save_npz(out / "best.npz", **best)
        save_npz(out / "random_best.npz", **rbest)
        st["rng"] = rng.bit_generator.state
        st["best_loss"], st["random_best_loss"] = float(best["loss"]), float(rbest["loss"])
        with open(out / "log.tmp.csv", "w", newline="") as f:
            csv.writer(f).writerows([head] + st["log"])
        (out / "log.tmp.csv").replace(out / "log.csv")
        tmp = out / "state.tmp.json"
        tmp.write_text(json.dumps(st, indent=1, default=float))
        tmp.replace(out / "state.json")
        strip([("target (GIF)", [tf(im) for im in kf]), (f"start {st['center_id']}", start0["tiles"]),
               (f"ES best {float(best['loss']):.3f}", best["tiles"]),
               (f"random best {float(rbest['loss']):.3f}", rbest["tiles"])], out / "strip.png")

    while st["it"] < iters:
        t0 = time.time()
        X = es.ask(rng)
        Xr = rng.normal(0, 0.1, (s["random"], geno.n)) if s["random"] else np.zeros((0, geno.n))
        L, T = evaluate(np.concatenate([X, Xr]), geno, clip, zt, s, a.batch or (s["pop"] + s["random"]), rw)
        le, lr = L[:s["pop"], 0], L[s["pop"]:, 0]
        if judge is not None:                                      # 1 - P(beats the incumbent), both orders
            from lenia.judge import BudgetError
            try:
                le = jev_losses(judge, ref_img, T[:s["pop"]], best["tiles"], f"jev it {st['it'] + 1}")
            except BudgetError as e:                               # the last checkpoint stands; paid answers are cached
                sys.exit(f"stopped at iteration {st['it'] + 1}: {e}")
            L[:s["pop"]] = np.stack([le, 1 - le, np.zeros_like(le)], 1)
        es.tell(X, le)
        i = int(np.argmin(le))
        if judge is not None:
            if le[i] < 0.5:                                        # beat the incumbent: becomes the new incumbent
                best = {"genome": X[i].copy(), "loss": np.float64(le[i]), "parts": L[i], "tiles": T[i]}
                st["incumbent_changes"].append([st["it"] + 1, round(float(1 - le[i]), 4)])
        elif le[i] < best["loss"]:                                 # genomes kept in float64 (11-28: float32 broke replay)
            best = {"genome": X[i].copy(), "loss": np.float64(le[i]), "parts": L[i], "tiles": T[i]}
        if len(lr) and lr.min() < rbest["loss"]:
            j = int(np.argmin(lr))
            rbest = {"genome": Xr[j].copy(), "loss": np.float64(lr[j]), "parts": L[s["pop"] + j], "tiles": T[s["pop"] + j]}
        st["it"] += 1
        st["sims"] += len(L)
        st["log"].append([st["it"], st["sims"], round(float(le.min()), 5), round(float(le.mean()), 5),
                          round(float(es.s["best_fitness"]), 5), round(float(lr.min()), 5) if len(lr) else "",
                          round(float(rbest["loss"]), 5) if len(lr) else "", round(es.s["sigma_scale"], 5),
                          round(time.time() - t0, 1)])
        if st["it"] % a.ckpt == 0 or st["it"] == iters:
            checkpoint()
            if judge is not None:
                ch = st["incumbent_changes"]
                print(f"it {st['it']}/{iters}: best P(beats incumbent) this iteration {1 - le.min():.3f}, mean "
                      f"{1 - le.mean():.3f}; incumbent changed {len(ch)} times (last at {ch[-1][0] if ch else '-'}); "
                      f"Jev spent ${judge.cache.total_cost():.3f}; sigma {es.s['sigma_scale']:.4f} "
                      f"({time.time() - t0:.1f} s/it)", file=sys.stderr)
                continue
            bp = best.get("parts", (best["loss"], best["loss"], 0.0))     # runs before 11-28 have no parts
            print(f"it {st['it']}/{iters}: ES best {es.s['best_fitness']:.4f} (prompt {bp[1]:.4f}, softmax {bp[2]:.3f}), "
                  f"random best {float(rbest['loss']):.4f}, start {st['start_loss']:.4f}, sigma {es.s['sigma_scale']:.4f} "
                  f"({time.time() - t0:.1f} s/it)", file=sys.stderr)


# ---------- eval (ours) ----------

def eval_(a) -> None:
    import embedcheck as EC
    from lenia import backend
    from lenia.embed import Embedder
    import mace_qd as QD
    out = Path(a.out)
    backend.configure(a.backend)
    st = json.loads((out / "state.json").read_text())
    s = st["settings"]
    fm = a.fm or s["fm"]
    geno, clip, kf, zt, rw, tf = setup(st, fm)
    kf = [tf(im) for im in kf]                     # every model sees what the search saw (--render; rgb: unchanged)
    dino = Embedder("fake" if fm == "fake" else "dinov2_vitb14")
    frames = [np.asarray(f) for f in EC.load_frames(EC.parse_gif(st["args"]["target"]))]
    kidx = st["keyframe_index"]

    def emb(model, ims):
        if model == "clip":
            return clip(ims)
        if model == "dino":
            v = dino([Image.fromarray(np.asarray(im, np.uint8)).resize((TPX, TPX)) for im in ims])
        else:
            v = np.stack([np.asarray(Image.fromarray(np.asarray(im, np.uint8)).convert("L").resize((32, 32)),
                                     np.float32).ravel() for im in ims])
            v = v - v.mean(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    models = ("clip", "dino", "pixels")
    tgt = {m: emb(m, kf) for m in models}
    kf64 = np.stack([grey_px(x) for x in kf])
    obj = {"mse": "pixel MSE at 64 px (Growing NCA's loss)",
           "nmse": "normalised pixel MSE at 64 px (= 2 x (1 - pixel correlation))" + (
               f" + {s.get('coef_softmax', 0)} x pixel softmax loss (temperature {s.get('temp_softmax', 0.01)})"
               if s.get("coef_softmax") else "")}.get(
        s.get("objective", "clip"), f"CLIP prompt loss + {s.get('coef_softmax', 0)} x softmax loss")
    # ceiling: each keyframe against the GIF frame next to it (how alike two real frames a moment apart are)
    nb = [tf(frames[i + 1] if i + 1 < len(frames) else frames[i - 1]) for i in kidx]
    ceil = {m: float(np.mean((emb(m, nb) * tgt[m]).sum(1))) for m in models}
    worlds = {"start": np.zeros(geno.n), "ES best": np.load(out / "best.npz")["genome"].astype(np.float64)}
    if s["random"]:
        worlds["random best"] = np.load(out / "random_best.npz")["genome"].astype(np.float64)
    pairs = [geno.express(g) for g in worlds.values()]
    upto = a.persist * s["steps"]
    F = rollout([r for r, _ in pairs], np.stack([w for _, w in pairs]), s["steps"], s["K"], s["size"], upto)
    res, rows = {}, [("target (GIF)", kf)]
    films = out / "films"
    films.mkdir(exist_ok=True)
    for (name, g), f in zip(worlds.items(), F):
        tiles = [rw(x) for x in f]
        r = {"bodies": [QD.n_bodies(x) for x in f], "outlines": [outlines(x, s["R"]) for x in f],
             "sample_steps": [(i + 1) * (s["steps"] // s["K"]) for i in range(len(f))]}
        for m in models:
            S = tgt[m] @ emb(m, tiles[:s["K"]]).T                  # (target k, world frame j)
            diag = float(np.diag(S).mean())
            r[m] = {"match": round(diag, 4), "order_gain": round(diag - float(S[~np.eye(len(S), dtype=bool)].mean()), 4),
                    "per_frame": [round(float(x), 4) for x in np.diag(S)]}
        r["clip_loss_replayed"] = round(objective(tiles[:s["K"]], s, zt, clip)[0], 5)   # the run's own objective
        r["softmax_loss"] = round(softmax_loss(clip(tiles[:s["K"]]), tgt["clip"], s.get("temp_softmax", 0.01)), 4)
        r["mse64"] = round(mse_loss(tiles[:s["K"]], kf64), 5)      # pixel MSE at 64 px, reported for every run
        r["nmse64"] = round(nmse_loss(tiles[:s["K"]], np.stack([standardise(x) for x in kf64])), 4)   # and normalised
        r["pixel_softmax"] = round(softmax_loss(pixel_vectors(tiles[:s["K"]]),
                                                pixel_vectors(kf), PIXEL_TEMP), 4)   # (12-02)
        res[name] = r
        rows.append((f"{name} ({r['clip']['match']:.3f})", tiles[:s["K"]]))
        rows.append((f"  ...after the clip", tiles[s["K"]:]))
    stored = {"ES best": float(np.load(out / "best.npz")["loss"]), "start": st.get("start_loss")}
    if s["random"]:
        stored["random best"] = float(np.load(out / "random_best.npz")["loss"])
    strip(rows, out / "persist.png")
    for name, (r, w) in zip(worlds, pairs):                        # films: every steps/90 steps, to upto
        G = rollout([r], w[None], upto, min(90 * a.persist, upto), s["size"])[0]
        ims = [Image.fromarray(rw(x)).resize((160, 160), Image.NEAREST) for x in G]
        ims[0].save(films / f"{name.replace(' ', '_')}.gif", save_all=True, append_images=ims[1:], duration=60, loop=0)
    ev = {"worlds": res, "ceiling_neighbour_frame": ceil, "stored_loss": stored, "keyframe_index": kidx,
          "iterations": st["it"], "simulations": st["sims"], "fm": fm}
    (out / "eval.json").write_text(json.dumps(ev, indent=1))
    L = [f"# ASAL target search: {st['args']['target']} (eval)", "",
         f"{st['it']} iterations, {st['sims']:,} simulations, start world {st['center_id']}, {s['K']} keyframes "
         f"(GIF frames {kidx}), {s['steps']} steps, objective = {obj}, "
         f"render {s.get('render', 'rgb')} (every model below sees that render, on both sides). fm = {fm}" + (" (FAKE: placeholders only)" if fm == "fake" else ""), "",
         "Match = mean similarity of world frame k to keyframe k. MSE = pixel mean squared error at 64 px against the "
         "keyframes in grey; NMSE = the same after standardising both images (2 x (1 - correlation); a uniform haze "
         "scores 2.0, as an unrelated image). Lower = closer for both.",
         "Order gain = match minus the mean similarity to the other keyframes (> 0: frame k looks most like keyframe k).",
         "Softmax loss = ASAL's (temperature 0.01), reported for every run, optimised or not; 0 = every frame matches "
         "its own keyframe far better than any other, higher is worse. Pixel softmax = the same on pixel vectors "
         f"(grey, 64 px, standardised; temperature {PIXEL_TEMP}): a perfect copy 0.19, any static world at least 0.90.",
         f"Ceiling = a keyframe vs the GIF frame next to it: CLIP {ceil['clip']:.3f}, DINOv2 {ceil['dino']:.3f}, "
         f"pixels {ceil['pixels']:.3f}.", "",
         "| world | CLIP match | CLIP order gain | softmax loss | DINOv2 match | DINOv2 order gain | pixel match | "
         "MSE (64 px) | NMSE (64 px) | pixel softmax | outlines at samples | spots at samples |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['clip']['match']:.3f} | {r['clip']['order_gain']:+.3f} | {r['softmax_loss']:.3f} | "
                 f"{r['dino']['match']:.3f} | {r['dino']['order_gain']:+.3f} | {r['pixels']['match']:.3f} | {r['mse64']:.4f} | {r['nmse64']:.3f} | {r['pixel_softmax']:.3f} | "
                 f"{' '.join(map(str, r['outlines']))} | {' '.join(map(str, r['bodies']))} |")
    L += ["", f"Counted at steps {res['start']['sample_steps']} (the first {s['K']} are the matched frames; the rest run "
          f"on past the clip). Outlines: bodies separated by empty space (asal_target.outlines). Spots: mace_qd.n_bodies, "
          f"which also counts bright spots inside one body.",
          ("Replay check: none for --objective jev (a stored loss is 1 - P(beat the incumbent of that iteration), "
           "which a replay can't recompute)." if s.get("objective") == "jev" else
           "Replay check (objective): " + ", ".join(f"{k} stored {v:.5f}, replayed {res[k]['clip_loss_replayed']:.5f}"
                                                   for k, v in stored.items() if v is not None and k in res) + "."),
          "", "Pictures: strip.png (from the run), persist.png, films/*.gif."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------- rendercheck (ours, 11-28): does colour steer CLIP? ----------

STYLES = ("rgb", "grey", "greymatch", "edges", "shuffle")


def window(A: np.ndarray, crop: int) -> np.ndarray:
    """The (C, crop, crop) window view() shows, before colouring: the same centring, line for line."""
    m = A.sum(0)
    H, W = m.shape
    tot = max(float(m.sum()), 1e-12)

    def centre(w, n):
        th = 2 * np.pi * np.arange(n) / n
        return int(round((np.angle((w * np.exp(1j * th)).sum() / tot) % (2 * np.pi)) * n / (2 * np.pi))) % n

    cy, cx = centre(m.sum(1), H), centre(m.sum(0), W)
    A = np.roll(A, (H // 2 - cy, W // 2 - cx), axis=(-2, -1))
    y0, x0 = H // 2 - crop // 2, W // 2 - crop // 2
    return A[:, y0:y0 + crop, x0:x0 + crop]


def grey_world(win: np.ndarray) -> np.ndarray:
    """Total mass of the window, scaled by its 99.5th percentile -> (224, 224) float in [0, 1] (nearest, as view)."""
    m = win.sum(0)
    g = np.clip(m / max(float(np.percentile(m, 99.5)), 1e-6), 0, 1)
    return np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((TPX, TPX), Image.NEAREST), np.float32) / 255


def grey_target(im: np.ndarray) -> np.ndarray:
    """A GIF frame squashed to 224 (as AsalClip) and converted to luminance -> (224, 224) float in [0, 1]."""
    im = Image.fromarray(np.asarray(im, np.uint8)).resize((TPX, TPX), Image.BILINEAR).convert("L")
    return np.asarray(im, np.float32) / 255


def match_hist(g: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """Remap g's grey levels so their distribution is the reference's (quantile mapping; ties stay tied)."""
    v, inv, cnt = np.unique(g.ravel(), return_inverse=True, return_counts=True)
    q = (np.cumsum(cnt) - cnt / 2) / g.size                       # mid-rank quantile of each distinct level
    out = np.interp(q, (np.arange(ref_sorted.size) + 0.5) / ref_sorted.size, ref_sorted)
    return out[inv].reshape(g.shape)


def edge_map(g: np.ndarray) -> np.ndarray:
    """Dark outlines on white: blur (2 px), Sobel magnitude, scaled by its 99th percentile, inverted."""
    from PIL import ImageFilter
    b = np.asarray(Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)),
                   np.float32) / 255
    p = np.pad(b, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    e = np.hypot(gx, gy)
    return 1 - np.clip(e / max(float(np.percentile(e, 99)), 1e-6), 0, 1)


def rgb3(g: np.ndarray) -> np.ndarray:
    return np.repeat((np.clip(g, 0, 1) * 255).astype(np.uint8)[..., None], 3, -1)


def styled_world(win: np.ndarray, style: str, ref_sorted: np.ndarray) -> list:
    """One world window -> the image(s) CLIP sees in this style (shuffle: the six channel orders, embeddings averaged)."""
    from itertools import permutations
    from lenia import render
    if style in ("rgb", "shuffle"):
        scale = max(float(np.percentile(win, 99.5)), 1e-6)
        orders = list(permutations(range(3))) if style == "shuffle" else [(0, 1, 2)]
        return [np.asarray(Image.fromarray(render.colorize(np.clip(win[list(o)] / scale, 0, 1))).resize((TPX, TPX), Image.NEAREST))
                for o in orders]
    g = grey_world(win)
    if style == "grey":
        return [rgb3(g)]
    if style == "greymatch":
        return [rgb3(match_hist(g, ref_sorted))]
    if style == "edges":
        return [rgb3(edge_map(g))]
    raise ValueError(style)


def styled_target(im: np.ndarray, style: str) -> np.ndarray:
    if style in ("rgb", "shuffle"):
        return np.asarray(Image.fromarray(np.asarray(im, np.uint8)).resize((TPX, TPX), Image.BILINEAR))
    g = grey_target(im)
    return rgb3(edge_map(g)) if style == "edges" else rgb3(g)


def rendercheck(a) -> None:
    """Re-render finished worlds in several styles and score them against the keyframes with the run's CLIP objective.
    No search. Worlds: start, ES best, random best (if any) and --draws extra random genomes (ASAL's sampler, N(0, 0.1^2),
    seed --seed). Question: does taking colour out change which worlds CLIP prefers, or only shift every score?"""
    from lenia import backend
    run_dir, out = Path(a.run), Path(a.out or Path(a.run) / "rendercheck")
    out.mkdir(parents=True, exist_ok=True)
    backend.configure(a.backend)
    st = json.loads((run_dir / "state.json").read_text())
    s = st["settings"]
    fm = a.fm or s["fm"]
    geno, clip, kf = setup(st, fm)[:3]
    worlds = {"start": np.zeros(geno.n), "ES best": np.load(run_dir / "best.npz")["genome"].astype(np.float64)}
    if (run_dir / "random_best.npz").exists() and s["random"]:
        worlds["random best"] = np.load(run_dir / "random_best.npz")["genome"].astype(np.float64)
    rng = np.random.default_rng(a.seed)
    for i in range(a.draws):
        worlds[f"draw {i + 1}"] = rng.normal(0, 0.1, geno.n)
    names = list(worlds)
    wins = []
    for k in range(0, len(names), a.batch):
        pairs = [geno.express(worlds[n]) for n in names[k:k + a.batch]]
        F = rollout([r for r, _ in pairs], np.stack([w for _, w in pairs]), s["steps"], s["K"], s["size"])
        wins += [[window(x, s["crop"]) for x in f] for f in F]
    ref = np.sort(np.concatenate([grey_target(im).ravel() for im in kf]))   # pooled grey levels of the six keyframes
    styles = [x for x in a.styles.split(",") if x]
    res, sheet = {}, []
    for sty in styles:
        tk = [styled_target(im, sty) for im in kf]
        zt = clip(tk)
        res[sty] = {}
        sheet.append((f"{sty}: target", tk))
        for n, w in zip(names, wins):
            ims = [styled_world(x, sty, ref) for x in w]                  # per frame: 1 image, or 6 for shuffle
            z = clip([im for group in ims for im in group]).reshape(len(ims), len(ims[0]), -1).mean(1)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
            S = zt @ z.T
            diag = float(np.diag(S).mean())
            res[sty][n] = {"match": round(diag, 4),
                           "order_gain": round(diag - float(S[~np.eye(len(S), dtype=bool)].mean()), 4),
                           "softmax_loss": round(softmax_loss(z, zt, s.get("temp_softmax", 0.01)), 3),
                           "per_frame": [round(float(x), 4) for x in np.diag(S)]}
            if n in ("start", "ES best"):
                sheet.append((f"{sty}: {n}", [g[0] for g in ims]))
    strip(sheet, out / "sheet.png", px=96)

    def ranks(v):
        return np.argsort(np.argsort(-np.asarray(v)))

    base = [res["rgb"][n]["match"] for n in names] if "rgb" in res else None
    L = [f"# Render check: {run_dir.name} (fm = {fm}{', FAKE: placeholders only' if fm == 'fake' else ''})", "",
         f"Worlds: {', '.join(names[:3])} and {a.draws} random draws (seed {a.seed}); CLIP against the {s['K']} keyframes, "
         "each style applied to both sides (shuffle: world embeddings averaged over the 6 channel orders).",
         "Styles: rgb = the run's render; grey = total mass vs the frames' luminance; greymatch = grey with the world's "
         "levels remapped to the keyframes' pooled histogram; edges = dark outlines (blur 2 px + Sobel) on both sides.", "",
         "| style | start match | ES best match | ES gain over start | random draws: median match (min-max) | "
         "ES best order gain | ES best softmax loss | rank agreement with rgb |", "|---|---|---|---|---|---|---|---|"]
    for sty in styles:
        r = res[sty]
        dr = [r[n]["match"] for n in names if n.startswith("draw")]
        rho = ""
        if base is not None and len(names) > 2:
            ra, rb = ranks(base), ranks([r[n]["match"] for n in names])
            rho = f"{1 - 6 * float(((ra - rb) ** 2).sum()) / (len(names) * (len(names) ** 2 - 1)):+.2f}"
        L.append(f"| {sty} | {r['start']['match']:.3f} | {r['ES best']['match']:.3f} | "
                 f"{r['ES best']['match'] - r['start']['match']:+.3f} | "
                 + (f"{np.median(dr):.3f} ({min(dr):.3f}-{max(dr):.3f})" if dr else "-")
                 + f" | {r['ES best']['order_gain']:+.3f} | {r['ES best']['softmax_loss']:.2f} | {rho} |")
    L += ["", "Rank agreement = Spearman correlation of all worlds' match with their rgb match (1 = same order).",
          "Reading: if a colour-free style keeps the ES gain and the order, colour was an offset; if the ES gain shrinks "
          "or the order changes, the run's gain was partly colour.", "", "Pictures: sheet.png (target, start, ES best per style)."]
    (out / "rendercheck.json").write_text(json.dumps({"worlds": names, "results": res, "fm": fm}, indent=1))
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------- film (ours, 11-30): one world, grown once, in grey and in colour ----------

def film(a) -> None:
    """Grow one of a run's worlds on this backend and save it as films, all from the same trajectory: grey (total
    mass, the grey render), colour (channels as RGB, ASAL's render) and the two side by side with the step. Use the
    backend the run used (a CPU regrowth of a GPU run drifts after ~1,000 steps: checked 11-30)."""
    from PIL import ImageDraw
    from lenia import backend
    out = Path(a.out)
    backend.configure(a.backend)
    st = json.loads((out / "state.json").read_text())
    s = st["settings"]
    from lenia.sim import Rule
    geno = Genome(Rule.from_dict(st["center_rule"]), s["size"], s["R"], s["start_seed"], s["clip1"])
    src = {"es": "best.npz", "random": "random_best.npz"}
    g = np.zeros(geno.n) if a.world == "start" else np.load(out / src[a.world])["genome"].astype(np.float64)
    r, w = geno.express(g)
    upto = a.persist * s["steps"]
    G = rollout([r], w[None], upto, upto // a.every, s["size"])[0]
    keys = {(i + 1) * (s["steps"] // s["K"]) for i in range(s["K"])}
    grey, colour, side = [], [], []
    for i, x in enumerate(G):
        step = (i + 1) * a.every
        win = window(x, s["crop"])
        gi = Image.fromarray(styled_world(win, "grey", None)[0]).resize((a.px, a.px), Image.NEAREST)
        ci = Image.fromarray(view(x, s["crop"])).resize((a.px, a.px), Image.NEAREST)
        grey.append(gi)
        colour.append(ci)
        sb = Image.new("RGB", (2 * a.px + 6, a.px + 24), (20, 20, 20))
        sb.paste(gi, (0, 24))
        sb.paste(ci, (a.px + 6, 24))
        tag = " (matched keyframe)" if step in keys else (" (past the clip)" if step > s["steps"] else "")
        ImageDraw.Draw(sb).text((6, 6), f"step {step}{tag}", fill=(255, 200, 80) if step in keys else (220, 220, 220))
        side.append(sb)
    d = out / "films"
    d.mkdir(exist_ok=True)
    name = {"es": "ES_best", "random": "random_best", "start": "start"}[a.world]
    for tag, ims in (("grey", grey), ("colour", colour), ("grey_colour", side)):
        ims[0].save(d / f"{name}_{tag}.gif", save_all=True, append_images=ims[1:], duration=a.ms, loop=0)
    print(f"{d}: {name}_grey.gif, {name}_colour.gif, {name}_grey_colour.gif ({len(G)} frames, every {a.every} steps to {upto})")


# ---------- escheck (ours): the numpy Sep-CMA-ES against evosax 0.1.6 ----------

def escheck(a) -> None:
    """Feed the same candidates and fitnesses to evosax 0.1.6 and to SepCMAES for 30 generations; compare states.
    Colab: pip install evosax==0.1.6 first."""
    try:
        import jax
        import evosax
    except ImportError as e:
        sys.exit(f"needs jax and evosax 0.1.6 ({e}); pip install evosax==0.1.6")
    print(f"evosax {getattr(evosax, '__version__', '?')}, jax {jax.__version__}")
    n, pop = 50, 16
    ref = evosax.Sep_CMA_ES(popsize=pop, num_dims=n, sigma_init=0.1)
    ep = ref.default_params
    rs = ref.initialize(jax.random.PRNGKey(0), ep)
    mine = SepCMAES(pop, n, 0.1)
    rng = np.random.default_rng(0)
    worst = 0.0
    for g in range(30):
        x, rs = ref.ask(jax.random.PRNGKey(g + 1), rs, ep)
        x = np.asarray(x, np.float64)
        f = (x ** 2).sum(1) + rng.normal(0, 1e-3, pop)
        rs = ref.tell(x, f, rs, ep)
        mine.tell(x, f)
        for k in ("mean", "p_sigma", "p_c", "C", "sigma"):
            d = float(np.max(np.abs(np.asarray(getattr(rs, k)) - mine.s[k])) / (np.max(np.abs(mine.s[k])) + 1e-12))
            worst = max(worst, d)
        worst = max(worst, abs(float(rs.sigma_scale) - mine.s["sigma_scale"]) / mine.s["sigma_scale"])
    print(f"largest relative difference over 30 generations: {worst:.2e} "
          f"({'same' if worst < 1e-4 else 'DIFFERENT'}; float32 vs float64 gives ~1e-6)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--target", help="GIF spec name=path[:crop_top=N] (as embedcheck.py)")
    r.add_argument("--center", help="known world: RUN_DIR:ID (members.jsonl) or a rule .json")
    r.add_argument("--keyframes", type=int, default=6)
    r.add_argument("--steps", type=int, default=2700)
    r.add_argument("--crop", type=int, default=0, help="render window (default: half the world)")
    r.add_argument("--pop", type=int, default=16)
    r.add_argument("--sigma", type=float, default=0.1)
    r.add_argument("--iters", type=int, default=0, help="default 1000; on resume, extends the run")
    r.add_argument("--random", type=int, default=16, help="random genomes per iteration (0 = no control)")
    r.add_argument("--coef-softmax", type=float, default=0.0,
                   help="weight of ASAL's softmax loss (0 = the original ASAL objective; their temporal example: 0.1). With "
                        "--objective nmse it runs on pixel vectors (ours, 12-02)")
    r.add_argument("--temp-softmax", type=float, default=0.01)
    r.add_argument("--objective", default="clip", choices=("clip", "mse", "nmse", "jev"),
                   help="clip = ASAL's CLIP loss (default); mse = pixel MSE at 64 px against the keyframes (ours, 12-01); "
                        "nmse = the same with both images standardised (2 x (1 - pixel correlation)); jev = Jev duels "
                        "against the incumbent with --ref as the target clip (ours, 12-10)")
    r.add_argument("--judge", default="jev", help="--objective jev: the judge (configs/lenia.yaml; fake for dry runs)")
    r.add_argument("--ref", default=None, help="--objective jev: the clip the judge sees (default --target), e.g. the raw GIF")
    r.add_argument("--max-usd", type=float, default=3.0, help="--objective jev: hard cap on this run's judge spend")
    r.add_argument("--render", default="rgb", choices=("rgb", "grey", "greymatch", "edges"),
                   help="what CLIP sees, on both sides (rgb = ASAL's channels-as-colour; the others: rendercheck styles)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--size", type=int, default=0, help="dry runs only: a smaller world")
    r.add_argument("--batch", type=int, default=0, help="simulations per GPU batch (default: one iteration)")
    r.add_argument("--ckpt", type=int, default=10)
    r.add_argument("--fm", default="real", choices=("real", "fake"))
    r.add_argument("--backend", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    e.add_argument("--persist", type=int, default=2, help="run to this many times the clip's length")
    e.add_argument("--fm", default=None, choices=("real", "fake"))
    e.add_argument("--backend", default=None)
    c = sub.add_parser("rendercheck")
    c.add_argument("--run", required=True, help="a finished run folder (state.json, best.npz)")
    c.add_argument("--out", default=None, help="default: <run>/rendercheck")
    c.add_argument("--styles", default=",".join(STYLES))
    c.add_argument("--draws", type=int, default=8, help="extra random genomes, for the spread")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--fm", default=None, choices=("real", "fake"))
    c.add_argument("--backend", default=None)
    f = sub.add_parser("film")
    f.add_argument("--out", required=True, help="a run folder")
    f.add_argument("--world", default="es", choices=("es", "random", "start"))
    f.add_argument("--persist", type=int, default=2, help="run to this many times the clip's length")
    f.add_argument("--every", type=int, default=15, help="steps between frames")
    f.add_argument("--px", type=int, default=224)
    f.add_argument("--ms", type=int, default=50, help="milliseconds per frame")
    f.add_argument("--backend", default=None)
    sub.add_parser("escheck")
    j = sub.add_parser("jevcheck")
    j.add_argument("--out", required=True)
    j.add_argument("--target", required=True, help="the cleaned clip (shown in grey, as the worlds are)")
    j.add_argument("--ref", required=True, help="the clip the judge sees as the target (the GIF as filmed)")
    j.add_argument("--runs", default="", help="comma-separated finished run folders (start.npz, best.npz), grey render")
    j.add_argument("--keyframes", type=int, default=6)
    j.add_argument("--judge", default="jev")
    j.add_argument("--max-usd", type=float, default=0.2)
    a = ap.parse_args()
    {"run": run, "eval": eval_, "rendercheck": rendercheck, "film": film, "escheck": escheck, "jevcheck": jevcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
