"""ASAL's NCA baseline for the GIF-mimicry project (12-03; spec: project doc "NCA baseline - spec", agreed with Felix):
train a neural cellular automaton (NCA) by backpropagation through time (BPTT) so that, started from the urchin
clip's first frame, its shown channel passes through the clip's keyframes (2 -> 4 cells).

In three sentences: ASAL's only result with a target that changes over time ("one cell" -> "two cells", Kumar et al.
2024, Sec 4.1.2, Fig 4) trained an NCA by gradient descent instead of evolving a rule. This script trains ASAL's NCA
network with their recipe on the GIF's keyframes, with pixel MSE (Growing NCA's loss) or CLIP (ASAL's) as the loss.
It reports the same measures as `asal_target.py eval`, so the NCA sits in the same table as the MaCE-Lenia runs.

  python scripts/nca_target.py train --out RUNS/nca-urchin-mse --target "urchin_lc=RUNS/targets/urchin_2to4_lc.gif"
                                                     # Colab GPU; resumes from ckpt.pt; --iters N extends a finished run
  python scripts/nca_target.py eval  --out RUNS/nca-urchin-mse       # Colab GPU, minutes: eval.json, report.md, films
  Offline dry run (PyTorch, CPU is fine, no downloads, about a minute):
      train --out ~/nca-dry --target "urchin_lc=RUNS/targets/urchin_2to4_lc.gif" --iters 40 --ckpt 20 --log 10
            --pool 16 --objective clip --fm fake --device cpu
      eval --out ~/nca-dry --fm fake --device cpu

COPIED FROM ASAL (github.com/SakanaAI/asal substrates/nca.py, read 12-03; paper Appendix A and B.1):
  network     pad the state by 1 with wrap-around on every axis (jnp.pad(x, pad_width=1, mode='wrap')): the grid is a
              torus and, as a side effect of their unbatched pad, the channel axis wraps too (the 3x3 convolution sees
              channels [C-1, 0, ..., C-1, 0]; copied, so C + 2 inputs); learned 3x3 convolution to 4 channels (in place
              of Growing NCA's fixed Sobel filters, paper App. A), no activation; 1x1 to 16, ReLU; 1x1 to C. Flax's
              default init: LeCun normal (truncated) kernels, zero biases; the last layer is not zero-initialised.
  update      state = clip(state + 0.01 * network(state), 0, 1); no alive mask. Correction (12-04, from reading the code
              in full): the class defaults to p_drop 0 (every cell updates every step), but ASAL's configured nca_d1 / nca_d3
              use p_drop 0.5 and a 128 grid (substrates/__init__.py). Runs before 15h used p_drop 0; --p-drop sets it.
  recipe      Adam, learning rate 3e-4, truncated BPTT over 16-step windows, a pool of 256 states, batch 8, gradient
              clip 1 (read as global-norm clipping, optax's usual), up to 1M iterations (App. B.1). The paper's NCA runs
              256 steps from a random circle; their code's init_state is uniform noise (not used here, see START).
  loss        --objective clip: ASAL's Eq 2 (minus the inner product of unit CLIP vectors), with the keyframes' CLIP
              image embeddings in place of text prompts; CLIP is openai/clip-vit-base-patch32 as in asal_target.py.
FROM GROWING NCA (Mordvintsev et al. 2020): --objective mse, reduce_mean(square(x - target)) on the shown channel; the
  pool idea (ASAL follows it); --reset-one (off by default): one of every batch restarts from the start each iteration.
OURS (not stated by ASAL, or changed):
  channels    --channels 16 (their code's default), channel 0 shown as brightness. Their render accepts only 1 or 3
              channels, so their runnable NCAs have no hidden channels; hidden channels give the rule memory and a
              clock. --channels 1 is the hidden-free check.
  START       the GIF's first keyframe in channel 0 (grey, 64 px), hidden channels 0. Convolutions on a torus are
              shift-equivariant, so from noise the network cannot know where the frame's centre is and a fixed-position
              pixel loss is pulled to the spatial average (fog); the first frame fixes where the cells are.
  time        --steps 240, --keyframes 6: keyframe 0 is the start, keyframes 1-5 are matched at t = 48, 96, ..., 240.
              Pool entries carry their age t; windows start at multiples of 16, so a keyframe always falls on a
              window's end, and the loss is taken only there (ASAL does not say how its temporal targets work under
              truncation). Entries that reach t = 240 restart from the start. --bptt full: no pool, one rollout of all
              240 steps per iteration, loss at all five keyframes (the start is fixed, so a batch would be 8 copies).
  grid        --size 64 (ASAL's grid_size default), the whole cleaned clip squashed to 64 px.
  eval        the measures of asal_target.py eval on 224-px renders (channel 0, nearest upscale, as MaCE's grey render),
              plus: the untrained network, the start held still (the bar any change must beat, since frame 0 is matched
              for free), and generalisation starts (frame 0 rotated 90 deg, flipped, and a later GIF frame) scored against
              the keyframes transformed the same way. A shifted start would prove nothing: shifts are exact on a torus.
              Outlines and spots use R = 10 and 6 cells: MaCE's R 13 and 9 cells rescaled to 64-px grid cells
              (80-px window at 224 vs 64 px at 224); the keyframes' own counts are reported as the check.

ASAL FIGURE 4 REPRODUCTION (12-04, agreed with Felix): does this implementation reproduce ASAL's "one cell" -> "two cells"?
  python scripts/nca_target.py train --out RUNS/nca-asal-fig4 --objective clip-text --prompts "one cell;two cells" \
         --start circle --channels 1 --steps 256 --render red        # then eval --out RUNS/nca-asal-fig4
  Offline dry run: train --out ~/nca-dry-txt --objective clip-text --prompts "one cell;two cells" --start circle
         --channels 1 --steps 32 --window 8 --iters 20 --ckpt 10 --log 10 --pool 16 --fm fake --device cpu; eval ... --fm fake
  From ASAL: text prompts as targets (Eq 2, unit CLIP text vectors, the prompt text as given), matched at the ends of
  equal chunks of the rollout (main_opt / rollout.py's time sampling; the paper: "evenly spaced time intervals"), 256
  steps and a randomly sized circle at a random location as the start (paper App. A), nca_d1 (their README's NCA: one
  channel, so --channels 1), and their render: the state in the red channel, green and blue 0 (render_state), nearest
  upscale. Ours: the circle's radius (uniform 1/8 to 1/4 of the grid), value 1 inside, other channels 0; a new circle for
  every pool entry and reset; a fixed set of 8 circles (seeded) for the full-rollout check and the eval. ASAL's code for
  the gradient-trained NCA is not public (their README names only Sep-CMA-ES), so the rest is the recipe above.
  Second try (12-04, after the circle run 15e did not reproduce: the circle froze or grew hatching, order gain ~0):
  --start noise, ASAL's code's init_state (uniform in [0, 1) in every channel), which breaks the circle's symmetry and
  keeps values off the clip bounds; with --channels 1 (their nca_d1) and --channels 16 (memory).
  Third try (12-04, after noise gave a frame-filling foam, 1 channel, or streaks, 16): --render rgb --channels 3, ASAL's
  render_state for three channels (the state is the RGB image), so CLIP sees colour as in their figure (Felix).
  --objective clip-text --start gif --prompts "two cells;four cells" runs the same text targets from the urchin's first
  frame. eval for clip-text: per-prompt CLIP similarity (match, order gain), spot and outline counts (the circles are
  blobs on black, where the counters work), films of three starts.

  Fifth try (12-10, after reading the paper and code in full): ASAL Sec 3 makes the renderer part of what is searched
  for NCAs ("parameterizing and searching for a renderer ... becomes necessary ... like Neural Cellular Automata"), and
  their code has a commented-out learned color_map; Fig 4 is in rich colour, starts from small circles of different
  colours on a coloured background, and spans each prompt over half the run. So: --render learned (a colour map from
  all channels to RGB, trained with the network), --start mcircle (circles with random values in every channel),
  --p-drop 0.5 and --size 128 (their configured NCAs), --prompts "one biological cell;two biological cells" (Fig 4's
  labels), --prompt-mode interval (every --window steps, scored against the prompt whose half it is in).

Outputs in --out: state.json (settings, progress), ckpt.pt (network, optimiser, pool, random state; for resuming),
init.pt (the untrained network), best.pt (the network with the lowest full-rollout loss so far), log.csv, strip.png
(targets / untrained / best, at the keyframe times), and from `eval`: eval.json, report.md, persist.png, films/*.gif
(target left, NCA right).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

import asal_target as AT

TPX = AT.TPX
DT = 0.01          # ASAL: self.dt = 0.01, hard-coded
PERC, HID = 4, 16  # ASAL: 3x3 conv to 4 features, 1x1 to 16
NCA_R, NCA_SPOT = 10, 6
FILM_EVERY = 4


# ---------- the network (ASAL's NCANetwork + step_state) ----------

def lecun_(w: torch.Tensor) -> None:
    """Flax's default kernel init, lecun_normal: truncated normal at +-2 sd, variance 1 / fan_in after truncation."""
    fan_in = w.shape[1] * w.shape[2] * w.shape[3]
    sd = math.sqrt(1.0 / fan_in) / 0.87962566103423978
    with torch.no_grad():
        nn.init.trunc_normal_(w, 0.0, sd, -2 * sd, 2 * sd)


def asal_pad(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, C + 2, H + 2, W + 2): jnp.pad(state_hwc, 1, mode='wrap') for each world in the batch."""
    x = torch.cat([x[:, -1:], x, x[:, :1]], 1)
    return F.pad(x, (1, 1, 1, 1), mode="circular")


class NCA(nn.Module):
    """ASAL's NCANetwork + step_state. p_drop: each step a random fraction of the cells keep their old state (ASAL's
    configured nca_d1 / nca_d3 use 0.5; mask = 1 - floor(U + p_drop), per cell, all channels). paint: a learned colour
    map from all channels to RGB, trained with the network (ASAL Sec 3: the renderer is part of what is searched for
    NCAs; their code has a commented-out color_map of shape (d_state, 3) drawn from a normal). Ours: rgb =
    sigmoid(state @ W + b), W ~ N(0, 1/C), b = 0."""

    def __init__(self, ch: int, p_drop: float = 0.0, paint: bool = False):
        super().__init__()
        self.ch, self.p_drop = ch, p_drop
        self.perceive = nn.Conv2d(ch + 2, PERC, 3)
        self.fc1 = nn.Conv2d(PERC, HID, 1)
        self.fc2 = nn.Conv2d(HID, ch, 1)
        for m in (self.perceive, self.fc1, self.fc2):
            lecun_(m.weight)
            nn.init.zeros_(m.bias)
        if paint:
            self.cmap = nn.Parameter(torch.randn(ch, 3) / math.sqrt(ch))
            self.cbias = nn.Parameter(torch.zeros(3))

    def forward(self, x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """One step: (B, C, H, W) -> (B, C, H, W)."""
        d = self.fc2(F.relu(self.fc1(self.perceive(asal_pad(x)))))
        if self.p_drop > 0:
            u = torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, generator=gen)
            d = d * (u >= self.p_drop).to(d.dtype)
        return (x + DT * d).clamp(0, 1)

    def paint(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) state -> (B, 3, H, W) image in (0, 1)."""
        return torch.sigmoid(torch.einsum("bchw,cd->bdhw", x, self.cmap) + self.cbias[None, :, None, None])


# ---------- targets and objectives ----------

def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_targets(target: str, K: int, size: int) -> tuple[list, np.ndarray, list]:
    """-> (the K keyframes as 224-px grey RGB, as the MaCE grey runs see them; the same in grey at size px; GIF indices)."""
    kf, idx = AT.keyframes(target, K)
    shown = [AT.styled_target(im, "grey") for im in kf]
    return shown, np.stack([AT.grey_px(im, size) for im in shown]), idx


def start_state(g0: np.ndarray, ch: int) -> torch.Tensor:
    x = torch.zeros(ch, *g0.shape)
    x[0] = torch.from_numpy(np.asarray(g0, np.float32))
    return x


def seen(x: torch.Tensor, render: str = "grey", net=None) -> torch.Tensor:
    """What the objective and the eval look at: channel 0 (B, H, W) for grey / red, channels 0-2 (B, 3, H, W) for rgb,
    the network's learned colour map of all channels (B, 3, H, W) for learned."""
    if render == "learned":
        return net.paint(x)
    return x[:, :3] if render == "rgb" else x[:, 0]


def disp(render: str) -> str:
    """How a stored frame is drawn: learned frames are stored already painted, as RGB."""
    return "rgb" if render in ("rgb", "learned") else render


def prompt_index(t, gap: int, mode: str):
    """Which prompt (1-based) scores the frame at step t > 0; 0 = not scored. end (default, as before): only the ends of
    the K-1 equal chunks (main_opt.py's time_sampling=(K, True)). interval: every scored frame, by the chunk it falls in
    (ASAL Sec 3.1 / 4.1.2: each prompt applied over an evenly spaced time interval)."""
    if mode == "interval":
        return (t + gap - 1) // gap
    return (t // gap) * (t % gap == 0)


def chw(a: np.ndarray) -> np.ndarray:
    """A shown frame as (C, H, W) for the spot and outline counters (they sum the channels)."""
    return a if a.ndim == 3 else a[None]


def show(g: np.ndarray, render: str = "grey") -> np.ndarray:
    """The shown frame in [0, 1] -> a 224-px RGB picture, nearest-upscaled: grey (H, W) as MaCE's grey render; red
    (H, W): ASAL's render_state for one channel (red = state, green = blue = 0); rgb (3, H, W): ASAL's render_state
    for three channels (the state is the image)."""
    if render in ("rgb", "learned"):
        im = Image.fromarray((np.clip(np.transpose(g, (1, 2, 0)), 0, 1) * 255).astype(np.uint8)).resize((TPX, TPX), Image.NEAREST)
        return np.asarray(im)
    im = Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)).resize((TPX, TPX), Image.NEAREST)
    a = np.asarray(im.convert("RGB"))
    if render == "red":
        a = a.copy()
        a[..., 1:] = 0
    return a


def circles(n: int, ch: int, size: int, gen: torch.Generator) -> torch.Tensor:
    """n starts as in ASAL's paper (App. A): a randomly sized circle at a random location (ours: radius uniform in
    [size/8, size/4], value 1 in channel 0, distances on the torus)."""
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij")
    r = size / 8 + torch.rand(n, generator=gen) * size / 8
    c = torch.rand(n, 2, generator=gen) * size
    out = torch.zeros(n, ch, size, size)
    for i in range(n):
        dy = (yy - c[i, 0]).abs()
        dx = (xx - c[i, 1]).abs()
        dy, dx = torch.minimum(dy, size - dy), torch.minimum(dx, size - dx)
        out[i, 0] = (dy ** 2 + dx ** 2 <= r[i] ** 2).float()
    return out


def mcircles(n: int, ch: int, size: int, gen: torch.Generator, k: int = 1) -> torch.Tensor:
    """n starts as in ASAL's Fig 4: k circles of random size at random places, each with a random value in every channel
    (Fig 4 row 2 shows circles in different colours), on an empty (0) background. Ours: radius uniform in
    [size/32, size/8] (Fig 4's circles are small: about 1/20 to 1/9 of the frame), values uniform in [0, 1)."""
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij")
    out = torch.zeros(n, ch, size, size)
    for i in range(n):
        for _ in range(k):
            r = size / 32 + float(torch.rand(1, generator=gen)) * (size / 8 - size / 32)
            c = torch.rand(2, generator=gen) * size
            v = torch.rand(ch, generator=gen)
            dy, dx = (yy - c[0]).abs(), (xx - c[1]).abs()
            dy, dx = torch.minimum(dy, size - dy), torch.minimum(dx, size - dx)
            m = dy ** 2 + dx ** 2 <= r ** 2
            out[i][:, m] = v[:, None]
    return out


def noise(n: int, ch: int, size: int, gen: torch.Generator) -> torch.Tensor:
    """n starts as in ASAL's code (substrates/nca.py init_state): uniform in [0, 1) in every cell and channel."""
    return torch.rand(n, ch, size, size, generator=gen)


class Starts:
    """Where rollouts begin. gif (default): the first keyframe, always the same. circle / noise: a new random start per
    draw from its own generator (so the gif path's random numbers are unchanged); evalset() is a fixed set of 8."""

    def __init__(self, s: dict, tg, dev: str):
        self.kind, self.ch, self.size, self.dev = s.get("start", "gif"), s["channels"], s["size"], dev
        if self.kind == "gif":
            self.x0 = start_state(tg[0], self.ch).to(dev)
        else:
            self.make = {"circle": circles, "noise": noise, "mcircle": mcircles}[self.kind]
            self.gen = torch.Generator().manual_seed(s["seed"] + 1)
            self.fixed = self.make(8, self.ch, self.size, torch.Generator().manual_seed(10_000 + s["seed"])).to(dev)

    def draw(self, n: int) -> torch.Tensor:
        if self.kind == "gif":
            return self.x0[None].repeat(n, 1, 1, 1)
        return self.make(n, self.ch, self.size, self.gen).to(self.dev)

    def evalset(self) -> torch.Tensor:
        return self.x0[None] if self.kind == "gif" else self.fixed

    def multi(self, k: int = 6) -> torch.Tensor:
        """Fig 4 row 2's generalisation test: one fixed start with k circles (mcircle only)."""
        return mcircles(1, self.ch, self.size, torch.Generator().manual_seed(20_000), k).to(self.dev)


class PixelLoss:
    """Growing NCA's loss on the shown channel: mean squared error against keyframe k, per world."""

    def __init__(self, tg: torch.Tensor):
        self.tg = tg

    def __call__(self, g: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return ((g - self.tg[k]) ** 2).mean((1, 2))


class ClipLoss:
    """ASAL's Eq 2 per world: -<z(world frame), z(keyframe k)>, unit CLIP image vectors, gradients through CLIP's image
    tower (frozen). The world is rendered as in eval: channel 0 in grey, nearest-upscaled to 224. fm='fake': the fixed
    random projection of 8x8 thumbnails that asal_target.AsalClip('fake') uses (dry runs only)."""

    def __init__(self, fm: str, shown: list, dev: str, render: str = "grey", prompts: list | None = None):
        self.fake, self.dev, self.render = fm == "fake", dev, render
        if self.fake:
            self.P = torch.from_numpy(np.random.default_rng(0).normal(size=(192, 64)).astype(np.float32)).to(dev)
            if prompts:                                        # a fixed random vector per prompt text
                import zlib
                zt = np.stack([np.random.default_rng(zlib.crc32(p.encode())).normal(size=64) for p in prompts])
                zt = zt / np.linalg.norm(zt, axis=1, keepdims=True)
            else:
                zt = AT.AsalClip("fake")(shown)
        else:
            from transformers import CLIPImageProcessor, CLIPModel
            self.m = CLIPModel.from_pretrained(AT.CLIP_MODEL).to(dev).eval().requires_grad_(False)
            pr = CLIPImageProcessor.from_pretrained(AT.CLIP_MODEL)
            self.mean = torch.tensor(pr.image_mean).view(1, 3, 1, 1).to(dev)
            self.std = torch.tensor(pr.image_std).view(1, 3, 1, 1).to(dev)
            with torch.no_grad():
                if prompts:                                    # ASAL's embed_txt: tokenise with padding, text tower
                    from transformers import CLIPTokenizer
                    tk = CLIPTokenizer.from_pretrained(AT.CLIP_MODEL)(prompts, padding=True, return_tensors="pt").to(dev)
                    po = self.m.text_model(input_ids=tk["input_ids"], attention_mask=tk["attention_mask"]).pooler_output
                    zt = F.normalize(self.m.text_projection(po).float(), dim=1).cpu().numpy()
                else:
                    x = torch.from_numpy(np.stack(shown).astype(np.float32) / 255).permute(0, 3, 1, 2).to(dev)
                    zt = self._tower(x).cpu().numpy()
        self.zt = torch.from_numpy(np.asarray(zt, np.float32)).to(dev)
        if prompts:                                            # row k = the target at the k-th matched time
            self.zt = torch.cat([self.zt[:1] * 0, self.zt])

    def _tower(self, x: torch.Tensor) -> torch.Tensor:
        po = self.m.vision_model(pixel_values=(x - self.mean) / self.std).pooler_output
        return F.normalize(self.m.visual_projection(po).float(), dim=1)

    def embed(self, g: torch.Tensor) -> torch.Tensor:
        """(B, H, W) shown channel, or (B, 3, H, W) for --render rgb -> unit vectors."""
        x = F.interpolate(g if g.dim() == 4 else g[:, None].repeat(1, 3, 1, 1), size=(TPX, TPX), mode="nearest")
        if self.render == "red":
            x = torch.cat([x[:, :1], torch.zeros_like(x[:, 1:])], 1)
        if self.fake:
            v = F.adaptive_avg_pool2d(x, 8).permute(0, 2, 3, 1).reshape(len(g), 192) @ self.P
            return F.normalize(v, dim=1)
        return self._tower(x)

    def __call__(self, g: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return -(self.embed(g) * self.zt[k]).sum(1)


def make_objective(s: dict, shown: list, tg, dev: str, fm: str):
    if s["objective"] == "mse":
        return PixelLoss(tg)
    return ClipLoss(fm, shown, dev, s.get("render", "grey"), s["prompts"] if s["objective"] == "clip-text" else None)


@torch.no_grad()
def rollout_loss(net: NCA, x0: torch.Tensor, obj, s: dict) -> list:
    """The objective of full rollouts from the start(s) (C, H, W) or (B, C, H, W), at keyframes 1..K-1, averaged over
    the starts (the quantity training is after)."""
    gap, x = s["steps"] // (s["K"] - 1), (x0[None] if x0.dim() == 3 else x0)
    mode, W, rd = s.get("prompt_mode", "end"), s["window"], s.get("render", "grey")
    gen = torch.Generator(device=x.device).manual_seed(777) if net.p_drop > 0 else None   # replays stay exact
    per = [[] for _ in range(s["K"] - 1)]
    for t in range(1, s["steps"] + 1):
        x = net(x, gen)
        k = prompt_index(t, gap, mode) if (mode == "end" or t % W == 0) else 0
        if k:
            per[k - 1].append(float(obj(seen(x, rd, net), torch.full((len(x),), k, device=x.device)).mean()))
    return [float(np.mean(v)) for v in per]


@torch.no_grad()
def frames(net, x0: torch.Tensor, upto: int, keep, render: str = "grey", painter=None, seed: int = 0) -> dict:
    """{t: shown frame numpy, (H, W) or (3, H, W) for rgb / learned} for t = 0 and every t <= upto with keep(t); net
    None: the start held still. painter: the network whose colour map draws the frames (default net). seed: the
    stochastic update's random numbers, fixed so films and counts replay."""
    painter = painter or net
    x = x0[None]
    gen = torch.Generator(device=x.device).manual_seed(1000 + seed) if net is not None and net.p_drop > 0 else None
    out = {0: seen(x, render, painter)[0].cpu().numpy()}
    for t in range(1, upto + 1):
        if net is not None:
            x = net(x, gen)
        if keep(t):
            out[t] = seen(x, render, painter)[0].cpu().numpy()
    return out


def tsave(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# ---------- train ----------

def train(a) -> None:
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    sp = out / "state.json"
    if sp.exists():
        st = json.loads(sp.read_text())
        s = st["settings"]
        print(f"resuming {out} at iteration {st['it']} (stored settings win; only --iters, --ckpt, --log apply)")
    else:
        s = {k: getattr(a, k) for k in ("target", "K", "steps", "size", "channels", "objective", "fm", "lr", "pool",
                                        "batch", "window", "clip_grad", "bptt", "reset_one", "seed")}
        s["fm"] = a.fm or "clip"
        s.update(start=a.start, render=a.render)
        if a.p_drop:
            s["p_drop"] = a.p_drop
        if a.prompt_mode != "end":
            s["prompt_mode"] = a.prompt_mode
        if a.objective == "clip-text":
            s["prompts"] = [x.strip() for x in a.prompts.split(";") if x.strip()]
            s["K"] = len(s["prompts"]) + 1
        st = {"settings": s, "it": 0, "best": None, "created": time.strftime("%Y-%m-%d %H:%M")}
    K, T, W = s["K"], s["steps"], s["window"]
    gap = T // (K - 1)
    if T % (K - 1) or ((s["bptt"] == "truncated" or s.get("prompt_mode", "end") == "interval") and gap % W):
        sys.exit(f"--steps {T} must split into {K - 1} equal gaps that are multiples of --window {W}")
    dev = pick_device(a.device)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    shown, tg, idx = load_targets(s["target"], K, s["size"]) if s.get("target") else (None, None, None)
    st["keyframe_index"] = idx
    torch.manual_seed(s["seed"])
    net = make_net(s, dev)
    opt = torch.optim.Adam(net.parameters(), lr=s["lr"])
    rd, mode = s.get("render", "grey"), s.get("prompt_mode", "end")
    starts = Starts(s, tg, dev)
    ev = starts.evalset()
    obj = make_objective(s, shown, None if tg is None else torch.from_numpy(tg).to(dev), dev, a.fm or s["fm"])
    gen = torch.Generator().manual_seed(s["seed"])
    ck = out / "ckpt.pt"
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        pool_x, pool_t = c["pool_x"].to(dev), c["pool_t"]
        gen.set_state(c["gen"])
        if "gen_start" in c:
            starts.gen.set_state(c["gen_start"])
        it = c["it"]
        trim_log(out, it)                                      # drop rows logged after the checkpoint
    else:
        (out / "log.csv").unlink(missing_ok=True)              # a run that died before its first checkpoint restarts
        tsave({"net": net.state_dict()}, out / "init.pt")
        pool_x = starts.draw(s["pool"]) if s["bptt"] == "truncated" else None
        pool_t = torch.zeros(s["pool"], dtype=torch.long)
        it = 0
        ls = rollout_loss(net, ev, obj, s)
        st["start_loss"] = float(np.mean(ls))
        log_row(out, {"it": 0, "rollout_loss": round(st["start_loss"], 6),
                      **{f"k{i + 1}": round(v, 6) for i, v in enumerate(ls)}})
        print(f"untrained network: rollout loss {st['start_loss']:.5f}  ({s['objective']}, keyframes 1-{K - 1})")
    sp.write_text(json.dumps(st, indent=1))
    print(f"device {dev}; {sum(p.numel() for p in net.parameters())} parameters; {s['objective']}, "
          f"{s['channels']} channels, {s['size']} px, {T} steps, keyframes at t = {[gap * k for k in range(1, K)]}, "
          f"bptt {s['bptt']}")
    block, hits, t0 = [], 0, time.time()
    while it < a.iters:
        it += 1
        if s["bptt"] == "truncated":
            i = torch.randperm(s["pool"], generator=gen)[:s["batch"]]
            x, t = pool_x[i.to(dev)], pool_t[i].clone()
            if s["reset_one"]:
                x[0], t[0] = starts.draw(1)[0], 0
            for _ in range(W):
                x = net(x)
            t += W
            kk = prompt_index(t, gap, mode)
            hit = kk > 0
            if hit.any():
                k = kk[hit].to(dev)
                loss = obj(seen(x[hit.to(dev)], rd, net), k).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), s["clip_grad"])
                opt.step()
                block.append(float(loss))
                hits += int(hit.sum())
            x = x.detach()
            done = t >= T
            if done.any():
                x[done.to(dev)] = starts.draw(int(done.sum()))
            t[done] = 0
            pool_x[i.to(dev)] = x
            pool_t[i] = t
        else:                                                   # full BPTT from the start
            x, terms = starts.draw(1 if starts.kind == "gif" else s["batch"]), []
            for tt in range(1, T + 1):
                x = net(x)
                k = prompt_index(tt, gap, mode) if (mode == "end" or tt % W == 0) else 0
                if k:
                    terms.append(obj(seen(x, rd, net), torch.full((len(x),), k, device=dev)).mean())
            loss = torch.stack(terms).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), s["clip_grad"])
            opt.step()
            block.append(float(loss))
            hits += len(terms)
        if it % a.log == 0 or it == a.iters:
            row = {"it": it, "train_loss": round(float(np.mean(block)), 6) if block else "", "hits": hits,
                   "sec_per_it": round((time.time() - t0) / (it % a.log or a.log), 4)}
            t0, block, hits = time.time(), [], 0
            if it % a.ckpt == 0 or it == a.iters:
                ls = rollout_loss(net, ev, obj, s)
                rl = float(np.mean(ls))
                row.update({"rollout_loss": round(rl, 6), **{f"k{j + 1}": round(v, 6) for j, v in enumerate(ls)}})
                if st["best"] is None or rl < st["best"]["loss"]:
                    st["best"] = {"loss": rl, "it": it, "per_keyframe": ls}
                    tsave({"net": net.state_dict(), "it": it, "loss": rl}, out / "best.pt")
                tsave({"net": net.state_dict(), "opt": opt.state_dict(), "pool_x": pool_x, "pool_t": pool_t,
                       "gen": gen.get_state(), "it": it,
                       **({"gen_start": starts.gen.get_state()} if starts.kind != "gif" else {})}, ck)
                st["it"] = it
                sp.write_text(json.dumps(st, indent=1))
                train_strip(out, s, shown, ev[0], dev)
            log_row(out, row)
            print(" ".join(f"{k} {v}" for k, v in row.items() if v != ""), flush=True)
    print(f"done: {it} iterations; best rollout loss {st['best']['loss']:.5f} at iteration {st['best']['it']}; "
          f"untrained {st['start_loss']:.5f}")


LOG_COLS = ["it", "train_loss", "hits", "sec_per_it", "rollout_loss"] + [f"k{i}" for i in range(1, 32)]


def log_row(out: Path, row: dict) -> None:
    p = out / "log.csv"
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def trim_log(out: Path, it: int) -> None:
    p = out / "log.csv"
    if p.exists():
        rows = [r for r in csv.DictReader(open(p)) if int(r["it"]) <= it]
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


def make_net(s: dict, dev: str) -> NCA:
    return NCA(s["channels"], s.get("p_drop", 0.0), s.get("render") == "learned").to(dev)


def load_net(path: Path, s: dict, dev: str) -> NCA:
    net = make_net(s, dev)
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["net"])
    return net.eval()


def train_strip(out: Path, s: dict, shown: list, x0: torch.Tensor, dev: str) -> None:
    gap = s["steps"] // (s["K"] - 1)
    rows = [("target (GIF)", shown)] if s["objective"] != "clip-text" else []
    for name, f in (("untrained", "init.pt"), ("best", "best.pt")):
        if (out / f).exists():
            fr = frames(load_net(out / f, s, dev), x0, s["steps"], lambda t: t % gap == 0, s.get("render", "grey"))
            rows.append((name, [show(fr[t], disp(s.get("render", "grey"))) for t in sorted(fr)]))
    AT.strip(rows, out / "strip.png")


# ---------- eval ----------

def eval_(a) -> None:
    if json.loads((Path(a.out).expanduser() / "state.json").read_text())["settings"]["objective"] == "clip-text":
        return eval_text(a)
    import embedcheck as EC
    import mace_qd as QD
    from lenia.embed import Embedder
    out = Path(a.out).expanduser()
    st = json.loads((out / "state.json").read_text())
    s = st["settings"]
    fm = a.fm or s["fm"]
    dev = pick_device(a.device)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    K, T = s["K"], s["steps"]
    gap, upto = T // (K - 1), T * a.persist
    shown, tg, idx = load_targets(s["target"], K, s["size"])
    gif = [np.asarray(f) for f in EC.load_frames(EC.parse_gif(s["target"]))]
    clip = AT.AsalClip(fm)
    dino = Embedder("fake" if fm == "fake" else "dinov2_vitb14")
    obj = make_objective(s, shown, torch.from_numpy(tg).to(dev), dev, fm)

    def emb(model, ims):                                       # as asal_target.eval_
        if model == "clip":
            return clip(ims)
        if model == "dino":
            v = dino([Image.fromarray(np.asarray(im, np.uint8)).resize((TPX, TPX)) for im in ims])
        else:
            v = np.stack([np.asarray(Image.fromarray(np.asarray(im, np.uint8)).convert("L").resize((32, 32)),
                                     np.float32).ravel() for im in ims])
            v = v - v.mean(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    rot = lambda im: np.ascontiguousarray(np.rot90(im, 1, axes=(0, 1)))       # noqa: E731
    flip = lambda im: np.ascontiguousarray(im[:, ::-1])                      # noqa: E731
    same = lambda im: im                                                     # noqa: E731
    alt = a.alt_frame if a.alt_frame is not None else max(1, (idx[1] - idx[0]) // 2) + idx[0]
    g_alt = AT.grey_px(AT.styled_target(gif[alt], "grey"), s["size"])
    best = load_net(out / "best.pt", s, dev)
    nets = {"best": best, "last": load_net(out / "ckpt.pt", s, dev), "untrained": load_net(out / "init.pt", s, dev)}
    cases = [("best", "best", tg[0], same), ("last", "last", tg[0], same), ("untrained", "untrained", tg[0], same),
             ("start held still", None, tg[0], same),
             ("best, start rotated 90", "best", rot(tg[0]), rot), ("best, start flipped", "best", flip(tg[0]), flip),
             (f"best, start GIF frame {alt}", "best", g_alt, same)]
    keep = lambda t: t % gap == 0 or t % FILM_EVERY == 0                     # noqa: E731
    models = ("clip", "dino", "pixels")
    res, rows = {}, [("target (GIF)", shown)]
    films = out / "films"
    films.mkdir(exist_ok=True)
    tcount = {"outlines": [AT.outlines(g[None], NCA_R) for g in tg],
              "spots": [QD.n_bodies(g[None], NCA_SPOT) for g in tg]}
    nb = [AT.styled_target(gif[i + 1] if i + 1 < len(gif) else gif[i - 1], "grey") for i in idx]
    ceil = {m: float(np.mean((emb(m, nb) * emb(m, shown)).sum(1))) for m in models}
    for name, nk, g0, tf in cases:
        fr = frames(nets[nk] if nk else None, start_state(g0, s["channels"]).to(dev), upto, keep)
        ts = [t for t in sorted(fr) if t % gap == 0]
        tiles = [show(fr[t]) for t in ts]
        kf = [tf(im) for im in shown]
        kf64 = np.stack([AT.grey_px(x) for x in kf])
        r = {"steps": ts, "outlines": [AT.outlines(fr[t][None], NCA_R) for t in ts],
             "spots": [QD.n_bodies(fr[t][None], NCA_SPOT) for t in ts]}
        m6 = tiles[:K]
        for m in models:
            S = emb(m, kf) @ emb(m, m6).T
            d = float(np.diag(S).mean())
            r[m] = {"match": round(d, 4), "order_gain": round(d - float(S[~np.eye(K, dtype=bool)].mean()), 4),
                    "per_frame": [round(float(x), 4) for x in np.diag(S)]}
        r["softmax_loss"] = round(AT.softmax_loss(clip(m6), clip(kf)), 4)
        r["mse64"] = round(AT.mse_loss(m6, kf64), 5)
        r["nmse64"] = round(AT.nmse_loss(m6, np.stack([AT.standardise(x) for x in kf64])), 4)
        r["pixel_softmax"] = round(AT.softmax_loss(AT.pixel_vectors(m6), AT.pixel_vectors(kf), AT.PIXEL_TEMP), 4)
        if tf is same and nk:                                   # the run's own objective, keyframes 1..K-1
            r["objective"] = round(float(np.mean(rollout_loss(nets[nk], start_state(g0, s["channels"]).to(dev), obj, s))), 6)
        res[name] = r
        rows.append((f"{name[:22]}", m6))
        rows.append(("  ...after the clip", tiles[K:]))
        ims = []                                                 # film: the GIF frame for that time | the NCA
        for t in sorted(t for t in fr if t % FILM_EVERY == 0):
            gi = idx[0] + (idx[-1] - idx[0]) * min(t, T) / T
            left = Image.fromarray(tf(AT.styled_target(gif[int(round(gi))], "grey"))).resize((192, 192))
            right = Image.fromarray(show(fr[t])).resize((192, 192), Image.NEAREST)
            im = Image.new("RGB", (388, 192), (30, 30, 30))
            im.paste(left, (0, 0))
            im.paste(right, (196, 0))
            ims.append(im)
        fn = films / (name.replace(" ", "_").replace(",", "") + ".gif")
        ims[0].save(fn, save_all=True, append_images=ims[1:], duration=60, loop=0)
    AT.strip(rows, out / "persist.png")
    stored = st["best"]
    ev = {"worlds": res, "target_counts": tcount, "ceiling_neighbour_frame": ceil, "stored_best": stored,
          "keyframe_index": idx, "alt_frame": alt, "iterations": st["it"], "fm": fm, "device": dev}
    (out / "eval.json").write_text(json.dumps(ev, indent=1))
    objname = "pixel MSE at 64 px (Growing NCA's loss)" if s["objective"] == "mse" else "CLIP prompt loss (ASAL Eq 2)"
    L = [f"# NCA target: {s['target']} (eval)", "",
         f"{st['it']} iterations; {s['channels']} channels, {s['size']} px, {T} steps from the GIF's first keyframe, "
         f"keyframes (GIF frames {idx}) at t = {[gap * k for k in range(K)]}; objective {objname}; bptt {s['bptt']}; "
         f"device {dev}; fm = {fm}" + (" (FAKE: placeholders only)" if fm == "fake" else ""), "",
         "Measures as in asal_target.py eval, on 224-px renders of channel 0 against the keyframes in grey. Frame 0 is "
         "the start, so it matches for free: compare with 'start held still'. Generalisation rows are scored against "
         "the keyframes rotated or flipped the same way; the GIF-frame start against the plain keyframes.",
         f"Objective = the training loss over keyframes 1-{K - 1} of one full rollout. "
         f"Ceiling (a keyframe vs the next GIF frame): CLIP {ceil['clip']:.3f}, DINOv2 {ceil['dino']:.3f}, "
         f"pixels {ceil['pixels']:.3f}.", "",
         "| world | objective | CLIP match | CLIP order gain | softmax loss | DINOv2 match | DINOv2 order gain | "
         "pixel match | pixel order gain | MSE (64 px) | NMSE (64 px) | pixel softmax | outlines | spots |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        L.append(f"| {n} | {r.get('objective', '')} | {r['clip']['match']:.3f} | {r['clip']['order_gain']:+.3f} | "
                 f"{r['softmax_loss']:.3f} | {r['dino']['match']:.3f} | {r['dino']['order_gain']:+.3f} | "
                 f"{r['pixels']['match']:.3f} | {r['pixels']['order_gain']:+.3f} | {r['mse64']:.4f} | "
                 f"{r['nmse64']:.3f} | {r['pixel_softmax']:.3f} | {' '.join(map(str, r['outlines']))} | "
                 f"{' '.join(map(str, r['spots']))} |")
    L += ["", f"Counted at steps {res['best']['steps']} (the first {K} are the keyframe times; the rest run on past the "
          f"clip). Keyframes' own counts: outlines {' '.join(map(str, tcount['outlines']))}, spots "
          f"{' '.join(map(str, tcount['spots']))} (R = {NCA_R}, spots of at least {NCA_SPOT} cells).",
          f"Replay check: stored best {stored['loss']:.6f} (iteration {stored['it']}), replayed "
          f"{res['best'].get('objective', float('nan')):.6f}.",
          "", "Pictures: strip.png (from training), persist.png, films/*.gif (GIF left, NCA right)."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def eval_text(a) -> None:
    """eval for --objective clip-text (12-04): CLIP similarity of each prompt time's frame to every prompt (match =
    own prompt, order gain = own minus the others), spot and outline counts, films; averaged over the fixed starts."""
    import mace_qd as QD
    out = Path(a.out).expanduser()
    st = json.loads((out / "state.json").read_text())
    s = st["settings"]
    fm, dev, rd = a.fm or s["fm"], pick_device(a.device), s.get("render", "grey")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    prompts, K, T = s["prompts"], s["K"], s["steps"]
    gap, upto, n = T // (K - 1), T * a.persist, K - 1
    shown, tg, idx = load_targets(s["target"], 2, s["size"]) if s.get("target") else (None, None, None)
    starts = Starts(s, tg, dev)
    X = starts.evalset()
    obj = make_objective(s, shown, None, dev, fm)
    zt = obj.zt[1:]                                                       # (n prompts, D)
    mode, W, dd = s.get("prompt_mode", "end"), s["window"], disp(rd)
    best = load_net(out / "best.pt", s, dev)
    cases = [("best", best, X), ("last", load_net(out / "ckpt.pt", s, dev), X),
             ("untrained", load_net(out / "init.pt", s, dev), X), ("start held still", None, X)]
    if starts.kind == "mcircle":                                          # Fig 4 row 2: a start with several circles
        cases.append(("best, start 6 circles", best, starts.multi(6)))
    scored = [t for t in range(1, T + 1) if prompt_index(t, gap, mode) and (mode == "end" or t % W == 0)]
    keep = lambda t: t % gap == 0 or t % FILM_EVERY == 0 or t in scored     # noqa: E731
    films = out / "films"
    films.mkdir(exist_ok=True)
    res, rows = {}, []
    for name, net, XX in cases:
        Ss, spots, outl, frs = [], [], [], []
        for i in range(len(XX)):
            fr = frames(net, XX[i], upto, keep, rd, painter=net or best, seed=i)
            frs.append(fr)
            ts = [t for t in sorted(fr) if t % gap == 0]
            g = torch.from_numpy(np.stack([fr[t] for t in scored])).float().to(dev)
            with torch.no_grad():
                sim = (zt @ obj.embed(g).T).cpu().numpy()                 # (prompt j, scored frame)
            kk = np.array([prompt_index(t, gap, mode) for t in scored])
            Ss.append(np.stack([sim[:, kk == k].mean(1) for k in range(1, n + 1)], 1))   # (prompt j, interval k)
            spots.append([QD.n_bodies(chw(fr[t]), NCA_SPOT) for t in ts])
            outl.append([AT.outlines(chw(fr[t]), NCA_R) for t in ts])
        S = np.mean(Ss, 0)
        d = float(np.diag(S).mean())
        r = {"match": round(d, 4), "per_prompt": [round(float(x), 4) for x in np.diag(S)], "S": np.round(S, 4).tolist(),
             "order_gain": round(d - float(S[~np.eye(n, dtype=bool)].mean()), 4) if n > 1 else None,
             "order_gain_per_start": [round(float(np.diag(x).mean() - x[~np.eye(n, dtype=bool)].mean()), 4)
                                      for x in Ss] if n > 1 else None,
             "steps": ts, "spots_mean": np.round(np.mean(spots, 0), 2).tolist(), "spots": spots,
             "outlines_mean": np.round(np.mean(outl, 0), 2).tolist(), "outlines": outl}
        if net is not None:
            r["objective"] = round(float(np.mean(rollout_loss(net, XX, obj, s))), 6)
        res[name] = r
        rows.append((name[:22], [show(frs[0][t], dd) for t in ts]))
        ims = []                                                         # film: up to three starts side by side
        nf = min(3, len(XX))
        for t in sorted(t for t in frs[0] if t % FILM_EVERY == 0):
            im = Image.new("RGB", (196 * nf - 4, 192), (30, 30, 30))
            for j in range(nf):
                im.paste(Image.fromarray(show(frs[j][t], dd)).resize((192, 192), Image.NEAREST), (196 * j, 0))
            ims.append(im)
        ims[0].save(films / (name.replace(" ", "_") + ".gif"), save_all=True, append_images=ims[1:], duration=60, loop=0)
    AT.strip(rows, out / "persist.png")
    (out / "eval.json").write_text(json.dumps({"worlds": res, "prompts": prompts, "stored_best": st["best"],
                                               "iterations": st["it"], "fm": fm, "device": dev}, indent=1))
    L = [f"# NCA text target: {' -> '.join(prompts)} (eval)", "",
         f"{st['it']} iterations; {s['channels']} channels, {s['size']} px, {T} steps from {s.get('start', 'gif')} "
         f"({len(X)} fixed starts); prompts " + (f"over the intervals (0, {gap}], ..., scored every {W} steps" if mode == "interval"
         else f"matched at t = {[gap * k for k in range(1, n + 1)]}") + f"; render {rd}; p_drop {s.get('p_drop', 0.0)}; "
         f"bptt {s['bptt']}; device {dev}; fm = {fm}" + (" (FAKE: placeholders only)" if fm == "fake" else ""), "",
         "Match = mean CLIP similarity of the frames at prompt k's time (or in its interval) to prompt k; order gain = that minus its similarity "
         "to the other prompts (> 0: each frame is closest to its own prompt). Averaged over the starts. Objective = "
         "the training loss of full rollouts (minus the match). Spots / outlines: mean over the starts at each step.", "",
         "| world | objective | match | per prompt | order gain | spots (mean) | outlines (mean) |", "|---|---|---|---|---|---|---|"]
    for nm, r in res.items():
        og = "" if r["order_gain"] is None else f"{r['order_gain']:+.4f}"
        L.append(f"| {nm} | {r.get('objective', '')} | {r['match']:.4f} | {' '.join(f'{x:.3f}' for x in r['per_prompt'])} | "
                 f"{og} | {' '.join(f'{x:g}' for x in r['spots_mean'])} | {' '.join(f'{x:g}' for x in r['outlines_mean'])} |")
    L += ["", f"Counted at steps {res['best']['steps']} (prompt times are multiples of {gap}; past {T} runs on). "
          f"Best: order gain per start {res['best']['order_gain_per_start']}; spots per start {res['best']['spots']}.",
          f"Replay check: stored best {st['best']['loss']:.6f} (iteration {st['best']['it']}), replayed "
          f"{res['best']['objective']:.6f}.", "", "Pictures: strip.png, persist.png (first start), films/*.gif (three starts)."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--target", help='"name=path.gif" (embedcheck syntax); required for a new run')
    t.add_argument("--keyframes", dest="K", type=int, default=6)
    t.add_argument("--steps", type=int, default=240)
    t.add_argument("--size", type=int, default=64)
    t.add_argument("--channels", type=int, default=16)
    t.add_argument("--objective", choices=("mse", "clip", "clip-text"), default="mse")
    t.add_argument("--prompts", default=None, help='clip-text: ";"-separated prompts, matched at the ends of equal chunks')
    t.add_argument("--start", choices=("gif", "circle", "noise", "mcircle"), default="gif")
    t.add_argument("--p-drop", type=float, default=0.0, help="stochastic update: fraction of cells left unchanged each step (ASAL's NCAs: 0.5)")
    t.add_argument("--prompt-mode", choices=("end", "interval"), default="end",
                   help="clip-text: score only the ends of the chunks (end) or every --window steps inside each prompt's interval")
    t.add_argument("--render", choices=("grey", "red", "rgb", "learned"), default="grey",
                   help="what CLIP sees: grey, ASAL's red (1 channel), or ASAL's rgb (channels 0-2 as colour)")
    t.add_argument("--fm", default=None, help="clip (default) or fake (dry runs)")
    t.add_argument("--iters", type=int, default=50_000)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--pool", type=int, default=256)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--window", type=int, default=16)
    t.add_argument("--clip-grad", type=float, default=1.0)
    t.add_argument("--bptt", choices=("truncated", "full"), default="truncated")
    t.add_argument("--reset-one", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--ckpt", type=int, default=2000, help="full-rollout check + checkpoint every N iterations")
    t.add_argument("--log", type=int, default=100)
    t.add_argument("--device", default="auto")
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    e.add_argument("--fm", default=None)
    e.add_argument("--persist", type=int, default=2, help="run to persist x steps")
    e.add_argument("--alt-frame", type=int, default=None, help="GIF frame for the generalisation start")
    e.add_argument("--device", default="auto")
    a = p.parse_args()
    if a.cmd == "train":
        if not (Path(a.out).expanduser() / "state.json").exists():
            if not a.target and (a.start == "gif" or a.objective != "clip-text"):
                sys.exit("--target is required for a new run (unless --objective clip-text with --start circle or noise)")
            if a.objective == "clip-text" and not a.prompts:
                sys.exit("--objective clip-text needs --prompts")
            if a.render == "rgb" and (a.objective != "clip-text" or a.channels < 3):
                sys.exit("--render rgb needs --objective clip-text and --channels 3 or more")
            if a.render == "learned" and a.objective != "clip-text":
                sys.exit("--render learned needs --objective clip-text")
        if a.ckpt % a.log:
            sys.exit("--ckpt must be a multiple of --log")
        train(a)
    else:
        eval_(a)


if __name__ == "__main__":
    main()
