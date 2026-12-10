"""nca_target.py (12-03): ASAL's NCA network, the pool's time bookkeeping, resuming, and a tiny end-to-end eval with
fake models. Needs PyTorch; skipped without it (uv sync --extra gpu, or Colab)."""
from __future__ import annotations

import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nca_target as NT       # noqa: E402


def test_parameter_counts():
    # ASAL's network with their wrap-padded channel axis: 3x3 conv (C + 2 -> 4), 1x1 (4 -> 16), 1x1 (16 -> C)
    assert sum(p.numel() for p in NT.NCA(16).parameters()) == (18 * 9 * 4 + 4) + (4 * 16 + 16) + (16 * 16 + 16)
    assert sum(p.numel() for p in NT.NCA(1).parameters()) == (3 * 9 * 4 + 4) + 80 + 17


def test_pad_matches_jnp_pad_wrap():
    x = np.random.default_rng(0).random((5, 7, 3)).astype(np.float32)          # (H, W, C), as ASAL's state
    want = np.pad(x, 1, mode="wrap").transpose(2, 0, 1)                         # numpy's wrap = jnp's wrap
    got = NT.asal_pad(torch.from_numpy(x.transpose(2, 0, 1))[None])[0].numpy()
    assert np.allclose(got, want)


def test_shift_equivariance():
    torch.manual_seed(0)
    net = NT.NCA(4)
    x = torch.rand(1, 4, 12, 12)
    a = net(torch.roll(x, (3, 5), (2, 3)))
    b = torch.roll(net(x), (3, 5), (2, 3))
    assert torch.allclose(a, b, atol=1e-6)


def make_gif(path: Path, n: int = 11) -> None:
    from PIL import Image
    ims = []
    yy, xx = np.mgrid[:64, :64]
    for i in range(n):
        r = 6 + i
        g = ((xx - 32) ** 2 + (yy - 20 - i) ** 2 < r * r) | ((xx - 32) ** 2 + (yy - 44 + i) ** 2 < r * r)
        ims.append(Image.fromarray(np.repeat((g * 255).astype(np.uint8)[..., None], 3, -1)))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=100, loop=0)


def args(out, gif, **kw):
    d = dict(out=str(out), target=f"t={gif}", K=6, steps=20, size=16, channels=4, objective="mse", fm=None, iters=6,
             lr=3e-4, pool=8, batch=4, window=4, clip_grad=1.0, bptt="truncated", reset_one=False, seed=0, ckpt=3,
             log=3, device="cpu", start="gif", render="grey", prompts=None, p_drop=0.0, prompt_mode="end")
    d.update(kw)
    return Namespace(**d)


def test_train_resume_eval(tmp_path):
    gif = tmp_path / "t.gif"
    make_gif(gif)
    out = tmp_path / "run"
    NT.train(args(out, gif))
    c = torch.load(out / "ckpt.pt", weights_only=False)
    assert c["it"] == 6
    t = c["pool_t"].numpy()
    assert (t % 4 == 0).all() and (t < 20).all() and t.max() > 0
    NT.train(args(out, gif, iters=9))                                           # resume extends
    st = json.loads((out / "state.json").read_text())
    assert st["it"] == 9 and st["best"]["it"] in (3, 6, 9)                    # best is kept at checkpoints
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert [r["it"] for r in rows] == ["0", "3", "6", "9"]
    for f in ("init.pt", "best.pt", "strip.png"):
        assert (out / f).exists()
    NT.eval_(Namespace(out=str(out), fm="fake", persist=2, alt_frame=None, device="cpu"))
    ev = json.loads((out / "eval.json").read_text())
    assert set(ev["worlds"]) >= {"best", "last", "untrained", "start held still", "best, start rotated 90"}
    assert len(ev["worlds"]["best"]["outlines"]) == 6 + 5                        # 6 keyframe times + 5 past the clip
    assert abs(ev["worlds"]["best"]["objective"] - st["best"]["loss"]) < 1e-5   # replay
    assert (out / "films" / "best.gif").exists()


def test_full_bptt_and_clip_fake(tmp_path):
    gif = tmp_path / "t.gif"
    make_gif(gif)
    NT.train(args(tmp_path / "full", gif, bptt="full", iters=2, ckpt=2, log=1))
    NT.train(args(tmp_path / "clip", gif, objective="clip", fm="fake", iters=3, ckpt=3, log=3))
    st = json.loads((tmp_path / "clip" / "state.json").read_text())
    assert st["settings"]["fm"] == "fake" and st["it"] == 3


def test_circles():
    g = torch.Generator().manual_seed(0)
    x = NT.circles(5, 3, 32, g)
    assert x.shape == (5, 3, 32, 32) and set(x.unique().tolist()) <= {0.0, 1.0}
    area = x[:, 0].sum((1, 2))
    assert (area >= 3.14 * 4 ** 2 * 0.8).all() and (area <= 3.14 * 8 ** 2 * 1.2).all()   # radius size/8 .. size/4
    assert x[:, 1:].abs().sum() == 0


def test_clip_text_circle(tmp_path):
    # ASAL's Figure 4 setup with fake CLIP: text prompts, random-circle starts, one channel, red render
    out = tmp_path / "txt"
    a = args(out, "", target=None, objective="clip-text", prompts="one cell;two cells", start="circle", channels=1,
             render="red", steps=16, window=4, size=16, fm="fake", iters=6, ckpt=3, log=3)
    NT.train(a)
    st = json.loads((out / "state.json").read_text())
    assert st["settings"]["K"] == 3 and st["settings"]["prompts"] == ["one cell", "two cells"] and st["it"] == 6
    c = torch.load(out / "ckpt.pt", weights_only=False)
    assert "gen_start" in c and (c["pool_t"].numpy() % 4 == 0).all()
    NT.train(args(out, "", target=None, iters=9))                            # resume: stored settings win
    NT.eval_(Namespace(out=str(out), fm="fake", persist=2, alt_frame=None, device="cpu"))
    ev = json.loads((out / "eval.json").read_text())
    assert set(ev["worlds"]) == {"best", "last", "untrained", "start held still"}
    b = ev["worlds"]["best"]
    assert len(b["spots"]) == 8 and len(b["steps"]) == 5                    # 8 fixed starts; t = 0, 8, 16, 24, 32
    assert abs(b["objective"] - json.loads((out / "state.json").read_text())["best"]["loss"]) < 1e-5
    assert (out / "films" / "best.gif").exists()


def test_red_render():
    a = NT.show(np.full((8, 8), 0.5), "red")
    assert a.shape == (224, 224, 3) and a[..., 0].min() > 0 and a[..., 1:].max() == 0


def test_noise_start(tmp_path):
    # ASAL's code start (init_state): uniform in [0, 1) in every channel; a fixed set of 8 for the eval
    s = {"start": "noise", "channels": 3, "size": 16, "seed": 0}
    st = NT.Starts(s, None, "cpu")
    x = st.draw(4)
    assert x.shape == (4, 3, 16, 16) and 0 <= float(x.min()) and float(x.max()) < 1 and float(x.std()) > 0.2
    assert torch.equal(st.evalset(), NT.Starts(s, None, "cpu").evalset())           # fixed set is reproducible
    out = tmp_path / "noise"
    NT.train(args(out, "", target=None, objective="clip-text", prompts="one cell;two cells", start="noise", channels=2,
                  render="red", steps=16, window=4, size=16, fm="fake", iters=3, ckpt=3, log=3))
    assert json.loads((out / "state.json").read_text())["settings"]["start"] == "noise"


def test_rgb_render(tmp_path):
    # ASAL's render_state for three channels: the state is the image; CLIP and the counters see channels 0-2
    g = np.zeros((3, 8, 8))
    g[1] = 1.0
    a = NT.show(g, "rgb")
    assert a.shape == (224, 224, 3) and a[..., 1].min() == 255 and a[..., [0, 2]].max() == 0
    x = torch.rand(2, 5, 8, 8)
    assert NT.seen(x, "rgb").shape == (2, 3, 8, 8) and torch.equal(NT.seen(x, "grey"), x[:, 0])
    out = tmp_path / "rgb"
    NT.train(args(out, "", target=None, objective="clip-text", prompts="one cell;two cells", start="noise", channels=3,
                  render="rgb", steps=16, window=4, size=16, fm="fake", iters=3, ckpt=3, log=3))
    NT.eval_(Namespace(out=str(out), fm="fake", persist=2, alt_frame=None, device="cpu"))
    ev = json.loads((out / "eval.json").read_text())
    assert len(ev["worlds"]["best"]["spots"][0]) == 5 and (out / "films" / "best.gif").exists()


def test_fifth_try_parts():
    # stochastic update: about p_drop of the cells keep their state; seeded generator replays exactly
    torch.manual_seed(0)
    net = NT.NCA(4, p_drop=0.5)
    x = torch.rand(1, 4, 32, 32)
    y = net(x, torch.Generator().manual_seed(1))
    same = (y == x.clamp(0, 1)).all(1).float().mean()
    assert 0.4 < float(same) < 0.6
    assert torch.equal(y, net(x, torch.Generator().manual_seed(1)))
    # learned colour map: 16 x 3 + 3 extra parameters, image in (0, 1)
    p0 = sum(p.numel() for p in NT.NCA(16).parameters())
    pn = NT.NCA(16, paint=True)
    assert sum(p.numel() for p in pn.parameters()) == p0 + 51
    im = pn.paint(torch.rand(2, 16, 8, 8))
    assert im.shape == (2, 3, 8, 8) and 0 < float(im.min()) and float(im.max()) < 1
    # circles with a random value in every channel on an empty background
    c = NT.mcircles(3, 5, 64, torch.Generator().manual_seed(0), k=2)
    assert c.shape == (3, 5, 64, 64) and 0 < float((c > 0).any(1).float().mean()) < 0.3
    # prompt timing: end = only chunk ends (old behaviour); interval = the chunk each step falls in
    t = torch.tensor([16, 32, 128, 144, 256])
    assert NT.prompt_index(t, 128, "end").tolist() == [0, 0, 1, 0, 2]
    assert NT.prompt_index(t, 128, "interval").tolist() == [1, 1, 1, 2, 2]


def test_fifth_try_run(tmp_path):
    out = tmp_path / "fifth"
    NT.train(args(out, "", target=None, objective="clip-text", prompts="one biological cell;two biological cells",
                  start="mcircle", channels=4, render="learned", p_drop=0.5, prompt_mode="interval", steps=16, window=4,
                  size=16, fm="fake", iters=4, ckpt=2, log=2))
    st = json.loads((out / "state.json").read_text())
    assert st["settings"]["p_drop"] == 0.5 and st["settings"]["prompt_mode"] == "interval"
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert int(rows[1]["hits"]) == 2 * 4                                     # interval: every window end scores (batch 4)
    NT.eval_(Namespace(out=str(out), fm="fake", persist=2, alt_frame=None, device="cpu"))
    ev = json.loads((out / "eval.json").read_text())
    assert "best, start 6 circles" in ev["worlds"]
    assert abs(ev["worlds"]["best"]["objective"] - st["best"]["loss"]) < 1e-5   # seeded replay is exact
    assert (out / "films" / "best.gif").exists()


def test_fig4_score(tmp_path, monkeypatch):
    # ASAL's Figure 4 frames cut at the borders, and the same order measure on a tiny run (fake CLIP)
    import fig4_score as FS
    fr = FS.fig_frames("row1.jpg")
    assert sorted(fr) == FS.TIMES and fr[0].shape == (348, 348, 3)
    assert min(float(f[:, 0].mean()) for f in fr.values()) > 60                    # no black border inside the crop
    out = tmp_path / "fig"
    NT.train(args(out, "", target=None, objective="clip-text", prompts="one biological cell;two biological cells",
                  start="mcircle", channels=4, render="learned", p_drop=0.5, prompt_mode="interval", steps=256,
                  window=16, size=16, fm="fake", iters=2, ckpt=2, log=2, pool=8, batch=2))
    monkeypatch.setattr(sys, "argv", ["fig4_score.py", "--run", str(out), "--fm", "fake", "--device", "cpu"])
    FS.main()
    js = json.loads((out / "fig4_score.json").read_text())
    names = [r["name"] for r in js["rows"]]
    assert names[:3] == list(FS.ROWS) and any("6-circle" in n for n in names)
    assert all(abs(r["match"] - np.mean(np.diag(r["S"]))) < 1e-6 for r in js["rows"])
