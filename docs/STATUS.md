# Where lenia-vlm stands (2026-12-31)

Felix's plans and full results live in a claude.ai project; this is the shareable summary. Numbers come from saved runs in `lenia-runs/` (Felix's
Google Drive), not from this repo. Most rest on one run per method and one human rater (Felix), so read them as leads, not findings.

**The aim:** something worth a paper on using AI models to search for artificial-life worlds. There are three leads. Only the second is active.

| Lead | State |
|---|---|
| 1. Mimic a real biological process | **stuck**: no idea yet that clearly improves on the baseline |
| 2. Picbreeder with cellular automata | **active**: a pilot says breeding pays a little, but not clearly because of the tastes; a larger, Picbreeder-like crowd beat random picking blind, 28 of 30, but isn't shown to reach new places |
| 3. AI agents searching richer worlds (more kinds of matter) | **idea**: no search designed or run |

## The shared setup
- **Worlds:** MaCE-Lenia, a Lenia in which matter moves but is never created or lost. 160 x 160 grid, three kinds of matter drawn red, green and blue,
  nine kernels (the rules for how one kind reacts to another). A world is a set of rules grown from the same starting noise.
- **Jev** (TypeSafe): a cheap decision model that answers questions about pictures. It can't write.
- **CLIP, SigLIP2, DINOv2:** models that turn pictures into points, so that similar pictures lie close together. Used to measure.
- **ASAL** (Automated Search for Artificial Life, Kumar et al. 2024): the main benchmark. Its *target search* evolves a world toward a prompt, its
  *illumination* collects worlds that look as different as possible. No judge in either.

## Lead 1: mimic a biological process (stuck)
**Goal:** give the system a clip of something living and evolve a world that does the same. The test case is a sea urchin embryo dividing from 2 to 4 cells.

**Baseline:** ASAL's target search with the clip's frames as the target. It matched the look and not the process: the world never divides.

**Tried since, one run each. None made a body divide:**

| What was rewarded | What came out |
|---|---|
| CLIP similarity (baseline) | the look: colour and texture |
| CLIP plus getting the order right | the best Lenia run on order, but by breaking into beads |
| pixels | a blurry haze |
| pixels, normalised | one still, cell-shaped mass |
| the same plus order | it moves, but doesn't divide |
| Jev choosing which world copies the clip better | settles into two joined bright spots and holds; by CLIP it ends further from the clip than it started |
| ASAL's neural cellular automaton instead of Lenia, pixels / CLIP | a blur / one body that gets brighter |

**Useful along the way:** Jev counts the embryo's cells correctly (20 of 20 scored frames), which CLIP and pixel counters couldn't do. That
count has not been used to steer a search, or checked on our own worlds. ASAL's own "one cell to two cells" figure was reproduced in kind, at about half the effect.

**What might unstick it (untested):** a score that rewards the event (one body becoming two) and not the picture, such as Jev's count, or starting the
Lenia search from the clip's first frame. The neural automaton did start there and still didn't divide.

## Lead 2: Picbreeder with cellular automata (active)
**Idea:** after Earle et al. 2026 (Sam's Picbreeder paper). Many cheap Jev agents, each with its own taste, breed worlds and build on each other's finds.

**First try (12-27):** 100 sessions (one agent's visit each) and 6,464 worlds per run, about $1 of Jev in total. Felix compared the results blind:

| 100 tastes against | more varied | more worth keeping |
|---|---|---|
| one shared taste | 27 of 30 | 26 of 30 |
| random picking | 13 of 30 | 12 of 30 |

- Many tastes prevent the collapse onto a few families that a single judge causes. They did **not** beat random picking.
- **It was a small test:** each taste bred once, and published worlds were only 1.65 sessions of breeding away from a random start. Sam's runs had 2,000
  sessions. So the idea isn't settled either way.
- By DINOv2 the crowd was more varied than random picking, which Felix didn't see, and ASAL's illumination, with no judge, was more varied than the crowd.

**Now: is there a measure we can trust?** `scripts/beyond_random.py` asks whether a search is more varied than random picking with the same number of
worlds (the covering radius from Sam's paper, on five moments of each world, so that change counts too) and whether it holds better examples of everyday
things (his Semantic Recall). It passed all its checks with
known answers (12-28), so it can be used. On the first crowd: **not** ahead of two random runs on looks or on better examples, **narrowly ahead (1.5 to 1.9%)
on how variously its worlds change**. Felix, blind, saw something in 12 of 16 of the crowd's most unusual worlds and 8 of 16 of random's, so the extra variety
isn't junk. One start only, so not a finding yet.

**No shared goal found, but a usable filter (12-29).** Three wordings of a shared goal failed: Jev's favourites weren't Felix's. But Jev can tell which worlds are
junk to Felix (speckle, or fading away): on 52 new worlds a junk one scored above a good one 84% of the time. 39 of the 64 random starting worlds are
junk to him, and junk runs in families.

**Pilot (12-29): does breeding pay if it goes on longer?** `scripts/breed_pays.py`: 30 agents, one taste each, 16 generations of 8, against the same agents
choosing among random worlds nobody bred. Fit to the taste, by Jev, second looks only:

| bred world minus | gain | 95% interval |
|---|---|---|
| the best of as many random worlds | +0.044 | +0.013 to +0.075 (really somewhat wider) |
| the best of as many random worlds that pass the junk filter | +0.016 | -0.015 to +0.047 |

So breeding pays, but it isn't shown that choosing by taste adds anything: children of a clean world mostly stay clean, and that alone helps. Felix, blind, found that
the bred world fits better on 12 of 20 cards, the other on 4. With one taste, family lines keep the look of their starting world (looked at in six lines): they refine
and don't invent. **This says nothing about hand-offs,** where the next agent has another taste, which is how Picbreeder is thought to find new things. In the
first crowd's longest chains (3 to 5 hand-offs) some worlds do turn into something else. Most chains there were only 1 or 2 long. Untested.

**Next (Felix, 12-29): beat random picking *and* find something outside what ASAL's illumination finds.** Being outside illumination proves nothing alone, since
random worlds probably are too. So `scripts/outside.py` counts kinds of world that neither finds with the same number of worlds. First on finished
runs, 6,464 worlds each from the same start: the count passes its checks. **The first crowd has no more kinds of its own than random picking** (2 against 0, 4 against
2). **Illumination has 23 that neither random run has,** so it is the harder opponent. Its stronger mutation alone doesn't explain that (12-30): random picking with
the same mutation has 2. It does reach about twice as many outside worlds as gentle random picking, but scattered ones.

**The longer crowd (run 12-30, judged 12-31).** `scripts/long_crowd.py`: 100 tastes, 500 visits, each one agent breeding 4 generations of 8 from a world that others may
have worked on. Beside it the same with random choices, then illumination, all from the same 62 clean starting worlds, 16,000 bred worlds each. Two blind tests: are its
worlds better than random picking's, and does it find worlds worth keeping that lie outside everything the other two bred (`scripts/long_score.py`)? The run kept its rules; the
crowd's later worlds have 6.5 agents' visits behind them (first crowd: 1.65), random picking's 5.3.
**Result: the crowd's sheets ranked above random picking's on 28 of 30 blind screens (21 needed). The second test missed:** its worlds outside the others' are no more than random's
(299 and 300), Felix would keep more of them (78% against 62%), 1.27 times random's finds where 1.5 was needed. One run each, one rater. Open: whether breeding matters or the crowd is only a
good filter. `scripts/long_view.py` makes a page that shows every world's evolution.

**Seeing it:** `scripts/world_viewer.py` opens the world viewer (`web/worlds`): a gallery per search, any world running live with brushes that add, delete or shuffle matter, its path
back to the starting world with the agents' tastes, and the searches side by side by kind of look. `scripts/world_pack.py` makes its files from finished runs.

## Lead 3: AI agents in richer worlds (idea)
**Idea:** add more kinds of matter, which adds kernels by itself (4 kinds need 16, 6 need 36). At some point nobody can build such a world by hand and random
search may stop working, but many agents can try tens of thousands of times.

**Outline so far:** name a behaviour, let an agent pick the closest world from a random pool, then build toward the behaviour one new kind of matter at a
time. A first target Felix likes is a cycle: a body shoots off parts, they roam, merge, and it shoots again. A tool that takes a described sequence
of behaviours and finds a world doing something like it could be a paper by itself.

**Known so far**, from small free checks (ten starting worlds, no Jev):
- A fourth kind can join without wrecking the old body: 19 of 20 stay recognisable when it pushes back weakly, 7 of 20 when it pushes back fully.
- Random worlds with more kinds showed no sign of more parts with different jobs.

**Open:** how the search would work (one layer at a time or all together), how to check a behaviour without the search gaming the check, and whether three
kinds of matter can already do the target. That last one is the fair opponent.

## Set aside
- **One judge steering one search** (October and November: Jev in MAP-Elites, goal-steered expeditions with Gemini). In the full run no stage clearly
  raised Felix's interest, though the tests were small. An earlier hill climber did (11 of 12 against its starting worlds), then went flat, and it was
  never compared with random picking.
- **Word library** (December): a world for every noun, or for names Gemini gives. Breeding toward words helped little; naming finished worlds
  gave about as many confirmed words.
- **Behaviour as the thing to search for:** from stills, Jev can tell that something splits or merges, but not rotation, arms or churning, and it sees
  too many reactions when a world is disturbed.

## What these runs taught us
- **Random worlds are a strong opponent here,** probably because matter can't vanish. Always compare with random picking at the same number of worlds, and
  put random worlds through the same filter.
- **A search takes the easiest way to its score.** Matching pictures gives the look, not the event.
- **A model that judges "does this fit the description?" is more reliable than one asked "is this interesting?"** On interest in these
  worlds, Jev agreed with Felix no better than a coin.
- **Worlds are chaotic:** regrow them on the same kind of machine, or details differ.
- **One failed test doesn't settle an idea.** Say whether something failed or was too small to tell.

## Running things
- GPU runs are on Colab: `colab/library.ipynb` (word library, crowd, yardstick, pilot; section 20 is the newest) and `colab/mace.ipynb` (older runs and lead 1).
- Lead 1: `asal_target.py`, `nca_target.py`, `gif_target.py`, `count_judge.py`. Lead 2: `taste_read.py`, `taste_search.py`, `taste_audit.py`,
  `beyond_random.py`, `goal_read.py`, `breed_pays.py`, `breed_audit.py`, `outside.py`, `long_crowd.py`, `long_audit.py`, `long_score.py`, `long_view.py`, `world_pack.py`, `world_viewer.py`. Lead 3 has no code here yet. The README's table covers the shared code in `src/lenia/`.
- Every script's docstring lists its commands and an offline dry run. Most read earlier runs from `runs/`; ask Felix for the folders you need.
