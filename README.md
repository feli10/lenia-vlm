# lenia-vlm

Open-ended evolution of MaCE-Lenia worlds (a mass-conserving Lenia, 160 x 160, three channels), steered by
foundation models. **Jev** (TypeSafe), a cheap decision model that only chooses between two pictures, does
everything frequent: entry duels, surprise detection, steering. A **generative VLM** is called only for rare
decisions: naming what is new and reviewing where an expedition is heading. **Luna** (OpenAI Decisions via
OpenRouter) and blind human ratings are held-out judges and never drive search.

**Status:** see [docs/STATUS.md](docs/STATUS.md): what works, the current stage, and the next directions.

## Setup

```bash
uv sync                     # uv sync --extra gpu for PyTorch (needed for the DINOv2 form axis)
uv run pytest               # offline, a few seconds; tests/test_golden.py guards cache compatibility
cp .env.example .env        # then add your keys: OPENROUTER_API_KEY (Luna, open-weights VLMs), TYPESAFE_API_KEY (Jev),
                            # GOOGLE_CLOUD_PROJECT (Vertex Gemini; after `gcloud auth application-default login`)
```

No keys needed to try it: an offline MAP-Elites run with fake judges (about 30 s on a CPU):

```bash
uv run python scripts/mace_qd.py run --out /tmp/qd-dry --judge fake --embed-model fake --iterations 3 --batch 8 \
    --init 8 --size 96 --warmup 200 --render 120 --gap 40
```

GPU runs go on Colab: `colab/mace.ipynb` (the word-library side project: `colab/library.ipynb`). Run folders live in Google Drive `lenia-runs/` and are
rsynced to `runs/` (git-ignored) for analysis on the Mac. Most scripts other than `mace_qd.py run` read
earlier runs from there; ask Felix for the folders you need.

## Code

| File | What it is |
|---|---|
| `src/lenia/sim.py`, `backend.py` | the Lenia / MaCE update (numpy `Batch`, PyTorch `TorchBatch`), numpy or GPU |
| `src/lenia/mace.py` | MaCE worlds as the search sees them: `simulate`, the 2x2 `picture`, `founders`, `mutate`, `texture`, `bodies` |
| `src/lenia/judge.py` | pairwise and multiple-choice judges (Jev, Luna, fake) with a persistent cache; several questions per request (`MultiQuery`; about one picture, `AskQuery`) |
| `src/lenia/describe.py` | the generative VLM (names, reviews): Vertex Gemini, OpenRouter, fake; cache and spend cap. Another provider is one method |
| `src/lenia/prompts.py` | **every prompt**: judge duels (complexity, surprise, interest, steer, attain, verify), goal menus, and the VLM's namer and review (`GEN`); texts are frozen by the cache |
| `src/lenia/embed.py` | DINOv2 embedder (the form axis); `ClipScorer` (CLIP text-target scores, `transformers`) |
| `src/lenia/rating.py` | local pages for rating yourself: pairs (left / right) and single worlds (unusual / typical / unsure) |
| `src/lenia/stats.py` | AUC with a permutation p-value, one-sided Fisher test |
| `src/lenia/render.py`, `seeds.py`, `sample.py`, `config.py` | colours, the smoothed-noise start, random rules, config (`configs/lenia.yaml`: the judges) |
| `scripts/mace_qd.py` | MAP-Elites base search (islands, form axis, surprise archive `--sarch`) |
| `scripts/goal_session.py` | goal-steered sessions with library v3 goals (`data/goal_library_v3.json`), the expedition machinery |
| `scripts/qd_compare.py` | compare archives with held-out Luna, then your blind "unusual?" ratings (`rate`) |
| `scripts/stage1.py` | Stage 1 of the escalation loop: `triggers` (re-score the surprise archive, best per lineage), `expedition --arm L/N/NR/NS` (guarded expeditions, simulation cache, one review for NR/NS), `check` (held-out Luna, end vs start; gate 0c) |
| `scripts/fullrun.py` | the full open-ended run (seed 1): rounds of map search, triggers (map + archive, memory in the panel), aim goals, NS-aim expeditions, feedback of their ends into the map; the ledger; the gallery (Bradley-Terry, Swiss tournament, diversified shortlist, Gemini's pick); the map-only baseline forks after round 1 |
| `scripts/fullcheck.py` | checks a full run from what it stored, finished or not: per-round table, ends vs starts on the aim duel with controls, ends on neutral ground (Swiss + Bradley-Terry), map, sheets and GIFs |
| `scripts/fullrate.py` | the full run's blind rating session (goal steering with controls, refinement sources, gallery vs random) and the judge test: Jev and Gemini (stills or film strips) on Felix's pairs, agreement with him |
| `scripts/motionbench.py` | motion benchmark, Stage A: can Jev see motion? Pairs where the simulation says which world changes more (and frozen copies), scored on seed 1's picture (R0) and four other pictures of the same frames; Felix's 10-pair truth check; Gemini on a film strip only if no picture works |
| `scripts/ratebench.py` | rating benchmark: can Jev make Felix's film-based calls from stills? His decided seed-1 pairs (interest and goal), five still pictures x two questions (the pipeline's, or judge as a film), agreement with him vs R0 and the free change measure |
| `scripts/breed.py` | breed MaCE-Lenia worlds by hand, Picbreeder style: a local page shows a parent and its mutants as films (grown and filmed exactly as the map and rating sessions do), click to select, choose the mutation strength, star, go back; starts from random founders or a run's map elites; every generation and pick is logged for later analysis |
| `scripts/maptest.py` | map-prompt test: the base search with the user's aim as entry duel (`mace_qd.py run --like --aim`) vs "complex, life-like": map and texture `stats`, a blind matched-cell interest session (`build`, `rate`, `report`) |
| `scripts/nca_target.py` | NCA baseline for the GIF target (12-03): ASAL's NCA network and temporal-target recipe (truncated backpropagation through time, pool 256), trained from the clip's first frame with pixel MSE or CLIP, or with text prompts from random circles (`--objective clip-text`, the reproduction of ASAL's Fig 4); `eval` gives `asal_target.py eval`'s measures plus generalisation starts |
| `scripts/vocab_check.py` | word library, step 0 (12-12): the THINGS nouns looked up in a saved ASAL illumination run (Semantic Recall per snapshot, each noun's best world, CLIP vs held-out SigLIP2 agreement against a shuffled control); no simulation, Colab `colab/library.ipynb`; `--render` redraws the worlds (colour check) |
| `scripts/word_verify.py` | word library, Phase 1 (12-14): is a world's CLIP / SigLIP2 top noun real? Jev picks each world's look-alike from 4 nouns + "none" (claims vs random THINGS nouns, both orders, a shuffled-claims control); Felix answers a blind 40 on `blind.html`; the report says whether Jev can stand in for him; Mac, about $0.05. `--render gbr|brg|mass` asks the same on the worlds with colours swapped or as gray mass, `colour` compares (Felix's colour question) |
| `scripts/word_map.py` | word library, Phase 2 (12-14): word-cell MAP-Elites (an Innovation Engine: every THINGS noun a cell, CLIP zero-shot probability averaged over three palettes, catch-all words in the softmax, goal switches logged) at the ASAL illumination run's settings and budget; Colab `colab/library.ipynb` section 6, ~5.4 h T4. `--parents lineage` draws a seed lineage first (section 7); `--budget` on a resume extends a short run |
| `scripts/word_grow.py` | word library, Phase 3 (12-17): the word map with an open vocabulary. Cells start empty; every 10 iterations a namer adds words for 16 worlds just made: Gemini Pro (`--grow vlm`, `prompts.WORD_NAMER`) or CLIP's top THINGS noun at the VLM run's counts (`--grow lookup --pair`); every word scored against one fixed THINGS background, so THINGS words score as in `word_map.py`; `after` has the VLM name a word map's archive (arm H); Colab `colab/library.ipynb` section 9 |
| `scripts/cell_verify.py` | word library, Phase 3 (12-17): one check for every arm's cells. Jev picks each cell's world's look-alike from its word, 3 random THINGS nouns and none, against the same menu on a common pool world (control); SigLIP2 top 5 held out; Felix's blind 40 and the 70% gate on VLM words; per-start and pooled comparisons of verified cells above control |
| `scripts/word_judge.py` | word library, Phase 3b (12-25): `word_map.py`'s fixed-vocabulary search with Jev in the loop. CLIP proposes a challenger for a word's cell, and it must also win Jev's duel "which looks more like <word>?"; `pairs`, `ask` and `report` put the two runs' worlds for the same word to Felix (blind) and Luna, who never steer; Colab `colab/library.ipynb` section 11 |
| `scripts/change_read.py` | behavior (12-26): can Jev name what happens in a world from its keyframes? 30 films with one clear change (or none), shown as five moments, first and last, or the last only, forwards and reversed; Mac, about $0.02 |
| `scripts/change_ask.py` | behavior (12-26): the same with one yes/no question per behavior, 15 questions per picture in one request; 40 new random films that Felix labels first (`runs/change-read/new40`), breaks and joins against his ticks; Mac, about $0.04 |
| `scripts/poke_ask.py` | behavior (12-26): how a world reacts to a poke (cut, meets a copy, scooped, scrambled, fed), read by Jev from two end pictures and compared with Felix's labels of the same 60 clips (`runs/poke-read`); Mac, 1 to 2 cents |
| `scripts/taste_read.py` | crowd of tastes, step 1 (12-26): do 100 short tastes (`prompts.TASTES`) make Jev pick different worlds? All asked about the same 60 worlds, one request per picture, twice; movement tastes also with drawn paths and with close moments, against movement measured in the simulation; `ask`, `cards` (Felix, blind), `report`; `one`: can Jev use the single taste of the search's `one` arm ($0.01)?; `words`: seven stricter wordings of it, one picked by a fixed rule ($0.01). Mac, about $0.07 |
| `scripts/taste_search.py` | crowd of tastes, step 2 (12-26): agents with one short taste each breed worlds, Jev choosing the child that fits the taste best (comma selection, mutation 2.0 to 0.8). `run --starts`: the pilot, ten tastes from the same starts and the same children, with `cards` (Felix, blind) and `report`; `run --sessions`: the search, arms `crowd`, `one`, `none`, each session starting from the best of 20 archive worlds and publishing one; `compare` (blind sheets for Felix, DINOv2 variety, seed families) and `verdict`; Colab `colab/library.ipynb` sections 12 (pilot, 13 min T4, $0.08) and 13 (search, ~80 min a run, about $1.00 for three) |
| `scripts/taste_audit.py` | checks a `taste_search.py` run against its written rules from the saved files alone (archive, litters, choices, mutation, speckle rule, answers, films); written apart from it, called after every round, stops the run if a rule broke; prints nothing about how arms compare |
| `scripts/map_view.py` | word library viewer (12-17): the worlds of several runs on one shared CLIP map (PCA, or t-SNE with scikit-learn) in a page to open in a browser: pan/zoom thumbnails by run, search a word, inspect a world's lineage, top nouns, Jev pick and cells; no simulation, anywhere |
| `scripts/world_viewer.py`, `scripts/world_pack.py` | **the world viewer** (2027-01-01): `world_pack.py` turns finished runs into world files (one format for every experiment), `world_viewer.py` opens the page (`web/worlds`): a gallery per search, worlds running live with brushes that add, delete or shuffle matter, every world's path with the agents' prompts, and searches compared by kind of look. Nothing to install on the viewing computer |
| `scripts/gates.py` | Stage 0 gates: 0e (several questions per request), 0d (verify) |
| `scripts/clipbench.py` | CLIP targeted-search bench: which search settings steer toward a text target (inheritance vs regrowth, mutation strength, sep-CMA-ES, local control); no API calls |
| `scripts/bakeoff.py` | gate 0a: which VLM names the triggers (`ping`, `names`, `verify`, `rate`, `report`) |
| `scripts/res_check.py` | gate 0f: Jev on smaller pictures (done; keep for reference) |
| `scripts/pin_check.py` | confirms the pinned Jev version answers like our past results (~$0.015) |

Each script's docstring lists its commands, including an offline `--judge fake` dry run.

`archive/` holds earlier phases (classic Lenia, the alive classifier, VLM distillation, the hill climber,
learnable novelty, the surprise-detector and goal-matching experiments) and their docs and notebook. It is not imported by anything live.
