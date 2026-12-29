"""Every judge prompt of the live pipeline, in one place.

Pairwise duels: {A} and {B} name the two images ("the first image" / "the second image" for the OpenRouter
Decisions API, the state keys `first` / `second` for Jev). Multiple choice: {W} names the image, {ABOUT} the
aspect asked about. Ids are stable and the full text goes into the judge cache key, so editing a prompt
invalidates its cached answers; tests/test_golden.py fails on any change to these texts.

The four "You are shown ... worlds from a mass-conserving variant of Lenia" preambles differ slightly in wording.
That is historical, and kept on purpose: unifying them would change the text and so every cache key.

Gathered here verbatim on 2026-10-28 from lenia/mace.py (complexity), scripts/surprise_check.py (surprise),
scripts/goal_session.py (interest, steer, attain, session menus). verify_prompt added 2026-10-29 (gate 0d).
The library-v3 menus of the goal-matching experiment are in archive/scripts/goal_groups.py.
The classic-Lenia creature prompts (appeal, curate, dual views, radical arm) are in archive/src_lenia/prompts_classic.py.
"""
from __future__ import annotations

PROMPTS: dict[str, dict[str, str]] = {}


# ---------- pairwise duels ----------

# Map entry (complexity duel vs the cell's incumbent) and the expedition floor.
COMPLEXITY = "evolve_complexity_world"
PROMPTS.setdefault(COMPLEXITY, {
    "instructions": ("You are shown two worlds from a mass-conserving variant of Lenia, a continuous cellular automaton "
                     "used in artificial-life research. Each image shows one whole world as four snapshots taken a few "
                     "time apart, long enough to show movement and change, in reading order (top-left, top-right, "
                     "bottom-left, bottom-right); the colours are "
                     "three interacting chemical channels. The two images are {A} and {B}. We are running an "
                     "evolutionary process whose goal is to reach more complex, life-like structure over many "
                     "generations. Which world would you choose as the parent for the next generation?"),
    "first": "I would choose the world in {A} as the parent.",
    "second": "I would choose the world in {B} as the parent.",
})


# Aim-conditioned map entry (map-prompt test, 11-04; handoff "Stage 1 aim-conditioned goals", road map step 2): the
# entry duel with its goal sentence replaced by the user's aim. Every other word is COMPLEXITY's except its typo "a few
# time apart", which becomes "some time apart" (the surprise duel's wording; Felix 11-04: this prompt goes on into the
# full run, so the typo isn't carried forward; COMPLEXITY keeps it, since its caches and runs depend on its text).
# Registered per aim; the id hashes the full instruction text. Felix 11-03: "complex" may reward texture.
def map_prompt(aim: str) -> str:
    import hashlib
    head = PROMPTS[COMPLEXITY]["instructions"].replace("taken a few time apart", "taken some time apart")
    head = head[:head.index("The two images are {A} and {B}.") + len("The two images are {A} and {B}.")]
    text = (head + " We are running an evolutionary process over many generations, aimed at this, in the user's words: "
            f"\"{aim}\". Which world would you choose as the parent for the next generation?")
    pid = "map_aim_" + hashlib.sha1(text.encode()).hexdigest()[:12]
    PROMPTS.setdefault(pid, {"instructions": text, "first": PROMPTS[COMPLEXITY]["first"],
                             "second": PROMPTS[COMPLEXITY]["second"]})
    return pid

# The surprise detector (validated: archive/scripts/surprise_check.py validate, runs/surprise-val).
SURPRISE = "surprise_unusual_interesting"
PROMPTS.setdefault(SURPRISE, {
    "instructions": ("You are shown two worlds from a mass-conserving variant of Lenia, a continuous cellular automaton "
                     "used in artificial-life research. Each image shows one whole world as four snapshots taken some time "
                     "apart, in reading order (top-left, top-right, bottom-left, bottom-right); the colours are three "
                     "interacting chemical channels. The two images are {A} and {B}. Which world shows something more "
                     "unusual and interesting: a distinct feature or behaviour that stands out, rather than just more or "
                     "less of the same, a different size, or a different colour?"),
    "first": "The world in {A} shows something more unusual and interesting.",
    "second": "The world in {B} shows something more unusual and interesting."})


# Goal-session interest check (held-out comparisons of goal vs free branches).
WORLD = ("You are shown {N} from a mass-conserving variant of Lenia, a continuous cellular automaton used in "
         "artificial-life research. Each image shows one whole world as four snapshots taken some time apart, long "
         "enough to show movement and change, in reading order (top-left, top-right, bottom-left, bottom-right); the "
         "colours are three interacting chemical channels.")
INTEREST = "goal_session_interest"
PROMPTS.setdefault(INTEREST, {
    "instructions": WORLD.replace("{N}", "two worlds") + " The two images are {A} and {B}. Which world is more "
                    "interesting as artificial life: richer structure or behaviour, more like something alive, more "
                    "worth exploring further?",
    "first": "The world in {A} is more interesting.", "second": "The world in {B} is more interesting."})


# Goal prompts, registered per goal: steer drives an expedition; attain is the held-out check (Luna).
def steer_prompt(g: dict) -> str:
    pid = f"goal_steer_{g['id']}"
    PROMPTS.setdefault(pid, {
        "instructions": WORLD.replace("{N}", "two worlds") + " The two images are {A} and {B}. We are steering an "
                        f"evolutionary process toward a goal. The world it started from showed this: {g['sees']}. "
                        f"The goal: {g['push']}. Which world would you choose as the parent for the next generation, "
                        "to move toward this goal?",
        "first": "I would choose the world in {A} as the parent.",
        "second": "I would choose the world in {B} as the parent."})
    return pid


def attain_prompt(g: dict) -> str:
    pid = f"goal_attain_{g['id']}"
    PROMPTS.setdefault(pid, {
        "instructions": WORLD.replace("{N}", "two worlds") + " The two images are {A} and {B}. Both descend from a "
                        f"world that showed this: {g['sees']}. We wanted this change: {g['push']}. Which world shows "
                        "this change more clearly?",
        "first": "The world in {A} shows it more clearly.", "second": "The world in {B} shows it more clearly."})
    return pid


# Verify (gate 0d, Stage 1 logs it): given a description of one world, which of two worlds does it describe? The true
# world meets a near decoy (same lineage) and two random map worlds, both orders. Registered per description; the id
# hashes the text, so library entries and VLM-written names share one scheme.
def verify_prompt(sees: str) -> str:
    import hashlib
    pid = "verify_" + hashlib.sha1(sees.encode()).hexdigest()[:12]
    PROMPTS.setdefault(pid, {
        "instructions": WORLD.replace("{N}", "two worlds") + " The two images are {A} and {B}. Someone looked at one "
                        f"of these two worlds and described what it shows: \"{sees}\". Which world were they describing?",
        "first": "They were describing the world in {A}.",
        "second": "They were describing the world in {B}."})
    return pid


# ---------- multiple choice: matching a world to a goal-library entry (goal sessions, arm L) ----------

NONE = "none"


# The five groups a goal session steers by, and its matching instructions (goal_session.py).
STEER = {"interior": "the inside of the main body", "shape": "the overall shape and size of the main body",
         "surroundings": "what is around the main body",
         "bodies": "how many bodies there are and how they relate to each other",
         "change": "how the world changes between the snapshots"}
SESSION_MATCH = (WORLD.replace("{N}", "one world").replace("Each image shows", "The image {W} shows") +
         " Looking only at {ABOUT}, which description best matches this world? If none of them fits, choose "
         "\"None of these fits.\"")


# ---------- generative VLM (lenia.describe): system text, user template with {fields}, JSON fields returned ----------

GEN: dict[str, dict] = {}

_GEN_SYSTEM = ("You help run an artificial-life experiment. We evolve worlds of a mass-conserving variant of Lenia, a "
               "continuous cellular automaton: each world is a 160 x 160 grid with three interacting chemical channels, "
               "shown as colours, and every world grows from the same small square of noise. A cheap judge model, which "
               "can only choose between two pictures, does the frequent work; you are asked only for rare decisions "
               "that need words. Answer with one JSON object and nothing else.")
_FRAMES = ("Each image shows one whole world as four snapshots taken some time apart, long enough to show movement and "
           "change, in reading order (top-left, top-right, bottom-left, bottom-right).")

# Arm N: name what is new about a trigger world, as a goal the cheap judge can verify and steer by (sees -> verify and
# the steer/attain prompts' "the world it started from showed this"; push -> "the goal").
NAMER = "namer_v1"
GEN.setdefault(NAMER, {
    "system": _GEN_SYSTEM + " The cheap judge has flagged one world as surprising compared with what the run usually "
              "produces. Your description will be used by the cheap judge to pick this world out from others, and to "
              "steer its descendants.",
    "user": ("Image 1 is the flagged world. Images 2-5 are typical worlds from the same run, for contrast. " + _FRAMES +
             "\n\nReturn {\"sees\": ..., \"push\": ...}:\n"
             "- sees: what Image 1 shows that the typical worlds do not: one concrete, visible feature or behaviour that "
             "sets it apart, described so that someone could point to it in the picture (one sentence, at most 25 words). "
             "Not just a different colour, size or amount of the same thing.\n"
             "- push: one change to its descendants that would develop that feature further, as an instruction starting "
             "with \"make\" (one sentence, at most 20 words). It must be visible in snapshots like these.\n\n"
             "Descriptions already given to other worlds in this run (do not reuse them; if Image 1's most distinctive "
             "feature is one of these, describe a different one):\n{names}"),
    "fields": ["sees", "push"]})

# Aim-conditioned namer (Stage 1, 11-04; project doc "Handoff - Stage 1 aim-conditioned goals"). The user's open-ended
# aim becomes an input: the push is the change to the "sees" feature that would most move the world toward the aim.
# What changed from namer_v1 and why (v4 ratings, 11-03: N's goals on the floor triggers lost 0-6 on interest to the
# library's, and all asked for "more of it": spawn, bud, split, a larger colony):
# - v1's push had to "develop that feature further", which reads as "more of it"; it now serves the aim.
# - v1's "It must be visible in snapshots like these" read as "static"; it is now stated as a fact about the system
#   (the judge compares four snapshots, which show shapes and how they change over time), not as a rule.
# - No list of banned goal types (Felix 11-03: a change of approach, not patches). Kept from v1: the contrast with
#   typical worlds, the concrete "sees", the "make ..." push and its length (the attain prompt and the captions read
#   it), and the run's earlier names (so triggers get different features).
AIM_ALIFE = "more interesting as artificial life: richer structure or behaviour, more like something alive"
NAMER_AIM_V1 = "namer_aim_v1"
GEN.setdefault(NAMER_AIM_V1, {
    "system": _GEN_SYSTEM + " The cheap judge has flagged one world as surprising compared with what the run usually "
              "produces. Your description will be used by the cheap judge to pick this world out from others, and to "
              "steer its descendants toward the aim of the experiment.",
    "user": ("The aim of this experiment, in the user's words: \"{aim}\"\n\n"
             "Image 1 is the flagged world. Images 2-5 are typical worlds from the same run, for contrast. " + _FRAMES +
             "\n\nReturn {\"sees\": ..., \"push\": ...}:\n"
             "- sees: what Image 1 shows that the typical worlds do not: one concrete, visible feature or behaviour that "
             "sets it apart, described so that someone could point to it in the picture (one sentence, at most 25 words). "
             "Not just a different colour, size or amount of the same thing.\n"
             "- push: the change to that feature that would most move this world toward the aim, as an instruction "
             "starting with \"make\" (one sentence, at most 20 words).\n\n"
             "The cheap judge will compare descendants with Image 1 using four snapshots like these, which show both the "
             "shapes in each snapshot and how they move or change from one snapshot to the next; it can follow a change "
             "only if that change shows in them.\n\n"
             "Descriptions already given to other worlds in this run (do not reuse them; if Image 1's most distinctive "
             "feature is one of these, describe a different one):\n{names}"),
    "fields": ["sees", "push"]})

# v2 (11-04, after v1's 12 goals): 9 of 12 pushes asked for buds, eggs or split-off pieces to grow into new organisms,
# swim away or form a colony. In MaCE-Lenia that cannot happen: mass is conserved, so a piece takes its mass from the
# body and stays small unless pieces merge again (Felix 11-04). The model was never told this. v2 adds the substrate's
# mass budget as a fact (_MASS, to be shared with the aim-aware review); nothing else changes, and no goal type is banned.
_MASS = ("How these worlds work: each chemical channel's total mass is fixed. A world never gains or loses mass; it only "
         "moves it around, and every world starts with the same amount. So when a body splits or something buds off, the "
         "pieces share the mass the body had. A piece cannot grow by itself: it grows only by merging with other pieces "
         "or drawing mass from them, and pieces that drift apart stay small.")
NAMER_AIM_V2 = "namer_aim_v2"
_u = GEN[NAMER_AIM_V1]["user"]
_cut = "\n\nReturn {"
assert _cut in _u
GEN.setdefault(NAMER_AIM_V2, {"system": GEN[NAMER_AIM_V1]["system"], "user": _u.replace(_cut, "\n\n" + _MASS + _cut, 1),
                              "fields": ["sees", "push"]})

# v3 (11-04, after v2): the "grow into new organisms" pushes were gone, but 8 of 12 goals still asked for division or
# detaching. Their "sees" was a division event: the triggers are surprise-flagged, and in these worlds a splitting
# event is often what stands out, so "sees = what is most distinctive" + "push develops sees" yields division. Where
# "sees" was a body (L55, L19, L46, L22), v2's goals were good. v3 separates what is distinctive from what to develop,
# as a Picbreeder user does: list 2-3 distinctive features, then build on the one with the most potential toward the
# aim. Everything else is v2's text.
NAMER_AIM = "namer_aim_v3"
_old_spec = GEN[NAMER_AIM_V2]["user"][GEN[NAMER_AIM_V2]["user"].index("Return {"):GEN[NAMER_AIM_V2]["user"].index("- push:")]
_new_spec = ("Return {\"features\": [...], \"sees\": ..., \"push\": ...}:\n"
             "- features: two or three things Image 1 shows that the typical worlds do not, each one concrete, visible "
             "feature or behaviour, described so that someone could point to it in the picture (at most 25 words each). "
             "Not just a different colour, size or amount of the same thing.\n"
             "- sees: the one of those features with the most potential toward the aim, given how these worlds work: "
             "the starting point the descendants will build on (copy or shorten it; one sentence, at most 25 words).\n")
assert _old_spec.startswith("Return {") and "- sees:" in _old_spec
GEN.setdefault(NAMER_AIM, {"system": GEN[NAMER_AIM_V2]["system"],
                           "user": GEN[NAMER_AIM_V2]["user"].replace(_old_spec, _new_spec, 1),
                           "fields": ["sees", "push"]})      # "features" (a list) passes through describe.parse as an extra key

# Arm N+R: one scheduled review of an expedition (continue / refine only in Stage 1).
REVIEW = "review_v1"
GEN.setdefault(REVIEW, {
    "system": _GEN_SYSTEM + " Here you review an expedition: the descendants of one world, steered toward a goal by "
              "the cheap judge.",
    "user": ("We are steering the descendants of a world toward a goal, one generation at a time. Each generation, "
             "{mutants} mutants of the current parent are made, and the cheap judge accepts the one that best moves "
             "toward the goal, if any. " + _FRAMES + "\n\nImage 1 is the world the expedition started from. Image 2 is "
             "the current parent, after {gens} of {total} generations.\nThe world it started from showed this: {sees}\n"
             "The goal: {push}\nSo far: {progress}\n\nDecide for the remaining generations:\n"
             "- \"continue\": keep the goal as it is.\n"
             "- \"refine\": keep what the start showed, but change the goal's direction.\n"
             "Return {\"decision\": \"continue\" or \"refine\", \"push\": the goal for the remaining generations "
             "(the same text if you continue; an instruction starting with \"make\", at most 20 words), "
             "\"why\": one short sentence}."),
    "fields": ["decision", "push", "why"]})


# Stage 1 review prompts (10-29, after gate 0b): review_v1 let "refine" drift into switching to a new feature about half
# the time. Refine and switch are now separate options, so arms differ by one component:
#   N+R: continue / refine (REVIEW_R);  N+S: continue / refine / switch (REVIEW_S). One review per expedition in Stage 1.
_REVIEW_HEAD = ("We are steering the descendants of a world toward a goal, one generation at a time. Each generation, "
                "{mutants} mutants of the current parent are made, and the cheap judge accepts the one that best moves "
                "toward the goal, if any. " + _FRAMES + "\n\nImage 1 is the world the expedition started from. Image 2 is "
                "the current parent, after {gens} of {total} generations.\nThe world it started from showed this: {sees}\n"
                "The goal: {push}\nSo far: {progress}\n\nDecide for the remaining {left} generations (the goal will not be "
                "reviewed again):\n"
                "- \"continue\": keep the goal as it is.\n"
                "- \"refine\": keep the same target, the feature the start showed, and rewrite the goal's direction so the "
                "judge can make progress on it. Do not change to a different feature, even one that has appeared since.\n")
_PUSH_SPEC = "an instruction starting with \"make\", at most 20 words"

REVIEW_R = "review_refine_v2"
GEN.setdefault(REVIEW_R, {
    "system": GEN[REVIEW]["system"],
    "user": (_REVIEW_HEAD + "Return {\"decision\": \"continue\" or \"refine\", \"push\": the goal for the remaining "
             f"generations (the same text if you continue; {_PUSH_SPEC}), \"why\": one short sentence}}."),
    "fields": ["decision", "push", "why"]})

REVIEW_S = "review_switch_v1"
GEN.setdefault(REVIEW_S, {
    "system": GEN[REVIEW]["system"],
    "user": (_REVIEW_HEAD + "- \"switch\": drop the target and pursue a different feature that has appeared in the "
             "current parent. Reaching anything takes commitment: switching throws away the progress made on the current "
             "goal, and only the remaining generations are left for the new one. Switch only if the new feature is clearly "
             "more promising than the current goal and can be developed within them.\n"
             "Return {\"decision\": \"continue\", \"refine\" or \"switch\", \"sees\": what the rest of the expedition "
             "builds on (the start's description unchanged, unless you switch; if you switch, the new feature in Image 2: "
             "one concrete, visible feature, at most 25 words), \"push\": the goal for the remaining generations (the same "
             f"text if you continue; {_PUSH_SPEC}), \"why\": one short sentence}}."),
    "fields": ["decision", "sees", "push", "why"]})


# Aim-aware review for expedition v4 (arm NS-aim, 11-04; handoff "Stage 1 aim-conditioned goals"): one review at
# step 5 of 10. Differs from review_switch_v1 in what it sees and what it judges by: the user's aim; the mass budget
# (_MASS); v4's step (children, shortlist, comma selection); the per-generation goal scores; and three other recent
# descendants (the most surprising unchosen judged children of the last three generations, by Jev's surprise score),
# so "switch" can move to a new stepping stone from the population instead of only re-reading the current parent.
# Kept from review_switch_v1: continue / refine / switch, one review per expedition, and switching stated as costly
# (Felix 10-29: commit to a goal for a while). The judge fact is the aim namer's.
REVIEW_AIM = "review_aim_v1"
GEN.setdefault(REVIEW_AIM, {
    "system": _GEN_SYSTEM + " Here you review an expedition: the descendants of one world, steered toward a goal by "
              "the cheap judge in service of the experiment's aim.",
    "user": ("The aim of this experiment, in the user's words: \"{aim}\"\n\n"
             "We steer the descendants of a world toward a goal, one generation at a time. Each generation, {children} "
             "mutants of the current parent are made, {judged} of them are judged against the expedition's reference "
             "world, and the one that best shows the goal becomes the next parent. " + _FRAMES + "\n\n" + _MASS + "\n\n"
             "Image 1 is the world the expedition started from. Image 2 is the current parent, after {gens} of {total} "
             "generations. Images 3, 4 and 5 are other recent descendants, not chosen, that the cheap judge found the "
             "most surprising.\nThe world it started from showed this: {sees}\nThe goal: {push}\n"
             "The cheap judge's goal score for each generation's parent against the start (0.5 = no visible change, "
             "1 = clearly further): {progress}\n\n"
             "Decide how to spend the remaining {left} generations (there is no later review). Judge by the aim, not "
             "only by the goal's score:\n"
             "- \"continue\": keep the goal.\n"
             "- \"refine\": keep building on the current parent's feature, with a new goal for it.\n"
             "- \"switch\": build on Image 3, 4 or 5 instead: that world becomes the parent, with its own feature and "
             "goal. Switching drops the progress made on the current goal and leaves only the remaining generations for "
             "the new one, so switch only if that world is clearly the more promising start toward the aim.\n\n"
             "The cheap judge compares descendants with the reference world using four snapshots like these, which show "
             "both the shapes in each snapshot and how they move or change from one snapshot to the next; it can follow "
             "a change only if that change shows in them.\n\n"
             "Return {\"decision\": \"continue\", \"refine\" or \"switch\", \"image\": 3, 4 or 5 if you switch "
             "(otherwise null), \"sees\": the feature the remaining generations build on (the description above, "
             "unchanged, unless you switch; if you switch, one concrete, visible feature of that image, at most 25 "
             "words), \"push\": the goal for the remaining generations (the same text if you continue; otherwise an "
             "instruction starting with \"make\", at most 20 words), \"why\": one short sentence}."),
    "fields": ["decision", "sees", "push", "why"]})      # "image" passes through describe.parse as an extra key

# Goal-progress judge for the generative VLM (goal check after arm L, 10-29): the attain question, asked of Gemini as a
# third judge beside Jev and Luna, to see which agrees with Felix's blind ratings.
GOAL_JUDGE = "goal_judge_v1"
GEN.setdefault(GOAL_JUDGE, {
    "system": _GEN_SYSTEM + " Here you compare two worlds of one lineage against a goal.",
    "user": ("Image 1 and Image 2 are two worlds; one descends from the other. " + _FRAMES + "\n\nThe lineage started "
             "from a world that showed this: {sees}\nThis change was wanted: {push}\n\nWhich image shows this change "
             "more clearly? Judge only the change asked for, not which world is nicer.\n"
             "Return {\"choice\": \"1\" or \"2\", \"why\": one short sentence}."),
    "fields": ["choice", "why"]})


# Goal captions (Stage 1 v4, 11-02): the CLIP shortlist (48 children -> CLIP keeps the 16 closest to a caption that pass
# the motion floor -> Jev picks) is used only for goals whose end state can be pictured. CLIP scores one still, the
# bottom-right snapshot, so the caption describes that still; "none" sends the goal to the motion floor + a random 16.
# "start" captions the same aspect of the start world, for directional (change) scoring: CLIP's image change start ->
# child against the text change start -> end (Gal et al. 2021, StyleGAN-NADA). Arm L's library goals get hand-written
# captions in the same form (data/goal_library_v3_captions.json). No colours: a colour caption would let the shortlist
# select channel colour, not structure.
CAPTION = "goal_caption_v1"
GEN.setdefault(CAPTION, {
    "system": _GEN_SYSTEM + " Here you turn one goal into short picture captions for CLIP, an image-text model that "
              "helps shortlist the descendants that look most like the goal's end state.",
    "user": ("Image 1 is the world an expedition starts from. " + _FRAMES + "\nWhat it shows: {sees}\n"
             "The goal for its descendants: {push}\n\nCLIP sees only the last snapshot (bottom-right) of each world, as a single "
             "still picture, and scores how well it matches a caption. Return {\"end\": ..., \"start\": ...}:\n"
             "- end: what the last snapshot would show once the goal is reached, as a plain caption of 3 to 8 words, a "
             "noun phrase like the caption under a photo. Describe shapes, parts and how they are arranged, in everyday "
             "words; no colours, no words about movement, speed or timing, no Lenia or chemistry terms. If what the goal "
             "asks for is movement, rhythm or a change between snapshots, so that a world that reached it would look no "
             "different in one still, answer \"none\".\n"
             "- start: a caption of the same kind for the last snapshot of Image 1, describing the same aspect the goal "
             "changes, so the two captions differ mainly in what the goal changes; \"none\" if end is \"none\"."),
    "fields": ["end", "start"]})


# Gallery pick (full run, 11-05; project doc "Handoff - full run build (seed 1)"): the last step of a run. Scores pick the
# shortlist (Bradley-Terry ratings from every aim entry duel, a Swiss tournament among the cell champions, then at most
# two per lineage and one per cell); the generative VLM chooses the final set from it, judging the set as a whole. The
# shortlist is shown in random order. In the spirit of Sam's Picbreeder score tracking; the VLM choosing a set is ours.
GALLERY = "gallery_pick_v1"
GEN.setdefault(GALLERY, {
    "system": _GEN_SYSTEM + " Here you choose the gallery of a finished run: the worlds shown to the user as its result.",
    "user": ("The aim of this experiment, in the user's words: \"{aim}\"\n\n"
             "Images 1 to {n} are the run's best worlds by the cheap judge's scores, at most two from any one family of "
             "descendants, in no particular order. " + _FRAMES + "\n\n"
             "Choose the {k} worlds that together make the best gallery for the aim: each should be worth showing as a "
             "result for the aim on its own, and the set should be as varied as possible, so that no two show essentially "
             "the same thing. Judge by the structure and behaviour the worlds show, not by their colours.\n\n"
             "Return {\"picks\": [the {k} image numbers, best first], \"why\": one short reason per pick, in the same "
             "order, separated by semicolons}."),
    "fields": ["why"]})                                   # "picks" (a list) passes through describe.parse as an extra key

# Pairwise judge for the generative VLM (11-06; project doc "Full run (seed 1) - diagnosis"): the judge test asks Gemini
# the same pairs Felix rated blind, beside Jev, to see which agrees with him. One prompt for both questions and both
# inputs; the fields carry the layout (the four stills Jev sees, or eight frames of the film Felix sees), the question
# and, for goal pairs, the goal. Ours. (GOAL_JUDGE, goal_judge_v1, is the 10-29 goal-only version; kept for its cache.)
PAIR_JUDGE = "pair_judge_v1"
GEN.setdefault(PAIR_JUDGE, {
    "system": _GEN_SYSTEM + " Here you compare two worlds and answer one question about them.",
    "user": ("Image 1 and Image 2 are two worlds. {layout}\n\n{context}Question: {question}\n\n"
             "Answer from what the images show, not from what such worlds usually do. "
             "Return {\"choice\": \"1\" or \"2\", \"why\": one short sentence}."),
    "fields": ["choice", "why"]})
PAIR_LAYOUT = {
    "stills": _FRAMES,
    "strip": ("Each image shows one whole world as eight frames of a film, evenly spaced over the same stretch of time, "
              "in reading order (two rows of four), so you can see how it moves and changes."),
}


# ---------- motion benchmark, Stage A (11-07; project doc "Jev motion benchmark - spec") ----------
# Can Jev see how much a world changes, and does the picture fix it? One question for every configuration; the
# description of how to read the picture goes with the picture. R0 = the pipeline's grid and its own preamble (WORLD);
# the other configurations describe the time order and interval. Ours.
BENCH_FORMATS = ("grid", "line", "ghosts", "labels")
_ORDER = "The world wraps around at its edges. Compare the snapshots to see how the world changes over time"
BENCH_LAYOUT = {
    "R0": ("four snapshots taken some time apart, long enough to show movement and change, in reading order "
           "(top-left, top-right, bottom-left, bottom-right)"),
    "grid": ("four snapshots of the same world in time order, 400 simulation steps apart: top-left is the earliest, then "
             "top-right, then bottom-left, and bottom-right is the latest. " + _ORDER),
    "line": ("four snapshots of the same world in time order, 400 simulation steps apart, from the earliest on the left "
             "to the latest on the right. " + _ORDER),
    "ghosts": ("seven snapshots of the same world overlaid in one picture, 200 simulation steps apart: the latest is "
               "drawn brightest and each earlier one fainter, so faint trails show where things were. The world wraps "
               "around at its edges. Compare the bright and faint copies to see how the world changes over time"),
    "labels": ("four snapshots of the same world in time order, 400 simulation steps apart, from the earliest on the "
               "left to the latest on the right; each is labelled with its time step and drawn over the same coordinate "
               "grid, so you can compare positions. " + _ORDER),
    "grid9": ("nine snapshots of the same world in time order, 150 simulation steps apart, in reading order (three rows "
              "of three): top-left is the earliest and bottom-right is the latest. " + _ORDER),
}
assert ("as " + BENCH_LAYOUT["R0"] + ";") in WORLD
BENCH_QUESTION = ("Which world changes more over time: more of it moves, reshapes or rearranges from one snapshot to "
                  "the next?")


def bench_prompt(layout: str) -> str:
    """layout: R0 or a format. WORLD with its layout clause swapped, then the one question."""
    import hashlib
    text = (WORLD.replace(BENCH_LAYOUT["R0"], BENCH_LAYOUT[layout]).replace("{N}", "two worlds") +
            " The two images are {A} and {B}. " + BENCH_QUESTION)
    pid = "bench_a_" + hashlib.sha1(text.encode()).hexdigest()[:12]
    PROMPTS.setdefault(pid, {"instructions": text, "first": "The world in {A} changes more.",
                             "second": "The world in {B} changes more."})
    return pid



# ---------- rating benchmark (11-10; project doc "Jev motion benchmark - spec", Stage B) ----------
# Jev must make the calls Felix makes from films while seeing only stills. Two dimensions on his rated seed-1 pairs:
# the picture (its layout clause in WORLD is swapped for the format's) and the question (the pipeline's own, or the
# same with one sentence asking Jev to judge the worlds as films). R0 with the pipeline's question returns the
# pipeline's own prompt id, so that cell reproduces seed 1 exactly. Ours.
BENCH_MOTION = ("Judge each world as it would look as a film playing from its earliest snapshot to its latest: how it "
                "moves, which parts move and in which direction, and how it changes over time, not only how any single "
                "snapshot looks.")


def rate_prompt(fmt: str, base_pid: str, motion: bool = False) -> str:
    """base_pid: INTEREST or an attain_prompt id. fmt: a BENCH_LAYOUT key (R0 = the pipeline's grid)."""
    import hashlib
    p = PROMPTS[base_pid]
    text = p["instructions"]
    assert BENCH_LAYOUT["R0"] in text, base_pid
    text = text.replace(BENCH_LAYOUT["R0"], BENCH_LAYOUT[fmt])
    if motion:
        k = text.index("The two images are {A} and {B}.") + len("The two images are {A} and {B}.")
        text = text[:k] + " " + BENCH_MOTION + text[k:]
    if text == p["instructions"]:
        return base_pid
    pid = "rate_" + hashlib.sha1((text + p["first"] + p["second"]).encode()).hexdigest()[:12]
    PROMPTS.setdefault(pid, {"instructions": text, "first": p["first"], "second": p["second"]})
    return pid


# Texture variants of INTEREST (11-12, ratebench texture): Felix avoids "super textured blobs ... a kind of entropy" but
# picks the more detailed world on 62% of interest pairs, so his literal wording and a speckle-specific one are tested
# side by side, as an instruction added to INTEREST and as a separate question to subtract.
_IQ = PROMPTS[INTEREST]["instructions"]
TEX_RULE = {
    "notexture": " Disregard texture: don't prefer a world because its surface looks more detailed, grainy or textured.",
    "nospeckle": " A blob covered in uniform, grainy speckle, like static or noise, is not richer structure: prefer "
                 "organized structure and coherent behaviour over noise-like texture.",
    "organized": " Prefer a world that looks non-entropic and made with intent: organized, clear and clean, rather than "
                 "noisy or chaotic.",                  # Felix's wording (11-12)
}
_CLAUSE = ("Which world is more interesting as artificial life: richer structure or behaviour, more like something alive, "
           "more worth exploring further?")
assert _CLAUSE in _IQ
_IQ_PLAIN = _IQ.replace(_CLAUSE, "Which world is more interesting as artificial life, more worth exploring further?")
_TEX_TEXT = {k: _IQ + r for k, r in TEX_RULE.items()}
_TEX_TEXT["plain"] = _IQ_PLAIN                           # Felix (11-12): drop "richer structure or behaviour, more like
_TEX_TEXT["plain+organized"] = _IQ_PLAIN + TEX_RULE["organized"]     # something alive" (may invite texture / a cell look)
TEX_INTEREST = {}
for _k, _t in _TEX_TEXT.items():
    TEX_INTEREST[_k] = f"interest_{_k}"
    PROMPTS.setdefault(TEX_INTEREST[_k], {"instructions": _t, "first": PROMPTS[INTEREST]["first"],
                                          "second": PROMPTS[INTEREST]["second"]})
TEX_ASK = {"textured": "aux_textured", "speckled": "aux_speckled"}
PROMPTS.setdefault("aux_textured", {
    "instructions": WORLD.replace("{N}", "two worlds") + " The two images are {A} and {B}. Which world is more textured?",
    "first": "The world in {A} is more textured.", "second": "The world in {B} is more textured."})
PROMPTS.setdefault("aux_speckled", {
    "instructions": WORLD.replace("{N}", "two worlds") + " The two images are {A} and {B}. Which world is more covered "
                    "in uniform, noise-like speckle, like static or grain spread evenly over its bodies?",
    "first": "The world in {A} is more speckled.", "second": "The world in {B} is more speckled."})

# Cell counting (12-10, scripts/count_judge.py; ours): can the judge tell how many cells a picture shows? Validated on
# frames whose answer is known (the urchin clip, 2 -> 4 cells; ASAL's Fig 4 row 1, 1 -> 2) before any run is scored
# with it. One wording for real microscopy and for simulations drawn to look like it; small specks and background
# texture are excluded so ASAL's background blobs and the clip's sperm and debris don't count.
_CELLS = ("You are shown {N} of cells: a living embryo seen under a microscope, or a picture made to look like one. "
          "Count only large cell bodies, each with its own outline; ignore small specks, debris and background texture.")
CELLS_MORE = "cells_more_v1"
PROMPTS.setdefault(CELLS_MORE, {
    "instructions": _CELLS.replace("{N}", "two images") + " The two images are {A} and {B}. Which image shows more "
                    "large, separate cells?",
    "first": "{A} shows more large, separate cells.", "second": "{B} shows more large, separate cells."})
CELLS_COUNT = (_CELLS.replace("{N}", "an image") + " The image is {W}. How many large, separate cells does it show?")
CELLS_COUNT_OPTIONS = {"1": "One large cell.", "2": "Two large cells.", "3": "Three large cells.",
                       "4": "Four large cells.", "5": "Five or more large cells."}


# Replicate a target clip (12-10, asal_target.py --objective jev; ours; wording approved by Felix 12-10): a three-image duel,
# {T} the target clip as a filmstrip, {A} and {B} two simulated worlds as filmstrips at matching moments. Deliberately no
# mention of cells, counts or division: the judge decides what "structure and behaviour" means.
REPLICATE = "replicate_target_v1"
PROMPTS.setdefault(REPLICATE, {
    "instructions": ("{T} shows a real biological process filmed under a microscope: six frames from its start to its "
                     "end, in reading order (left to right, top row first). {A} and {B} each show a simulated world at "
                     "six matching moments, laid out the same way. We are evolving these simulations so that they "
                     "replicate the structure and behaviour of the process in {T}. Which simulation is further along "
                     "the path to replicating it?"),
    "first": "{A} is further along the path to replicating {T}.",
    "second": "{B} is further along the path to replicating {T}."})


# Word verification (12-14, scripts/word_verify.py; ours): does a world read as the noun an embedder gave it? One final
# frame, a menu of four nouns (the embedders' claims mixed with random THINGS nouns, in a shuffled order) and "none".
# Same wording for Jev and for Felix's blind page. The frame is a single still, not WORLD's four snapshots.
WORD_PICK = ("You are shown one picture of a simulated world from a continuous cellular automaton, a kind of artificial "
             "life: coloured patterns on a flat surface, seen from above, at one moment. The picture is {W}. People "
             "sometimes see familiar things in these worlds: an animal, a plant, an object or a shape. Which of the "
             "listed things does the picture look most like? Judge only by how it looks, as a person glancing at it "
             "would. Choose none if it does not clearly look like any of them.")
WORD_PICK_NOUN = "It looks most like: {noun}."
WORD_PICK_NONE = "None of these: it does not clearly look like any of the listed things."


# Word namer (12-17, scripts/word_grow.py, Phase 3 of the word library; ours): the VLM names what 16 final frames look
# like, and each new name becomes a cell of the word map. Naming only (no words for things not yet seen). Same picture
# as the search's CLIP sees (the final frame, original colours, 224 px); the colours are explained, not banned. No example
# names: any example primes the namer toward it.
WORD_NAMER_N = 16
WORD_NAMER = "word_namer_v1"
GEN.setdefault(WORD_NAMER, {
    "system": _GEN_SYSTEM + " We are building a dictionary of the familiar things these worlds can look like.",
    "user": ("Images 1-16 each show the final state of a different world, seen from above at one moment. People sometimes "
             "see familiar things in these worlds: an animal, a plant, an object, a body part or a shape. For each "
             "image, give the name a person would give it at a glance: a short noun or noun phrase (at most three "
             "words: one noun, or a noun with a word or two that narrows it), as specific as still fits. Name its shape "
             "and structure, not its colours: the colours only mark the world's three channels and are arbitrary. Write "
             "\"none\" if the image does not clearly look like a familiar thing, or if its name, or a rewording of it, "
             "is already in the dictionary below.\n\nNames already in the dictionary:\n{vocab}\n\n"
             "Return {\"t1\": ..., \"t2\": ..., ..., \"t16\": ...}: one name or \"none\" for each image, in image order."),
    "fields": [f"t{i}" for i in range(1, WORD_NAMER_N + 1)]})


# Word duel (12-25, scripts/word_judge.py; ours): which of two worlds looks more like a word? Asked of Jev inside the search
# (a challenger against the holder of the word's cell), and of Luna and Felix on the result. WORD_PICK's framing, two
# single final frames. One prompt per word; the id hashes the text.
WORD_DUEL_TEXT = ("You are shown two pictures of simulated worlds from a continuous cellular automaton, a kind of artificial "
                  "life: coloured patterns on a flat surface, seen from above, at one moment. The two pictures are {A} and "
                  "{B}. People sometimes see familiar things in these worlds. Which picture looks more like this: {noun}? "
                  "Judge only by how it looks, as a person glancing at it would: its shape and structure, not its colours.")


def word_duel_prompt(noun: str) -> str:
    import hashlib
    text = WORD_DUEL_TEXT.replace("{noun}", noun)
    pid = "word_duel_" + hashlib.sha1(text.encode()).hexdigest()[:12]
    PROMPTS.setdefault(pid, {"instructions": text, "first": "{A} looks more like it.", "second": "{B} looks more like it."})
    return pid


# Change reader (12-26, scripts/change_read.py; ours; Felix's idea of a decision model naming the change between
# keyframes): several moments of ONE world in time order, one menu of changes. {N} is filled by the script, {W} by the
# judge. CHANGE_LAST is the control: the same menu from the last moment alone.
_CHANGE_WORLD = ("one simulated world from a continuous cellular automaton, a kind of artificial life: coloured patterns on "
                 "a flat surface, seen from above")
CHANGE_READ = ("You are shown moments from a film of " + _CHANGE_WORLD + ". The picture is {W}. It shows {N} moments in time "
               "order, from left to right: moment 1 is the earliest and moment {N} is the latest. Which of the listed "
               "changes best describes what happens from moment 1 to moment {N}? Judge how the shapes change over time, not "
               "how any single moment looks.")
CHANGE_LAST = ("You are shown the last moment from a film of " + _CHANGE_WORLD + ". The picture is {W}. It shows only that last "
               "moment. Which of the listed changes most likely happened during the film, ending in this moment?")
CHANGE_OPTIONS = {
    "breaks": "One body breaks apart into separate pieces, or pieces break off it.",
    "joins": "Separate pieces join together into one body.",
    "opens": "A hole or gap opens up in a body.",
    "closes": "A hole or gap in a body closes or fills in.",
    "extends": "Arms, tails or tendrils grow out of a body.",
    "retracts": "Arms, tails or tendrils pull back into a body.",
    "grows": "A body gets larger overall.",
    "shrinks": "A body gets smaller overall.",
    "turns": "A body, or a part inside it, rotates.",
    "churns": "The parts keep rearranging, while the overall shape and size stay about the same.",
    "still": "Almost nothing changes.",
    "none": "None of these describes it."}
# Other menus for the same question (12-26, change_read.py menus). "felix": his choices (no holes; other and unsure added);
# "reworded": the same with churns and still reworded, the two that failed on still films; "short": all that is needed to
# replace the hand-made body counter.
_CHANGE_FELIX = {**{k: v for k, v in CHANGE_OPTIONS.items() if k not in ("opens", "closes", "none")},
                 "other": "Something else happens that none of the other choices describes.",
                 "unsure": "Unsure: it can't be told from these moments."}
CHANGE_MENUS = {
    "felix": _CHANGE_FELIX,
    "reworded": {**_CHANGE_FELIX,
                 "churns": "The parts keep swapping places or reshuffling, so the pattern inside looks different each time.",
                 "still": "The first and last moments look nearly the same."},
    "short": {"breaks": CHANGE_OPTIONS["breaks"], "joins": CHANGE_OPTIONS["joins"],
              "neither": "Neither: nothing breaks apart and nothing joins together.",
              "unsure": _CHANGE_FELIX["unsure"]}}

# One yes/no question per behavior (12-26, change_read.py ask), all in one request with the picture sent once. Picking one
# answer from a menu hid what Jev saw (still films ranked highest on "still" yet never picked it). `about` and `world` are
# the fields of the shared state; Felix ticks the same list on the labelling page.
CHANGE_ABOUT = ("`world` is a picture showing {N} moments from a film of " + _CHANGE_WORLD + ", in time order from left to right: "
                "moment 1 is the earliest and moment {N} is the latest.")
CHANGE_ASK = "Compare the moments in `world` in time order, as explained in `about`, and judge how the shapes change over time. "
CHANGE_YESNO = {
    "breaks": "Does a body break apart into separate pieces, or do pieces break off a body?",
    "joins": "Do separate pieces join together into one body?",
    "opens": "Does a hole or gap open up in a body?",
    "closes": "Does a hole or gap in a body close or fill in?",
    "extends": "Do arms, tails or tendrils grow out of a body?",
    "retracts": "Do arms, tails or tendrils pull back into a body?",
    "grows": "Does a body get larger overall?",
    "shrinks": "Does a body get smaller overall?",
    "turns": "Does a body, or a part inside it, rotate?",
    "churns": "Do the parts keep rearranging while the overall shape and size stay about the same?",
    "still": "Does almost nothing change?"}


# Reactions to a poke (12-26, scripts/poke_ask.py; ours, with the rules Felix labelled by): the end of a world left alone beside
# the end of the same world after one disturbance. Jev is not told which disturbance it was.
POKE_ABOUT = ("`world` is a picture with two panels. Each panel shows " + _CHANGE_WORLD + ". Both panels started as the same "
              "world. Panel 1, on the left, was left alone. Panel 2, on the right, was disturbed once and then ran on for the same "
              "time. Both panels show the end. Each surface wraps around: its left and right edges are the same place, and so are "
              "its top and bottom edges. A shape cut off at one edge continues at the opposite edge of the same panel, and shapes "
              "that meet across an edge are joined.")
POKE_ASK = {                                      # question -> (instructions, options)
    "kind": ("Look at `world` as explained in `about`. Is what you see in panel 2 the same kind of thing as in panel 1? The number "
             "of pieces is asked separately.",
             {"same": "The same kind of thing: the same parts in the same arrangement, even if it is bent, larger, smaller or has a "
                      "hole or other leftover damage.",
              "different": "A different kind of thing: it has new parts, or its parts form a new pattern."}),
    "pieces": ("Look at `world` as explained in `about`. Compare the number of separate pieces in panel 2 with the number in panel 1. "
               "Bodies whose edges have fused are one piece. Bodies that only touch, or only share a faint glow, are separate "
               "pieces. With many small pieces, judge roughly.",
               {"more": "Panel 2 has more separate pieces than panel 1.",
                "about": "Panel 2 has about the same number of separate pieces as panel 1.",
                "fewer": "Panel 2 has fewer separate pieces than panel 1."}),
    "hole": ("Look at `world` as explained in `about`. The disturbance removed the middle of the world in panel 2. Is that hole still "
             "there at the end?",
             {"closed": "The hole has closed.", "open": "The hole is still open."})}


# Tastes (12-26, scripts/taste_read.py; ours, the list agreed with Felix, after the personalities in Sam's Picbreeder paper). Numbers are
# those of the first draft, so there are gaps. 1-70: things these worlds have shown. 71-100: reach beyond that. Over 100: movement.
# Each is asked as a yes/no question about one picture; `about` carries everything that is the same for all, so that a question
# costs little more than its taste.
_TASTE_WORLD = ("film of " + _CHANGE_WORLD + ", in time order from left to right: moment 1 is the earliest and moment 5 is the latest")
TASTE_ABOUT = ("`world` {VIEW} Each question gives one person's taste. Judge only by that taste, not by what is good or interesting in "
               "general. This person looks through many worlds like this one and chooses the few that fit their taste, to breed new "
               "worlds from.")
TASTE_VIEWS = {
    "plain": "is a picture showing 5 moments from a " + _TASTE_WORLD + ".",
    "paths": ("is a picture showing 5 moments from a " + _TASTE_WORLD + ". The thin white lines are not part of the world: each shows "
              "the path that a bit of the pattern took since the moment before, and its white dot is where that bit is now. No line "
              "means that it hardly moved."),
    "close": ("is a picture with two rows of 5 moments from a " + _TASTE_WORLD + ", in each row. The top row covers the whole film, with "
              "long gaps. The bottom row shows moments close together, from the middle of the same film, so that small movements can "
              "be followed.")}
TASTE_ASK = "The taste: \"{T}\" Would this person choose `world`?"
TASTE_CLOSE = "The taste: \"{T}\" How close does `world` come to it?"
TASTE_CLOSE_OPTIONS = {"none": "Nothing like it.", "little": "A little like it.", "partly": "Partly there.", "nearly": "Nearly there.",
                       "full": "Exactly this."}
TASTES = {
    1: 'I like one large, round, compact body.',
    2: 'I like long, curved, worm-like bodies.',
    3: 'I like star shapes with pointed rays.',
    4: 'I like bodies made of a few rounded lobes.',
    5: 'I like irregular, sprawling bodies that reach out unevenly.',
    6: 'I like rings with an empty middle.',
    7: 'I like chains of beads linked together.',
    9: 'I like a body with a bud or neck sticking out of one side.',
    10: 'I like thin, branching shapes, like roots or coral.',
    11: 'I like thick, solid shapes with no thin parts.',
    12: 'I like lopsided shapes with no matching halves.',
    13: 'I like shapes that look the same from every side.',
    14: 'I like a body that fills most of the picture.',
    15: 'I like a small body with a lot of empty space around it.',
    16: 'I like a single body and nothing else.',
    17: 'I like many separate bodies of about the same size.',
    19: 'I like two bodies side by side.',
    20: 'I like bodies of two clearly different kinds in one world.',
    21: 'I like worlds where every body is the same kind.',
    22: 'I like bodies packed tightly side by side.',
    23: 'I like bodies spread far apart.',
    24: 'I like bodies joined by thin bridges.',
    25: 'I like bodies lined up in a row or a curve.',
    27: 'I like a body with a smaller body inside it.',
    28: 'I like rings inside a body, like a target.',
    29: 'I like curving stripes inside a body, like a maze.',
    30: 'I like large, evenly spaced dots inside a body.',
    31: 'I like a body with one bright core in its center.',
    32: 'I like a body with several bright cores.',
    33: 'I like a body with two different patterns inside, side by side.',
    34: 'I like a body with a plain inside and no pattern.',
    35: 'I like a body packed with many different parts.',
    37: 'I like a body divided into rooms by walls.',
    39: 'I like small cells in a ring around a big body, at a distance.',
    40: 'I like small cells sitting right against a big body.',
    41: 'I like small cells attached to a big body by short stalks.',
    42: 'I like a wide field of wavy lines around a body.',
    43: 'I like smooth ripples spreading out around a body.',
    44: 'I like a body on an empty background.',
    45: 'I like small bodies around a main one that all look different from each other.',
    46: 'I like it when one body breaks into two.',
    47: 'I like it when a body breaks into many pieces.',
    48: 'I like it when separate bodies join into one.',
    49: 'I like it when pieces split and join again, over and over.',
    50: 'I like worlds that never sit still.',
    51: 'I like worlds that settle and keep their shape.',
    52: 'I like slow change that I can follow from picture to picture.',
    53: 'I like a sudden big change between two pictures.',
    54: 'I like it when the outline stays the same while the inside rearranges.',
    55: 'I like it when the inside stays the same while the outline changes.',
    57: 'I like it when a ring or wall opens up.',
    58: 'I like it when a gap closes up.',
    59: 'I like it when everything gathers toward the middle.',
    60: 'I like it when everything spreads outward.',
    61: 'I like worlds that end up completely different from how they began.',
    62: "I like it when something appears that wasn't in the first picture.",
    63: 'I like worlds that get simpler as time goes on.',
    65: 'I like a chain that breaks into single beads.',
    66: 'I like a big body that sheds small ones.',
    67: 'I like small cells that get absorbed by a big one.',
    68: 'I like a worm-like body that bends into a new shape.',
    69: 'I like a star that gains or loses rays.',
    71: 'I like it when a body splits and both halves look like the original.',
    74: 'I like it when small bodies gather and build a larger body with separate parts.',
    75: 'I like it when a body sheds a small copy of itself.',
    76: 'I like it when two bodies trade pieces.',
    77: 'I like it when a body turns inside out, so its inside ends up outside.',
    78: 'I like it when a shape falls apart and then comes back.',
    79: 'I like it when one body follows another around.',
    80: 'I like it when two bodies circle each other.',
    81: 'I like it when a body grows a new part and keeps it.',
    82: 'I like it when a chain or worm closes into a loop.',
    83: 'I like it when bodies change one after another, like a wave passing through.',
    84: 'I like it when one kind of body slowly replaces another kind.',
    85: 'I like it when a body goes through stages, holding each shape before the next.',
    86: 'I like small bodies inside bigger bodies inside an even bigger one.',
    87: 'I like a body with a clear front and back.',
    88: 'I like a body whose left and right halves mirror each other, like an insect.',
    89: 'I like a body made of parts that each look different, like a head, a middle and a tail.',
    90: 'I like a web that links the whole world together.',
    91: 'I like straight lines and sharp corners.',
    93: 'I like a body with separate limbs.',
    94: 'I like loops linked together, like a chain of rings.',
    96: 'I like a wall that divides the world into two different halves.',
    97: 'I like shapes that look like an animal seen from above.',
    98: 'I like shapes that look like a flower with layers of petals.',
    99: 'I like separate bodies arranged into a bigger shape, such as a circle or a triangle.',
    100: 'I like a body with an opening, like a mouth or a cup.',
    101: 'I like bodies that travel in a straight line.',
    102: 'I like bodies that wander with no fixed direction.',
    103: 'I like bodies that spin in place.',
    104: 'I like small bodies that orbit a big one.',
    105: 'I like bodies that drift apart.',
    106: 'I like bodies that move toward each other.',
    107: 'I like bodies that all move the same way, like a flock.',
    108: 'I like bodies that each move their own way.',
    109: 'I like fast-moving bodies.',
    110: 'I like bodies that drift slowly.',
    111: 'I like bodies that crawl by stretching and pulling themselves in.',
    112: 'I like bodies that bounce away from each other when they meet.',
}
# The `one` arm of scripts/taste_search.py: every agent has this taste (the criterion of the earlier searches, worded as a taste).
# The first wording gave 57 of 60 worlds an answer between 0.58 and 0.83, so it hardly told good from better. `scripts/taste_read.py words`
# asked these seven about the same worlds (12-27) and took number 3 by a rule fixed beforehand; it was the only usable one. None names a look.
TASTE_ONE_WORDS = {
    1: "I like worlds that are interesting as artificial life: rich structure or behavior, more like something alive.",
    2: "I like only the few worlds that are most interesting as artificial life. Most worlds I see are not.",
    3: "I like worlds that are far more interesting as artificial life than the usual ones: richer structure, livelier behavior, closer to a living thing.",
    4: "I like worlds that an expert on artificial life would pick out as a rare find.",
    5: "I like worlds that could be mistaken for a film of a real living creature.",
    6: "I like worlds that look truly alive, not just like a pattern.",
    7: "I like worlds that would win a contest for the most interesting artificial life.",
}
TASTE_ONE = TASTE_ONE_WORDS[3]
# TASTE_ABOUT tells the judge not to go by what is interesting in general, which would contradict that taste: the same text without it.
TASTE_ABOUT_ONE = TASTE_ABOUT.replace("Judge only by that taste, not by what is good or interesting in general.", "Judge only by that taste.")
# Candidates for the goal that all agents of a second crowd would share (12-29; scripts/goal_read.py). A and B: Claude's words after Felix's "something you can
# describe"; C: Felix's words. Asked in the form of a taste. The two JUNK lines are not goals: they show whether Jev can see what must not win.
GOALS = {
    "A": "I like it when something happens that could be described in one sentence.",
    "B": "I like it when one thing turns into a different thing.",
    "C": "I like something that is representative of an object or phenomenon.",
}
GOAL_JUNK = {
    "fades": "I like worlds that mostly just fade or smooth out.",
    "speckle": "I like worlds that are mostly speckle or noise.",
}
TASTE_OPPOSITES = [(1, 5), (10, 11), (12, 13), (14, 15), (16, 17), (20, 21), (22, 23), (34, 35), (42, 44), (47, 48), (50, 51), (52, 53),
                   (54, 55), (57, 58), (59, 60), (66, 67), (101, 102), (105, 106), (107, 108), (109, 110)]


# ---------- lookup ----------

def get_prompt(prompt_id: str) -> dict[str, str]:
    if prompt_id not in PROMPTS:
        raise ValueError(f"unknown prompt {prompt_id!r}; choose from {sorted(PROMPTS)}")
    return PROMPTS[prompt_id]


def render_prompt(prompt_id: str, a: str, b: str) -> dict[str, str]:
    out = {k: v.replace("{A}", a).replace("{B}", b) for k, v in get_prompt(prompt_id).items()}
    return {k: v[:1].upper() + v[1:] if k != "instructions" else v for k, v in out.items()}
