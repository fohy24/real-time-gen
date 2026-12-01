"""Director: turns prompt *sends* from the UI into the prompt the model sees, chunk by chunk.

A minimal rule-based version of the Phase 4 action layer (prompt compiler + idle fallback), pulled
forward because a held prompt makes LongLive repeat the action forever:

- A sent **action** plays once, for an estimated duration, then the character returns to a neutral
  stance. Repeat cues hold it ("keeps waving", "repeatedly", "until") or extend it ("twice", "3 times").
- A sent **state** change persists: clothing ("wearing a red leather jacket") and scene/background
  ("in a sunny park") update slots that every later prompt carries, until changed again.
- "stop", "relax", "neutral", or an empty prompt returns to the neutral stance at once.
- The face/hair description (identity) is fixed; outfit and scene are mutable slots.

Everything is deterministic and costs nothing per chunk. `classify()` is the seam where a local LLM
prompt enhancer could plug in later (see docs/roadmap.md).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

CHUNK_S = 12 / 16  # one LongLive chunk = 12 frames at 16 fps
NEUTRAL_ACTION = (
    "stands relaxed in a neutral stance with their arms resting at their sides, looking at the camera "
    "with a calm expression, breathing gently"
)
# Phase 4 candidate: the calm neutral is static by design, which reads as "reduced movement" between actions
NEUTRAL_LIVELY = (
    "stands relaxed with {p} arms at {p} sides, looking at the camera with a friendly expression, breathing and "
    "blinking naturally, shifting {p} weight slightly and moving {p} head a little"
)
NEUTRALS = {"calm": NEUTRAL_ACTION, "lively": NEUTRAL_LIVELY}

# --------------------------------------------------------------------------- action library (Phase 4)
# Short commands ("wave", "cross your arms") get a caption that was measured to work (bench/action_score.py),
# instead of the bare rewrite ("waves"). Only a *plain* command matches: anything with extra detail
# ("wave with your left hand") keeps the user's own words through to_caption(). Hand actions end with an
# active release ("lowers her hands ..."): after a soft switch the end pose lingered (crossed arms through the
# next action, the clap's pressed hands, the mug).
RELEASE_HANDS = "lowers {p} hands and lets {p} arms hang relaxed at {p} sides"


@dataclass(frozen=True)
class ActionDef:
    key: str
    simple: str  # regex that must match the whole normalised command
    caption: str  # "{p}" = possessive pronoun
    seconds: float
    release: str | None = None


LIBRARY: list[ActionDef] = [
    ActionDef("wave", r"(wave|waves|waving)( hello| hi| goodbye| bye)?( (at|to) (the )?(camera|me|us|viewer))?|"
              r"say (hi|hello)|(wave )?hello|hi",
              "waves at the camera with {p} right hand raised to shoulder height and smiles", 3.0, RELEASE_HANDS),
    ActionDef("nod", r"(nod|nods|nodding)( yes| in agreement| head)?",
              "nods {p} head up and down several times, saying yes", 3.0),
    ActionDef("laugh", r"(laugh|laughs|laughing)( out loud| hard| heartily)?",
              "laughs heartily, eyes squinting, head tilting back slightly", 3.0),
    # Phrasing sweep (p4b_phr, 3 seeds, 4 s each): "turns ... to look to her left" 30/20/16 deg; the slower
    # "... until her face is in profile" only 8-11 deg within 4 s (it needs ~5 s, Phase 2 head study)
    ActionDef("look_left", r"(look|looks|turn|turns|turn head|turns head)( to| towards)?( the)? left",
              "turns {p} head to look to {p} left, then back at the camera", 3.75),
    ActionDef("look_right", r"(look|looks|turn|turns|turn head|turns head)( to| towards)?( the)? right",
              "turns {p} head to look to {p} right, then back at the camera", 3.75),
    # crossed arms are the stickiest end pose: with "uncrosses her arms and lets them hang relaxed at her sides"
    # they came down 1-6 s after the release, or not before the next send (p4e_rel2, 9 crossings)
    ActionDef("arms_crossed", r"(cross|crosses|crossing|fold|folds) arms( over chest)?|arms crossed",
              "crosses {p} arms over {p} chest and raises one eyebrow", 3.75,
              "uncrosses {p} arms and drops both hands down to hang loosely at {p} sides"),
    ActionDef("clap", r"(clap|claps|clapping)( hands)?|applaud|applauds",
              "claps {p} hands together several times in front of {p} chest, smiling", 3.0, RELEASE_HANDS),
    # Pointing sweep (p4q, 3 seeds x 6 points, bench/timeline_p4_point.json): the old "looking where {p} points"
    # rendered as "where her points"; fixed, 4/18 vs 2/18 points scored, forearm still up (median ~80 deg) at this
    # framing. "raises" is what moves the arm: "stretches ... out to the side at shoulder height" and "at chest
    # height, forearm level" left the arms down (0/18 each)
    ActionDef("point_left", r"(point|points|pointing)( to| towards| at)?( the)? left",
              "raises {p} right arm and points with {p} index finger to the left side of the frame, looking where "
              "the finger points", 3.0, RELEASE_HANDS),
    ActionDef("point_right", r"(point|points|pointing)( to| towards| at)?( the)? right",
              "raises {p} left arm and points with {p} index finger to the right side of the frame, looking where "
              "the finger points", 3.0, RELEASE_HANDS),
    ActionDef("point", r"(point|points|pointing)( at (the )?(camera|me|viewer))?",
              "points at the camera with {p} index finger, smiling", 3.0, RELEASE_HANDS),
    ActionDef("shrug", r"(shrug|shrugs|shrugging)( shoulders)?",
              "shrugs, raising both shoulders and both open hands with palms up, as if saying I don't know", 3.0,
              RELEASE_HANDS),
    ActionDef("drink", r"(drink|drinks|sip|sips|take sip|takes sip|have sip)( (some|cup of|sip of|of|from))?"
              r"( (coffee|tea|water|mug|cup|drink))?",
              "lifts a white ceramic mug with both hands and takes a sip", 4.5,
              "lowers the mug out of view and lets {p} arms hang relaxed at {p} sides, hands empty"),
    ActionDef("scratch_head", r"(scratch|scratches|scratching) head",
              "scratches the back of {p} head with one hand, looking unsure", 3.75, RELEASE_HANDS),
]
_FILLER = re.compile(r"\b(your|her|his|their|my|the|a|an|please|now|then|just|can you|could you|again)\b", re.I)


def normalise_command(t: str) -> str:
    """Lowercase, no punctuation, no pronouns/articles/politeness, no repeat or hold cues: the bare command."""
    s = re.sub(r"[^\w\s']", " ", (t or "").lower())
    s = COUNT_RE.sub(" ", s)
    s = re.sub(r"\b(keep|keeps|keeping|kept|continue|continues|continuing|repeatedly|over and over|non-?stop|"
               r"constantly|forever|for a while)\b", " ", s)
    s = _FILLER.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def library_match(t: str, actions: list[ActionDef] | None = None) -> ActionDef | None:
    s = normalise_command(t)
    for a in actions if actions is not None else LIBRARY:
        if re.fullmatch(a.simple, s):
            return a
    return None


def apply_overrides(overrides: dict | None) -> list[ActionDef]:
    """The library with per-key replacements, e.g. {"point_left": {"caption": "..."}} (phrasing sweeps without a
    code change; load param `library_overrides`). A key that isn't in the library adds an entry (needs "simple" and
    "caption")."""
    out = list(LIBRARY)
    for key, o in (overrides or {}).items():
        o = {"caption": o} if isinstance(o, str) else dict(o)
        i = next((n for n, a in enumerate(out) if a.key == key), None)
        if i is None:
            out.append(ActionDef(key, o["simple"], o["caption"], float(o.get("seconds", DEFAULT_DURATION)),
                                 o.get("release")))
        else:
            a = out[i]
            out[i] = ActionDef(key, o.get("simple", a.simple), o.get("caption", a.caption),
                               float(o.get("seconds", a.seconds)), o.get("release", a.release))
    return out

# Rough durations (seconds) for one performance of an action; the longest match wins.
DURATIONS: list[tuple[str, float]] = [
    (r"\b(blink|wink|glance|nod|shake|shakes|shaking)\b", 2.25),
    (r"\b(smile|smiles|smiling|shrug|shrugs|frown|frowns|raise[sd]? (an |one |her |his |their )?eyebrow)\b", 2.25),
    (r"\b(wave|waves|waving|clap|claps|clapping|point|points|pointing|laugh|laughs|laughing|salute|"
     r"thumbs? up|peace sign|bow|bows|tilt|tilts|tilting)\b", 3.0),
    (r"\b(turn|turns|turning|rotate|rotates|rotating|look|looks|looking)\b", 3.75),
    (r"\b(drink|drinks|sip|sips|eat|eats|scratch|scratches|cross|crosses|crossed|stretch|stretches|"
     r"adjust|adjusts|fix|fixes|brush|brushes|hands on (her |his |their )?hips|put|puts)\b", 3.75),
    (r"\b(dance|dances|dancing|jump|jumps|spin|spins|sit|sits|stand up|stands up|walk|walks|kneel|kneels)\b", 4.5),
]
DEFAULT_DURATION = 3.0

HOLD = re.compile(
    r"\b(keep|keeps|keeping|kept|continu\w*|repeated\w*|over and over|again and again|non-?stop|forever|"
    r"endless\w*|constantly|all the time|until|for a while|for \d+ seconds|loop\w*)\b",
    re.I,
)
COUNTS = {"once": 1, "twice": 2, "two times": 2, "three times": 3, "thrice": 3, "four times": 4, "five times": 5}
COUNT_RE = re.compile(r"\b(\d+)\s*(x|times)\b|\b(once|twice|thrice|two times|three times|four times|five times)\b", re.I)
NEUTRAL_RE = re.compile(r"^\s*(stop|relax|neutral|idle|rest|reset|stand still|calm down|back to neutral)\W*\s*$", re.I)

OUTFIT_RE = re.compile(
    r"\b(wear|wears|wearing|dressed|dress (in|up)|outfit|clothes|clothing|put on|puts on|changes? into|"
    r"jacket|coat|shirt|t-?shirt|blouse|sweater|jumper|hoodie|dress|suit|blazer|tank top|vest|uniform|"
    r"costume|hat|cap|beanie|glasses|sunglasses|scarf|necklace|earrings)\b",
    re.I,
)
SCENE_RE = re.compile(
    r"\b(background|backdrop|scene|setting|location|surroundings|standing (in|at|on)|now in|moves? to|"
    r"goes to|forest|woods|beach|street|city|park|kitchen|office|garden|cafe|café|desert|mountains?|"
    r"snow\w*|rain\w*|night|sunset|sunrise|neon|library|bedroom|living room|classroom|stage|studio)\b",
    re.I,
)
# Actions that merely mention clothing ("adjusts her glasses") stay actions.
ACTION_VERB_RE = re.compile(
    r"\b(wave|nod|laugh|clap|point|shrug|drink|sip|scratch|cross|turn|rotate|look|tilt|adjust|fix|touch|"
    r"wink|blink|dance|jump|spin|sit|walk|stretch|smile|frown|bow|salute|raise|lift|hold|take|takes|picks?)\w*\b",
    re.I,
)


# --------------------------------------------------------------------------- caption rewriting
# The model was trained on descriptive video captions ("she turns her head to the left"), not commands.
# Measured (bench/results.md, session_head): "rotate the head counterclockwise" moved the head 4-6 deg in
# every configuration, stock included, while "slowly turns their head to their left until their face is in
# profile" reached 46-53 deg. So commands are rewritten into caption style before composing.

BASE_VERBS = (
    "wave nod laugh smile clap point shrug turn rotate look tilt raise lift drink sip scratch cross dance jump "
    "spin sit stand walk bow wink blink frown cry yawn stretch touch put take hold open close shake salute give "
    "hug blow kiss frown pout grin wiggle bounce lean step move reach rub cover fold sing talk speak whistle "
    "adjust fix brush tie sneeze cough applaud gesture"
).split()


def third_person(verb: str) -> str:
    v = verb.lower()
    if v.endswith(("s", "sh", "ch", "x", "z", "o")):
        return v + "es"
    if v.endswith("y") and v[-2:-1] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def to_caption(t: str, pron: str = "their") -> str:
    """Imperative command -> caption-style third-person description (rule-based, deterministic)."""
    s = t.strip().rstrip(".!").strip()
    s = re.sub(r"^(please|now|then|and)\s+", "", s, flags=re.I)
    s = re.sub(r"^(make (her|him|them|the character)|let (her|him|them))\s+", "", s, flags=re.I)
    s = re.sub(r"\b(the|your|my)\s+(head|hand|hands|arm|arms|shoulders?|eyes|eyebrows?|hair|face|body)\b",
               rf"{pron} \2", s, flags=re.I)
    reflexive = {"her": "herself", "his": "himself"}.get(pron, "themselves")
    s = re.sub(r"\byourself\b", reflexive, s, flags=re.I)
    s = re.sub(r"\byour\b", pron, s, flags=re.I)
    rules = [
        (r"\b(rotate|turn|twist|swivel)s?\s+{p}\s+head\s+(counter-?\s?clockwise|anti-?\s?clockwise|to the left|left(wards)?)\b.*",
         "slowly turns {p} head to {p} left until {p} face is in profile, then turns back to the camera"),
        (r"\b(rotate|turn|twist|swivel)s?\s+{p}\s+head\s+(clockwise|to the right|right(wards)?)\b.*",
         "slowly turns {p} head to {p} right until {p} face is in profile, then turns back to the camera"),
        (r"\btilt(s)?\s+{p}\s+head\b.*", "tilts {p} head to one side, ear towards {p} shoulder, then straightens up"),
        (r"\blook(s)?\s+(to the |towards the )?left\b.*", "turns {p} head to look to {p} left, then back at the camera"),
        (r"\blook(s)?\s+(to the |towards the )?right\b.*", "turns {p} head to look to {p} right, then back at the camera"),
        (r"\blook(s)?\s+up\b.*", "tilts {p} head back to look up, then back at the camera"),
        (r"\blook(s)?\s+down\b.*", "lowers {p} head to look down, then back at the camera"),
        (r"\bturn(s)?\s+around\b.*", "turns around to face away from the camera, then turns back to face it"),
        (r"\bshake(s)?\s+{p}\s+head\b.*", "shakes {p} head from side to side"),
    ]
    for pat, rep in rules:
        if re.search(pat.format(p=pron), s, re.I):
            return rep.format(p=pron)
    words = s.split()
    if words and words[0].lower() in BASE_VERBS:
        words[0] = third_person(words[0])
        s = " ".join(words)
    return s


def pronoun_for(identity: str) -> str:
    if re.search(r"\b(woman|girl|lady|female|mother|grandmother)\b", identity, re.I):
        return "her"
    if re.search(r"\b(man|boy|guy|male|father|grandfather)\b", identity, re.I):
        return "his"
    return "their"


@dataclass
class CharacterText:
    identity: str  # face + hair (+ who): fixed for the whole session
    outfit: str  # "wearing ..." (mutable)
    scene: str  # place / background / light (mutable)
    framing: str  # "waist-up shot, static camera" (fixed)

    @classmethod
    def from_package(cls, char_text: str, scene_text: str) -> "CharacterText":
        c = char_text.strip().rstrip(".")
        m = re.search(r",?\s*\bwearing\b", c)
        identity, outfit = (c[: m.start()].strip(" ,"), c[m.start():].strip(" ,")) if m else (c, "")
        parts = [p.strip() for p in scene_text.strip().rstrip(".").split(",") if p.strip()]
        framing = [p for p in parts if re.search(r"\b(shot|camera|framing|close-up|medium)\b", p, re.I)]
        place = [p for p in parts if p not in framing]
        return cls(identity, outfit, ", ".join(place), ", ".join(framing))


@dataclass
class Command:
    kind: str  # "action" | "neutral" | "outfit" | "scene" | "release" (a stop that lets go of a hand pose)
    text: str
    chunks: int | None = None  # action length in chunks; None = hold until the next send
    key: str | None = None  # library action, if the command matched one
    release: str | None = None  # caption that lets go of the end pose (library hand actions)


def classify(raw: str) -> Command:
    """Rule-based intent parsing of one sent prompt (the LLM seam)."""
    t = (raw or "").strip().rstrip(".")
    if not t or NEUTRAL_RE.match(t):
        return Command("neutral", "")
    has_action_verb = bool(ACTION_VERB_RE.search(t))
    if OUTFIT_RE.search(t) and not (has_action_verb and not re.search(r"\b(wear|wearing|put on|puts on|changes? into|dressed)\b", t, re.I)):
        return Command("outfit", t)
    if SCENE_RE.search(t) and not has_action_verb:
        return Command("scene", t)
    if HOLD.search(t):
        return Command("action", t, None)
    return Command("action", t, max(2, math.ceil(min(_count(t), 6) * _duration(t) / CHUNK_S)))


def _count(t: str) -> int:
    m = COUNT_RE.search(t or "")
    if not m:
        return 1
    return int(m.group(1)) if m.group(1) else COUNTS.get(m.group(3).lower(), 1)


def _duration(t: str) -> float:
    """Seconds for one performance; several verbs ("waves and smiles") -> the longest one sets the length."""
    return max((s for pat, s in DURATIONS if re.search(pat, t or "", re.I)), default=DEFAULT_DURATION)


def outfit_phrase(t: str) -> str:
    m = re.search(r"\b(wear|wears|wearing|dressed in|put on|puts on|changes? into)\b\s*(.*)", t, re.I)
    rest = (m.group(2) if m else t).strip()
    return f"wearing {rest}" if rest else ""


UPPER_GARMENT = re.compile(r"\b(jacket|coat|blazer|hoodie|cardigan|sweater|jumper|shirt|blouse|vest|robe|cape|"
                           r"parka|windbreaker|kimono|poncho)\b", re.I)
# worn over what she has on: after putting one on, the prompt says so ("a red leather jacket over a ... sweater").
# Measured (p4d_chg_act): with only "wearing a red leather jacket" after the act, the sweater front still
# showing under the open jacket morphed into a knit zip front between leather sleeves (seed 43).
OUTERWEAR = re.compile(r"\b(jacket|coat|blazer|cardigan|parka|windbreaker|vest|cape|poncho|kimono|robe|"
                       r"overcoat|trench)\b", re.I)


def act_outfit(outfit: str, pron: str) -> str:
    """'wearing a red leather jacket' -> an action that puts it on (played in the old outfit)."""
    garment = re.sub(r"^wearing\s+", "", outfit.strip(), flags=re.I)
    if UPPER_GARMENT.search(garment):
        return f"puts on {garment}, pulling it on over {pron} shoulders"
    return f"puts on {garment}"


ACCESSORY = re.compile(r"\b(glasses|sunglasses|hat|cap|beanie|beret|scarf|necklace|earrings|tie|headband|gloves|"
                       r"watch|bracelet|bandana|mask)\b", re.I)


def garment_kind(garment: str) -> str:
    """outerwear (goes on over the top), accessory (added), or top (replaces what she wears)."""
    if OUTERWEAR.search(garment):
        return "outerwear"
    if ACCESSORY.search(garment) and not UPPER_GARMENT.search(garment):
        return "accessory"
    return "top"


# texture words dropped from the inner layer once something is worn over it: with "over a chunky mustard-yellow
# knit sweater" the visible sweater front turned grainy over ~20 s in 5/5 runs (p4h, p4i). Being tested (p4k).
TEXTURE_WORDS = re.compile(r"\b(chunky|knit|knitted|cable-knit|ribbed|fuzzy|fluffy|woolly|wooly|wool|thick|cozy|cosy)"
                           r"\b\s*", re.I)


def layered_outfit(new: str, old: str, plain_inner: bool = True) -> str:
    """Outerwear goes on over the innermost layer of the old outfit; anything else replaces it."""
    garment = re.sub(r"^wearing\s+", "", new.strip(), flags=re.I)
    base = re.split(r"\s+over\s+", re.sub(r"^wearing\s+", "", old.strip(), flags=re.I))[-1]
    if OUTERWEAR.search(garment) and base and not OUTERWEAR.search(base.split(" and ")[0]):
        if plain_inner:
            base = re.sub(r"\s+", " ", TEXTURE_WORDS.sub("", base)).strip()
        return f"wearing {garment} over {base}"
    return new


def outfit_change(new: str, old: str) -> tuple[str, str]:
    """(outfit text while the change is acted out, outfit text afterwards). Measured (p4d/p4f):
    - outerwear: act it in the old outfit, then "X over <the inner top>" (with only "wearing X" the sweater front
      still showing under the open jacket morphed into a knit zip front);
    - a top that replaces: act it with no outfit text (the old outfit named during the act kept the sweater and the
      shirt went on over everything; without it the denim shirt replaced the sweater cleanly);
    - an accessory: added to the outfit, which otherwise would lose the sweater from the prompt."""
    garment = re.sub(r"^wearing\s+", "", new.strip(), flags=re.I)
    kind = garment_kind(garment)
    if kind == "outerwear":
        return old, layered_outfit(new, old)
    if kind == "accessory":
        return old, (f"{old} and {garment}" if old and garment.lower() not in old.lower() else (old or new))
    return "", new


def act_scene(scene: str) -> str:
    """'standing in a sunny park' -> she looks around while the place changes."""
    place = re.sub(r"^((standing|now)\s+)?(in|at|on|inside)\s+", "", scene.strip(), flags=re.I)
    return f"looks around in wonder as the surroundings change to {place}"


def scene_phrase(t: str) -> str:
    t = re.sub(r"^(she|he|they|the (woman|man|person|character))\s+(is|are)\s+(now\s+)?", "", t, flags=re.I).strip()
    t = re.sub(r"^(change|set|make)\s+(the\s+)?(background|backdrop|scene|setting)\s+(to|into)\s+", "", t, flags=re.I)
    t = re.sub(r"^(move|moves|go|goes)\s+to\s+", "in ", t, flags=re.I)
    if not re.match(r"^(in|at|on|inside|outside|standing|under|by|near|against|with)\b", t, re.I):
        t = f"standing in {t}" if not re.search(r"\b(background|backdrop|light)\b", t, re.I) else t
    return t


@dataclass
class Director:
    text: CharacterText
    neutral_action: str = NEUTRAL_ACTION
    current: Command = field(default_factory=lambda: Command("neutral", ""))
    started: int = 0
    log: list[dict] = field(default_factory=list)
    # Phase 4 switches (load params of the pipeline; all off = the Phase 3 director)
    library: bool = False  # plain commands get the library's measured caption
    release: bool = False  # hand actions end with an active release before the neutral stance
    release_chunks: int = 2
    min_action_s: float = 0.0  # floor on a one-shot action's length (phrasing sweeps)
    # clothing sends are acted out ("puts on a red leather jacket ...") for `act_chunks`, in the old outfit, and the
    # new outfit takes over the prompt afterwards (live test: the sweater morphed in place while she stood).
    # Scene sends keep the morph: acting them ("looks around as the surroundings change ...") left the old
    # backdrop in place in 2/2 seeds, while the morph took in 2/2 (p4d_chg).
    act_changes: bool = False
    act_chunks: int = 6
    # outerwear afterwards as "X over <the inner top>" (True) or just "wearing X" (False): see outfit_change()
    layer_outerwear: bool = True
    _pending: tuple[str, str, int] | None = None  # (slot, new text, chunk it applies from)
    last_change: str | None = None  # kind of the last clothing send: outerwear | top | accessory
    actions: list[ActionDef] = field(default_factory=lambda: list(LIBRARY))  # LIBRARY + apply_overrides()

    @property
    def pron(self) -> str:
        return pronoun_for(self.text.identity)

    def compose(self, action: str) -> str:
        parts = [self.text.identity, self.text.outfit, action, self.text.scene, self.text.framing]
        return ", ".join(p for p in parts if p) + "."

    def neutral_text(self) -> str:
        return self.neutral_action.format(p=self.pron) if "{p}" in self.neutral_action else self.neutral_action

    def library_texts(self) -> list[str]:
        """Every caption the library can produce (actions + releases): pre-encoded at load."""
        p = self.pron
        out = [a.caption.format(p=p) for a in self.actions]
        out += sorted({a.release.format(p=p) for a in self.actions if a.release})
        return out

    def wants_rewrite(self, raw: str) -> bool:
        """A free-text action: not in the library, not clothing/scene/stop. The LLM director's input (llm.py)."""
        cmd = classify(raw)
        return cmd.kind == "action" and not (self.library and library_match(raw, self.actions) is not None)

    def send(self, raw: str, chunk: int, caption: str | None = None) -> Command:
        """`caption`: the LLM director's rewrite of a free-text action (used instead of to_caption)."""
        cmd = classify(raw)
        prev, prev_phase = self.current, self.phase(chunk)
        if cmd.kind == "action":
            lib = library_match(raw, self.actions) if self.library else None
            if lib is not None:
                cmd.key, cmd.text = lib.key, lib.caption.format(p=self.pron)
                cmd.release = lib.release.format(p=self.pron) if lib.release else None
                if cmd.chunks is not None:  # counts ("twice") scale the library's own length
                    cmd.chunks = max(2, math.ceil(min(_count(raw), 6) * lib.seconds / CHUNK_S))
            elif caption:
                cmd.text = caption
                if cmd.chunks is not None:  # the caption names the movements: size the action by it too
                    cmd.chunks = max(cmd.chunks, max(2, math.ceil(min(_count(raw), 6) * _duration(caption)
                                                                    / CHUNK_S)))
            else:
                cmd.text = to_caption(cmd.text, self.pron)
            if cmd.chunks is not None and self.min_action_s:
                cmd.chunks = max(cmd.chunks, math.ceil(self.min_action_s / CHUNK_S))
        self._apply_pending(chunk, force=True)
        if cmd.kind == "outfit":
            self.last_change = garment_kind(re.sub(r"^wearing\s+", "", outfit_phrase(cmd.text), flags=re.I))
        if cmd.kind == "outfit" and self.act_changes:
            new = outfit_phrase(cmd.text)
            during, after = outfit_change(new, self.text.outfit)
            if not self.layer_outerwear and garment_kind(re.sub(r"^wearing\s+", "", new, flags=re.I)) == "outerwear":
                after = new
            self.text.outfit = during
            self._pending = ("outfit", after, chunk + self.act_chunks)
            self.current = Command("action", act_outfit(new, self.pron), self.act_chunks,
                                   release=RELEASE_HANDS.format(p=self.pron))
        elif cmd.kind == "outfit":
            self.text.outfit = outfit_phrase(cmd.text)
            self.current = Command("neutral", "")  # the new state shows through the neutral prompt
        elif cmd.kind == "scene":
            self.text.scene = scene_phrase(cmd.text)
            self.current = Command("neutral", "")
        elif (cmd.kind == "neutral" and self.release and prev.kind == "action" and prev.release
              and prev_phase in ("action", "hold")):
            self.current = Command("release", "", release=prev.release)  # "stop" lets go of the pose first
        else:
            self.current = cmd
        self.started = chunk
        self.log.append({"chunk": chunk, "sent": raw, "kind": cmd.kind, "chunks": cmd.chunks, "key": cmd.key,
                         "caption": cmd.text if cmd.kind == "action" else "", "llm": bool(caption),
                         "outfit": self.text.outfit, "scene": self.text.scene})
        return cmd

    def phase(self, chunk: int) -> str:
        c = self.current
        k = chunk - self.started
        if c.kind == "release":
            return "release" if k < self.release_chunks else "neutral"
        if c.kind != "action":
            return "neutral"
        if c.chunks is None:
            return "hold"
        if k < c.chunks:
            return "action"
        if self.release and c.release and k < c.chunks + self.release_chunks:
            return "release"
        return "neutral"

    def _apply_pending(self, chunk: int, force: bool = False) -> None:
        if self._pending is not None and (force or chunk >= self._pending[2]):
            slot, new, _ = self._pending
            if slot == "outfit":
                self.text.outfit = new
            else:
                self.text.scene = new
            self._pending = None

    def prompt(self, chunk: int) -> tuple[str, str]:
        """(prompt text for this chunk, phase: action | hold | release | neutral)."""
        self._apply_pending(chunk)
        ph = self.phase(chunk)
        if ph in ("action", "hold"):
            action = self.current.text
        elif ph == "release":
            action = self.current.release
        else:
            action = self.neutral_text()
        return self.compose(action), ph
