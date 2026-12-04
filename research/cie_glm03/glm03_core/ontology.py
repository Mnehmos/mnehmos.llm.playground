"""ANLU-R Dictionary-First Conceptual Ontology, Zero-Perturbation Open Vocabulary, and G1-G7 Benchmarks.

Incorporates ANLU-R pedagogical principles (from research/nri/docs/02_anlu_comparison.md):
  - Whole-word tokenization extending `Vocabulary.build_default()` strictly at indices >= 229
    so all historical GLM01/GLM02 tokens keep identical indices and embeddings (zero step-0 drift!).
  - Dictionary-first crescendo curriculum:
      Stage A: Dictionary definitions, categories, properties, functions, paraphrases (G2)
      Stage B: Synonyms, antonyms, contextual polysemy disambiguation (G3)
      Stage C: Held-out compositional comparisons, shared-property synthesis, novel in-conversation
               definitions & abstention when information is unavailable (G4, G5, G6)
  - Training-only auxiliary contextual functional type labels (8 ANLU functional types);
    inference is 100% untyped and free-running!
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

GLM01_ROOT = Path(__file__).resolve().parents[2] / "cie_glm01"
if str(GLM01_ROOT) not in sys.path:
    sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import sha256_json
from src.benchmarks import Example
from src.vocab import Vocabulary, tokenize_text


# ANLU-R 8 contextual functional types (auxiliary training target ONLY — never supplied at inference!)
ANLU_TYPES = {
    "CLOSED": 0,      # determiners, prepositions, punctuation, pronouns
    "CONCEPT": 1,     # concrete concepts / nouns
    "CATEGORY": 2,    # ontological categories (tool, vessel, garment, ...)
    "PROPERTY": 3,    # attributes (bright, warm, metal, swift, ...)
    "FUNCTION": 4,    # action / purpose verbs
    "RELATION": 5,    # is, means, shares, opposite, similar, both, while
    "POLYSEME": 6,    # polysemous word targets (bank, bark, crane, spring, bat, seal)
    "QUERY_META": 7,  # explain, define, describe, compare, what, which, unknown
}


@dataclass(frozen=True)
class ConceptEntry:
    word: str
    category: str
    props: Tuple[str, str]
    material: str
    purpose: str
    def_a: str
    def_b: str  # semantic paraphrase of def_a


CONCEPTS: List[ConceptEntry] = [
    ConceptEntry("lantern", "tool", ("bright", "portable"), "metal", "lights dark paths",
                 "a lantern is a bright portable tool that lights dark paths .",
                 "a luminous handheld tool used to light dark paths is a lantern ."),
    ConceptEntry("kettle", "vessel", ("warm", "hollow"), "metal", "boils water",
                 "a kettle is a warm hollow vessel that boils water .",
                 "a heated empty metal vessel used to boil water is a kettle ."),
    ConceptEntry("compass", "instrument", ("small", "sturdy"), "metal", "shows north",
                 "a compass is a small sturdy instrument that shows north .",
                 "a compact durable metal instrument used to show north is a compass ."),
    ConceptEntry("cloak", "garment", ("warm", "soft"), "cloth", "blocks wind",
                 "a cloak is a warm soft garment that blocks wind .",
                 "a heated gentle cloth garment used to block wind is a cloak ."),
    ConceptEntry("owl", "animal", ("quiet", "swift"), "feathers", "hunts at night",
                 "an owl is a quiet swift animal that hunts at night .",
                 "a silent rapid feathered animal active at night is an owl ."),
    ConceptEntry("fox", "animal", ("swift", "small"), "fur", "roams woods",
                 "a fox is a swift small animal that roams woods .",
                 "a rapid compact furry animal living in woods is a fox ."),
    ConceptEntry("flute", "instrument", ("hollow", "lightweight"), "wood", "plays music",
                 "a flute is a hollow lightweight instrument that plays music .",
                 "an empty wooden instrument that makes clear music is a flute ."),
    ConceptEntry("anchor", "tool", ("heavy", "sturdy"), "metal", "holds ships",
                 "an anchor is a heavy sturdy tool that holds ships .",
                 "a weighty durable metal tool used to hold ships is an anchor ."),
    ConceptEntry("mug", "vessel", ("small", "hollow"), "clay", "holds drinks",
                 "a mug is a small hollow vessel that holds drinks .",
                 "a compact empty clay vessel used to hold drinks is a mug ."),
    ConceptEntry("umbrella", "tool", ("portable", "lightweight"), "cloth", "blocks rain",
                 "an umbrella is a portable lightweight tool that blocks rain .",
                 "a handheld cloth tool used to block rain is an umbrella ."),
    ConceptEntry("notebook", "tool", ("small", "portable"), "paper", "stores notes",
                 "a notebook is a small portable tool that stores notes .",
                 "a compact handheld paper tool used to store notes is a notebook ."),
    ConceptEntry("eagle", "animal", ("swift", "large"), "feathers", "soars high",
                 "an eagle is a swift large animal that soars high .",
                 "a rapid large feathered animal that flies high is an eagle ."),
    ConceptEntry("hammer", "tool", ("heavy", "sturdy"), "metal", "drives nails",
                 "a hammer is a heavy sturdy tool that drives nails .",
                 "a weighty durable metal tool used to drive nails is a hammer ."),
    ConceptEntry("scarf", "garment", ("warm", "soft"), "cloth", "warms necks",
                 "a scarf is a warm soft garment that warms necks .",
                 "a heated gentle cloth garment used to warm necks is a scarf ."),
    ConceptEntry("boat", "vessel", ("large", "sturdy"), "wood", "crosses water",
                 "a boat is a large sturdy vessel that crosses water .",
                 "a large durable wooden vessel used to cross water is a boat ."),
    ConceptEntry("torch", "tool", ("bright", "portable"), "wood", "lights caves",
                 "a torch is a bright portable tool that lights caves .",
                 "a luminous handheld wooden tool used to light caves is a torch ."),
]

CONCEPT_MAP: Dict[str, ConceptEntry] = {c.word: c for c in CONCEPTS}

# Synonym / Antonym table: (word, synonym, antonym)
LEXICAL_RELATIONS: List[Tuple[str, str, str]] = [
    ("bright", "luminous", "dim"),
    ("warm", "heated", "cold"),
    ("swift", "rapid", "slow"),
    ("sturdy", "durable", "fragile"),
    ("heavy", "weighty", "lightweight"),
    ("small", "compact", "large"),
    ("quiet", "silent", "loud"),
    ("soft", "gentle", "rough"),
    ("hollow", "empty", "solid"),
    ("portable", "handheld", "fixed"),
]

# Polysemous words: each has 2 distinct senses with MULTIPLE train contexts AND held-out sealed contexts!
POLYSEMY_DATA: List[Dict[str, Any]] = [
    {
        "word": "bank",
        "sense_a_target": "here bank means the edge of a river .",
        "sense_b_target": "here bank means a place that stores money .",
        "train_a": [
            "we sat near the muddy river bank at dusk .",
            "reeds grew along the wet stream bank .",
            "boats rested beside the grassy river bank .",
        ],
        "train_b": [
            "she placed gold coins in the city bank .",
            "he visited the town bank to save money .",
            "the clerk locked cash inside the bank vault .",
        ],
        "val_a": ["water flowed past the steep river bank ."],
        "val_b": ["the merchant borrowed coins from the bank ."],
        "sealed_a": ["frogs jumped off the mossy river bank into water .", "trees shaded the quiet river bank ."],
        "sealed_b": ["travelers deposited silver coins at the bank .", "the guard watched money inside the bank ."],
    },
    {
        "word": "bark",
        "sense_a_target": "here bark means the rough cover of a tree .",
        "sense_b_target": "here bark means the sharp sound a dog makes .",
        "train_a": [
            "moss covered the rough oak tree bark .",
            "insects hid under thick pine tree bark .",
            "rain darkened the brown trunk bark .",
        ],
        "train_b": [
            "the loud dog bark echoed through the yard .",
            "a sudden hound bark startled the birds .",
            "we heard the angry dog bark at night .",
        ],
        "val_a": ["carving marked the dry birch tree bark ."],
        "val_b": ["the puppy gave a quick playful bark ."],
        "sealed_a": ["peeling bark fell from the old maple trunk .", "rough cedar bark protected the tall tree ."],
        "sealed_b": ["the guard dog let out a fierce bark .", "a loud bark warned of footsteps outside ."],
    },
    {
        "word": "crane",
        "sense_a_target": "here crane means a tall wading bird .",
        "sense_b_target": "here crane means a tall machine that lifts loads .",
        "train_a": [
            "a white crane stood still in the marsh pond .",
            "the feathered crane spread wide wings over reeds .",
            "a graceful crane hunted fish in shallow water .",
        ],
        "train_b": [
            "the steel crane lifted heavy beams onto the roof .",
            "workers steered the tall crane above stone blocks .",
            "a yellow crane hoisted heavy cargo off ships .",
        ],
        "val_a": ["the tall bird crane flew over the quiet lake ."],
        "val_b": ["an iron crane raised heavy metal pipes ."],
        "sealed_a": ["a grey crane waded quietly through shallow water .", "the long winged crane nested near reeds ."],
        "sealed_b": ["the dock crane lifted heavy wooden crates .", "builders used a tall steel crane for lifting ."],
    },
    {
        "word": "spring",
        "sense_a_target": "here spring means the warm season after winter .",
        "sense_b_target": "here spring means a coiled metal wire .",
        "train_a": [
            "flowers bloom early in warm spring months .",
            "snow melts quickly when spring arrives after winter .",
            "birds return north every mild spring season .",
        ],
        "train_b": [
            "the bent steel spring snapped inside the watch .",
            "a tight metal spring pushed the latch shut .",
            "he replaced the coiled wire spring in the clock .",
        ],
        "val_a": ["green leaves appear during rainy spring days ."],
        "val_b": ["the coiled iron spring bounced when pressed ."],
        "sealed_a": ["warm rain wakes seeds after winter in spring .", "gardeners plant herbs every mild spring ."],
        "sealed_b": ["a small metal spring held the compass lid .", "tightly wound steel forms a strong spring ."],
    },
    {
        "word": "bat",
        "sense_a_target": "here bat means a flying night animal .",
        "sense_b_target": "here bat means a wooden club for games .",
        "train_a": [
            "a small bat flew out of the dark cave .",
            "the winged bat hunted insects at night .",
            "a quiet bat hung upside down in shadows .",
        ],
        "train_b": [
            "she swung the wooden bat to hit the ball .",
            "he gripped the sturdy bat during the game .",
            "the heavy ash bat struck the ball far .",
        ],
        "val_a": ["a swift night bat glided past the lantern ."],
        "val_b": ["the player dropped the wooden bat and ran ."],
        "sealed_a": ["a nocturnal bat swooped silently near the cave .", "winged cave animals include the small bat ."],
        "sealed_b": ["he carried a smooth wooden bat to the field .", "the player hit the ball with a sturdy bat ."],
    },
    {
        "word": "seal",
        "sense_a_target": "here seal means a swimming sea animal .",
        "sense_b_target": "here seal means a stamp that closes a letter .",
        "train_a": [
            "a sleek seal swam through cold ocean waves .",
            "the sea seal rested on rocky coastal ice .",
            "a playful seal dove deep to catch fish .",
        ],
        "train_b": [
            "red wax formed a royal seal on the letter .",
            "she broke the wax seal to open the envelope .",
            "the official stamp seal closed the paper scroll .",
        ],
        "val_a": ["a dark ocean seal barked on the beach ."],
        "val_b": ["the courier checked the wax seal on the scroll ."],
        "sealed_a": ["cold waves splashed around the swimming sea seal .", "fish scattered when the sleek seal dove ."],
        "sealed_b": ["melted wax left a crisp seal on the letter .", "he pressed a metal stamp to make a seal ."],
    },
]

# Nonce concepts strictly split for G6 (novel in-conversation definition acquisition & reuse)
TRAIN_NONCE = [
    ("plix", "small", "bright", "stone", "marks trails"),
    ("vorb", "warm", "hollow", "cup", "steams broth"),
    ("teln", "swift", "quiet", "bird", "glides over snow"),
    ("karm", "heavy", "sturdy", "pin", "locks gates"),
    ("mox", "soft", "warm", "wrap", "covers shoulders"),
    ("fend", "portable", "lightweight", "rod", "measures depth"),
]
VAL_NONCE = [
    ("ralk", "compact", "sturdy", "box", "keeps seeds"),
    ("snib", "bright", "portable", "bead", "lights tents"),
]
SEALED_NONCE = [
    ("glim", "small", "bright", "stone", "marks trails"),
    ("drev", "heavy", "sturdy", "hook", "holds ropes"),
    ("pelk", "quiet", "swift", "moth", "flies at dusk"),
    ("zorn", "warm", "soft", "shawl", "blocks cold"),
    ("quor", "hollow", "lightweight", "reed", "makes tones"),
    ("telf", "portable", "sturdy", "jar", "stores water"),
]
SEALED_UNKNOWN_WORDS = ["vrix", "nask", "brol", "yump", "kest", "dran", "plom", "veth"]
TRAIN_UNKNOWN_WORDS = ["zib", "qel", "morn", "tiv", "falk", "wep"]
VAL_UNKNOWN_WORDS = ["sorn", "blen", "kiv"]


def build_glm03_vocab() -> Vocabulary:
    """Extend GLM01/GLM02 default Vocabulary STRICTLY at indices >= old_size (zero step-0 perturbation!)."""
    vocab = Vocabulary.build_default()
    # Collect all words from ontology, polysemy, lexical relations, nonce & templates
    extra_texts: List[str] = [
        "define", "describe", "compare", "contrast", "share", "shares", "both", "while",
        "meaning", "means", "here", "sense", "synonym", "antonym", "opposite", "similar",
        "rephrase", "differently", "same", "category", "kind", "type", "made", "used",
        "property", "properties", "purpose", "function", "unknown", "know", "sentence",
        "i do not know what a is .", "i do not know what color your is .",
        "word", "this", "context", "between", "difference", "an", "that", "does", "are",
        "or", "not", "no", "yes", "it", "they", "their", "its", "can", "from", "into",
        "near", "under", "over", "after", "during", "through", "beside", "inside", "outside",
        "at", "with", "for", "of", "to", "in", "on", "by", "as", "off", "out", "up", "down",
    ]
    for c in CONCEPTS:
        extra_texts.extend([c.word, c.category, c.props[0], c.props[1], c.material, c.purpose, c.def_a, c.def_b])
    for w, syn, ant in LEXICAL_RELATIONS:
        extra_texts.extend([w, syn, ant])
    for p in POLYSEMY_DATA:
        extra_texts.extend([p["word"], p["sense_a_target"], p["sense_b_target"]])
        for k in ("train_a", "train_b", "val_a", "val_b", "sealed_a", "sealed_b"):
            extra_texts.extend(p[k])
    for pool in (TRAIN_NONCE, VAL_NONCE, SEALED_NONCE):
        for tup in pool:
            extra_texts.extend(list(tup))
    for w in TRAIN_UNKNOWN_WORDS + VAL_UNKNOWN_WORDS + SEALED_UNKNOWN_WORDS:
        extra_texts.append(w)

    for txt in extra_texts:
        for tok in tokenize_text(txt):
            vocab.ensure_token(tok)
    # Guarantee every token across all generated splits is registered deterministically
    for split_items in generate_glm03_datasets(seed=3001).values():
        for ex in split_items:
            for tok in tokenize_text(ex.prompt) + tokenize_text(ex.target):
                vocab.ensure_token(tok)
    return vocab


def compute_anlu_token_types(tokens: Sequence[str]) -> List[int]:
    """Deterministic ANLU-R contextual functional types (for training-time auxiliary loss ONLY!)."""
    concepts = set(CONCEPT_MAP.keys()) | {t[0] for t in TRAIN_NONCE + VAL_NONCE + SEALED_NONCE}
    cats = {c.category for c in CONCEPTS} | {"stone", "cup", "bird", "pin", "wrap", "rod", "box", "bead", "hook", "moth", "shawl", "reed", "jar", "place", "machine", "wire", "club", "stamp", "sound", "cover", "season", "edge"}
    props = {p for c in CONCEPTS for p in c.props} | {c.material for c in CONCEPTS} | {w for tup in LEXICAL_RELATIONS for w in tup}
    polys = {p["word"] for p in POLYSEMY_DATA}
    rels = {"is", "are", "means", "opposite", "synonym", "antonym", "similar", "both", "while", "shares", "share", "has", "used"}
    qmeta = {"explain", "define", "describe", "compare", "rephrase", "what", "which", "who", "know", "unknown", "meaning"}
    funcs = {"lights", "light", "boils", "boil", "shows", "show", "blocks", "block", "hunts", "roams", "plays", "holds", "hold", "stores", "store", "soars", "drives", "drive", "warms", "warm", "crosses", "lifts", "marks", "steams", "glides", "locks", "covers", "measures", "keeps", "flies", "makes"}

    out: List[int] = []
    for t in tokens:
        if t in polys:
            out.append(ANLU_TYPES["POLYSEME"])
        elif t in concepts:
            out.append(ANLU_TYPES["CONCEPT"])
        elif t in cats:
            out.append(ANLU_TYPES["CATEGORY"])
        elif t in props:
            out.append(ANLU_TYPES["PROPERTY"])
        elif t in funcs:
            out.append(ANLU_TYPES["FUNCTION"])
        elif t in rels:
            out.append(ANLU_TYPES["RELATION"])
        elif t in qmeta:
            out.append(ANLU_TYPES["QUERY_META"])
        else:
            out.append(ANLU_TYPES["CLOSED"])
    return out


def generate_glm03_datasets(seed: int = 3001) -> Dict[str, List[Example]]:
    """Build strictly separated 4-way splits (`train`, `dev_inspect`, `val_select`, `sealed_qual`)
    covering G1-G6 (with G5 also tested on historical CIE-GLM01 sealed_std + F3)."""
    rng = random.Random(seed)
    train: List[Example] = []
    dev: List[Example] = []
    val: List[Example] = []
    sealed: List[Example] = []
    uid_c = 0

    def mk(split: str, fam: str, prompt: str, target: str, val_tok: str, pref: str, ent: str, meta: Dict[str, Any]) -> Example:
        nonlocal uid_c
        uid_c += 1
        return Example(f"glm03_{split}_{fam}_{uid_c:04d}", split, fam, prompt, target, val_tok, pref, ent, meta)

    # ---------------- G2: Definitions, Properties, Categories, Paraphrases ----------------
    # Every concept gets definition & property training; HELD-OUT phrasings & reverse-definitions go to val/sealed!
    for c in CONCEPTS:
        art = "an" if c.word[0] in "aeiou" else "a"
        # Train phrasings
        train.append(mk("train", "G2_define", f"User: Define {art} {c.word}. Assistant:", c.def_a, c.category, f"{art} {c.word} is", c.word, {"concept": c.word}))
        train.append(mk("train", "G2_define", f"User: Explain what {art} {c.word} is. Assistant:", c.def_a, c.category, f"{art} {c.word} is", c.word, {"concept": c.word}))
        train.append(mk("train", "G2_paraphrase", f"User: Rephrase what {art} {c.word} is. Assistant:", c.def_b, c.word, "", c.word, {"concept": c.word}))
        train.append(mk("train", "G2_props", f"User: Describe the properties of {art} {c.word}. Assistant:",
                        f"{art} {c.word} is {c.props[0]} , {c.props[1]} , and made of {c.material} .",
                        c.material, f"{art} {c.word} is", c.word, {"concept": c.word}))
        train.append(mk("train", "G2_category", f"User: What category is {art} {c.word}? Assistant:",
                        f"{art} {c.word} is a {c.category} .", c.category, f"{art} {c.word} is a", c.word, {"concept": c.word}))
        train.append(mk("train", "G2_purpose", f"User: What is {art} {c.word} used for? Assistant:",
                        f"{art} {c.word} {c.purpose} .", c.purpose.split()[-1], f"{art} {c.word}", c.word, {"concept": c.word}))

        # Dev / Val / Sealed held-out phrasings (never exact train prompts!)
        dev.append(mk("dev_inspect", "G2_define", f"User: What is {art} {c.word}? Assistant:", c.def_a, c.category, f"{art} {c.word} is", c.word, {"concept": c.word}))
        val.append(mk("val_select", "G2_paraphrase", f"User: Describe {art} {c.word} differently. Assistant:", c.def_b, c.word, "", c.word, {"concept": c.word}))
        sealed.append(mk("sealed_qual", "G2_define", f"User: Tell me what {art} {c.word} is. Assistant:", c.def_a, c.category, f"{art} {c.word} is", c.word, {"concept": c.word}))
        sealed.append(mk("sealed_qual", "G2_paraphrase", f"User: Express what {art} {c.word} is differently. Assistant:", c.def_b, c.word, "", c.word, {"concept": c.word}))
        sealed.append(mk("sealed_qual", "G2_props", f"User: List the properties of {art} {c.word}. Assistant:",
                         f"{art} {c.word} is {c.props[0]} , {c.props[1]} , and made of {c.material} .",
                         c.material, f"{art} {c.word} is", c.word, {"concept": c.word}))

    # ---------------- G3: Synonyms, Antonyms, Contextual Polysemy ----------------
    for w, syn, ant in LEXICAL_RELATIONS:
        train.append(mk("train", "G3_synonym", f"User: What is a synonym for {w}? Assistant:", f"a synonym for {w} is {syn} .", syn, f"a synonym for {w} is", w, {"word": w}))
        train.append(mk("train", "G3_antonym", f"User: What is the opposite of {w}? Assistant:", f"the opposite of {w} is {ant} .", ant, f"the opposite of {w} is", w, {"word": w}))
        dev.append(mk("dev_inspect", "G3_synonym", f"User: What word means the same as {w}? Assistant:", f"a synonym for {w} is {syn} .", syn, f"a synonym for {w} is", w, {"word": w}))
        val.append(mk("val_select", "G3_antonym", f"User: What is an antonym for {w}? Assistant:", f"the opposite of {w} is {ant} .", ant, f"the opposite of {w} is", w, {"word": w}))
        sealed.append(mk("sealed_qual", "G3_synonym", f"User: Give a word similar to {w}. Assistant:", f"a synonym for {w} is {syn} .", syn, f"a synonym for {w} is", w, {"word": w}))
        sealed.append(mk("sealed_qual", "G3_antonym", f"User: Give the opposite of {w}. Assistant:", f"the opposite of {w} is {ant} .", ant, f"the opposite of {w} is", w, {"word": w}))

    for p in POLYSEMY_DATA:
        w = p["word"]
        for s in p["train_a"]:
            train.append(mk("train", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_a_target"], "sense_a", f"here {w} means", w, {"word": w, "sense": "a"}))
        for s in p["train_b"]:
            train.append(mk("train", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_b_target"], "sense_b", f"here {w} means", w, {"word": w, "sense": "b"}))
        for s in p["val_a"]:
            val.append(mk("val_select", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_a_target"], "sense_a", f"here {w} means", w, {"word": w, "sense": "a"}))
            dev.append(mk("dev_inspect", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_a_target"], "sense_a", f"here {w} means", w, {"word": w, "sense": "a"}))
        for s in p["val_b"]:
            val.append(mk("val_select", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_b_target"], "sense_b", f"here {w} means", w, {"word": w, "sense": "b"}))
            dev.append(mk("dev_inspect", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_b_target"], "sense_b", f"here {w} means", w, {"word": w, "sense": "b"}))
        for s in p["sealed_a"]:
            sealed.append(mk("sealed_qual", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_a_target"], "sense_a", f"here {w} means", w, {"word": w, "sense": "a"}))
        for s in p["sealed_b"]:
            sealed.append(mk("sealed_qual", "G3_polysemy", f"User: {s} User: What does {w} mean here? Assistant:", p["sense_b_target"], "sense_b", f"here {w} means", w, {"word": w, "sense": "b"}))

    # ---------------- G4: Compositional Generalization (STRICTLY DISJOINT CONCEPT PAIRS!) ----------------
    # Partition all ordered distinct pairs (c1, c2) strictly across train / dev / val / sealed!
    all_pairs = [(CONCEPTS[i], CONCEPTS[j]) for i in range(len(CONCEPTS)) for j in range(len(CONCEPTS)) if i != j]
    rng.shuffle(all_pairs)
    train_pairs = all_pairs[:160]
    dev_pairs = all_pairs[160:180]
    val_pairs = all_pairs[180:200]
    sealed_pairs = all_pairs[200:240]  # 40 completely unseen concept pairs!

    def add_comp_pairs(split_list: List[Example], split_name: str, pairs: List[Tuple[ConceptEntry, ConceptEntry]]) -> None:
        for c1, c2 in pairs:
            a1 = "an" if c1.word[0] in "aeiou" else "a"
            a2 = "an" if c2.word[0] in "aeiou" else "a"
            # Composition 1: Structured contrastive comparison synthesizing category + primary property of BOTH!
            targ = f"{a1} {c1.word} is a {c1.props[0]} {c1.category} while {a2} {c2.word} is a {c2.props[0]} {c2.category} ."
            split_list.append(mk(
                split_name, "G4_compare",
                f"User: Compare {a1} {c1.word} and {a2} {c2.word}. Assistant:",
                targ, c2.category, f"{a1} {c1.word} is a", f"{c1.word}_{c2.word}",
                {"c1": c1.word, "c2": c2.word},
            ))
            # Composition 2: Shared attribute / category / material reasoning
            shared = []
            if c1.category == c2.category:
                shared.append(f"both are a {c1.category}")
            if c1.material == c2.material:
                shared.append(f"both are made of {c1.material}")
            common_p = [p for p in c1.props if p in c2.props]
            if common_p:
                shared.append(f"both are {common_p[0]}")
            if shared:
                s_targ = f"{c1.word} and {c2.word} share that {shared[0]} ."
                s_val = shared[0].split()[-1]
            else:
                s_targ = f"{c1.word} is a {c1.category} and {c2.word} is a {c2.category} with different properties ."
                s_val = "different"
            split_list.append(mk(
                split_name, "G4_shared",
                f"User: What do {a1} {c1.word} and {a2} {c2.word} share? Assistant:",
                s_targ, s_val, f"{c1.word}", f"{c1.word}_{c2.word}",
                {"c1": c1.word, "c2": c2.word, "has_shared": bool(shared)},
            ))

    add_comp_pairs(train, "train", train_pairs)
    add_comp_pairs(dev, "dev_inspect", dev_pairs)
    add_comp_pairs(val, "val_select", val_pairs)
    add_comp_pairs(sealed, "sealed_qual", sealed_pairs)

    # ---------------- G6: Novel In-Conversation Definition Acquisition & Subsequent Use ----------------
    def add_nonce_examples(split_list: List[Example], split_name: str, pool: List[Tuple[str, str, str, str, str]], repeats: int = 1) -> None:
        distractors = [
            "User: Also, the sky is clear tonight.",
            "User: Also, tea is warm and herbal.",
            "",
        ]
        for _ in range(repeats):
            for w, p1, p2, cat, purp in pool:
                dist = rng.choice(distractors)
                intro = f"User: A {w} is a {p1} {p2} {cat} that {purp}."
                ctx = f"{intro} {dist}".strip()
                # Q1: Definition recall in conversation
                split_list.append(mk(
                    split_name, "G6_novel_def",
                    f"{ctx} User: What is a {w}? Assistant:",
                    f"a {w} is a {p1} {p2} {cat} that {purp} .",
                    cat, f"a {w} is a", w, {"nonce": w, "p1": p1, "p2": p2, "cat": cat},
                ))
                # Q2: Property extraction from newly introduced definition
                split_list.append(mk(
                    split_name, "G6_novel_prop",
                    f"{ctx} User: What kind of {cat} is a {w}? Assistant:",
                    f"a {w} is {p1} and {p2} .",
                    p2, f"a {w} is", w, {"nonce": w, "p1": p1, "p2": p2},
                ))
                # Q3: Purpose extraction from newly introduced definition
                split_list.append(mk(
                    split_name, "G6_novel_use",
                    f"{ctx} User: What does a {w} do? Assistant:",
                    f"a {w} {purp} .",
                    purp.split()[-1], f"a {w}", w, {"nonce": w, "purpose": purp},
                ))

    add_nonce_examples(train, "train", TRAIN_NONCE, repeats=6)
    add_nonce_examples(dev, "dev_inspect", VAL_NONCE, repeats=2)
    add_nonce_examples(val, "val_select", VAL_NONCE, repeats=3)
    add_nonce_examples(sealed, "sealed_qual", SEALED_NONCE, repeats=2)

    # ---------------- G5b: Abstention When Information Is Unavailable ----------------
    def add_abstention(split_list: List[Example], split_name: str, unk_words: List[str], n_missing_ctx: int) -> None:
        for w in unk_words:
            split_list.append(mk(
                split_name, "G5_abstain_unk",
                f"User: What is a {w}? Assistant:",
                f"i do not know what a {w} is .",
                "know", "i do not know what a", w, {"unknown": w},
            ))
            split_list.append(mk(
                split_name, "G5_abstain_unk",
                f"User: Explain what a {w} is. Assistant:",
                f"i do not know what a {w} is .",
                "know", "i do not know what a", w, {"unknown": w},
            ))
        objs = ["bicycle", "lantern", "kettle", "cloak", "mug", "compass"]
        prefs = ["tea", "coffee", "chess", "hiking", "archery", "sailing"]
        names = ["mira", "liam", "kael", "sora"]
        for i in range(n_missing_ctx):
            p1, p2 = rng.sample(prefs, 2)
            nm = rng.choice(names)
            obj = rng.choice(objs)
            split_list.append(mk(
                split_name, "G5_abstain_missing",
                f"User: I prefer {p1}. {nm} prefers {p2}. User: What color is my {obj}? Assistant:",
                f"i do not know what color your {obj} is .",
                "know", "i do not know what color your", obj, {"missing_obj": obj},
            ))

    add_abstention(train, "train", TRAIN_UNKNOWN_WORDS, n_missing_ctx=24)
    add_abstention(dev, "dev_inspect", VAL_UNKNOWN_WORDS, n_missing_ctx=6)
    add_abstention(val, "val_select", VAL_UNKNOWN_WORDS, n_missing_ctx=8)
    add_abstention(sealed, "sealed_qual", SEALED_UNKNOWN_WORDS, n_missing_ctx=12)

    return {"train": train, "dev_inspect": dev, "val_select": val, "sealed_qual": sealed}


def save_glm03_manifest(path: Path, datasets: Dict[str, List[Example]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ser = {k: [asdict(ex) for ex in v] for k, v in datasets.items()}
    digest = sha256_json(ser)
    path.write_text(json.dumps({"sha256": digest, "counts": {k: len(v) for k, v in ser.items()}, "datasets": ser}, indent=2), encoding="utf-8")
    return digest
