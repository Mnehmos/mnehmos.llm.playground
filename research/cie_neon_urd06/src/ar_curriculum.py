"""
CIE-URD-06 — Unified Autoregressive Language, ANLU Concepts, Polysemy, Math & Conversational Curriculum
========================================================================================================
Whole-word & symbolic vocabulary (V = 128) for 100% native token-by-token free-running generation.
Every sequence has exact format:  <BOS> <prompt tokens...> > <target answer tokens...> <EOS>
Also provides ANLU-R contextual functional type IDs (8 classes, training-time auxiliary loss ONLY,
NEVER supplied at inference — directly testing `02_anlu_comparison.md` ANLU-R!).

Strictly held-out unseen entity identifiers:
  Train identifiers: alice, bob, cara, dan, eli, fay, gus, hana
  SEALED UNSEEN identifiers: ivo, jude, kora, leo
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# Vocabulary (exact V = 128 whole-word & symbolic tokens)
TOKENS: List[str] = [
    # 0..15: integer literals
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15",
    # 16..24: special & punctuation
    "<PAD>", "<BOS>", "<EOS>", ">", "?", "=", ",", ".", ":",
    # 25..46: operators, syntax & query words
    "add", "sub", "max", "xor", "then", "mystery", "let", "remember", "recall",
    "what", "does", "do", "is", "a", "an", "of", "in", "context", "means",
    "has", "opposite", "synonym",
    # 47..50: boolean / response words
    "yes", "no", "true", "false",
    # 51..68: 3-level ANLU conceptual ontology
    "animal", "mammal", "bird", "dog", "cat", "wolf", "sparrow", "eagle",
    "vehicle", "car", "boat", "tree", "river", "money", "night", "sport",
    "dark", "weight",
    # 69..88: properties, actions & polysemy disambiguated targets
    "barks", "meows", "howls", "flies", "chirps", "soars", "drives", "floats",
    "alive", "breathes", "shore", "vault", "club", "wooden", "bright", "small",
    "big", "large", "tiny", "fast",
    # 89..96: more synonyms/antonyms & polysemy targets
    "quick", "slow", "hot", "warm", "cold", "sound", "wood", "metal",
    # 97..100: TRUE POLYSEMOUS SURFACE TOKENS (same surface token, context-dependent sense!)
    "bank", "bat", "light", "bark",
    # 101..108: TRAIN entity identifiers (8)
    "alice", "bob", "cara", "dan", "eli", "fay", "gus", "hana",
    # 109..112: STRICTLY SEALED UNSEEN entity identifiers (4 — NEVER in Stage 3 training!)
    "ivo", "jude", "kora", "leo",
    # 113..127: reserved slots for future URD-06 vocabulary growth
    "<R0>", "<R1>", "<R2>", "<R3>", "<R4>", "<R5>", "<R6>", "<R7>",
    "<R8>", "<R9>", "<R10>", "<R11>", "<R12>", "<R13>", "<R14>",
]
assert len(TOKENS) == 128

VOCAB_SIZE = 128
MAX_SEQ = 20
TOK2ID: Dict[str, int] = {t: i for i, t in enumerate(TOKENS)}
ID2TOK: Dict[int, str] = {i: t for i, t in enumerate(TOKENS)}

PAD_ID = TOK2ID["<PAD>"]
BOS_ID = TOK2ID["<BOS>"]
EOS_ID = TOK2ID["<EOS>"]
DELIM_ID = TOK2ID[">"]

# ANLU-R 8 Contextual Functional Types (training-time auxiliary prediction target ONLY!)
TYPE_SPECIAL = 0
TYPE_NUMBER = 1
TYPE_OPERATOR = 2
TYPE_CONCEPT = 3
TYPE_PROPERTY = 4
TYPE_ENTITY = 5
TYPE_POLY_SENSE_A = 6
TYPE_POLY_SENSE_B = 7
NUM_TYPES = 8

NUM_SET = set(str(i) for i in range(16))
OP_SET = {"add", "sub", "max", "xor", "then", "mystery", "let", "remember", "recall", "opposite", "synonym", "means", "is", "has"}
CONCEPT_SET = {"animal", "mammal", "bird", "dog", "cat", "wolf", "sparrow", "eagle", "vehicle", "car", "boat", "tree", "river", "money", "night", "sport", "dark", "weight"}
PROP_SET = {"barks", "meows", "howls", "flies", "chirps", "soars", "drives", "floats", "alive", "breathes", "shore", "vault", "club", "wooden", "bright", "small", "big", "large", "tiny", "fast", "quick", "slow", "hot", "warm", "cold", "sound", "wood", "metal", "yes", "no", "true", "false"}
ENTITY_SET = {"alice", "bob", "cara", "dan", "eli", "fay", "gus", "hana", "ivo", "jude", "kora", "leo"}
SENSE_A_CTX = {"river", "night", "dark", "dog"}
SENSE_B_CTX = {"money", "sport", "weight", "tree"}
POLY_SET = {"bank", "bat", "light", "bark"}

TRAIN_IDS = ["alice", "bob", "cara", "dan", "eli", "fay", "gus", "hana"]
UNSEEN_IDS = ["ivo", "jude", "kora", "leo"]


def contextual_types(words: List[str]) -> List[int]:
    """Assigns ANLU-R contextual functional type IDs (including sense-specific polysemy types!)."""
    wset = set(words)
    sense_a = bool(wset & SENSE_A_CTX)
    types = []
    for w in words:
        if w in POLY_SET:
            types.append(TYPE_POLY_SENSE_A if sense_a else TYPE_POLY_SENSE_B)
        elif w in NUM_SET:
            types.append(TYPE_NUMBER)
        elif w in OP_SET:
            types.append(TYPE_OPERATOR)
        elif w in CONCEPT_SET:
            types.append(TYPE_CONCEPT)
        elif w in PROP_SET:
            types.append(TYPE_PROPERTY)
        elif w in ENTITY_SET:
            types.append(TYPE_ENTITY)
        else:
            types.append(TYPE_SPECIAL)
    return types


@dataclass
class ARDataset:
    tokens: np.ndarray       # (N, MAX_SEQ) int64 padded with PAD_ID
    loss_mask: np.ndarray    # (N, MAX_SEQ - 1) float64: 1.0 on answer tokens (after '>'), 0.0 elsewhere
    type_ids: np.ndarray     # (N, MAX_SEQ) int64 ANLU-R contextual type targets (training only!)
    prompts: List[List[int]] # exact prompt token IDs ending at '>' for FREE-RUNNING generation!
    targets: List[List[int]] # exact expected generated token IDs ending at <EOS>!
    meta: List[Dict]         # optional metadata (e.g. latent u for G6 mystery probing)
    name: str


def encode_examples(pairs: List[Tuple[str, str, Dict]], name: str) -> ARDataset:
    N = len(pairs)
    toks = np.full((N, MAX_SEQ), PAD_ID, dtype=np.int64)
    lmask = np.zeros((N, MAX_SEQ - 1), dtype=np.float64)
    tids = np.zeros((N, MAX_SEQ), dtype=np.int64)
    prompts, targets, metas = [], [], []

    for i, (prompt_str, ans_str, m) in enumerate(pairs):
        p_words = ["<BOS>"] + prompt_str.strip().split() + [">"]
        a_words = ans_str.strip().split() + ["<EOS>"]
        full_words = p_words + a_words
        assert len(full_words) <= MAX_SEQ, f"Sequence too long ({len(full_words)}): {full_words}"
        ids = [TOK2ID[w] for w in full_words]
        ct = contextual_types(full_words)
        toks[i, :len(ids)] = ids
        tids[i, :len(ct)] = ct
        # Next-token prediction: position t predicts ids[t+1].
        # Answer tokens start at index len(p_words), so loss applies to positions len(p_words)-1 .. len(ids)-2!
        for pos in range(len(p_words) - 1, len(ids) - 1):
            lmask[i, pos] = 1.0
        prompts.append([TOK2ID[w] for w in p_words])
        targets.append([TOK2ID[w] for w in a_words])
        metas.append(m)

    return ARDataset(toks, lmask, tids, prompts, targets, metas, name)


# =============================================================================
# STAGE 1: ANLU LEXICAL, CONCEPTUAL HIERARCHY, SYNONYMY/ANTONYMY & POLYSEMY
# =============================================================================

def build_stage1_language_concepts() -> Tuple[ARDataset, ARDataset]:
    """
    Train & held-out contextual paraphrase/inference split for Q01, Q03, Q04, Q08.
    """
    train_pairs: List[Tuple[str, str, Dict]] = [
        # 3-level hierarchy (direct & transitive)
        ("dog is a", "mammal", {"cat": "hier"}),
        ("cat is a", "mammal", {"cat": "hier"}),
        ("wolf is a", "mammal", {"cat": "hier"}),
        ("sparrow is a", "bird", {"cat": "hier"}),
        ("eagle is a", "bird", {"cat": "hier"}),
        ("mammal is an", "animal", {"cat": "hier"}),
        ("bird is an", "animal", {"cat": "hier"}),
        ("dog is an", "animal", {"cat": "hier"}),
        ("cat is an", "animal", {"cat": "hier"}),
        ("sparrow is an", "animal", {"cat": "hier"}),
        ("car is a", "vehicle", {"cat": "hier"}),
        ("boat is a", "vehicle", {"cat": "hier"}),
        # Properties & actions
        ("what does dog do ?", "dog barks", {"cat": "prop"}),
        ("what does cat do ?", "cat meows", {"cat": "prop"}),
        ("what does wolf do ?", "wolf howls", {"cat": "prop"}),
        ("what does eagle do ?", "eagle flies", {"cat": "prop"}),
        ("what does sparrow do ?", "sparrow flies", {"cat": "prop"}),
        ("what does car do ?", "car drives", {"cat": "prop"}),
        ("what does boat do ?", "boat floats", {"cat": "prop"}),
        ("is dog alive ?", "yes", {"cat": "prop"}),
        ("is cat alive ?", "yes", {"cat": "prop"}),
        ("is eagle alive ?", "yes", {"cat": "prop"}),
        ("is car alive ?", "no", {"cat": "prop"}),
        ("is boat alive ?", "no", {"cat": "prop"}),
        # Synonymy & Antonymy
        ("opposite of big ?", "small", {"cat": "ant"}),
        ("opposite of small ?", "big", {"cat": "ant"}),
        ("opposite of fast ?", "slow", {"cat": "ant"}),
        ("opposite of slow ?", "fast", {"cat": "ant"}),
        ("opposite of hot ?", "cold", {"cat": "ant"}),
        ("opposite of cold ?", "hot", {"cat": "ant"}),
        ("synonym of big ?", "large", {"cat": "syn"}),
        ("synonym of small ?", "tiny", {"cat": "syn"}),
        ("synonym of fast ?", "quick", {"cat": "syn"}),
        ("synonym of hot ?", "warm", {"cat": "syn"}),
        # TRUE CONTEXTUAL POLYSEMY (4 ambiguous words x 2 opposite senses x 2 surface forms!)
        ("in river context bank means", "shore", {"cat": "poly"}),
        ("in money context bank means", "vault", {"cat": "poly"}),
        ("river bank means", "shore", {"cat": "poly"}),
        ("money bank means", "vault", {"cat": "poly"}),
        ("in night context bat means", "mammal", {"cat": "poly"}),
        ("in sport context bat means", "club", {"cat": "poly"}),
        ("night bat means", "mammal", {"cat": "poly"}),
        ("sport bat means", "club", {"cat": "poly"}),
        ("in dark context light means", "bright", {"cat": "poly"}),
        ("in weight context light means", "small", {"cat": "poly"}),
        ("dark light means", "bright", {"cat": "poly"}),
        ("weight light means", "small", {"cat": "poly"}),
        ("in dog context bark means", "sound", {"cat": "poly"}),
        ("in tree context bark means", "wood", {"cat": "poly"}),
        ("dog bark means", "sound", {"cat": "poly"}),
        ("tree bark means", "wood", {"cat": "poly"}),
        # Paraphrase patterns linking concept+context
        ("what means bank in river context ?", "shore", {"cat": "poly"}),
        ("what means bank in money context ?", "vault", {"cat": "poly"}),
        ("what means bat in night context ?", "mammal", {"cat": "poly"}),
        ("what means bat in sport context ?", "club", {"cat": "poly"}),
        ("what means light in dark context ?", "bright", {"cat": "poly"}),
        ("what means light in weight context ?", "small", {"cat": "poly"}),
        ("what means bark in dog context ?", "sound", {"cat": "poly"}),
        ("what means bark in tree context ?", "wood", {"cat": "poly"}),
    ]

    # Held-out evaluation: unseen transitive/paraphrase + polysemy + core semantic queries
    heldout_pairs: List[Tuple[str, str, Dict]] = [
        # Unseen transitive hierarchy inferences (NEVER directly in train!)
        ("wolf is an", "animal", {"cat": "unseen_trans"}),
        ("eagle is an", "animal", {"cat": "unseen_trans"}),
        ("is wolf alive ?", "yes", {"cat": "unseen_trans"}),
        ("is sparrow alive ?", "yes", {"cat": "unseen_trans"}),
        # Polysemy discrimination & core concept checks (for exact free-running Q03/Q04 eval)
        ("what means bank in river context ?", "shore", {"cat": "poly"}),
        ("what means bank in money context ?", "vault", {"cat": "poly"}),
        ("what means bat in night context ?", "mammal", {"cat": "poly"}),
        ("what means bat in sport context ?", "club", {"cat": "poly"}),
        ("what means light in dark context ?", "bright", {"cat": "poly"}),
        ("what means light in weight context ?", "small", {"cat": "poly"}),
        ("what means bark in dog context ?", "sound", {"cat": "poly"}),
        ("what means bark in tree context ?", "wood", {"cat": "poly"}),
        ("what does dog do ?", "dog barks", {"cat": "prop"}),
        ("what does eagle do ?", "eagle flies", {"cat": "prop"}),
        ("opposite of big ?", "small", {"cat": "ant"}),
        ("synonym of fast ?", "quick", {"cat": "syn"}),
    ]
    return encode_examples(train_pairs, "stage1_lang_train"), encode_examples(heldout_pairs, "stage1_lang_eval")


# =============================================================================
# STAGE 2: NATIVE AUTOREGRESSIVE ARITHMETIC & COMPOSITION (Q02, Q07, Q10)
# =============================================================================

def _heldout_pair(a: int, b: int) -> bool:
    return ((a * 7 + b * 13 + 3) % 5) == 0


def _heldout_triple(a: int, b: int, c: int) -> bool:
    return ((a * 7 + b * 13 + c * 17 + 5) % 5) == 0


def build_stage2_math_comp(seed: int = 602) -> Tuple[ARDataset, ARDataset, ARDataset, ARDataset]:
    """
    Returns `(elem_train, elem_heldout, comp_train, comp_heldout)` so Stage 2 can follow
    proper developmental ordering:
      - Stage 2a: Elementary ops (`add, sub, max, xor` on Z_16) -> autonomous cyclic DFT grokking!
      - Stage 2b: 2-stage compositions (`add/sub/max then add/max`) building on grokked geometry!
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    elem_tr, elem_te = [], []
    # Elementary ops: add, sub, max, xor on Z_16
    for op in ("add", "sub", "max", "xor"):
        for a in range(16):
            for b in range(16):
                if op == "add":
                    ans = (a + b) % 16
                elif op == "sub":
                    ans = (a - b) % 16
                elif op == "max":
                    ans = a if a >= b else b
                else:
                    ans = (a & 1) ^ (b & 1)
                row = (f"{op} {a} {b}", str(ans), {"op": op})
                if _heldout_pair(a, b):
                    elem_te.append(row)
                else:
                    elem_tr.append(row)
    # 2-stage arithmetic compositions: add/sub/max then add/max
    comp_tr, comp_te = [], []
    all_t = [(a, b, c) for a in range(16) for b in range(16) for c in range(16)]
    for op1, op2 in [("add", "add"), ("sub", "add"), ("max", "add"), ("add", "max")]:
        for idx in rng.choice(len(all_t), size=360, replace=False):
            a, b, c = all_t[int(idx)]
            mid = (a + b) % 16 if op1 == "add" else ((a - b) % 16 if op1 == "sub" else max(a, b))
            ans = (mid + c) % 16 if op2 == "add" else max(mid, c)
            row = (f"{op1} {a} {b} then {op2} {c}", str(ans), {"op": f"{op1}_{op2}", "mid": mid})
            if _heldout_triple(a, b, c):
                comp_te.append(row)
            else:
                comp_tr.append(row)
    return (
        encode_examples(elem_tr, "stage2a_elem_train"),
        encode_examples(elem_te, "stage2a_elem_heldout"),
        encode_examples(comp_tr, "stage2b_comp_train"),
        encode_examples(comp_te, "stage2b_comp_heldout"),
    )


# =============================================================================
# STAGE 3: CONVERSATIONAL GROUNDING, BINDING & CONCEPT-GROUNDED GENERATION
#          ON STRICTLY UNSEEN ENTITY IDENTIFIERS (ivo, jude, kora, leo)!
# =============================================================================

def build_stage3_conversational_binding(seed: int = 603) -> Tuple[ARDataset, ARDataset]:
    """
    Trains ONLY on TRAIN_IDS (`alice..hana`), evaluates FREE-RUNNING ONLY on
    STRICTLY UNSEEN_IDS (`ivo, jude, kora, leo`) across:
      1. Conversational memory recall (`remember <id> has <n> . what has <id> ? > <n>`)
      2. Dynamic variable binding + native arithmetic (`let <id1> = <a> , let <id2> = <b> , add <id1> <id2> > <(a+b)%16>`)
      3. Concept-grounded free-running generation (`let <id> is a <kind> . what does <id> do ? > <id> <action>`)
         and transitive conceptual truth (`let <id> is a <kind> . is <id> alive ? > yes/no`)!
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    kinds = [
        ("dog", "barks", "yes"),
        ("cat", "meows", "yes"),
        ("wolf", "howls", "yes"),
        ("eagle", "flies", "yes"),
        ("sparrow", "flies", "yes"),
        ("car", "drives", "no"),
        ("boat", "floats", "no"),
    ]

    def make_for_ids(id_list: List[str], n_mem: int, n_bind: int, n_cg: int) -> List[Tuple[str, str, Dict]]:
        out = []
        # 1. Conversational memory recall with distractor entity!
        for _ in range(n_mem):
            i1, i2 = rng.choice(id_list, size=2, replace=False)
            v1, v2 = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            q_id, q_ans = (i1, v1) if rng.random() < 0.5 else (i2, v2)
            out.append((
                f"remember {i1} has {v1} , {i2} has {v2} . what has {q_id} ?",
                str(q_ans),
                {"cat": "conv_mem", "id1": str(i1), "id2": str(i2)},
            ))
        # 2. Variable binding + native modular arithmetic!
        for _ in range(n_bind):
            i1, i2 = rng.choice(id_list, size=2, replace=False)
            a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            out.append((
                f"let {i1} = {a} , let {i2} = {b} , add {i1} {i2}",
                str((a + b) % 16),
                {"cat": "var_bind_add", "a": a, "b": b},
            ))
        # 3. Concept-grounded multi-token free-running generation!
        for _ in range(n_cg):
            ent = str(rng.choice(id_list))
            kind, action, alive = kinds[int(rng.integers(0, len(kinds)))]
            if rng.random() < 0.65:
                out.append((
                    f"let {ent} is a {kind} . what does {ent} do ?",
                    f"{ent} {action}",
                    {"cat": "concept_gen_action", "ent": ent, "kind": kind},
                ))
            else:
                out.append((
                    f"let {ent} is a {kind} . is {ent} alive ?",
                    alive,
                    {"cat": "concept_gen_alive", "ent": ent, "kind": kind},
                ))
        return out

    tr_pairs = make_for_ids(TRAIN_IDS, n_mem=320, n_bind=480, n_cg=320)
    te_pairs = make_for_ids(UNSEEN_IDS, n_mem=80, n_bind=120, n_cg=100)

    # Strict zero-leakage assertion: NONE of UNSEEN_IDS may appear in Stage 3 training!
    unseen_set = set(UNSEEN_IDS)
    for p, a, _ in tr_pairs:
        words = set(p.split()) | set(a.split())
        assert not (words & unseen_set), f"LEAKAGE DETECTED: {words & unseen_set}"

    return encode_examples(tr_pairs, "stage3_conv_train"), encode_examples(te_pairs, "stage3_conv_unseen_ids")


def build_stage3_fullrank_span_train(seed: int = 6031) -> ARDataset:
    """
    Full-rank key-space span training set for Stage 3 (`urd06_low_rank_key_blindspot` fix!):
    Uses 72 strictly SEEN vocabulary tokens (TRAIN_IDS + Stage 1/2 concepts/properties/numbers,
    ZERO tokens from UNSEEN_IDS `ivo, jude, kora, leo`!) as arbitrary in-context keys so
    `span(train_keys) = R^64` (full rank D=64!), forcing the causal attention matcher `Wq^T Wk`
    and copy channel `Wo Wv` to generalize across ALL of R^64 to strictly unseen identifiers!
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    unseen_set = set(UNSEEN_IDS)
    # 76 seen training key tokens spanning all of R^64 (strictly disjoint from UNSEEN_IDS & special)
    seen_pool = (
        TRAIN_IDS
        + [t for t in TOKENS[51:101] if t not in unseen_set]
        + [t for t in TOKENS[0:16]]
    )
    assert len(seen_pool) >= 64
    assert not (set(seen_pool) & unseen_set)

    kinds = [
        ("dog", "barks", "yes"),
        ("cat", "meows", "yes"),
        ("wolf", "howls", "yes"),
        ("eagle", "flies", "yes"),
        ("sparrow", "flies", "yes"),
        ("car", "drives", "no"),
        ("boat", "floats", "no"),
    ]
    out: List[Tuple[str, str, Dict]] = []
    # 1. Conversational memory recall across full-rank 74-token key pool + TRAIN_IDS
    for i in range(1000):
        pool = TRAIN_IDS if i < 200 else seen_pool
        i1, i2 = rng.choice(pool, size=2, replace=False)
        v1, v2 = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        q_id, q_ans = (i1, v1) if rng.random() < 0.5 else (i2, v2)
        out.append((
            f"remember {i1} has {v1} , {i2} has {v2} . what has {q_id} ?",
            str(q_ans),
            {"cat": "conv_mem"},
        ))
    # 2. Variable binding + native modular arithmetic across full-rank key pool
    for i in range(800):
        pool = TRAIN_IDS if i < 200 else seen_pool
        i1, i2 = rng.choice(pool, size=2, replace=False)
        a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        out.append((
            f"let {i1} = {a} , let {i2} = {b} , add {i1} {i2}",
            str((a + b) % 16),
            {"cat": "var_bind_add", "a": a, "b": b},
        ))
    # 3. Concept-grounded multi-token free-running generation across full-rank entity pool
    for i in range(1000):
        pool = TRAIN_IDS if i < 200 else seen_pool
        ent = str(rng.choice(pool))
        kind, action, alive = kinds[int(rng.integers(0, len(kinds)))]
        if rng.random() < 0.75:
            out.append((
                f"let {ent} is a {kind} . what does {ent} do ?",
                f"{ent} {action}",
                {"cat": "concept_gen_action", "ent": ent, "kind": kind},
            ))
        else:
            out.append((
                f"let {ent} is a {kind} . is {ent} alive ?",
                alive,
                {"cat": "concept_gen_alive", "ent": ent, "kind": kind},
            ))

    for p, a, _ in out:
        words = set(p.split()) | set(a.split())
        assert not (words & unseen_set), f"LEAKAGE DETECTED: {words & unseen_set}"
    return encode_examples(out, "stage3_conv_fullrank_train")


# =============================================================================
# STAGE 4: UNFAMILIAR HIDDEN-LATENT DISCOVERY INSIDE AUTOREGRESSIVE LM (Q12, Q13)
# =============================================================================

def build_stage4_mystery_ar(max_triples: int = 1200, seed: int = 604) -> Tuple[ARDataset, ARDataset]:
    """`mystery a b c > ((a - b)^2 + c) mod 16 <EOS>` — ZERO intermediate supervision!"""
    rng = np.random.Generator(np.random.PCG64(seed))
    all_t = [(a, b, c) for a in range(16) for b in range(16) for c in range(16)]
    tr, te = [], []
    for idx in rng.choice(len(all_t), size=max_triples, replace=False):
        a, b, c = all_t[int(idx)]
        d = (a - b) % 16
        u = (d * d) % 16
        ans = (u + c) % 16
        row = (f"mystery {a} {b} {c}", str(ans), {"a": a, "b": b, "c": c, "latent_u": u})
        if _heldout_triple(a, b, c):
            te.append(row)
        else:
            tr.append(row)
    return encode_examples(tr, "stage4_mystery_train"), encode_examples(te, "stage4_mystery_heldout")
