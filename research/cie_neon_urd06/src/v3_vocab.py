"""
CIE-URD-06 Checkpoint 3 — Expanded V=256 Vocabulary (100% Backward-Compatible with V=128 chk08)
===============================================================================================
Preserves indices 0..127 bit-for-bit identically to `NEON-AR v2` (`chk08_v2_preserved`)
and appends 128 new real tokens (indices 128..255):
  - 128..151: 24 STRICTLY WITHHELD NEW UNSEEN IDENTIFIERS (`aria .. zara`) — 6x larger unseen population!
  - 152..175: 24 new TRAINING entity identifiers (`ben .. zoe`) for richer entity diversity
  - 176..215: 40 new ANLU ontology branches (`reptile, insect, tool, fruit`, species, properties, habitats)
  - 216..243: 28 new grounded multi-turn dialogue, explanation & math-operator tokens (`user, bot, where, lives, why, because, double, sq, ...`)
  - 244..255: 12 reserved slots for future URD-06 checkpoints
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from ar_curriculum import (
    ARDataset,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    TOKENS,
    TRAIN_IDS,
    TYPE_CONCEPT,
    TYPE_ENTITY,
    TYPE_NUMBER,
    TYPE_OPERATOR,
    TYPE_PROPERTY,
    TYPE_SPECIAL,
    UNSEEN_IDS,
)
from v2_curriculum import EXTRA_UNSEEN_IDS, ID2TOK_V2, V2_SLOT_MAP, contextual_types_v2

V3_VOCAB_SIZE = 256
V3_MAX_SEQ = 44

# Indices 0..127 inherited identically from V2
V3_BASE_128: List[str] = [ID2TOK_V2[i] for i in range(128)]

# 128..151: 24 STRICTLY WITHHELD UNSEEN IDENTIFIERS (NEVER in any training split!)
V3_UNSEEN_24: List[str] = [
    "aria", "brin", "cyra", "dave", "elen", "finn", "gael", "hope",
    "iris", "jake", "kyle", "luna", "milo", "nora", "orin", "paul",
    "quinn", "rosa", "seth", "tess", "uma", "vera", "wade", "zara",
]

# 152..175: 24 new training entity identifiers
V3_TRAIN_IDS_24: List[str] = [
    "ben", "cloe", "drew", "emma", "fran", "greg", "hugo", "inez",
    "joel", "kate", "liam", "maya", "noah", "olga", "pete", "ruth",
    "sam", "tina", "uri", "vick", "will", "xena", "yuri", "zoe",
]

# 176..215: 40 new ANLU concepts, habitats & properties
V3_NEW_ANLU: List[str] = [
    # Mammals / birds / fish wave 1-2
    "lion", "tiger", "roars", "falcon", "hawk", "dives", "tuna", "trout",
    "bear", "deer", "runs", "owl", "crow", "hoots", "whale", "dolphin",
    # Reptiles / insects / tools / fruits wave 4
    "reptile", "cobra", "gecko", "turtle", "crawls", "hisses",
    "insect", "bee", "ant", "buzzes", "tool", "hammer", "saw", "hits", "cuts",
    "fruit", "apple", "pear", "sweet", "ocean", "forest", "sky", "desert", "land",
]

# 216..243: 28 dialogue, reasoning & composite operator tokens
V3_DIALOGUE_OPS: List[str] = [
    "user", "bot", "who", "where", "lives", "live", "why", "because",
    "tell", "me", "about", "first", "second", "third", "both", "also",
    "double", "sq", "step", "answer", "result", "equals", "name", "type",
    "can", "swim", "fly", "walk",
]

# 244..255: 12 reserved slots
V3_RESERVED_12: List[str] = [f"<V3R{i}>" for i in range(12)]

V3_TOKENS: List[str] = V3_BASE_128 + V3_UNSEEN_24 + V3_TRAIN_IDS_24 + V3_NEW_ANLU + V3_DIALOGUE_OPS + V3_RESERVED_12
assert len(V3_TOKENS) == 256
assert len(set(V3_TOKENS)) == 256, "Duplicate token in V3_TOKENS!"

TOK2ID_V3: Dict[str, int] = {w: i for i, w in enumerate(V3_TOKENS)}
ID2TOK_V3: Dict[int, str] = {i: w for i, w in enumerate(V3_TOKENS)}

ALL_UNSEEN_32: List[str] = list(UNSEEN_IDS) + list(EXTRA_UNSEEN_IDS) + list(V3_UNSEEN_24)
ALL_TRAIN_IDS_32: List[str] = list(TRAIN_IDS) + list(V3_TRAIN_IDS_24)

V3_NEW_CONCEPTS = {
    "lion", "tiger", "falcon", "hawk", "tuna", "trout", "bear", "deer",
    "owl", "crow", "whale", "dolphin", "reptile", "cobra", "gecko", "turtle",
    "insect", "bee", "ant", "tool", "hammer", "saw", "fruit", "apple", "pear",
    "ocean", "forest", "sky", "desert", "land",
}
V3_NEW_PROPS = {"roars", "dives", "runs", "hoots", "crawls", "hisses", "buzzes", "hits", "cuts", "sweet", "swim", "fly", "walk"}
V3_NEW_OPS = {"double", "sq", "lives", "live", "where", "who", "why", "because"}


def contextual_types_v3(words: List[str]) -> List[int]:
    base = contextual_types_v2([w if w in ID2TOK_V2.values() else "<PAD>" for w in words])
    out = []
    unseen_s = set(ALL_UNSEEN_32)
    train_s = set(ALL_TRAIN_IDS_32)
    for w, t in zip(words, base):
        if w in unseen_s or w in train_s:
            out.append(TYPE_ENTITY)
        elif w in V3_NEW_CONCEPTS:
            out.append(TYPE_CONCEPT)
        elif w in V3_NEW_PROPS:
            out.append(TYPE_PROPERTY)
        elif w in V3_NEW_OPS:
            out.append(TYPE_OPERATOR)
        else:
            out.append(t)
    return out


def decode_v3(ids: List[int]) -> str:
    return " ".join(ID2TOK_V3[i] for i in ids if i != PAD_ID)


def encode_v3_ds(pairs: List[Tuple[str, str, Dict]], name: str) -> ARDataset:
    N = len(pairs)
    toks = np.full((N, V3_MAX_SEQ), PAD_ID, dtype=np.int64)
    lmask = np.zeros((N, V3_MAX_SEQ - 1), dtype=np.float64)
    tids = np.zeros((N, V3_MAX_SEQ), dtype=np.int64)
    prompts, targets, metas = [], [], []
    for i, (p_str, a_str, m) in enumerate(pairs):
        pw = ["<BOS>"] + p_str.strip().split() + [">"]
        aw = a_str.strip().split() + ["<EOS>"]
        fw = pw + aw
        assert len(fw) <= V3_MAX_SEQ, f"Too long ({len(fw)}): {fw}"
        ids = [TOK2ID_V3[w] for w in fw]
        ct = contextual_types_v3(fw)
        toks[i, :len(ids)] = ids
        tids[i, :len(ct)] = ct
        for pos in range(len(pw) - 1, len(ids) - 1):
            lmask[i, pos] = 1.0
        prompts.append([TOK2ID_V3[w] for w in pw])
        targets.append([TOK2ID_V3[w] for w in aw])
        metas.append(m)
    return ARDataset(toks, lmask, tids, prompts, targets, metas, name)
