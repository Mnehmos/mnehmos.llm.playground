"""Compact whole-word + numeric vocabulary, ANLU functional typing, and OOV char-hash fallback."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence, Tuple
import numpy as np

# 12 ANLU contextual functional types (training-time auxiliary objective only; zero inference cost)
TYPE_NAMES: Tuple[str, ...] = (
    "CTRL",   # 0: special tokens & punctuation
    "NUM",    # 1: integer tokens & number words
    "OP",     # 2: arithmetic & comparison operators
    "LOGIC",  # 3: boolean/conditional keywords
    "VAR",    # 4: variables & user-defined function identifiers
    "NOUN",   # 5: concrete/abstract nouns & ontology concepts
    "VERB",   # 6: verbs & copulas
    "ADJ",    # 7: adjectives & properties
    "REL",    # 8: relational/prepositional words
    "QWORD",  # 9: interrogative words
    "FUNC",   # 10: determiners & discourse connectors
    "OTHER",  # 11: fallback / OOV
)
TYPE_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(TYPE_NAMES)}

SPECIAL_TOKENS: List[str] = [
    "<PAD>", "<BOS>", "<EOS>", "<SEP>", "<Q>", "<A>", "<DEF>", "<TURN>", "<UNK>",
    ".", ",", "?", ":",
]

NUMBER_DIGITS: List[str] = [str(i) for i in range(64)]

NUMBER_WORDS: List[str] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty",
]
WORD_TO_INT: Dict[str, int] = {w: i for i, w in enumerate(NUMBER_WORDS)}
INT_TO_WORD: Dict[int, str] = {i: w for i, w in enumerate(NUMBER_WORDS)}
for _i in range(64):
    WORD_TO_INT[str(_i)] = _i

OPERATORS: List[str] = [
    "plus", "minus", "times", "mod", "greater", "less", "equal", "twice", "sum", "compute",
]

LOGIC_WORDS: List[str] = [
    "and", "nand", "not", "if", "then", "else", "true", "false", "yes", "no",
]

VAR_FUNC_TOKENS: List[str] = [
    "x", "y", "z", "dax", "wug", "blick", "zorp", "fep", "kiv",
]

# Ontology, geometry, taxonomy, definitions, and same-POS polysemy nouns
NOUN_TOKENS: List[str] = [
    # Geometry & math concepts
    "square", "rectangle", "polygon", "shape", "triangle", "circle", "sides", "angles", "number",
    "equation", "value", "kind", "part", "place", "tool", "edge", "stick",
    "band", "plate", "sound", "bell", "ball", "soil", "weight", "money", "river", "water",
    "night", "wood", "metal", "liquid", "solid", "color", "copper", "iron",
    # Living taxonomy
    "dog", "cat", "mammal", "animal", "bird", "fish", "eagle", "salmon", "oak", "pine",
    "tree", "plant", "fur", "wings", "fins", "bark",
    # Same-POS polysemous headwords (all nouns in both senses -> eliminates A9.3 cross-POS confound)
    "bank", "bat", "ring", "root", "scale",
]

VERB_TOKENS: List[str] = [
    "is", "are", "has", "have", "does", "do", "means", "define", "let", "be",
    "remember", "change", "holding", "hitting", "measuring", "solving", "flying",
    "begin", "start", "end", "stop", "tell",
]

ADJ_TOKENS: List[str] = [
    "right", "round", "flat", "clear", "living", "red", "blue", "big", "large",
    "small", "tiny", "fast", "quick", "slow", "hot", "warm", "cold", "cool",
    "happy", "glad", "sad", "tall", "high", "short", "low", "opposite", "same",
    "itself", "under",
]

REL_TOKENS: List[str] = [
    "of", "with", "than", "to", "in", "on", "near", "from", "as", "because",
]

QWORD_TOKENS: List[str] = [
    "what", "who", "which", "why",
]

FUNC_TOKENS: List[str] = [
    "a", "an", "the", "it", "my", "me", "now", "all",
]

# Reserve a few extra spare slots to hit exactly V = 256
_RAW_VOCAB: List[str] = (
    SPECIAL_TOKENS
    + NUMBER_DIGITS
    + NUMBER_WORDS
    + OPERATORS
    + LOGIC_WORDS
    + VAR_FUNC_TOKENS
    + NOUN_TOKENS
    + VERB_TOKENS
    + ADJ_TOKENS
    + REL_TOKENS
    + QWORD_TOKENS
    + FUNC_TOKENS
)

# Deduplicate while preserving deterministic order
_SEEN: set[str] = set()
BASE_VOCAB: List[str] = []
for _tok in _RAW_VOCAB:
    if _tok not in _SEEN:
        _SEEN.add(_tok)
        BASE_VOCAB.append(_tok)

while len(BASE_VOCAB) < 256:
    BASE_VOCAB.append(f"<SPARE_{len(BASE_VOCAB)}>")

assert len(BASE_VOCAB) == 256, f"Expected 256 tokens, got {len(BASE_VOCAB)}"


class UnifiedVocab:
    """Whole-word vocabulary with ANLU type mapping, OOV char-hash fallback, and expansion."""

    def __init__(self, tokens: Sequence[str] | None = None, d_model: int = 64):
        self.tokens: List[str] = list(BASE_VOCAB if tokens is None else tokens)
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.d_model = d_model

        self.pad_id = self.tok2id["<PAD>"]
        self.bos_id = self.tok2id["<BOS>"]
        self.eos_id = self.tok2id["<EOS>"]
        self.sep_id = self.tok2id["<SEP>"]
        self.q_id = self.tok2id["<Q>"]
        self.a_id = self.tok2id["<A>"]
        self.def_id = self.tok2id["<DEF>"]
        self.turn_id = self.tok2id["<TURN>"]
        self.unk_id = self.tok2id["<UNK>"]

        self._type_lookup: Dict[str, int] = {}
        for t in SPECIAL_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["CTRL"]
        for t in NUMBER_DIGITS + NUMBER_WORDS:
            self._type_lookup[t] = TYPE_TO_ID["NUM"]
        for t in OPERATORS:
            self._type_lookup[t] = TYPE_TO_ID["OP"]
        for t in LOGIC_WORDS:
            self._type_lookup[t] = TYPE_TO_ID["LOGIC"]
        for t in VAR_FUNC_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["VAR"]
        for t in NOUN_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["NOUN"]
        for t in VERB_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["VERB"]
        for t in ADJ_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["ADJ"]
        for t in REL_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["REL"]
        for t in QWORD_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["QWORD"]
        for t in FUNC_TOKENS:
            self._type_lookup[t] = TYPE_TO_ID["FUNC"]

    @property
    def size(self) -> int:
        return len(self.tokens)

    def tokenize(self, text: str) -> List[str]:
        out: List[str] = []
        for raw in text.strip().split():
            if raw in self.tok2id:
                out.append(raw)
                continue
            low = raw.lower()
            if low in self.tok2id:
                out.append(low)
                continue
            # Split trailing punctuation cleanly
            while len(low) > 1 and low[-1] in ".?,:":
                punct = low[-1]
                low = low[:-1]
                if low in self.tok2id:
                    out.append(low)
                    out.append(punct)
                    low = ""
                    break
            if low:
                out.append(low)
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> Tuple[List[int], List[str]]:
        toks = self.tokenize(text)
        if add_bos:
            toks = ["<BOS>"] + toks
        if add_eos:
            toks = toks + ["<EOS>"]
        ids = [self.tok2id.get(t, self.unk_id) for t in toks]
        return ids, toks

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        specials = {"<PAD>", "<BOS>", "<EOS>"}
        toks = []
        for idx in ids:
            t = self.tokens[int(idx)] if 0 <= int(idx) < len(self.tokens) else "<UNK>"
            if skip_special and t in specials:
                continue
            toks.append(t)
        return " ".join(toks)

    def token_type_id(self, tok: str, prev_tok: str | None = None) -> int:
        """Return ANLU contextual functional type ID (training-time auxiliary label only)."""
        if tok == "equal" and prev_tok in ("four", "three"):
            return TYPE_TO_ID["ADJ"]
        if tok == "square" and prev_tok in ("math", "number"):
            return TYPE_TO_ID["OP"]
        return self._type_lookup.get(tok, TYPE_TO_ID["OTHER"])

    def encode_types(self, toks: Sequence[str]) -> List[int]:
        res: List[int] = []
        prev: str | None = None
        for t in toks:
            res.append(self.token_type_id(t, prev))
            prev = t
        return res

    def char_hash_embed(self, word: str) -> np.ndarray:
        """Deterministic frozen orthogonal char-position hash vector in R^{d_model} for OOV words."""
        vec = np.zeros(self.d_model, dtype=np.float64)
        padded = f"^{word.lower()}$"
        grams = [padded[i:i + n] for n in (1, 2, 3) for i in range(len(padded) - n + 1)]
        for pos, g in enumerate(grams):
            digest = hashlib.sha256(f"{pos}:{g}".encode("utf-8")).digest()
            # Project deterministically into two coordinates with signed unit increments
            for k in range(4):
                idx = int.from_bytes(digest[k * 4:k * 4 + 2], "little") % self.d_model
                sign = 1.0 if (digest[k * 4 + 2] & 1) else -1.0
                vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            vec = vec / norm
        return vec * 0.25

    def add_token(self, word: str) -> int:
        """Append a new vocabulary entry (used with function-preserving row expansion)."""
        w = word.lower()
        if w in self.tok2id:
            return self.tok2id[w]
        idx = len(self.tokens)
        self.tokens.append(w)
        self.tok2id[w] = idx
        self._type_lookup.setdefault(w, TYPE_TO_ID["VAR"])
        return idx

    def to_dict(self) -> dict:
        return {"tokens": list(self.tokens), "d_model": self.d_model}

    @classmethod
    def from_dict(cls, data: dict) -> "UnifiedVocab":
        return cls(tokens=data["tokens"], d_model=int(data["d_model"]))
