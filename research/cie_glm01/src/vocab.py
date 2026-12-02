"""Tokenizer and open-vocabulary character-grounded token representation for CIE-GLM01.

Numbers are tokenized digit-by-digit (with 'neg' for negative integers) so arbitrary
unseen multi-digit integers are processed and generated natively from the 10 digits.
Unseen identifiers (names, objects, colors, predicates) receive embeddings strictly from
a neural character-positional encoder inside the model, enabling zero-shot binding and
tied-embedding output generation without host copy heuristics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<sep>"]

STRUCTURAL_WORDS = [
    "user:", "assistant:",
    "i", "my", "me", "you", "your", "am", "are", "is", "was",
    "own", "owns", "owner", "have", "has", "prefer", "prefers", "like", "likes",
    "favorite", "drink", "item", "pet", "color", "object", "name",
    "actually", "now", "updated", "changed", "instead", "no", "longer",
    "what", "who", "which", "does", "do",
    "a", "an", "the", "of", "to", "in", "for", "with", "on", "by", "at",
    "and", "or", "but", "then", "also", "still", "not", "only",
    "she", "he", "they", "her", "his", "hers", "their", "it", "same",
    "gave", "switched", "told", "said", "about",
    "gives", "equals", "produces", "return", "returns", "maps", "yields", "when", "given",
    "result", "applying", "apply", "twice", "times", "starting", "from",
    "let", "be", "if", "even", "odd", "use", "otherwise", "else",
    "explain", "rule", "multiplies", "multiply", "adds", "add", "subtracts", "subtract",
    "squares", "plus", "minus", "neg", "x", "k",
    "known", "inferable", "ambiguous", "unsupported", "insufficient", "evidence",
    "that", "relationship", "cannot", "determine", "uniquely", "contradicts",
    ",", ".", "?", "'s", "=", "(", ")", ":",
]

DIGITS = [str(d) for d in range(10)]

# Training-split content words (held-out sealed identifiers are NEVER in training splits)
TRAIN_NAMES = ["mira", "liam", "nora", "omar", "tara", "ezra", "yuna", "theo"]
TRAIN_OBJECTS = ["bicycle", "coat", "mug", "bag", "notebook", "umbrella", "watch", "helmet"]
TRAIN_COLORS = ["blue", "red", "green", "yellow", "black", "white", "orange", "purple"]
TRAIN_PREFS = ["tea", "coffee", "jazz", "chess", "hiking", "cycling", "painting", "reading"]
TRAIN_PREDS = ["dax", "fep", "blick", "tupa", "miv", "norg", "seln", "vash"]

# Held-out identifiers strictly reserved for val_select and sealed_qual
VAL_NAMES = ["iris", "cole", "maya"]
VAL_OBJECTS = ["scarf", "lamp", "bottle"]
VAL_COLORS = ["silver", "coral", "olive"]
VAL_PREFS = ["rowing", "baking", "pottery"]
VAL_PREDS = ["plim", "rosk", "vlen"]

SEALED_NAMES = ["kael", "sora", "vex", "orin", "lyra", "daxen"]
SEALED_OBJECTS = ["lantern", "compass", "satchel", "cloak", "kettle", "locket"]
SEALED_COLORS = ["amber", "teal", "indigo", "crimson", "ochre", "jade"]
SEALED_PREFS = ["archery", "sailing", "origami", "fencing", "calligraphy", "stargazing"]
SEALED_PREDS = ["zorp", "blix", "kren", "tov", "quib", "wug"]

CHAR_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789:?,.'=()<>"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHAR_ALPHABET)}  # 0 = pad
MAX_CHAR_LEN = 12


def tokenize_text(text: str) -> List[str]:
    """Deterministic tokenizer: splits punctuation, preserves contractions ('s), splits digits."""
    text = text.strip().lower()
    raw = re.findall(r"user:|assistant:|'s|-?\d+|[a-z]+|[.,?()=:]", text)
    tokens: List[str] = []
    for tok in raw:
        if re.fullmatch(r"-?\d+", tok):
            if tok.startswith("-"):
                tokens.append("neg")
                tok = tok[1:]
            for ch in tok:
                tokens.append(ch)
        else:
            tokens.append(tok)
    return tokens


def detokenize(tokens: Sequence[str]) -> str:
    """Reconstruct readable string from token sequence, joining consecutive digits."""
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in SPECIAL_TOKENS:
            i += 1
            continue
        if tok == "neg" and i + 1 < len(tokens) and tokens[i + 1] in DIGITS:
            num = "-"
            i += 1
            while i < len(tokens) and tokens[i] in DIGITS:
                num += tokens[i]
                i += 1
            out.append(num)
            continue
        if tok in DIGITS:
            num = ""
            while i < len(tokens) and tokens[i] in DIGITS:
                num += tokens[i]
                i += 1
            out.append(num)
            continue
        if tok in {".", ",", "?", "'s", ")"} and out:
            out[-1] = out[-1] + tok
        elif tok == "(" and i + 1 < len(tokens):
            out.append(tok)
        else:
            if out and out[-1] == "(":
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
        i += 1
    return " ".join(out)


def encode_chars(token: str, max_len: int = MAX_CHAR_LEN) -> List[int]:
    """Encode a token string into fixed-length character IDs for neural CharTokenEmbedding."""
    ids = [CHAR_TO_ID.get(c, 0) for c in token.lower()[:max_len]]
    while len(ids) < max_len:
        ids.append(0)
    return ids


@dataclass
class Vocabulary:
    """Vocabulary separating structural tokens (learned table + char) and open identifiers."""

    tokens: List[str]
    tok2id: Dict[str, int]
    structural_end: int  # indices < structural_end are special + structural + digits

    @classmethod
    def build_default(cls) -> "Vocabulary":
        base: List[str] = []
        seen = set()
        for group in (
            SPECIAL_TOKENS,
            STRUCTURAL_WORDS,
            DIGITS,
        ):
            for t in group:
                if t not in seen:
                    seen.add(t)
                    base.append(t)
        structural_end = len(base)
        for group in (
            TRAIN_NAMES, TRAIN_OBJECTS, TRAIN_COLORS, TRAIN_PREFS, TRAIN_PREDS,
            VAL_NAMES, VAL_OBJECTS, VAL_COLORS, VAL_PREFS, VAL_PREDS,
            SEALED_NAMES, SEALED_OBJECTS, SEALED_COLORS, SEALED_PREFS, SEALED_PREDS,
        ):
            for t in group:
                if t not in seen:
                    seen.add(t)
                    base.append(t)
        tok2id = {t: i for i, t in enumerate(base)}
        return cls(tokens=base, tok2id=tok2id, structural_end=structural_end)

    @property
    def pad_id(self) -> int:
        return self.tok2id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.tok2id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.tok2id["<eos>"]

    @property
    def size(self) -> int:
        return len(self.tokens)

    def ensure_token(self, tok: str) -> int:
        if tok not in self.tok2id:
            self.tok2id[tok] = len(self.tokens)
            self.tokens.append(tok)
        return self.tok2id[tok]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        toks = tokenize_text(text)
        ids = [self.ensure_token(t) for t in toks]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        toks: List[str] = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx == self.pad_id or idx == self.bos_id:
                continue
            if 0 <= idx < len(self.tokens):
                toks.append(self.tokens[idx])
        return detokenize(toks)

    def char_matrix(self) -> List[List[int]]:
        """Return [V, MAX_CHAR_LEN] character IDs for every token in the vocabulary."""
        return [encode_chars(t) for t in self.tokens]

    def is_digit_id(self, idx: int) -> bool:
        return 0 <= idx < len(self.tokens) and self.tokens[idx] in DIGITS

    def is_identifier_id(self, idx: int) -> bool:
        return idx >= self.structural_end
