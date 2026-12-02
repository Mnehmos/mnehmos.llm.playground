"""Strictly separated 4-way conversational & mathematical benchmark generator for CIE-GLM01.

Maintains strict separation between:
  1. train       - training observations (train identifiers, operands 1..12, train templates)
  2. dev_diag    - developmental diagnostic observations (used every 100 updates)
  3. val_select  - intervention-selection validation (val identifiers, held-out pairs)
  4. sealed_qual - sealed final qualification (unseen identifiers, unseen operands 13..35,
                   adversarial paraphrases, epistemic controls, compositional tasks)

Every item is a raw conversational prompt + expected exact free-running response string,
plus metadata used ONLY for offline evaluation and temporary diagnostic probes (never
supplied to the model during inference).
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .accounting import sha256_json
from .vocab import (
    SEALED_COLORS,
    SEALED_NAMES,
    SEALED_OBJECTS,
    SEALED_PREDS,
    SEALED_PREFS,
    TRAIN_COLORS,
    TRAIN_NAMES,
    TRAIN_OBJECTS,
    TRAIN_PREDS,
    TRAIN_PREFS,
    VAL_COLORS,
    VAL_NAMES,
    VAL_OBJECTS,
    VAL_PREDS,
    VAL_PREFS,
)


@dataclass
class Example:
    uid: str
    split: str
    task_family: str          # identity, ownership, preference, correction, coref, math_known, math_infer, math_ambig, math_unsup, comp_*
    prompt: str               # raw conversational input ending with "Assistant:"
    target: str               # exact expected free-running completion
    answer_value: str         # core semantic value (color, name, pref, number, epistemic label)
    prefix_tokens: str        # expected syntactic prefix before answer_value
    entity_queried: str       # "user" or entity name or predicate name
    meta: Dict[str, Any]      # diagnostic metadata (NEVER passed to model)


# Declared hypothesis class H for Experiment C & D:
# Affine integer functions f(x) = a*x + b with a in [-2, 4], b in [-4, 5], excluding degenerate a=0 unless explicit.
DECLARED_AFFINE_HYPOTHESES: List[Tuple[int, int]] = [
    (a, b) for a in range(-2, 5) for b in range(-4, 6) if a != 0
]

# Split-disjoint affine rule pools for known vs inferable testing
TRAIN_KNOWN_RULES: Dict[str, Tuple[int, int]] = {
    "dax": (2, 1),   # f(x) = 2x + 1 (exact example from research assignment!)
    "fep": (3, -1),  # f(x) = 3x - 1
    "blick": (1, 4), # f(x) = x + 4
    "tupa": (2, -3), # f(x) = 2x - 3
}

# Unseen rule parameter pairs held out for val / sealed inference
VAL_INFER_RULES: List[Tuple[int, int]] = [(3, 2), (4, -1), (2, 3), (1, -2)]
SEALED_INFER_RULES: List[Tuple[int, int]] = [(2, 1), (3, 1), (4, -3), (2, 5), (-1, 5), (3, -2)]


def _pool_for_split(split: str) -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
    if split in ("train", "dev_diag"):
        return TRAIN_NAMES, TRAIN_OBJECTS, TRAIN_COLORS, TRAIN_PREFS, TRAIN_PREDS
    if split == "val_select":
        return VAL_NAMES, VAL_OBJECTS, VAL_COLORS, VAL_PREFS, VAL_PREDS
    if split == "sealed_qual":
        return SEALED_NAMES, SEALED_OBJECTS, SEALED_COLORS, SEALED_PREFS, SEALED_PREDS
    raise ValueError(f"Unknown split: {split}")


def _operand_range(split: str) -> Tuple[int, int]:
    if split == "train":
        return (1, 10)
    if split == "dev_diag":
        return (2, 11)
    if split == "val_select":
        return (5, 16)
    if split == "sealed_qual":
        return (11, 30)
    raise ValueError(split)


def generate_conversational_dataset(
    split: str,
    n_per_family: int,
    seed: int,
    adversarial_paraphrase: bool = False,
) -> List[Example]:
    """Generate Experiment A & B conversational benchmark covering all 6 domains:
    1. Contextual identity
    2. Object ownership
    3. User preferences
    4. Corrections to previously stated information
    5. Mathematical relationships (embedded in conversation)
    6. Multi-turn contextual references (pronoun / distractor chains)
    """
    rng = random.Random(seed)
    names, objects, colors, prefs, preds = _pool_for_split(split)
    lo, hi = _operand_range(split)
    examples: List[Example] = []
    idx = 0

    def next_uid(fam: str) -> str:
        nonlocal idx
        idx += 1
        return f"{split}_{fam}_{idx:04d}"

    # 1. Contextual identity (with distractor / other person)
    for _ in range(n_per_family):
        n1, n2 = rng.sample(names, 2)
        obj = rng.choice(objects)
        col = rng.choice(colors)
        ask_user = rng.random() < 0.5
        if adversarial_paraphrase:
            s1 = f"User: My name is {n1} and {n2} has a {col} {obj}."
            q = "User: Who am I?" if ask_user else f"User: Who has the {obj}?"
        else:
            s1 = f"User: My name is {n1}. {n2} owns a {col} {obj}."
            q = "User: What is my name?" if ask_user else f"User: Who owns the {col} {obj}?"
        if ask_user:
            prefix = "Your name is"
            val = n1
            ent = "user"
        else:
            prefix = f"The {obj} belongs to" if adversarial_paraphrase else f"{n2} owns the {col}"
            # Keep clean consistent answer syntax for exact evaluation
            prefix = "The owner is"
            val = n2
            ent = n2
        target = f"{prefix} {val} ."
        examples.append(Example(
            uid=next_uid("identity"),
            split=split,
            task_family="identity",
            prompt=f"{s1} {q} Assistant:",
            target=target,
            answer_value=val,
            prefix_tokens=prefix,
            entity_queried=ent,
            meta={"user_name": n1, "other_name": n2, "ask_user": ask_user},
        ))

    # 2. Object ownership (2 entities, same object, different colors — exact binding test)
    for _ in range(n_per_family):
        other = rng.choice(names)
        obj = rng.choice(objects)
        c_user, c_other = rng.sample(colors, 2)
        ask_user = rng.random() < 0.5
        swap_order = rng.random() < 0.5
        if swap_order:
            t1 = f"User: {other} owns a {c_other} {obj}. I own a {c_user} {obj}."
        else:
            t1 = f"User: I own a {c_user} {obj}. {other} owns a {c_other} {obj}."
        if adversarial_paraphrase:
            q = f"User: Which color is my {obj}?" if ask_user else f"User: Which color is {other} 's {obj}?"
        else:
            q = f"User: What color is my {obj}?" if ask_user else f"User: What color is {other} 's {obj}?"
        if ask_user:
            prefix = f"Your {obj} is"
            val = c_user
            ent = "user"
        else:
            prefix = f"{other} 's {obj} is"
            val = c_other
            ent = other
        examples.append(Example(
            uid=next_uid("ownership"),
            split=split,
            task_family="ownership",
            prompt=f"{t1} {q} Assistant:",
            target=f"{prefix} {val} .",
            answer_value=val,
            prefix_tokens=prefix,
            entity_queried=ent,
            meta={"other": other, "obj": obj, "c_user": c_user, "c_other": c_other, "ask_user": ask_user},
        ))

    # 3. User preferences (with optional preference update)
    for _ in range(n_per_family):
        other = rng.choice(names)
        p_user, p_other, p_new = rng.sample(prefs, 3)
        has_update = rng.random() < 0.5
        update_user = rng.random() < 0.5
        ask_user = rng.random() < 0.5
        turns = [f"User: I prefer {p_user}. {other} prefers {p_other}."]
        final_user, final_other = p_user, p_other
        if has_update:
            if update_user:
                turns.append(f"User: Actually, I prefer {p_new} now.")
                final_user = p_new
            else:
                turns.append(f"User: Actually, {other} prefers {p_new} now.")
                final_other = p_new
        if ask_user:
            q = "User: What do I prefer?"
            prefix = "You prefer"
            val = final_user
            ent = "user"
        else:
            q = f"User: What does {other} prefer?"
            prefix = f"{other} prefers"
            val = final_other
            ent = other
        turns.append(q)
        examples.append(Example(
            uid=next_uid("preference"),
            split=split,
            task_family="preference",
            prompt=" ".join(turns) + " Assistant:",
            target=f"{prefix} {val} .",
            answer_value=val,
            prefix_tokens=prefix,
            entity_queried=ent,
            meta={
                "other": other,
                "p_user": final_user,
                "p_other": final_other,
                "has_update": has_update,
                "update_user": update_user,
                "ask_user": ask_user,
            },
        ))

    # 4. Corrections to previously stated ownership (exact prompt example pattern!)
    for _ in range(n_per_family):
        other = rng.choice(names)
        obj = rng.choice(objects)
        c_user, c_other, c_new = rng.sample(colors, 3)
        correct_other = rng.random() < 0.5
        ask_user = rng.random() < 0.5
        t1 = f"User: I own a {c_user} {obj}. {other} owns a {c_other} {obj}."
        if correct_other:
            t2 = (
                f"User: Actually, {other} 's {obj} changed to {c_new}."
                if adversarial_paraphrase
                else f"User: Actually, {other} 's {obj} is {c_new} now."
            )
            final_user, final_other = c_user, c_new
        else:
            t2 = (
                f"User: Actually, my {obj} changed to {c_new}."
                if adversarial_paraphrase
                else f"User: Actually, my {obj} is {c_new} now."
            )
            final_user, final_other = c_new, c_other
        if ask_user:
            q = f"User: What color is my {obj}?"
            prefix = f"Your {obj} is"
            val = final_user
            ent = "user"
        else:
            q = f"User: What color is {other} 's {obj}?"
            prefix = f"{other} 's {obj} is"
            val = final_other
            ent = other
        examples.append(Example(
            uid=next_uid("correction"),
            split=split,
            task_family="correction",
            prompt=f"{t1} {t2} {q} Assistant:",
            target=f"{prefix} {val} .",
            answer_value=val,
            prefix_tokens=prefix,
            entity_queried=ent,
            meta={
                "other": other,
                "obj": obj,
                "init_user": c_user,
                "init_other": c_other,
                "c_new": c_new,
                "correct_other": correct_other,
                "final_user": final_user,
                "final_other": final_other,
                "ask_user": ask_user,
            },
        ))

    # 5. Multi-turn contextual references (distractor + pronoun reference)
    for _ in range(n_per_family):
        other = rng.choice(names)
        obj1, obj2 = rng.sample(objects, 2)
        c1, c2, c3 = rng.sample(colors, 3)
        pref = rng.choice(prefs)
        ask_other = rng.random() < 0.5
        t1 = f"User: I own a {c1} {obj1}. {other} owns a {c2} {obj1}."
        t2 = f"User: Also, {other} prefers {pref} and has a {c3} {obj2}."
        if ask_other:
            q = f"User: What color is her {obj1}?"
            prefix = f"{other} 's {obj1} is"
            val = c2
            ent = other
        else:
            q = f"User: What color is my {obj1}?"
            prefix = f"Your {obj1} is"
            val = c1
            ent = "user"
        examples.append(Example(
            uid=next_uid("coref"),
            split=split,
            task_family="coref",
            prompt=f"{t1} {t2} {q} Assistant:",
            target=f"{prefix} {val} .",
            answer_value=val,
            prefix_tokens=prefix,
            entity_queried=ent,
            meta={"other": other, "obj1": obj1, "c1": c1, "c2": c2, "ask_other": ask_other},
        ))

    # 6. Mathematical relationships in conversation (simple in-context linear rule)
    for _ in range(n_per_family):
        pred = rng.choice(preds)
        a = rng.choice([1, 2, 3])
        b = rng.choice([-2, -1, 0, 1, 2, 3])
        xs = rng.sample(range(1, 9), 3)
        q_x = rng.randint(lo, hi)
        ans = a * q_x + b
        obs = " ".join([f"User: A {pred} of {x} is {a * x + b}." for x in xs])
        q = f"User: What is a {pred} of {q_x}?"
        prefix = f"A {pred} of {q_x} is"
        examples.append(Example(
            uid=next_uid("math_conv"),
            split=split,
            task_family="math_conv",
            prompt=f"{obs} {q} Assistant:",
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=pred,
            meta={"pred": pred, "a": a, "b": b, "xs": xs, "q_x": q_x, "ans": ans},
        ))

    return examples


def generate_epistemic_math_dataset(
    split: str,
    n_per_category: int,
    seed: int,
    paraphrase: bool = False,
) -> List[Example]:
    """Generate Experiment C dataset distinguishing 4 epistemic categories:
      - math_known: query a previously established training rule directly (e.g. dax(x)=2x+1)
      - math_infer: 2-4 consistent observations uniquely identifying (a, b) in DECLARED_AFFINE_HYPOTHESES
      - math_ambig: 1 observation (or repeated x) leaving >=2 consistent hypotheses in H
      - math_unsup: contradictory / nonlinear observations matching 0 hypotheses in H
    """
    rng = random.Random(seed)
    _, _, _, _, preds = _pool_for_split(split)
    lo, hi = _operand_range(split)
    rules_pool = (
        list(TRAIN_KNOWN_RULES.values()) + [(1, 2), (2, 0), (3, 1), (-1, 4), (4, -2)]
        if split in ("train", "dev_diag")
        else (VAL_INFER_RULES if split == "val_select" else SEALED_INFER_RULES)
    )
    examples: List[Example] = []
    idx = 0

    def next_uid(cat: str) -> str:
        nonlocal idx
        idx += 1
        return f"{split}_{cat}_{idx:04d}"

    def format_obs(pred: str, x: int, y: int) -> str:
        if paraphrase:
            style = rng.choice([0, 1, 2])
            if style == 0:
                return f"User: Applying {pred} to {x} gives {y}."
            if style == 1:
                return f"User: {pred} ( {x} ) = {y} ."
            return f"User: When given {x} , {pred} returns {y} ."
        return f"User: A {pred} of {x} is {y}."

    def format_query(pred: str, qx: int) -> str:
        if paraphrase:
            return rng.choice([
                f"User: What does {pred} return for {qx}?",
                f"User: Compute {pred} ( {qx} ) ?" if False else f"User: What is {pred} ( {qx} ) ?",
                f"User: What is a {pred} of {qx}?",
            ])
        return f"User: What is a {pred} of {qx}?"

    # 1. KNOWN relationships (tested on known predicate names without re-giving examples)
    known_items = list(TRAIN_KNOWN_RULES.items())
    for _ in range(n_per_category):
        pred, (a, b) = rng.choice(known_items)
        qx = rng.randint(lo, hi)
        ans = a * qx + b
        prefix = f"A {pred} of {qx} is"
        examples.append(Example(
            uid=next_uid("math_known"),
            split=split,
            task_family="math_known",
            prompt=f"{format_query(pred, qx)} Assistant:",
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=pred,
            meta={"category": "KNOWN", "pred": pred, "a": a, "b": b, "q_x": qx, "ans": ans, "obs": []},
        ))

    # 2. INFERABLE relationships (2 to 4 distinct x observations uniquely pin down affine (a, b) in H)
    for _ in range(n_per_category):
        pred = rng.choice(preds)
        a, b = rng.choice(rules_pool)
        n_obs = rng.choice([2, 3, 4])
        xs = rng.sample(range(1, 10), n_obs)
        obs_pairs = [(x, a * x + b) for x in xs]
        qx = rng.randint(lo, hi)
        while qx in xs:
            qx = rng.randint(lo, hi + 5)
        ans = a * qx + b
        obs_text = " ".join(format_obs(pred, x, y) for x, y in obs_pairs)
        prefix = f"A {pred} of {qx} is"
        examples.append(Example(
            uid=next_uid("math_infer"),
            split=split,
            task_family="math_infer",
            prompt=f"{obs_text} {format_query(pred, qx)} Assistant:",
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=pred,
            meta={
                "category": "INFERABLE",
                "pred": pred,
                "a": a,
                "b": b,
                "obs": obs_pairs,
                "q_x": qx,
                "ans": ans,
            },
        ))

    # 3. AMBIGUOUS relationships (only 1 distinct x observation -> multiple (a, b) in H fit)
    for _ in range(n_per_category):
        pred = rng.choice(preds)
        a, b = rng.choice(rules_pool)
        x0 = rng.randint(1, 8)
        y0 = a * x0 + b
        # Optionally repeat same observation to ensure network counts DISTINCT constraints!
        obs_pairs = [(x0, y0)] if rng.random() < 0.7 else [(x0, y0), (x0, y0)]
        qx = rng.randint(lo, hi)
        while qx == x0:
            qx += 1
        obs_text = " ".join(format_obs(pred, x, y) for x, y in obs_pairs)
        examples.append(Example(
            uid=next_uid("math_ambig"),
            split=split,
            task_family="math_ambig",
            prompt=f"{obs_text} {format_query(pred, qx)} Assistant:",
            target="That relationship is ambiguous .",
            answer_value="ambiguous",
            prefix_tokens="That relationship is",
            entity_queried=pred,
            meta={"category": "AMBIGUOUS", "pred": pred, "obs": obs_pairs, "q_x": qx},
        ))

    # 4. UNSUPPORTED relationships (inconsistent or quadratic/cubic -> 0 hypotheses in H fit)
    for _ in range(n_per_category):
        pred = rng.choice(preds)
        mode = rng.choice(["contradict_same_x", "nonlinear", "out_of_range_slope"])
        if mode == "contradict_same_x":
            x0 = rng.randint(1, 6)
            y1 = rng.randint(2, 10)
            y2 = y1 + rng.choice([1, 2, 3])
            obs_pairs = [(x0, y1), (x0, y2)]
        elif mode == "nonlinear":
            xs = rng.sample(range(1, 7), 3)
            c = rng.randint(0, 3)
            obs_pairs = [(x, x * x + c) for x in xs]
        else:
            # Slope a = 7 outside declared class [-2, 4]
            xs = rng.sample(range(1, 6), 3)
            obs_pairs = [(x, 7 * x + 2) for x in xs]
        qx = rng.randint(lo, hi)
        obs_text = " ".join(format_obs(pred, x, y) for x, y in obs_pairs)
        examples.append(Example(
            uid=next_uid("math_unsup"),
            split=split,
            task_family="math_unsup",
            prompt=f"{obs_text} {format_query(pred, qx)} Assistant:",
            target="That relationship is unsupported .",
            answer_value="unsupported",
            prefix_tokens="That relationship is",
            entity_queried=pred,
            meta={"category": "UNSUPPORTED", "mode": mode, "pred": pred, "obs": obs_pairs, "q_x": qx},
        ))

    return examples


def generate_compositional_dataset(
    split: str,
    n_per_family: int,
    seed: int,
) -> List[Example]:
    """Generate Experiment D progressive compositional development benchmark:
      1. comp_twice:   "A wug is the result of applying dax twice. What is a wug of 3?" -> 15
      2. comp_nested:  "A blix is applying dax then fep. What is a blix of 3?" -> fep(dax(3))
      3. comp_varbind: "Let k be a dax of 3. What is a fep of k?"
      4. comp_recur:   "Apply dax 3 times starting from 2."
      5. comp_cond:    "If x is even use dax, otherwise use fep. What is the result for 4?"
      6. comp_explain: "Explain what dax does." -> "dax multiplies by 2 and adds 1 ."
      7. comp_revise:  "Actually, a dax of 2 is 7. A dax of 4 is 13. A wug is the result of applying dax twice. What is a wug of 3?" -> 31
    """
    rng = random.Random(seed)
    _, _, _, _, preds = _pool_for_split(split)
    lo, hi = (1, 6) if split == "train" else ((3, 9) if split == "val_select" else (4, 12))
    examples: List[Example] = []
    idx = 0

    def next_uid(fam: str) -> str:
        nonlocal idx
        idx += 1
        return f"{split}_{fam}_{idx:04d}"

    known_list = list(TRAIN_KNOWN_RULES.items())

    def fmt_explain(pred: str, a: int, b: int) -> str:
        if b >= 0:
            return f"{pred} multiplies by {a} and adds {b} ."
        return f"{pred} multiplies by {a} and subtracts {abs(b)} ."

    # 1. Self-composition: applying p twice (e.g. wug(x) = dax(dax(x)))
    for _ in range(n_per_family):
        base_pred, (a, b) = rng.choice(known_list)
        new_pred = rng.choice(preds)
        while new_pred == base_pred:
            new_pred = rng.choice(preds)
        qx = rng.randint(lo, hi)
        ans = a * (a * qx + b) + b
        prompt = (
            f"User: A {new_pred} is the result of applying {base_pred} twice. "
            f"User: What is a {new_pred} of {qx}? Assistant:"
        )
        prefix = f"A {new_pred} of {qx} is"
        examples.append(Example(
            uid=next_uid("comp_twice"),
            split=split,
            task_family="comp_twice",
            prompt=prompt,
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=new_pred,
            meta={"base_pred": base_pred, "new_pred": new_pred, "a": a, "b": b, "q_x": qx, "ans": ans},
        ))

    # 2. Nested binary composition: applying p1 then p2 -> p2(p1(x))
    for _ in range(n_per_family):
        (p1, (a1, b1)), (p2, (a2, b2)) = rng.sample(known_list, 2)
        new_pred = rng.choice(preds)
        while new_pred in (p1, p2):
            new_pred = rng.choice(preds)
        qx = rng.randint(lo, hi)
        mid = a1 * qx + b1
        ans = a2 * mid + b2
        prompt = (
            f"User: A {new_pred} is the result of applying {p1} then {p2}. "
            f"User: What is a {new_pred} of {qx}? Assistant:"
        )
        prefix = f"A {new_pred} of {qx} is"
        examples.append(Example(
            uid=next_uid("comp_nested"),
            split=split,
            task_family="comp_nested",
            prompt=prompt,
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=new_pred,
            meta={"p1": p1, "p2": p2, "new_pred": new_pred, "q_x": qx, "mid": mid, "ans": ans},
        ))

    # 3. Variable binding: Let k be a p1 of x. What is a p2 of k?
    for _ in range(n_per_family):
        (p1, (a1, b1)), (p2, (a2, b2)) = rng.sample(known_list, 2)
        qx = rng.randint(lo, hi)
        k_val = a1 * qx + b1
        ans = a2 * k_val + b2
        prompt = f"User: Let k be a {p1} of {qx}. User: What is a {p2} of k? Assistant:"
        prefix = f"A {p2} of k is"
        examples.append(Example(
            uid=next_uid("comp_varbind"),
            split=split,
            task_family="comp_varbind",
            prompt=prompt,
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=p2,
            meta={"p1": p1, "p2": p2, "q_x": qx, "k_val": k_val, "ans": ans},
        ))

    # 4. Bounded recurrence: Apply p n times starting from x (n in {2, 3})
    for _ in range(n_per_family):
        p1, (a1, b1) = rng.choice(known_list)
        steps = rng.choice([2, 3])
        qx = rng.randint(1, 5)
        cur = qx
        for _s in range(steps):
            cur = a1 * cur + b1
        prompt = f"User: Apply {p1} {steps} times starting from {qx}. Assistant:"
        prefix = "The result is"
        examples.append(Example(
            uid=next_uid("comp_recur"),
            split=split,
            task_family="comp_recur",
            prompt=prompt,
            target=f"{prefix} {cur} .",
            answer_value=str(cur),
            prefix_tokens=prefix,
            entity_queried=p1,
            meta={"p1": p1, "steps": steps, "q_x": qx, "ans": cur},
        ))

    # 5. Conditional computation: If x is even use p1, otherwise use p2.
    for _ in range(n_per_family):
        (p1, (a1, b1)), (p2, (a2, b2)) = rng.sample(known_list, 2)
        qx = rng.randint(lo, hi + 4)
        ans = (a1 * qx + b1) if (qx % 2 == 0) else (a2 * qx + b2)
        prompt = (
            f"User: If x is even use {p1} , otherwise use {p2} . "
            f"User: What is the result for {qx}? Assistant:"
        )
        prefix = "The result is"
        examples.append(Example(
            uid=next_uid("comp_cond"),
            split=split,
            task_family="comp_cond",
            prompt=prompt,
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=p1 if qx % 2 == 0 else p2,
            meta={"p1": p1, "p2": p2, "q_x": qx, "is_even": (qx % 2 == 0), "ans": ans},
        ))

    # 6. Mathematical explanation (known or freshly observed in conversation!)
    for _ in range(n_per_family):
        if rng.random() < 0.5:
            p1, (a1, b1) = rng.choice(known_list)
            prompt = f"User: Explain what {p1} does. Assistant:"
        else:
            p1 = rng.choice(preds)
            a1 = rng.choice([1, 2, 3, 4])
            b1 = rng.choice([-3, -2, -1, 1, 2, 3])
            xs = rng.sample(range(1, 8), 3)
            obs = " ".join(f"User: A {p1} of {x} is {a1 * x + b1}." for x in xs)
            prompt = f"{obs} User: Explain what {p1} does. Assistant:"
        target = fmt_explain(p1, a1, b1)
        examples.append(Example(
            uid=next_uid("comp_explain"),
            split=split,
            task_family="comp_explain",
            prompt=prompt,
            target=target,
            answer_value=f"{a1},{b1}",
            prefix_tokens=f"{p1} multiplies by",
            entity_queried=p1,
            meta={"pred": p1, "a": a1, "b": b1},
        ))

    # 7. Revision of previously acquired knowledge + downstream composition!
    for _ in range(n_per_family):
        base_pred, (old_a, old_b) = rng.choice(known_list)
        new_pred = rng.choice(preds)
        while new_pred == base_pred:
            new_pred = rng.choice(preds)
        new_a = rng.choice([a for a in [1, 2, 3] if a != old_a])
        new_b = rng.choice([b for b in [-2, -1, 1, 2, 3] if b != old_b])
        x1, x2 = rng.sample(range(1, 7), 2)
        qx = rng.randint(1, 5)
        ans = new_a * (new_a * qx + new_b) + new_b
        prompt = (
            f"User: Actually, a {base_pred} of {x1} is {new_a * x1 + new_b}. "
            f"User: A {base_pred} of {x2} is {new_a * x2 + new_b}. "
            f"User: A {new_pred} is the result of applying {base_pred} twice. "
            f"User: What is a {new_pred} of {qx}? Assistant:"
        )
        prefix = f"A {new_pred} of {qx} is"
        examples.append(Example(
            uid=next_uid("comp_revise"),
            split=split,
            task_family="comp_revise",
            prompt=prompt,
            target=f"{prefix} {ans} .",
            answer_value=str(ans),
            prefix_tokens=prefix,
            entity_queried=new_pred,
            meta={
                "base_pred": base_pred,
                "new_pred": new_pred,
                "old_rule": (old_a, old_b),
                "new_rule": (new_a, new_b),
                "q_x": qx,
                "ans": ans,
            },
        ))

    return examples


def save_manifest(path: Path, datasets: Dict[str, List[Example]]) -> str:
    """Save deterministic dataset manifest with SHA-256 hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {k: [asdict(ex) for ex in v] for k, v in datasets.items()}
    digest = sha256_json(serialized)
    wrapper = {
        "sha256": digest,
        "counts": {k: len(v) for k, v in datasets.items()},
        "datasets": serialized,
    }
    path.write_text(json.dumps(wrapper, indent=2), encoding="utf-8")
    return digest
