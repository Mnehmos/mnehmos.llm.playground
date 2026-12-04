"""Dictionary-First Developmental Curriculum (Stages A–H) with Structural G0–G8 Splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .vocab import UnifiedVocab, INT_TO_WORD
from .model import ALU_OP_TO_ID


@dataclass
class Example:
    """Single autoregressive causal training or evaluation item."""
    stage: str                 # "A".."H"
    family: str                # e.g. "def_qa", "polysemy", "math_add", "bind_dax", "syllogism", "multiturn", "stage_g"
    split: str                 # "train", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"
    prompt: str                # Prompt up to and including <A>
    target: str                # Expected free-running response (without <EOS>)
    # Optional Native ALU grounding targets at the <A> prompt-end position
    alu_regs: Optional[Tuple[float, float, float, float]] = None
    alu_op: Optional[int] = None
    alu_r_out: Optional[float] = None
    # Optional ANLU conceptual group ID for same-POS polysemy & synonym alignment
    concept_id: Optional[int] = None
    concept_focus_word: Optional[str] = None
    # Optional multi-turn prerequisite turn (executed first to populate persistent workspace!)
    turn1_text: Optional[str] = None
    # Optional metadata (e.g., genus word, expected numeric answer)
    meta: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dictionary, Ontology, Synonymy, Antonymy & Same-POS Polysemy Tables
# ---------------------------------------------------------------------------

DEFINITIONS: List[Tuple[str, str, str, int]] = [
    # (word, definition, genus_word, concept_id)
    ("square", "a rectangle with four equal sides .", "rectangle", 1),
    ("rectangle", "a polygon with four right angles .", "polygon", 2),
    ("triangle", "a polygon with three sides .", "polygon", 3),
    ("circle", "a round shape with no angles .", "shape", 4),
    ("polygon", "a shape with sides and angles .", "shape", 5),
    ("dog", "a mammal with fur .", "mammal", 6),
    ("cat", "a mammal with fur .", "mammal", 7),
    ("mammal", "a living animal with fur .", "animal", 8),
    ("eagle", "a bird with wings .", "bird", 9),
    ("bird", "a living animal with wings .", "animal", 10),
    ("salmon", "a fish with fins .", "fish", 11),
    ("fish", "a living animal with fins .", "animal", 12),
    ("oak", "a tree with bark .", "tree", 13),
    ("pine", "a tree with bark .", "tree", 14),
    ("tree", "a tall plant with bark .", "plant", 15),
    ("copper", "a red metal solid .", "metal", 16),
    ("iron", "a metal solid .", "metal", 17),
    ("water", "a clear liquid .", "liquid", 18),
]

SYNONYMS: List[Tuple[str, str, int]] = [
    ("big", "large", 20),
    ("small", "tiny", 21),
    ("fast", "quick", 22),
    ("hot", "warm", 23),
    ("happy", "glad", 24),
    ("begin", "start", 25),
    ("end", "stop", 26),
    ("tall", "high", 27),
]

ANTONYMS: List[Tuple[str, str]] = [
    ("big", "small"),
    ("fast", "slow"),
    ("hot", "cold"),
    ("happy", "sad"),
    ("tall", "short"),
    ("begin", "end"),
]

# Same-POS polysemy: BOTH senses of each headword are NOUNS -> eliminates A9.3 cross-POS confound!
SAME_POS_POLYSEMY: List[Tuple[str, str, str, str, int]] = [
    # (word, context_phrase, gloss_answer, sense_label, concept_id)
    ("bank", "river bank near water", "edge of river water .", "bank_river", 40),
    ("bank", "water near the bank", "edge of river water .", "bank_river", 40),
    ("bank", "money bank holding money", "place holding money .", "bank_money", 41),
    ("bank", "my money in the bank", "place holding money .", "bank_money", 41),
    ("bat", "flying night bat", "flying night mammal .", "bat_animal", 42),
    ("bat", "night mammal bat", "flying night mammal .", "bat_animal", 42),
    ("bat", "wood bat hitting ball", "wood stick hitting ball .", "bat_sport", 43),
    ("bat", "hitting ball with bat", "wood stick hitting ball .", "bat_sport", 43),
    ("ring", "round metal ring", "round metal band .", "ring_jewelry", 44),
    ("ring", "metal band ring", "round metal band .", "ring_jewelry", 44),
    ("ring", "clear bell ring", "clear bell sound .", "ring_sound", 45),
    ("ring", "bell sound ring", "clear bell sound .", "ring_sound", 45),
    ("root", "plant root under soil", "plant part under soil .", "root_plant", 46),
    ("root", "tree root in soil", "plant part under soil .", "root_plant", 46),
    ("root", "number root solving equation", "number solving equation .", "root_math", 47),
    ("root", "equation value root", "number solving equation .", "root_math", 47),
    ("scale", "tool scale measuring weight", "tool measuring weight .", "scale_weight", 48),
    ("scale", "measuring weight with scale", "tool measuring weight .", "scale_weight", 48),
    ("scale", "flat scale on fish", "flat plate on fish .", "scale_fish", 49),
    ("scale", "fish plate scale", "flat plate on fish .", "scale_fish", 49),
    ("square", "shape square with sides", "rectangle with four equal sides .", "square_shape", 50),
    ("square", "polygon square with angles", "rectangle with four equal sides .", "square_shape", 50),
    ("square", "number square times itself", "number times itself .", "square_math", 51),
    ("square", "equation number square", "number times itself .", "square_math", 51),
]

# Syllogisms (Stage E): split structurally so novel species->genus->property chains are held out (G3)
SYLLOGISMS_TRAIN: List[Tuple[str, str, str, str]] = [
    # (child, parent, property_phrase, answer_yes_no)
    ("square", "rectangle", "four right angles", "yes"),
    ("dog", "mammal", "fur", "yes"),
    ("cat", "mammal", "fur", "yes"),
    ("pine", "tree", "bark", "yes"),
    ("triangle", "polygon", "sides", "yes"),
    ("circle", "shape", "four right angles", "no"),
    ("fish", "animal", "wings", "no"),
]

SYLLOGISMS_G3_HELD: List[Tuple[str, str, str, str]] = [
    ("eagle", "bird", "wings", "yes"),
    ("salmon", "fish", "fins", "yes"),
    ("oak", "tree", "bark", "yes"),
    ("rectangle", "polygon", "sides", "yes"),
    ("dog", "mammal", "wings", "no"),
    ("oak", "tree", "fins", "no"),
]


def build_curriculum(shuffle_definitions: bool = False, seed: int = 20261203) -> Dict[str, List[Example]]:
    """Construct full dictionary-first curriculum with strict structural train / G1–G8 splits."""
    rng = np.random.default_rng(seed)
    defs = list(DEFINITIONS)
    if shuffle_definitions:
        # C-shuffle control: permute definitions strictly across nouns!
        def_bodies = [d[1] for d in defs]
        perm = rng.permutation(len(def_bodies))
        # Ensure derangement so no word keeps its true definition
        for i in range(len(perm)):
            if perm[i] == i:
                j = (i + 1) % len(perm)
                perm[i], perm[j] = perm[j], perm[i]
        defs = [(defs[i][0], def_bodies[perm[i]], defs[perm[i]][2], defs[i][3]) for i in range(len(defs))]

    train: List[Example] = []
    eval_sets: Dict[str, List[Example]] = {
        "G0": [], "G1": [], "G2": [], "G3": [], "G4": [], "G5": [], "G6": [], "G7": [], "G8": [],
        "polysemy": [], "genus_cf": [], "multiturn": [],
    }

    # --- Stage A: Lexical identity & dictionary definitions ---
    for word, defn, genus, cid in defs:
        ex1 = Example(
            stage="A", family="def_qa", split="train",
            prompt=f"<BOS> <Q> what is a {word} ? <A>",
            target=f"a {word} is {defn}",
            concept_id=cid, concept_focus_word=word,
            meta={"word": word, "genus": genus},
        )
        ex2 = Example(
            stage="A", family="def_decl", split="train",
            prompt=f"<BOS> <DEF> {word} : <A>",
            target=defn,
            concept_id=cid, concept_focus_word=word,
            meta={"word": word, "genus": genus},
        )
        train.extend([ex1, ex2])
        eval_sets["G0"].append(ex1)
        # G2 phrasing variation
        eval_sets["G2"].append(Example(
            stage="A", family="def_qa_g2", split="G2",
            prompt=f"<BOS> <Q> define {word} ? <A>",
            target=f"a {word} is {defn}",
            concept_id=cid, concept_focus_word=word,
            meta={"word": word, "genus": genus},
        ))

    # --- Stage B: Synonymy, Antonymy, Hierarchy & Same-POS Polysemy (from Step 1!) ---
    for w1, w2, cid in SYNONYMS:
        ex_syn = Example(
            stage="B", family="synonym", split="train",
            prompt=f"<BOS> <Q> what means same as {w1} ? <A>",
            target=f"{w1} means {w2} .",
            concept_id=cid, concept_focus_word=w1,
        )
        train.append(ex_syn)
        eval_sets["G0"].append(ex_syn)
        eval_sets["G3"].append(Example(
            stage="B", family="synonym_rev", split="G3",
            prompt=f"<BOS> <Q> what means same as {w2} ? <A>",
            target=f"{w2} means {w1} .",
            concept_id=cid, concept_focus_word=w2,
        ))

    for w1, w2 in ANTONYMS:
        train.append(Example(
            stage="B", family="antonym", split="train",
            prompt=f"<BOS> <Q> what is opposite of {w1} ? <A>",
            target=f"{w2} .",
        ))
        train.append(Example(
            stage="B", family="antonym", split="train",
            prompt=f"<BOS> <Q> what is opposite of {w2} ? <A>",
            target=f"{w1} .",
        ))

    # Same-POS polysemy: 1st phrasing per sense in train, 2nd phrasing held out for disambiguation!
    seen_senses: set[str] = set()
    for word, ctx, gloss, sense, cid in SAME_POS_POLYSEMY:
        ex = Example(
            stage="B", family="polysemy", split="train" if sense not in seen_senses else "G2",
            prompt=f"<BOS> <Q> in {ctx} , what is {word} ? <A>",
            target=gloss,
            concept_id=cid, concept_focus_word=word,
            meta={"word": word, "sense": sense},
        )
        if sense not in seen_senses:
            seen_senses.add(sense)
            train.append(ex)
        else:
            eval_sets["polysemy"].append(ex)
            eval_sets["G2"].append(ex)

    # --- Stage C: Native Mathematical & Logical Knowledge (structural holdout G1, range G4, word G5) ---
    # ADD (a + b for a, b in 1..15)
    for a in range(1, 16):
        for b in range(1, 16):
            ans = a + b
            is_held = ((a + 3 * b) % 5 == 0)
            ex = Example(
                stage="C", family="math_add", split="G1" if is_held else "train",
                prompt=f"<BOS> <Q> what is {a} plus {b} ? <A>",
                target=f"{a} plus {b} is {ans} .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["ADD"],
                alu_r_out=float(ans),
                meta={"op": "ADD", "a": a, "b": b, "ans": ans},
            )
            if is_held:
                eval_sets["G1"].append(ex)
            else:
                train.append(ex)

    # Verbalized English word addition (G5 cross-family transfer + grounded language)
    word_add_pairs = [(7, 5), (3, 4), (6, 2), (8, 5), (9, 4), (4, 6), (5, 3), (7, 8), (2, 9), (6, 7)]
    for i, (a, b) in enumerate(word_add_pairs):
        wa, wb, wans = INT_TO_WORD[a], INT_TO_WORD[b], INT_TO_WORD[a + b]
        ex = Example(
            stage="C", family="math_add_words", split="G5" if i % 3 == 0 else "train",
            prompt=f"<BOS> <Q> what is {wa} plus {wb} ? <A>",
            target=f"{wa} plus {wb} is {wans} .",
            alu_regs=(float(a), float(b), 0.0, 0.0),
            alu_op=ALU_OP_TO_ID["ADD"],
            alu_r_out=float(a + b),
            meta={"op": "ADD", "a": a, "b": b, "ans": a + b},
        )
        if i % 3 == 0:
            eval_sets["G5"].append(ex)
        else:
            train.append(ex)

    # G4 Range Extrapolation (a in 16..24, b in 4..15, sums 20..39 unseen in training range!)
    for a in (16, 18, 20, 22, 24):
        for b in (5, 7, 9, 11):
            ans = a + b
            eval_sets["G4"].append(Example(
                stage="C", family="math_add_g4", split="G4",
                prompt=f"<BOS> <Q> what is {a} plus {b} ? <A>",
                target=f"{a} plus {b} is {ans} .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["ADD"],
                alu_r_out=float(ans),
                meta={"op": "ADD", "a": a, "b": b, "ans": ans},
            ))

    # SUB (a >= b, a in 2..15)
    for a in range(2, 16):
        for b in range(1, a + 1):
            ans = a - b
            is_held = ((a + 2 * b) % 5 == 0)
            ex = Example(
                stage="C", family="math_sub", split="G1" if is_held else "train",
                prompt=f"<BOS> <Q> what is {a} minus {b} ? <A>",
                target=f"{a} minus {b} is {ans} .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["SUB"],
                alu_r_out=float(ans),
                meta={"op": "SUB", "a": a, "b": b, "ans": ans},
            )
            if is_held:
                eval_sets["G1"].append(ex)
            else:
                train.append(ex)

    # MUL (a, b in 1..7, product <= 49)
    for a in range(1, 8):
        for b in range(1, 8):
            ans = a * b
            is_held = ((a + b) % 4 == 0)
            ex = Example(
                stage="C", family="math_mul", split="G1" if is_held else "train",
                prompt=f"<BOS> <Q> what is {a} times {b} ? <A>",
                target=f"{a} times {b} is {ans} .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["MUL"],
                alu_r_out=float(ans),
                meta={"op": "MUL", "a": a, "b": b, "ans": ans},
            )
            if is_held:
                eval_sets["G1"].append(ex)
            else:
                train.append(ex)

    # Comparison (CMP_GT & CMP_EQ)
    for a in range(1, 13):
        for b in range(1, 13):
            if (a + b) % 2 != 0 and a != b:
                continue
            gt = 1 if a > b else 0
            is_held = ((a + 3 * b) % 5 == 0)
            ex_gt = Example(
                stage="C", family="cmp_gt", split="G1" if is_held else "train",
                prompt=f"<BOS> <Q> is {a} greater than {b} ? <A>",
                target="yes ." if gt else "no .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["CMP_GT"],
                alu_r_out=float(gt),
                meta={"op": "CMP_GT", "a": a, "b": b, "ans": gt},
            )
            if is_held:
                eval_sets["G1"].append(ex_gt)
            else:
                train.append(ex_gt)

    # Boolean Logic (AND & NAND) and Conditional Execution (SELECT)
    for a in (0, 1):
        for b in (0, 1):
            and_v = a & b
            nand_v = 1 - (a & b)
            train.append(Example(
                stage="C", family="bool_and", split="train",
                prompt=f"<BOS> <Q> what is {a} and {b} ? <A>",
                target=f"{and_v} .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["BOOL_AND"],
                alu_r_out=float(and_v),
            ))
            train.append(Example(
                stage="C", family="bool_nand", split="train",
                prompt=f"<BOS> <Q> what is {a} nand {b} ? <A>",
                target=f"{nand_v} .",
                alu_regs=(float(a), float(b), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["BOOL_NAND"],
                alu_r_out=float(nand_v),
            ))

    for cond in (0, 1):
        for a in range(2, 12, 2):
            for b in range(1, 11, 2):
                ans = a if cond == 1 else b
                is_held = ((a + b) % 5 == 0)
                ex_sel = Example(
                    stage="C", family="cond_select", split="G1" if is_held else "train",
                    prompt=f"<BOS> <Q> if {cond} then {a} else {b} ? <A>",
                    target=f"{ans} .",
                    alu_regs=(float(a), float(b), 0.0, float(cond)),
                    alu_op=ALU_OP_TO_ID["SELECT"],
                    alu_r_out=float(ans),
                )
                if is_held:
                    eval_sets["G1"].append(ex_sel)
                else:
                    train.append(ex_sel)

    # --- Stage D: Computational Composition & Inline Function/Variable Binding ---
    # Target: "define dax as twice x plus c . what is dax of v ?" -> "dax of v is <2v+c> ."
    fn_names_train = ("dax", "wug")
    fn_names_held = ("kiv", "fep")
    for fn in fn_names_train:
        for c_val in range(1, 8):
            for x_val in range(1, 10):
                ans = 2 * x_val + c_val
                is_held = ((c_val + x_val) % 4 == 0)
                ex = Example(
                    stage="D", family="bind_fn", split="G3" if is_held else "train",
                    prompt=f"<BOS> <Q> define {fn} as twice x plus {c_val} . what is {fn} of {x_val} ? <A>",
                    target=f"{fn} of {x_val} is {ans} .",
                    alu_regs=(float(x_val), float(c_val), 0.0, 0.0),
                    alu_op=ALU_OP_TO_ID["SCALE2_ADD"],
                    alu_r_out=float(ans),
                    meta={"fn": fn, "x": x_val, "c": c_val, "ans": ans},
                )
                if is_held:
                    eval_sets["G3"].append(ex)
                else:
                    train.append(ex)

    # G6: Online acquisition of newly introduced function names (kiv, fep) never seen in define-training!
    for fn in fn_names_held:
        for c_val in (2, 3, 5, 7):
            for x_val in (3, 4, 6, 7):
                ans = 2 * x_val + c_val
                eval_sets["G6"].append(Example(
                    stage="D", family="bind_fn_g6", split="G6",
                    prompt=f"<BOS> <Q> define {fn} as twice x plus {c_val} . what is {fn} of {x_val} ? <A>",
                    target=f"{fn} of {x_val} is {ans} .",
                    alu_regs=(float(x_val), float(c_val), 0.0, 0.0),
                    alu_op=ALU_OP_TO_ID["SCALE2_ADD"],
                    alu_r_out=float(ans),
                    meta={"fn": fn, "x": x_val, "c": c_val, "ans": ans},
                ))

    # G2 Phrasing variations for math
    for a, b in ((7, 5), (9, 4), (6, 8), (11, 3), (5, 9)):
        eval_sets["G2"].append(Example(
            stage="C", family="math_add_g2", split="G2",
            prompt=f"<BOS> <Q> compute {a} plus {b} ? <A>",
            target=f"{a} plus {b} is {a + b} .",
            alu_regs=(float(a), float(b), 0.0, 0.0),
            alu_op=ALU_OP_TO_ID["ADD"],
            alu_r_out=float(a + b),
        ))

    # --- Stage E: Grounded Conceptual Inference & Causal Genus Substitution ---
    for child, parent, prop, yn in SYLLOGISMS_TRAIN:
        if yn == "yes":
            prompt = f"<BOS> <Q> a {child} is a {parent} . a {parent} has {prop} . does a {child} have {prop} ? <A>"
            target = f"yes . a {child} has {prop} because it is a {parent} ."
        else:
            prompt = f"<BOS> <Q> a {child} is a {parent} . does a {child} have {prop} ? <A>"
            target = f"no . a {child} does not have {prop} ."
        ex = Example(stage="E", family="syllogism", split="train", prompt=prompt, target=target,
                     meta={"child": child, "parent": parent, "prop": prop, "yn": yn})
        train.append(ex)
        eval_sets["G0"].append(ex)

    for child, parent, prop, yn in SYLLOGISMS_G3_HELD:
        if yn == "yes":
            prompt = f"<BOS> <Q> a {child} is a {parent} . a {parent} has {prop} . does a {child} have {prop} ? <A>"
            target = f"yes . a {child} has {prop} because it is a {parent} ."
        else:
            prompt = f"<BOS> <Q> a {child} is a {parent} . does a {child} have {prop} ? <A>"
            target = f"no . a {child} does not have {prop} ."
        eval_sets["G3"].append(Example(
            stage="E", family="syllogism_g3", split="G3", prompt=prompt, target=target,
            meta={"child": child, "parent": parent, "prop": prop, "yn": yn},
        ))

    # Causal Genus Counterfactual pairs (CI-GENUS): same subject, swapped genus -> flipped property!
    eval_sets["genus_cf"] = [
        Example(
            stage="E", family="genus_cf", split="G3",
            prompt="<BOS> <Q> a square is a rectangle . a rectangle has four right angles . does a square have four right angles ? <A>",
            target="yes . a square has four right angles because it is a rectangle .",
            meta={"genus": "rectangle", "expected_yn": "yes"},
        ),
        Example(
            stage="E", family="genus_cf", split="G3",
            prompt="<BOS> <Q> a square is a bird . a bird has wings . does a square have wings ? <A>",
            target="yes . a square has wings because it is a bird .",
            meta={"genus": "bird", "expected_yn": "yes"},
        ),
        Example(
            stage="E", family="genus_cf", split="G3",
            prompt="<BOS> <Q> a dog is a fish . a fish has fins . does a dog have fins ? <A>",
            target="yes . a dog has fins because it is a fish .",
            meta={"genus": "fish", "expected_yn": "yes"},
        ),
    ]

    # --- Stage F: Conversational Multi-Turn Associative Memory ---
    # Turn 1 binds variable in persistent workspace (K, V, u); Turn 2 queries using workspace ONLY!
    for x_val in range(1, 13):
        for add_val in (2, 3, 5, 7):
            ans = x_val + add_val
            is_held = ((x_val + add_val) % 4 == 0)
            ex_mt = Example(
                stage="F", family="multiturn_bind", split="G8" if is_held else "train",
                turn1_text=f"<BOS> <TURN> let x be {x_val} . <EOS>",
                prompt=f"<BOS> <Q> what is x plus {add_val} ? <A>",
                target=f"x plus {add_val} is {ans} .",
                alu_regs=(float(x_val), float(add_val), 0.0, 0.0),
                alu_op=ALU_OP_TO_ID["ADD"],
                alu_r_out=float(ans),
                meta={"x": x_val, "b": add_val, "ans": ans},
            )
            if is_held:
                eval_sets["G8"].append(ex_mt)
                eval_sets["multiturn"].append(ex_mt)
            else:
                train.append(ex_mt)

    # --- Stage G: Unfamiliar Non-Compiled Computational Discovery ---
    # Unsupplied rule: blick(a, b) = (a + 2*b) mod 16 (NOT a single compiled ALU op -> must be discovered!)
    stage_g_train: List[Example] = []
    stage_g_eval: List[Example] = []
    for a in range(1, 12):
        for b in range(1, 8):
            ans = (a + 2 * b) % 16
            is_held = ((a + b) % 4 == 0)
            ex_g = Example(
                stage="G", family="discover_blick", split="G7" if is_held else "stage_g_train",
                prompt=f"<BOS> <Q> what is blick of {a} and {b} ? <A>",
                target=f"{ans} .",
                # Intentionally NO alu_regs / alu_op supervision: must discover autonomously!
                meta={"fn": "blick", "a": a, "b": b, "ans": ans},
            )
            if is_held:
                stage_g_eval.append(ex_g)
                eval_sets["G7"].append(ex_g)
            else:
                stage_g_train.append(ex_g)

    return {
        "train": train,
        "stage_g_train": stage_g_train,
        "stage_g_eval": stage_g_eval,
        **eval_sets,
    }


def make_batch(
    examples: List[Example],
    vocab: UnifiedVocab,
) -> dict:
    """Collate Examples into padded token arrays + causal response masks + ANLU/ALU targets."""
    B = len(examples)
    seqs: List[List[int]] = []
    type_seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    turn1_seqs: List[Optional[List[int]]] = []
    has_turn1 = False

    for ex in examples:
        p_ids, p_toks = vocab.encode(ex.prompt)
        t_ids, t_toks = vocab.encode(ex.target, add_eos=True)
        full_ids = p_ids + t_ids
        full_toks = p_toks + t_toks
        seqs.append(full_ids)
        type_seqs.append(vocab.encode_types(full_toks))
        prompt_lens.append(len(p_ids))
        if ex.turn1_text is not None:
            t1_ids, _ = vocab.encode(ex.turn1_text)
            turn1_seqs.append(t1_ids)
            has_turn1 = True
        else:
            turn1_seqs.append(None)

    max_len = max(len(s) for s in seqs)
    # Autoregressive inputs x = seq[:-1], targets y = seq[1:]
    T = max_len - 1
    x = np.full((B, T), vocab.pad_id, dtype=np.int64)
    y = np.full((B, T), vocab.pad_id, dtype=np.int64)
    loss_mask = np.zeros((B, T), dtype=np.float64)
    type_targets = np.full((B, T), -1, dtype=np.int64)

    # ALU grounding masks at prompt-end position (index prompt_len - 1)
    alu_mask = np.zeros((B, T), dtype=np.float64)
    alu_regs = np.zeros((B, T, 4), dtype=np.float64)
    alu_ops = np.full((B, T), -1, dtype=np.int64)
    alu_r_out = np.zeros((B, T), dtype=np.float64)

    # Concept contrast metadata
    concept_pos = np.full(B, -1, dtype=np.int64)
    concept_ids = np.full(B, -1, dtype=np.int64)

    for b, (s, ts, plen, ex) in enumerate(zip(seqs, type_seqs, prompt_lens, examples)):
        L = len(s) - 1
        x[b, :L] = s[:-1]
        y[b, :L] = s[1:]
        # Response tokens get weight 1.0; context tokens get small LM weight 0.15 so full causal LM develops
        loss_mask[b, :max(0, plen - 1)] = 0.15
        loss_mask[b, plen - 1:L] = 1.0
        type_targets[b, :L] = ts[:-1]

        pe = plen - 1  # position of <A> token (predicts 1st response token)
        t_ans = max(pe, L - 3)  # exact position predicting the computed answer token (before '.' '<EOS>')
        if t_ans < T:
            loss_mask[b, t_ans] = 3.5  # prevent boilerplate echo tokens from drowning computed/semantic answer
        if ex.alu_regs is not None and pe < T:
            for pos in {pe, min(t_ans, T - 1)}:
                alu_mask[b, pos] = 1.0
                alu_regs[b, pos] = np.array(ex.alu_regs, dtype=np.float64)
                alu_ops[b, pos] = int(ex.alu_op)
                alu_r_out[b, pos] = float(ex.alu_r_out)

        if ex.concept_id is not None and pe < T:
            concept_pos[b] = pe
            concept_ids[b] = int(ex.concept_id)

    t1_arr = None
    if has_turn1:
        max_t1 = max(len(t1) for t1 in turn1_seqs if t1 is not None)
        t1_arr = np.full((B, max_t1), vocab.pad_id, dtype=np.int64)
        t1_mask = np.zeros(B, dtype=bool)
        for b, t1 in enumerate(turn1_seqs):
            if t1 is not None:
                t1_arr[b, :len(t1)] = t1
                t1_mask[b] = True
    else:
        t1_mask = np.zeros(B, dtype=bool)

    return {
        "x": x, "y": y, "loss_mask": loss_mask,
        "type_targets": type_targets,
        "alu_mask": alu_mask, "alu_regs": alu_regs, "alu_ops": alu_ops, "alu_r_out": alu_r_out,
        "concept_pos": concept_pos, "concept_ids": concept_ids,
        "turn1_x": t1_arr, "turn1_mask": t1_mask,
        "prompt_lens": prompt_lens,
    }
