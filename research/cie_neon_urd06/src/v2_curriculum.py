"""
CIE-URD-06 Checkpoint 2 — Expanded V2 Curriculum (Priorities 1, 2, 4, 5, 6)
===========================================================================
100% bit-compatible with `NEON-AR v1.1`'s `V = 128` vocabulary (`chk04_ar_mystery`)
by binding reserved slots `<R0>..<R14>` (indices 113..127) to V2 tokens:
  - 113..116: 4 extra STRICTLY UNSEEN entity identifiers: `mira, nate, omar, pia`
  - 117..125: Expanded ANLU concepts/relations: `fish, shark, salmon, swims, plant, oak, grows, define, and`
  - 126..127: Dialogue tokens: `hello, thanks`
Zero embedding table resizing needed!
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from ar_curriculum import (
    ARDataset,
    BOS_ID,
    EOS_ID,
    ID2TOK,
    PAD_ID,
    TOK2ID,
    TOKENS,
    TRAIN_IDS,
    TYPE_CONCEPT,
    TYPE_ENTITY,
    TYPE_NUMBER,
    TYPE_OPERATOR,
    TYPE_POLY_SENSE_A,
    TYPE_POLY_SENSE_B,
    TYPE_PROPERTY,
    TYPE_SPECIAL,
    UNSEEN_IDS,
    contextual_types,
)

V2_MAX_SEQ = 36

V2_SLOT_MAP: Dict[str, int] = {
    "mira": 113, "nate": 114, "omar": 115, "pia": 116,
    "fish": 117, "shark": 118, "salmon": 119, "swims": 120,
    "plant": 121, "oak": 122, "grows": 123, "define": 124, "and": 125,
    "hello": 126, "thanks": 127,
}
TOK2ID_V2: Dict[str, int] = dict(TOK2ID)
TOK2ID_V2.update(V2_SLOT_MAP)
ID2TOK_V2: Dict[int, str] = dict(ID2TOK)
for _w, _i in V2_SLOT_MAP.items():
    ID2TOK_V2[_i] = _w

EXTRA_UNSEEN_IDS = ["mira", "nate", "omar", "pia"]
ALL_8_UNSEEN_IDS = list(UNSEEN_IDS) + EXTRA_UNSEEN_IDS

V2_CONCEPTS = {"fish", "shark", "salmon", "plant", "oak"}
V2_PROPS = {"swims", "grows"}
V2_OPS = {"define", "and"}


def contextual_types_v2(words: List[str]) -> List[int]:
    base = contextual_types([w if w in TOK2ID else "<R0>" for w in words])
    out = []
    for w, t in zip(words, base):
        if w in EXTRA_UNSEEN_IDS:
            out.append(TYPE_ENTITY)
        elif w in V2_CONCEPTS:
            out.append(TYPE_CONCEPT)
        elif w in V2_PROPS:
            out.append(TYPE_PROPERTY)
        elif w in V2_OPS:
            out.append(TYPE_OPERATOR)
        else:
            out.append(t)
    return out


def decode_v2(ids: List[int]) -> str:
    return " ".join(ID2TOK_V2[i] for i in ids if i != PAD_ID)


def encode_v2_ds(pairs: List[Tuple[str, str, Dict]], name: str) -> ARDataset:
    N = len(pairs)
    toks = np.full((N, V2_MAX_SEQ), PAD_ID, dtype=np.int64)
    lmask = np.zeros((N, V2_MAX_SEQ - 1), dtype=np.float64)
    tids = np.zeros((N, V2_MAX_SEQ), dtype=np.int64)
    prompts, targets, metas = [], [], []
    for i, (p_str, a_str, m) in enumerate(pairs):
        pw = ["<BOS>"] + p_str.strip().split() + [">"]
        aw = a_str.strip().split() + ["<EOS>"]
        fw = pw + aw
        assert len(fw) <= V2_MAX_SEQ, f"Sequence too long ({len(fw)}): {fw}"
        ids = [TOK2ID_V2[w] for w in fw]
        ct = contextual_types_v2(fw)
        toks[i, :len(ids)] = ids
        tids[i, :len(ct)] = ct
        for pos in range(len(pw) - 1, len(ids) - 1):
            lmask[i, pos] = 1.0
        prompts.append([TOK2ID_V2[w] for w in pw])
        targets.append([TOK2ID_V2[w] for w in aw])
        metas.append(m)
    return ARDataset(toks, lmask, tids, prompts, targets, metas, name)


def build_stage5_expanded_anlu_and_copy(seed: int = 505) -> Tuple[ARDataset, ARDataset, ARDataset, ARDataset]:
    """
    Returns `(anlu_train, anlu_struct_heldout, copy_train, copy_unseen8_eval)`.
      - `anlu_train`: Expanded 5-branch ontology (mammal, bird, fish, plant, vehicle),
        free-running definition generation (`define X > X is a parent , prop`),
        compositional semantics, dialogue, and 4-word contextual polysemy.
      - `anlu_struct_heldout`: STRUCTURALLY HELD-OUT free-running tests (ZERO train overlap!):
        * unseen transitive ontology (`shark is an > animal`, `salmon is an > animal`, `is shark alive ? > yes`)
        * unseen compositional definitions (`define salmon > salmon is a fish , swims`, `define wolf > wolf is a mammal , howls`)
        * held-out polysemy phrasings (`bank in river context ? > shore`, etc. — testing FREE-RUNNING sense transfer!)
        * dialogue transfer (`hello . is salmon alive ? > yes`, `hello . what does shark do ? > shark swims`)
      - `copy_train`: seen tokens ONLY (strict zero-leakage assert on all 8 unseen IDs!).
      - `copy_unseen8_eval`: strictly withheld 8 IDs (`ivo..leo` + `mira..pia`) across single copy,
        2-entity memory recall, and 2-entity selective copying!
    """
    anlu_tr: List[Tuple[str, str, Dict]] = [
        # Expanded hierarchy: fish & plant branches + core reinforcement
        ("shark is a", "fish", {"cat": "hier"}),
        ("salmon is a", "fish", {"cat": "hier"}),
        ("fish is an", "animal", {"cat": "hier"}),
        ("oak is a", "plant", {"cat": "hier"}),
        ("what does fish do ?", "fish swims", {"cat": "prop"}),
        ("what does shark do ?", "shark swims", {"cat": "prop"}),
        ("what does salmon do ?", "salmon swims", {"cat": "prop"}),
        ("what does plant do ?", "plant grows", {"cat": "prop"}),
        ("what does oak do ?", "oak grows", {"cat": "prop"}),
        ("is fish alive ?", "yes", {"cat": "prop"}),
        ("is plant alive ?", "yes", {"cat": "prop"}),
        ("is oak alive ?", "yes", {"cat": "prop"}),
        # Definition generation (teaching the definitional schema on 6 concepts; holding out salmon & wolf!)
        ("define dog", "dog is a mammal , barks", {"cat": "def"}),
        ("define cat", "cat is a mammal , meows", {"cat": "def"}),
        ("define eagle", "eagle is a bird , flies", {"cat": "def"}),
        ("define sparrow", "sparrow is a bird , flies", {"cat": "def"}),
        ("define shark", "shark is a fish , swims", {"cat": "def"}),
        ("define oak", "oak is a plant , grows", {"cat": "def"}),
        ("define car", "car is a vehicle , drives", {"cat": "def"}),
        ("define boat", "boat is a vehicle , floats", {"cat": "def"}),
        # Compositional semantics (adjectives + noun + action)
        ("what does big dog do ?", "dog barks", {"cat": "comp_sem"}),
        ("what does small cat do ?", "cat meows", {"cat": "comp_sem"}),
        ("what does fast shark do ?", "shark swims", {"cat": "comp_sem"}),
        ("what does fast eagle do ?", "eagle flies", {"cat": "comp_sem"}),
        ("what does fast car do ?", "car drives", {"cat": "comp_sem"}),
        # Dialogue frames
        ("hello . what does dog do ?", "dog barks", {"cat": "dial"}),
        ("hello . what does cat do ?", "cat meows", {"cat": "dial"}),
        ("hello . what does eagle do ?", "eagle flies", {"cat": "dial"}),
        ("hello . is dog alive ?", "yes", {"cat": "dial"}),
        ("hello . is car alive ?", "no", {"cat": "dial"}),
        ("thanks . opposite of hot ?", "cold", {"cat": "dial"}),
        ("thanks . synonym of fast ?", "quick", {"cat": "dial"}),
        # Expanded contextual polysemy phrasings (training 3 forms, holding out a 4th unseen phrasing!)
        ("in river context bank means", "shore", {"cat": "poly"}),
        ("in money context bank means", "vault", {"cat": "poly"}),
        ("in night context bat means", "mammal", {"cat": "poly"}),
        ("in sport context bat means", "club", {"cat": "poly"}),
        ("in dark context light means", "bright", {"cat": "poly"}),
        ("in weight context light means", "small", {"cat": "poly"}),
        ("in dog context bark means", "sound", {"cat": "poly"}),
        ("in tree context bark means", "wood", {"cat": "poly"}),
        ("define bank in river context", "shore", {"cat": "poly"}),
        ("define bank in money context", "vault", {"cat": "poly"}),
        ("define bat in night context", "mammal", {"cat": "poly"}),
        ("define bat in sport context", "club", {"cat": "poly"}),
        ("define light in dark context", "bright", {"cat": "poly"}),
        ("define light in weight context", "small", {"cat": "poly"}),
        ("define bark in dog context", "sound", {"cat": "poly"}),
        ("define bark in tree context", "wood", {"cat": "poly"}),
    ]

    anlu_heldout: List[Tuple[str, str, Dict]] = [
        # 1. Unseen transitive ontology inferences
        ("shark is an", "animal", {"cat": "unseen_trans"}),
        ("salmon is an", "animal", {"cat": "unseen_trans"}),
        ("is shark alive ?", "yes", {"cat": "unseen_trans"}),
        ("is salmon alive ?", "yes", {"cat": "unseen_trans"}),
        # 2. Unseen compositional definition synthesis (NEVER trained on `define salmon` or `define wolf`!)
        ("define salmon", "salmon is a fish , swims", {"cat": "unseen_def"}),
        ("define wolf", "wolf is a mammal , howls", {"cat": "unseen_def"}),
        # 3. Unseen compositional adjective+concept queries
        ("what does small salmon do ?", "salmon swims", {"cat": "unseen_comp_sem"}),
        ("what does big wolf do ?", "wolf howls", {"cat": "unseen_comp_sem"}),
        # 4. Unseen dialogue transfers
        ("hello . what does shark do ?", "shark swims", {"cat": "unseen_dial"}),
        ("hello . is salmon alive ?", "yes", {"cat": "unseen_dial"}),
        # 5. Structurally held-out phrasing of contextual polysemy (NEVER seen in train!)
        ("bank in river context ?", "shore", {"cat": "unseen_poly_phrasing"}),
        ("bank in money context ?", "vault", {"cat": "unseen_poly_phrasing"}),
        ("bat in night context ?", "mammal", {"cat": "unseen_poly_phrasing"}),
        ("bat in sport context ?", "club", {"cat": "unseen_poly_phrasing"}),
        ("light in dark context ?", "bright", {"cat": "unseen_poly_phrasing"}),
        ("light in weight context ?", "small", {"cat": "unseen_poly_phrasing"}),
        ("bark in dog context ?", "sound", {"cat": "unseen_poly_phrasing"}),
        ("bark in tree context ?", "wood", {"cat": "unseen_poly_phrasing"}),
    ]

    # Copy & entity binding datasets (strictly excluding ALL 8 unseen IDs from training!)
    rng = np.random.Generator(np.random.PCG64(seed))
    unseen_set = set(ALL_8_UNSEEN_IDS)
    seen_pool = TRAIN_IDS + [t for t in TOKENS[51:101] if t not in unseen_set] + ["fish", "shark", "salmon", "plant", "oak"]
    kinds = [
        ("dog", "barks"), ("cat", "meows"), ("wolf", "howls"),
        ("eagle", "flies"), ("shark", "swims"), ("salmon", "swims"),
        ("oak", "grows"), ("car", "drives"), ("boat", "floats"),
    ]

    def make_copy(pool: List[str], n_s: int, n_m: int, n_multi: int, is_tr: bool) -> List[Tuple[str, str, Dict]]:
        out = []
        for i in range(n_s):
            src = TRAIN_IDS if (is_tr and i < n_s // 4) else pool
            e = str(rng.choice(src))
            k, a = kinds[int(rng.integers(0, len(kinds)))]
            out.append((f"let {e} is a {k} . what does {e} do ?", f"{e} {a}", {"cat": "single_copy"}))
        for i in range(n_m):
            src = TRAIN_IDS if (is_tr and i < n_m // 4) else pool
            e1, e2 = rng.choice(src, size=2, replace=False)
            v1, v2 = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            q, ans = (str(e1), str(v1)) if rng.random() < 0.5 else (str(e2), str(v2))
            out.append((f"remember {e1} has {v1} , {e2} has {v2} . what has {q} ?", ans, {"cat": "multi_mem"}))
        for i in range(n_multi):
            src = TRAIN_IDS if (is_tr and i < n_multi // 4) else pool
            e1, e2 = rng.choice(src, size=2, replace=False)
            k1, a1 = kinds[int(rng.integers(0, len(kinds)))]
            k2, a2 = kinds[int(rng.integers(0, len(kinds)))]
            while k2 == k1:
                k2, a2 = kinds[int(rng.integers(0, len(kinds)))]
            q, aq = (str(e1), a1) if rng.random() < 0.5 else (str(e2), a2)
            out.append((f"let {e1} is a {k1} , let {e2} is a {k2} . what does {q} do ?", f"{q} {aq}", {"cat": "multi_ent_copy"}))
        return out

    cp_tr = make_copy(seen_pool, 600, 600, 700, True)
    cp_te = make_copy(ALL_8_UNSEEN_IDS, 60, 60, 80, False)
    for p, a, _ in anlu_tr + cp_tr:
        assert not ((set(p.split()) | set(a.split())) & unseen_set), "UNSEEN ID LEAKAGE!"

    return (
        encode_v2_ds(anlu_tr, "stage5_anlu_train"),
        encode_v2_ds(anlu_heldout, "stage5_anlu_struct_heldout"),
        encode_v2_ds(cp_tr, "stage5_copy_train"),
        encode_v2_ds(cp_te, "stage5_copy_unseen8"),
    )


def build_stage6_integrated_kac01(seed: int = 606) -> Tuple[ARDataset, ARDataset, ARDataset, ARDataset]:
    """
    Stage 6 Integrated Linguistic + Native Scratchpad Computation + `CIE-KAC01` Suite:
      - `kac_train`: (a) 2-stage scratchpad arithmetic (`add/sub/max then add/max > mid , ans`),
                     (b) variable-bound scratchpad arithmetic on TRAIN_IDS (`let x = a , let y = b , let z = c . op1 x y then op2 z > mid , ans`),
                     (c) integrated entity+concept+math free-running language (`let x is a kind , let x = a , let y = b . what does x do and add x y ? > x action , sum`).
      - `kac_unseen_eval`: Strictly unseen identifiers (`ivo..leo` + `mira..pia`) across (b) & (c) + held-out triples!
      - `kac_unfam_graph_eval`: UNFAMILIAR computational graphs (`sub then max`, `max then sub` — ZERO training exposure!) bound to unseen IDs!
      - `kac_shuffled_train`: Matched CIE-KAC01 independent-memorization control (permuted action/arithmetic outcomes on the exact same prompts!).
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    unseen_set = set(ALL_8_UNSEEN_IDS)
    kinds = [("dog", "barks"), ("cat", "meows"), ("wolf", "howls"), ("eagle", "flies"), ("shark", "swims"), ("car", "drives")]
    ops2 = [("add", "add"), ("sub", "add"), ("max", "add"), ("add", "max")]

    def ap(op: str, x: int, y: int) -> int:
        return (x + y) % 16 if op == "add" else ((x - y) % 16 if op == "sub" else max(x, y))

    tr_rows, un_rows, unfam_rows, shuf_rows = [], [], [], []
    # 1. Pure scratchpad 2-stage arithmetic (training on ops2)
    for op1, op2 in ops2:
        for _ in range(280):
            a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
            mid = ap(op1, a, b)
            ans = ap(op2, mid, c)
            p = f"{op1} {a} {b} then {op2} {c}"
            tr_rows.append((p, f"{mid} , {ans}", {"cat": "sp_math", "op1": op1, "op2": op2, "mid": mid, "c": c, "ans": ans}))
            shuf_rows.append((p, f"{int(rng.integers(0,16))} , {int(rng.integers(0,16))}", {"cat": "sp_math"}))

    # 2. Variable-bound 2-stage scratchpad arithmetic (TRAIN_IDS vs ALL_8_UNSEEN_IDS)
    for _ in range(500):
        e1, e2 = rng.choice(TRAIN_IDS, size=2, replace=False)
        a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
        op1, op2 = ops2[int(rng.integers(0, len(ops2)))]
        mid, ans = ap(op1, a, b), ap(op2, ap(op1, a, b), c)
        p = f"let {e1} = {a} , let {e2} = {b} . {op1} {e1} {e2} then {op2} {c}"
        tr_rows.append((p, f"{mid} , {ans}", {"cat": "bind_sp", "op1": op1, "op2": op2, "mid": mid, "c": c, "ans": ans}))
        shuf_rows.append((p, f"{int(rng.integers(0,16))} , {int(rng.integers(0,16))}", {"cat": "bind_sp"}))

    for _ in range(80):
        e1, e2 = rng.choice(ALL_8_UNSEEN_IDS, size=2, replace=False)
        a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
        op1, op2 = ops2[int(rng.integers(0, len(ops2)))]
        mid, ans = ap(op1, a, b), ap(op2, ap(op1, a, b), c)
        p = f"let {e1} = {a} , let {e2} = {b} . {op1} {e1} {e2} then {op2} {c}"
        un_rows.append((p, f"{mid} , {ans}", {"cat": "bind_sp_unseen", "op1": op1, "op2": op2, "mid": mid, "c": c, "ans": ans}))

    # 3. Integrated Entity + Concept + Native Math + Autoregressive Language (CIE-KAC01 core!)
    for _ in range(500):
        e1, e2 = rng.choice(TRAIN_IDS, size=2, replace=False)
        k, act = kinds[int(rng.integers(0, len(kinds)))]
        a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        s = (a + b) % 16
        p = f"let {e1} is a {k} , let {e1} = {a} , let {e2} = {b} . what does {e1} do and add {e1} {e2} ?"
        tr_rows.append((p, f"{e1} {act} , {s}", {"cat": "integrated_lang_math", "ans": s, "ent": str(e1), "act": act}))
        rk, ract = kinds[int(rng.integers(0, len(kinds)))]
        shuf_rows.append((p, f"{e1} {ract} , {int(rng.integers(0,16))}", {"cat": "integrated_lang_math"}))

    for _ in range(80):
        e1, e2 = rng.choice(ALL_8_UNSEEN_IDS, size=2, replace=False)
        k, act = kinds[int(rng.integers(0, len(kinds)))]
        a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        s = (a + b) % 16
        p = f"let {e1} is a {k} , let {e1} = {a} , let {e2} = {b} . what does {e1} do and add {e1} {e2} ?"
        un_rows.append((p, f"{e1} {act} , {s}", {"cat": "integrated_unseen", "ans": s, "ent": str(e1), "act": act}))

    # 4. UNFAMILIAR graphs (`sub then max`, `max then sub`) on UNSEEN IDs!
    for op1, op2 in [("sub", "max"), ("max", "sub")]:
        for _ in range(40):
            e1, e2 = rng.choice(ALL_8_UNSEEN_IDS, size=2, replace=False)
            a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
            mid, ans = ap(op1, a, b), ap(op2, ap(op1, a, b), c)
            p = f"let {e1} = {a} , let {e2} = {b} . {op1} {e1} {e2} then {op2} {c}"
            unfam_rows.append((p, f"{mid} , {ans}", {"cat": f"unfam_{op1}_{op2}", "op1": op1, "op2": op2, "mid": mid, "c": c, "ans": ans}))

    for p, a, _ in tr_rows + shuf_rows:
        assert not ((set(p.split()) | set(a.split())) & unseen_set), "UNSEEN ID LEAKAGE!"

    return (
        encode_v2_ds(tr_rows, "stage6_kac_train"),
        encode_v2_ds(un_rows, "stage6_kac_unseen_eval"),
        encode_v2_ds(unfam_rows, "stage6_kac_unfam_graph"),
        encode_v2_ds(shuf_rows, "stage6_kac_shuffled_ctrl"),
    )
