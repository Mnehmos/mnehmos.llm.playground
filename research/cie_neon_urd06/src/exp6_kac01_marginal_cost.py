"""
CIE-URD-06 Checkpoint 3 — EXP 6: CIE-KAC01 Marginal Acquisition Efficiency Study
================================================================================
Directly tests the central open CIE-KAC01 scientific hypothesis highlighted in the review:
  "The experiment also does not yet establish that the marginal cost of acquiring knowledge
   decreases with accumulated knowledge. That remains a central KAC01 research objective."

Design (strictly matched architecture `NEON-AR v2.1`, identical hyperparams, 25-update logging):
  - Constructs 4 DISJOINT sequential knowledge waves in our expanded V=256 ontology & math domain:
      * Wave 1 (Mammals/Birds/Fish A + habitats + definitions + entity-bound dialogue):
        `lion/tiger` (mammal, roars, forest), `falcon/hawk` (bird, dives, sky), `tuna/trout` (fish, swims, ocean)
      * Wave 2 (Cross-cutting Mammals/Birds B + exception property `whale/dolphin -> mammal, swims, ocean`):
        `bear/deer` (mammal, runs, forest), `owl/crow` (bird, hoots, forest), `whale/dolphin` (mammal, swims, ocean)
      * Wave 3 (New Compositional Math Rule `double a then add b > (2a)%16 , (2a+b)%16`):
        Teaches a brand-new composite rule reusing modular arithmetic & scratchpad!
      * Wave 4 (TARGET PROBE WAVE — Unfamiliar Taxonomy `reptile/insect/tool` + Unfamiliar Composite
        Math Rule `sq a then sub b > (a^2)%16 , (a^2 - b)%16` + Unseen-ID Entity Dialogue!):
        `cobra/gecko/turtle` (reptile, crawls/hisses, desert/land), `bee/ant` (insect, buzzes, forest),
        `hammer/saw` (tool, hits/cuts) + `sq a then sub b`!
  - Compares EXACT updates & FLOPs required to reach `>= 85%` AND `>= 90%` held-out free-running
    accuracy on Wave 4 between:
      1. `PERSISTENT_EDUCATED` (canonical `chk08_v2_preserved` trained sequentially through Waves 1 -> 2 -> 3 -> 4)
      2. `CTRL_COLD_START`     (fresh randomly initialized `NEON-AR v2.1` learning Wave 4 from scratch!)
      3. Sequential marginal trajectory across Wave 1 -> Wave 2 -> Wave 4 inside `PERSISTENT_EDUCATED`!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ar_curriculum import ARDataset, PAD_ID
from neon_ar_v21 import NEONARv21Net
from transactional_ar import ARDevelopmentalState, ResourceLedger
from v3_vocab import ALL_TRAIN_IDS_32, V3_UNSEEN_24, V3_VOCAB_SIZE, decode_v3, encode_v3_ds

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"


def _make_species_wave(
    species: List[Tuple[str, str, str, str, str]],  # (name, parent, action, habitat, alive)
    heldout_species: str,
    rng: np.random.Generator,
    wave_tag: str,
) -> Tuple[ARDataset, ARDataset]:
    """
    Teaches direct facts (`X is a parent`, `what does X do ?`, `where lives X ?`), definitions
    for N-1 species, and entity-bound dialogue on TRAIN_IDS.
    Evaluates FREE-RUNNING on:
      - unseen transitive (`X is an > animal`),
      - unseen compositional definition of `heldout_species` (NEVER trained `define heldout_species`!),
      - unseen-ID entity dialogue (`user : let aria is a X . where lives aria and what does aria do ? > aria habitat , action`).
    """
    tr, te = [], []
    for sp, par, act, hab, alive in species:
        tr.append((f"{sp} is a", par, {"cat": f"{wave_tag}_hier"}))
        tr.append((f"what does {sp} do ?", f"{sp} {act}", {"cat": f"{wave_tag}_prop"}))
        tr.append((f"where lives {sp} ?", hab, {"cat": f"{wave_tag}_hab"}))
        tr.append((f"is {sp} alive ?", alive, {"cat": f"{wave_tag}_alive"}))
        if sp != heldout_species:
            tr.append((f"define {sp}", f"{sp} is a {par} , {act}", {"cat": f"{wave_tag}_def"}))
        else:
            # Held-out compositional definition!
            te.append((f"define {sp}", f"{sp} is a {par} , {act}", {"cat": f"{wave_tag}_unseen_def"}))
        # Entity-bound grounded dialogue on training entities vs unseen entities
        for _ in range(18):
            ent = str(rng.choice(ALL_TRAIN_IDS_32))
            tr.append((f"let {ent} is a {sp} . what does {ent} do ?", f"{ent} {act}", {"cat": f"{wave_tag}_ent"}))
            tr.append((f"user : let {ent} is a {sp} . where lives {ent} ?", hab, {"cat": f"{wave_tag}_dial"}))
        for _ in range(4):
            ent = str(rng.choice(V3_UNSEEN_24))
            te.append((f"let {ent} is a {sp} . what does {ent} do ?", f"{ent} {act}", {"cat": f"{wave_tag}_unseen_ent"}))
            te.append((f"user : let {ent} is a {sp} . where lives {ent} ?", hab, {"cat": f"{wave_tag}_unseen_dial"}))
    return encode_v3_ds(tr, f"{wave_tag}_tr"), encode_v3_ds(te, f"{wave_tag}_te")


def _make_wave3_double_add(rng: np.random.Generator) -> Tuple[ARDataset, ARDataset]:
    tr, te = [], []
    for a in range(16):
        for b in range(16):
            m = (2 * a) % 16
            ans = (m + b) % 16
            row = (f"double {a} then add {b}", f"{m} , {ans}", {"cat": "w3_double_add"})
            if ((a * 7 + b * 13 + 3) % 5) == 0:
                te.append(row)
            else:
                tr.append(row)
    return encode_v3_ds(tr, "w3_tr"), encode_v3_ds(te, "w3_te")


def _make_wave4_probe(rng: np.random.Generator) -> Tuple[ARDataset, ARDataset]:
    """Wave 4 combines NEW taxonomy (`reptile, insect, tool`) + NEW composite math (`sq a then sub b`)."""
    species4 = [
        ("cobra",  "reptile", "hisses", "desert", "yes"),
        ("gecko",  "reptile", "crawls", "desert", "yes"),
        ("turtle", "reptile", "crawls", "ocean",  "yes"),
        ("bee",    "insect",  "buzzes", "forest", "yes"),
        ("ant",    "insect",  "crawls", "forest", "yes"),
        ("hammer", "tool",    "hits",   "land",   "no"),
    ]
    tr_sp, te_sp = _make_species_wave(species4, heldout_species="gecko", rng=rng, wave_tag="w4")
    # Also add new composite math `sq a then sub b > (a^2)%16 , (a^2 - b)%16`
    tr_m, te_m = [], []
    for a in range(16):
        for b in range(16):
            m = (a * a) % 16
            ans = (m - b) % 16
            row = (f"sq {a} then sub {b}", f"{m} , {ans}", {"cat": "w4_sq_sub"})
            if ((a * 7 + b * 13 + 3) % 5) == 0:
                te_m.append(row)
            else:
                tr_m.append(row)
    ds_tr_m, ds_te_m = encode_v3_ds(tr_m, "w4_m_tr"), encode_v3_ds(te_m, "w4_m_te")
    # Concatenate species + math datasets cleanly
    def concat_ds(a: ARDataset, b: ARDataset, name: str) -> ARDataset:
        return ARDataset(
            np.concatenate([a.tokens, b.tokens], axis=0),
            np.concatenate([a.loss_mask, b.loss_mask], axis=0),
            np.concatenate([a.type_ids, b.type_ids], axis=0),
            a.prompts + b.prompts, a.targets + b.targets, a.meta + b.meta, name,
        )
    return concat_ds(tr_sp, ds_tr_m, "w4_tr"), concat_ds(te_sp, ds_te_m, "w4_te")


def eval_exact(net: NEONARv21Net, ds: ARDataset) -> float:
    ok = sum(int(net.generate_free_running(p, max_new_tokens=len(t) + 1) == t) for p, t in zip(ds.prompts, ds.targets))
    return round(ok / max(1, len(ds.prompts)), 4)


def run_wave_curve(
    net: NEONARv21Net,
    st: ARDevelopmentalState,
    tr_ds: ARDataset,
    te_ds: ARDataset,
    max_updates: int = 500,
    batch_size: int = 48,
    label: str = "wave",
) -> Dict[str, Any]:
    led = ResourceLedger()
    curve = []
    upd_85: Optional[int] = None
    flops_85: Optional[int] = None
    upd_90: Optional[int] = None
    flops_90: Optional[int] = None

    for u in range(1, max_updates + 1):
        frac = (u - 1) / max(1, max_updates - 1)
        st.lr_sched["lr"] = 1.0e-3 + 0.5 * (4.8e-3 - 1.0e-3) * (1.0 + math.cos(math.pi * frac))
        idx = st.rng.integers(0, tr_ds.tokens.shape[0], size=batch_size)
        toks = tr_ds.tokens[idx]
        max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
        T = max(2, max_len - 1)
        X_in, Y_tgt, lmask = toks[:, :T], toks[:, 1:T + 1], tr_ds.loss_mask[idx, :T]
        _, _, g = net.loss_and_backward(X_in, Y_tgt, lmask)
        fwd, bwd = net.flops_for_seq_len(T)
        led.train_flops += batch_size * (fwd + bwd)
        act = np.zeros(V3_VOCAB_SIZE, dtype=bool)
        act[X_in] = True; act[Y_tgt] = True; act[PAD_ID] = False
        st.adamw_step(g, active_token_mask=act, ledger=led)

        if u % 25 == 0 or u == max_updates:
            acc = eval_exact(net, te_ds)
            curve.append({"update": u, "train_flops": led.train_flops, "heldout_exact": acc})
            if upd_85 is None and acc >= 0.85:
                upd_85, flops_85 = u, led.train_flops
            if upd_90 is None and acc >= 0.90:
                upd_90, flops_90 = u, led.train_flops

    led.finish_timer()
    final_acc = curve[-1]["heldout_exact"]
    print(
        f"  [{label:26s}] final={final_acc*100:5.1f}% | upd@85%={str(upd_85):4s} ({f'{flops_85:.2e}' if flops_85 else 'N/A'}) "
        f"| upd@90%={str(upd_90):4s} ({f'{flops_90:.2e}' if flops_90 else 'N/A'}) ({led.wall_seconds:.1f}s)"
    )
    return {
        "final_exact": final_acc,
        "updates_to_85": upd_85,
        "flops_to_85": flops_85,
        "updates_to_90": upd_90,
        "flops_to_90": flops_90,
        "curve_every_25": curve,
        "ledger": led.to_dict(),
    }


def main() -> None:
    print("=== EXP 6: CIE-KAC01 Marginal Acquisition Cost Study (Waves 1->4 vs Cold-Start Control) ===")
    rng = np.random.Generator(np.random.PCG64(6061))
    w1_tr, w1_te = _make_species_wave([
        ("lion",   "mammal", "roars", "forest", "yes"),
        ("tiger",  "mammal", "roars", "forest", "yes"),
        ("falcon", "bird",   "dives", "sky",    "yes"),
        ("hawk",   "bird",   "dives", "sky",    "yes"),
        ("tuna",   "fish",   "swims", "ocean",  "yes"),
        ("trout",  "fish",   "swims", "ocean",  "yes"),
    ], heldout_species="tiger", rng=rng, wave_tag="w1")
    w2_tr, w2_te = _make_species_wave([
        ("bear",    "mammal", "runs",  "forest", "yes"),
        ("deer",    "mammal", "runs",  "forest", "yes"),
        ("owl",     "bird",   "hoots", "forest", "yes"),
        ("crow",    "bird",   "hoots", "sky",    "yes"),
        ("whale",   "mammal", "swims", "ocean",  "yes"),
        ("dolphin", "mammal", "swims", "ocean",  "yes"),
    ], heldout_species="deer", rng=rng, wave_tag="w2")
    w3_tr, w3_te = _make_wave3_double_add(rng)
    w4_tr, w4_te = _make_wave4_probe(rng)

    # Arm 1: PERSISTENT_EDUCATED (loads canonical chk08_v2_preserved -> Waves 1 -> 2 -> 3 -> 4!)
    net_ed = NEONARv21Net(seed=202606, use_bilinear_induction=False, use_extra_block=False)
    net_ed.load_v2_weights(CKPT_DIR / "chk08_v2_preserved.npz")
    st_ed = ARDevelopmentalState(net_ed, lr=4.5e-3, weight_decay=0.02, seed=202660)

    r_w1 = run_wave_curve(net_ed, st_ed, w1_tr, w1_te, max_updates=400, label="EDUCATED_Wave1_SpeciesA")
    r_w2 = run_wave_curve(net_ed, st_ed, w2_tr, w2_te, max_updates=400, label="EDUCATED_Wave2_SpeciesB")
    r_w3 = run_wave_curve(net_ed, st_ed, w3_tr, w3_te, max_updates=400, label="EDUCATED_Wave3_DoubleAdd")
    r_w4_ed = run_wave_curve(net_ed, st_ed, w4_tr, w4_te, max_updates=600, label="EDUCATED_Wave4_Probe")

    # Arm 2: CTRL_COLD_START (fresh untrained NEON-AR v2.1 learning Wave 4 from scratch!)
    net_cold = NEONARv21Net(seed=202699, use_bilinear_induction=False, use_extra_block=False)
    st_cold = ARDevelopmentalState(net_cold, lr=4.5e-3, weight_decay=0.02, seed=202660)
    r_w4_cold = run_wave_curve(net_cold, st_cold, w4_tr, w4_te, max_updates=600, label="CTRL_COLD_Wave4_Probe")

    speedup_85 = None
    if r_w4_ed["flops_to_85"] and r_w4_cold["flops_to_85"]:
        speedup_85 = round(r_w4_cold["flops_to_85"] / r_w4_ed["flops_to_85"], 3)
    speedup_90 = None
    if r_w4_ed["flops_to_90"] and r_w4_cold["flops_to_90"]:
        speedup_90 = round(r_w4_cold["flops_to_90"] / r_w4_ed["flops_to_90"], 3)

    summary = {
        "educated_wave1": r_w1,
        "educated_wave2": r_w2,
        "educated_wave3": r_w3,
        "educated_wave4": r_w4_ed,
        "cold_start_wave4": r_w4_cold,
        "marginal_efficiency_speedup_to_85_flops": speedup_85,
        "marginal_efficiency_speedup_to_90_flops": speedup_90,
    }
    print(f"\n  Marginal Efficiency Speedup (Cold / Educated FLOPs): @85%={speedup_85}x | @90%={speedup_90}x")
    out = LOG_DIR / "exp6_kac01_marginal_cost.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
