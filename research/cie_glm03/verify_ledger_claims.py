"""GLM-URD06-L01 verification pass: re-measure every ledger claim from surviving artifacts.

Nothing here trains or modifies a checkpoint. Each section produces numbers that the discovery
ledger cites, so that no ledger figure rests on an unpersisted in-session observation.

Sections
  A  checkpoint inventory: which logged boundary digests still have a file
  B  accounting from the supervision dossiers (module updates spent, incumbent retention ranges)
  C  prompt-template novelty of the evaluation splits relative to train
  D  deadlock reproduction at fresh insertion: asymmetric blend vs magnitude-gated blend
  E  live vs nominal-trainable parameters (fused vs factorized readout)
  F  determinism replication (main B02 vs T01_fused B02)
  G  per checkpoint: concept-slot diagnostics on TRAINED vs UNSEEN prompt templates (split by phrasing),
     rank decomposition (full output / core only / semantic readout only), residual sweep, gate sweep
  H  causal interchange at the concept slot: concept code vs template context (2 x 2)
  I  linear decodability of concept identity (cross-template at prompt end; train -> dev at slot)
  J  forward-pass equivalence: logged dossier metrics re-evaluated with the current code
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import platform
import random
import statistics
import sys
import textwrap
import time
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
for p in (str(ROOT), str(GLM01_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.accounting import count_parameters, set_rng_state
from src.benchmarks import Example
from src.train_utils import collate_examples, compute_phased_losses, sample_minibatch
from src.vocab import tokenize_text
import glm03_core.modular_net as modular_net
from glm03_core.modular_net import ModularConfig, PersistentModularCCCRNet
from glm03_core.ontology import build_glm03_vocab
import step_supervisor as sg

DEVICE = torch.device("cpu")
VOCAB = build_glm03_vocab()
MANIFEST = json.loads((ROOT / "manifests" / "glm03_manifest.json").read_text(encoding="utf-8"))["datasets"]
TRAIN = [Example(**r) for r in MANIFEST["train"]]
DEVINS = [Example(**r) for r in MANIFEST["dev_inspect"]]
AB = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
F_RAW = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
INC_VAL = [Example(**r) for r in AB["val_select"] if r["task_family"] != "math_conv"]
CONCEPTS12 = ["lantern", "kettle", "compass", "cloak", "owl", "fox", "flute", "anchor", "mug", "boat", "torch", "hammer"]

DOSSIERS = {
    "main": "results/supervision_boundaries.json",
    "superseded": "results/supervision_boundaries_superseded_additive_adapter.json",
    "nofeedback": "results/ablation_no_feedback/supervision_boundaries_nofeedback.json",
    "T01_fused": "lineages/T01_fused/supervision_boundaries.json",
    "T01_factorized": "lineages/T01_factorized/supervision_boundaries.json",
    "T02_control": "lineages/T02_control/supervision_boundaries.json",
    "T02_sep": "lineages/T02_sep/supervision_boundaries.json",
}
# The superseded archive holds two distinct sub-lineages: additive adapter (B02-B04, core trainable
# under protection) and the magnitude-gated blend that never left zero (B05-B06, restarted from B01).
CHECKPOINTS = [
    ("parent_B01_clean", "checkpoints/dev_state_b01.pt"),
    ("main_B02", "checkpoints/dev_state_b02.pt"),
    ("main_B03", "checkpoints/dev_state_b03.pt"),
    ("T01_fused_B02", "lineages/T01_fused/checkpoints/dev_state_b02.pt"),
    ("T01_fused_B03", "lineages/T01_fused/checkpoints/dev_state_b03.pt"),
    ("T01_fused_B04", "lineages/T01_fused/checkpoints/dev_state_b04.pt"),
    ("T01_factorized_B02", "lineages/T01_factorized/checkpoints/dev_state_b02.pt"),
    ("T01_factorized_B03", "lineages/T01_factorized/checkpoints/dev_state_b03.pt"),
    ("T01_factorized_B04", "lineages/T01_factorized/checkpoints/dev_state_b04.pt"),
    ("T02_sep_B02", "lineages/T02_sep/checkpoints/dev_state_b02.pt"),
    ("T02_sep_B03", "lineages/T02_sep/checkpoints/dev_state_b03.pt"),
    ("T02_sep_B04", "lineages/T02_sep/checkpoints/dev_state_b04.pt"),
    ("nofeedback_B02", "results/ablation_no_feedback/dev_state_b02_nofeedback.pt"),
    ("nofeedback_B03", "results/ablation_no_feedback/dev_state_b03_nofeedback.pt"),
    ("nofeedback_B04", "results/ablation_no_feedback/dev_state_b04_nofeedback.pt"),
    ("nofeedback_B05", "results/ablation_no_feedback/dev_state_b05_nofeedback.pt"),
]


def fam(rows: Sequence[Example], name: str) -> List[Example]:
    return [e for e in rows if e.task_family == name]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(rel: str) -> Tuple[PersistentModularCCCRNet, Dict[str, Any]]:
    ck = torch.load(ROOT / rel, map_location="cpu", weights_only=False)
    saved = {k: v for k, v in ck["mod_cfg"].items() if k in ModularConfig.__dataclass_fields__}
    if saved.get("has_m2_semantic_readout") and "m2_autoregressive_feedback" not in ck["mod_cfg"]:
        saved["m2_autoregressive_feedback"] = False  # legacy readout had no x_prev input
    model = PersistentModularCCCRNet(ModularConfig(**saved), VOCAB)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


# --------------------------------------------------------------------------------------------
# A. checkpoint inventory
# --------------------------------------------------------------------------------------------

def section_a_inventory() -> Dict[str, Any]:
    index: Dict[str, List[str]] = defaultdict(list)
    for p in sorted(ROOT.rglob("*.pt")):
        index[sha256_file(p)].append(p.relative_to(ROOT).as_posix())
    rows = []
    for name, rel in DOSSIERS.items():
        for r in json.loads((ROOT / rel).read_text(encoding="utf-8")):
            digest = r.get("state_sha256")
            rows.append({
                "lineage": name, "boundary": r["boundary"], "sha256_prefix": (digest or "")[:12],
                "stored_parameters": r.get("stored_parameters"),
                "train_modules_only": r.get("train_modules_only", "<key absent: core was trainable>"),
                "surviving_file": index.get(digest, [None])[0],
            })
    return {
        "checkpoint_files_on_disk": sum(len(v) for v in index.values()),
        "distinct_checkpoint_digests": len(index),
        "duplicate_content_files": {k[:12]: v for k, v in index.items() if len(v) > 1},
        "boundaries_logged": len(rows),
        "boundaries_with_surviving_file": sum(r["surviving_file"] is not None for r in rows),
        "boundaries_without_surviving_file": [r for r in rows if r["surviving_file"] is None],
        "rows": rows,
    }


# --------------------------------------------------------------------------------------------
# B. accounting from dossiers
# --------------------------------------------------------------------------------------------

def sublineage_of(name: str, boundary: int) -> str:
    if name != "superseded":
        return name
    return "superseded/additive_adapter_core_trainable" if boundary <= 4 else "superseded/magnitude_gated_deadlock"


def section_b_accounting() -> Dict[str, Any]:
    per_boundary, inc, f3 = [], defaultdict(list), defaultdict(list)
    for name, rel in DOSSIERS.items():
        for r in json.loads((ROOT / rel).read_text(encoding="utf-8")):
            sub = sublineage_of(name, r["boundary"])
            has_modules = r.get("stored_parameters", 78083) > 78083
            per_boundary.append({
                "lineage": name, "sublineage": sub, "boundary": r["boundary"],
                "cumulative_updates": r["total_updates"],
                "cumulative_module_updates": r["total_updates"] - 25 if has_modules else 0,
                "train_modules_only": r.get("train_modules_only", "<absent: core trainable>"),
                "inc_val_paired_retention": r["inc_val_paired_retention"],
                "f3_val_paired_retention": r["f3_val_paired_retention"],
                "dev_concept_exact": r["dev_concept_exact"], "dev_concept_f1": r["dev_concept_f1"],
                "final_ce_loss": r["final_ce_loss"], "mean_anlu_loss": r.get("mean_anlu_loss"),
                "step_rollbacks_this_boundary": r.get("step_rollbacks"),
                "surviving_checkpoint": "see A_inventory",
            })
            if r["boundary"] >= 2:
                inc[sub].append(r["inc_val_paired_retention"])
                f3[sub].append(r["f3_val_paired_retention"])
    # `cum_cost.total_updates` is cumulative along a lineage, so the updates SPENT by a lineage are the
    # maximum cumulative count reached, not the sum over its boundaries.
    cum: Dict[str, int] = defaultdict(int)
    core_trainable: Dict[str, int] = defaultdict(int)
    for r in per_boundary:
        cum[r["sublineage"]] = max(cum[r["sublineage"]], r["cumulative_module_updates"])
        if r["boundary"] >= 2 and not isinstance(r["train_modules_only"], bool):
            core_trainable[r["sublineage"]] = max(core_trainable[r["sublineage"]], r["cumulative_module_updates"])
    frozen = {k: v for k, v in cum.items() if k not in core_trainable}
    dead = {"superseded/magnitude_gated_deadlock": cum["superseded/magnitude_gated_deadlock"]}
    live_frozen = {k: v for k, v in frozen.items() if k not in dead and k != "T02_control"}
    return {
        "per_boundary": per_boundary,
        "module_updates_spent_by_sublineage": dict(cum),
        "module_updates_frozen_core_live": live_frozen,
        "module_updates_with_core_trainable_under_protection": dict(core_trainable),
        "module_updates_deadlocked_by_construction": dead,
        "totals": {
            "clean_core_updates_boundary_1": 25,
            "module_updates_frozen_core_live": sum(live_frozen.values()),
            "module_updates_deadlocked": sum(dead.values()),
            "module_updates_core_trainable": sum(core_trainable.values()),
            "all_updates_spent": 25 + sum(live_frozen.values()) + sum(dead.values()) + sum(core_trainable.values()),
        },
        "retention_ranges_boundary_ge_2": {
            sub: {"inc_val_paired_retention": [min(inc[sub]), max(inc[sub])],
                  "f3_val_paired_retention": [min(f3[sub]), max(f3[sub])]}
            for sub in cum
        },
        "dev_concept_exact_max_over_all_boundaries": max(r["dev_concept_exact"] for r in per_boundary),
    }


# --------------------------------------------------------------------------------------------
# C. prompt-template novelty of the evaluation splits
# --------------------------------------------------------------------------------------------

def template_of(ex: Example) -> str:
    ids = VOCAB.encode(ex.prompt)
    se = VOCAB.structural_end
    return " ".join("<W>" if i >= se else VOCAB.tokens[i] for i in ids)


def section_c_templates() -> Dict[str, Any]:
    train_by_fam: Dict[str, set] = defaultdict(set)
    for e in TRAIN:
        train_by_fam[e.task_family].add(template_of(e))
    train_any = set().union(*train_by_fam.values())
    out: Dict[str, Any] = {}
    for split in ("dev_inspect", "val_select", "sealed_qual"):
        rows = [Example(**r) for r in MANIFEST[split]]
        per: Dict[str, Any] = {}
        for family in sorted({e.task_family for e in rows}):
            exs = fam(rows, family)
            per[family] = {
                "n": len(exs),
                "template_seen_in_same_train_family": sum(template_of(e) in train_by_fam[family] for e in exs),
                "template_seen_anywhere_in_train": sum(template_of(e) in train_any for e in exs),
                "unseen_templates": sorted({template_of(e) for e in exs} - train_any)[:3],
            }
        n = len(rows)
        out[split] = {
            "n": n,
            "examples_whose_template_is_unseen_anywhere_in_train": n - sum(template_of(e) in train_any for e in rows),
            "examples_whose_template_is_unseen_in_same_family": n - sum(template_of(e) in train_by_fam[e.task_family] for e in rows),
            "per_family": per,
        }
    out["train_templates_G2"] = {k: sorted(v) for k, v in sorted(train_by_fam.items()) if k.startswith("G2_")}
    out["train_templates_G5_abstain_unk"] = sorted(train_by_fam["G5_abstain_unk"])
    out["train_templates_G6_novel_def"] = sorted(train_by_fam["G6_novel_def"])[:4]
    return out


# --------------------------------------------------------------------------------------------
# shared machinery
# --------------------------------------------------------------------------------------------

class ReadoutRecorder:
    """Records the inputs and output of the most recent M2 call (step() calls M2 exactly once)."""

    def __init__(self, model: PersistentModularCCCRNet):
        self.rd = model.m2_readout
        self.orig = self.rd.forward
        self.last: Optional[Dict[str, Optional[torch.Tensor]]] = None
        self.rd.forward = self  # type: ignore[method-assign]

    def __call__(self, feat, x_prev=None, h_sem=None):
        out = self.orig(feat, x_prev=x_prev, h_sem=h_sem)
        self.last = {
            "feat": feat.detach(), "x_prev": None if x_prev is None else x_prev.detach(),
            "h_sem": None if h_sem is None else h_sem.detach(), "out": out.detach(),
        }
        return out

    def restore(self) -> None:
        self.rd.forward = self.orig  # type: ignore[method-assign]


def rank_of(logits: torch.Tensor, cid: int) -> int:
    return int((logits > logits[cid]).sum().item()) + 1


def top_token(logits: torch.Tensor) -> str:
    return VOCAB.tokens[int(logits.argmax().item())]


@torch.no_grad()
def run_to_slot(model: PersistentModularCCCRNet, ex: Example, rec: Optional[ReadoutRecorder]) -> Dict[str, Any]:
    """Teacher-forced run up to the position whose gold token is the queried concept."""
    cid = VOCAB.tok2id[ex.meta["concept"]]
    p_ids = VOCAB.encode(ex.prompt)
    t_ids = VOCAB.encode(ex.target, add_eos=True)
    k = t_ids.index(cid)
    ids = torch.tensor((p_ids + t_ids)[: len(p_ids) + k], dtype=torch.long)
    xs = model.core.embed.all_embeddings()[ids]
    st = model.init_state(1, DEVICE)
    for t in range(len(ids)):
        out, st, diag = model.step(xs[t:t + 1], st, tok_id=ids[t:t + 1])
    r: Dict[str, Any] = {
        "out": out[0], "g": float(diag["g_sem"][0, 0]), "h": diag["h"][0], "z": diag["z"][0],
        "h_sem": None if diag["h_sem"] is None else diag["h_sem"][0],
        "emb": model.core.embed.all_embeddings(), "cid": cid, "k": k, "rec": None,
    }
    if rec is not None and rec.last is not None:
        r["rec"] = {key: (None if v is None else v[0]) for key, v in rec.last.items()}
    return r


def n_core_of(out: torch.Tensor, g: float, sv: torch.Tensor) -> torch.Tensor:
    """Recover normalize(core_out) from the blend out = (1 - g) * normalize(core_out) + g * sem_vec."""
    return (out - g * sv) / (1.0 - g)


def logits_of(model: PersistentModularCCCRNet, vec: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """Logits [V] for one un-batched output vector [d_e]."""
    return model.core.embed.logits_from_output(vec.unsqueeze(0), emb)[0]


@torch.no_grad()
def slot_rows(model: PersistentModularCCCRNet, rec: Optional[ReadoutRecorder], examples: Sequence[Example]) -> List[Dict[str, Any]]:
    rows = []
    for ex in examples:
        r = run_to_slot(model, ex, rec)
        emb, cid = r["emb"], r["cid"]
        lg_full = logits_of(model, r["out"], emb)
        row: Dict[str, Any] = {
            "concept": ex.meta["concept"], "prompt": ex.prompt, "template": template_of(ex), "g": round(r["g"], 4),
            "rank_full": rank_of(lg_full, cid), "top_full": top_token(lg_full),
            "logit_concept": round(float(lg_full[cid]), 3), "logit_top": round(float(lg_full.max()), 3),
            "_out": r["out"], "_h_sem": r["h_sem"], "_h_core": r["h"], "_emb": emb, "_sv": None, "_n_core": None,
        }
        if r["rec"] is not None:
            sv, g = r["rec"]["out"], r["g"]
            n_core = n_core_of(r["out"], g, sv)
            lg_core = logits_of(model, n_core, emb)
            lg_sem = logits_of(model, sv, emb)
            row.update({
                "sem_norm": round(float(sv.norm()), 4),
                "rank_core": rank_of(lg_core, cid), "top_core": top_token(lg_core),
                "rank_sem": rank_of(lg_sem, cid), "top_sem": top_token(lg_sem),
                "cos_sem_concept": round(float(F.normalize(sv, dim=-1) @ emb[cid]), 4),
                "cos_core_concept": round(float(F.normalize(n_core, dim=-1) @ emb[cid]), 4),
            })
            row["_sv"], row["_n_core"] = sv, n_core
            # seq_in = [h_core (d_h); z (d_z); m_read (d_v); h_sem]: the core's workspace read is in there.
            row["_m_read"] = r["rec"]["feat"][model.d_h + model.d_z: model.d_h + model.d_z + model.core.d_v]
            row["cos_mread_concept"] = round(float(F.normalize(row["_m_read"], dim=-1) @ emb[cid]), 4)
        rows.append(row)
    return rows


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    s: Dict[str, Any] = {
        "n": n,
        "concept_slot_top1": sum(r["rank_full"] == 1 for r in rows),
        "concept_slot_acc": round(sum(r["rank_full"] == 1 for r in rows) / n, 4),
        "concept_rank_mean": round(statistics.mean(r["rank_full"] for r in rows), 1),
        "concept_rank_median": statistics.median(r["rank_full"] for r in rows),
        "top1_at_slot": dict(Counter(r["top_full"] for r in rows).most_common(6)),
        "mean_g_sem": round(statistics.mean(r["g"] for r in rows), 4),
        "mean_logit_gap_top_minus_concept": round(statistics.mean(r["logit_top"] - r["logit_concept"] for r in rows), 3),
    }
    if rows[0]["_sv"] is not None:
        s.update({
            "core_only_top1": sum(r["rank_core"] == 1 for r in rows),
            "core_only_rank_mean": round(statistics.mean(r["rank_core"] for r in rows), 1),
            "sem_only_top1": sum(r["rank_sem"] == 1 for r in rows),
            "sem_only_rank_mean": round(statistics.mean(r["rank_sem"] for r in rows), 1),
            "sem_only_rank_median": statistics.median(r["rank_sem"] for r in rows),
            "top1_sem_only": dict(Counter(r["top_sem"] for r in rows).most_common(6)),
            "mean_sem_norm": round(statistics.mean(r["sem_norm"] for r in rows), 4),
            "mean_cos_sem_concept": round(statistics.mean(r["cos_sem_concept"] for r in rows), 4),
            "mean_cos_core_concept": round(statistics.mean(r["cos_core_concept"] for r in rows), 4),
            "mean_cos_mread_concept": round(statistics.mean(r["cos_mread_concept"] for r in rows), 4),
        })
    return s


@torch.no_grad()
def residual_sweep(model: PersistentModularCCCRNet, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Diagnostic only: amplify the concept-specific part of the semantic vector at the slot."""
    SV = torch.stack([r["_sv"] for r in rows])
    mu, res = SV.mean(0, keepdim=True), SV - SV.mean(0, keepdim=True)
    emb = rows[0]["_emb"]
    out = {}
    for kap in (1, 2, 4, 8, 16, "residual_only"):
        ranks = []
        for i, r in enumerate(rows):
            sv = res[i:i + 1] if kap == "residual_only" else mu + kap * res[i:i + 1]
            o = (1.0 - r["g"]) * r["_n_core"] + r["g"] * sv
            ranks.append(rank_of(model.core.embed.logits_from_output(o, emb)[0], VOCAB.tok2id[r["concept"]]))
        out[str(kap)] = {"top1": sum(x == 1 for x in ranks), "rank_mean": round(statistics.mean(ranks), 1),
                         "rank_median": statistics.median(ranks)}
    return out


@torch.no_grad()
def gate_sweep(model: PersistentModularCCCRNet, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Diagnostic only: replace the gate value at the slot by a constant and keep everything else."""
    emb = rows[0]["_emb"]
    out = {}
    for g in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0):
        ranks = []
        for r in rows:
            o = (1.0 - g) * r["_n_core"] + g * r["_sv"]
            ranks.append(rank_of(logits_of(model, o[0] if o.dim() == 2 else o, emb), VOCAB.tok2id[r["concept"]]))
        out[f"{g:.2f}"] = {"top1": sum(x == 1 for x in ranks), "rank_mean": round(statistics.mean(ranks), 1)}
    return out


def shared_residual(H: torch.Tensor) -> Dict[str, float]:
    """Shared-mode vs per-concept residual magnitudes; raw and centred cosine."""
    mu = H.mean(0, keepdim=True)
    res = H - mu
    C = F.normalize(res, dim=-1, eps=1e-12) @ F.normalize(res, dim=-1, eps=1e-12).t()
    C.fill_diagonal_(0.0)
    Craw = F.normalize(H, dim=-1, eps=1e-12) @ F.normalize(H, dim=-1, eps=1e-12).t()
    Craw.fill_diagonal_(0.0)
    sv = torch.linalg.svdvals(res)
    p = (sv ** 2) / (sv ** 2).sum()
    return {
        "shared_norm": round(float(mu.norm()), 4),
        "mean_residual_norm": round(float(res.norm(dim=-1).mean()), 4),
        "residual_over_shared": round(float(res.norm(dim=-1).mean() / mu.norm()), 4),
        "raw_mean_offdiag_cosine": round(float(Craw.mean()), 4),
        "centred_mean_offdiag_cosine": round(float(C.mean()), 4),
        "centred_effective_rank": round(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())), 3),
    }


@torch.no_grad()
def teacher_forced(model: PersistentModularCCCRNet, examples: Sequence[Example]) -> Dict[str, Any]:
    b = collate_examples(examples, VOCAB, DEVICE)
    logits, _ = model.forward_sequence(b.inp_ids)
    n_tok = n_ok = n_slot = n_slot_ok = 0
    for i, ex in enumerate(examples):
        cid = VOCAB.tok2id[ex.meta["concept"]]
        first = True
        for j in range(b.prompt_lens[i] - 1, b.inp_ids.shape[1]):
            gold = int(b.tgt_ids[i, j])
            if gold == -100:
                continue
            ok = int(logits[i, j].argmax().item() == gold)
            n_tok += 1
            n_ok += ok
            if gold == cid and first:
                first, n_slot, n_slot_ok = False, n_slot + 1, n_slot_ok + ok
    return {"n_examples": len(examples), "n_target_tokens": n_tok,
            "pooled_token_acc": round(n_ok / max(1, n_tok), 4),
            "concept_slot_acc": round(n_slot_ok / max(1, n_slot), 4),
            "non_concept_token_acc": round((n_ok - n_slot_ok) / max(1, n_tok - n_slot), 4)}


@torch.no_grad()
def free_running(model: PersistentModularCCCRNet, examples: Sequence[Example]) -> Dict[str, Any]:
    ev = sg.evaluate_modular_free_running(model, examples, VOCAB)
    gens, bound = [], 0
    for ex in examples:
        gen, _ = model.generate_free_running(VOCAB.encode(ex.prompt), eos_id=VOCAB.eos_id, max_new_tokens=24)
        text = VOCAB.decode(gen).strip()
        bound += int(ex.meta["concept"] in tokenize_text(text))
        gens.append(text)
    return {"exact": ev["exact"], "token_f1": ev["token_f1"], "eos_rate": ev["eos_rate"],
            "binding_acc": round(bound / max(1, len(examples)), 4), "n_binding": bound, "n": len(examples),
            "mean_gen_g_sem": ev["mean_gen_g_sem"],
            "first_generations": [{"prompt": ex.prompt, "gen": g} for ex, g in zip(examples[:3], gens[:3])]}


# --------------------------------------------------------------------------------------------
# D. deadlock reproduction
# --------------------------------------------------------------------------------------------

def build_deadlocked_step() -> Tuple[Any, str]:
    """The current step() with ONE line changed: the magnitude gate used by the superseded lineage."""
    src = textwrap.dedent(inspect.getsource(modular_net.PersistentModularCCCRNet.step))
    needle = "eff_sem = g_sem_val"
    assert src.count(needle) == 1, "step() changed; update the deadlock patch anchor"
    line = "eff_sem = g_sem_val * torch.tanh(sem_vec.norm(dim=-1, keepdim=True))"
    ns = dict(vars(modular_net))
    exec(compile(src.replace(needle, line), "<deadlocked_step>", "exec"), ns)
    return ns["step"], line


def clean_parent_model() -> Tuple[PersistentModularCCCRNet, Dict[str, Any]]:
    ck = torch.load(ROOT / "checkpoints" / "dev_state_b01.pt", map_location="cpu", weights_only=False)
    model = PersistentModularCCCRNet(ModularConfig(core_cfg=ck["mod_cfg"]["core_cfg"]), VOCAB)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


def insert_modules(model: PersistentModularCCCRNet, ck: Dict[str, Any], factorized: bool) -> Dict[str, int]:
    """Exactly the supervisor's insertion, under the parent's stored RNG state."""
    set_rng_state(ck["rng_state"])
    added = model.insert_semantic_modules(
        d_sem=40, m2_hidden=43 if factorized else 36, with_anlu_head=True,
        autoregressive_feedback=True, factorized=factorized,
    )
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("core."))
    return added


def fresh_insert(factorized: bool) -> Tuple[PersistentModularCCCRNet, Dict[str, int]]:
    model, ck = clean_parent_model()
    return model, insert_modules(model, ck, factorized)


def first_minibatch_of_boundary_2() -> List[Example]:
    pool = sg.filter_curriculum(TRAIN, "A_dictionary")
    replay = [Example(**r) for r in AB["train"] if r["task_family"] != "math_conv"] + \
             [Example(**r) for r in F_RAW["F3_three_entity_pref_train"]]
    rng = random.Random(3000 + 2 * 97)
    return sample_minibatch(pool, 24, rng) + sample_minibatch(replay, 8, rng)


def group_of(name: str) -> str:
    for pre, grp in (("core.", "core"), ("m1_sem_gru", "M1_GRU"), ("m1_anlu_head", "M1_ANLU_HEAD"),
                     ("m2_readout.fc1.", "M2.fc1"), ("m2_readout.fc2.", "M2.fc2"),
                     ("m2_readout.fc_c.", "M2.fc_c"), ("m2_readout.fc_s.", "M2.fc_s"),
                     ("m2_readout.w_c.", "M2.w_c"), ("m2_readout.w_s.", "M2.w_s"), ("sem_gate.", "sem_gate")):
        if name.startswith(pre):
            return grp
    return "other:" + name


def gradient_groups(model: PersistentModularCCCRNet, examples: Sequence[Example], anlu_aux_weight: float = 0.25) -> Dict[str, Any]:
    """The supervisor's own loss and gradient call, with per-parameter gradients captured."""
    captured: Dict[str, Any] = {}
    orig = torch.autograd.grad

    def spy(loss, params, **kw):
        g = orig(loss, params, **kw)
        captured["pairs"] = list(zip(params, g))
        return g

    torch.autograd.grad = spy  # type: ignore[assignment]
    try:
        ce, _, anlu = sg.compute_modular_grad(model, examples, VOCAB, DEVICE, anlu_aux_weight=anlu_aux_weight)
    finally:
        torch.autograd.grad = orig  # type: ignore[assignment]
    names = {id(p): n for n, p in model.named_parameters()}
    groups: Dict[str, Dict[str, Any]] = {}
    for p, g in captured["pairs"]:
        grp = groups.setdefault(group_of(names[id(p)]), {"params": 0, "grad_is_None": False, "max_abs_grad": 0.0})
        grp["params"] += p.numel()
        if g is None:
            grp["grad_is_None"] = True
        else:
            grp["max_abs_grad"] = max(grp["max_abs_grad"], float(g.abs().max()))
    for v in groups.values():
        v["max_abs_grad"] = f"{v['max_abs_grad']:.3e}"
    return {"ce_loss": round(ce, 4), "anlu_loss": round(anlu, 4), "groups": groups}


@torch.no_grad()
def step0_perturbation(model: PersistentModularCCCRNet, logits_before: torch.Tensor) -> Dict[str, Any]:
    b = collate_examples(INC_VAL[:64], VOCAB, DEVICE)
    after, _ = model.forward_sequence(b.inp_ids)
    d = (after - logits_before).abs()
    i = int(d.argmax().item())
    x = logits_before.reshape(-1)[i]
    ulp = float(torch.nextafter(x, torch.tensor(float("inf"))) - x)
    return {"max_abs_logit_diff": float(d.max()), "abs_logit_at_that_element": float(x.abs()),
            "float32_ulp_at_that_element": ulp, "diff_in_ulps": round(float(d.max() / ulp), 3)}


def section_d_deadlock() -> Dict[str, Any]:
    mb = first_minibatch_of_boundary_2()
    inc_b = collate_examples(INC_VAL[:64], VOCAB, DEVICE)
    model, ck = clean_parent_model()
    with torch.no_grad():
        before, _ = model.forward_sequence(inc_b.inp_ids)  # no modules yet: the incumbent logits
    added = insert_modules(model, ck, factorized=False)
    pert_asym = step0_perturbation(model, before)
    grad_asym = gradient_groups(model, mb)
    dead_step, patched_line = build_deadlocked_step()
    model.step = types.MethodType(dead_step, model)  # type: ignore[method-assign]
    pert_dead = step0_perturbation(model, before)
    grad_dead = gradient_groups(model, mb)
    del model.step

    # Finite-difference order along one fixed direction in the output projection, on the float32 model.
    # Steps are large enough that the quadratic term stays far above float32 resolution (loss ~ 8).
    W = model.m2_readout.fc2.weight
    gen = torch.Generator().manual_seed(1234)
    E = torch.randn(W.shape, generator=gen)
    E = E / E.norm()

    def ce() -> float:
        b = collate_examples(mb, VOCAB, DEVICE)
        logits, _ = model.forward_sequence(b.inp_ids)
        return float(compute_phased_losses(logits, b, value_weight=1.2)[0].item())

    fd: Dict[str, Any] = {}
    eps_list = (0.5, 0.2, 0.1, 0.05, 0.02)
    with torch.no_grad():
        W.zero_()
        base = ce()
        for label, fn in (("asymmetric", modular_net.PersistentModularCCCRNet.step), ("magnitude_gated", dead_step)):
            model.step = types.MethodType(fn, model)  # type: ignore[method-assign]
            deltas = []
            for eps in eps_list:
                W.zero_()
                W.add_(E, alpha=eps)
                deltas.append(ce() - base)
            fd[label] = {
                "eps": list(eps_list), "delta_loss": [f"{d:.6e}" for d in deltas],
                "local_order": [round(math.log(abs(deltas[i] / deltas[i + 1])) / math.log(eps_list[i] / eps_list[i + 1]), 3)
                                for i in range(len(eps_list) - 1)],
            }
        W.zero_()
        del model.step
    return {
        "modules_added": added, "stored_parameters": count_parameters(model)["stored_parameters"],
        "patched_line": patched_line,
        "patch_source": "one-line change to the current step(); the exact expression of the superseded run was not preserved",
        "step0_asymmetric": pert_asym, "step0_magnitude_gated": pert_dead,
        "grad_asymmetric": grad_asym, "grad_magnitude_gated": grad_dead,
        "finite_difference_order": fd,
    }


# --------------------------------------------------------------------------------------------
# E. live vs nominal-trainable parameters
# --------------------------------------------------------------------------------------------

def section_e_live_params() -> Dict[str, Any]:
    mb = first_minibatch_of_boundary_2()
    out = {}
    for label, fact in (("fused", False), ("factorized", True)):
        model, added = fresh_insert(factorized=fact)
        groups = gradient_groups(model, mb)["groups"]
        out[label] = {
            "stored_parameters": count_parameters(model)["stored_parameters"],
            "modules_added": added,
            "nominal_trainable_params": sum(v["params"] for k, v in groups.items() if k != "core"),
            "params_with_defined_gradient": sum(v["params"] for k, v in groups.items() if k != "core" and not v["grad_is_None"]),
            "dead_params_none_gradient": {k: v["params"] for k, v in groups.items() if v["grad_is_None"]},
            "zero_gradient_groups_at_insertion": sorted(
                k for k, v in groups.items() if k != "core" and not v["grad_is_None"] and v["max_abs_grad"] == "0.000e+00"),
        }
    return out


# --------------------------------------------------------------------------------------------
# F. determinism replication
# --------------------------------------------------------------------------------------------

def section_f_determinism() -> Dict[str, Any]:
    a = torch.load(ROOT / "checkpoints" / "dev_state_b02.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    b = torch.load(ROOT / "lineages" / "T01_fused" / "checkpoints" / "dev_state_b02.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    worst, worst_key = 0.0, None
    for k in a:
        if k in b and a[k].is_floating_point():
            d = float((a[k] - b[k]).abs().max())
            if d > worst:
                worst, worst_key = d, k
    return {"same_state_dict_keys": set(a) == set(b), "max_abs_weight_diff": worst, "at": worst_key,
            "note": "main B02 and T01_fused B02 came from separate executions of boundary 2 from the shared parent"}


# --------------------------------------------------------------------------------------------
# G. per-checkpoint concept-slot diagnostics
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def geometry_at_prompt_end(model: PersistentModularCCCRNet, template: str) -> Optional[Dict[str, float]]:
    if model.m1_sem_gru is None:
        return None
    emb = model.core.embed.all_embeddings()
    Hs = []
    for c in CONCEPTS12:
        ids = torch.tensor(VOCAB.encode(template.format(c)))
        st = model.init_state(1, DEVICE)
        for t in range(len(ids)):
            _, st, _ = model.step(emb[ids[t:t + 1]], st, tok_id=ids[t:t + 1])
        Hs.append(st["h_sem"][0])
    return shared_residual(torch.stack(Hs))


def evaluate_set(model: PersistentModularCCCRNet, rec: Optional[ReadoutRecorder], exs: Sequence[Example]) -> Dict[str, Any]:
    rows = slot_rows(model, rec, exs)
    entry: Dict[str, Any] = {"teacher_forced": teacher_forced(model, exs), "free_running": free_running(model, exs),
                             "slot": summarize_rows(rows)}
    by_t: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_t[r["template"]].append(r)
    entry["by_prompt_template"] = {t: summarize_rows(rs) for t, rs in by_t.items()}
    if rec is not None:
        entry["residual_sweep"] = residual_sweep(model, rows)
        entry["gate_sweep"] = gate_sweep(model, rows)
        entry["shared_residual"] = {
            "h_sem_at_slot": shared_residual(torch.stack([r["_h_sem"] for r in rows])),
            "sem_vec_at_slot": shared_residual(torch.stack([r["_sv"] for r in rows])),
            "core_dir_at_slot": shared_residual(torch.stack([r["_n_core"] for r in rows])),
            "blended_out_at_slot": shared_residual(torch.stack([r["_out"] for r in rows])),
        }
    return entry


def section_g_checkpoints() -> Dict[str, Any]:
    tr_def, dv_def = fam(TRAIN, "G2_define"), fam(DEVINS, "G2_define")
    out: Dict[str, Any] = {}
    for name, rel in CHECKPOINTS:
        t0 = time.perf_counter()
        model, ck = load_model(rel)
        rec = ReadoutRecorder(model) if model.m2_readout is not None else None
        entry: Dict[str, Any] = {
            "file": rel, "sha256": sha256_file(ROOT / rel)[:16],
            "stored_parameters": ck["param_accounting"]["stored_parameters"],
            "module_updates": ck["cum_cost"]["total_updates"] - 25,
            "factorized": bool(ck["mod_cfg"].get("m2_factorized", False)),
            "autoregressive_feedback": bool(ck["mod_cfg"].get("m2_autoregressive_feedback", False)) if model.m2_readout is not None else None,
        }
        for label, exs in (("G2_define_TRAINED_template", tr_def), ("G2_define_UNSEEN_template", dv_def)):
            entry[label] = evaluate_set(model, rec, exs)
        entry["other_G2_TRAINED_templates"] = {
            f: evaluate_set(model, rec, fam(TRAIN, f)) for f in ("G2_paraphrase", "G2_props", "G2_category", "G2_purpose")
        }
        entry["h_sem_geometry_prompt_end"] = {
            "Define a X (trained)": geometry_at_prompt_end(model, "User: Define a {}. Assistant:"),
            "What is a X (unseen)": geometry_at_prompt_end(model, "User: What is a {}? Assistant:"),
        }
        if rec is not None:
            rec.restore()
        entry["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out[name] = entry
        s_tr, s_dv = entry["G2_define_TRAINED_template"]["slot"], entry["G2_define_UNSEEN_template"]["slot"]
        print(f"  [G] {name:22s} slot top1 trained={s_tr['concept_slot_top1']:2d}/{s_tr['n']} "
              f"unseen={s_dv['concept_slot_top1']:2d}/{s_dv['n']}  ({entry['elapsed_sec']}s)", flush=True)
    return out


# --------------------------------------------------------------------------------------------
# H. causal interchange at the concept slot
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def interchange(model: PersistentModularCCCRNet, tr_ex: Sequence[Example], dv_ex: Sequence[Example]) -> Dict[str, Any]:
    """2 x 2: concept code (h_sem fed to M2) x template context (everything else M2, the gate and the core see)."""
    if model.m2_readout is None:
        return {"note": "no semantic readout in this model"}
    rec = ReadoutRecorder(model)
    dev_by_c = {e.meta["concept"]: e for e in dv_ex}
    cells: Dict[str, List[int]] = defaultdict(list)
    tops: Dict[str, Counter] = defaultdict(Counter)
    means = defaultdict(list)
    try:
        for a_ex in tr_ex:
            b_ex = dev_by_c.get(a_ex.meta["concept"])
            if b_ex is None:
                continue
            a, b = run_to_slot(model, a_ex, rec), run_to_slot(model, b_ex, rec)
            emb, cid, ds = a["emb"], a["cid"], model.d_sem

            def pack(r: Dict[str, Any]) -> Dict[str, Any]:
                return {
                    "ctx": r["rec"]["feat"].unsqueeze(0) if model.mod_cfg.m2_factorized
                    else r["rec"]["feat"][:-ds].unsqueeze(0),
                    "hs": r["rec"]["h_sem"].unsqueeze(0),
                    "xp": None if r["rec"]["x_prev"] is None else r["rec"]["x_prev"].unsqueeze(0),
                    "n_core": n_core_of(r["out"], r["g"], r["rec"]["out"]).unsqueeze(0),
                    "g": r["g"],
                }

            pa, pb = pack(a), pack(b)

            def cell(name: str, ctx_cond: Dict[str, Any], hs: torch.Tensor) -> None:
                feat = ctx_cond["ctx"] if model.mod_cfg.m2_factorized else torch.cat([ctx_cond["ctx"], hs], dim=-1)
                sv = rec.orig(feat, x_prev=ctx_cond["xp"], h_sem=hs if model.mod_cfg.m2_factorized else None)
                g = ctx_cond["g"]
                o = (1.0 - g) * ctx_cond["n_core"] + g * sv
                lg = model.core.embed.logits_from_output(o, emb)[0]
                cells[name].append(rank_of(lg, cid))
                tops[name][top_token(lg)] += 1

            cell("trained_ctx__trained_hsem", pa, pa["hs"])
            cell("unseen_ctx__unseen_hsem", pb, pb["hs"])
            cell("unseen_ctx__trained_hsem", pb, pa["hs"])
            cell("trained_ctx__unseen_hsem", pa, pb["hs"])
            means["cos_hsem_trained_vs_unseen"].append(float(F.normalize(a["h_sem"], dim=-1) @ F.normalize(b["h_sem"], dim=-1)))
            means["cos_hcore_trained_vs_unseen"].append(float(F.normalize(a["h"], dim=-1) @ F.normalize(b["h"], dim=-1)))
            means["g_trained"].append(a["g"])
            means["g_unseen"].append(b["g"])
            means["sem_norm_trained"].append(float(a["rec"]["out"].norm()))
            means["sem_norm_unseen"].append(float(b["rec"]["out"].norm()))
    finally:
        rec.restore()
    return {
        "cells": {k: {"top1": sum(x == 1 for x in v), "n": len(v), "acc": round(sum(x == 1 for x in v) / max(1, len(v)), 4),
                      "rank_mean": round(statistics.mean(v), 1), "rank_median": statistics.median(v),
                      "top1_tokens": dict(tops[k].most_common(4))} for k, v in cells.items()},
        "means": {k: round(statistics.mean(v), 4) for k, v in means.items()},
        "note": "Slot = the position that must emit the queried concept. Gate and core direction belong to the ctx condition.",
    }


def section_h_interchange() -> Dict[str, Any]:
    out = {}
    seen, tr_one = set(), []
    for e in fam(TRAIN, "G2_define"):  # one trained-template item per concept
        if e.meta["concept"] not in seen:
            seen.add(e.meta["concept"])
            tr_one.append(e)
    for name, rel in (("T01_fused_B04", "lineages/T01_fused/checkpoints/dev_state_b04.pt"),
                      ("T01_fused_B03", "lineages/T01_fused/checkpoints/dev_state_b03.pt"),
                      ("T01_factorized_B04", "lineages/T01_factorized/checkpoints/dev_state_b04.pt"),
                      ("T02_sep_B04", "lineages/T02_sep/checkpoints/dev_state_b04.pt"),
                      ("nofeedback_B05", "results/ablation_no_feedback/dev_state_b05_nofeedback.pt")):
        model, _ = load_model(rel)
        out[name] = interchange(model, tr_one, fam(DEVINS, "G2_define"))
    return out


# --------------------------------------------------------------------------------------------
# I. linear decodability of concept identity
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def prompt_end_states(model: PersistentModularCCCRNet, examples: Sequence[Example]) -> Tuple[Dict[str, torch.Tensor], List[str], List[str]]:
    emb = model.core.embed.all_embeddings()
    X: Dict[str, List[torch.Tensor]] = defaultdict(list)
    ys, folds = [], []
    for ex in examples:
        ids = torch.tensor(VOCAB.encode(ex.prompt))
        st = model.init_state(1, DEVICE)
        for t in range(len(ids)):
            _, st, _ = model.step(emb[ids[t:t + 1]], st, tok_id=ids[t:t + 1])
        if st.get("h_sem") is not None:
            X["h_sem"].append(st["h_sem"][0])
        X["h_core"].append(st["h"][0])
        X["z"].append(st["z"][0])
        ys.append(ex.meta["concept"])
        folds.append(ex.task_family)
    return {k: torch.stack(v) for k, v in X.items()}, ys, folds


def loro_ridge(X: torch.Tensor, ys: List[str], folds: List[str], lmbda: float = 1.0) -> Dict[str, Any]:
    """Leave-one-fold-out ridge (one-hot) classifier on standardized features."""
    classes = sorted(set(ys))
    cmap = {c: i for i, c in enumerate(classes)}
    y_idx = torch.tensor([cmap[c] for c in ys])
    Y = F.one_hot(y_idx, len(classes)).float()
    correct = 0
    for f in sorted(set(folds)):
        tr = [i for i, ff in enumerate(folds) if ff != f]
        te = [i for i, ff in enumerate(folds) if ff == f]
        mu, sd = X[tr].mean(0, keepdim=True), X[tr].std(0, keepdim=True).clamp_min(1e-6)
        Z = (X - mu) / sd
        A = torch.cat([Z[tr], torch.ones(len(tr), 1)], 1)
        reg = lmbda * torch.eye(A.shape[1])
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(A.t() @ A + reg, A.t() @ Y[tr])
        correct += int(((torch.cat([Z[te], torch.ones(len(te), 1)], 1) @ W).argmax(1) == y_idx[te]).sum())
    return {"acc": round(correct / len(ys), 4), "n": len(ys), "n_classes": len(classes),
            "chance": round(1 / len(classes), 4), "n_folds": len(set(folds))}


def centroid_transfer(train_X: torch.Tensor, train_y: List[str], test_X: torch.Tensor, test_y: List[str], seed: int = 0) -> Dict[str, Any]:
    """Nearest-centroid classifier: fit on trained-template states, tested on unseen-template states."""
    mu, sd = train_X.mean(0, keepdim=True), train_X.std(0, keepdim=True).clamp_min(1e-6)
    Ztr, Zte = (train_X - mu) / sd, (test_X - mu) / sd
    classes = sorted(set(train_y))
    C = torch.stack([torch.stack([f for f, c in zip(Ztr, train_y) if c == k]).mean(0) for k in classes])
    pred = [classes[int(i)] for i in torch.cdist(Zte, C).argmin(1)]
    acc = sum(p == t for p, t in zip(pred, test_y)) / max(1, len(test_y))
    g = torch.Generator().manual_seed(seed)
    null = [sum(p == test_y[int(i)] for p, i in zip(pred, torch.randperm(len(test_y), generator=g))) / max(1, len(test_y))
            for _ in range(500)]
    return {"acc": round(acc, 4), "n_test": len(test_y), "n_classes": len(classes), "chance": round(1 / len(classes), 4),
            "label_permutation_null_mean": round(statistics.mean(null), 4),
            "label_permutation_null_p95": round(sorted(null)[int(0.95 * len(null)) - 1], 4)}


def section_i_probes() -> Dict[str, Any]:
    g2_train = [e for e in TRAIN if e.task_family.startswith("G2_") and e.meta.get("concept")]
    tr_def, dv_def = fam(TRAIN, "G2_define"), fam(DEVINS, "G2_define")
    models: List[Tuple[str, PersistentModularCCCRNet]] = [("fresh_insert_untrained_M1", fresh_insert(False)[0])]
    models += [(n, load_model(rel)[0]) for n, rel in (
        ("T01_fused_B02", "lineages/T01_fused/checkpoints/dev_state_b02.pt"),
        ("T01_fused_B04", "lineages/T01_fused/checkpoints/dev_state_b04.pt"),
        ("T01_factorized_B04", "lineages/T01_factorized/checkpoints/dev_state_b04.pt"),
        ("nofeedback_B05", "results/ablation_no_feedback/dev_state_b05_nofeedback.pt"),
    )]
    out: Dict[str, Any] = {}
    for name, model in models:
        X, ys, folds = prompt_end_states(model, g2_train)
        rec = ReadoutRecorder(model)
        rows_tr, rows_dv = slot_rows(model, rec, tr_def), slot_rows(model, rec, dv_def)
        rec.restore()
        ytr, ydv = [r["concept"] for r in rows_tr], [r["concept"] for r in rows_dv]
        stack = lambda rows, key: torch.stack([r[key] for r in rows])  # noqa: E731
        out[name] = {
            "prompt_end_leave_one_family_out": {k: loro_ridge(v, ys, folds) for k, v in X.items()},
            "concept_slot_trained_to_unseen_nearest_centroid": {
                "h_sem": centroid_transfer(stack(rows_tr, "_h_sem"), ytr, stack(rows_dv, "_h_sem"), ydv),
                "sem_vec": centroid_transfer(stack(rows_tr, "_sv"), ytr, stack(rows_dv, "_sv"), ydv),
                "h_core": centroid_transfer(stack(rows_tr, "_h_core"), ytr, stack(rows_dv, "_h_core"), ydv),
                "m_read (core workspace read)": centroid_transfer(stack(rows_tr, "_m_read"), ytr, stack(rows_dv, "_m_read"), ydv),
            },
            "concept_slot_within_trained_templates_define_to_explain_nearest_centroid": {
                k: centroid_transfer(stack([r for r, e in zip(rows_tr, tr_def) if e.prompt.startswith("User: Define")], k),
                                     [r["concept"] for r, e in zip(rows_tr, tr_def) if e.prompt.startswith("User: Define")],
                                     stack([r for r, e in zip(rows_tr, tr_def) if not e.prompt.startswith("User: Define")], k),
                                     [r["concept"] for r, e in zip(rows_tr, tr_def) if not e.prompt.startswith("User: Define")])
                for k in ("_h_sem", "_sv")
            },
        }
    return out


# --------------------------------------------------------------------------------------------
# core contrast
# --------------------------------------------------------------------------------------------

def spread(H: torch.Tensor) -> Dict[str, float]:
    D = torch.cdist(H, H)
    n = H.shape[0]
    off = float((D.sum() - D.diag().sum()) / (n * (n - 1)))
    norm = float(H.norm(dim=-1).mean())
    return {"mean_pairwise_dist": round(off, 4), "mean_norm": round(norm, 4), "relative_spread": round(off / norm, 4)}


@torch.no_grad()
def final_states(model: PersistentModularCCCRNet, prompt: str) -> Dict[str, torch.Tensor]:
    ids = torch.tensor(VOCAB.encode(prompt))
    emb = model.core.embed.all_embeddings()
    st = model.init_state(1, DEVICE)
    for t in range(len(ids)):
        _, st, _ = model.step(emb[ids[t:t + 1]], st, tok_id=ids[t:t + 1])
    return {k: v[0] for k, v in st.items() if k in ("h", "z", "h_sem")}


def section_core_contrast() -> Dict[str, Any]:
    out = {}
    for name, rel in (("parent_B01_clean", "checkpoints/dev_state_b01.pt"),
                      ("T01_fused_B04", "lineages/T01_fused/checkpoints/dev_state_b04.pt")):
        model, _ = load_model(rel)
        X, ys, _ = prompt_end_states(model, fam(TRAIN, "G2_define"))
        row: Dict[str, Any] = {"n_prompts": len(ys), "n_concepts": len(set(ys))}
        row.update({k: spread(v) for k, v in X.items()})
        for tmpl_name, tmpl in (("Define a X (trained)", "User: Define a {}. Assistant:"), ("What is a X (unseen)", "User: What is a {}? Assistant:")):
            a, b = final_states(model, tmpl.format("lantern")), final_states(model, tmpl.format("kettle"))
            row[f"lantern_vs_kettle/{tmpl_name}"] = {
                "dh_core": round(float((a["h"] - b["h"]).norm()), 4), "h_core_norm": round(float(a["h"].norm()), 4),
                "dz": round(float((a["z"] - b["z"]).norm()), 4),
            }
            if "h_sem" in a:
                row[f"lantern_vs_kettle/{tmpl_name}"].update({
                    "dh_sem": round(float((a["h_sem"] - b["h_sem"]).norm()), 4), "h_sem_norm": round(float(a["h_sem"].norm()), 4)})
        out[name] = row
    return out


# --------------------------------------------------------------------------------------------
# J. forward-pass equivalence: do the logged dossier metrics reproduce from the checkpoints?
# --------------------------------------------------------------------------------------------

LINEAGE_OF = {
    "parent_B01_clean": "main", "main_B02": "main", "main_B03": "main",
    "T01_fused_B02": "T01_fused", "T01_fused_B03": "T01_fused", "T01_fused_B04": "T01_fused",
    "T01_factorized_B02": "T01_factorized", "T01_factorized_B03": "T01_factorized",
    "T01_factorized_B04": "T01_factorized",
    "T02_sep_B02": "T02_sep", "T02_sep_B03": "T02_sep", "T02_sep_B04": "T02_sep",
    "nofeedback_B02": "nofeedback", "nofeedback_B03": "nofeedback",
    "nofeedback_B04": "nofeedback", "nofeedback_B05": "nofeedback",
}


def section_j_forward_equivalence() -> Dict[str, Any]:
    """Re-evaluate the supervisor's own metrics with the current code; every diagnostic above depends on this."""
    f3_val = [Example(**r) for r in F_RAW["F3_three_entity_pref_val"]]
    out: Dict[str, Any] = {}
    for name, rel in CHECKPOINTS:
        model, ck = load_model(rel)
        logged_row = next(r for r in json.loads((ROOT / DOSSIERS[LINEAGE_OF[name]]).read_text(encoding="utf-8"))
                          if r["boundary"] == ck["boundary"])
        dev_ev = sg.evaluate_modular_free_running(model, DEVINS, VOCAB)
        inc_ev = sg.evaluate_modular_free_running(model, INC_VAL, VOCAB, max_new_tokens=18)
        f3_ev = sg.evaluate_modular_free_running(model, f3_val, VOCAB, max_new_tokens=18)
        now = {
            "inc_val_exact": inc_ev["exact"],
            "inc_val_paired_retention": round(len(set(ck["locked_inc_uids"]) & set(inc_ev["correct_uids"])) / len(ck["locked_inc_uids"]), 4),
            "f3_val_exact": f3_ev["exact"],
            "f3_val_paired_retention": round(len(set(ck["locked_f3_uids"]) & set(f3_ev["correct_uids"])) / len(ck["locked_f3_uids"]), 4),
            "dev_concept_exact": dev_ev["exact"], "dev_concept_f1": dev_ev["token_f1"], "dev_concept_eos": dev_ev["eos_rate"],
        }
        logged = {k: logged_row[k] for k in now if k in logged_row}
        now = {k: v for k, v in now.items() if k in logged}
        diffs = {k: round(abs(now[k] - logged[k]), 4) for k in now}
        out[name] = {"logged": logged, "remeasured_with_current_code": now, "abs_diff": diffs,
                     "all_match_to_4dp": all(d <= 5e-5 for d in diffs.values())}
        print(f"  [J] {name:22s} match={out[name]['all_match_to_4dp']} max|diff|={max(diffs.values()):.4f}", flush=True)
    return {"per_checkpoint": out, "all_match": all(v["all_match_to_4dp"] for v in out.values()),
            "note": "Metrics are those the supervisor logged right after training each boundary; non-deterministic CPU thread scheduling can change a generation at the margin."}


def main() -> None:
    t0 = time.perf_counter()
    res: Dict[str, Any] = {
        "verification_id": "GLM-URD06-L01-V1",
        "date": time.strftime("%Y-%m-%d"),
        "environment": {"torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform()},
        "vocab_size": VOCAB.size,
    }
    for key, fn in (("A_inventory", section_a_inventory), ("B_accounting", section_b_accounting),
                    ("C_template_novelty", section_c_templates), ("D_deadlock", section_d_deadlock),
                    ("E_live_params", section_e_live_params), ("F_determinism", section_f_determinism),
                    ("core_contrast", section_core_contrast), ("G_checkpoints", section_g_checkpoints),
                    ("H_interchange", section_h_interchange), ("I_probes", section_i_probes),
                    ("J_forward_equivalence", section_j_forward_equivalence)):
        print(f"{key} ...", flush=True)
        res[key] = fn()
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path = ROOT / "results" / "GLM-URD06-L01_ledger_verification.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out_path.relative_to(ROOT).as_posix()} in {res['elapsed_sec']}s")


if __name__ == "__main__":
    main()
