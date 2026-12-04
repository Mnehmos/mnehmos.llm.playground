"""Execute Experiment E — Developmental Geometry (Section 9 of CIE-GLM01).

Compares all 6 required geometric conditions under matched parameter & update budgets:
  E1_unrestricted       : unrestricted representation learning
  E2_random_geom        : frozen random orthogonal geometric constraints
  E3_designed_math      : researcher-designed block-orthogonal mode subspaces
  E4_extracted_geom     : SVD principal basis extracted from previously successful canonical net
  E5_obs_triggered      : starts unrestricted; triggers orthogonal intervention upon conflict/overlap
  E6_network_discovered : soft-orthogonality + mode-diversity regularization (self-discovered geometry)

Performs causal subspace interventions (ablating active retrieval subspace vs equal-sized
control subspace during free-running inference) to verify causal utilization beyond passive rank.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.accounting import ResourceLedger, count_parameters, save_checkpoint, seed_everything
from src.benchmarks import generate_conversational_dataset
from src.diagnostics import evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, measure_gradient_conflict, sample_minibatch, train_step
from src.vocab import Vocabulary


def sample_ortho_rotation(d: int, device: torch.device) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(d, d, device=device))
    return q


def train_with_optional_equivariance(
    model: CCCRNet,
    optimizer: torch.optim.Optimizer,
    batch,
    value_weight: float = 2.0,
    ortho_weight: float = 0.0,
    use_equivariance: bool = True,
) -> Dict[str, float]:
    """Train step with optional O(d_e) identifier rotation for zero-shot transport."""
    if not use_equivariance:
        return train_step(model, optimizer, batch, value_weight=value_weight, ortho_weight=ortho_weight)

    # Apply random orthogonal rotation Q to identifier embeddings during this step only
    saved_proj = model.embed.char_proj.weight.data.clone()
    Q = sample_ortho_rotation(model.d_e, saved_proj.device)
    model.embed.char_proj.weight.data = Q @ saved_proj
    try:
        out = train_step(model, optimizer, batch, value_weight=value_weight, ortho_weight=ortho_weight)
    finally:
        model.embed.char_proj.weight.data.copy_(saved_proj)
    return out


@torch.no_grad()
def extract_svd_basis(model: CCCRNet, examples, vocab: Vocabulary) -> torch.Tensor:
    """Extract principal orthogonal state basis [d_h, d_h] via SVD of active h trajectories."""
    model.eval()
    hs = []
    for ex in examples[:80]:
        _, tr = model.generate_free_running(vocab.encode(ex.prompt), vocab.eos_id, max_new_tokens=16)
        hs.append(tr["enc_h"])
        hs.append(tr["gen_hs"])
    H = torch.cat(hs, dim=0)  # [N, d_h]
    H = H - H.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(H, full_matrices=True)
    return Vh.t()  # [d_h, d_h] orthogonal basis


@torch.no_grad()
def measure_geometry_and_causal_use(model: CCCRNet, examples, vocab: Vocabulary) -> Dict[str, Any]:
    """Measure passive geometry (effective rank, mode overlap) AND causal subspace specificity."""
    model.eval()
    base_ev = evaluate_free_running(model, examples, vocab)
    base_exact = base_ev["free_running_exact"]
    base_val = base_ev["value_accuracy"]
    base_pref = base_ev["prefix_accuracy"]

    # Collect hidden activations on value step vs prefix step
    enc_hs, val_hs = [], []
    for ex in examples[:60]:
        _, tr = model.generate_free_running(vocab.encode(ex.prompt), vocab.eos_id, max_new_tokens=16)
        enc_hs.append(tr["enc_h"])
        pref_len = len(vocab.encode(ex.prefix_tokens))
        gh = tr["gen_hs"]
        val_hs.append(gh[min(pref_len, gh.size(0) - 1) : min(pref_len, gh.size(0) - 1) + 1])
    H = torch.cat(enc_hs + val_hs, dim=0)
    H = H - H.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(H)
    p = (s ** 2) / (s ** 2).sum().clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p * p.clamp(min=1e-12).log()).sum()).item())

    # Mode overlap
    U = F.normalize(model.mode_U.detach().reshape(model.R, -1), dim=-1, eps=1e-6)
    gram = (U @ U.t()).abs()
    gram.fill_diagonal_(0.0)
    overlap = float(gram.sum().item() / max(1, model.R * (model.R - 1)))

    # Causal intervention: rank coordinates by variance at value step -> ablate top-25% vs bottom-25%!
    Vmat = torch.cat(val_hs, dim=0)
    var_per_dim = Vmat.var(dim=0)
    k = model.d_h // 4  # 20 of 80 dims
    top_dims = torch.topk(var_per_dim, k=k, largest=True).indices
    bot_dims = torch.topk(var_per_dim, k=k, largest=False).indices

    top_mask = torch.ones(model.d_h)
    top_mask[top_dims] = 0.0
    bot_mask = torch.ones(model.d_h)
    bot_mask[bot_dims] = 0.0

    ev_top_abl = evaluate_free_running(model, examples[:60], vocab, subspace_ablate_mask=top_mask)
    ev_bot_abl = evaluate_free_running(model, examples[:60], vocab, subspace_ablate_mask=bot_mask)

    drop_target = base_exact - ev_top_abl["free_running_exact"]
    drop_control = base_exact - ev_bot_abl["free_running_exact"]
    causal_specificity = drop_target - drop_control

    # Also test mode-0 ablation vs z-ablation
    ev_z_abl = evaluate_free_running(model, examples[:60], vocab, ablate_z=True)

    return {
        "free_running_exact": round(base_exact, 4),
        "prefix_accuracy": round(base_pref, 4),
        "value_accuracy": round(base_val, 4),
        "effective_rank": round(eff_rank, 2),
        "mode_subspace_overlap": round(overlap, 4),
        "top25_subspace_ablated_exact": round(ev_top_abl["free_running_exact"], 4),
        "bot25_control_ablated_exact": round(ev_bot_abl["free_running_exact"], 4),
        "causal_drop_target": round(drop_target, 4),
        "causal_drop_control": round(drop_control, 4),
        "causal_subspace_specificity": round(causal_specificity, 4),
        "z_ablated_exact": round(ev_z_abl["free_running_exact"], 4),
    }


def main() -> None:
    vocab = Vocabulary.build_default()
    device = torch.device("cpu")

    # Use conversational 5-domain benchmark (strictly separated train / dev / val / sealed)
    train_ds = [ex for ex in generate_conversational_dataset("train", 160, seed=1001) if ex.task_family != "math_conv"]
    dev_ds = [ex for ex in generate_conversational_dataset("dev_diag", 20, seed=2002) if ex.task_family != "math_conv"]
    val_ds = [ex for ex in generate_conversational_dataset("val_select", 25, seed=3003) if ex.task_family != "math_conv"]
    sealed_ds = [ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=True) if ex.task_family != "math_conv"]

    # Extract SVD basis from previously successful canonical checkpoint (for E4_extracted_geom)
    parent_path = ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"
    if not parent_path.exists():
        parent_path = ROOT / "checkpoints" / "chk02_canonical_ccsr.pt"
    parent_ckpt = torch.load(parent_path, map_location="cpu", weights_only=False)
    parent_m = CCCRNet(ModelConfig(**parent_ckpt["config"]), vocab).to(device)
    parent_m.load_state_dict(parent_ckpt["model_state_dict"])
    extracted_basis = extract_svd_basis(parent_m, dev_ds, vocab)
    print(f"Extracted SVD basis from {parent_path.name}: shape={tuple(extracted_basis.shape)}", flush=True)

    conditions = [
        ("E1_unrestricted", "unrestricted", 0.0, False),
        ("E2_random_geom", "random_geom", 0.0, False),
        ("E3_designed_math", "designed_math", 0.15, False),
        ("E4_extracted_geom", "extracted_geom", 0.10, False),
        ("E5_obs_triggered", "obs_triggered", 0.0, True),
        ("E6_network_discovered", "network_discovered", 0.30, False),
    ]

    dev_batch = collate_examples(dev_ds[:40], vocab, device)
    results: Dict[str, Any] = {"source_basis_checkpoint": parent_path.name, "conditions": {}}

    best_name, best_val, best_model, best_opt, best_cfg, best_ledger = None, -1.0, None, None, None, None

    for name, gmode, ortho_w, obs_trigger in conditions:
        print(f"\n=== Running Experiment E: {name} (geom_mode={gmode}) ===", flush=True)
        seed_everything(707)
        cfg = ModelConfig(
            arm="learned_ccsr",
            vocab_size=vocab.size,
            structural_end=vocab.structural_end,
            d_h=80,
            geom_mode=gmode,
            norm_aligned_readout=True,
            asymmetric_slot_alloc=True,
        )
        model = CCCRNet(cfg, vocab).to(device)
        if gmode == "extracted_geom":
            model.set_extracted_basis(extracted_basis)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3.5e-3, weight_decay=1e-4)
        ledger = ResourceLedger(experiment_id=f"exp_e_{name}")
        ledger.model_stats = count_parameters(model)
        ledger.start_timer()
        rng = random.Random(808)

        cur_ortho = ortho_w
        triggered_step = None
        curve = []

        for step in range(1, 401):
            mb = sample_minibatch(train_ds, 32, rng)
            b = collate_examples(mb, vocab, device)
            m = train_with_optional_equivariance(model, opt, b, value_weight=2.0, ortho_weight=cur_ortho, use_equivariance=True)
            ledger.gradient_updates += 1
            ledger.training_examples += len(mb)

            if step % 100 == 0:
                gconf = measure_gradient_conflict(model, dev_batch)
                val_ev = evaluate_free_running(model, val_ds, vocab)
                U = F.normalize(model.mode_U.detach().reshape(model.R, -1), dim=-1, eps=1e-6)
                gram = (U @ U.t()).abs()
                gram.fill_diagonal_(0.0)
                ov = float(gram.sum().item() / max(1, model.R * (model.R - 1)))

                if obs_trigger and triggered_step is None and (ov > 0.12 or gconf["prefix_value_grad_cos"] < 0.10):
                    model.set_orthogonal_mode_masks(True)
                    cur_ortho = 0.20
                    triggered_step = step
                    print(f"   -> [OBS-TRIGGERED @ step {step}] overlap={ov:.3f}, gcos={gconf['prefix_value_grad_cos']:+.3f} => activated orthogonal masks + ortho_reg=0.20", flush=True)

                curve.append({
                    "step": step,
                    "loss": round(m["total_loss"], 4),
                    "val_exact": round(val_ev["free_running_exact"], 4),
                    "grad_cos": round(gconf["prefix_value_grad_cos"], 4),
                    "overlap": round(ov, 4),
                })
                print(
                    f"  [{name:22s}] step={step:3d} loss={m['total_loss']:.3f} val_ex={val_ev['free_running_exact']:.3f} "
                    f"gcos={gconf['prefix_value_grad_cos']:+.3f} overlap={ov:.3f}",
                    flush=True,
                )

        ledger.stop_timer()
        val_m = measure_geometry_and_causal_use(model, val_ds, vocab)
        sealed_m = measure_geometry_and_causal_use(model, sealed_ds, vocab)
        results["conditions"][name] = {
            "geom_mode": gmode,
            "triggered_step": triggered_step,
            "curve": curve,
            "val_select": val_m,
            "sealed_qual": sealed_m,
            "resource_ledger": ledger.to_dict(),
        }
        print(
            f"  SEALED {name:22s}: exact={sealed_m['free_running_exact']:.3f} rank={sealed_m['effective_rank']:.1f} "
            f"overlap={sealed_m['mode_subspace_overlap']:.3f} causal_spec={sealed_m['causal_subspace_specificity']:+.3f} "
            f"(topAbl={sealed_m['top25_subspace_ablated_exact']:.3f} vs botAbl={sealed_m['bot25_control_ablated_exact']:.3f})",
            flush=True,
        )

        if val_m["free_running_exact"] > best_val:
            best_val = val_m["free_running_exact"]
            best_name = name
            best_model = model
            best_opt = opt
            best_cfg = cfg
            best_ledger = ledger

    results["best_by_val_select"] = best_name
    if best_model is not None:
        sha5 = save_checkpoint(
            ROOT / "checkpoints" / "chk05_best_geometry.pt",
            best_model,
            best_opt,
            best_cfg.__dict__,
            {
                "lineage": "CIE-GLM01",
                "step": 5,
                "stage": f"exp_e_{best_name}",
                "parent_checkpoint": parent_path.name,
            },
            results["conditions"][best_name]["sealed_qual"],
            best_ledger,
        )
        results["chk05_sha256"] = sha5

    (ROOT / "results" / "exp_e_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved Exp E results cleanly!")


if __name__ == "__main__":
    main()
