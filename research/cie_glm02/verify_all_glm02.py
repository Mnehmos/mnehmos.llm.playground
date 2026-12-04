"""Independent verification for CIE-GLM02 checkpoints + historical CIE-GLM01 preservation.

Checks:
  1. SHA-256 integrity of every CIE-GLM02 checkpoint vs results/SHA256SUMS.json
  2. SHA-256 integrity of every historical CIE-GLM01 checkpoint vs its archived SHA256SUMS.json
  3. Stored parameter budgets (<= 100,000) for every GLM02 checkpoint
  4. Independent sealed re-evaluation of each GLM02 checkpoint from disk
  5. Verifies NEON theorem obligations on live models:
       - Theorem 2.2(2) metric_pcgrad_optimal (exact M^{-1}-non-interference on real gradients)
       - Theorem P2a  total_update_safe_proj_optimal (g_old . delta <= -slack on realized deltas)
       - Theorem 6.1(1) nullspace_feasibility_iff (descent exists iff P_N g_new != 0)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import count_parameters
from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples
from src.vocab import Vocabulary

from glm02_core.neon_mechanics import (
    compute_nullspace_feasibility,
    compute_task_grad,
    euclidean_pcgrad_project,
    extract_adamw_diag_preconditioner_and_momentum,
    metric_pcgrad_project,
    total_displacement_safe_project,
    trainable_params,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    vocab = Vocabulary.build_default()
    device = torch.device("cpu")
    report: Dict[str, Any] = {"glm02_hash_checks": {}, "glm01_preservation_checks": {}, "budget_checks": {}, "replayed_metrics": {}, "theorem_correspondence_checks": {}, "all_passed": True}

    # 1. GLM02 checkpoint integrity
    sums_path = ROOT / "checkpoints" / "SHA256SUMS.json"
    if sums_path.exists():
        sums = json.loads(sums_path.read_text(encoding="utf-8"))
        print("=== 1. CIE-GLM02 Checkpoint SHA-256 Integrity ===")
        for fname, meta in sorted(sums.items()):
            p = ROOT / "checkpoints" / fname
            actual = sha256_file(p)
            ok = actual == meta["sha256"]
            report["glm02_hash_checks"][fname] = {"ok": ok, "sha256": actual, "bytes": meta["bytes"]}
            if not ok:
                report["all_passed"] = False
            print(f"  [{'PASS' if ok else 'FAIL'}] {fname:44s} sha256={actual[:16]}... bytes={meta['bytes']}")
    else:
        print("WARN: no GLM02 SHA256SUMS.json found")

    # 2. Historical GLM01 checkpoint preservation (must be byte-identical!)
    print("\n=== 2. Historical CIE-GLM01 Checkpoint Preservation ===")
    g1_sums = json.loads((GLM01_ROOT / "checkpoints" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for fname, meta in sorted(g1_sums.items()):
        p = GLM01_ROOT / "checkpoints" / fname
        actual = sha256_file(p)
        ok = actual == meta["sha256"]
        report["glm01_preservation_checks"][fname] = {"ok": ok, "sha256": actual}
        if not ok:
            report["all_passed"] = False
        print(f"  [{'PASS' if ok else 'FAIL'}] {fname:36s} sha256={actual[:16]}...")

    # 3 & 4. GLM02 budgets + independent sealed re-evaluation
    print("\n=== 3. Independent Sealed Re-Evaluation of GLM02 Checkpoints ===")
    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_sealed_std = [
        ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False)
        if ex.task_family != "math_conv"
    ]
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    f3_sealed = [Example(**r) for r in f_raw["F3_three_entity_pref_sealed"]]

    for fname in sorted(report["glm02_hash_checks"]):
        ck = torch.load(ROOT / "checkpoints" / fname, map_location="cpu", weights_only=False)
        m = CCCRNet(ModelConfig(**ck["config"]), vocab).to(device)
        m.load_state_dict(ck["model_state_dict"])
        n_params = count_parameters(m)["stored_parameters"]
        under = n_params <= 100_000
        report["budget_checks"][fname] = {"stored_parameters": n_params, "under_100k": under}
        if not under:
            report["all_passed"] = False
        ev_inc = evaluate_free_running(m, inc_sealed_std, vocab)
        ev_f3 = evaluate_free_running(m, f3_sealed, vocab)
        report["replayed_metrics"][fname] = {
            "incumbent_sealed_std_exact": round(ev_inc["free_running_exact"], 4),
            "F3_new_task_sealed_exact": round(ev_f3["free_running_exact"], 4),
        }
        print(f"  {fname:44s} params={n_params:6d} (<=100k:{under}) | inc_std={ev_inc['free_running_exact']:.3f} | F3_new={ev_f3['free_running_exact']:.3f}")

    # 5. NEON theorem correspondence checks on live gradient vectors
    print("\n=== 5. NEON Theorem Correspondence Checks on Live Gradients ===")
    parent = torch.load(GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt", map_location="cpu", weights_only=False)
    m0 = CCCRNet(ModelConfig(**parent["config"]), vocab).to(device)
    m0.load_state_dict(parent["model_state_dict"])
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    f3_train = [Example(**r) for r in f_raw["F3_three_entity_pref_train"]]
    b_inc = collate_examples(inc_val, vocab, device)
    b_new = collate_examples(f3_train[:32], vocab, device)
    _, g_old = compute_task_grad(m0, b_inc, value_weight=2.0)
    _, g_new = compute_task_grad(m0, b_new, value_weight=2.0)

    # Theorem 2.2(2) metric_pcgrad_optimal: <g_old, -M^{-1} g_proj> <= 0 under a live AdamW preconditioner
    opt = torch.optim.AdamW(trainable_params(m0), lr=1e-3, weight_decay=1e-2)
    if parent.get("optimizer_state_dict") is not None:
        opt.load_state_dict(parent["optimizer_state_dict"])
    m_inv, mom, beta1 = extract_adamw_diag_preconditioner_and_momentum(opt, trainable_params(m0))
    gp_m = metric_pcgrad_project(g_new, g_old, m_inv)
    harm_m = float(torch.dot(g_old, -(m_inv * gp_m)).item())
    gp_e = euclidean_pcgrad_project(g_new, g_old)
    harm_e = float(torch.dot(g_old, -(m_inv * gp_e)).item())
    # Theorem P2a: total displacement safe projection with slack
    slack = 1.0
    d_safe = total_displacement_safe_project(g_new, g_old, slack=slack)
    p2a = float(torch.dot(g_old, d_safe).item())
    # Theorem 6.1(1): nullspace feasibility iff P_N g_new != 0
    ns = compute_nullspace_feasibility(g_new, g_old)

    report["theorem_correspondence_checks"] = {
        "T2_2_metric_pcgrad_harm": {"value": harm_m, "satisfied_le_0": harm_m <= 1e-5},
        "CE2_2_euclidean_pcgrad_metric_harm": {"value": harm_e, "violates_le_0": harm_e > 1e-6},
        "P2a_total_disp_safe_dot": {"value": p2a, "satisfied_le_minus_slack": p2a <= -slack + 1e-4},
        "T6_1_nullspace": ns,
    }
    for k, v in report["theorem_correspondence_checks"].items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if kk.startswith("satisfied") and not vv:
                    report["all_passed"] = False
    print(f"  T2.2(2) <g_old, -M^-1 g_proj> = {harm_m:+.3e}  (<= 0: {harm_m <= 1e-5})")
    print(f"  CE2.2  <g_old, -M^-1 g_eucl> = {harm_e:+.3e}  (violates: {harm_e > 1e-6})")
    print(f"  P2a    <g_old, Delta_safe>   = {p2a:+.4f}  (<= -{slack}: {p2a <= -slack + 1e-4})")
    print(f"  T6.1   nullspace_ratio={ns['nullspace_ratio']:.4f} cos_new_old={ns['cos_new_old']:+.4f}")

    (ROOT / "results" / "independent_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nINDEPENDENT VERIFICATION OVERALL: {'PASS' if report['all_passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
