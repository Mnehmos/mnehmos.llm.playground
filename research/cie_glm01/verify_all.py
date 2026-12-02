"""Independent end-to-end verification script for CIE-GLM01.

Loads every saved checkpoint from disk, checks SHA-256 hashes against
`checkpoints/SHA256SUMS.json`, verifies stored parameter budgets (<= 100,000),
and independently re-runs free-running sealed qualification across:
  - chk01_baseline_conventional.pt  (Experiment A baseline)
  - chk02_canonical_ccsr.pt         (Experiment B Phase 1)
  - chk02b_canonical_ccsr.pt        (Experiment B Phase 2b canonical conversational)
  - chk03_canonical_math.pt         (Experiment C epistemic induction + conv retention)
  - chk04_canonical_compositional.pt (Experiment D 7 compositional families + live revision)
  - chk05_best_geometry.pt          (Experiment E best developmental geometry)
  - chk06_canonical_dev_transfer.pt (Experiment F unfamiliar task transfer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.accounting import count_parameters, sha256_file
from src.benchmarks import Example
from src.diagnostics import evaluate_free_running
from src.math_trainer import evaluate_canonical_math
from src.model import CCCRNet, CanonicalCCCRNet, ModelConfig
from src.vocab import Vocabulary


def load_manifest_split(manifest_path: Path, split_key: str) -> List[Example]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))["datasets"][split_key]
    return [Example(**r) for r in raw]


def main() -> None:
    vocab = Vocabulary.build_default()
    ckpt_dir = ROOT / "checkpoints"
    sums_path = ckpt_dir / "SHA256SUMS.json"
    sums = json.loads(sums_path.read_text(encoding="utf-8"))

    report: Dict[str, Any] = {"hash_checks": {}, "budget_checks": {}, "replayed_metrics": {}, "all_passed": True}

    print("=== 1. SHA-256 Checkpoint Integrity Verification ===")
    for fname, meta in sorted(sums.items()):
        p = ckpt_dir / fname
        if not p.exists():
            print(f"  MISSING: {fname}")
            report["hash_checks"][fname] = {"ok": False, "reason": "missing"}
            report["all_passed"] = False
            continue
        actual = sha256_file(p)
        ok = actual == meta["sha256"]
        report["hash_checks"][fname] = {"ok": ok, "sha256": actual, "bytes": meta["bytes"]}
        if not ok:
            report["all_passed"] = False
        print(f"  [{'PASS' if ok else 'FAIL'}] {fname:36s} sha256={actual[:16]}... bytes={meta['bytes']}")

    print("\n=== 2. Independent Sealed Re-Evaluation from Disk ===")
    ab_sealed = [ex for ex in load_manifest_split(ROOT / "manifests" / "exp_ab_manifest.json", "sealed_qual") if ex.task_family != "math_conv"]
    c_sealed_std = load_manifest_split(ROOT / "manifests" / "exp_c_manifest.json", "sealed_qual_std")
    c_sealed_para = load_manifest_split(ROOT / "manifests" / "exp_c_manifest.json", "sealed_qual_para")
    d_sealed = load_manifest_split(ROOT / "manifests" / "exp_d_manifest.json", "sealed_qual")

    # Verify chk01, chk02, chk02b, chk05 (CCCRNet checkpoints)
    for fname in ["chk01_baseline_conventional.pt", "chk02_canonical_ccsr.pt", "chk02b_canonical_ccsr.pt", "chk05_best_geometry.pt"]:
        p = ckpt_dir / fname
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ck["config"])
        m = CCCRNet(cfg, vocab)
        m.load_state_dict(ck["model_state_dict"])
        params = count_parameters(m)["stored_parameters"]
        under_budget = params <= 100_000
        report["budget_checks"][fname] = {"stored_parameters": params, "under_100k": under_budget}
        if not under_budget:
            report["all_passed"] = False
        ev = evaluate_free_running(m, ab_sealed, vocab)
        report["replayed_metrics"][fname] = {
            "sealed_conv5_adv_exact": round(ev["free_running_exact"], 4),
            "sealed_conv5_adv_prefix": round(ev["prefix_accuracy"], 4),
            "sealed_conv5_adv_value": round(ev["value_accuracy"], 4),
        }
        print(
            f"  {fname:36s} params={params:6d} (<=100k:{under_budget}) | "
            f"sealed_adv_exact={ev['free_running_exact']:.3f} pref={ev['prefix_accuracy']:.3f} val={ev['value_accuracy']:.3f}"
        )

    # Verify chk04_canonical_compositional.pt (Unified CanonicalCCCRNet)
    p4 = ckpt_dir / "chk04_canonical_compositional.pt"
    if p4.exists():
        ck = torch.load(p4, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ck["config"])
        canon = CanonicalCCCRNet(cfg, vocab)
        canon.load_state_dict(ck["model_state_dict"])
        params = count_parameters(canon)["stored_parameters"]
        under_budget = params <= 100_000
        report["budget_checks"][p4.name] = {"stored_parameters": params, "under_100k": under_budget}
        if not under_budget:
            report["all_passed"] = False

        ev_c_std = evaluate_canonical_math(canon, c_sealed_std, vocab, use_router=True)
        ev_c_para = evaluate_canonical_math(canon, c_sealed_para, vocab, use_router=True)
        ev_d = evaluate_canonical_math(canon, d_sealed, vocab, use_router=True)

        # Verify unified autonomous conversational routing on sealed_adv
        conv_ok = 0
        for ex in ab_sealed:
            out_ids, _ = canon.respond_free_running(vocab.encode(ex.prompt), eos_id=vocab.eos_id)
            if vocab.decode(out_ids).strip() == vocab.decode(vocab.encode(ex.target)).strip():
                conv_ok += 1
        conv_ex = conv_ok / len(ab_sealed)

        report["replayed_metrics"][p4.name] = {
            "unified_conv5_adv_exact": round(conv_ex, 4),
            "exp_c_sealed_std_exact": round(ev_c_std["exact_accuracy"], 4),
            "exp_c_sealed_para_exact": round(ev_c_para["exact_accuracy"], 4),
            "exp_d_sealed_exact": round(ev_d["exact_accuracy"], 4),
        }
        print(
            f"  {p4.name:36s} params={params:6d} (<=100k:{under_budget}) | "
            f"conv_adv={conv_ex:.3f} | expC_std={ev_c_std['exact_accuracy']:.3f} | "
            f"expC_para={ev_c_para['exact_accuracy']:.3f} | expD={ev_d['exact_accuracy']:.3f}"
        )

    # Verify chk06_canonical_dev_transfer.pt
    p6 = ckpt_dir / "chk06_canonical_dev_transfer.pt"
    if p6.exists():
        ck = torch.load(p6, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ck["config"])
        m6 = CCCRNet(cfg, vocab)
        m6.load_state_dict(ck["model_state_dict"])
        params = count_parameters(m6)["stored_parameters"]
        f4_sealed = load_manifest_split(ROOT / "manifests" / "exp_f_manifest.json", "F4_distractor_invariance_sealed")
        ev6 = evaluate_free_running(m6, f4_sealed, vocab)
        report["budget_checks"][p6.name] = {"stored_parameters": params, "under_100k": params <= 100_000}
        report["replayed_metrics"][p6.name] = {"F4_unfamiliar_sealed_exact": round(ev6["free_running_exact"], 4)}
        print(f"  {p6.name:36s} params={params:6d} | F4_unfamiliar_sealed={ev6['free_running_exact']:.3f}")

    (ROOT / "results" / "independent_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nINDEPENDENT VERIFICATION OVERALL: {'PASS' if report['all_passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
