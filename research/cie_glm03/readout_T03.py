"""GLM-URD06-T03 readout: registered metrics for the auxiliary-loss ablation and the time course.

Computed strictly as registered in registries/GLM-URD06-T03_phrasing_binding.json:
  PRIMARY_1  teacher-forced top-1 at the concept slot under the trained phrasing 'Explain what a/an X is.' (16)
  PRIMARY_2  nearest-centroid decoding of concept identity from h_sem at the slot, 'Define' -> 'Explain'
  secondary  'Define' and untrained 'What is a/an X?' slot top-1, free-running on the trained prompts,
             prompt-end linear decoding, incumbent and F3 paired retention, gate and cosine diagnostics,
             AdamW anisotropy over all trainable entries and over live entries only

This file writes script output only. Interpretation lives in the discovery ledger.
Measurement functions are imported from verify_ledger_claims.py so the definitions cannot drift.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import verify_ledger_claims as V  # noqa: E402  (sets up sys.path for src and glm02_core)
from glm02_core.neon_mechanics import extract_adamw_diag_preconditioner_and_momentum  # noqa: E402

T_DEFINE = ("user: <W> a <W> . assistant:", "user: <W> an <W> . assistant:")
T_EXPLAIN = ("user: explain what a <W> is . assistant:", "user: explain what an <W> is . assistant:")
T_WHAT = ("user: what is a <W> ? assistant:", "user: what is an <W> ? assistant:")

ARM_CONTROL = "T01_fused (control, auxiliary weight 0.25)"
ARM_NOAUX = "T03_noaux (auxiliary weight 0)"
ARM_TIMECOURSE = "T03_timecourse (continuation of the control)"
ARMS: Dict[str, List[Tuple[int, str, float]]] = {
    ARM_CONTROL: [(2, "lineages/T01_fused/checkpoints/dev_state_b02.pt", 0.25),
                  (3, "lineages/T01_fused/checkpoints/dev_state_b03.pt", 0.25),
                  (4, "lineages/T01_fused/checkpoints/dev_state_b04.pt", 0.25)],
    ARM_NOAUX: [(2, "lineages/T03_noaux/checkpoints/dev_state_b02.pt", 0.0),
                (3, "lineages/T03_noaux/checkpoints/dev_state_b03.pt", 0.0),
                (4, "lineages/T03_noaux/checkpoints/dev_state_b04.pt", 0.0)],
    ARM_TIMECOURSE: [(5, "lineages/T03_timecourse/checkpoints/dev_state_b05.pt", 0.25),
                     (6, "lineages/T03_timecourse/checkpoints/dev_state_b06.pt", 0.25),
                     (7, "lineages/T03_timecourse/checkpoints/dev_state_b07.pt", 0.25),
                     (8, "lineages/T03_timecourse/checkpoints/dev_state_b08.pt", 0.25)],
}
DOSSIER_OF = {"T01_fused": "lineages/T01_fused/supervision_boundaries.json",
              "T03_noaux": "lineages/T03_noaux/supervision_boundaries.json",
              "T03_timecourse": "lineages/T03_timecourse/supervision_boundaries.json"}
SLOT_KEYS = ("concept_slot_top1", "n", "mean_g_sem", "mean_cos_core_concept", "mean_cos_mread_concept",
             "mean_cos_sem_concept", "sem_only_top1", "top1_at_slot")


def dossier_retention(lineage: str, boundary: int) -> Dict[str, float]:
    row = next(r for r in json.loads((ROOT / DOSSIER_OF[lineage]).read_text(encoding="utf-8")) if r["boundary"] == boundary)
    return {"inc_val_paired_retention": row["inc_val_paired_retention"],
            "f3_val_paired_retention": row["f3_val_paired_retention"]}


def anisotropy(model, ck: Dict[str, Any], aux_weight: float) -> Dict[str, Any]:
    """max / median of the AdamW diagonal preconditioner, as the supervisor computes it, over all trainable
    entries and over entries with a defined gradient only. An entry that never received gradient has
    preconditioner 1 / eps, so dead parameters dominate the all-entries figure."""
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("core."))
    captured: Dict[str, Any] = {}
    orig = torch.autograd.grad

    def spy(loss, params, **kw):
        g = orig(loss, params, **kw)
        captured["pairs"] = list(zip(params, g))
        return g

    torch.autograd.grad = spy  # type: ignore[assignment]
    try:
        V.sg.compute_modular_grad(model, V.first_minibatch_of_boundary_2(), V.VOCAB, V.DEVICE, anlu_aux_weight=aux_weight)
    finally:
        torch.autograd.grad = orig  # type: ignore[assignment]
    pairs = captured["pairs"]
    params = [p for p, _ in pairs]
    live = torch.cat([torch.full_like(p.reshape(-1), float(g is not None)) for p, g in pairs]).bool()
    opt = torch.optim.AdamW(params, lr=1e-3)
    opt.load_state_dict(ck["optimizer_state_dict"])
    m_inv, _, _ = extract_adamw_diag_preconditioner_and_momentum(opt, params)
    ratio = lambda x: round(float(x.max() / max(float(x.median()), 1e-8)), 2)  # noqa: E731
    return {"all_trainable_entries": ratio(m_inv), "live_entries_only": ratio(m_inv[live]),
            "dead_entries": int((~live).sum()), "tracked_entries": int(live.numel())}


def evaluate(lineage: str, rel: str, aux_weight: float, boundary: int) -> Dict[str, Any]:
    model, ck = V.load_model(rel)
    tr_def, dv_def = V.fam(V.TRAIN, "G2_define"), V.fam(V.DEVINS, "G2_define")
    rec = V.ReadoutRecorder(model)
    e_tr, e_dv = V.evaluate_set(model, rec, tr_def), V.evaluate_set(model, rec, dv_def)
    rows_tr = V.slot_rows(model, rec, tr_def)
    rec.restore()

    def top(block: Dict[str, Any], pair: Sequence[str]) -> int:
        return int(sum(block[t]["concept_slot_top1"] for t in pair))

    def rows_of(pair: Sequence[str]) -> List[Dict[str, Any]]:
        return [r for r in rows_tr if r["template"] in pair]

    def stack(rows: List[Dict[str, Any]], key: str) -> torch.Tensor:
        return torch.stack([r[key] for r in rows])

    d_rows, x_rows = rows_of(T_DEFINE), rows_of(T_EXPLAIN)
    decode = V.centroid_transfer(stack(d_rows, "_h_sem"), [r["concept"] for r in d_rows],
                                 stack(x_rows, "_h_sem"), [r["concept"] for r in x_rows])
    g2_train = [e for e in V.TRAIN if e.task_family.startswith("G2_") and e.meta.get("concept")]
    X, ys, folds = V.prompt_end_states(model, g2_train)
    gens = []
    for ex in tr_def:
        if ex.prompt.startswith("User: Explain"):
            gen, _ = model.generate_free_running(V.VOCAB.encode(ex.prompt), eos_id=V.VOCAB.eos_id, max_new_tokens=24)
            gens.append({"prompt": ex.prompt, "gen": V.VOCAB.decode(gen).strip()})
    per_template = {t: {k: s[k] for k in SLOT_KEYS if k in s}
                    for block in (e_tr["by_prompt_template"], e_dv["by_prompt_template"]) for t, s in block.items()}
    return {
        "file": rel,
        "module_updates": ck["cum_cost"]["total_updates"] - 25,
        "stored_parameters": ck["param_accounting"]["stored_parameters"],
        "PRIMARY_1_explain_slot_top1_of_16": top(e_tr["by_prompt_template"], T_EXPLAIN),
        "PRIMARY_2_slot_decodability_define_to_explain": decode,
        "define_slot_top1_of_16": top(e_tr["by_prompt_template"], T_DEFINE),
        "untrained_what_slot_top1_of_16": top(e_dv["by_prompt_template"], T_WHAT),
        "free_running_trained_32": {k: e_tr["free_running"][k] for k in ("exact", "token_f1", "n_binding", "n")},
        "free_running_untrained_16": {k: e_dv["free_running"][k] for k in ("exact", "token_f1", "n_binding", "n")},
        "teacher_forced_trained_32": e_tr["teacher_forced"],
        "prompt_end_leave_one_family_out_h_sem": V.loro_ridge(X["h_sem"], ys, folds),
        "retention": dossier_retention(lineage, boundary),
        "adamw_anisotropy": anisotropy(model, ck, aux_weight),
        "per_prompt_template": per_template,
        "explain_generations": gens[:4],
    }


def main() -> None:
    results: Dict[str, Any] = {"registry_id": "GLM-URD06-T03", "arms": {}}
    for arm, specs in ARMS.items():
        lineage = arm.split(" ")[0]
        results["arms"][arm] = {}
        for boundary, rel, aux in specs:
            m = evaluate(lineage, rel, aux, boundary)
            results["arms"][arm][f"boundary_{boundary:02d}"] = m
            fr = m["free_running_trained_32"]
            print(f"  {arm[:38]:38s} B0{boundary} updates={m['module_updates']:3d} | PRIMARY_1 Explain={m['PRIMARY_1_explain_slot_top1_of_16']:2d}/16 "
                  f"PRIMARY_2 decode={m['PRIMARY_2_slot_decodability_define_to_explain']['acc']:.3f} | Define={m['define_slot_top1_of_16']:2d}/16 "
                  f"What={m['untrained_what_slot_top1_of_16']:2d}/16 | free-run bind={fr['n_binding']}/32 exact={fr['exact']} "
                  f"| inc_ret={m['retention']['inc_val_paired_retention']} | aniso all/live={m['adamw_anisotropy']['all_trainable_entries']}/{m['adamw_anisotropy']['live_entries_only']}",
                  flush=True)

    a = results["arms"][ARM_NOAUX]["boundary_04"]
    c = results["arms"][ARM_CONTROL]["boundary_04"]
    gain1 = a["PRIMARY_1_explain_slot_top1_of_16"] - c["PRIMARY_1_explain_slot_top1_of_16"]
    gain2 = round(a["PRIMARY_2_slot_decodability_define_to_explain"]["acc"]
                  - c["PRIMARY_2_slot_decodability_define_to_explain"]["acc"], 4)
    ret_ok = a["retention"]["inc_val_paired_retention"] >= 0.95
    verdict_a = ("H_A_SUPPORTED" if (gain1 >= 4 and gain2 >= 0.125 - 1e-9 and ret_ok)
                 else ("H_A_NOT_SUPPORTED" if (gain1 < 4 and gain2 < 0.125 - 1e-9) else "INCONCLUSIVE"))
    tc = results["arms"][ARM_TIMECOURSE]
    explain_by_b = {b: tc[b]["PRIMARY_1_explain_slot_top1_of_16"] for b in tc}
    define_by_b = {b: tc[b]["define_slot_top1_of_16"] for b in tc}
    verdict_b = ("H_B_SUPPORTED" if any(e >= 8 and d >= 12 for e, d in zip(explain_by_b.values(), define_by_b.values()))
                 else ("H_B_NOT_SUPPORTED" if all(e <= 3 for e in explain_by_b.values()) and all(d >= 12 for d in define_by_b.values())
                       else "INCONCLUSIVE"))
    results["decision"] = {
        "rules": "registries/GLM-URD06-T03_phrasing_binding.json, applied as registered",
        "T03_noaux_at_75_module_updates": {"PRIMARY_1_gain_over_control": gain1, "PRIMARY_2_gain_over_control": gain2,
                                           "retention_ok": ret_ok, "verdict": verdict_a},
        "T03_timecourse_through_175_module_updates": {"explain_top1_of_16_by_boundary": explain_by_b,
                                                      "define_top1_of_16_by_boundary": define_by_b, "verdict": verdict_b},
    }
    (ROOT / "results" / "GLM-URD06-T03_phrasing_binding.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nPRE-REGISTERED DECISIONS:")
    print(json.dumps(results["decision"], indent=1))


if __name__ == "__main__":
    main()
