"""PersistentModularCCCRNet: Single persistent network supporting function-preserving modular growth.

Starts with ZERO additions (exact 78,083-parameter `glm02_chk01_exp1_verified_preserv.pt`).
Supports on-demand, zero-perturbation insertion of small, justified computational modules strictly
within the 100,000-parameter budget. At insertion the incumbent logits change only by float32
re-normalization rounding (max |delta logit| 3.81e-06 = 2^-18 on a 64-example incumbent batch).

  1. M1_RecurrentSemanticCell + ANLU-R Aux Head (11,128 params):
       Parallel recurrent semantic pathway `h_sem(t+1) = GRUCell(x(t), h_sem(t))` (`d_sem = 40`).
       Motivated by the finding that the incumbent core's hidden state barely depends on the concept
       word (||dh_core("lantern" vs "kettle")|| = 0.071, 0.76% of ||h||, measured on the clean parent).
       `h_sem` is a parallel state; it never feeds the core's O(d_e)-equivariant workspace.
       Paired with a training-only ANLU-R auxiliary functional-type head (`Linear(40, 8)`, unused at inference).

  2. M2_SemanticReadoutBridge + Context Gate `sem_gate` (10,549 params, fused wiring, hidden 36):
       Zero-init semantic readout `M2([h_sem; h_core; z; m_read; x_prev]) -> d_e` (`fc2.weight = 0` at insertion)
       blended with the incumbent output by a learned gate `g_sem = sigmoid(sem_gate([h_sem; h_core; z]))`.
       Total fused network with autoregressive feedback: 78,083 + 21,677 = 99,760 params (factorized: 99,887).

What this does and does not establish (see registries/GLM-URD06-L01_discovery_ledger.json):
  * Preservation of the incumbent under module-only training is qualified.
  * Concept-token binding at the definition's concept slot is produced by the incumbent core's own
    identifier retrieval, and only for the phrasing where that retrieval works ("Define a X.").
    The semantic pathway supplies the definition template, not the concept binding.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GLM01_ROOT = Path(__file__).resolve().parents[2] / "cie_glm01"
if str(GLM01_ROOT) not in sys.path:
    sys.path.insert(0, str(GLM01_ROOT))

from src.model import CCCRNet, ModelConfig
from src.vocab import Vocabulary


@dataclass
class ModularConfig:
    core_cfg: Dict[str, Any]
    has_m1_semantic_cell: bool = False
    d_sem: int = 40
    has_m1_anlu_aux_head: bool = False
    has_m2_semantic_readout: bool = False
    m2_hidden: int = 36
    # Autoregressive output feedback into M2 (Boundary 5 diagnosis: a prompt-only h_sem cannot
    # by itself drive an 11-token definition; x_prev supplies positional/sequential context).
    # False = matched no-feedback control (hidden=40). True = hidden=36 so total <= 100,000 params.
    m2_autoregressive_feedback: bool = True
    # FACTORIZED vs FUSED readout wiring (GLM-URD06-T01). Fused = coupled joint context (control).
    m2_factorized: bool = False


class SemanticReadoutBridge(nn.Module):
    """M2: Zero-perturbation semantic output-consumer for multi-token conceptual generation.

    Two wirings, selected by `factorized`:

    FUSED (coupled joint context) —
        fc2(GELU(fc1([h_core; z; m_read; h_sem; x_prev])))
    FACTORIZED (cross-agent transfer of NEON12 `neon12_factorized_context_g2_exact`) —
        W_c(GELU(fc_c(h_sem)))  +  W_s(GELU(fc_s([h_core; z; m_read; x_prev])))
    The concept code `h_sem` and the sequential/autoregressive signal enter as SEPARATE additive
    factors instead of one fused vector, so the readout cannot learn a coupling between
    "which concept" and "where in the sequence" that only holds for seen combinations.

    Both output projections are zero-initialized => exact zero step-0 perturbation while keeping a
    strictly nonzero acquisition gradient (NEON Theorem 7.3b asymmetric slot, NOT 7.3a deadlock).
    """

    def __init__(self, d_in: int, d_e: int, hidden: int = 36, d_prev: int = 0, factorized: bool = False, d_sem: int = 0):
        super().__init__()
        self.factorized = factorized
        self.d_sem = d_sem
        self.fc2 = nn.Linear(hidden, d_e, bias=False)
        if factorized:
            # Split the same hidden budget across the two factors so total params stay matched.
            h_c = max(8, hidden // 3)
            h_s = max(8, hidden - h_c)
            self.fc_c = nn.Linear(d_sem, h_c)
            self.fc_s = nn.Linear(d_in - d_sem + d_prev, h_s)
            self.w_c = nn.Linear(h_c, d_e, bias=False)
            self.w_s = nn.Linear(h_s, d_e, bias=False)
            nn.init.xavier_uniform_(self.fc_c.weight, gain=1.0)
            nn.init.xavier_uniform_(self.fc_s.weight, gain=1.0)
            nn.init.constant_(self.fc_c.bias, 0.1)
            nn.init.constant_(self.fc_s.bias, 0.1)
            nn.init.zeros_(self.w_c.weight)
            nn.init.zeros_(self.w_s.weight)
        else:
            self.fc1 = nn.Linear(d_in + d_prev, hidden)
            nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
            nn.init.constant_(self.fc1.bias, 0.1)
        nn.init.zeros_(self.fc2.weight)  # EXACT ZERO step-0 perturbation!

    def forward(self, feat: torch.Tensor, x_prev: Optional[torch.Tensor] = None, h_sem: Optional[torch.Tensor] = None) -> torch.Tensor:
        # `h_sem` is passed explicitly (never sliced positionally) so the concept factor is unambiguous.
        if self.factorized:
            if x_prev is not None:
                feat = torch.cat([feat, x_prev], dim=-1)
            assert h_sem is not None, "factorized readout requires the concept code h_sem"
            return self.w_c(F.gelu(self.fc_c(h_sem))) + self.w_s(F.gelu(self.fc_s(feat)))
        if x_prev is not None:
            feat = torch.cat([feat, x_prev], dim=-1)
        return self.fc2(F.gelu(self.fc1(feat)))

    def output_projection_parameters(self) -> List[nn.Parameter]:
        if self.factorized:
            return [self.w_c.weight, self.w_s.weight]
        return [self.fc2.weight]


class PersistentModularCCCRNet(nn.Module):
    """Single canonical persistent network for CIE-GLM03 (strictly <= 100,000 stored params)."""

    def __init__(self, mod_cfg: ModularConfig, vocab: Vocabulary):
        super().__init__()
        self.mod_cfg = mod_cfg
        self.core = CCCRNet(ModelConfig(**mod_cfg.core_cfg), vocab)
        self.d_e = self.core.d_e
        self.d_h = self.core.d_h
        self.d_z = self.core.d_z
        self.d_sem = mod_cfg.d_sem

        self.m1_sem_gru: Optional[nn.GRUCell] = None
        self.m1_anlu_head: Optional[nn.Linear] = None
        self.m2_readout: Optional[SemanticReadoutBridge] = None
        self.sem_gate: Optional[nn.Linear] = None

        if mod_cfg.has_m1_semantic_cell:
            self._build_m1(mod_cfg.d_sem, mod_cfg.has_m1_anlu_aux_head)
        if mod_cfg.has_m2_semantic_readout:
            self._build_m2(mod_cfg.m2_hidden)

    def _ensure_sem_gate(self) -> None:
        if self.sem_gate is None:
            in_d = self.d_h + self.d_z + (self.d_sem if self.m1_sem_gru is not None else 0)
            self.sem_gate = nn.Linear(in_d, 1)
            nn.init.zeros_(self.sem_gate.weight)
            nn.init.constant_(self.sem_gate.bias, -2.0)

    def _build_m1(self, d_sem: int, with_anlu_head: bool) -> None:
        self.d_sem = d_sem
        self.m1_sem_gru = nn.GRUCell(self.d_e, d_sem)
        if with_anlu_head:
            self.m1_anlu_head = nn.Linear(d_sem, 8)

    def _build_m2(self, hidden: int) -> None:
        d_in = self.d_h + self.d_z + self.core.d_v + (self.d_sem if self.m1_sem_gru is not None else 0)
        d_prev = self.d_e if self.mod_cfg.m2_autoregressive_feedback else 0
        self.m2_readout = SemanticReadoutBridge(
            d_in, self.d_e, hidden=hidden, d_prev=d_prev,
            factorized=self.mod_cfg.m2_factorized, d_sem=self.d_sem,
        )
        self._ensure_sem_gate()

    def insert_semantic_modules(
        self,
        d_sem: int = 40,
        m2_hidden: int = 36,
        with_anlu_head: bool = True,
        autoregressive_feedback: bool = True,
        factorized: bool = False,
    ) -> Dict[str, int]:
        """Function-preserving insertion of M1_RecurrentSemanticCell + M2_SemanticReadoutBridge + sem_gate.

        `autoregressive_feedback=True` feeds the previous output embedding back into M2.
        `factorized=True` wires M2 as separate concept/sequence factors (GLM-URD06-T01 intervention);
        `False` is the fused coupled-joint-context control. Both leave incumbent logits unchanged.
        """
        added: Dict[str, int] = {}
        self.mod_cfg.m2_autoregressive_feedback = autoregressive_feedback
        self.mod_cfg.m2_factorized = factorized
        if self.m1_sem_gru is None:
            self.mod_cfg.has_m1_semantic_cell = True
            self.mod_cfg.d_sem = d_sem
            self.mod_cfg.has_m1_anlu_aux_head = with_anlu_head
            self._build_m1(d_sem, with_anlu_head)
            added["M1_RecurrentSemanticCell"] = sum(p.numel() for p in self.m1_sem_gru.parameters())
            if self.m1_anlu_head is not None:
                added["M1_ANLU_AuxHead"] = sum(p.numel() for p in self.m1_anlu_head.parameters())
        if self.m2_readout is None:
            self.mod_cfg.has_m2_semantic_readout = True
            self.mod_cfg.m2_hidden = m2_hidden
            self._build_m2(m2_hidden)
            added["M2_SemanticReadoutBridge"] = sum(p.numel() for p in self.m2_readout.parameters())
            added["M2_SemGate"] = sum(p.numel() for p in self.sem_gate.parameters())
        return added

    def workspace_storage_floats(self) -> int:
        return self.core.workspace_storage_floats() + (self.d_sem if self.m1_sem_gru is not None else 0)

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        st = self.core.init_state(batch_size, device)
        if self.m1_sem_gru is not None:
            st["h_sem"] = torch.zeros(batch_size, self.d_sem, device=device)
        return st

    def step(
        self,
        x_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        tok_id: Optional[torch.Tensor] = None,
        ablate_m1: bool = False,
        ablate_m2: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        c = self.core
        h, z = state["h"], state["z"]
        K, V, u = state["K"], state["V"], state["u"]
        ctrl_in = torch.cat([h, x_t, z], dim=-1)

        # 1. Core associative & syntactic recurrent step (100% intact incumbent mechanics!)
        alpha, new_phase = c._compute_routing(z, tok_id, state.get("prog_phase"))
        ctrl = c.mem_ctrl(ctrl_in)
        g_write = torch.sigmoid(ctrl[:, 0:1])
        g_overwrite = torch.sigmoid(ctrl[:, 1:2])
        g_copy = torch.sigmoid(ctrl[:, 2:3])
        g_mem_out = torch.sigmoid(ctrl[:, 3:4])
        beta_r = F.softplus(ctrl[:, 4:5]) + 1.5
        beta_m = F.softplus(ctrl[:, 5:6]) + 1.5

        q = F.normalize(c.mem_q(ctrl_in), dim=-1, eps=1e-6)
        K_norm = F.normalize(K, dim=-1, eps=1e-6)
        slot_active = (u > 1e-3).float()
        read_scores = beta_r * torch.bmm(K_norm, q.unsqueeze(-1)).squeeze(-1) + (slot_active - 1.0) * 1e4
        has_any = (slot_active.sum(dim=-1, keepdim=True) > 0).float()
        read_attn = F.softmax(read_scores, dim=-1) * has_any
        m_read = torch.bmm(read_attn.unsqueeze(1), V).squeeze(1)

        f_in = torch.cat([h, x_t, m_read], dim=-1)
        mid = torch.tanh(torch.einsum("bi,rki->brk", f_in, c.mode_V) + c.mode_bV.unsqueeze(0))
        deltas = torch.einsum("brk,rdk->brd", mid, c.mode_U) + c.mode_bU.unsqueeze(0)
        deltas = deltas * c.mode_subspace_mask.unsqueeze(0)
        delta_h = torch.einsum("br,brd->bd", alpha, deltas)
        gate = torch.sigmoid(c.res_gate(torch.cat([f_in, z], dim=-1)))
        h_next = c.h_norm(h + gate * delta_h)
        z_next = c.z_gru(h_next, z)

        k_w = F.normalize(c.mem_kw(ctrl_in), dim=-1, eps=1e-6)
        v_w = g_copy * x_t + (1.0 - g_copy) * c.mem_vw(ctrl_in)
        match_scores = beta_m * torch.bmm(K_norm, k_w.unsqueeze(-1)).squeeze(-1) + (slot_active - 1.0) * 1e4
        match_attn = F.softmax(match_scores, dim=-1) * has_any
        slot_idx = torch.arange(c.M, device=u.device, dtype=u.dtype).unsqueeze(0)
        free_attn = F.softmax(-50.0 * u - 3.5 * slot_idx, dim=-1)
        use_match = g_overwrite * has_any
        slot_w = use_match * match_attn + (1.0 - use_match) * free_attn
        eff_w = (g_write * slot_w).unsqueeze(-1)
        K_next = (1.0 - eff_w) * K + eff_w * k_w.unsqueeze(1)
        V_next = (1.0 - eff_w) * V + eff_w * v_w.unsqueeze(1)
        u_next = torch.clamp(u + g_write * slot_w, 0.0, 1.0)

        # 2. Parallel M1_RecurrentSemanticCell: preserves 100% unfiltered lexical identity!
        h_sem_next = None
        if self.m1_sem_gru is not None:
            if ablate_m1:
                h_sem_next = torch.zeros_like(state["h_sem"])
            else:
                h_sem_next = self.m1_sem_gru(x_t, state["h_sem"])

        # 3. Output readout: core incumbent output blended with context-gated M2 semantic readout!
        syntax_out = c.out_proj(torch.cat([h_next, z_next], dim=-1))
        m_dir = F.normalize(m_read, dim=-1, eps=1e-6)
        s_dir = F.normalize(syntax_out, dim=-1, eps=1e-6)
        core_out = g_mem_out * m_dir + (1.0 - g_mem_out) * s_dir

        g_sem_val = torch.zeros_like(g_mem_out)
        if self.m2_readout is not None and not ablate_m2:
            gate_in = torch.cat([h_next, z_next, h_sem_next], dim=-1) if h_sem_next is not None else torch.cat([h_next, z_next], dim=-1)
            if self.mod_cfg.m2_factorized:
                # Concept code (h_sem) and sequence/context ([h_core; z; m_read; x_prev]) as separate factors.
                seq_in = torch.cat([h_next, z_next, m_read], dim=-1)
            else:
                seq_in = torch.cat([h_next, z_next, m_read, h_sem_next], dim=-1) if h_sem_next is not None else torch.cat([h_next, z_next, m_read], dim=-1)
            g_sem_val = torch.sigmoid(self.sem_gate(gate_in))
            # Autoregressive feedback: `x_t` IS the previous output token's embedding at the current step,
            # identical in teacher-forced training and free-running generation (standard LM signal).
            use_fb = self.mod_cfg.m2_autoregressive_feedback
            sem_vec = self.m2_readout(seq_in, x_prev=x_t if use_fb else None, h_sem=h_sem_next)
            # ASYMMETRIC zero-perturbation blend (NEON Theorem 7.3b, not 7.3a):
            #   sem_vec == 0 exactly at insertion (fc2 = 0) => out_vec == core_out bit-for-bit,
            #   yet eff_sem = g_sem > 0 so grad_fc2 = g_sem * (dL/dout) * gelu(fc1(..))^T != 0.
            #   (A tanh(||sem_vec||) magnitude gate would be the doubly-zeroed deadlock: grad_fc2 == 0.)
            eff_sem = g_sem_val
            out_vec = (1.0 - eff_sem) * F.normalize(core_out, dim=-1, eps=1e-6) + eff_sem * sem_vec
        else:
            out_vec = core_out

        new_state = {"h": h_next, "z": z_next, "K": K_next, "V": V_next, "u": u_next}
        if new_phase is not None:
            new_state["prog_phase"] = new_phase
        if h_sem_next is not None:
            new_state["h_sem"] = h_sem_next
        diag = {
            "h": h_next,
            "z": z_next,
            "h_sem": h_sem_next,
            "alpha": alpha,
            "g_mem": g_mem_out,
            "g_sem": g_sem_val,
        }
        return out_vec, new_state, diag

    def forward_sequence(
        self,
        token_ids: torch.Tensor,
        return_anlu_logits: bool = False,
        ablate_m1: bool = False,
        ablate_m2: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, T = token_ids.shape
        device = token_ids.device
        emb_table = self.core.embed.all_embeddings()
        xs = emb_table[token_ids]
        state = self.init_state(B, device)

        outs: List[torch.Tensor] = []
        hsem_list: List[torch.Tensor] = []
        g_sems: List[torch.Tensor] = []
        hsem_final: List[torch.Tensor] = []
        for t in range(T):
            out_vec, state, diag = self.step(
                xs[:, t, :], state, tok_id=token_ids[:, t],
                ablate_m1=ablate_m1, ablate_m2=ablate_m2,
            )
            outs.append(out_vec)
            if return_anlu_logits and diag["h_sem"] is not None:
                hsem_list.append(diag["h_sem"])
            if diag["h_sem"] is not None:
                hsem_final.append(diag["h_sem"])   # keep per-step so caller can pick the last real token
            g_sems.append(diag["g_sem"])

        out_seq = torch.stack(outs, dim=1)
        logits = self.core.embed.logits_from_output(out_seq, emb_table)
        aux: Dict[str, Any] = {
            "final_state": state,
            "mean_g_sem": float(torch.stack(g_sems, dim=1).mean().item()),
        }
        if hsem_final:
            # [B, T, d_sem] per-step concept codes (enables a separation regularizer across concepts)
            aux["h_sem_seq"] = torch.stack(hsem_final, dim=1)
        if return_anlu_logits and self.m1_anlu_head is not None and hsem_list:
            aux["anlu_logits"] = self.m1_anlu_head(torch.stack(hsem_list, dim=1))
        return logits, aux

    @staticmethod
    def concept_separation_loss(h_sem: torch.Tensor, concept_ids: List[int], margin: float = 0.5) -> torch.Tensor:
        """GLM-URD06-T02: penalize cosine similarity between concept codes of DIFFERENT concepts.

        h_sem: [B, d_sem] concept codes at the last prompt token; concept_ids: concept index per row
        (-1 = not a single-concept item, skipped). Returns mean over distinct pairs of
        max(0, cos(h_i, h_j) - margin)^2. Zero parameters; only changes the loss.
        """
        idx = [i for i, c in enumerate(concept_ids) if c >= 0]
        if len(idx) < 2:
            return torch.zeros((), device=h_sem.device)
        H = F.normalize(h_sem[idx], dim=-1, eps=1e-6)
        C = H @ H.t()
        cid = torch.tensor([concept_ids[i] for i in idx], device=h_sem.device)
        diff = cid.unsqueeze(0) != cid.unsqueeze(1)
        off = C[diff]
        if off.numel() == 0:
            return torch.zeros((), device=h_sem.device)
        return F.relu(off - margin).pow(2).mean()

    @torch.no_grad()
    def generate_free_running(
        self,
        prompt_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 24,
        ablate_m1: bool = False,
        ablate_m2: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        device = next(self.parameters()).device
        emb_table = self.core.embed.all_embeddings()
        state = self.init_state(1, device)
        tok_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        xs = emb_table[tok_t]
        out_vec = None
        for t in range(len(prompt_ids)):
            out_vec, state, _ = self.step(
                xs[t : t + 1], state, tok_id=tok_t[t : t + 1],
                ablate_m1=ablate_m1, ablate_m2=ablate_m2,
            )

        generated: List[int] = []
        g_sems: List[float] = []
        for _ in range(max_new_tokens):
            logits = self.core.embed.logits_from_output(out_vec, emb_table)
            nid = int(logits.argmax(dim=-1).item())
            generated.append(nid)
            if nid == eos_id:
                break
            nt = torch.tensor([nid], dtype=torch.long, device=device)
            out_vec, state, diag = self.step(
                emb_table[nt], state, tok_id=nt,
                ablate_m1=ablate_m1, ablate_m2=ablate_m2,
            )
            g_sems.append(float(diag["g_sem"].item()))

        return generated, {"mean_gen_g_sem": sum(g_sems) / max(1, len(g_sems))}
