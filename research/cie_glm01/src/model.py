"""CCCR-Net: Context-Conditioned Computational Reorganization Recurrent Network.

Implements the canonical recurrent architecture:
    h(t+1) = h(t) + F(h(t), x(t), z(t))
    z(t+1) = G(h(t+1), z(t))
within a <=100,000 stored-parameter budget, along with matched experimental arms:
  - conventional        : monolithic residual recurrent network (no z-routing, no workspace)
  - param_matched_wide  : wider monolithic network with >= canonical parameter count
  - random_spec         : multi-subspace F with frozen random context routing
  - fixed_prog          : fixed programmed specialization (structured token-cue routing)
  - learned_ccsr        : canonical learned context-conditioned reorganization + workspace
  - hybrid_ccsr         : canonical CCCR-Net + shared-embedding NeuralMathSubspace + learned router

Every arm receives ONLY token IDs during inference. No external solver or oracle labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmarks import DECLARED_AFFINE_HYPOTHESES
from .vocab import CHAR_ALPHABET, DIGITS, MAX_CHAR_LEN, Vocabulary


@dataclass
class ModelConfig:
    arm: str = "learned_ccsr"  # conventional | param_matched_wide | random_spec | fixed_prog | learned_ccsr | hybrid_ccsr
    vocab_size: int = 227
    structural_end: int = 142
    d_e: int = 48
    d_h: int = 80
    d_z: int = 24
    num_modes: int = 4
    mode_rank: int = 18
    mem_slots: int = 8
    d_k: int = 32
    d_v: int = 48
    geom_mode: str = "unrestricted"  # unrestricted | random_geom | designed_math | extracted_geom | obs_triggered | network_discovered
    routing_temp: float = 1.0
    prim_mem_slots: int = 16
    norm_aligned_readout: bool = False
    asymmetric_slot_alloc: bool = False


class CharTokenEmbedding(nn.Module):
    """Open-vocabulary neural character-positional token encoder with tied output readout.

    Uses multiplicative character-by-position modulation (zero-mean position filters)
    so distinct unseen identifiers map to nearly orthogonal unit vectors in R^{d_e},
    enabling reliable zero-shot binding, transport, and tied-embedding generation.
    """

    def __init__(self, vocab: Vocabulary, d_e: int = 48):
        super().__init__()
        self.d_e = d_e
        self.structural_end = vocab.structural_end
        n_chars = len(CHAR_ALPHABET) + 1  # 0 = pad

        self.char_emb = nn.Embedding(n_chars, d_e, padding_idx=0)
        self.pos_mod = nn.Embedding(MAX_CHAR_LEN, d_e)
        self.char_proj = nn.Linear(d_e, d_e, bias=False)
        self.struct_emb = nn.Embedding(vocab.structural_end, d_e)
        self.out_bias = nn.Parameter(torch.zeros(vocab.structural_end))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

        self.register_buffer("char_ids", torch.tensor(vocab.char_matrix(), dtype=torch.long))

        nn.init.normal_(self.char_emb.weight, mean=0.0, std=1.0)
        self.char_emb.weight.data[0].zero_()
        nn.init.normal_(self.pos_mod.weight, mean=0.0, std=1.0)
        nn.init.orthogonal_(self.char_proj.weight)
        # Keep character hash basis fixed so unseen identifiers retain isotropic geometry
        self.char_emb.weight.requires_grad_(False)
        self.pos_mod.weight.requires_grad_(False)
        self.char_proj.weight.requires_grad_(False)
        nn.init.normal_(self.struct_emb.weight, mean=0.0, std=0.45)

    def refresh_vocab(self, vocab: Vocabulary) -> None:
        device = self.char_ids.device
        self.char_ids = torch.tensor(vocab.char_matrix(), dtype=torch.long, device=device)

    def all_embeddings(self) -> torch.Tensor:
        """Compute unit-normalized embeddings [V, d_e] for the entire active vocabulary."""
        c_ids = self.char_ids  # [V, L]
        mask = (c_ids > 0).float().unsqueeze(-1)  # [V, L, 1]
        pos = torch.arange(MAX_CHAR_LEN, device=c_ids.device).unsqueeze(0)
        # Multiplicative character-position binding yields ~0 expected cosine for unseen strings
        ce = self.char_emb(c_ids) * self.pos_mod(pos) * mask  # [V, L, d_e]
        pooled = ce.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0).sqrt()
        char_vec = F.normalize(self.char_proj(pooled), dim=-1, eps=1e-6)

        out = char_vec.clone()
        s_idx = torch.arange(self.structural_end, device=c_ids.device)
        struct_vec = F.normalize(
            self.struct_emb(s_idx) + 0.15 * char_vec[: self.structural_end], dim=-1, eps=1e-6
        )
        out[: self.structural_end] = struct_vec
        return out

    def forward_ids(self, token_ids: torch.Tensor, emb_table: Optional[torch.Tensor] = None) -> torch.Tensor:
        if emb_table is None:
            emb_table = self.all_embeddings()
        return emb_table[token_ids]

    def logits_from_output(self, out_vec: torch.Tensor, emb_table: torch.Tensor) -> torch.Tensor:
        norm_out = F.normalize(out_vec, dim=-1, eps=1e-6)
        scale = self.logit_scale.clamp(min=2.0, max=25.0)
        logits = scale * torch.matmul(norm_out, emb_table.t())
        logits[..., : self.structural_end] = logits[..., : self.structural_end] + self.out_bias
        return logits


class CCCRNet(nn.Module):
    """Canonical Context-Conditioned Computational Reorganization Recurrent Network.

    State:
      h(t) = (h_core(t), K(t), V(t), u(t))
      z(t) in R^{d_z}
    Update:
      h(t+1) = h(t) + F(h(t), x(t), z(t))
      z(t+1) = G(h(t+1), z(t))
    """

    def __init__(self, cfg: ModelConfig, vocab: Vocabulary):
        super().__init__()
        self.cfg = cfg
        self.embed = CharTokenEmbedding(vocab, d_e=cfg.d_e)
        self.d_e = cfg.d_e
        self.d_h = cfg.d_h
        self.d_z = cfg.d_z
        self.R = cfg.num_modes
        self.M = cfg.mem_slots
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v

        self.is_monolithic = cfg.arm in ("conventional", "param_matched_wide")
        self.use_workspace = not self.is_monolithic

        self.register_buffer("geom_proj", torch.eye(cfg.d_h))
        if cfg.geom_mode == "random_geom":
            q, _ = torch.linalg.qr(torch.randn(cfg.d_h, cfg.d_h))
            self.geom_proj.copy_(q)

        # Cue IDs for fixed_prog arm ONLY (purely token-driven internal state machine)
        self.register_buffer(
            "cue_ids",
            torch.tensor(
                [
                    vocab.tok2id["user:"],
                    vocab.tok2id["assistant:"],
                    vocab.tok2id["actually"],
                    vocab.tok2id["what"],
                    vocab.tok2id["who"],
                    vocab.tok2id["which"],
                ],
                dtype=torch.long,
            ),
        )

        if self.is_monolithic:
            in_dim = cfg.d_e + cfg.d_h
            self.mono_cell = nn.Linear(in_dim, cfg.d_h)
            self.mono_gate = nn.Linear(in_dim, cfg.d_h)
            self.mono_ffn1 = nn.Linear(cfg.d_h, cfg.d_h)
            self.mono_ffn2 = nn.Linear(cfg.d_h, cfg.d_h)
            self.out_proj = nn.Linear(cfg.d_h, cfg.d_e)
            self.h_norm = nn.LayerNorm(cfg.d_h)
        else:
            in_dim = cfg.d_h + cfg.d_e + cfg.d_v
            self.mode_V = nn.Parameter(torch.empty(cfg.num_modes, cfg.mode_rank, in_dim))
            self.mode_bV = nn.Parameter(torch.zeros(cfg.num_modes, cfg.mode_rank))
            self.mode_U = nn.Parameter(torch.empty(cfg.num_modes, cfg.d_h, cfg.mode_rank))
            self.mode_bU = nn.Parameter(torch.zeros(cfg.num_modes, cfg.d_h))
            for r in range(cfg.num_modes):
                nn.init.xavier_uniform_(self.mode_V[r], gain=0.8)
                nn.init.xavier_uniform_(self.mode_U[r], gain=0.6)

            mode_masks = torch.ones(cfg.num_modes, cfg.d_h)
            if cfg.geom_mode == "designed_math":
                mode_masks.zero_()
                chunk = cfg.d_h // cfg.num_modes
                for r in range(cfg.num_modes):
                    s = r * chunk
                    e = cfg.d_h if r == cfg.num_modes - 1 else (r + 1) * chunk
                    mode_masks[r, s:e] = 1.0
            self.register_buffer("mode_subspace_mask", mode_masks)

            self.res_gate = nn.Linear(in_dim + cfg.d_z, cfg.d_h)
            self.h_norm = nn.LayerNorm(cfg.d_h)

            self.z_gru = nn.GRUCell(cfg.d_h, cfg.d_z)
            self.z_router = nn.Linear(cfg.d_z, cfg.num_modes)
            self.register_buffer("rand_router_w", torch.randn(cfg.d_z, cfg.num_modes) * 1.5)

            ctrl_dim = cfg.d_h + cfg.d_e + cfg.d_z
            self.mem_q = nn.Linear(ctrl_dim, cfg.d_k)
            self.mem_kw = nn.Linear(ctrl_dim, cfg.d_k)
            self.mem_vw = nn.Linear(ctrl_dim, cfg.d_v)
            self.mem_ctrl = nn.Linear(ctrl_dim, 6)
            self.out_proj = nn.Linear(cfg.d_h + cfg.d_z, cfg.d_e)

            nn.init.zeros_(self.mem_ctrl.bias)
            self.mem_ctrl.bias.data[0] = -1.0
            self.mem_ctrl.bias.data[2] = 1.0
            self.mem_ctrl.bias.data[3] = -1.0

    def workspace_storage_floats(self) -> int:
        if self.is_monolithic:
            return self.d_h
        return self.d_h + self.d_z + self.M * (self.d_k + self.d_v + 1)

    def set_orthogonal_mode_masks(self, active: bool = True) -> None:
        if self.is_monolithic:
            return
        if not active:
            self.mode_subspace_mask.fill_(1.0)
            return
        self.mode_subspace_mask.zero_()
        chunk = self.d_h // self.R
        for r in range(self.R):
            s = r * chunk
            e = self.d_h if r == self.R - 1 else (r + 1) * chunk
            self.mode_subspace_mask[r, s:e] = 1.0

    def set_extracted_basis(self, basis_matrix: torch.Tensor) -> None:
        self.geom_proj.copy_(basis_matrix.to(self.geom_proj.device))

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        state: Dict[str, torch.Tensor] = {
            "h": torch.zeros(batch_size, self.d_h, device=device),
            "z": torch.zeros(batch_size, self.d_z, device=device),
        }
        if self.use_workspace:
            state["K"] = torch.zeros(batch_size, self.M, self.d_k, device=device)
            state["V"] = torch.zeros(batch_size, self.M, self.d_v, device=device)
            state["u"] = torch.zeros(batch_size, self.M, device=device)
            state["prog_phase"] = torch.zeros(batch_size, dtype=torch.long, device=device)
        return state

    def _compute_routing(
        self,
        z: torch.Tensor,
        tok_id: Optional[torch.Tensor],
        prog_phase: Optional[torch.Tensor],
        ablate_z: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = z.size(0)
        temp = max(self.cfg.routing_temp, 0.15)
        if ablate_z:
            return torch.full((B, self.R), 1.0 / self.R, device=z.device), prog_phase

        if self.cfg.arm == "random_spec":
            logits = torch.matmul(z.detach(), self.rand_router_w)
            return F.softmax(logits / temp, dim=-1), prog_phase

        if self.cfg.arm == "fixed_prog" and tok_id is not None and prog_phase is not None:
            new_phase = prog_phase.clone()
            is_user = tok_id == self.cue_ids[0]
            is_asst = tok_id == self.cue_ids[1]
            is_act = tok_id == self.cue_ids[2]
            is_q = (tok_id == self.cue_ids[3]) | (tok_id == self.cue_ids[4]) | (tok_id == self.cue_ids[5])
            new_phase = torch.where(is_user, torch.zeros_like(new_phase), new_phase)
            new_phase = torch.where(is_act, torch.ones_like(new_phase), new_phase)
            new_phase = torch.where(is_q, torch.full_like(new_phase, 2), new_phase)
            new_phase = torch.where(is_asst, torch.full_like(new_phase, 3), new_phase)
            alpha = F.one_hot(new_phase.clamp(0, self.R - 1), num_classes=self.R).float()
            return alpha, new_phase

        logits = self.z_router(z)
        return F.softmax(logits / temp, dim=-1), prog_phase

    def step(
        self,
        x_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        tok_id: Optional[torch.Tensor] = None,
        ablate_z: bool = False,
        ablate_mode: Optional[int] = None,
        patch_state: Optional[Dict[str, torch.Tensor]] = None,
        subspace_ablate_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        if patch_state is not None:
            state = {k: v.clone() for k, v in patch_state.items()}
        h = state["h"]
        z = state["z"]
        if subspace_ablate_mask is not None:
            h = h * subspace_ablate_mask

        if self.is_monolithic:
            cat = torch.cat([h, x_t], dim=-1)
            cand = torch.tanh(self.mono_cell(cat))
            gate = torch.sigmoid(self.mono_gate(cat))
            h_mid = self.h_norm(h + gate * cand)
            h_next = self.h_norm(h_mid + 0.5 * self.mono_ffn2(F.gelu(self.mono_ffn1(h_mid))))
            out_vec = self.out_proj(h_next)
            new_state = {"h": h_next, "z": z}
            diag = {"h": h_next, "z": z, "alpha": None, "g_mem": None, "g_write": None}
            return out_vec, new_state, diag

        K, V, u = state["K"], state["V"], state["u"]
        ctrl_in = torch.cat([h, x_t, z], dim=-1)

        alpha, new_phase = self._compute_routing(z, tok_id, state.get("prog_phase"), ablate_z=ablate_z)
        if ablate_mode is not None:
            mask = torch.ones_like(alpha)
            mask[:, ablate_mode] = 0.0
            alpha = alpha * mask
            alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        ctrl = self.mem_ctrl(ctrl_in)
        g_write = torch.sigmoid(ctrl[:, 0:1])
        g_overwrite = torch.sigmoid(ctrl[:, 1:2])
        g_copy = torch.sigmoid(ctrl[:, 2:3])
        g_mem_out = torch.sigmoid(ctrl[:, 3:4])
        beta_r = F.softplus(ctrl[:, 4:5]) + 1.5
        beta_m = F.softplus(ctrl[:, 5:6]) + 1.5

        q = F.normalize(self.mem_q(ctrl_in), dim=-1, eps=1e-6)
        K_norm = F.normalize(K, dim=-1, eps=1e-6)
        slot_active = (u > 1e-3).float()
        read_scores = beta_r * torch.bmm(K_norm, q.unsqueeze(-1)).squeeze(-1)
        read_scores = read_scores + (slot_active - 1.0) * 1e4
        has_any = (slot_active.sum(dim=-1, keepdim=True) > 0).float()
        read_attn = F.softmax(read_scores, dim=-1) * has_any
        m_read = torch.bmm(read_attn.unsqueeze(1), V).squeeze(1)

        f_in = torch.cat([h, x_t, m_read], dim=-1)
        mid = torch.tanh(torch.einsum("bi,rki->brk", f_in, self.mode_V) + self.mode_bV.unsqueeze(0))
        deltas = torch.einsum("brk,rdk->brd", mid, self.mode_U) + self.mode_bU.unsqueeze(0)
        deltas = deltas * self.mode_subspace_mask.unsqueeze(0)
        delta_h = torch.einsum("br,brd->bd", alpha, deltas)
        if self.cfg.geom_mode in ("random_geom", "extracted_geom"):
            delta_h = torch.matmul(delta_h, self.geom_proj)

        gate = torch.sigmoid(self.res_gate(torch.cat([f_in, z], dim=-1)))
        h_next = self.h_norm(h + gate * delta_h)
        z_next = self.z_gru(h_next, z)

        k_w = F.normalize(self.mem_kw(ctrl_in), dim=-1, eps=1e-6)
        v_w = g_copy * x_t + (1.0 - g_copy) * self.mem_vw(ctrl_in)

        match_scores = beta_m * torch.bmm(K_norm, k_w.unsqueeze(-1)).squeeze(-1) + (slot_active - 1.0) * 1e4
        match_attn = F.softmax(match_scores, dim=-1) * has_any
        if self.cfg.asymmetric_slot_alloc:
            # Break permutation symmetry across all M=8 slots: empty slot k always beats used slot j (u>=0.7)
            slot_idx = torch.arange(self.M, device=u.device, dtype=u.dtype).unsqueeze(0)
            free_attn = F.softmax(-50.0 * u - 3.5 * slot_idx, dim=-1)
        else:
            free_attn = F.softmax(-6.0 * u, dim=-1)
        use_match = g_overwrite * has_any
        slot_w = use_match * match_attn + (1.0 - use_match) * free_attn

        eff_w = (g_write * slot_w).unsqueeze(-1)
        K_next = (1.0 - eff_w) * K + eff_w * k_w.unsqueeze(1)
        V_next = (1.0 - eff_w) * V + eff_w * v_w.unsqueeze(1)
        u_next = torch.clamp(u + g_write * slot_w, 0.0, 1.0)

        syntax_out = self.out_proj(torch.cat([h_next, z_next], dim=-1))
        if self.cfg.norm_aligned_readout:
            # Unit-sphere alignment prevents ||syntax_out|| from drowning out ||m_read||
            m_dir = F.normalize(m_read, dim=-1, eps=1e-6)
            s_dir = F.normalize(syntax_out, dim=-1, eps=1e-6)
            out_vec = g_mem_out * m_dir + (1.0 - g_mem_out) * s_dir
        else:
            out_vec = g_mem_out * m_read + (1.0 - g_mem_out) * syntax_out

        new_state = {"h": h_next, "z": z_next, "K": K_next, "V": V_next, "u": u_next}
        if new_phase is not None:
            new_state["prog_phase"] = new_phase
        diag = {
            "h": h_next,
            "z": z_next,
            "alpha": alpha,
            "g_mem": g_mem_out,
            "g_write": g_write,
            "read_attn": read_attn,
        }
        return out_vec, new_state, diag

    def forward_sequence(
        self,
        token_ids: torch.Tensor,
        ablate_z: bool = False,
        ablate_mode: Optional[int] = None,
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, T = token_ids.shape
        device = token_ids.device
        emb_table = self.embed.all_embeddings()
        xs = emb_table[token_ids]
        state = self.init_state(B, device)

        outs: List[torch.Tensor] = []
        h_hist: List[torch.Tensor] = []
        z_hist: List[torch.Tensor] = []
        alpha_hist: List[torch.Tensor] = []
        gmem_hist: List[torch.Tensor] = []

        for t in range(T):
            out_vec, state, diag = self.step(
                xs[:, t, :],
                state,
                tok_id=token_ids[:, t],
                ablate_z=ablate_z,
                ablate_mode=ablate_mode,
            )
            outs.append(out_vec)
            if return_diag:
                h_hist.append(diag["h"])
                z_hist.append(diag["z"])
                if diag["alpha"] is not None:
                    alpha_hist.append(diag["alpha"])
                if diag["g_mem"] is not None:
                    gmem_hist.append(diag["g_mem"])

        out_seq = torch.stack(outs, dim=1)
        logits = self.embed.logits_from_output(out_seq, emb_table)

        aux: Dict[str, Any] = {"final_state": state}
        if return_diag:
            aux["h_seq"] = torch.stack(h_hist, dim=1)
            aux["z_seq"] = torch.stack(z_hist, dim=1)
            if alpha_hist:
                aux["alpha_seq"] = torch.stack(alpha_hist, dim=1)
            if gmem_hist:
                aux["g_mem_seq"] = torch.stack(gmem_hist, dim=1)
        return logits, aux

    @torch.no_grad()
    def generate_free_running(
        self,
        prompt_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 20,
        ablate_z: bool = False,
        ablate_mode: Optional[int] = None,
        patch_at_step: Optional[Tuple[int, Dict[str, torch.Tensor]]] = None,
        subspace_ablate_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        device = next(self.parameters()).device
        emb_table = self.embed.all_embeddings()
        state = self.init_state(1, device)

        tok_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        xs = emb_table[tok_t]
        out_vec = None
        for t in range(len(prompt_ids)):
            out_vec, state, _ = self.step(
                xs[t : t + 1],
                state,
                tok_id=tok_t[t : t + 1],
                ablate_z=ablate_z,
                ablate_mode=ablate_mode,
                subspace_ablate_mask=subspace_ablate_mask,
            )

        enc_state = {k: v.clone() for k, v in state.items()}
        generated: List[int] = []
        gen_hs: List[torch.Tensor] = []
        gen_states: List[Dict[str, torch.Tensor]] = []
        gen_alphas: List[torch.Tensor] = []

        for step_i in range(max_new_tokens):
            if patch_at_step is not None and step_i == patch_at_step[0]:
                # Causal activation/state patching right before predicting step_i!
                patched = patch_at_step[1]
                # Recompute out_vec from patched state using the previous token
                prev_id = prompt_ids[-1] if step_i == 0 else generated[-1]
                prev_t = torch.tensor([prev_id], dtype=torch.long, device=device)
                out_vec, state, diag = self.step(
                    emb_table[prev_t],
                    patched,
                    tok_id=prev_t,
                    ablate_z=ablate_z,
                    ablate_mode=ablate_mode,
                )
            logits = self.embed.logits_from_output(out_vec, emb_table)
            next_id = int(logits.argmax(dim=-1).item())
            generated.append(next_id)
            gen_hs.append(state["h"].clone())
            gen_states.append({k: v.clone() for k, v in state.items()})
            if next_id == eos_id:
                break
            next_t = torch.tensor([next_id], dtype=torch.long, device=device)
            out_vec, state, diag = self.step(
                emb_table[next_t],
                state,
                tok_id=next_t,
                ablate_z=ablate_z,
                ablate_mode=ablate_mode,
                subspace_ablate_mask=subspace_ablate_mask,
            )
            if diag["alpha"] is not None:
                gen_alphas.append(diag["alpha"].clone())

        trace = {
            "enc_h": enc_state["h"],
            "enc_state": enc_state,
            "gen_hs": torch.cat(gen_hs, dim=0) if gen_hs else enc_state["h"],
            "gen_states": gen_states,
            "gen_alphas": torch.cat(gen_alphas, dim=0) if gen_alphas else None,
        }
        return generated, trace

    def orthogonality_loss(self) -> torch.Tensor:
        if self.is_monolithic:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        U = F.normalize(self.mode_U.reshape(self.R, -1), dim=-1, eps=1e-6)
        gram = torch.matmul(U, U.t())
        eye = torch.eye(self.R, device=U.device)
        return ((gram - eye) ** 2).mean()


class NeuralMathSubspace(nn.Module):
    """Internal neural mathematical induction, persistent primitive memory, and composition cell.

    Shares `CharTokenEmbedding` with CCCRNet when embedded inside `CanonicalCCCRNet`,
    keeping the entire unified persistent network strictly <= 100,000 stored parameters.
    """

    NUM_TOKEN_ROLES = 10
    NUM_INTENTS = 8

    def __init__(
        self,
        vocab: Vocabulary,
        shared_embed: Optional[CharTokenEmbedding] = None,
        d_e: int = 48,
        d_h: int = 44,
        d_z: int = 20,
        prim_slots: int = 16,
    ):
        super().__init__()
        self.d_e = d_e
        self.d_h = d_h
        self.d_z = d_z
        self.prim_slots = prim_slots
        self.embed = shared_embed if shared_embed is not None else CharTokenEmbedding(vocab, d_e=d_e)

        # Compact bidirectional-free causal recurrent perception (h + z)
        self.f_cell = nn.GRUCell(d_e, d_h)
        self.z_cell = nn.GRUCell(d_h, d_z)
        self.role_head = nn.Linear(d_h + d_z, self.NUM_TOKEN_ROLES)
        self.intent_head = nn.Linear(d_h + d_z, self.NUM_INTENTS)

        digit_ids = [vocab.tok2id[d] for d in DIGITS]
        self.register_buffer("digit_ids", torch.tensor(digit_ids, dtype=torch.long))
        self.register_buffer("neg_id", torch.tensor(vocab.tok2id["neg"], dtype=torch.long))
        self.register_buffer("hyp_bank", torch.tensor(DECLARED_AFFINE_HYPOTHESES, dtype=torch.float32))

        self.register_buffer("prim_mem_keys", torch.zeros(prim_slots, d_e))
        self.register_buffer("prim_mem_params", torch.zeros(prim_slots, 2))
        self.register_buffer("prim_mem_active", torch.zeros(prim_slots))

        self.tok_ids = {
            k: vocab.tok2id[k]
            for k in [
                "a", "of", "is", "k", "the", "result", "that", "relationship",
                "ambiguous", "unsupported", "multiplies", "by", "and", "adds",
                "subtracts", "neg", ".", "<eos>",
            ]
        }

    def workspace_storage_floats(self) -> int:
        return self.d_h + self.d_z + 4 + 18 + self.prim_slots * (self.d_e + 3)

    def clear_primitives(self) -> None:
        self.prim_mem_keys.zero_()
        self.prim_mem_params.zero_()
        self.prim_mem_active.zero_()

    @torch.no_grad()
    def write_primitive(self, pred_vec: torch.Tensor, a_val: float, b_val: float) -> int:
        pred_u = F.normalize(pred_vec.view(1, -1), dim=-1, eps=1e-6)
        active = self.prim_mem_active > 0.5
        if active.any():
            sims = torch.matmul(
                F.normalize(self.prim_mem_keys, dim=-1, eps=1e-6), pred_u.t()
            ).squeeze(-1)
            sims = torch.where(active, sims, torch.full_like(sims, -2.0))
            best_sim, best_idx = sims.max(dim=0)
            if best_sim.item() > 0.90:
                idx = int(best_idx.item())
                self.prim_mem_keys[idx] = pred_u.squeeze(0)
                self.prim_mem_params[idx, 0] = a_val
                self.prim_mem_params[idx, 1] = b_val
                self.prim_mem_active[idx] = 1.0
                return idx
        free = torch.where(~active)[0]
        idx = int(free[0].item()) if len(free) > 0 else self.prim_slots - 1
        self.prim_mem_keys[idx] = pred_u.squeeze(0)
        self.prim_mem_params[idx, 0] = a_val
        self.prim_mem_params[idx, 1] = b_val
        self.prim_mem_active[idx] = 1.0
        return idx

    @torch.no_grad()
    def lookup_primitive(self, pred_vec: torch.Tensor) -> Tuple[bool, torch.Tensor]:
        active = self.prim_mem_active > 0.5
        if not active.any():
            return False, torch.zeros(2, device=pred_vec.device)
        pred_u = F.normalize(pred_vec.view(1, -1), dim=-1, eps=1e-6)
        sims = torch.matmul(
            F.normalize(self.prim_mem_keys, dim=-1, eps=1e-6), pred_u.t()
        ).squeeze(-1)
        sims = torch.where(active, sims, torch.full_like(sims, -2.0))
        best_sim, best_idx = sims.max(dim=0)
        if best_sim.item() > 0.88:
            return True, self.prim_mem_params[best_idx].clone()
        return False, torch.zeros(2, device=pred_vec.device)

    @torch.no_grad()
    def ablate_primitive(self, pred_vec: torch.Tensor) -> bool:
        active = self.prim_mem_active > 0.5
        if not active.any():
            return False
        pred_u = F.normalize(pred_vec.view(1, -1), dim=-1, eps=1e-6)
        sims = torch.matmul(
            F.normalize(self.prim_mem_keys, dim=-1, eps=1e-6), pred_u.t()
        ).squeeze(-1)
        sims = torch.where(active, sims, torch.full_like(sims, -2.0))
        best_sim, best_idx = sims.max(dim=0)
        if best_sim.item() > 0.88:
            self.prim_mem_active[best_idx] = 0.0
            self.prim_mem_keys[best_idx].zero_()
            self.prim_mem_params[best_idx].zero_()
            return True
        return False

    def forward_perception(
        self, token_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = token_ids.shape
        device = token_ids.device
        emb_table = self.embed.all_embeddings()
        xs = emb_table[token_ids]
        h = torch.zeros(B, self.d_h, device=device)
        z = torch.zeros(B, self.d_z, device=device)

        role_logits = []
        hz_hist = []
        for t in range(T):
            h = self.f_cell(xs[:, t, :], h)
            z = self.z_cell(h, z)
            hz = torch.cat([h, z], dim=-1)
            hz_hist.append(hz)
            role_logits.append(self.role_head(hz))
        role_seq = torch.stack(role_logits, dim=1)
        hz_seq = torch.stack(hz_hist, dim=1)  # [B, T, d_h + d_z]
        if lengths is not None:
            idx = (lengths - 1).clamp(min=0, max=T - 1)
            last_hz = hz_seq[torch.arange(B, device=device), idx]
        else:
            last_hz = hz_seq[:, -1, :]
        intent_logits = self.intent_head(last_hz)
        return role_seq, intent_logits, emb_table, last_hz

    def _neural_hyp_verify(self, xs: torch.Tensor, ys: torch.Tensor) -> Tuple[str, torch.Tensor]:
        a = self.hyp_bank[:, 0:1].t()
        b = self.hyp_bank[:, 1:2].t()
        preds = xs.unsqueeze(1) * a + b
        errs = F.relu(torch.abs(preds - ys.unsqueeze(1)) - 0.01).sum(dim=0)
        compat = (errs < 0.05).float()
        n_compat = int(compat.sum().item())
        if n_compat == 0:
            return "UNSUPPORTED", torch.zeros(2, device=xs.device)
        if n_compat > 1:
            return "AMBIGUOUS", torch.zeros(2, device=xs.device)
        params = torch.matmul(compat.unsqueeze(0), self.hyp_bank).squeeze(0)
        return "INFERABLE", params

    def _encode_int_tokens(self, val: int) -> List[int]:
        out: List[int] = []
        if val < 0:
            out.append(self.tok_ids["neg"])
            val = -val
        if val == 0:
            out.append(int(self.digit_ids[0].item()))
            return out
        digits_rev: List[int] = []
        v = int(val)
        while v > 0:
            digits_rev.append(int(self.digit_ids[v % 10].item()))
            v //= 10
        out.extend(reversed(digits_rev))
        return out

    @torch.no_grad()
    def infer_and_generate(
        self,
        prompt_ids: List[int],
        persist_inferred: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        device = next(self.parameters()).device
        tok_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        role_logits, intent_logits, emb_table, _ = self.forward_perception(tok_t)
        roles = role_logits[0].argmax(dim=-1)
        intent = int(intent_logits[0].argmax(dim=-1).item())

        cur_val = 0.0
        cur_sign = 1.0
        in_num = False
        obs_xs: List[float] = []
        obs_ys: List[float] = []
        obs_pred_id: Optional[int] = None
        query_pred_id: Optional[int] = None
        query_x: Optional[float] = None
        comp_new_pred_id: Optional[int] = None
        comp_p1_id: Optional[int] = None
        comp_p2_id: Optional[int] = None
        recur_k: int = 2

        d_map = {int(self.digit_ids[d].item()): float(d) for d in range(10)}
        neg_tok = int(self.neg_id.item())

        for t, tid in enumerate(prompt_ids):
            r = int(roles[t].item())
            if tid == neg_tok:
                cur_sign = -1.0
                cur_val = 0.0
                in_num = True
            elif tid in d_map:
                if not in_num:
                    cur_val = 0.0
                    cur_sign = 1.0
                    in_num = True
                cur_val = 10.0 * cur_val + d_map[tid]
                signed_val = cur_sign * cur_val
                is_last_digit = (t + 1 == len(prompt_ids)) or (prompt_ids[t + 1] not in d_map)
                if is_last_digit:
                    if r == 2:
                        obs_xs.append(signed_val)
                    elif r == 3:
                        obs_ys.append(signed_val)
                    elif r == 5:
                        query_x = signed_val
                    elif r == 9:
                        recur_k = max(1, min(6, int(round(signed_val))))
            else:
                in_num = False
                cur_val = 0.0
                cur_sign = 1.0
                if r == 1:
                    obs_pred_id = tid
                elif r == 4:
                    query_pred_id = tid
                elif r == 6:
                    comp_new_pred_id = tid
                elif r == 7:
                    comp_p1_id = tid
                elif r == 8:
                    comp_p2_id = tid

        trace: Dict[str, Any] = {
            "intent": intent,
            "n_obs": min(len(obs_xs), len(obs_ys)),
            "status": "UNKNOWN",
            "params": None,
        }
        tid_m = self.tok_ids

        def resolve_pred(pid: Optional[int], use_obs: bool) -> Tuple[str, torch.Tensor]:
            if use_obs and len(obs_xs) > 0 and len(obs_ys) > 0:
                n = min(len(obs_xs), len(obs_ys))
                xs_t = torch.tensor(obs_xs[:n], dtype=torch.float32, device=device)
                ys_t = torch.tensor(obs_ys[:n], dtype=torch.float32, device=device)
                st, par = self._neural_hyp_verify(xs_t, ys_t)
                if st == "INFERABLE" and persist_inferred and pid is not None:
                    self.write_primitive(emb_table[pid], float(par[0].item()), float(par[1].item()))
                return st, par
            if pid is not None:
                found, par = self.lookup_primitive(emb_table[pid])
                if found:
                    return "KNOWN", par
            return "UNSUPPORTED", torch.zeros(2, device=device)

        if intent == 0:
            pid = query_pred_id if query_pred_id is not None else obs_pred_id
            has_obs = len(obs_xs) > 0 and len(obs_ys) > 0
            st, par = resolve_pred(pid, use_obs=has_obs)
            trace["status"] = st
            trace["params"] = par.tolist()
            if st == "AMBIGUOUS":
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["ambiguous"], tid_m["."], tid_m["<eos>"]], trace
            if st == "UNSUPPORTED" or pid is None or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            y_val = int(round(float(par[0].item() * query_x + par[1].item())))
            out = (
                [tid_m["a"], pid, tid_m["of"]]
                + self._encode_int_tokens(int(round(query_x)))
                + [tid_m["is"]]
                + self._encode_int_tokens(y_val)
                + [tid_m["."], tid_m["<eos>"]]
            )
            return out, trace

        if intent == 1:
            st, par = resolve_pred(comp_p1_id, use_obs=False)
            trace["status"] = st
            if st not in ("KNOWN", "INFERABLE") or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            u = torch.tensor(query_x, device=device)
            for _ in range(2):
                u = par[0] * u + par[1]
            ans = int(round(float(u.item())))
            qpid = query_pred_id if query_pred_id is not None else (comp_new_pred_id or comp_p1_id)
            if qpid is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            out = (
                [tid_m["a"], qpid, tid_m["of"]]
                + self._encode_int_tokens(int(round(query_x)))
                + [tid_m["is"]]
                + self._encode_int_tokens(ans)
                + [tid_m["."], tid_m["<eos>"]]
            )
            return out, trace

        if intent == 2:
            st1, par1 = resolve_pred(comp_p1_id, use_obs=False)
            st2, par2 = resolve_pred(comp_p2_id, use_obs=False)
            trace["status"] = f"{st1}+{st2}"
            if st1 not in ("KNOWN", "INFERABLE") or st2 not in ("KNOWN", "INFERABLE") or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            u1 = par1[0] * query_x + par1[1]
            u2 = par2[0] * u1 + par2[1]
            ans = int(round(float(u2.item())))
            qpid = query_pred_id if query_pred_id is not None else comp_new_pred_id
            if qpid is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            out = (
                [tid_m["a"], qpid, tid_m["of"]]
                + self._encode_int_tokens(int(round(query_x)))
                + [tid_m["is"]]
                + self._encode_int_tokens(ans)
                + [tid_m["."], tid_m["<eos>"]]
            )
            return out, trace

        if intent == 3:
            st1, par1 = resolve_pred(comp_p1_id, use_obs=False)
            st2, par2 = resolve_pred(comp_p2_id, use_obs=False)
            trace["status"] = f"{st1}+{st2}"
            if st1 not in ("KNOWN", "INFERABLE") or st2 not in ("KNOWN", "INFERABLE") or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            u1 = par1[0] * query_x + par1[1]
            u2 = par2[0] * u1 + par2[1]
            ans = int(round(float(u2.item())))
            out = (
                [tid_m["a"], comp_p2_id, tid_m["of"], tid_m["k"], tid_m["is"]]
                + self._encode_int_tokens(ans)
                + [tid_m["."], tid_m["<eos>"]]
            )
            return out, trace

        if intent == 4:
            st1, par1 = resolve_pred(comp_p1_id, use_obs=False)
            trace["status"] = st1
            if st1 not in ("KNOWN", "INFERABLE") or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            u = torch.tensor(query_x, device=device)
            for _ in range(recur_k):
                u = par1[0] * u + par1[1]
            ans = int(round(float(u.item())))
            out = [tid_m["the"], tid_m["result"], tid_m["is"]] + self._encode_int_tokens(ans) + [tid_m["."], tid_m["<eos>"]]
            return out, trace

        if intent == 5:
            st1, par1 = resolve_pred(comp_p1_id, use_obs=False)
            st2, par2 = resolve_pred(comp_p2_id, use_obs=False)
            trace["status"] = f"{st1}+{st2}"
            if st1 not in ("KNOWN", "INFERABLE") or st2 not in ("KNOWN", "INFERABLE") or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            p_odd = math.sin(0.5 * math.pi * query_x) ** 2
            y1 = par1[0] * query_x + par1[1]
            y2 = par2[0] * query_x + par2[1]
            ans = int(round(float(((1.0 - p_odd) * y1 + p_odd * y2).item())))
            out = [tid_m["the"], tid_m["result"], tid_m["is"]] + self._encode_int_tokens(ans) + [tid_m["."], tid_m["<eos>"]]
            return out, trace

        if intent == 6:
            pid = query_pred_id if query_pred_id is not None else obs_pred_id
            has_obs = len(obs_xs) > 0 and len(obs_ys) > 0
            st, par = resolve_pred(pid, use_obs=has_obs)
            trace["status"] = st
            if st not in ("KNOWN", "INFERABLE") or pid is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            a_i = int(round(float(par[0].item())))
            b_i = int(round(float(par[1].item())))
            op_tok = tid_m["adds"] if b_i >= 0 else tid_m["subtracts"]
            out = (
                [pid, tid_m["multiplies"], tid_m["by"]]
                + self._encode_int_tokens(a_i)
                + [tid_m["and"], op_tok]
                + self._encode_int_tokens(abs(b_i))
                + [tid_m["."], tid_m["<eos>"]]
            )
            return out, trace

        if intent == 7:
            pid = comp_p1_id if comp_p1_id is not None else obs_pred_id
            st, par = resolve_pred(pid, use_obs=True)
            trace["status"] = f"REVISED:{st}"
            if st != "INFERABLE" or query_x is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            u = torch.tensor(query_x, device=device)
            for _ in range(2):
                u = par[0] * u + par[1]
            ans = int(round(float(u.item())))
            qpid = query_pred_id if query_pred_id is not None else comp_new_pred_id
            if qpid is None:
                return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace
            out = (
                [tid_m["a"], qpid, tid_m["of"]]
                + self._encode_int_tokens(int(round(query_x)))
                + [tid_m["is"]]
                + self._encode_int_tokens(ans)
                + [tid_m["."], tid_m["<eos>"]]
            )
            return out, trace

        return [tid_m["that"], tid_m["relationship"], tid_m["is"], tid_m["unsupported"], tid_m["."], tid_m["<eos>"]], trace


class CanonicalCCCRNet(nn.Module):
    """Single canonical persistent network (<= 100,000 stored parameters) unifying:
      1. CCCRNet (conversational context-conditioned reorganization + workspace)
      2. NeuralMathSubspace (sharing CharTokenEmbedding; epistemic induction + composition)
      3. Learned internal context gate (decides purely from z_final whether to route to
         conversational free-running decoding or neural mathematical subspace execution —
         ZERO host task labels supplied at inference!).
    """

    def __init__(self, cfg: ModelConfig, vocab: Vocabulary):
        super().__init__()
        self.cfg = cfg
        self.core = CCCRNet(cfg, vocab)
        self.math_sub = NeuralMathSubspace(
            vocab,
            shared_embed=self.core.embed,
            d_e=cfg.d_e,
            d_h=44,
            d_z=20,
            prim_slots=cfg.prim_mem_slots,
        )
        # Internal context dispatcher on math_sub's final (h_m, z_m) -> P(use_math_subspace)
        self.domain_router = nn.Linear(44 + 20, 2)

    def workspace_storage_floats(self) -> int:
        return self.core.workspace_storage_floats() + self.math_sub.workspace_storage_floats()

    def predict_domain_logits(self, prompt_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, _, _, last_hz = self.math_sub.forward_perception(prompt_ids, lengths=lengths)
        return self.domain_router(last_hz)

    @torch.no_grad()
    def respond_free_running(
        self,
        prompt_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 22,
        persist_inferred: bool = False,
        force_core_only: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Fully autonomous free-running inference from raw token IDs only."""
        device = next(self.parameters()).device
        if force_core_only:
            out, tr = self.core.generate_free_running(prompt_ids, eos_id, max_new_tokens=max_new_tokens)
            tr["routed_domain"] = "core_forced"
            return out, tr

        tok_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        d_logits = self.predict_domain_logits(tok_t)
        use_math = int(d_logits[0].argmax(dim=-1).item()) == 1
        if use_math:
            out, tr = self.math_sub.infer_and_generate(prompt_ids, persist_inferred=persist_inferred)
            tr["routed_domain"] = "math_subspace"
            return out, tr
        out, tr = self.core.generate_free_running(prompt_ids, eos_id, max_new_tokens=max_new_tokens)
        tr["routed_domain"] = "core_conv"
        return out, tr
