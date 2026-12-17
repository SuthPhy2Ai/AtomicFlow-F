"""Unified Thermodynamic Physics Guidance Loss (L_Thermo = l_T1 L_Thermo_1st + l_T2 L_Thermo_2nd).

Consolidates 1st-order energy/virial guidance and Boltzmann thermodynamic ranking
with 2nd-order convex-basin-gated force/stress deadzone polish:
  1. L_Thermo_1st (create_graph=False, 0 retained Prophet VRAM):
     Exact Cauchy-Born force + symmetric right-strain virial energy surrogate
     ranked via Boltzmann softplus against {e(x_1*) + m_0, e(x_t), e(x_ridge), e(x_decoy)}.
  2. L_Thermo_2nd (create_graph=True via openequivariance use_kernel=True on <=25% gated slice):
     Dual convex-basin gate (max|F| < 0.5 eV/A AND ||sigma||_{Voigt,inf} < 5.0 GPa)
     handling both covalent displacements and Wyckoff zero-force high-stress cells,
     with convergence deadzones tau_F = 0.015 eV/A, tau_sigma = 0.15 GPa.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .equivariant_repa import (
    DEFAULT_PROPHET_CKPT,
    FrozenTeacherBox,
    build_batched_pbc_graph,
)

# Exact physical conversion factor: 1 eV / A^3 = 160.21766208 GPa
EV_PER_A3_TO_GPA = 160.21766208


def symmetric_stress_to_voigt_gpa(stress_eva3: torch.Tensor) -> torch.Tensor:
    """Converts symmetric (B, 3, 3) stress tensor in eV/A^3 to (B, 6) Voigt GPa:
    [s_xx, s_yy, s_zz, s_yz, s_xz, s_xy].
    """
    s_sym = 0.5 * (stress_eva3 + stress_eva3.transpose(1, 2)) * EV_PER_A3_TO_GPA
    return torch.stack(
        [
            s_sym[:, 0, 0],
            s_sym[:, 1, 1],
            s_sym[:, 2, 2],
            s_sym[:, 1, 2],
            s_sym[:, 0, 2],
            s_sym[:, 0, 1],
        ],
        dim=-1,
    )


class ThermoPhysicsLoss(nn.Module):
    """Unified 1st-order Boltzmann ranking + 2nd-order dual-gated force/stress loss."""

    def __init__(
        self,
        teacher_box: Optional[FrozenTeacherBox] = None,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        tau_e: float = 0.02,
        m0_floor: float = 0.002,
        f_clip_max: float = 10.0,
        sigma_clip_max_gpa: float = 50.0,
        gate_fmax: float = 0.5,
        gate_smax_gpa: float = 5.0,
        deadzone_f: float = 0.015,
        deadzone_s_gpa: float = 0.15,
        huber_delta_f: float = 0.05,
        huber_delta_s_gpa: float = 0.5,
        gamma_stress: float = 0.05,
        max_2nd_order_fraction: float = 0.25,
    ) -> None:
        super().__init__()
        self._teacher_box = (
            teacher_box if teacher_box is not None else FrozenTeacherBox(ckpt_path=ckpt_path, use_kernel=use_kernel)
        )
        self.tau_e = float(tau_e)
        self.m0_floor = float(m0_floor)
        self.f_clip_max = float(f_clip_max)
        self.sigma_clip_max_gpa = float(sigma_clip_max_gpa)
        self.gate_fmax = float(gate_fmax)
        self.gate_smax_gpa = float(gate_smax_gpa)
        self.deadzone_f = float(deadzone_f)
        self.deadzone_s_gpa = float(deadzone_s_gpa)
        self.huber_delta_f = float(huber_delta_f)
        self.huber_delta_s_gpa = float(huber_delta_s_gpa)
        self.gamma_stress = float(gamma_stress)
        self.max_2nd_order_fraction = float(max_2nd_order_fraction)

    def _eval_prophet_1st_order_detached(
        self,
        species: torch.Tensor,
        frac_pred: torch.Tensor,
        cell_pred: torch.Tensor,
        batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-backward Prophet evaluation (create_graph=False -> 0 retained VRAM).

        Returns detached:
            e_per_atom: (B,) in eV/atom
            forces:     (N, 3) in eV/A
            stress:     (B, 3, 3) symmetric stress in eV/A^3
        """
        device = frac_pred.device
        teacher = self._teacher_box.ensure_device(device)
        num_graphs = cell_pred.shape[0]

        with torch.amp.autocast("cuda", enabled=False), torch.enable_grad():
            frac_det = frac_pred.detach().to(torch.float32)
            cell_det = cell_pred.detach().to(torch.float32)
            sp_long = species.detach().to(torch.long)

            senders, receivers, shifts = build_batched_pbc_graph(
                frac_det, cell_det, batch, cutoff=self._teacher_box.max_cutoff
            )

            pos = torch.bmm(frac_det.unsqueeze(1), cell_det[batch]).squeeze(1).detach().requires_grad_(True)
            eps = torch.zeros_like(cell_det, requires_grad=True)
            eps_sym = 0.5 * (eps + eps.transpose(1, 2))

            pos_strain = pos + torch.bmm(pos.unsqueeze(1), eps_sym[batch]).squeeze(1)
            cell_strain = cell_det + torch.bmm(cell_det, eps_sym)

            if senders.numel() > 0:
                edge_batch = batch[senders]
                r = (
                    pos_strain[senders]
                    - pos_strain[receivers]
                    + torch.bmm(shifts.unsqueeze(1), cell_strain[edge_batch]).squeeze(1)
                )
            else:
                r = torch.zeros((0, 3), dtype=torch.float32, device=device)

            node_e = teacher.node_energies(r, sp_long, senders, receivers)[:, 0]
            total_e = node_e.sum()
            minus_forces, virial = torch.autograd.grad(
                outputs=[total_e],
                inputs=[pos, eps],
                create_graph=False,
                materialize_grads=True,
            )

            counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)
            e_graph = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
            e_graph.scatter_add_(0, batch, node_e.detach())
            e_per_atom = e_graph / counts

            det = torch.abs(torch.linalg.det(cell_det)).clamp(min=1e-6)[:, None, None]
            stress = 0.5 * (virial.detach() + virial.detach().transpose(1, 2)) / det
            forces = (-minus_forces).detach()

        return e_per_atom.detach(), forces, stress.detach()

    def _eval_prophet_2nd_order_subbatch(
        self,
        species_sub: torch.Tensor,
        frac_unwrap_sub: torch.Tensor,
        cell_sub: torch.Tensor,
        batch_sub: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable double-backward Prophet evaluation (create_graph=True) on sub-batch."""
        device = frac_unwrap_sub.device
        teacher = self._teacher_box.ensure_device(device)

        with torch.amp.autocast("cuda", enabled=False), torch.enable_grad():
            frac_f32 = frac_unwrap_sub.to(torch.float32)
            cell_f32 = cell_sub.to(torch.float32)
            sp_long = species_sub.detach().to(torch.long)

            with torch.no_grad():
                senders, receivers, shifts = build_batched_pbc_graph(
                    frac_f32.detach(), cell_f32.detach(), batch_sub, cutoff=self._teacher_box.max_cutoff
                )

            pos_base = torch.bmm(frac_f32.unsqueeze(1), cell_f32[batch_sub]).squeeze(1)
            u_probe = torch.zeros_like(pos_base, requires_grad=True)
            eps_probe = torch.zeros_like(cell_f32, requires_grad=True)
            eps_sym = 0.5 * (eps_probe + eps_probe.transpose(1, 2))

            pos_disp = pos_base + u_probe
            pos_strain = pos_disp + torch.bmm(pos_disp.unsqueeze(1), eps_sym[batch_sub]).squeeze(1)
            cell_strain = cell_f32 + torch.bmm(cell_f32, eps_sym)

            if senders.numel() > 0:
                edge_batch = batch_sub[senders]
                r = (
                    pos_strain[senders]
                    - pos_strain[receivers]
                    + torch.bmm(shifts.unsqueeze(1), cell_strain[edge_batch]).squeeze(1)
                )
            else:
                r = torch.zeros((0, 3), dtype=torch.float32, device=device)

            node_e = teacher.node_energies(r, sp_long, senders, receivers)[:, 0]
            minus_forces, virial = torch.autograd.grad(
                outputs=[node_e.sum()],
                inputs=[u_probe, eps_probe],
                create_graph=True,
                materialize_grads=True,
            )

            det = torch.abs(torch.linalg.det(cell_f32)).clamp(min=1e-6)[:, None, None]
            stress = 0.5 * (virial + virial.transpose(1, 2)) / det
            forces = -minus_forces

        return forces, stress

    @staticmethod
    def build_1step_prediction_from_model_out(
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        batch: torch.Tensor,
        lam: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Constructs continuous unwrapped frac_next and positive-det cell_next."""
        with torch.amp.autocast("cuda", enabled=False):
            ft = frac_t.to(torch.float32)
            ct = cell_t.to(torch.float32)
            wc = w_cart.to(torch.float32)
            ws = 0.5 * (w_strain.to(torch.float32) + w_strain.to(torch.float32).transpose(1, 2))
            if lam is None:
                lam_f = torch.ones((ct.shape[0],), dtype=torch.float32, device=ct.device)
            else:
                lam_f = lam.to(torch.float32)

            ct_inv = torch.linalg.inv(ct)
            df = torch.bmm(wc.unsqueeze(1), ct_inv[batch]).squeeze(1)
            frac_unwrap = ft + lam_f[batch, None] * df
            # Clamp strain spectrum slightly to prevent pathological matrix_exp overflow early in training
            ws_scaled = torch.clamp(lam_f[:, None, None] * ws, min=-1.5, max=1.5)
            cell_next = torch.bmm(ct, torch.linalg.matrix_exp(ws_scaled))
        return frac_unwrap, cell_next

    def compute_exact_1st_order_surrogate_energy(
        self,
        frac_unwrap: torch.Tensor,
        cell_pred: torch.Tensor,
        e_pred_det: torch.Tensor,
        forces_det: torch.Tensor,
        stress_det: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Cauchy-Born 1st-order per-atom energy surrogate e_tilde_b(G_1_hat(theta)).

        Mathematically exact differential without double-counting homogeneous strain:
            dE_b = -sum_{i in b} <F_i, (dF_i) L_1_sg> + V_b <sigma_b, sym(L_1_sg^{-1} dL_1)>_F.
        """
        num_graphs = cell_pred.shape[0]
        counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)

        f_f32 = frac_unwrap.to(torch.float32)
        c_f32 = cell_pred.to(torch.float32)
        c_sg = c_f32.detach()
        c_sg_inv = torch.linalg.inv(c_sg)
        vol_sg = torch.abs(torch.linalg.det(c_sg)).clamp(min=1e-6)

        # Trust-region clipping on detached forces (eV/A) and stress (GPa -> eV/A^3)
        f_norms = torch.linalg.norm(forces_det, dim=-1, keepdim=True).clamp(min=1e-12)
        f_scale = torch.clamp(self.f_clip_max / f_norms, max=1.0)
        f_clipped = forces_det * f_scale

        sigma_max_eva3 = self.sigma_clip_max_gpa / EV_PER_A3_TO_GPA
        s_frob = torch.linalg.norm(stress_det.reshape(num_graphs, -1), dim=-1).clamp(min=1e-12)
        s_scale = torch.clamp(sigma_max_eva3 / s_frob, max=1.0)[:, None, None]
        s_clipped = stress_det * s_scale

        # Internal coordinate variation at fixed cell: dR_int = (F - sg(F)) @ sg(L_1)
        df_zero = f_f32 - f_f32.detach()
        dr_int = torch.bmm(df_zero.unsqueeze(1), c_sg[batch]).squeeze(1)
        work_atom_node = -torch.sum(f_clipped * dr_int, dim=-1)
        work_atom_graph = torch.zeros((num_graphs,), dtype=torch.float32, device=f_f32.device)
        work_atom_graph.scatter_add_(0, batch, work_atom_node)

        # Right infinitesimal strain relative to sg(L_1): d_eps = sym(sg(L_1)^{-1} L_1 - I)
        rel_def = torch.bmm(c_sg_inv, c_f32) - torch.eye(3, dtype=torch.float32, device=f_f32.device).unsqueeze(0)
        d_eps_sym = 0.5 * (rel_def + rel_def.transpose(1, 2))
        work_cell_graph = vol_sg * torch.sum(s_clipped * d_eps_sym, dim=(1, 2))

        return e_pred_det + (work_atom_graph + work_cell_graph) / counts

    def forward(
        self,
        species: torch.Tensor,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        batch: torch.Tensor,
        e_1: torch.Tensor,
        e_t: Optional[torch.Tensor] = None,
        e_ridge: Optional[torch.Tensor] = None,
        has_ridge: Optional[torch.Tensor] = None,
        e_decoy: Optional[torch.Tensor] = None,
        has_decoy: Optional[torch.Tensor] = None,
        lam: Optional[torch.Tensor] = None,
        is_dft_spliced: Optional[torch.Tensor] = None,
        is_static_inverse: Optional[torch.Tensor] = None,
        enable_1st_order: bool = True,
        enable_2nd_order: bool = False,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]] | Tuple[torch.Tensor, torch.Tensor]:
        """Computes (loss_thermo_1st, loss_thermo_2nd[, stats])."""
        device = frac_t.device
        num_graphs = cell_t.shape[0]
        zero_anchor = (w_cart.sum() + w_strain.sum()) * 0.0

        if not enable_1st_order and not enable_2nd_order:
            stats = {
                "thermo_1st_loss": 0.0,
                "thermo_2nd_loss": 0.0,
                "convex_gate_pass_rate": 0.0,
                "mean_pred_fmax": 0.0,
                "mean_pred_smax_gpa": 0.0,
            }
            return (zero_anchor, zero_anchor, stats) if return_stats else (zero_anchor, zero_anchor)

        frac_unwrap, cell_pred = self.build_1step_prediction_from_model_out(
            frac_t=frac_t, cell_t=cell_t, w_cart=w_cart, w_strain=w_strain, batch=batch, lam=lam
        )

        # Single-backward detached Prophet evaluation (shared for 1st-order surrogate & 2nd-order gate!)
        e_pred_det, forces_det, stress_det = self._eval_prophet_1st_order_detached(
            species=species, frac_pred=frac_unwrap, cell_pred=cell_pred, batch=batch
        )

        # Per-graph max|F| and max|sigma_Voigt| (GPa)
        f_atom_norm = torch.linalg.norm(forces_det, dim=-1)
        fmax_graph = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
        fmax_graph.scatter_reduce_(0, batch, f_atom_norm, reduce="amax", include_self=True)
        voigt_gpa_det = symmetric_stress_to_voigt_gpa(stress_det)
        smax_gpa_graph = torch.amax(torch.abs(voigt_gpa_det), dim=-1)

        not_spliced = (
            ~is_dft_spliced.to(device=device, dtype=torch.bool)
            if is_dft_spliced is not None
            else torch.ones((num_graphs,), dtype=torch.bool, device=device)
        )
        not_static = (
            ~is_static_inverse.to(device=device, dtype=torch.bool)
            if is_static_inverse is not None
            else torch.ones((num_graphs,), dtype=torch.bool, device=device)
        )
        gate_mask = (fmax_graph < self.gate_fmax) & (smax_gpa_graph < self.gate_smax_gpa) & not_spliced & not_static

        # --- 1. L_Thermo_1st: Saturated Boltzmann Ranking on Exact Force+Virial Surrogate ---
        loss_1st = zero_anchor
        if enable_1st_order:
            e_tilde = self.compute_exact_1st_order_surrogate_energy(
                frac_unwrap=frac_unwrap,
                cell_pred=cell_pred,
                e_pred_det=e_pred_det,
                forces_det=forces_det,
                stress_det=stress_det,
                batch=batch,
            )
            e1_f32 = e_1.to(torch.float32)

            # Build reference anchor matrix: [e_1 + m0, e_t, e_ridge, e_decoy] with finite validity masks
            # Explicitly mask out DFT-spliced samples (~is_dft_spliced) so 1st-order Prophet forces never pull back!
            e1_valid = torch.isfinite(e1_f32) & not_spliced
            ref_list = [(e1_f32 + self.m0_floor, e1_valid, 1.0)]
            if e_t is not None:
                et_f32 = e_t.to(torch.float32)
                et_valid = torch.isfinite(et_f32) & not_spliced
                ref_list.append((et_f32, et_valid, 1.0))
            if e_ridge is not None:
                er_f32 = e_ridge.to(torch.float32)
                r_mask = (
                    (has_ridge.to(torch.bool) & torch.isfinite(er_f32) & not_spliced)
                    if has_ridge is not None
                    else (torch.isfinite(er_f32) & not_spliced)
                )
                ref_list.append((er_f32, r_mask, 1.5))
            if e_decoy is not None:
                ed_f32 = e_decoy.to(torch.float32)
                d_mask = (
                    (has_decoy.to(torch.bool) & torch.isfinite(ed_f32) & not_spliced)
                    if has_decoy is not None
                    else (torch.isfinite(ed_f32) & not_spliced)
                )
                ref_list.append((ed_f32, d_mask, 1.0))

            # tau_E * log(1 + sum_{ref} w_ref * exp((e_tilde - e_ref) / tau_E)) via logsumexp([0, ...])
            logit_terms = [torch.zeros((num_graphs, 1), dtype=torch.float32, device=device)]
            for e_ref, valid_m, w_ref in ref_list:
                # Pre-sanitize e_ref BEFORE subtraction so PyTorch backward never evaluates 0.0 * NaN!
                e_ref_safe = torch.where(valid_m, e_ref, torch.zeros_like(e_tilde))
                delta_scaled = torch.clamp((e_tilde - e_ref_safe) / self.tau_e, max=40.0) + float(
                    torch.log(torch.tensor(w_ref))
                )
                delta_masked = torch.where(valid_m, delta_scaled, torch.full_like(delta_scaled, -1e20))
                logit_terms.append(delta_masked.unsqueeze(-1))

            all_logits = torch.cat(logit_terms, dim=-1)
            loss_1st = (self.tau_e * torch.logsumexp(all_logits, dim=-1)).mean()

        # --- 2. L_Thermo_2nd: Dual Convex-Basin Gated Force + Stress Deadzone Loss ---
        loss_2nd = zero_anchor
        if enable_2nd_order and gate_mask.any():
            gated_indices = torch.where(gate_mask)[0]
            max_k = max(1, int(round(self.max_2nd_order_fraction * num_graphs)))
            if gated_indices.numel() > max_k:
                perm = torch.randperm(gated_indices.numel(), device=device)[:max_k]
                sel_graphs = gated_indices[perm]
            else:
                sel_graphs = gated_indices

            # Map selected graphs to contiguous 0..B_sub-1
            graph_remap = torch.full((num_graphs,), -1, dtype=torch.long, device=device)
            graph_remap[sel_graphs] = torch.arange(sel_graphs.numel(), dtype=torch.long, device=device)
            node_sel = graph_remap[batch] >= 0

            sp_sub = species[node_sel]
            frac_sub = frac_unwrap[node_sel]
            batch_sub = graph_remap[batch[node_sel]]
            cell_sub = cell_pred[sel_graphs]
            b_sub = sel_graphs.numel()

            forces_2nd, stress_2nd = self._eval_prophet_2nd_order_subbatch(
                species_sub=sp_sub, frac_unwrap_sub=frac_sub, cell_sub=cell_sub, batch_sub=batch_sub
            )

            # Force deadzone Huber: rho_delta([||F_i||_2 - tau_F]_+)
            f_norm_sub = torch.sqrt(torch.sum(forces_2nd * forces_2nd, dim=-1) + 1e-12)
            f_excess = F.relu(f_norm_sub - self.deadzone_f)
            f_huber_node = F.huber_loss(
                f_excess, torch.zeros_like(f_excess), reduction="none", delta=self.huber_delta_f
            )
            counts_sub = torch.bincount(batch_sub, minlength=b_sub).clamp(min=1).to(torch.float32)
            f_graph_loss = torch.zeros((b_sub,), dtype=torch.float32, device=device)
            f_graph_loss.scatter_add_(0, batch_sub, f_huber_node)
            f_loss_mean = (f_graph_loss / counts_sub).mean()

            # Stress Voigt deadzone Huber (crucial for Wyckoff zero-force high-stress crystals!)
            voigt_2nd = symmetric_stress_to_voigt_gpa(stress_2nd)
            s_norm_sub = torch.sqrt(torch.sum(voigt_2nd * voigt_2nd, dim=-1) + 1e-12)
            s_excess = F.relu(s_norm_sub - self.deadzone_s_gpa)
            s_loss_mean = F.huber_loss(
                s_excess, torch.zeros_like(s_excess), reduction="mean", delta=self.huber_delta_s_gpa
            )

            loss_2nd = f_loss_mean + self.gamma_stress * s_loss_mean

        if return_stats:
            stats = {
                "thermo_1st_loss": float(loss_1st.detach().item()),
                "thermo_2nd_loss": float(loss_2nd.detach().item()),
                "convex_gate_pass_rate": float(gate_mask.to(torch.float32).mean().item()),
                "mean_pred_e_per_atom": float(e_pred_det.mean().item()),
                "mean_pred_fmax": float(fmax_graph.mean().item()),
                "mean_pred_smax_gpa": float(smax_gpa_graph.mean().item()),
            }
            return loss_1st, loss_2nd, stats
        return loss_1st, loss_2nd
