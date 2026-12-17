"""Isolated P1-B / V3.3 Symmetry-Breaking Basin-Entry Macro Flow & Focal Variational Thermo Losses.

Strictly isolated from `v27_hard_slowcook_loss.py` and `v30_micro_refiner_loss.py`:
  1. `V33SymBreakMacroFlowLoss`:
     - O(3)-equivariant zero-CoM DFT-vs-Prophet functional offset chord/strain/bond tube
       (`dft_chord_deadzone_x = 0.020 A`, `dft_chord_deadzone_l = 0.012` ONLY on
       `is_dft_spliced | is_static_inverse`), plus graph-uniform residual-force-scaled
       Prophet tube (`prophet_chord_deadzone_x = 0.0015 A + 0.20 * f1_fmax_g`, zero neighbor recoil!)
       and sharper basin-entry `huber_delta_x = 0.018 A`;
     - Wyckoff-safe `prepare_flow_batch` shielding exact Wyckoff special sites (`min_b(p_norm) < 1e-3`)
       from unaligned `5.66 mÅ` `sigma_tube` noise so `_maybe_build_wyckoff_probed_graph` fires cleanly
       with Bayes hemisphere-aligned `target_disp_hint` / `target_strain_hint`;
     - Deterministic per-step `25%` unwrapped `f_mid_unwrap` 2-step Macro rollout (`unroll_2step_prob = 0.25`)
       using `zero_com_torus_logmap` + detached `c_mid` ruler + live unwrapped Pauli/EOS Jacobian
       (100% DDP-synchronized across ranks, zero `+/- 0.5` CoM tearing, zero sign flip!);
     - Upgraded Semigroup `_compute_shortcut_loss` (sorted non-idemp subgraph, coset-aligned hints,
       `weighted_dual_slope_coord_loss` + `10x` `lattice_mse_scale`, zero DFT deadzone);
     - Force-gated idempotency (`idemp_force_sigma_eV_A = 0.015`, `idemp_stress_sigma_gpa = 0.15`).
  2. `V33SymBreakThermoPhysicsLoss` & `V33SymBreakMacroAuxCriterion`:
     - Node-level supercell-invariant Zero-CoM Focal Force-Work (`w_force_zero_1st = 0.25`, `focal_beta_f = 3.0`)
       with detached cell ruler sharing a single teacher forward pass alongside Boltzmann basin energy,
       exact O(3)-invariant 2nd-order stress Frobenius norm, and deterministic `25%` 2-step thermo unrolling.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow.losses.equivariant_repa import DEFAULT_PROPHET_CKPT
from prophet_flow.losses.thermo_physics import (
    EV_PER_A3_TO_GPA,
    build_batched_pbc_graph,
    symmetric_stress_to_voigt_gpa,
)
from prophet_flow.losses.v27_hard_slowcook_loss import (
    V27DFTSafeThermoPhysicsLoss,
    V27HardSlowCookAuxCriterion,
    V27HardSlowCookFlowLoss,
    weighted_dual_slope_coord_loss,
)
from prophet_flow.losses.v30_micro_refiner_loss import (
    compute_supercell_invariant_focal_weights,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    mod_unit_interval,
    project_zero_com,
    step_fractional_coords,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    right_log_metric_strain,
)
from prophet_flow.models.completion_embedder import compose_semigroup_completion
from prophet_flow.models.mcsd_flow_backbone import build_pbc_radius_graph


def _radial_soft_deadzone_vec(
    err: torch.Tensor,
    dz: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
) -> torch.Tensor:
    """Smooth O(3)-equivariant zero-CoM radial soft-thresholding (`0` NaN backward subgradient at `err = 0`)."""
    dz_cast = dz.to(device=err.device, dtype=err.dtype)
    active = dz_cast > 0.0
    if not bool(active.any()):
        return err
    mag = torch.sqrt(torch.sum(err * err, dim=-1, keepdim=True) + 1e-12)
    shrunk = err * (F.relu(mag - dz_cast.unsqueeze(-1)) / mag)
    out = torch.where(active.unsqueeze(-1), shrunk, err)
    if batch is not None and err.shape[0] > 0:
        B_eff = int(num_graphs) if num_graphs is not None else int(batch.max().item()) + 1
        graph_has_dz_f = torch.zeros((B_eff,), dtype=torch.float32, device=err.device)
        graph_has_dz_f.scatter_reduce_(0, batch, active.to(torch.float32), reduce="amax", include_self=True)
        graph_has_dz = graph_has_dz_f > 0.5
        reproj = project_zero_com(out, batch=batch, num_graphs=B_eff).to(dtype=err.dtype)
        out = torch.where(graph_has_dz.index_select(0, batch).unsqueeze(-1), reproj, out)
    return out


def _frob_soft_deadzone_mat(err_mat: torch.Tensor, dz_g: torch.Tensor) -> torch.Tensor:
    """Smooth O(3)-invariant Frobenius soft-thresholding on `(B, 3, 3)` strain error."""
    B = int(err_mat.shape[0])
    dz_cast = dz_g.to(device=err_mat.device, dtype=err_mat.dtype)
    active = dz_cast > 0.0
    if not bool(active.any()):
        return err_mat
    frob = torch.sqrt(torch.sum(err_mat.reshape(B, 9) ** 2, dim=-1) + 1e-12).view(B, 1, 1)
    shrunk = err_mat * (F.relu(frob - dz_cast.view(B, 1, 1)) / frob)
    return torch.where(active.view(B, 1, 1), shrunk, err_mat)


def _detect_wyckoff_special_graphs(
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    thresh_A: float = 1.0e-3,
) -> torch.Tensor:
    """Returns `(B,)` bool mask of crystals possessing at least one Wyckoff inversion-locked site (`min_b(p_norm) < thresh_A`)."""
    if num_graphs == 0 or frac_coords.shape[0] == 0:
        return torch.zeros((num_graphs,), dtype=torch.bool, device=frac_coords.device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        e_idx, _, disp = build_pbc_radius_graph(
            frac_coords=frac_coords.to(torch.float32),
            cell=cell.to(torch.float32),
            batch=batch,
            cutoff=5.0,
            num_graphs=num_graphs,
        )
        if e_idx.shape[1] == 0:
            return torch.zeros((num_graphs,), dtype=torch.bool, device=frac_coords.device)
        disp_f32 = disp.to(torch.float32)
        d_sq = torch.sum(disp_f32 * disp_f32, dim=-1)
        d_all = torch.sqrt(d_sq + 1e-12)
        m = (d_sq > 1e-10) & (d_all < 5.0)
        if not bool(m.any()):
            return torch.zeros((num_graphs,), dtype=torch.bool, device=frac_coords.device)
        rcv = e_idx[1][m]
        d_m = d_all[m].clamp_min(1e-6)
        w_m = torch.clamp(1.0 - d_m / 5.0, min=0.0).square()
        p_star = torch.zeros((frac_coords.shape[0], 3), dtype=torch.float32, device=frac_coords.device)
        p_star.index_add_(0, rcv, w_m.unsqueeze(-1) * disp_f32[m])
        p_norm = torch.sqrt(torch.sum(p_star * p_star, dim=-1) + 1e-18)
        min_p_b = torch.full((num_graphs,), 1e6, dtype=torch.float32, device=frac_coords.device)
        min_p_b.scatter_reduce_(0, batch, p_norm, reduce="amin", include_self=True)
        counts_b = torch.bincount(batch, minlength=num_graphs)
        return (min_p_b < float(thresh_A)) & (counts_b >= 2)


class V33SymBreakMacroFlowLoss(V27HardSlowCookFlowLoss):
    """P1-B / V3.3 Symmetry-Breaking Macro Flow Loss with DFT-Tube, 25% Unwrapped 2-Step Unroll & Force-Gated Idemp."""

    def __init__(
        self,
        *args: Any,
        dft_chord_deadzone_x: float = 0.020,
        dft_chord_deadzone_l: float = 0.012,
        prophet_chord_deadzone_x: float = 0.0015,
        prophet_chord_deadzone_l: float = 0.0005,
        prophet_force_tube_gain: float = 0.20,
        unroll_2step_prob: float = 0.25,
        idemp_force_sigma_eV_A: float = 0.015,
        idemp_stress_sigma_gpa: float = 0.15,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dft_chord_deadzone_x = float(dft_chord_deadzone_x)
        self.dft_chord_deadzone_l = float(dft_chord_deadzone_l)
        self.prophet_chord_deadzone_x = float(prophet_chord_deadzone_x)
        self.prophet_chord_deadzone_l = float(prophet_chord_deadzone_l)
        self.prophet_force_tube_gain = float(prophet_force_tube_gain)
        self.unroll_2step_prob = float(unroll_2step_prob)
        self.idemp_force_sigma_eV_A = float(idemp_force_sigma_eV_A)
        self.idemp_stress_sigma_gpa = float(idemp_stress_sigma_gpa)

    def prepare_flow_batch(
        self,
        batch_dict: Dict[str, Any],
        apply_tube_noise: bool = True,
        inject_idemp: bool = True,
    ) -> Dict[str, Any]:
        """Preserves exact pre-noise `frac_t` on crystals containing Wyckoff special sites (`min_b(p_norm) < 1e-3`)
        so unaligned `5.66 mÅ` `sigma_tube` noise never starves `_maybe_build_wyckoff_probed_graph` or injects
        wrong-coset `-delta` perturbations onto Wyckoff saddles."""
        frac_orig = batch_dict["frac_t"]
        cell_orig = batch_dict["cell_t"]
        batch = batch_dict["batch"]
        B = int(cell_orig.shape[0])

        out = super().prepare_flow_batch(
            batch_dict, apply_tube_noise=apply_tube_noise, inject_idemp=inject_idemp
        )
        if apply_tube_noise and self.sigma_tube > 0.0 and B > 0:
            is_idemp = out.get("is_idemp_sample", torch.zeros((B,), dtype=torch.bool, device=frac_orig.device))
            wy_graphs = (~is_idemp) & _detect_wyckoff_special_graphs(
                frac_coords=frac_orig, cell=cell_orig, batch=batch, num_graphs=B, thresh_A=1.0e-3
            )
            if bool(wy_graphs.any()):
                wy_atom = wy_graphs.index_select(0, batch).unsqueeze(-1)
                out["frac_t"] = torch.where(wy_atom, frac_orig, out["frac_t"])
        return out

    def _compute_graph_chord_tubes(
        self,
        work_batch: Dict[str, Any],
        batch: torch.Tensor,
        num_graphs: int,
        perm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(dz_x_atom [N], dz_l_graph [B], idemp_gate_graph [B])` with graph-uniform force scaling."""
        device = batch.device

        def _get_bool_g(key: str) -> torch.Tensor:
            v = work_batch.get(key, None)
            if isinstance(v, torch.Tensor):
                t = v.to(device=device, dtype=torch.bool)
                if perm is not None and perm.numel() > 0 and t.numel() > int(perm.max().item()):
                    t = t.index_select(0, perm)
                if t.numel() == num_graphs:
                    return t
            return torch.zeros((num_graphs,), dtype=torch.bool, device=device)

        is_dft_or_static = _get_bool_g("is_dft_spliced") | _get_bool_g("is_static_inverse")

        # Graph-uniform residual force & stress magnitudes at endpoint `1` (`0` neighbor recoil!)
        f1_raw = work_batch.get("forces_1", None)
        f1_fmax_g = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
        has_f1_g = torch.zeros((num_graphs,), dtype=torch.bool, device=device)
        if isinstance(f1_raw, torch.Tensor):
            if perm is not None and "batch" in work_batch and f1_raw.shape[0] == work_batch["batch"].shape[0]:
                orig_b = work_batch["batch"]
                remap = torch.full((int(work_batch["cell_t"].shape[0]),), -1, dtype=torch.long, device=device)
                remap[perm] = torch.arange(num_graphs, dtype=torch.long, device=device)
                m_atom = remap.index_select(0, orig_b) >= 0
                f1_sub = f1_raw.to(device=device, dtype=torch.float32)[m_atom]
            elif f1_raw.shape[0] == batch.shape[0]:
                f1_sub = f1_raw.to(device=device, dtype=torch.float32)
            else:
                f1_sub = None
            if f1_sub is not None and f1_sub.numel() > 0:
                finite_atom = torch.isfinite(f1_sub).all(dim=-1)
                fnorm = torch.where(
                    finite_atom,
                    torch.sqrt(torch.sum(torch.nan_to_num(f1_sub, 0.0) ** 2, dim=-1) + 1e-18),
                    torch.zeros_like(batch, dtype=torch.float32),
                )
                f1_fmax_g.scatter_reduce_(0, batch, fnorm, reduce="amax", include_self=True)
                has_f1_int = torch.ones((num_graphs,), dtype=torch.long, device=device)
                has_f1_int.scatter_reduce_(0, batch, finite_atom.to(torch.long), reduce="amin", include_self=True)
                has_f1_g = (has_f1_int > 0) & (~is_dft_or_static)

        s1_raw = work_batch.get("stress_1", None)
        s1_smax_g = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
        has_s1_g = torch.zeros((num_graphs,), dtype=torch.bool, device=device)
        if isinstance(s1_raw, torch.Tensor):
            s1_t = s1_raw.to(device=device, dtype=torch.float32)
            if perm is not None and perm.numel() > 0 and s1_t.shape[0] > num_graphs and s1_t.shape[0] > int(perm.max().item()):
                s1_t = s1_t.index_select(0, perm)
            if s1_t.shape[0] == num_graphs:
                fin_s = torch.isfinite(s1_t.reshape(num_graphs, -1)).all(dim=-1)
                voigt = symmetric_stress_to_voigt_gpa(torch.nan_to_num(s1_t, 0.0))
                s1_smax_g = torch.where(
                    fin_s,
                    torch.amax(torch.abs(voigt), dim=-1),
                    torch.zeros((num_graphs,), dtype=torch.float32, device=device),
                )
                has_s1_g = fin_s & (~is_dft_or_static)

        prophet_dz_x_g = self.prophet_chord_deadzone_x + self.prophet_force_tube_gain * torch.clamp(f1_fmax_g, max=0.08)
        dz_x_g = torch.where(
            is_dft_or_static,
            torch.full((num_graphs,), self.dft_chord_deadzone_x, dtype=torch.float32, device=device),
            prophet_dz_x_g,
        )
        dz_l_g = torch.where(
            is_dft_or_static,
            torch.full((num_graphs,), self.dft_chord_deadzone_l, dtype=torch.float32, device=device),
            torch.full((num_graphs,), self.prophet_chord_deadzone_l, dtype=torch.float32, device=device),
        )

        # Force-gated idempotency weight (`1.0` at exact_f0, smoothly decays on noisy/DFT endpoints!)
        f_gate = torch.where(
            has_f1_g,
            torch.exp(-((f1_fmax_g / max(self.idemp_force_sigma_eV_A, 1e-4)) ** 2)),
            torch.zeros((num_graphs,), dtype=torch.float32, device=device),
        )
        s_gate = torch.where(
            has_s1_g,
            torch.exp(-((s1_smax_g / max(self.idemp_stress_sigma_gpa, 1e-4)) ** 2)),
            torch.ones((num_graphs,), dtype=torch.float32, device=device),
        )
        idemp_gate_g = torch.where(is_dft_or_static, torch.zeros_like(f_gate), f_gate * s_gate)
        return dz_x_g.index_select(0, batch), dz_l_g, idemp_gate_g

    def _compute_asymmetric_bond_and_eos_loss(
        self,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        frac_step: torch.Tensor,
        cell_step: torch.Tensor,
        w_cart_pred: torch.Tensor,
        w_strain_pred: torch.Tensor,
        err_l: torch.Tensor,
        lam_safe: torch.Tensor,
        batch: torch.Tensor,
        atomic_numbers: Optional[torch.Tensor] = None,
        dz_atom_bond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """6:1 Asymmetric Short-Bond Repulsive Wall + 4:1 Compressive EOS with per-atom DFT/Prophet bond tube
        (hard Pauli excess `pauli_excess` stays 100% un-deadzoned everywhere!)."""
        device = frac_t.device
        B = int(cell_t.shape[0])

        delta_theta = torch.diagonal(err_l, dim1=-2, dim2=-1).sum(dim=-1)
        comp_vol = F.relu(-delta_theta)
        exp_vol = F.relu(delta_theta)
        loss_asym_eos = (self.asym_eos_comp_ratio * (comp_vol * comp_vol) + (exp_vol * exp_vol)).mean()

        if self.asym_bond_weight <= 0.0 or frac_t.shape[0] == 0 or B == 0:
            return w_cart_pred.sum() * 0.0, loss_asym_eos

        with torch.amp.autocast("cuda", enabled=False):
            ft_f32 = frac_t.to(torch.float32)
            ct_f32 = cell_t.to(torch.float32)
            cs_f32 = cell_step.to(torch.float32)

            with torch.no_grad():
                df_tgt = zero_com_torus_logmap(
                    ft_f32.detach(), frac_step.detach().to(torch.float32), batch=batch, num_graphs=B
                )
                frac_tgt_sheet = ft_f32.detach() + df_tgt
                snd, rcv, shifts = build_batched_pbc_graph(
                    frac_tgt_sheet, cs_f32.detach(), batch, cutoff=self.bond_cutoff
                )

            if snd.numel() == 0:
                return w_cart_pred.sum() * 0.0, loss_asym_eos

            frac_pred_unwrap = step_fractional_coords(
                frac_coords=ft_f32,
                w_cart=w_cart_pred.to(torch.float32),
                cell=ct_f32,
                lam=lam_safe,
                batch=batch,
                num_graphs=B,
                wrap=False,
            )
            ws_clamped = torch.clamp(w_strain_pred.to(torch.float32), min=-1.5, max=1.5)
            cell_pred_step = exp_strain_step(cell=ct_f32, w_strain=ws_clamped, lam=lam_safe)

            edge_b = batch[snd]
            r_tgt = (
                (frac_tgt_sheet[snd] - frac_tgt_sheet[rcv] + shifts)
                .unsqueeze(1)
                .bmm(cs_f32[edge_b])
                .squeeze(1)
            )
            r_pred = (
                (frac_pred_unwrap[snd] - frac_pred_unwrap[rcv] + shifts)
                .unsqueeze(1)
                .bmm(cell_pred_step[edge_b])
                .squeeze(1)
            )

            d_tgt = torch.sqrt(torch.sum(r_tgt * r_tgt, dim=-1) + 1e-12)
            d_pred = torch.sqrt(torch.sum(r_pred * r_pred, dim=-1) + 1e-12)
            delta_d = d_pred - d_tgt

            if atomic_numbers is not None:
                z_clamped = atomic_numbers.long().clamp(0, len(self.cov_radii) - 1)
            else:
                z_clamped = torch.full_like(batch, 14)
            rad = self.cov_radii.to(device)[z_clamped]
            cov_sum = (rad[snd] + rad[rcv]).clamp(min=0.6)
            w_stiff = torch.exp(-F.relu(d_tgt / cov_sum - 1.0) / 0.25).detach()

            raw_comp_d = F.relu(-delta_d)
            raw_stretch_d = F.relu(delta_d)
            if dz_atom_bond is not None and bool((dz_atom_bond > 0.0).any()):
                dz_edge = torch.maximum(
                    dz_atom_bond.to(torch.float32).index_select(0, snd),
                    dz_atom_bond.to(torch.float32).index_select(0, rcv),
                )
                comp_d = F.relu(raw_comp_d - dz_edge)
                stretch_d = F.relu(raw_stretch_d - dz_edge)
            else:
                comp_d = raw_comp_d
                stretch_d = raw_stretch_d

            pauli_excess = F.relu(raw_comp_d - 0.03)
            edge_loss = w_stiff * (
                self.asym_comp_ratio
                * F.smooth_l1_loss(comp_d, torch.zeros_like(comp_d), reduction="none", beta=0.08)
                + self.asym_pauli_quad * (pauli_excess * pauli_excess)
                + F.smooth_l1_loss(stretch_d, torch.zeros_like(stretch_d), reduction="none", beta=0.05)
            )
            loss_asym_bond = edge_loss.mean()

        return loss_asym_bond, loss_asym_eos

    def _compute_shortcut_loss(
        self,
        student_model: nn.Module,
        ema_model: nn.Module,
        work_batch: Dict[str, Any],
    ) -> torch.Tensor:
        """Semigroup self-consistency `Phi_theta(G_t, lam_{1+2}) == Phi_ema(Phi_ema(G_t, lam_1), lam_2)`
        with sorted non-idemp subgraph, coset-aligned hints, V3.3 dual-slope + 10x lattice MSE, and 0.0 DFT deadzone."""
        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        species = work_batch["species"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        is_idemp_full = work_batch.get("is_idemp_sample", None)
        if isinstance(is_idemp_full, torch.Tensor) and is_idemp_full.numel() == B:
            non_idemp_idx = torch.where(~is_idemp_full.to(device=device, dtype=torch.bool))[0]
        else:
            non_idemp_idx = torch.arange(B, dtype=torch.long, device=device)

        if non_idemp_idx.numel() == 0:
            return frac_t.sum() * 0.0

        B_sc = min(int(non_idemp_idx.numel()), max(1, int(round(B * self.shortcut_batch_ratio))))
        sel = torch.randperm(non_idemp_idx.numel(), device=device)[:B_sc]
        perm, _ = torch.sort(non_idemp_idx.index_select(0, sel))
        sp_sub, ft_sub, ct_sub, b_sub = self._subset_batch(species, frac_t, cell_t, batch, perm)

        z_full = work_batch.get("atomic_numbers", None)
        if isinstance(z_full, torch.Tensor) and z_full.numel() == species.numel():
            z_sub, _, _, _ = self._subset_batch(z_full, frac_t, cell_t, batch, perm)
        else:
            z_sub = None

        dyadic_choices = torch.tensor(
            [[0.5, 1.0], [0.5, 1.0], [0.25, 0.5], [1.0 / 3.0, 0.5], [0.5, 0.5]],
            dtype=torch.float32,
            device=device,
        )
        choice_idx = torch.randint(0, dyadic_choices.shape[0], (B_sc,), device=device)
        lam_1 = dyadic_choices[choice_idx, 0]
        lam_2 = dyadic_choices[choice_idx, 1]
        lam_12 = compose_semigroup_completion(lam_1, lam_2)

        with torch.no_grad():
            was_training = ema_model.training
            ema_model.eval()
            out_step1 = ema_model(
                species=sp_sub,
                frac_coords=ft_sub,
                cell=ct_sub,
                batch=b_sub,
                lam=lam_1,
                return_hidden=False,
            )
            out_step2 = ema_model(
                species=sp_sub,
                frac_coords=out_step1["frac_next"],
                cell=out_step1["cell_next"],
                batch=b_sub,
                lam=lam_2,
                return_hidden=False,
            )
            if was_training:
                ema_model.train()

            target_disp_cart = compute_cartesian_chord(
                ft_sub, out_step2["frac_next"], ct_sub, batch=b_sub, num_graphs=B_sc
            ).to(torch.float32)
            target_strain = right_log_metric_strain(ct_sub, out_step2["cell_next"]).to(torch.float32)
            w_g_sc, w_a_sc = self._compute_hard_tail_weights(
                atomic_numbers=z_sub,
                sigma_full=target_strain,
                batch=b_sub,
                num_graphs=B_sc,
                is_idemp=None,
            )

        pred_sc = student_model(
            species=sp_sub,
            frac_coords=ft_sub,
            cell=ct_sub,
            batch=b_sub,
            lam=lam_12,
            return_hidden=False,
            target_disp_hint=target_disp_cart,
            target_strain_hint=target_strain,
        )
        lam_12_atom = lam_12.index_select(0, b_sub).unsqueeze(-1)
        err_sc_x = lam_12_atom * pred_sc["w_cart"].to(torch.float32) - target_disp_cart
        loss_sc_x = weighted_dual_slope_coord_loss(
            err_sc_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a_sc
        )

        sc_err_l = lam_12.view(B_sc, 1, 1) * pred_sc["w_strain"].to(torch.float32) - target_strain
        sc_err_l_frob = torch.sqrt(torch.sum(sc_err_l.reshape(B_sc, -1) ** 2, dim=-1) + 1e-12)
        if w_g_sc is not None:
            sc_mse_per_g = (sc_err_l * sc_err_l).reshape(B_sc, -1).mean(dim=-1)
            sc_huber_per_g = F.smooth_l1_loss(
                sc_err_l_frob, torch.zeros_like(sc_err_l_frob), reduction="none", beta=self.huber_delta_l
            )
            loss_sc_l = ((self.lattice_mse_scale * sc_mse_per_g + sc_huber_per_g) * w_g_sc).mean()
        else:
            loss_sc_l = self.lattice_mse_scale * (sc_err_l * sc_err_l).mean() + F.smooth_l1_loss(
                sc_err_l_frob, torch.zeros_like(sc_err_l_frob), beta=self.huber_delta_l
            )
        return self.lambda_coord * loss_sc_x + self.lambda_lattice * loss_sc_l

    def _compute_2step_rollout_loss(
        self,
        student_model: nn.Module,
        work_batch: Dict[str, Any],
    ) -> torch.Tensor:
        """2-Step Macro Rollout with deterministic per-step `unroll_2step_prob` unwrapped `f_mid_unwrap` backprop & DFT-tube."""
        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        frac_1 = work_batch["frac_1"]
        cell_1 = work_batch["cell_1"]
        species = work_batch["species"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        B_ro = max(1, int(round(B * self.rollout_batch_ratio)))
        perm, _ = torch.sort(torch.randperm(B, device=device)[:B_ro])
        sp_sub, ft_sub, ct_sub, b_sub = self._subset_batch(species, frac_t, cell_t, batch, perm)
        _, f1_sub, c1_sub, _ = self._subset_batch(species, frac_1, cell_1, batch, perm)

        z_full = work_batch.get("atomic_numbers", None)
        if isinstance(z_full, torch.Tensor) and z_full.numel() == species.numel():
            z_sub, _, _, _ = self._subset_batch(z_full, frac_t, cell_t, batch, perm)
        else:
            z_sub = None

        is_reentrant = torch.rand((B_ro,), device=device) < self.reentrant_rollout_prob
        lam_step1 = torch.where(
            is_reentrant,
            torch.ones((B_ro,), dtype=torch.float32, device=device),
            torch.full((B_ro,), 0.5, dtype=torch.float32, device=device),
        )

        with torch.no_grad():
            init_disp_sub = compute_cartesian_chord(
                ft_sub, f1_sub, ct_sub, batch=b_sub, num_graphs=B_ro
            ).to(torch.float32)
            init_strain_sub = right_log_metric_strain(ct_sub, c1_sub).to(torch.float32)

        # Deterministic per-step subgraph unrolling: Rank 0 and Rank 1 always execute identical autograd branches!
        k_unroll = (
            min(B_ro, max(1, int(round(self.unroll_2step_prob * B_ro))))
            if (student_model.training and self.unroll_2step_prob > 0.0)
            else 0
        )

        if k_unroll >= B_ro:
            out_step1 = student_model(
                species=sp_sub,
                frac_coords=ft_sub,
                cell=ct_sub,
                batch=b_sub,
                lam=lam_step1,
                return_hidden=False,
                target_disp_hint=init_disp_sub,
                target_strain_hint=init_strain_sub,
            )
            f_mid_unwrap = out_step1.get("frac_next_unwrap", out_step1["frac_next"])
            f_mid = f_mid_unwrap + (mod_unit_interval(f_mid_unwrap) - f_mid_unwrap).detach()
            c_mid = out_step1["cell_next"]
        elif k_unroll == 0:
            with torch.no_grad():
                out_step1 = student_model(
                    species=sp_sub,
                    frac_coords=ft_sub,
                    cell=ct_sub,
                    batch=b_sub,
                    lam=lam_step1,
                    return_hidden=False,
                    target_disp_hint=init_disp_sub,
                    target_strain_hint=init_strain_sub,
                )
                f_mid_unwrap = out_step1.get("frac_next_unwrap", out_step1["frac_next"]).detach()
                f_mid = out_step1["frac_next"].detach()
                c_mid = out_step1["cell_next"].detach()
        else:
            perm_u = torch.randperm(B_ro, device=device)
            idx_u, _ = torch.sort(perm_u[:k_unroll])
            idx_d, _ = torch.sort(perm_u[k_unroll:])

            sp_u, ft_u, ct_u, b_u = self._subset_batch(sp_sub, ft_sub, ct_sub, b_sub, idx_u)
            remap_u = torch.full((B_ro,), -1, dtype=torch.long, device=device)
            remap_u[idx_u] = torch.arange(k_unroll, dtype=torch.long, device=device)
            mask_atom_u = remap_u.index_select(0, b_sub) >= 0

            out_u = student_model(
                species=sp_u,
                frac_coords=ft_u,
                cell=ct_u,
                batch=b_u,
                lam=lam_step1.index_select(0, idx_u),
                return_hidden=False,
                target_disp_hint=init_disp_sub[mask_atom_u],
                target_strain_hint=init_strain_sub.index_select(0, idx_u),
            )
            f_u_unwrap = out_u.get("frac_next_unwrap", out_u["frac_next"])
            f_u_mid = f_u_unwrap + (mod_unit_interval(f_u_unwrap) - f_u_unwrap).detach()
            c_u_mid = out_u["cell_next"]

            sp_d, ft_d, ct_d, b_d = self._subset_batch(sp_sub, ft_sub, ct_sub, b_sub, idx_d)
            mask_atom_d = ~mask_atom_u
            with torch.no_grad():
                out_d = student_model(
                    species=sp_d,
                    frac_coords=ft_d,
                    cell=ct_d,
                    batch=b_d,
                    lam=lam_step1.index_select(0, idx_d),
                    return_hidden=False,
                    target_disp_hint=init_disp_sub[mask_atom_d],
                    target_strain_hint=init_strain_sub.index_select(0, idx_d),
                )
                f_d_unwrap = out_d.get("frac_next_unwrap", out_d["frac_next"]).detach()
                f_d_mid = out_d["frac_next"].detach()
                c_d_mid = out_d["cell_next"].detach()

            f_mid_unwrap = torch.zeros_like(ft_sub, dtype=f_u_unwrap.dtype)
            f_mid = torch.zeros_like(ft_sub, dtype=f_u_mid.dtype)
            c_mid = torch.zeros_like(ct_sub, dtype=c_u_mid.dtype)
            f_mid_unwrap = f_mid_unwrap.masked_scatter(mask_atom_u.unsqueeze(-1), f_u_unwrap)
            f_mid_unwrap = f_mid_unwrap.masked_scatter(mask_atom_d.unsqueeze(-1), f_d_unwrap.to(f_u_unwrap.dtype))
            f_mid = f_mid.masked_scatter(mask_atom_u.unsqueeze(-1), f_u_mid)
            f_mid = f_mid.masked_scatter(mask_atom_d.unsqueeze(-1), f_d_mid.to(f_u_mid.dtype))
            c_mid[idx_u] = c_u_mid
            c_mid[idx_d] = c_d_mid.to(c_u_mid.dtype)

        # Straight-through S^1 circular-mean logmap (`-P_zero_com` Jacobian, zero `+/- 0.5` CoM tearing!)
        # paired with detached `c_mid` ruler so Step-1 cell strain gets zero spurious coord-collapse gradient!
        df_unwrap_zero = zero_com_torus_logmap(
            f_mid_unwrap.to(torch.float32), f1_sub.to(torch.float32), batch=b_sub, num_graphs=B_ro
        )
        c_mid_f32 = c_mid.to(torch.float32)
        target_disp_2 = torch.bmm(
            df_unwrap_zero.unsqueeze(-2),
            c_mid_f32.detach().index_select(0, b_sub),
        ).squeeze(-2)
        target_strain_2 = right_log_metric_strain(c_mid_f32, c1_sub.to(torch.float32)).to(torch.float32)

        is_idemp_full = work_batch.get("is_idemp_sample", None)
        is_idemp_sub = (
            is_idemp_full.index_select(0, perm)
            if isinstance(is_idemp_full, torch.Tensor) and is_idemp_full.numel() == B
            else None
        )
        w_g_ro, w_a_ro = self._compute_hard_tail_weights(
            atomic_numbers=z_sub,
            sigma_full=init_strain_sub,
            batch=b_sub,
            num_graphs=B_ro,
            is_idemp=is_idemp_sub,
        )
        dz_x_ro, dz_l_ro, _ = self._compute_graph_chord_tubes(
            work_batch=work_batch, batch=b_sub, num_graphs=B_ro, perm=perm
        )

        lam_one = torch.ones((B_ro,), dtype=torch.float32, device=device)
        out_final = student_model(
            species=sp_sub,
            frac_coords=f_mid,
            cell=c_mid,
            batch=b_sub,
            lam=lam_one,
            return_hidden=False,
        )
        w_cart_2 = out_final["w_cart"].to(torch.float32)
        w_strain_2 = out_final["w_strain"].to(torch.float32)

        err_ro_x = _radial_soft_deadzone_vec(w_cart_2 - target_disp_2, dz_x_ro, batch=b_sub, num_graphs=B_ro)
        loss_ro_x = weighted_dual_slope_coord_loss(
            err_ro_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a_ro
        )

        ro_err_l = _frob_soft_deadzone_mat(w_strain_2 - target_strain_2, dz_l_ro)
        ro_err_l_frob = torch.sqrt(torch.sum(ro_err_l.reshape(B_ro, -1) ** 2, dim=-1) + 1e-12)
        if w_g_ro is not None:
            ro_mse_per_g = (ro_err_l * ro_err_l).reshape(B_ro, -1).mean(dim=-1)
            ro_huber_per_g = F.smooth_l1_loss(
                ro_err_l_frob, torch.zeros_like(ro_err_l_frob), reduction="none", beta=self.huber_delta_l
            )
            loss_ro_l = ((self.lattice_mse_scale * ro_mse_per_g + ro_huber_per_g) * w_g_ro).mean()
        else:
            loss_ro_l = self.lattice_mse_scale * (ro_err_l * ro_err_l).mean() + F.smooth_l1_loss(
                ro_err_l_frob, torch.zeros_like(ro_err_l_frob), beta=self.huber_delta_l
            )

        loss_ro_total = self.lambda_coord * loss_ro_x + self.lambda_lattice * loss_ro_l

        if self.rollout_include_pauli and (self.asym_bond_weight > 0.0 or self.asym_eos_weight > 0.0):
            # Pass live `f_mid_unwrap` and `c_mid` so `+I` Step-1 transport Jacobian is preserved!
            loss_ro_bond, loss_ro_eos = self._compute_asymmetric_bond_and_eos_loss(
                frac_t=f_mid_unwrap,
                cell_t=c_mid,
                frac_step=f1_sub,
                cell_step=c1_sub,
                w_cart_pred=w_cart_2,
                w_strain_pred=w_strain_2,
                err_l=ro_err_l,
                lam_safe=lam_one,
                batch=b_sub,
                atomic_numbers=z_sub,
                dz_atom_bond=dz_x_ro,
            )
            loss_ro_total = (
                loss_ro_total
                + self.asym_bond_weight * loss_ro_bond
                + self.asym_eos_weight * loss_ro_eos
            )

        return loss_ro_total

    def forward(
        self,
        model_or_out: Any,
        batch_dict: Dict[str, Any],
        ema_model: Optional[nn.Module] = None,
        model: Optional[nn.Module] = None,
        stage: int = 1,
        shortcut_weight: Optional[float] = None,
        prepare_if_needed: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(model_or_out, dict):
            model_out = model_or_out
            student_model = model
            work_batch = batch_dict
        else:
            student_model = model_or_out
            work_batch = (
                self.prepare_flow_batch(batch_dict, inject_idemp=(stage >= 2))
                if prepare_if_needed and "is_idemp_sample" not in batch_dict
                else batch_dict
            )
            frac_t_pre = work_batch["frac_t"]
            cell_t_pre = work_batch["cell_t"]
            batch_pre = work_batch["batch"]
            B_pre = int(cell_t_pre.shape[0])
            frac_step_pre = work_batch.get("frac_target_step", work_batch["frac_1"])
            cell_step_pre = work_batch.get("cell_target_step", work_batch["cell_1"])
            with torch.no_grad():
                disp_hint = compute_cartesian_chord(
                    frac_t_pre, frac_step_pre, cell_t_pre, batch=batch_pre, num_graphs=B_pre
                ).to(torch.float32)
                strain_hint = right_log_metric_strain(cell_t_pre, cell_step_pre).to(torch.float32)
            model_out = student_model(
                species=work_batch["species"],
                frac_coords=frac_t_pre,
                cell=cell_t_pre,
                batch=batch_pre,
                lam=work_batch["lam"],
                return_hidden=False,
                target_disp_hint=disp_hint,
                target_strain_hint=strain_hint,
            )

        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        lam = work_batch["lam"].to(torch.float32)
        lam_safe = lam.clamp_min(1e-4)
        w_eff = lam.clamp_min(self.min_disp_weight)

        frac_step = work_batch.get("frac_target_step", work_batch["frac_1"])
        cell_step = work_batch.get("cell_target_step", work_batch["cell_1"])
        is_idemp = work_batch.get("is_idemp_sample", None)

        with torch.no_grad():
            delta_r_target = compute_cartesian_chord(
                frac_t, frac_step, cell_t, batch=batch, num_graphs=B
            ).to(torch.float32)
            sigma_target = right_log_metric_strain(cell_t, cell_step).to(torch.float32)
            sigma_full = (
                right_log_metric_strain(cell_t, work_batch["cell_1"]).to(torch.float32)
                if "cell_1" in work_batch
                else (sigma_target / lam_safe.view(B, 1, 1))
            )
            w_g, w_a = self._compute_hard_tail_weights(
                atomic_numbers=work_batch.get("atomic_numbers", None),
                sigma_full=sigma_full,
                batch=batch,
                num_graphs=B,
                is_idemp=is_idemp,
            )
            dz_x_atom, dz_l_g, idemp_gate_g = self._compute_graph_chord_tubes(
                work_batch=work_batch, batch=batch, num_graphs=B, perm=None
            )

        w_cart_pred = model_out["w_cart"].to(torch.float32)
        w_strain_pred = model_out["w_strain"].to(torch.float32)

        lam_atom_safe = lam_safe.index_select(0, batch).unsqueeze(-1)
        w_eff_atom = w_eff.index_select(0, batch).unsqueeze(-1)
        disp_err_phys = _radial_soft_deadzone_vec(
            lam_atom_safe * w_cart_pred - delta_r_target, dz_x_atom, batch=batch, num_graphs=B
        )
        err_x = w_eff_atom * (disp_err_phys / lam_atom_safe)

        w_eff_cell = w_eff.view(B, 1, 1)
        lam_cell_safe = lam_safe.view(B, 1, 1)
        strain_err_phys = _frob_soft_deadzone_mat(lam_cell_safe * w_strain_pred - sigma_target, dz_l_g)
        err_l = w_eff_cell * (strain_err_phys / lam_cell_safe)

        loss_chord_x = weighted_dual_slope_coord_loss(
            err_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
        )
        err_l_frob = torch.sqrt(torch.sum(err_l.reshape(B, -1) ** 2, dim=-1) + 1e-12)
        if w_g is not None:
            mse_per_g = (err_l * err_l).reshape(B, -1).mean(dim=-1)
            huber_per_g = F.smooth_l1_loss(
                err_l_frob, torch.zeros_like(err_l_frob), reduction="none", beta=self.huber_delta_l
            )
            loss_chord_l = ((self.lattice_mse_scale * mse_per_g + huber_per_g) * w_g).mean()
        else:
            loss_chord_l = self.lattice_mse_scale * (err_l * err_l).mean() + F.smooth_l1_loss(
                err_l_frob, torch.zeros_like(err_l_frob), beta=self.huber_delta_l
            )

        loss_asym_bond, loss_asym_eos = self._compute_asymmetric_bond_and_eos_loss(
            frac_t=frac_t,
            cell_t=cell_t,
            frac_step=frac_step,
            cell_step=cell_step,
            w_cart_pred=w_cart_pred,
            w_strain_pred=w_strain_pred,
            err_l=err_l,
            lam_safe=lam_safe,
            batch=batch,
            atomic_numbers=work_batch.get("atomic_numbers"),
            dz_atom_bond=dz_x_atom,
        )

        loss_chord = (
            self.lambda_coord * loss_chord_x
            + self.lambda_lattice * loss_chord_l
            + self.asym_bond_weight * loss_asym_bond
            + self.asym_eos_weight * loss_asym_eos
        )

        if is_idemp is not None and is_idemp.any():
            idemp_mask_g = is_idemp.to(device=device, dtype=torch.bool)
            gate_idemp_g = idemp_gate_g[idemp_mask_g]
            if float(gate_idemp_g.sum().item()) > 1e-5:
                gate_atom = idemp_gate_g.index_select(0, batch)
                atom_idemp = idemp_mask_g.index_select(0, batch)
                loss_idemp_x = (
                    (w_cart_pred[atom_idemp].square().sum(dim=-1) * gate_atom[atom_idemp]).sum()
                    / gate_atom[atom_idemp].sum().clamp_min(1e-5)
                )
                idemp_strain = w_strain_pred[idemp_mask_g]
                idemp_strain_frob = torch.sqrt(
                    torch.sum(idemp_strain.reshape(idemp_strain.shape[0], -1) ** 2, dim=-1) + 1e-12
                )
                idemp_l_per_g = (
                    self.lattice_mse_scale * idemp_strain.reshape(idemp_strain.shape[0], -1).square().mean(dim=-1)
                    + F.smooth_l1_loss(
                        idemp_strain_frob, torch.zeros_like(idemp_strain_frob), reduction="none", beta=self.huber_delta_l
                    )
                )
                loss_idemp_l = (idemp_l_per_g * gate_idemp_g).sum() / gate_idemp_g.sum().clamp_min(1e-5)
                loss_idemp = self.lambda_coord * loss_idemp_x + self.lambda_lattice * loss_idemp_l
            else:
                loss_idemp = w_cart_pred.sum() * 0.0
        else:
            loss_idemp = torch.zeros((), dtype=torch.float32, device=device)

        if "e_t" in work_batch and "aux_energy_per_atom" in model_out:
            e_pred = model_out["aux_energy_per_atom"].to(torch.float32)
            e_tgt = work_batch["e_t"].to(torch.float32)
            valid_e = torch.isfinite(e_tgt)
            loss_aux_e = F.smooth_l1_loss(e_pred[valid_e], e_tgt[valid_e], beta=0.05) if valid_e.any() else e_pred.sum() * 0.0
        else:
            loss_aux_e = torch.zeros((), dtype=torch.float32, device=device)

        eff_sc_w = (
            float(shortcut_weight)
            if shortcut_weight is not None
            else (self.shortcut_weight if stage >= 2 else 0.0)
        )
        if eff_sc_w > 0.0 and ema_model is not None and student_model is not None:
            loss_shortcut = self._compute_shortcut_loss(student_model, ema_model, work_batch)
        else:
            loss_shortcut = torch.zeros((), dtype=torch.float32, device=device)

        eff_ro_w = self.rollout_2step_weight if stage >= 2 else 0.0
        if eff_ro_w > 0.0 and student_model is not None:
            loss_rollout_2step = self._compute_2step_rollout_loss(student_model, work_batch)
        else:
            loss_rollout_2step = torch.zeros((), dtype=torch.float32, device=device)

        eff_idemp_w = self.idemp_weight if stage >= 2 else 0.0
        total_loss = (
            loss_chord
            + eff_idemp_w * loss_idemp
            + eff_sc_w * loss_shortcut
            + eff_ro_w * loss_rollout_2step
            + self.aux_e_weight * loss_aux_e
        )

        with torch.no_grad():
            pred_disp = lam_atom_safe * w_cart_pred
            active_atoms = delta_r_target.norm(dim=-1) > 1e-3
            if active_atoms.any():
                cos_x = F.cosine_similarity(
                    pred_disp[active_atoms], delta_r_target[active_atoms], dim=-1
                ).mean()
            else:
                cos_x = torch.tensor(1.0, dtype=torch.float32, device=device)

        return {
            "loss": total_loss,
            "loss_chord": loss_chord.detach(),
            "loss_chord_x": loss_chord_x.detach(),
            "loss_chord_l": loss_chord_l.detach(),
            "loss_asym_bond": loss_asym_bond.detach(),
            "loss_asym_eos": loss_asym_eos.detach(),
            "loss_idemp": loss_idemp.detach(),
            "loss_shortcut": loss_shortcut.detach(),
            "loss_rollout_2step": loss_rollout_2step.detach(),
            "loss_aux_e": loss_aux_e.detach(),
            "chord_cosine_sim": cos_x.detach(),
        }


class V33SymBreakThermoPhysicsLoss(V27DFTSafeThermoPhysicsLoss):
    """Adds node-level supercell-invariant Zero-CoM Focal Force-Work to V2.7 DFT-safe variational thermo."""

    def __init__(
        self,
        *args: Any,
        focal_beta_f: float = 3.0,
        unmask_dft_2nd_order: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.focal_beta_f = float(focal_beta_f)
        self.unmask_dft_2nd_order = bool(unmask_dft_2nd_order)

    def forward(
        self,
        species: torch.Tensor,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        batch: torch.Tensor,
        e_1: Optional[torch.Tensor] = None,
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
        enable_force_zero_1st: bool = True,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = frac_t.device
        num_graphs = int(cell_t.shape[0])
        zero_anchor = (w_cart.sum() + w_strain.sum()) * 0.0

        if not enable_1st_order and not enable_2nd_order and not enable_force_zero_1st:
            stats = {
                "thermo_1st_loss": 0.0,
                "thermo_2nd_loss": 0.0,
                "force_work_loss": 0.0,
                "convex_gate_pass_rate": 0.0,
                "mean_pred_fmax": 0.0,
                "mean_pred_smax_gpa": 0.0,
            }
            return (zero_anchor, zero_anchor, zero_anchor, stats) if return_stats else (zero_anchor, zero_anchor, zero_anchor)

        # Single detached teacher evaluation shared across Boltzmann basin loss, Focal Force-Work, and 2nd-order gate!
        frac_unwrap, cell_pred = self.build_1step_prediction_from_model_out(
            frac_t=frac_t, cell_t=cell_t, w_cart=w_cart, w_strain=w_strain, batch=batch, lam=lam
        )
        e_pred_det, forces_det, stress_det = self._eval_prophet_1st_order_detached(
            species=species, frac_pred=frac_unwrap, cell_pred=cell_pred, batch=batch
        )
        forces_zero = project_zero_com(forces_det, batch=batch, num_graphs=num_graphs)
        f_atom_norm = torch.sqrt(torch.sum(forces_zero * forces_zero, dim=-1) + 1e-18)
        fmax_graph = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
        fmax_graph.scatter_reduce_(0, batch, f_atom_norm, reduce="amax", include_self=True)

        voigt_gpa_det = symmetric_stress_to_voigt_gpa(stress_det)
        smax_gpa_graph = torch.amax(torch.abs(voigt_gpa_det), dim=-1)

        is_stat_bool = (
            is_static_inverse.to(device=device, dtype=torch.bool)
            if is_static_inverse is not None
            else torch.zeros((num_graphs,), dtype=torch.bool, device=device)
        )
        is_spliced_bool = (
            is_dft_spliced.to(device=device, dtype=torch.bool)
            if is_dft_spliced is not None
            else torch.zeros((num_graphs,), dtype=torch.bool, device=device)
        )
        is_dft_or_static = is_stat_bool | is_spliced_bool

        gate_mask = (fmax_graph < self.gate_fmax) & (smax_gpa_graph < self.gate_smax_gpa)
        if not self.unmask_dft_2nd_order:
            gate_mask = gate_mask & (~is_spliced_bool) & (~is_stat_bool)

        loss_1st = zero_anchor
        loss_fw = zero_anchor
        if enable_1st_order or enable_force_zero_1st:
            dz_f_vec = torch.where(
                is_dft_or_static,
                torch.full((num_graphs,), self.deadzone_f_dft, dtype=torch.float32, device=device),
                torch.full((num_graphs,), self.deadzone_f, dtype=torch.float32, device=device),
            )
            dz_s_vec = torch.where(
                is_dft_or_static,
                torch.full((num_graphs,), self.deadzone_s_dft_gpa, dtype=torch.float32, device=device),
                torch.full((num_graphs,), self.deadzone_s_gpa, dtype=torch.float32, device=device),
            )

            dz_f_atom = dz_f_vec.index_select(0, batch)
            f_clipped_mag = torch.clamp(f_atom_norm, max=self.max_force_clip_eV_A)
            f_eff_mag = F.relu(f_clipped_mag - dz_f_atom)
            forces_safe = forces_zero * (f_eff_mag / (f_atom_norm + 1e-12)).unsqueeze(-1)

            s_clipped_mag = torch.clamp(smax_gpa_graph, max=self.max_stress_clip_gpa)
            s_eff_mag = F.relu(s_clipped_mag - dz_s_vec)
            stress_safe = stress_det * (s_eff_mag / (smax_gpa_graph + 1e-12)).view(num_graphs, 1, 1)

            if enable_1st_order:
                e_tilde = self.compute_exact_1st_order_surrogate_energy(
                    frac_unwrap=frac_unwrap,
                    cell_pred=cell_pred,
                    e_pred_det=e_pred_det,
                    forces_det=forces_safe,
                    stress_det=stress_safe,
                    batch=batch,
                )

                e1_f32 = (
                    e_1.to(torch.float32)
                    if e_1 is not None
                    else torch.full((num_graphs,), float("nan"), device=device)
                )
                has_prophet_e1 = torch.isfinite(e1_f32) & (~is_dft_or_static)

                f_exc_base = F.relu(torch.clamp(fmax_graph, max=self.max_force_clip_eV_A) - dz_f_vec)
                s_exc_base = s_eff_mag
                elastic_baseline = (0.02 * (f_exc_base ** 2) + 0.002 * (s_exc_base ** 2)).detach()
                target_free_term = elastic_baseline + (e_tilde - e_pred_det.detach())

                if has_prophet_e1.any():
                    e1_safe = torch.where(has_prophet_e1, e1_f32, e_pred_det)
                    ref_list = [(e1_safe + self.m0_floor, has_prophet_e1, 1.0)]
                    if e_t is not None:
                        et_raw = e_t.to(torch.float32)
                        et_valid = has_prophet_e1 & torch.isfinite(et_raw)
                        et_f32 = torch.maximum(et_raw, e1_safe + self.m0_floor)
                        ref_list.append((et_f32, et_valid, 1.0))
                    if e_ridge is not None:
                        er_f32 = e_ridge.to(torch.float32)
                        r_valid = has_prophet_e1 & torch.isfinite(er_f32)
                        if has_ridge is not None:
                            r_valid = r_valid & has_ridge.to(torch.bool)
                        ref_list.append((er_f32, r_valid, 1.5))
                    if e_decoy is not None:
                        ed_f32 = e_decoy.to(torch.float32)
                        d_valid = has_prophet_e1 & torch.isfinite(ed_f32)
                        if has_decoy is not None:
                            d_valid = d_valid & has_decoy.to(torch.bool)
                        ref_list.append((ed_f32, d_valid, 1.0))

                    logit_terms = [torch.zeros((num_graphs, 1), dtype=torch.float32, device=device)]
                    for e_ref, valid_m, w_ref in ref_list:
                        e_ref_safe = torch.where(valid_m, e_ref, torch.zeros_like(e_tilde))
                        delta_scaled = torch.clamp((e_tilde - e_ref_safe) / self.tau_e, max=40.0) + float(
                            torch.log(torch.tensor(w_ref))
                        )
                        delta_masked = torch.where(valid_m, delta_scaled, torch.full_like(delta_scaled, -1e20))
                        logit_terms.append(delta_masked.unsqueeze(-1))

                    boltzmann_per_g = self.tau_e * torch.logsumexp(torch.cat(logit_terms, dim=-1), dim=-1)
                    per_graph_1st = torch.where(has_prophet_e1, boltzmann_per_g, target_free_term)
                else:
                    per_graph_1st = target_free_term

                loss_1st = per_graph_1st.mean()

            if enable_force_zero_1st:
                # Node-level supercell-invariant Zero-CoM Focal Force-Work with detached cell ruler `c_sg`!
                counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)
                f_safe_sq = torch.sum(forces_safe * forces_safe, dim=-1)
                w_focal = compute_supercell_invariant_focal_weights(
                    f_safe_sq, batch=batch, num_graphs=num_graphs, beta_focal=self.focal_beta_f
                )
                f_focal = project_zero_com(
                    w_focal.unsqueeze(-1) * forces_safe, batch=batch, num_graphs=num_graphs
                ).detach()

                f_f32 = frac_unwrap.to(torch.float32)
                c_sg = cell_pred.to(torch.float32).detach()
                df_zero = f_f32 - f_f32.detach()
                dr_int = torch.bmm(df_zero.unsqueeze(1), c_sg.index_select(0, batch)).squeeze(1)

                base_node = (0.05 * torch.sum(f_focal * f_focal, dim=-1)).detach()
                work_node = base_node - torch.sum(f_focal * dr_int, dim=-1)
                work_graph = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
                work_graph.index_add_(0, batch, work_node)
                loss_fw = (work_graph / counts).mean()

        loss_2nd = zero_anchor
        if enable_2nd_order and gate_mask.any():
            gated_indices = torch.where(gate_mask)[0]
            max_k = max(1, int(round(self.max_2nd_order_fraction * num_graphs)))
            if gated_indices.numel() > max_k:
                perm = torch.randperm(gated_indices.numel(), device=device)[:max_k]
                sel_graphs, _ = torch.sort(gated_indices[perm])
            else:
                sel_graphs = gated_indices

            graph_remap = torch.full((num_graphs,), -1, dtype=torch.long, device=device)
            graph_remap[sel_graphs] = torch.arange(sel_graphs.numel(), dtype=torch.long, device=device)
            node_sel = graph_remap[batch] >= 0

            forces_2nd, stress_2nd = self._eval_prophet_2nd_order_subbatch(
                species_sub=species[node_sel],
                frac_unwrap_sub=frac_unwrap[node_sel],
                cell_sub=cell_pred[sel_graphs],
                batch_sub=graph_remap[batch[node_sel]],
            )
            b_sub = sel_graphs.numel()
            batch_sub = graph_remap[batch[node_sel]]

            f_norm_sub = torch.sqrt(torch.sum(forces_2nd * forces_2nd, dim=-1) + 1e-12)
            f_excess = F.relu(f_norm_sub - self.deadzone_f)
            f_huber_node = F.huber_loss(
                f_excess, torch.zeros_like(f_excess), reduction="none", delta=self.huber_delta_f
            )
            counts_sub = torch.bincount(batch_sub, minlength=b_sub).clamp(min=1).to(torch.float32)
            f_graph_loss = torch.zeros((b_sub,), dtype=torch.float32, device=device)
            f_graph_loss.scatter_add_(0, batch_sub, f_huber_node)
            f_loss_mean = (f_graph_loss / counts_sub).mean()

            # Exact O(3)-invariant 3x3 stress Frobenius norm (`sqrt(||sigma_sym||_F^2 / 3 + eps)`)
            s_sym_gpa = 0.5 * (stress_2nd + stress_2nd.transpose(1, 2)) * EV_PER_A3_TO_GPA
            s_norm_sub = torch.sqrt(torch.sum(s_sym_gpa * s_sym_gpa, dim=(-2, -1)) / 3.0 + 1e-12)
            s_excess = F.relu(s_norm_sub - self.deadzone_s_gpa)
            s_loss_mean = F.huber_loss(
                s_excess, torch.zeros_like(s_excess), reduction="mean", delta=self.huber_delta_s_gpa
            )
            loss_2nd = f_loss_mean + self.gamma_stress * s_loss_mean

        if return_stats:
            stats = {
                "thermo_1st_loss": float(loss_1st.detach().item()),
                "thermo_2nd_loss": float(loss_2nd.detach().item()),
                "force_work_loss": float(loss_fw.detach().item()),
                "convex_gate_pass_rate": float(gate_mask.to(torch.float32).mean().item()),
                "mean_pred_e_per_atom": float(e_pred_det.mean().item()),
                "mean_pred_fmax": float(fmax_graph.mean().item()),
                "mean_pred_smax_gpa": float(smax_gpa_graph.mean().item()),
            }
            return loss_1st, loss_2nd, loss_fw, stats
        return loss_1st, loss_2nd, loss_fw


class V33SymBreakMacroAuxCriterion(V27HardSlowCookAuxCriterion):
    """P1-B / V3.3 Auxiliary & Variational Thermo Criterion with deterministic `unroll_2step_thermo_prob`."""

    def __init__(
        self,
        *args: Any,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        w_force_zero_1st: float = 0.25,
        focal_beta_f: float = 3.0,
        unroll_2step_thermo_prob: float = 0.25,
        unmask_dft_2nd_order: bool = False,
        **kwargs: Any,
    ) -> None:
        self.w_force_zero_1st = float(w_force_zero_1st)
        self.focal_beta_f = float(focal_beta_f)
        self.unroll_2step_thermo_prob = float(unroll_2step_thermo_prob)
        self.unmask_dft_2nd_order = bool(unmask_dft_2nd_order)
        max_2nd = float(kwargs.get("max_2nd_order_fraction", 0.25))
        dz_f = float(kwargs.get("deadzone_f", 0.008))
        dz_s = float(kwargs.get("deadzone_s_gpa", 0.10))
        dz_f_dft = float(kwargs.get("deadzone_f_dft", 0.015))
        dz_s_dft = float(kwargs.get("deadzone_s_dft_gpa", 0.25))
        max_f_clip = float(kwargs.get("max_force_clip_eV_A", 4.0))
        max_s_clip = float(kwargs.get("max_stress_clip_gpa", 18.0))
        super().__init__(*args, ckpt_path=ckpt_path, **kwargs)

        if (self.enable_thermo_1st or self.enable_thermo_2nd or self.w_force_zero_1st > 0.0) and self._teacher_box is not None:
            self.thermo_loss_fn = V33SymBreakThermoPhysicsLoss(
                teacher_box=self._teacher_box,
                deadzone_f=dz_f,
                deadzone_s_gpa=dz_s,
                deadzone_f_dft=dz_f_dft,
                deadzone_s_dft_gpa=dz_s_dft,
                max_force_clip_eV_A=max_f_clip,
                max_stress_clip_gpa=max_s_clip,
                max_2nd_order_fraction=max_2nd,
                focal_beta_f=self.focal_beta_f,
                unmask_dft_2nd_order=self.unmask_dft_2nd_order,
            )

    def forward_thermo_subbatch(
        self,
        student: nn.Module,
        batch_dict: Dict[str, Any],
        step: int,
        stage_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        weights = self.get_curriculum_weights(step=step, stage_override=stage_override)
        eff_fw_w = self.w_force_zero_1st if (weights.stage >= 2 and self.enable_thermo_1st) else 0.0
        metrics: Dict[str, float] = {
            "thermo_1st_loss": 0.0,
            "thermo_2nd_loss": 0.0,
            "force_work_loss": 0.0,
        }
        cell_t = batch_dict["cell_t"]
        device = cell_t.device
        B_full = int(cell_t.shape[0])
        zero = torch.zeros((), dtype=torch.float32, device=device)

        if (weights.thermo_1st <= 0.0 and weights.thermo_2nd <= 0.0 and eff_fw_w <= 0.0) or self.thermo_loss_fn is None:
            return zero, metrics

        is_idemp = batch_dict.get("is_idemp_sample", None)
        elig = (
            (~is_idemp.to(device=device, dtype=torch.bool))
            if is_idemp is not None
            else torch.ones((B_full,), dtype=torch.bool, device=device)
        )
        elig_idx = torch.where(elig)[0]
        if elig_idx.numel() == 0:
            return zero, metrics

        max_sub = max(1, int(round(self.thermo_subbatch_fraction * B_full)))
        if elig_idx.numel() > max_sub:
            perm = torch.randperm(elig_idx.numel(), device=device)[:max_sub]
            elig_idx, _ = torch.sort(elig_idx[perm])

        B_el = int(elig_idx.numel())
        batch = batch_dict["batch"]
        remap = torch.full((B_full,), -1, dtype=torch.long, device=device)
        remap[elig_idx] = torch.arange(B_el, dtype=torch.long, device=device)
        b_new = remap.index_select(0, batch)
        node_mask = b_new >= 0

        sp_el = batch_dict["species"][node_mask]
        ft_el = batch_dict["frac_t"][node_mask]
        ct_el = cell_t.index_select(0, elig_idx)
        f1_el = batch_dict["frac_1"][node_mask]
        c1_el = batch_dict["cell_1"].index_select(0, elig_idx)
        b_el = b_new[node_mask]
        lam_1step = torch.ones((B_el,), dtype=torch.float32, device=device)

        # Deterministic per-step count of 2-step & unrolled thermo graphs so DDP ranks never diverge!
        k_2step = (
            min(B_el, max(1, int(round(self.thermo_2step_prob * B_el))))
            if (self.thermo_2step_prob > 0.0 and weights.stage >= 2)
            else 0
        )
        use_2step_g = torch.zeros((B_el,), dtype=torch.bool, device=device)

        if k_2step > 0:
            perm_2 = torch.randperm(B_el, device=device)[:k_2step]
            idx_2, _ = torch.sort(perm_2)
            use_2step_g[idx_2] = True
            B_2 = int(idx_2.numel())

            k_unroll_t = (
                min(B_2, max(1, int(round(self.unroll_2step_thermo_prob * B_2))))
                if (student.training and self.unroll_2step_thermo_prob > 0.0)
                else 0
            )

            remap_2 = torch.full((B_el,), -1, dtype=torch.long, device=device)
            remap_2[idx_2] = torch.arange(B_2, dtype=torch.long, device=device)
            b_2_full = remap_2.index_select(0, b_el)
            atom_2step = b_2_full >= 0
            b_2_sub = b_2_full[atom_2step]
            sp_2 = sp_el[atom_2step]
            ft_2 = ft_el[atom_2step]
            ct_2 = ct_el.index_select(0, idx_2)
            f1_2 = f1_el[atom_2step]
            c1_2 = c1_el.index_select(0, idx_2)

            with torch.no_grad():
                d_hint_2 = compute_cartesian_chord(
                    ft_2, f1_2, ct_2, batch=b_2_sub, num_graphs=B_2
                ).to(torch.float32)
                s_hint_2 = right_log_metric_strain(ct_2, c1_2).to(torch.float32)

            if k_unroll_t >= B_2:
                out_mid = student(
                    species=sp_2,
                    frac_coords=ft_2,
                    cell=ct_2,
                    batch=b_2_sub,
                    lam=torch.full((B_2,), 0.5, dtype=torch.float32, device=device),
                    return_hidden=False,
                    target_disp_hint=d_hint_2,
                    target_strain_hint=s_hint_2,
                )
                f_mid_u = out_mid.get("frac_next_unwrap", out_mid["frac_next"])
                f_mid = f_mid_u + (mod_unit_interval(f_mid_u) - f_mid_u).detach()
                c_mid = out_mid["cell_next"]
            elif k_unroll_t == 0:
                with torch.no_grad():
                    out_mid = student(
                        species=sp_2,
                        frac_coords=ft_2,
                        cell=ct_2,
                        batch=b_2_sub,
                        lam=torch.full((B_2,), 0.5, dtype=torch.float32, device=device),
                        return_hidden=False,
                        target_disp_hint=d_hint_2,
                        target_strain_hint=s_hint_2,
                    )
                    f_mid = out_mid["frac_next"].detach()
                    c_mid = out_mid["cell_next"].detach()
            else:
                perm_tu = torch.randperm(B_2, device=device)
                idx_tu, _ = torch.sort(perm_tu[:k_unroll_t])
                idx_td, _ = torch.sort(perm_tu[k_unroll_t:])

                remap_tu = torch.full((B_2,), -1, dtype=torch.long, device=device)
                remap_tu[idx_tu] = torch.arange(k_unroll_t, dtype=torch.long, device=device)
                b_tu_full = remap_tu.index_select(0, b_2_sub)
                m_tu = b_tu_full >= 0

                out_tu = student(
                    species=sp_2[m_tu],
                    frac_coords=ft_2[m_tu],
                    cell=ct_2.index_select(0, idx_tu),
                    batch=b_tu_full[m_tu],
                    lam=torch.full((k_unroll_t,), 0.5, dtype=torch.float32, device=device),
                    return_hidden=False,
                    target_disp_hint=d_hint_2[m_tu],
                    target_strain_hint=s_hint_2.index_select(0, idx_tu),
                )
                f_tu_u = out_tu.get("frac_next_unwrap", out_tu["frac_next"])
                f_tu_mid = f_tu_u + (mod_unit_interval(f_tu_u) - f_tu_u).detach()
                c_tu_mid = out_tu["cell_next"]

                m_td = ~m_tu
                B_td = int(idx_td.numel())
                remap_td = torch.full((B_2,), -1, dtype=torch.long, device=device)
                remap_td[idx_td] = torch.arange(B_td, dtype=torch.long, device=device)
                b_td_sub = remap_td.index_select(0, b_2_sub)[m_td]
                with torch.no_grad():
                    out_td = student(
                        species=sp_2[m_td],
                        frac_coords=ft_2[m_td],
                        cell=ct_2.index_select(0, idx_td),
                        batch=b_td_sub,
                        lam=torch.full((B_td,), 0.5, dtype=torch.float32, device=device),
                        return_hidden=False,
                        target_disp_hint=d_hint_2[m_td],
                        target_strain_hint=s_hint_2.index_select(0, idx_td),
                    )
                    f_td_mid = out_td["frac_next"].detach()
                    c_td_mid = out_td["cell_next"].detach()

                f_mid = torch.zeros_like(ft_2, dtype=f_tu_mid.dtype)
                c_mid = torch.zeros_like(ct_2, dtype=c_tu_mid.dtype)
                f_mid = f_mid.masked_scatter(m_tu.unsqueeze(-1), f_tu_mid)
                f_mid = f_mid.masked_scatter(m_td.unsqueeze(-1), f_td_mid.to(f_tu_mid.dtype))
                c_mid[idx_tu] = c_tu_mid
                c_mid[idx_td] = c_td_mid.to(c_tu_mid.dtype)

            ft_el = ft_el.to(dtype=f_mid.dtype).masked_scatter(atom_2step.unsqueeze(-1), f_mid)
            ct_new = ct_el.to(dtype=c_mid.dtype).clone()
            ct_new[idx_2] = c_mid
            ct_el = ct_new

        out_1step = student(
            species=sp_el,
            frac_coords=ft_el,
            cell=ct_el,
            batch=b_el,
            lam=lam_1step,
            return_hidden=False,
        )

        def _sub_g(key: str) -> Optional[torch.Tensor]:
            v = batch_dict.get(key, None)
            return v.index_select(0, elig_idx) if isinstance(v, torch.Tensor) else None

        et_sub = _sub_g("e_t")
        if et_sub is not None and use_2step_g.any():
            et_sub = et_sub.clone().to(torch.float32)
            et_sub[use_2step_g] = float("nan")

        l_t1, l_t2, l_fw, t_stats = self.thermo_loss_fn(
            species=sp_el,
            frac_t=ft_el,
            cell_t=ct_el,
            w_cart=out_1step["w_cart"],
            w_strain=out_1step["w_strain"],
            batch=b_el,
            e_1=_sub_g("e_1"),
            e_t=et_sub,
            e_ridge=_sub_g("e_ridge"),
            has_ridge=_sub_g("has_ridge"),
            e_decoy=_sub_g("e_decoy"),
            has_decoy=_sub_g("has_decoy"),
            lam=lam_1step,
            is_dft_spliced=_sub_g("is_dft_spliced"),
            is_static_inverse=_sub_g("is_static_inverse"),
            enable_1st_order=(weights.thermo_1st > 0.0),
            enable_2nd_order=(weights.thermo_2nd > 0.0),
            enable_force_zero_1st=(eff_fw_w > 0.0),
            return_stats=True,
        )
        loss_thermo = weights.thermo_1st * l_t1 + weights.thermo_2nd * l_t2 + eff_fw_w * l_fw
        metrics.update(t_stats)
        return loss_thermo, metrics
