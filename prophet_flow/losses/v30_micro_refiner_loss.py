"""Isolated V3.0 Pure-Student Micro-Refiner Loss & Equivariant Force/Stress Distillation.

Strictly isolated from V2.3–V2.7 loss modules (`0` teacher FIRE steps at training or inference!):
  1. On-Policy Coarse-to-Fine Starting-State Generator (`prepare_micro_batch`):
     - `70%` Frozen `Macro-Jump` (`K_macro = 2`: `lam = 0.5 -> 1.0`, zero autograd) residual states;
     - `15%` Exact basin fixed-point states (`G_{micro,0} = G_1^*`, enforcing strict idempotency `w = 0`);
     - `15%` Near-basin micro-perturbations (`Uniform(0.008, 0.085) A` zero-CoM + `Uniform(0.002, 0.025)` symmetric strain).
  2. 100% 2-Step Rollout Closure (`K_micro = 2`: `lam = 0.5 -> 1.0`) with Ultra-Tight Dual-Slope Huber:
     - `delta_x = 0.008 A`, `delta_l = 0.003`, `gamma_tail_x = 3.0`, `lattice_mse_scale = 12.0`;
     - O(3)-equivariant zero-CoM DFT-tube & residual-force-adaptive Prophet-tube deadzones + force-gated `loss_idemp`;
     - 6:1 Asymmetric Short-Bond Pauli Repulsive Wall + 4:1 Compressive EOS on BOTH Step 1 (midpoint) and Step 2 (terminal).
  3. Explicit Equivariant Force & Virial Stress Distillation (`L_force_distill`, `L_stress_distill`):
     - Uncorrupted (`distill_deadzone_f_dft = 0.0`) + focal-atom weighted teacher force/stress distillation.
  4. Variational Zero-CoM Focal Force-Work & Unmasked 2nd-Order Guardrail (`V30VariationalThermoPhysicsLoss`):
     - Exact O(3)-equivariant & 2x2x2 supercell-invariant `project_zero_com(w_focal * F_safe)` coordinate force-work
       eliminating `1/N_b` dilution on high-force outlier atoms without cell-strain side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow.losses.combined_curriculum import ProphetFlowAuxCriterion
from prophet_flow.losses.equivariant_repa import DEFAULT_PROPHET_CKPT
from prophet_flow.losses.thermo_physics import (
    EV_PER_A3_TO_GPA,
    FrozenTeacherBox,
    ThermoPhysicsLoss,
    build_batched_pbc_graph,
    symmetric_stress_to_voigt_gpa,
)
from prophet_flow.losses.v26_repulsive_physics_loss import (
    V26LogNormEquivariantREPALoss,
    V26RepulsiveFlowShortcutLoss,
)
from prophet_flow.losses.v27_hard_slowcook_loss import (
    _HARD_TAIL_Z_TUPLE,
    V27DFTSafeThermoPhysicsLoss,
    weighted_dual_slope_coord_loss,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    project_zero_com,
    step_fractional_coords,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    right_log_metric_strain,
)


def _slice_secant_state(
    secant_state: Optional[Dict[str, torch.Tensor]],
    graph_idx: torch.Tensor,
    node_mask: torch.Tensor,
) -> Optional[Dict[str, torch.Tensor]]:
    """Slices a detached Step-1 `secant_state` dict onto a graph/atom subbatch."""
    if secant_state is None:
        return None
    node_keys = ("delta_f_prev", "delta_u_prev", "forces_prev")
    graph_keys = ("cell_prev", "delta_eps_prev", "stress_prev")
    sliced: Dict[str, torch.Tensor] = {}
    for k in node_keys:
        v = secant_state.get(k, None)
        if isinstance(v, torch.Tensor):
            sliced[k] = v[node_mask].detach()
    for k in graph_keys:
        v = secant_state.get(k, None)
        if isinstance(v, torch.Tensor):
            sliced[k] = v.index_select(0, graph_idx).detach()
    return sliced if sliced else None


def _forward_micro_compat(
    micro_student: nn.Module,
    species: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    lam: torch.Tensor,
    return_hidden: bool = False,
    secant_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Calls `micro_student` passing `secant_state` when supported (backward-compatible with legacy mocks)."""
    if getattr(micro_student, "enable_secant_memory", False) or hasattr(micro_student, "is_secant_param_key"):
        return micro_student(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            return_hidden=return_hidden,
            secant_state=secant_state,
        )
    return micro_student(
        species=species,
        frac_coords=frac_coords,
        cell=cell,
        batch=batch,
        lam=lam,
        return_hidden=return_hidden,
    )


def _extract_pred_forces_and_stress(
    model_out: Dict[str, Any],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    pred_f = model_out.get("pred_forces")
    if pred_f is None:
        pred_f = model_out.get("forces_pred")
    pred_s = model_out.get("pred_stress")
    if pred_s is None:
        pred_s = model_out.get("stress_pred")
    return pred_f, pred_s


def compute_supercell_invariant_focal_weights(
    atom_sq_vals: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    beta_focal: float,
) -> torch.Tensor:
    """Computes intensive per-atom focal weights `w_i = (1 + beta * v_i / (<v>_b + eps)) / <num>_b` (`mean_b(w) == 1`)."""
    if beta_focal <= 0.0 or atom_sq_vals.numel() == 0 or num_graphs == 0:
        return torch.ones_like(atom_sq_vals)
    counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(atom_sq_vals.dtype)
    sum_sq_g = torch.zeros((num_graphs,), dtype=atom_sq_vals.dtype, device=atom_sq_vals.device)
    sum_sq_g.index_add_(0, batch, atom_sq_vals)
    mean_sq_g = sum_sq_g / counts
    ratio = torch.clamp(atom_sq_vals / (mean_sq_g.index_select(0, batch) + 1e-6), max=8.0)
    raw_w = 1.0 + float(beta_focal) * ratio
    sum_w_g = torch.zeros((num_graphs,), dtype=atom_sq_vals.dtype, device=atom_sq_vals.device)
    sum_w_g.index_add_(0, batch, raw_w)
    mean_w_g = (sum_w_g / counts).clamp_min(1e-6)
    return raw_w / mean_w_g.index_select(0, batch)


@dataclass
class V30CurriculumWeights:
    stage: int
    repa: float
    basin: float
    disp: float
    force_distill: float
    stress_distill: float
    thermo_1st: float
    thermo_2nd: float
    force_zero_1st: float
    repa_layer_pair: Tuple[int, int]


class V30MicroRefinerLoss(V26RepulsiveFlowShortcutLoss):
    """V3.0 On-Policy Macro->Micro 100% 2-Step Rollout Closure + Pauli/EOS Loss."""

    def __init__(
        self,
        lambda_coord: float = 1.0,
        lambda_lattice: float = 10.0,
        huber_delta_x: float = 0.008,
        huber_delta_l: float = 0.003,
        gamma_tail_x: float = 3.0,
        lattice_mse_scale: float = 12.0,
        step1_weight: float = 0.50,
        step2_weight: float = 1.25,
        asym_bond_weight: float = 0.40,
        asym_eos_weight: float = 1.60,
        asym_comp_ratio: float = 6.0,
        asym_pauli_quad: float = 30.0,
        asym_eos_comp_ratio: float = 4.0,
        bond_cutoff: float = 3.6,
        idemp_weight: float = 0.60,
        macro_onpolicy_prob: float = 0.70,
        fixed_point_prob: float = 0.15,
        near_micro_disp_range: Tuple[float, float] = (0.008, 0.085),
        near_micro_strain_range: Tuple[float, float] = (0.002, 0.025),
        hard_element_boost: float = 0.35,
        high_strain_boost: float = 0.25,
        high_strain_thresh: float = 0.015,
        aux_e_weight: float = 0.02,
        dft_chord_deadzone_x: float = 0.0,
        dft_chord_deadzone_l: float = 0.0,
        prophet_chord_deadzone_x: float = 0.0,
        prophet_chord_deadzone_l: float = 0.0,
        prophet_force_tube_gain: float = 0.0,
        idemp_force_sigma_eV_A: float = 0.0,
        idemp_stress_sigma_gpa: float = 0.0,
        idemp_only_prophet: bool = True,
        enable_step2_repa: bool = False,
        unroll_fmid_prob: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lambda_coord=lambda_coord,
            lambda_lattice=lambda_lattice,
            huber_delta_x=huber_delta_x,
            huber_delta_l=huber_delta_l,
            gamma_tail_x=gamma_tail_x,
            lattice_mse_scale=lattice_mse_scale,
            asym_bond_weight=asym_bond_weight,
            asym_eos_weight=asym_eos_weight,
            asym_comp_ratio=asym_comp_ratio,
            asym_pauli_quad=asym_pauli_quad,
            asym_eos_comp_ratio=asym_eos_comp_ratio,
            bond_cutoff=bond_cutoff,
            idemp_weight=idemp_weight,
            aux_e_weight=aux_e_weight,
            **kwargs,
        )
        self.step1_weight = float(step1_weight)
        self.step2_weight = float(step2_weight)
        self.macro_onpolicy_prob = float(macro_onpolicy_prob)
        self.fixed_point_prob = float(fixed_point_prob)
        self.near_micro_disp_min = float(near_micro_disp_range[0])
        self.near_micro_disp_max = float(near_micro_disp_range[1])
        self.near_micro_strain_min = float(near_micro_strain_range[0])
        self.near_micro_strain_max = float(near_micro_strain_range[1])
        self.hard_element_boost = float(hard_element_boost)
        self.high_strain_boost = float(high_strain_boost)
        self.high_strain_thresh = float(high_strain_thresh)
        self.dft_chord_deadzone_x = max(0.0, float(dft_chord_deadzone_x))
        self.dft_chord_deadzone_l = max(0.0, float(dft_chord_deadzone_l))
        self.prophet_chord_deadzone_x = max(0.0, float(prophet_chord_deadzone_x))
        self.prophet_chord_deadzone_l = max(0.0, float(prophet_chord_deadzone_l))
        self.prophet_force_tube_gain = max(0.0, float(prophet_force_tube_gain))
        self.idemp_force_sigma_eV_A = max(0.0, float(idemp_force_sigma_eV_A))
        self.idemp_stress_sigma_gpa = max(0.0, float(idemp_stress_sigma_gpa))
        self.idemp_only_prophet = bool(idemp_only_prophet)
        self.enable_step2_repa = bool(enable_step2_repa)
        self.unroll_fmid_prob = max(0.0, min(1.0, float(unroll_fmid_prob)))

        lut = torch.zeros((120,), dtype=torch.bool)
        for z_val in _HARD_TAIL_Z_TUPLE:
            lut[int(z_val)] = True
        self.register_buffer("_hard_tail_z_lut", lut, persistent=False)

    @staticmethod
    def _compute_graph_endpoint_fmax_and_stress(
        data_dict: Dict[str, Any],
        batch: torch.Tensor,
        B: int,
        N: int,
        device: torch.device,
    ) -> Tuple[bool, torch.Tensor, torch.Tensor, bool, torch.Tensor, torch.Tensor]:
        """Returns `(has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa)` with conservative unknown-NaN handling."""
        f1_raw = data_dict.get("forces_1", None)
        has_f1 = isinstance(f1_raw, torch.Tensor) and f1_raw.shape[0] == N
        if has_f1:
            f1_t = f1_raw.to(device=device, dtype=torch.float32)
            f1_known_atom = torch.isfinite(f1_t).all(dim=-1)
            f1_known_g_f = torch.ones((B,), dtype=torch.float32, device=device)
            if N > 0:
                f1_known_g_f.scatter_reduce_(0, batch, f1_known_atom.to(torch.float32), reduce="amin", include_self=True)
            f1_known_g = f1_known_g_f > 0.5
            f1_mag_atom = torch.where(
                f1_known_atom,
                torch.linalg.norm(torch.nan_to_num(f1_t, nan=0.0, posinf=0.0, neginf=0.0), dim=-1),
                torch.zeros((N,), dtype=torch.float32, device=device),
            )
            f1_fmax_g = torch.zeros((B,), dtype=torch.float32, device=device)
            if N > 0:
                f1_fmax_g.scatter_reduce_(0, batch, f1_mag_atom, reduce="amax", include_self=True)
            f1_fmax_g = torch.where(
                f1_known_g,
                f1_fmax_g,
                torch.full((B,), 0.04, dtype=torch.float32, device=device),
            )
        else:
            f1_known_g = torch.zeros((B,), dtype=torch.bool, device=device)
            f1_fmax_g = torch.zeros((B,), dtype=torch.float32, device=device)

        s1_raw = data_dict.get("stress_1", None)
        has_s1 = isinstance(s1_raw, torch.Tensor) and s1_raw.shape[0] == B
        if has_s1:
            s1_t = s1_raw.to(device=device, dtype=torch.float32)
            s1_known_g = torch.isfinite(s1_t.reshape(B, -1)).all(dim=-1)
            s1_clean = torch.nan_to_num(s1_t, nan=0.0, posinf=0.0, neginf=0.0)
            s1_sym = 0.5 * (s1_clean + s1_clean.transpose(-1, -2))
            s1_frob = torch.linalg.norm(s1_sym.reshape(B, -1), dim=-1) * 160.21766208
            s1_frob_gpa = torch.where(
                s1_known_g,
                s1_frob,
                torch.full((B,), 0.40, dtype=torch.float32, device=device),
            )
        else:
            s1_known_g = torch.zeros((B,), dtype=torch.bool, device=device)
            s1_frob_gpa = torch.zeros((B,), dtype=torch.float32, device=device)

        return has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa

    @torch.no_grad()
    def prepare_micro_batch(
        self,
        batch_dict: Dict[str, Any],
        macro_model: Optional[nn.Module] = None,
        macro_steps: int = 2,
    ) -> Dict[str, Any]:
        """Generates starting states G_{micro,0} (70% frozen Macro K=2, 15% fixed-point, 15% near-basin micro-jitter)."""
        out = dict(batch_dict)
        species = out["species"]
        frac_init = out["frac_t"].to(torch.float32)
        cell_init = out["cell_t"].to(torch.float32)
        frac_1 = out["frac_1"].to(torch.float32)
        cell_1 = out["cell_1"].to(torch.float32)
        batch = out["batch"]
        B = int(cell_1.shape[0])
        N = int(species.shape[0])
        device = frac_1.device

        u = torch.rand((B,), device=device)
        eff_macro_p = self.macro_onpolicy_prob if macro_model is not None else 0.0
        dft_sp = out.get("is_dft_spliced", None)
        stat_iv = out.get("is_static_inverse", None)
        is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
        if isinstance(dft_sp, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | dft_sp.to(device=device, dtype=torch.bool)
        if isinstance(stat_iv, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | stat_iv.to(device=device, dtype=torch.bool)

        has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = self._compute_graph_endpoint_fmax_and_stress(
            out, batch=batch, B=B, N=N, device=device
        )
        can_be_idemp = (~is_dft_or_stat) if self.idemp_only_prophet else torch.ones((B,), dtype=torch.bool, device=device)
        if self.idemp_force_sigma_eV_A > 0.0 and has_f1:
            can_be_idemp = can_be_idemp & f1_known_g & (f1_fmax_g <= 2.5 * self.idemp_force_sigma_eV_A)
        if self.idemp_stress_sigma_gpa > 0.0 and has_s1:
            can_be_idemp = can_be_idemp & s1_known_g & (s1_frob_gpa <= 2.5 * self.idemp_stress_sigma_gpa)

        if not bool(can_be_idemp.all()):
            non_idemp_denom = max(1e-6, 1.0 - self.fixed_point_prob)
            macro_share = min(1.0, eff_macro_p / non_idemp_denom) if macro_model is not None else 0.0
            inelig_macro_p = macro_share
            elig_frac = float(can_be_idemp.to(torch.float32).mean().item())
            elig_idemp_p = (
                min(0.35, self.fixed_point_prob / max(elig_frac, 0.25))
                if elig_frac > 0.0
                else 0.0
            )
            elig_macro_p = (1.0 - elig_idemp_p) * macro_share
            is_idemp = can_be_idemp & (u >= elig_macro_p) & (u < elig_macro_p + elig_idemp_p)
            is_macro = torch.where(can_be_idemp, u < elig_macro_p, u < inelig_macro_p)
            is_near = ~(is_macro | is_idemp)
        else:
            is_macro = u < eff_macro_p
            is_idemp = (u >= eff_macro_p) & (u < eff_macro_p + self.fixed_point_prob)
            is_near = ~(is_macro | is_idemp)

        frac_m0 = frac_1.clone()
        cell_m0 = cell_1.clone()

        # 1. 70% On-Policy Frozen Macro-Jump (K_macro = 2: lam = 0.5 -> 1.0, ZERO teacher FIRE!)
        if is_macro.any() and macro_model is not None:
            idx_m = torch.where(is_macro)[0]
            sp_m, ft_m, ct_m, b_m = self._subset_batch(species, frac_init, cell_init, batch, idx_m)
            was_train = macro_model.training
            macro_model.eval()
            fc_cur, cl_cur = ft_m, ct_m
            k_tot = max(1, int(macro_steps))
            for k_idx in range(k_tot):
                lam_k = torch.full((idx_m.numel(),), 1.0 / float(k_tot - k_idx), dtype=torch.float32, device=device)
                m_out = macro_model(
                    species=sp_m,
                    frac_coords=fc_cur,
                    cell=cl_cur,
                    batch=b_m,
                    lam=lam_k,
                    return_hidden=False,
                )
                fc_cur = m_out["frac_next"].detach()
                cl_cur = m_out["cell_next"].detach()
            if was_train:
                macro_model.train()

            remap_m = torch.full((B,), -1, dtype=torch.long, device=device)
            remap_m[idx_m] = torch.arange(idx_m.numel(), dtype=torch.long, device=device)
            atom_macro = remap_m.index_select(0, batch) >= 0
            frac_m0[atom_macro] = fc_cur.to(dtype=frac_m0.dtype)
            cell_m0[idx_m] = cl_cur.to(dtype=cell_m0.dtype)

        # 2. 15% Near-Basin Micro-Perturbation around G_1^*
        if is_near.any():
            idx_n = torch.where(is_near)[0]
            B_n = int(idx_n.numel())
            remap_n = torch.full((B,), -1, dtype=torch.long, device=device)
            remap_n[idx_n] = torch.arange(B_n, dtype=torch.long, device=device)
            b_n_full = remap_n.index_select(0, batch)
            atom_near = b_n_full >= 0
            b_n = b_n_full[atom_near]
            N_n = int(b_n.numel())

            raw_s = torch.randn((B_n, 3, 3), dtype=torch.float32, device=device)
            sym_s = 0.5 * (raw_s + raw_s.transpose(-1, -2))
            s_frob = torch.linalg.norm(sym_s.reshape(B_n, -1), dim=-1, keepdim=True).clamp(min=1e-8)
            tgt_s = torch.empty((B_n, 1), dtype=torch.float32, device=device).uniform_(
                self.near_micro_strain_min, self.near_micro_strain_max
            )
            sym_s = sym_s * (tgt_s / s_frob).unsqueeze(-1)
            c1_n = cell_1.index_select(0, idx_n)
            c0_n = torch.bmm(c1_n, torch.linalg.matrix_exp(sym_s))
            cell_m0[idx_n] = c0_n

            if N_n > 0:
                u_cart = torch.randn((N_n, 3), dtype=torch.float32, device=device)
                counts_n = torch.bincount(b_n, minlength=B_n).clamp(min=1).to(torch.float32)
                mean_u = torch.zeros((B_n, 3), dtype=torch.float32, device=device)
                mean_u.index_add_(0, b_n, u_cart)
                mean_u = mean_u / counts_n.unsqueeze(-1)
                u_cart = u_cart - mean_u.index_select(0, b_n)

                sq_g = torch.zeros((B_n,), dtype=torch.float32, device=device)
                sq_g.index_add_(0, b_n, (u_cart * u_cart).sum(dim=-1))
                rms_g = torch.sqrt((sq_g / counts_n).clamp(min=1e-12))
                tgt_d = torch.empty((B_n,), dtype=torch.float32, device=device).uniform_(
                    self.near_micro_disp_min, self.near_micro_disp_max
                )
                scale_d = torch.where(counts_n > 1.5, tgt_d / rms_g, torch.zeros_like(tgt_d))
                u_cart = u_cart * scale_d.index_select(0, b_n).unsqueeze(-1)

                c0_n_inv = torch.linalg.inv(c0_n)
                df_n = torch.bmm(u_cart.unsqueeze(1), c0_n_inv.index_select(0, b_n)).squeeze(1)
                frac_m0[atom_near] = torch.remainder(frac_1[atom_near] + df_n, 1.0)

        out["frac_t"] = frac_m0
        out["cell_t"] = cell_m0
        out["frac_target_step"] = frac_1
        out["cell_target_step"] = cell_1
        out["lam"] = torch.full((B,), 0.5, dtype=torch.float32, device=device)
        out["is_idemp_sample"] = is_idemp
        out["is_macro_onpolicy"] = is_macro
        out["is_micro_near"] = is_near
        if "e_t" in out and isinstance(out["e_t"], torch.Tensor):
            et_clean = out["e_t"].clone().to(torch.float32)
            et_clean[~is_idemp] = float("nan")
            if "e_1" in out and isinstance(out["e_1"], torch.Tensor):
                et_clean = torch.where(is_idemp, out["e_1"].to(torch.float32), et_clean)
            out["e_t"] = et_clean
        return out

    @torch.no_grad()
    def _compute_hard_tail_weights(
        self,
        atomic_numbers: Optional[torch.Tensor],
        sigma_full: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        is_idemp: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.hard_element_boost <= 0.0 and self.high_strain_boost <= 0.0:
            return None, None

        device = sigma_full.device
        w_graph = torch.ones((num_graphs,), dtype=torch.float32, device=device)
        active_g = (
            (~is_idemp.to(device=device, dtype=torch.bool)).to(torch.float32)
            if is_idemp is not None
            else torch.ones((num_graphs,), dtype=torch.float32, device=device)
        )

        if self.hard_element_boost > 0.0 and atomic_numbers is not None and atomic_numbers.numel() == batch.numel():
            z_clamped = atomic_numbers.to(device=device, dtype=torch.long).clamp(0, self._hard_tail_z_lut.numel() - 1)
            atom_is_hard = self._hard_tail_z_lut.to(device)[z_clamped].to(torch.float32)
            graph_has_hard = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
            graph_has_hard.scatter_reduce_(0, batch, atom_is_hard, reduce="amax", include_self=True)
            w_graph = w_graph + self.hard_element_boost * (graph_has_hard * active_g)

        if self.high_strain_boost > 0.0:
            strain_frob = torch.linalg.norm(sigma_full.reshape(num_graphs, -1), dim=-1)
            is_high_strain = (strain_frob > self.high_strain_thresh).to(torch.float32)
            w_graph = w_graph + self.high_strain_boost * (is_high_strain * active_g)

        if is_idemp is not None and active_g.sum() > 0.5:
            active_mean = (w_graph * active_g).sum() / active_g.sum().clamp(min=1.0)
            w_graph = torch.where(active_g > 0.5, w_graph / active_mean.clamp(min=1e-6), torch.ones_like(w_graph))
        else:
            w_graph = w_graph / w_graph.mean().clamp(min=1e-6)

        w_atom = w_graph.index_select(0, batch)
        if is_idemp is not None:
            active_a = active_g.index_select(0, batch)
            if active_a.sum() > 0.5:
                active_a_mean = (w_atom * active_a).sum() / active_a.sum().clamp(min=1.0)
                w_atom = torch.where(active_a > 0.5, w_atom / active_a_mean.clamp(min=1e-6), torch.ones_like(w_atom))
            else:
                w_atom = w_atom / w_atom.mean().clamp(min=1e-6)
        else:
            w_atom = w_atom / w_atom.mean().clamp(min=1e-6)
        return w_graph, w_atom

    def _compute_lattice_loss(
        self, err_l: torch.Tensor, B: int, w_g: Optional[torch.Tensor]
    ) -> torch.Tensor:
        err_l_frob = torch.linalg.norm(err_l.reshape(B, -1), dim=-1)
        if w_g is not None:
            mse_per_g = (err_l * err_l).reshape(B, -1).mean(dim=-1)
            huber_per_g = F.smooth_l1_loss(
                err_l_frob, torch.zeros_like(err_l_frob), reduction="none", beta=self.huber_delta_l
            )
            return ((self.lattice_mse_scale * mse_per_g + huber_per_g) * w_g).mean()
        return self.lattice_mse_scale * (err_l * err_l).mean() + F.smooth_l1_loss(
            err_l_frob, torch.zeros_like(err_l_frob), beta=self.huber_delta_l
        )

    def _compute_idemp_term(
        self,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        is_idemp: Optional[torch.Tensor],
        batch: torch.Tensor,
        atom_idemp_gate: Optional[torch.Tensor] = None,
        graph_idemp_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if is_idemp is None or not is_idemp.any():
            return torch.zeros((), dtype=torch.float32, device=w_cart.device)
        atom_idemp = is_idemp.index_select(0, batch)
        sq_x = (w_cart[atom_idemp] ** 2).mean(dim=-1)
        if atom_idemp_gate is not None:
            loss_ix = (sq_x * atom_idemp_gate[atom_idemp]).mean()
        else:
            loss_ix = sq_x.mean()

        id_s = w_strain[is_idemp]
        id_s_frob = torch.linalg.norm(id_s.reshape(id_s.shape[0], -1), dim=-1)
        mse_s = (id_s ** 2).reshape(id_s.shape[0], -1).mean(dim=-1)
        huber_s = F.smooth_l1_loss(
            id_s_frob, torch.zeros_like(id_s_frob), reduction="none", beta=self.huber_delta_l
        )
        per_g_s = self.lattice_mse_scale * mse_s + huber_s
        if graph_idemp_gate is not None:
            loss_il = (per_g_s * graph_idemp_gate[is_idemp]).mean()
        else:
            loss_il = per_g_s.mean()
        return self.lambda_coord * loss_ix + self.lambda_lattice * loss_il

    @staticmethod
    def _apply_per_atom_chord_deadzone_x(
        err_x: torch.Tensor,
        dz_atom: Optional[torch.Tensor],
        batch: Optional[torch.Tensor] = None,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """O(3)-equivariant zero-CoM radial soft-threshold tube with per-atom deadzone `dz_atom: (N,)`."""
        if dz_atom is None:
            return err_x
        dz_cast = dz_atom.to(device=err_x.device, dtype=err_x.dtype)
        active = dz_cast > 0.0
        if not bool(active.any()):
            return err_x
        r = torch.sqrt(torch.sum(err_x * err_x, dim=-1, keepdim=True) + 1e-12)
        shrunk = err_x * (F.relu(r - dz_cast.unsqueeze(-1)) / r)
        out = torch.where(active.unsqueeze(-1), shrunk, err_x)
        if batch is not None and err_x.shape[0] > 0:
            B_eff = int(num_graphs) if num_graphs is not None else int(batch.max().item()) + 1
            graph_has_dz_f = torch.zeros((B_eff,), dtype=torch.float32, device=err_x.device)
            graph_has_dz_f.scatter_reduce_(0, batch, active.to(torch.float32), reduce="amax", include_self=True)
            graph_has_dz = graph_has_dz_f > 0.5
            reproj = project_zero_com(out, batch=batch, num_graphs=B_eff).to(dtype=err_x.dtype)
            out = torch.where(graph_has_dz.index_select(0, batch).unsqueeze(-1), reproj, out)
        return out

    @staticmethod
    def _apply_dft_chord_deadzone_x(
        err_x: torch.Tensor,
        dft_atom_mask: torch.Tensor,
        dz_x: float,
        batch: Optional[torch.Tensor] = None,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """Backward-compatible Cycle-02 wrapper delegating to `_apply_per_atom_chord_deadzone_x`."""
        if dz_x <= 0.0 or not bool(dft_atom_mask.any()):
            return err_x
        dz_atom = torch.where(
            dft_atom_mask.to(device=err_x.device, dtype=torch.bool),
            torch.full((err_x.shape[0],), float(dz_x), dtype=err_x.dtype, device=err_x.device),
            torch.zeros((err_x.shape[0],), dtype=err_x.dtype, device=err_x.device),
        )
        return V30MicroRefinerLoss._apply_per_atom_chord_deadzone_x(
            err_x, dz_atom, batch=batch, num_graphs=num_graphs
        )

    @staticmethod
    def _apply_per_graph_chord_deadzone_l(
        err_l: torch.Tensor,
        dz_graph: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """O(3)-congruent Frobenius soft-threshold tube with per-graph deadzone `dz_graph: (B,)`."""
        if dz_graph is None:
            return err_l
        dz_cast = dz_graph.to(device=err_l.device, dtype=err_l.dtype)
        active = dz_cast > 0.0
        if not bool(active.any()):
            return err_l
        B = err_l.shape[0]
        s = torch.sqrt(torch.sum(err_l.reshape(B, -1) ** 2, dim=-1) + 1e-12).view(B, 1, 1)
        shrunk = err_l * (F.relu(s - dz_cast.view(B, 1, 1)) / s)
        return torch.where(active.view(B, 1, 1), shrunk, err_l)

    @staticmethod
    def _apply_dft_chord_deadzone_l(
        err_l: torch.Tensor,
        dft_graph_mask: torch.Tensor,
        dz_l: float,
    ) -> torch.Tensor:
        """Backward-compatible Cycle-02 wrapper delegating to `_apply_per_graph_chord_deadzone_l`."""
        if dz_l <= 0.0 or not bool(dft_graph_mask.any()):
            return err_l
        dz_graph = torch.where(
            dft_graph_mask.to(device=err_l.device, dtype=torch.bool),
            torch.full((err_l.shape[0],), float(dz_l), dtype=err_l.dtype, device=err_l.device),
            torch.zeros((err_l.shape[0],), dtype=err_l.dtype, device=err_l.device),
        )
        return V30MicroRefinerLoss._apply_per_graph_chord_deadzone_l(err_l, dz_graph)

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
        dft_graph_mask: Optional[torch.Tensor] = None,
        dft_bond_dz: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """6:1 Asymmetric Short-Bond Repulsive Wall + 4:1 Compressive EOS with per-atom tube bond deadzone
        (hard Pauli excess `pauli_excess` stays 100% un-deadzoned everywhere)."""
        device = frac_t.device
        B = int(cell_t.shape[0])
        if dz_atom_bond is None and dft_graph_mask is not None and dft_bond_dz > 0.0:
            dft_atom = dft_graph_mask.to(device=device, dtype=torch.bool).index_select(0, batch)
            dz_atom_bond = torch.where(
                dft_atom,
                torch.full((frac_t.shape[0],), float(dft_bond_dz), dtype=torch.float32, device=device),
                torch.zeros((frac_t.shape[0],), dtype=torch.float32, device=device),
            )

        delta_theta = torch.diagonal(err_l, dim1=-2, dim2=-1).sum(dim=-1)
        comp_vol = F.relu(-delta_theta)
        exp_vol = F.relu(delta_theta)
        loss_asym_eos = (self.asym_eos_comp_ratio * (comp_vol * comp_vol) + (exp_vol * exp_vol)).mean()

        if self.asym_bond_weight <= 0.0 or frac_t.shape[0] == 0:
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
                dz_edge = torch.maximum(dz_atom_bond.index_select(0, snd), dz_atom_bond.index_select(0, rcv))
                comp_d = F.relu(raw_comp_d - dz_edge)
                stretch_d = F.relu(raw_stretch_d - dz_edge)
            else:
                comp_d = raw_comp_d
                stretch_d = raw_stretch_d

            # Hard Pauli short-bond quadratic barrier stays 100% un-deadzoned everywhere
            pauli_excess = F.relu(raw_comp_d - 0.03)

            edge_loss = w_stiff * (
                self.asym_comp_ratio
                * F.smooth_l1_loss(comp_d, torch.zeros_like(comp_d), reduction="none", beta=0.08)
                + self.asym_pauli_quad * (pauli_excess * pauli_excess)
                + F.smooth_l1_loss(stretch_d, torch.zeros_like(stretch_d), reduction="none", beta=0.05)
            )
            loss_asym_bond = edge_loss.mean()

        return loss_asym_bond, loss_asym_eos

    def forward(
        self,
        micro_student: nn.Module,
        micro_batch: Dict[str, Any],
        stage: int = 2,
        return_hidden_step1: bool = True,
    ) -> Dict[str, Any]:
        """Executes full 100%-batch 2-step micro-rollout (`lam=0.5 -> lam=1.0`) with Step-1 & Step-2 Pauli/EOS."""
        species = micro_batch["species"]
        frac_m0 = micro_batch["frac_t"]
        cell_m0 = micro_batch["cell_t"]
        frac_1 = micro_batch["frac_1"]
        cell_1 = micro_batch["cell_1"]
        batch = micro_batch["batch"]
        z_full = micro_batch.get("atomic_numbers", None)
        is_idemp = micro_batch.get("is_idemp_sample", None)

        B = int(cell_m0.shape[0])
        N = int(species.shape[0])
        device = frac_m0.device

        dft_sp = micro_batch.get("is_dft_spliced", None)
        stat_iv = micro_batch.get("is_static_inverse", None)
        is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
        if isinstance(dft_sp, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | dft_sp.to(device=device, dtype=torch.bool)
        if isinstance(stat_iv, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | stat_iv.to(device=device, dtype=torch.bool)
        dft_atom_mask = is_dft_or_stat.index_select(0, batch)

        lam_half = torch.full((B,), 0.5, dtype=torch.float32, device=device)
        lam_one = torch.ones((B,), dtype=torch.float32, device=device)

        # -------------------- Micro-Step 1 (lam = 0.5 -> Geodesic Midpoint) --------------------
        out_s1 = _forward_micro_compat(
            micro_student=micro_student,
            species=species,
            frac_coords=frac_m0,
            cell=cell_m0,
            batch=batch,
            lam=lam_half,
            return_hidden=return_hidden_step1,
            secant_state=None,
        )

        # -------------------- Micro-Step 2 (100%-Batch Closure: lam = 1.0 -> Basin G_1^*) --------------------
        # Always run full-batch `out_s2` on detached `(f_mid, c_mid)` so `l_repa_2`, `lf2/ls2` force/stress
        # distillation, `loss_idemp`, and `loss_aux_e` differentiate strictly wrt Step-2 parameters (`0`
        # adversarial coordinate gradient leakage into Step-1 `(w_cart_1, w_strain_1)`!).
        f_mid = out_s1["frac_next"].detach()
        c_mid = out_s1["cell_next"].detach()
        sec_s1 = out_s1.get("secant_state", None)

        out_s2 = _forward_micro_compat(
            micro_student=micro_student,
            species=species,
            frac_coords=f_mid,
            cell=c_mid,
            batch=batch,
            lam=lam_one,
            return_hidden=bool(return_hidden_step1 and self.enable_step2_repa),
            secant_state=sec_s1,
        )

        # Optional 30% topology-frozen differentiable `(f_mid_unwrap, c_mid)` unroll strictly for `loss_step2`
        is_unroll = torch.zeros((B,), dtype=torch.bool, device=device)
        unroll_idx: Optional[torch.Tensor] = None
        atom_unroll: Optional[torch.Tensor] = None
        out_s2_un: Optional[Dict[str, Any]] = None
        f_mid_unwrap_live: Optional[torch.Tensor] = None
        c_mid_live = out_s1["cell_next"]

        if self.unroll_fmid_prob > 0.0 and B > 0:
            non_idemp = (
                (~is_idemp.to(device=device, dtype=torch.bool))
                if is_idemp is not None
                else torch.ones((B,), dtype=torch.bool, device=device)
            )
            non_idemp_idx = torch.where(non_idemp)[0]
            k_unroll = int(round(self.unroll_fmid_prob * float(non_idemp_idx.numel())))
            if non_idemp_idx.numel() > 0:
                k_unroll = max(1, min(int(non_idemp_idx.numel()), k_unroll))
            if k_unroll > 0:
                perm_u = torch.randperm(non_idemp_idx.numel(), device=device)[:k_unroll]
                unroll_idx, _ = torch.sort(non_idemp_idx[perm_u])
                is_unroll[unroll_idx] = True

        if unroll_idx is not None and bool(is_unroll.any()):
            f_mid_unwrap_live = out_s1.get("frac_next_unwrap", None)
            if f_mid_unwrap_live is None:
                with torch.amp.autocast("cuda", enabled=False):
                    f_mid_unwrap_live = step_fractional_coords(
                        frac_coords=frac_m0.to(torch.float32),
                        w_cart=out_s1["w_cart"].to(torch.float32),
                        cell=cell_m0.to(torch.float32),
                        lam=lam_half,
                        batch=batch,
                        num_graphs=B,
                        wrap=False,
                    ).to(frac_m0.dtype)
            B_u = int(unroll_idx.numel())
            remap_u = torch.full((B,), -1, dtype=torch.long, device=device)
            remap_u[unroll_idx] = torch.arange(B_u, dtype=torch.long, device=device)
            b_u_full = remap_u.index_select(0, batch)
            atom_unroll = b_u_full >= 0
            f_mid_step2 = torch.where(atom_unroll.unsqueeze(-1), f_mid_unwrap_live, f_mid_unwrap_live.detach())
            c_mid_step2 = torch.where(is_unroll.view(B, 1, 1), c_mid_live, c_mid_live.detach())

            sec_u = _slice_secant_state(secant_state=sec_s1, graph_idx=unroll_idx, node_mask=atom_unroll)
            out_s2_un = _forward_micro_compat(
                micro_student=micro_student,
                species=species[atom_unroll],
                frac_coords=f_mid_unwrap_live[atom_unroll],
                cell=c_mid_live.index_select(0, unroll_idx),
                batch=b_u_full[atom_unroll],
                lam=torch.ones((B_u,), dtype=torch.float32, device=device),
                return_hidden=False,
                secant_state=sec_u,
            )
        else:
            f_mid_step2 = f_mid
            c_mid_step2 = c_mid

        with torch.amp.autocast("cuda", enabled=False):
            w_cart_1 = out_s1["w_cart"].to(torch.float32)
            w_strain_1 = out_s1["w_strain"].to(torch.float32)
            w_cart_2 = out_s2["w_cart"].to(torch.float32)
            w_strain_2 = out_s2["w_strain"].to(torch.float32)

            with torch.no_grad():
                delta_r_01 = compute_cartesian_chord(
                    frac_m0, frac_1, cell_m0, batch=batch, num_graphs=B
                ).to(torch.float32)
                sigma_01 = right_log_metric_strain(cell_m0, cell_1).to(torch.float32)
                df_01 = zero_com_torus_logmap(
                    frac_m0.to(torch.float32), frac_1.to(torch.float32), batch=batch, num_graphs=B
                )
                frac_mid_star = torch.remainder(frac_m0.to(torch.float32) + 0.5 * df_01, 1.0)
                cell_mid_star = exp_strain_step(cell=cell_m0.to(torch.float32), w_strain=sigma_01, lam=lam_half)
                w_g, w_a = self._compute_hard_tail_weights(
                    atomic_numbers=z_full, sigma_full=sigma_01, batch=batch, num_graphs=B, is_idemp=is_idemp
                )
                delta_r_2 = compute_cartesian_chord(
                    f_mid, frac_1, c_mid, batch=batch, num_graphs=B
                ).to(torch.float32)
                sigma_2 = right_log_metric_strain(c_mid, cell_1).to(torch.float32)

                # Build O(3) & supercell-invariant graph-level equilibrium deadzone tubes & force-gated idempotency
                has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = self._compute_graph_endpoint_fmax_and_stress(
                    micro_batch, batch=batch, B=B, N=N, device=device
                )
                f1_fmax_atom = f1_fmax_g.index_select(0, batch) if (has_f1 and N > 0) else torch.zeros((N,), dtype=torch.float32, device=device)

                dz_prop_atom = self.prophet_chord_deadzone_x + torch.clamp(
                    self.prophet_force_tube_gain * F.relu(f1_fmax_atom - 0.005), max=0.012
                )
                dz_x_atom = torch.where(
                    dft_atom_mask,
                    torch.full((N,), self.dft_chord_deadzone_x, dtype=torch.float32, device=device),
                    dz_prop_atom,
                )
                dz_l_graph = torch.where(
                    is_dft_or_stat,
                    torch.full((B,), self.dft_chord_deadzone_l, dtype=torch.float32, device=device),
                    torch.full((B,), self.prophet_chord_deadzone_l, dtype=torch.float32, device=device),
                )

                atom_idemp_gate: Optional[torch.Tensor] = None
                if self.idemp_force_sigma_eV_A > 0.0 and has_f1 and N > 0:
                    f1_known_atom = f1_known_g.index_select(0, batch)
                    atom_idemp_gate = torch.where(
                        f1_known_atom,
                        torch.exp(-((f1_fmax_atom / self.idemp_force_sigma_eV_A) ** 2)),
                        torch.zeros_like(f1_fmax_atom),
                    )

                graph_idemp_gate: Optional[torch.Tensor] = None
                if self.idemp_stress_sigma_gpa > 0.0 and has_s1:
                    graph_idemp_gate = torch.where(
                        s1_known_g,
                        torch.exp(-((s1_frob_gpa / self.idemp_stress_sigma_gpa) ** 2)),
                        torch.zeros_like(s1_frob_gpa),
                    )

            err_x_1 = self._apply_per_atom_chord_deadzone_x(
                0.5 * (w_cart_1 - delta_r_01),
                0.5 * dz_x_atom,
                batch=batch,
                num_graphs=B,
            )
            err_l_1 = self._apply_per_graph_chord_deadzone_l(
                0.5 * (w_strain_1 - sigma_01), 0.5 * dz_l_graph
            )

            loss_s1_x = weighted_dual_slope_coord_loss(
                err_x_1, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
            )
            loss_s1_l = self._compute_lattice_loss(err_l_1, B=B, w_g=w_g)
            loss_s1_bond, loss_s1_eos = self._compute_asymmetric_bond_and_eos_loss(
                frac_t=frac_m0.to(torch.float32),
                cell_t=cell_m0.to(torch.float32),
                frac_step=frac_mid_star,
                cell_step=cell_mid_star,
                w_cart_pred=w_cart_1,
                w_strain_pred=w_strain_1,
                err_l=err_l_1,
                lam_safe=lam_half,
                batch=batch,
                atomic_numbers=z_full,
                dz_atom_bond=0.5 * dz_x_atom,
            )
            loss_step1 = (
                self.lambda_coord * loss_s1_x
                + self.lambda_lattice * loss_s1_l
                + self.asym_bond_weight * loss_s1_bond
                + self.asym_eos_weight * loss_s1_eos
            )

            if atom_unroll is not None and unroll_idx is not None and out_s2_un is not None and f_mid_unwrap_live is not None:
                B_u = int(unroll_idx.numel())
                b_u_sub = remap_u.index_select(0, batch)[atom_unroll]
                wc2_u = out_s2_un["w_cart"].to(torch.float32)
                ws2_u = out_s2_un["w_strain"].to(torch.float32)
                w_cart_2_step2 = w_cart_2.clone().index_put((atom_unroll,), wc2_u)
                w_strain_2_step2 = w_strain_2.clone().index_put((unroll_idx,), ws2_u)

                with torch.no_grad():
                    df_mid_1_u = zero_com_torus_logmap(
                        f_mid_unwrap_live[atom_unroll].detach().to(torch.float32),
                        frac_1[atom_unroll].to(torch.float32),
                        batch=b_u_sub,
                        num_graphs=B_u,
                    )
                    f_1_sheet_u = f_mid_unwrap_live[atom_unroll].detach().to(torch.float32) + df_mid_1_u

                f_end_u = out_s2_un.get("frac_next_unwrap", None)
                if f_end_u is None:
                    f_end_u = step_fractional_coords(
                        frac_coords=f_mid_unwrap_live[atom_unroll].to(torch.float32),
                        w_cart=wc2_u,
                        cell=c_mid_live.index_select(0, unroll_idx).to(torch.float32),
                        lam=torch.ones((B_u,), dtype=torch.float32, device=device),
                        batch=b_u_sub,
                        num_graphs=B_u,
                        wrap=False,
                    )
                else:
                    f_end_u = f_end_u.to(torch.float32)

                c_mid_u_det = c_mid.index_select(0, unroll_idx).to(torch.float32)
                err_x_2_u = project_zero_com(
                    torch.bmm((f_end_u - f_1_sheet_u).unsqueeze(1), c_mid_u_det.index_select(0, b_u_sub)).squeeze(1),
                    batch=b_u_sub,
                    num_graphs=B_u,
                )
                err_l_2_u = -right_log_metric_strain(
                    out_s2_un["cell_next"].to(torch.float32),
                    cell_1.index_select(0, unroll_idx).to(torch.float32),
                )
                raw_err_x_2 = (w_cart_2 - delta_r_2).clone().index_put((atom_unroll,), err_x_2_u)
                raw_err_l_2 = (w_strain_2 - sigma_2).clone().index_put((unroll_idx,), err_l_2_u)
            else:
                w_cart_2_step2 = w_cart_2
                w_strain_2_step2 = w_strain_2
                raw_err_x_2 = w_cart_2 - delta_r_2
                raw_err_l_2 = w_strain_2 - sigma_2

            err_x_2 = self._apply_per_atom_chord_deadzone_x(
                raw_err_x_2,
                dz_x_atom,
                batch=batch,
                num_graphs=B,
            )
            err_l_2 = self._apply_per_graph_chord_deadzone_l(
                raw_err_l_2, dz_l_graph
            )

            loss_s2_x = weighted_dual_slope_coord_loss(
                err_x_2, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
            )
            loss_s2_l = self._compute_lattice_loss(err_l_2, B=B, w_g=w_g)
            loss_s2_bond, loss_s2_eos = self._compute_asymmetric_bond_and_eos_loss(
                frac_t=f_mid_step2.to(torch.float32),
                cell_t=c_mid_step2.to(torch.float32),
                frac_step=frac_1.to(torch.float32),
                cell_step=cell_1.to(torch.float32),
                w_cart_pred=w_cart_2_step2,
                w_strain_pred=w_strain_2_step2,
                err_l=err_l_2,
                lam_safe=lam_one,
                batch=batch,
                atomic_numbers=z_full,
                dz_atom_bond=dz_x_atom,
            )
            loss_step2 = (
                self.lambda_coord * loss_s2_x
                + self.lambda_lattice * loss_s2_l
                + self.asym_bond_weight * loss_s2_bond
                + self.asym_eos_weight * loss_s2_eos
            )

            # Force-gated fixed-point idempotency on BOTH Step 1 (lam=0.5) and Step 2 (lam=1.0)
            loss_idemp = 0.5 * (
                self._compute_idemp_term(w_cart_1, w_strain_1, is_idemp, batch, atom_idemp_gate, graph_idemp_gate)
                + self._compute_idemp_term(w_cart_2, w_strain_2, is_idemp, batch, atom_idemp_gate, graph_idemp_gate)
            )

            if "e_1" in micro_batch and "aux_energy_per_atom" in out_s2:
                e_pred = out_s2["aux_energy_per_atom"].to(torch.float32)
                e_tgt = micro_batch["e_1"].to(torch.float32)
                valid_e = torch.isfinite(e_tgt) & (~is_dft_or_stat)
                loss_aux_e = F.smooth_l1_loss(e_pred[valid_e], e_tgt[valid_e], beta=0.02) if valid_e.any() else e_pred.sum() * 0.0
            else:
                loss_aux_e = torch.zeros((), dtype=torch.float32, device=device)

            eff_s2_w = self.step2_weight if stage >= 2 else (0.5 * self.step2_weight)
            eff_idemp_w = self.idemp_weight
            total_loss = (
                self.step1_weight * loss_step1
                + eff_s2_w * loss_step2
                + eff_idemp_w * loss_idemp
                + self.aux_e_weight * loss_aux_e
            )

        with torch.no_grad():
            active_atoms = delta_r_01.norm(dim=-1) > 1e-3
            cos_s1 = (
                F.cosine_similarity(w_cart_1[active_atoms], delta_r_01[active_atoms], dim=-1).mean()
                if active_atoms.any()
                else torch.tensor(1.0, dtype=torch.float32, device=device)
            )
            res_cart_k2 = compute_cartesian_chord(
                out_s2["frac_next"].detach(), frac_1, out_s2["cell_next"].detach(), batch=batch, num_graphs=B
            )
            train_k2_rmsd = torch.sqrt((res_cart_k2 ** 2).sum(dim=-1).mean())
            init_rmsd = torch.sqrt((delta_r_01 ** 2).sum(dim=-1).mean())

        return {
            "loss": total_loss,
            "loss_step1": loss_step1.detach(),
            "loss_step2": loss_step2.detach(),
            "loss_s1_x": loss_s1_x.detach(),
            "loss_s2_x": loss_s2_x.detach(),
            "loss_s1_l": loss_s1_l.detach(),
            "loss_s2_l": loss_s2_l.detach(),
            "loss_asym_bond": (0.5 * (loss_s1_bond + loss_s2_bond)).detach(),
            "loss_asym_eos": (0.5 * (loss_s1_eos + loss_s2_eos)).detach(),
            "loss_idemp": loss_idemp.detach(),
            "loss_aux_e": loss_aux_e.detach(),
            "chord_cosine_sim": cos_s1.detach(),
            "init_micro_rmsd_A": init_rmsd.detach(),
            "final_micro_rmsd_A": train_k2_rmsd.detach(),
            "out_s1": out_s1,
            "out_s2": out_s2,
            "f_mid": f_mid,
            "c_mid": c_mid,
            "secant_s1": sec_s1,
        }


class V30ForceStressDistillationLoss(nn.Module):
    """Distills exact Prophet Teacher forces (1o, eV/A) & virial stress (Sym(3), Voigt GPa) into student heads."""

    def __init__(
        self,
        teacher_box: FrozenTeacherBox,
        force_huber_delta: float = 0.015,
        stress_huber_delta_gpa: float = 0.20,
        force_cos_weight: float = 0.20,
        deadzone_f_dft: float = 0.0,
        deadzone_s_dft_gpa: float = 0.0,
        max_force_clip_eV_A: float = 10.0,
        max_stress_clip_gpa: float = 30.0,
        focal_beta_f: float = 0.0,
    ) -> None:
        super().__init__()
        self._teacher_box = teacher_box
        self._thermo_helper = ThermoPhysicsLoss(teacher_box=teacher_box)
        self.force_huber_delta = float(force_huber_delta)
        self.stress_huber_delta_gpa = float(stress_huber_delta_gpa)
        self.force_cos_weight = float(force_cos_weight)
        self.deadzone_f_dft = float(deadzone_f_dft)
        self.deadzone_s_dft_gpa = float(deadzone_s_dft_gpa)
        self.max_force_clip_eV_A = float(max_force_clip_eV_A)
        self.max_stress_clip_gpa = float(max_stress_clip_gpa)
        self.focal_beta_f = max(0.0, float(focal_beta_f))

    def forward(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        pred_forces: Optional[torch.Tensor],
        pred_stress: Optional[torch.Tensor],
        is_dft_or_static: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        device = frac_coords.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        B = int(cell.shape[0])
        if B == 0 or (pred_forces is None and pred_stress is None):
            return zero, zero, {"loss_force_distill": 0.0, "loss_stress_distill": 0.0, "force_cos_sim": 0.0}

        with torch.amp.autocast("cuda", enabled=False):
            _, forces_t, stress_t = self._thermo_helper._eval_prophet_1st_order_detached(
                species=species, frac_pred=frac_coords, cell_pred=cell, batch=batch
            )
            dft_mask = (
                is_dft_or_static.to(device=device, dtype=torch.bool)
                if is_dft_or_static is not None
                else torch.zeros((B,), dtype=torch.bool, device=device)
            )
            dz_f_g = torch.where(
                dft_mask,
                torch.full((B,), self.deadzone_f_dft, dtype=torch.float32, device=device),
                torch.zeros((B,), dtype=torch.float32, device=device),
            )
            dz_s_g = torch.where(
                dft_mask,
                torch.full((B,), self.deadzone_s_dft_gpa, dtype=torch.float32, device=device),
                torch.zeros((B,), dtype=torch.float32, device=device),
            )

            forces_t_z = project_zero_com(forces_t.to(torch.float32), batch=batch, num_graphs=B)
            f_norm = torch.linalg.norm(forces_t_z, dim=-1)
            f_clipped = torch.clamp(f_norm, max=self.max_force_clip_eV_A)
            f_eff = F.relu(f_clipped - dz_f_g.index_select(0, batch))
            forces_t_shrunk = forces_t_z * (f_eff / (f_norm + 1e-12)).unsqueeze(-1)
            forces_t_safe = project_zero_com(forces_t_shrunk, batch=batch, num_graphs=B)
            f_safe_norm = torch.linalg.norm(forces_t_safe, dim=-1)

            loss_f = zero
            f_cos_val = 0.0
            if pred_forces is not None:
                pf = pred_forces.to(torch.float32)
                df_norm = torch.clamp_min(
                    torch.sqrt(torch.sum((pf - forces_t_safe) ** 2, dim=-1) + 1e-12) - 1e-6,
                    0.0,
                )
                per_atom_f_huber = F.smooth_l1_loss(
                    df_norm, torch.zeros_like(df_norm), reduction="none", beta=self.force_huber_delta
                )
                if self.focal_beta_f > 0.0:
                    w_foc = compute_supercell_invariant_focal_weights(
                        f_safe_norm * f_safe_norm, batch=batch, num_graphs=B, beta_focal=self.focal_beta_f
                    ).detach()
                    loss_f_mag = (per_atom_f_huber * w_foc).mean()
                else:
                    loss_f_mag = per_atom_f_huber.mean()

                active_f = f_safe_norm > 0.015
                if active_f.any():
                    cos_f = F.cosine_similarity(pf[active_f], forces_t_safe[active_f], dim=-1).mean()
                    f_cos_val = float(cos_f.detach().item())
                    loss_f = loss_f_mag + self.force_cos_weight * (1.0 - cos_f)
                else:
                    loss_f = loss_f_mag
                    f_cos_val = 1.0

            loss_s = zero
            if pred_stress is not None:
                ps_sym_gpa = 0.5 * (pred_stress + pred_stress.transpose(-1, -2)).to(torch.float32) * EV_PER_A3_TO_GPA
                ts_sym_gpa = 0.5 * (stress_t + stress_t.transpose(-1, -2)).to(torch.float32) * EV_PER_A3_TO_GPA
                ts_sym_gpa = torch.nan_to_num(ts_sym_gpa, nan=0.0, posinf=0.0, neginf=0.0)
                ts_spec = torch.linalg.eigvalsh(ts_sym_gpa).abs().amax(dim=-1)
                ts_clipped = torch.clamp(ts_spec, max=self.max_stress_clip_gpa)
                ts_eff = F.relu(ts_clipped - dz_s_g)
                ts_sym_safe_gpa = ts_sym_gpa * (ts_eff / (ts_spec + 1e-12)).view(B, 1, 1)
                ds_rms = torch.clamp_min(
                    torch.sqrt(torch.sum((ps_sym_gpa - ts_sym_safe_gpa) ** 2, dim=(-2, -1)) / 3.0 + 1e-12) - 1e-6,
                    0.0,
                )
                loss_s = F.smooth_l1_loss(ds_rms, torch.zeros_like(ds_rms), beta=self.stress_huber_delta_gpa)

        return (
            loss_f,
            loss_s,
            {
                "loss_force_distill": float(loss_f.detach().item()),
                "loss_stress_distill": float(loss_s.detach().item()),
                "force_cos_sim": f_cos_val,
            },
        )


class V30VariationalThermoPhysicsLoss(V27DFTSafeThermoPhysicsLoss):
    """V3.0 isolated subclass of `V27DFTSafeThermoPhysicsLoss` adding:
      1. Exact O(3)-equivariant & 2x2x2 supercell-invariant Zero-CoM Focal Force-Work (`loss_force_zero_1st`),
         eliminating `1/N_b` dilution on high-force outlier atoms without altering cell-strain balance;
      2. Optional `unmask_dft_2nd_order=True` (with graph-specific `dz_f_vec` / `dz_s_vec`) inside the
         variational DFT deadzone tube so stiff covalent optical modes receive full Hessian restoring gradients.
    """

    def __init__(
        self,
        teacher_box: Optional[FrozenTeacherBox] = None,
        focal_beta_f: float = 3.0,
        unmask_dft_2nd_order: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(teacher_box=teacher_box, **kwargs)
        self.focal_beta_f = max(0.0, float(focal_beta_f))
        self.unmask_dft_2nd_order = bool(unmask_dft_2nd_order)

    def forward_v30(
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
        enable_force_zero_1st: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        device = frac_t.device
        num_graphs = int(cell_t.shape[0])
        zero_anchor = (w_cart.sum() + w_strain.sum()) * 0.0

        if (not enable_1st_order and not enable_2nd_order and not enable_force_zero_1st) or num_graphs == 0:
            return (
                zero_anchor,
                zero_anchor,
                zero_anchor,
                {
                    "thermo_1st_loss": 0.0,
                    "thermo_2nd_loss": 0.0,
                    "force_zero_1st_loss": 0.0,
                    "convex_gate_pass_rate": 0.0,
                    "mean_pred_fmax": 0.0,
                    "mean_pred_smax_gpa": 0.0,
                },
            )

        frac_unwrap, cell_pred = self.build_1step_prediction_from_model_out(
            frac_t=frac_t, cell_t=cell_t, w_cart=w_cart, w_strain=w_strain, batch=batch, lam=lam
        )

        e_pred_det, forces_det, stress_det = self._eval_prophet_1st_order_detached(
            species=species, frac_pred=frac_unwrap, cell_pred=cell_pred, batch=batch
        )

        forces_det_z = project_zero_com(forces_det.to(torch.float32), batch=batch, num_graphs=num_graphs)
        f_atom_norm = torch.linalg.norm(forces_det_z, dim=-1)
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

        if self.unmask_dft_2nd_order:
            gate_mask = (fmax_graph < self.gate_fmax) & (smax_gpa_graph < self.gate_smax_gpa)
        else:
            gate_mask = (
                (fmax_graph < self.gate_fmax)
                & (smax_gpa_graph < self.gate_smax_gpa)
                & (~is_spliced_bool)
                & (~is_stat_bool)
            )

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

        loss_1st = zero_anchor
        loss_fw = zero_anchor
        if enable_1st_order or enable_force_zero_1st:
            dz_f_atom = dz_f_vec.index_select(0, batch)
            f_clipped_mag = torch.clamp(f_atom_norm, max=self.max_force_clip_eV_A)
            f_eff_mag = F.relu(f_clipped_mag - dz_f_atom)
            forces_shrunk = forces_det_z * (f_eff_mag / (f_atom_norm + 1e-12)).unsqueeze(-1)
            forces_det_safe = project_zero_com(forces_shrunk, batch=batch, num_graphs=num_graphs)

            s_clipped_mag = torch.clamp(smax_gpa_graph, max=self.max_stress_clip_gpa)
            s_eff_mag = F.relu(s_clipped_mag - dz_s_vec)
            stress_det_safe = stress_det * (s_eff_mag / (smax_gpa_graph + 1e-12)).view(num_graphs, 1, 1)

            if enable_1st_order:
                e_tilde = self.compute_exact_1st_order_surrogate_energy(
                    frac_unwrap=frac_unwrap,
                    cell_pred=cell_pred,
                    e_pred_det=e_pred_det,
                    forces_det=forces_det_safe,
                    stress_det=stress_det_safe,
                    batch=batch,
                )
                e1_f32 = (
                    e_1.to(torch.float32)
                    if e_1 is not None
                    else torch.full((num_graphs,), float("nan"), device=device)
                )
                has_prophet_e1 = torch.isfinite(e1_f32) & (~is_dft_or_static)
                fmax_clipped = torch.clamp(fmax_graph, max=self.max_force_clip_eV_A)
                f_exc_base = F.relu(fmax_clipped - dz_f_vec)
                elastic_baseline = (0.02 * (f_exc_base ** 2) + 0.002 * (s_eff_mag ** 2)).detach()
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
                counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)
                f_safe_sq = torch.sum(forces_det_safe * forces_det_safe, dim=-1)
                w_focal = compute_supercell_invariant_focal_weights(
                    f_safe_sq, batch=batch, num_graphs=num_graphs, beta_focal=self.focal_beta_f
                )
                f_focal = project_zero_com(
                    w_focal.unsqueeze(-1) * forces_det_safe, batch=batch, num_graphs=num_graphs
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
            b_sub = int(sel_graphs.numel())
            batch_sub = graph_remap[batch[node_sel]]
            dz_f_sub = dz_f_vec.index_select(0, sel_graphs).index_select(0, batch_sub)
            dz_s_sub = dz_s_vec.index_select(0, sel_graphs)

            f_norm_sub = torch.sqrt(torch.sum(forces_2nd * forces_2nd, dim=-1) + 1e-12)
            f_excess = F.relu(f_norm_sub - dz_f_sub)
            f_huber_node = F.huber_loss(
                f_excess, torch.zeros_like(f_excess), reduction="none", delta=self.huber_delta_f
            )
            counts_sub = torch.bincount(batch_sub, minlength=b_sub).clamp(min=1).to(torch.float32)
            f_graph_loss = torch.zeros((b_sub,), dtype=torch.float32, device=device)
            f_graph_loss.scatter_add_(0, batch_sub, f_huber_node)
            f_loss_mean = (f_graph_loss / counts_sub).mean()

            s_sym_gpa = 0.5 * (stress_2nd + stress_2nd.transpose(-1, -2)) * EV_PER_A3_TO_GPA
            s_norm_sub = torch.sqrt(torch.sum(s_sym_gpa * s_sym_gpa, dim=(-2, -1)) / 3.0 + 1e-12)
            s_excess = F.relu(s_norm_sub - dz_s_sub)
            s_loss_mean = F.huber_loss(
                s_excess, torch.zeros_like(s_excess), reduction="mean", delta=self.huber_delta_s_gpa
            )
            loss_2nd = f_loss_mean + self.gamma_stress * s_loss_mean

        stats = {
            "thermo_1st_loss": float(loss_1st.detach().item()),
            "thermo_2nd_loss": float(loss_2nd.detach().item()),
            "force_zero_1st_loss": float(loss_fw.detach().item()),
            "convex_gate_pass_rate": float(gate_mask.to(torch.float32).mean().item()),
            "mean_pred_e_per_atom": float(e_pred_det.mean().item()),
            "mean_pred_fmax": float(fmax_graph.mean().item()),
            "mean_pred_smax_gpa": float(smax_gpa_graph.mean().item()),
        }
        return loss_1st, loss_2nd, loss_fw, stats


class V30MicroRefinerAuxCriterion(ProphetFlowAuxCriterion):
    """V3.0 Auxiliary Criterion combining Equivariant REPA, Force/Stress Distillation & K_micro=2 Variational Thermo."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        student_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        repa_early_pair: Tuple[int, int] = (2, 4),
        repa_late_pair: Tuple[int, int] = (4, 8),
        force_distill_fraction: float = 0.50,
        thermo_subbatch_fraction: float = 0.50,
        w_repa: float = 0.10,
        w_basin: float = 0.03,
        w_disp: float = 0.0,
        w_force_distill: float = 0.20,
        w_stress_distill: float = 0.05,
        w_thermo_1st: float = 0.06,
        w_thermo_2nd: float = 0.03,
        w_force_zero_1st: float = 0.0,
        focal_beta_f: float = 3.0,
        unmask_dft_2nd_order: bool = False,
        deadzone_f: float = 0.008,
        deadzone_s_gpa: float = 0.08,
        deadzone_f_dft: float = 0.10,
        deadzone_s_dft_gpa: float = 1.00,
        distill_deadzone_f_dft: Optional[float] = None,
        distill_deadzone_s_dft_gpa: Optional[float] = None,
        distill_focal_beta_f: float = 0.0,
        force_huber_delta: float = 0.015,
        force_cos_weight: float = 0.20,
        max_force_clip_eV_A: float = 5.0,
        max_stress_clip_gpa: float = 20.0,
        tau_e: float = 0.02,
        m0_floor: float = 0.002,
        enable_force_distill: bool = True,
        enable_step2_repa: bool = False,
        unroll_fmid_thermo_prob: float = 0.0,
        **kwargs: Any,
    ) -> None:
        max_2nd_frac = float(kwargs.pop("max_2nd_order_fraction", 0.25))
        super().__init__(
            ckpt_path=ckpt_path,
            use_kernel=use_kernel,
            student_irreps=student_irreps,
            repa_early_pair=repa_early_pair,
            repa_late_pair=repa_late_pair,
            **kwargs,
        )
        self.tau_e = float(tau_e)
        self.m0_floor = float(m0_floor)
        self.stage1_steps = max(0, int(kwargs.get("stage1_steps", 1000)))
        self.force_distill_fraction = float(force_distill_fraction)
        self.thermo_subbatch_fraction = float(thermo_subbatch_fraction)
        self.w_repa = float(w_repa)
        self.w_basin = float(w_basin)
        self.w_disp = float(w_disp)
        self.w_force_distill = float(w_force_distill)
        self.w_stress_distill = float(w_stress_distill)
        self.w_thermo_1st = float(w_thermo_1st)
        self.w_thermo_2nd = float(w_thermo_2nd)
        self.w_force_zero_1st = max(0.0, float(w_force_zero_1st))
        self.enable_force_distill = bool(enable_force_distill)
        self.enable_step2_repa = bool(enable_step2_repa)
        self.unroll_fmid_thermo_prob = max(0.0, min(1.0, float(unroll_fmid_thermo_prob)))
        self.repa_late_pair_cfg = tuple(repa_late_pair)

        eff_distill_dz_f = deadzone_f_dft if distill_deadzone_f_dft is None else float(distill_deadzone_f_dft)
        eff_distill_dz_s = deadzone_s_dft_gpa if distill_deadzone_s_dft_gpa is None else float(distill_deadzone_s_dft_gpa)

        need_teacher = (
            self.enable_force_distill
            or self.enable_repa
            or self.enable_thermo_1st
            or self.enable_thermo_2nd
            or (self.w_force_zero_1st > 0.0)
        )
        if self._teacher_box is None and need_teacher:
            self._teacher_box = FrozenTeacherBox(ckpt_path=ckpt_path, use_kernel=use_kernel)

        if self.enable_repa and self._teacher_box is not None:
            self.repa_loss_fn = V26LogNormEquivariantREPALoss(
                teacher_box=self._teacher_box,
                student_irreps=student_irreps,
                early_pair=repa_early_pair,
                late_pair=repa_late_pair,
            )
        self.force_distill_fn: Optional[V30ForceStressDistillationLoss] = None
        if self.enable_force_distill and self._teacher_box is not None:
            self.force_distill_fn = V30ForceStressDistillationLoss(
                teacher_box=self._teacher_box,
                force_huber_delta=force_huber_delta,
                force_cos_weight=force_cos_weight,
                deadzone_f_dft=eff_distill_dz_f,
                deadzone_s_dft_gpa=eff_distill_dz_s,
                max_force_clip_eV_A=max_force_clip_eV_A,
                max_stress_clip_gpa=max_stress_clip_gpa,
                focal_beta_f=distill_focal_beta_f,
            )

        if (self.enable_thermo_1st or self.enable_thermo_2nd or self.w_force_zero_1st > 0.0) and self._teacher_box is not None:
            self.thermo_loss_fn = V30VariationalThermoPhysicsLoss(
                teacher_box=self._teacher_box,
                tau_e=tau_e,
                m0_floor=m0_floor,
                deadzone_f=deadzone_f,
                deadzone_s_gpa=deadzone_s_gpa,
                deadzone_f_dft=deadzone_f_dft,
                deadzone_s_dft_gpa=deadzone_s_dft_gpa,
                max_force_clip_eV_A=max_force_clip_eV_A,
                max_stress_clip_gpa=max_stress_clip_gpa,
                max_2nd_order_fraction=max_2nd_frac,
                focal_beta_f=focal_beta_f,
                unmask_dft_2nd_order=unmask_dft_2nd_order,
            )

    def get_v30_weights(self, step: int, stage_override: Optional[int] = None) -> V30CurriculumWeights:
        if stage_override is not None:
            stage = int(stage_override)
        elif step < self.stage1_steps:
            stage = 1
        elif step < self.stage1_steps + self.stage2_steps:
            stage = 2
        else:
            stage = 3
        is_post_warmup = stage >= 2
        return V30CurriculumWeights(
            stage=stage,
            repa=self.w_repa if self.enable_repa else 0.0,
            basin=self.w_basin if self.enable_basin else 0.0,
            disp=self.w_disp if self.enable_disp else 0.0,
            force_distill=self.w_force_distill if self.enable_force_distill else 0.0,
            stress_distill=self.w_stress_distill if self.enable_force_distill else 0.0,
            thermo_1st=(self.w_thermo_1st if (is_post_warmup and self.enable_thermo_1st) else 0.0),
            thermo_2nd=(self.w_thermo_2nd if (is_post_warmup and self.enable_thermo_2nd) else 0.0),
            force_zero_1st=(self.w_force_zero_1st if is_post_warmup else 0.0),
            repa_layer_pair=self.repa_late_pair_cfg,
        )

    def get_curriculum_weights(
        self, step: int, stage_override: Optional[int] = None
    ) -> V30CurriculumWeights:
        return self.get_v30_weights(step=step, stage_override=stage_override)

    def forward(
        self,
        model_out: Dict[str, Any],
        batch_dict: Dict[str, Any],
        step: int = 0,
        stage_override: Optional[int] = None,
        model_out_1step: Optional[Dict[str, Any]] = None,
        skip_thermo: bool = False,
        model_out_step2: Optional[Dict[str, Any]] = None,
        f_mid: Optional[torch.Tensor] = None,
        c_mid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes auxiliary representation loss with optional 50/50 Step-1 + Step-2 EquivariantREPA."""
        use_dual_repa = (
            self.enable_step2_repa
            and self.enable_repa
            and self.repa_loss_fn is not None
            and model_out_step2 is not None
            and ("hidden" in model_out_step2)
            and f_mid is not None
            and c_mid is not None
        )
        if not use_dual_repa:
            return super().forward(
                model_out=model_out,
                batch_dict=batch_dict,
                step=step,
                stage_override=stage_override,
                model_out_1step=model_out_1step,
                skip_thermo=skip_thermo,
            )

        w = self.get_v30_weights(step=step, stage_override=stage_override)
        saved_repa = self.enable_repa
        self.enable_repa = False
        try:
            total_aux_loss, metrics = super().forward(
                model_out=model_out,
                batch_dict=batch_dict,
                step=step,
                stage_override=stage_override,
                model_out_1step=model_out_1step,
                skip_thermo=skip_thermo,
            )
        finally:
            self.enable_repa = saved_repa

        metrics["w_repa"] = w.repa
        if w.repa > 0.0 and self.repa_loss_fn is not None:
            l_repa_1, r1_stats = self.repa_loss_fn(
                hidden_dict=model_out["hidden"],
                species=batch_dict["species"],
                frac_t=batch_dict["frac_t"],
                cell_t=batch_dict["cell_t"],
                frac_1=batch_dict["frac_1"],
                cell_1=batch_dict["cell_1"],
                batch=batch_dict["batch"],
                return_stats=True,
            )
            l_repa_2, r2_stats = self.repa_loss_fn(
                hidden_dict=model_out_step2["hidden"],
                species=batch_dict["species"],
                frac_t=f_mid.detach(),
                cell_t=c_mid.detach(),
                frac_1=batch_dict["frac_1"],
                cell_1=batch_dict["cell_1"],
                batch=batch_dict["batch"],
                return_stats=True,
            )
            l_repa = 0.5 * (l_repa_1 + l_repa_2)
            total_aux_loss = total_aux_loss + w.repa * l_repa
            metrics["loss_repa"] = float(l_repa.detach().item())
            metrics["loss_repa_s1"] = float(l_repa_1.detach().item())
            metrics["loss_repa_s2"] = float(l_repa_2.detach().item())
            metrics["repa_early_loss"] = 0.5 * (r1_stats["repa_early_loss"] + r2_stats["repa_early_loss"])
            metrics["repa_late_loss"] = 0.5 * (r1_stats["repa_late_loss"] + r2_stats["repa_late_loss"])
        return total_aux_loss, metrics

    def forward_force_stress_distill(
        self,
        out_s1: Dict[str, Any],
        out_s2: Dict[str, Any],
        micro_batch: Dict[str, Any],
        f_mid: torch.Tensor,
        c_mid: torch.Tensor,
        step: int,
        stage_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Distills Teacher forces & virial stress on Step-1 (G_{micro,0}) and Step-2 (G_mid) subbatches."""
        w = self.get_v30_weights(step=step, stage_override=stage_override)
        device = micro_batch["cell_t"].device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        metrics = {"loss_force_distill": 0.0, "loss_stress_distill": 0.0, "force_cos_sim": 0.0}

        if (w.force_distill <= 0.0 and w.stress_distill <= 0.0) or self.force_distill_fn is None:
            return zero, metrics

        pf1, ps1 = _extract_pred_forces_and_stress(out_s1)
        pf2, ps2 = _extract_pred_forces_and_stress(out_s2)
        if pf1 is None and ps1 is None and pf2 is None and ps2 is None:
            return zero, metrics

        B = int(micro_batch["cell_t"].shape[0])
        max_sub = max(1, int(round(self.force_distill_fraction * B)))
        perm, _ = torch.sort(torch.randperm(B, device=device)[:max_sub])
        B_sub = int(perm.numel())
        batch = micro_batch["batch"]
        remap = torch.full((B,), -1, dtype=torch.long, device=device)
        remap[perm] = torch.arange(B_sub, dtype=torch.long, device=device)
        b_new = remap.index_select(0, batch)
        node_mask = b_new >= 0

        sp_sub = micro_batch["species"][node_mask]
        b_sub = b_new[node_mask]
        dft_sp = micro_batch.get("is_dft_spliced", None)
        stat_inv = micro_batch.get("is_static_inverse", None)
        is_dft_stat_full = torch.zeros((B,), dtype=torch.bool, device=device)
        if isinstance(dft_sp, torch.Tensor):
            is_dft_stat_full = is_dft_stat_full | dft_sp.to(device=device, dtype=torch.bool)
        if isinstance(stat_inv, torch.Tensor):
            is_dft_stat_full = is_dft_stat_full | stat_inv.to(device=device, dtype=torch.bool)
        dft_stat_sub = is_dft_stat_full.index_select(0, perm)

        lf1, ls1, m1 = self.force_distill_fn(
            species=sp_sub,
            frac_coords=micro_batch["frac_t"][node_mask],
            cell=micro_batch["cell_t"].index_select(0, perm),
            batch=b_sub,
            pred_forces=(pf1[node_mask] if pf1 is not None else None),
            pred_stress=(ps1.index_select(0, perm) if ps1 is not None else None),
            is_dft_or_static=dft_stat_sub,
        )
        lf2, ls2, m2 = self.force_distill_fn(
            species=sp_sub,
            frac_coords=f_mid[node_mask],
            cell=c_mid.index_select(0, perm),
            batch=b_sub,
            pred_forces=(pf2[node_mask] if pf2 is not None else None),
            pred_stress=(ps2.index_select(0, perm) if ps2 is not None else None),
            is_dft_or_static=dft_stat_sub,
        )
        lf = 0.5 * (lf1 + lf2)
        ls = 0.5 * (ls1 + ls2)
        total_fs = w.force_distill * lf + w.stress_distill * ls
        metrics = {
            "loss_force_distill": float(lf.detach().item()),
            "loss_stress_distill": float(ls.detach().item()),
            "force_cos_sim": round(0.5 * (m1["force_cos_sim"] + m2["force_cos_sim"]), 4),
        }
        return total_fs, metrics

    def forward_terminal_thermo_subbatch(
        self,
        micro_student: nn.Module,
        micro_batch: Dict[str, Any],
        f_mid: torch.Tensor,
        c_mid: torch.Tensor,
        step: int,
        stage_override: Optional[int] = None,
        secant_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Evaluates tight dual-deadzone 1st/2nd-order + Zero-CoM Focal Force-Work on K_micro = 2 terminal state."""
        w = self.get_v30_weights(step=step, stage_override=stage_override)
        device = c_mid.device
        B_full = int(c_mid.shape[0])
        zero = torch.zeros((), dtype=torch.float32, device=device)
        metrics: Dict[str, float] = {"thermo_1st_loss": 0.0, "thermo_2nd_loss": 0.0, "force_zero_1st_loss": 0.0}

        if (w.thermo_1st <= 0.0 and w.thermo_2nd <= 0.0 and w.force_zero_1st <= 0.0) or self.thermo_loss_fn is None:
            return zero, metrics

        is_idemp = micro_batch.get("is_idemp_sample", None)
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
        batch = micro_batch["batch"]
        remap = torch.full((B_full,), -1, dtype=torch.long, device=device)
        remap[elig_idx] = torch.arange(B_el, dtype=torch.long, device=device)
        b_new = remap.index_select(0, batch)
        node_mask = b_new >= 0

        sp_el = micro_batch["species"][node_mask]
        fm_el = f_mid[node_mask].detach()
        cm_el = c_mid.index_select(0, elig_idx).detach()
        b_el = b_new[node_mask]
        sec_el = _slice_secant_state(secant_state=secant_state, graph_idx=elig_idx, node_mask=node_mask)
        lam_one = torch.ones((B_el,), dtype=torch.float32, device=device)

        # Optional 30% topology-frozen differentiable unwrapped `f_mid_unwrap` unroll into Step 1
        if self.unroll_fmid_thermo_prob > 0.0 and B_el > 0:
            B_un = max(1, min(B_el, int(round(self.unroll_fmid_thermo_prob * float(B_el)))))
            un_local_g, _ = torch.sort(torch.randperm(B_el, device=device)[:B_un])
            un_full_g = elig_idx.index_select(0, un_local_g)

            remap_un = torch.full((B_full,), -1, dtype=torch.long, device=device)
            remap_un[un_full_g] = torch.arange(B_un, dtype=torch.long, device=device)
            b_un_full = remap_un.index_select(0, batch)
            un_full_node = b_un_full >= 0

            sp_un = micro_batch["species"][un_full_node]
            f_m0_un = micro_batch["frac_t"][un_full_node]
            c_m0_un = micro_batch["cell_t"].index_select(0, un_full_g)
            b_un = b_un_full[un_full_node]
            lam_half_un = torch.full((B_un,), 0.5, dtype=torch.float32, device=device)

            out_s1_un = _forward_micro_compat(
                micro_student=micro_student,
                species=sp_un,
                frac_coords=f_m0_un,
                cell=c_m0_un,
                batch=b_un,
                lam=lam_half_un,
                return_hidden=False,
                secant_state=None,
            )
            f_un_unwrap = out_s1_un.get("frac_next_unwrap", None)
            if f_un_unwrap is None:
                with torch.amp.autocast("cuda", enabled=False):
                    f_un_unwrap = step_fractional_coords(
                        frac_coords=f_m0_un.to(torch.float32),
                        w_cart=out_s1_un["w_cart"].to(torch.float32),
                        cell=c_m0_un.to(torch.float32),
                        lam=lam_half_un,
                        batch=b_un,
                        num_graphs=B_un,
                        wrap=False,
                    )
            c_un_live = out_s1_un["cell_next"]

            remap_el_to_un = torch.full((B_el,), -1, dtype=torch.long, device=device)
            remap_el_to_un[un_local_g] = torch.arange(B_un, dtype=torch.long, device=device)
            el_node_is_un = remap_el_to_un.index_select(0, b_el) >= 0

            # Keep `cm_el` detached so `loss_fw` (`w_force_zero_1st = 3.80`, which has zero virial counterweight)
            # never leaks unbalanced cell-strain gradients into `w_strain_1` (`err_l_2_un` + `loss_s2_eos` in
            # Pass 1 already unroll `w_strain_1` cleanly!).
            fm_el = fm_el.clone().index_put((el_node_is_un,), f_un_unwrap.to(dtype=fm_el.dtype))

        out_term = _forward_micro_compat(
            micro_student=micro_student,
            species=sp_el,
            frac_coords=fm_el,
            cell=cm_el,
            batch=b_el,
            lam=lam_one,
            return_hidden=False,
            secant_state=sec_el,
        )

        def _sub_g(key: str) -> Optional[torch.Tensor]:
            v = micro_batch.get(key, None)
            return v.index_select(0, elig_idx) if isinstance(v, torch.Tensor) else None

        with torch.amp.autocast("cuda", enabled=False):
            if isinstance(self.thermo_loss_fn, V30VariationalThermoPhysicsLoss):
                l_t1, l_t2, l_fw, t_stats = self.thermo_loss_fn.forward_v30(
                    species=sp_el,
                    frac_t=fm_el.to(torch.float32),
                    cell_t=cm_el.to(torch.float32),
                    w_cart=out_term["w_cart"].to(torch.float32),
                    w_strain=out_term["w_strain"].to(torch.float32),
                    batch=b_el,
                    e_1=_sub_g("e_1"),
                    e_t=None,
                    e_ridge=_sub_g("e_ridge"),
                    has_ridge=_sub_g("has_ridge"),
                    e_decoy=_sub_g("e_decoy"),
                    has_decoy=_sub_g("has_decoy"),
                    lam=lam_one,
                    is_dft_spliced=_sub_g("is_dft_spliced"),
                    is_static_inverse=_sub_g("is_static_inverse"),
                    enable_1st_order=(w.thermo_1st > 0.0),
                    enable_2nd_order=(w.thermo_2nd > 0.0),
                    enable_force_zero_1st=(w.force_zero_1st > 0.0),
                )
                loss_thermo = w.thermo_1st * l_t1 + w.thermo_2nd * l_t2 + w.force_zero_1st * l_fw
            else:
                l_t1, l_t2, t_stats = self.thermo_loss_fn(
                    species=sp_el,
                    frac_t=fm_el.to(torch.float32),
                    cell_t=cm_el.to(torch.float32),
                    w_cart=out_term["w_cart"].to(torch.float32),
                    w_strain=out_term["w_strain"].to(torch.float32),
                    batch=b_el,
                    e_1=_sub_g("e_1"),
                    e_t=None,
                    e_ridge=_sub_g("e_ridge"),
                    has_ridge=_sub_g("has_ridge"),
                    e_decoy=_sub_g("e_decoy"),
                    has_decoy=_sub_g("has_decoy"),
                    lam=lam_one,
                    is_dft_spliced=_sub_g("is_dft_spliced"),
                    is_static_inverse=_sub_g("is_static_inverse"),
                    enable_1st_order=(w.thermo_1st > 0.0),
                    enable_2nd_order=(w.thermo_2nd > 0.0),
                    return_stats=True,
                )
                loss_thermo = w.thermo_1st * l_t1 + w.thermo_2nd * l_t2
        metrics.update(t_stats)
        return loss_thermo, metrics
