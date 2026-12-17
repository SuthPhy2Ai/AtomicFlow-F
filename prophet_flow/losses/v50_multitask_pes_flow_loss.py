r"""AtomicFlow V5.0 Arbitrary-Frame `(E, F, sigma)` Multi-Task Loss, Orthogonal True-DFT Residual & `PCGrad` Surgery.

Implements the unanimous 4-Agent Swarm synthesis (Round-2 Hardened):
  1. **Zero-Misalignment 4-Domain Arbitrary-Frame Engine (`G1-G4` Red-Team Defenses)**:
     - Hard-bans un-updated `is_dft_spliced` stored forces/energies, dummy-zero `is_static_inverse` forces,
       unrotated `k >= 1` LMDB vectors, and linear secant `e_t` interpolations;
     - Strict Orthogonality of `dft_residual_mlp` ("青出于蓝" Corrector): Teacher-labeled domains (`D2/D3/D4`)
       supervise ONLY the smooth base surrogate (`enable_dft_corrector=False` -> `0.0` washout on `dft_residual_mlp`!),
       while True-DFT `MPtrj` frames (`D1`) supervise `dft_residual_mlp` on detached trunk features (`detach_base_for_dft=True`)!
  2. **Magnitude-Balanced $C^\infty$ `Asinh-Charbonnier` Force/Stress Loss (`0.0` Deadzone, Bounded `< 1.0` Grad)**.
  3. **3-Part Stoichiometry-Safe `FP64` Energy Loss** (with randomized `randperm` subbatching & true `e_above_hull_mp_train` gate).
  4. **Co-Frame $O(3)_a \times O(3)_b$ Invariant Cauchy-Born Trapezoidal Work `L_work` & Conservative Phonon Stiffness `L_FD_Hess`**.
  5. **DDP-Deterministic `anchored_symmetric_pcgrad_step` (`<g_final, g_flow> >= ||g_flow||^2`)**.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow.eval.zero_teacher_firewall import EV_PER_A3_TO_GPA
from prophet_flow.manifold.crystal_quotient import (
    mod_unit_interval,
    project_zero_com,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    left_polar_coframe_cell,
    right_log_metric_strain,
    symmetrize_3x3,
)
from prophet_flow.models.v50_autonomous_flagship import V50StatePurePES

VASP_KBAR_TO_TENSILE_EVA3: float = -1.0 / 1602.1766208


def convert_vasp_kbar_stress_to_tensile_eva3(stress_kbar: torch.Tensor) -> torch.Tensor:
    """Converts VASP compressive-positive `kbar` stress to Prophet tensile-positive `eV/A^3` (`G3` guard)."""
    s_sym = 0.5 * (stress_kbar.to(torch.float64) + stress_kbar.to(torch.float64).transpose(-1, -2))
    return (s_sym * VASP_KBAR_TO_TENSILE_EVA3).to(torch.float32)


def verify_safe_offline_pes_label_mask(
    batch_dict: Mapping[str, Any], num_graphs: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Enforces Red-Team Guards `G1` & `G2` (`Trap A1-A4`) on offline dataset records."""
    is_true_dft = batch_dict.get("is_true_dft_frame", None)
    if isinstance(is_true_dft, torch.Tensor):
        dft_mask = is_true_dft.to(device=device, dtype=torch.bool)
    else:
        dft_mask = torch.zeros((num_graphs,), dtype=torch.bool, device=device)

    def _bool_col(key: str) -> torch.Tensor:
        v = batch_dict.get(key, None)
        if isinstance(v, torch.Tensor):
            return v.to(device=device, dtype=torch.bool)
        return torch.zeros((num_graphs,), dtype=torch.bool, device=device)

    bad_offline = (
        _bool_col("is_dft_spliced")
        | _bool_col("is_static_inverse")
        | _bool_col("is_tunneled")
        | _bool_col("is_saddle_or_ridge")
        | _bool_col("is_fixed_point")
    )

    t_col = batch_dict.get("t", None)
    if isinstance(t_col, torch.Tensor):
        t_val = t_col.to(device=device, dtype=torch.float32)
        at_k0 = torch.abs(t_val) < 1e-6
    else:
        at_k0 = torch.zeros((num_graphs,), dtype=torch.bool, device=device)

    e_col = batch_dict.get("e_t", None)
    e_fin = (
        torch.isfinite(e_col.to(device=device, dtype=torch.float64))
        if isinstance(e_col, torch.Tensor)
        else torch.zeros((num_graphs,), dtype=torch.bool, device=device)
    )

    valid_e = dft_mask | ((~bad_offline) & at_k0 & e_fin)
    valid_fs = dft_mask | ((~bad_offline) & at_k0 & e_fin)
    return valid_e, valid_fs


def asinh_charbonnier_vec_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    f0: float = 0.025,
    rel_beta: float = 0.05,
    asinh_weight: float = 0.20,
    asinh_scale: float = 0.25,
) -> torch.Tensor:
    r"""$C^\infty$ zero-deadzone magnitude-balanced force loss across `0.001` to `50 eV/A` (`grad < 1.0`!)."""
    if pred.numel() == 0:
        return pred.sum() * 0.0
    p32 = pred.to(torch.float32)
    t32 = target.to(torch.float32)
    diff_sq = torch.sum((p32 - t32) ** 2, dim=-1)
    tgt_sq = torch.sum(t32 * t32, dim=-1)
    s_i = torch.sqrt(float(f0) ** 2 + (float(rel_beta) ** 2) * tgt_sq)
    charb = s_i * (torch.sqrt(1.0 + diff_sq / (s_i * s_i + 1e-12)) - 1.0)

    if asinh_weight > 0.0:
        a_sc = max(float(asinh_scale), 1e-3)
        asinh_term = torch.mean((torch.asinh(p32 / a_sc) - torch.asinh(t32 / a_sc)) ** 2, dim=-1)
        return (charb + float(asinh_weight) * asinh_term).mean()
    return charb.mean()


def asinh_charbonnier_stress_loss(
    pred_eva3: torch.Tensor,
    target_eva3: torch.Tensor,
    s0_gpa: float = 0.25,
    rel_beta: float = 0.05,
) -> torch.Tensor:
    r"""$C^\infty$ zero-deadzone symmetric stress loss in `GPa` across equilibrium & shocked cells."""
    if pred_eva3.numel() == 0:
        return pred_eva3.sum() * 0.0
    B = int(pred_eva3.shape[0])
    p_gpa = 0.5 * (pred_eva3.to(torch.float32) + pred_eva3.to(torch.float32).transpose(-1, -2)) * EV_PER_A3_TO_GPA
    t_gpa = 0.5 * (target_eva3.to(torch.float32) + target_eva3.to(torch.float32).transpose(-1, -2)) * EV_PER_A3_TO_GPA
    diff_sq = torch.sum((p_gpa - t_gpa).reshape(B, 9) ** 2, dim=-1) / 3.0
    tgt_sq = torch.sum(t_gpa.reshape(B, 9) ** 2, dim=-1) / 3.0
    s_b = torch.sqrt(float(s0_gpa) ** 2 + (float(rel_beta) ** 2) * tgt_sq)
    return (s_b * (torch.sqrt(1.0 + diff_sq / (s_b * s_b + 1e-12)) - 1.0)).mean()


def stoichiometry_safe_energy_loss(
    pred_e_pa_64: torch.Tensor,
    target_e_pa_64: torch.Tensor,
    composition_id: Optional[torch.Tensor] = None,
    e_hull_ref: Optional[torch.Tensor] = None,
    is_true_dft: Optional[torch.Tensor] = None,
    is_near_equilibrium: Optional[torch.Tensor] = None,
    huber_beta: float = 0.008,
    pair_diff_weight: float = 1.50,
    hull_focal_gamma: float = 2.50,
    hull_sigma_eV: float = 0.025,
    overbind_penalty_weight: float = 0.30,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """3-Part `FP64` Stoichiometry-Safe Energy Loss (`Trap 1` & `P1-1` Defenses)."""
    if pred_e_pa_64.numel() == 0:
        return pred_e_pa_64.sum() * 0.0, {"e_mae_meV": 0.0, "e_bias_meV": 0.0, "e_pair_mae_meV": 0.0}

    with torch.amp.autocast("cuda", enabled=False):
        p64 = pred_e_pa_64.to(torch.float64)
        t64 = target_e_pa_64.to(torch.float64)
        valid = torch.isfinite(t64)
        if not bool(valid.any()):
            return p64.sum() * 0.0, {"e_mae_meV": 0.0, "e_bias_meV": 0.0, "e_pair_mae_meV": 0.0}

        pv = p64[valid]
        tv = t64[valid]
        err = pv - tv

        w = torch.ones_like(pv)
        overbind_pen = torch.zeros_like(pv)
        if e_hull_ref is not None:
            eh = e_hull_ref.to(device=p64.device, dtype=torch.float64)[valid]
            fin_h = torch.isfinite(eh)
            if bool(fin_h.any()):
                w_focal = 1.0 + float(hull_focal_gamma) * torch.exp(
                    -torch.abs(eh.clamp(-1.0, 1.0)) / float(hull_sigma_eV)
                )
                w = torch.where(fin_h, w_focal, w)
                # Gate anti-overbinding strictly to near-equilibrium True-DFT polymorphs with true 0.001 < E_hull <= 0.030!
                near_meta = fin_h & (eh > 0.001) & (eh <= 0.030)
                if is_true_dft is not None:
                    near_meta = near_meta & is_true_dft.to(device=p64.device, dtype=torch.bool)[valid]
                if is_near_equilibrium is not None:
                    near_meta = near_meta & is_near_equilibrium.to(device=p64.device, dtype=torch.bool)[valid]
                overbind_pen = torch.where(
                    near_meta,
                    float(overbind_penalty_weight) * F.relu(tv - pv).square(),
                    overbind_pen,
                )

        per_cryst = w * (F.smooth_l1_loss(pv, tv, reduction="none", beta=float(huber_beta)) + overbind_pen)
        loss_abs = per_cryst.mean()

        loss_pair = torch.zeros((), dtype=torch.float64, device=p64.device)
        pair_mae_mev = 0.0
        if composition_id is not None and pv.numel() >= 2:
            cid = composition_id.to(device=p64.device)[valid]
            same_comp = torch.triu(cid.unsqueeze(1) == cid.unsqueeze(0), diagonal=1)
            if bool(same_comp.any()):
                idx_a, idx_b = torch.where(same_comp)
                dp_pred = pv.index_select(0, idx_a) - pv.index_select(0, idx_b)
                dp_true = tv.index_select(0, idx_a) - tv.index_select(0, idx_b)
                loss_pair = F.smooth_l1_loss(dp_pred, dp_true, beta=0.005)
                pair_mae_mev = float(torch.mean(torch.abs(dp_pred - dp_true)).detach().item() * 1000.0)

        total_e = (loss_abs + float(pair_diff_weight) * loss_pair).to(torch.float32)
        metrics = {
            "e_mae_meV": float(torch.mean(torch.abs(err)).detach().item() * 1000.0),
            "e_bias_meV": float(torch.mean(err).detach().item() * 1000.0),
            "e_pair_mae_meV": pair_mae_mev,
        }
        return total_e, metrics


def cauchy_born_trapezoidal_work_loss(
    e_pa_a_64: torch.Tensor,
    e_pa_b_64: torch.Tensor,
    f_a: torch.Tensor,
    f_b: torch.Tensor,
    sigma_a_eva3: torch.Tensor,
    sigma_b_eva3: torch.Tensor,
    frac_a: torch.Tensor,
    frac_b: torch.Tensor,
    cell_a: torch.Tensor,
    cell_b: torch.Tensor,
    batch: torch.Tensor,
    max_rms_disp_A: float = 0.12,
    max_strain_frob: float = 0.04,
    huber_beta: float = 0.004,
) -> torch.Tensor:
    """Co-Frame $O(3)_a \\times O(3)_b$ Invariant Cauchy-Born Trapezoidal Work Consistency `L_work`."""
    B = int(cell_a.shape[0])
    if B == 0 or frac_a.numel() == 0:
        return e_pa_a_64.sum().to(torch.float32) * 0.0

    with torch.amp.autocast("cuda", enabled=False):
        fa64 = frac_a.detach().to(torch.float64)
        fb64 = frac_b.detach().to(torch.float64)
        ca64 = cell_a.detach().to(torch.float64)
        cb64 = cell_b.detach().to(torch.float64)

        # Align cell_b into cell_a's Left-Polar co-frame so arbitrary rigid rotations Q_eff cancel identically!
        cb_aligned, q_eff = left_polar_coframe_cell(ca64, cb64, return_rotation=True)
        df_zero = zero_com_torus_logmap(fa64, fb64, batch=batch, num_graphs=B)
        sigma_ab = symmetrize_3x3(right_log_metric_strain(ca64, cb_aligned))

        dr_a = torch.bmm(df_zero.unsqueeze(-2), ca64.index_select(0, batch)).squeeze(-2)
        dr_b_co = torch.bmm(df_zero.unsqueeze(-2), cb_aligned.index_select(0, batch)).squeeze(-2)
        q_node = q_eff.index_select(0, batch)
        fb_co = torch.bmm(f_b.to(torch.float64).unsqueeze(-2), q_node).squeeze(-2)

        counts = torch.bincount(batch.long(), minlength=B).clamp_min(1).to(torch.float64)
        disp_sq_b = torch.zeros((B,), dtype=torch.float64, device=cell_a.device)
        disp_sq_b.index_add_(0, batch.long(), torch.sum(dr_a * dr_a, dim=-1))
        rms_disp = torch.sqrt(disp_sq_b / counts)
        strain_frob = torch.sqrt(torch.sum(sigma_ab.reshape(B, 9) ** 2, dim=-1))

        small_step = (rms_disp < float(max_rms_disp_A)) & (strain_frob < float(max_strain_frob))
        if not bool(small_step.any()):
            return e_pa_a_64.sum().to(torch.float32) * 0.0

        work_atom = -0.5 * (
            torch.sum(f_a.to(torch.float64) * dr_a, dim=-1) + torch.sum(fb_co * dr_b_co, dim=-1)
        )
        work_int_b = torch.zeros((B,), dtype=torch.float64, device=cell_a.device)
        work_int_b.index_add_(0, batch.long(), work_atom)

        vol_a = torch.abs(torch.linalg.det(ca64)).clamp_min(1e-6)
        vol_b = torch.abs(torch.linalg.det(cb64)).clamp_min(1e-6)
        sa64 = symmetrize_3x3(sigma_a_eva3.to(torch.float64))
        sb_raw = symmetrize_3x3(sigma_b_eva3.to(torch.float64))
        sb64 = symmetrize_3x3(torch.bmm(torch.bmm(q_eff.transpose(-1, -2), sb_raw), q_eff))
        work_cell_b = 0.5 * (
            vol_a * torch.sum(sa64.reshape(B, 9) * sigma_ab.reshape(B, 9), dim=-1)
            + vol_b * torch.sum(sb64.reshape(B, 9) * sigma_ab.reshape(B, 9), dim=-1)
        )

        delta_w_pa = (work_int_b + work_cell_b) / counts
        delta_e_pa = e_pa_b_64.to(torch.float64) - e_pa_a_64.to(torch.float64)
        return F.smooth_l1_loss(delta_e_pa[small_step], delta_w_pa[small_step], beta=float(huber_beta)).to(torch.float32)


@torch.no_grad()
def build_paired_phonon_and_voigt_twins(
    species: torch.Tensor,
    frac_0: torch.Tensor,
    cell_0: torch.Tensor,
    batch: torch.Tensor,
    rattle_amp_range: Tuple[float, float] = (0.008, 0.030),
    voigt_strain_range: Tuple[float, float] = (0.002, 0.008),
    voigt_prob: float = 0.30,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Generates Domain `D4` paired Phonon (`0.01-0.03 A`) & Voigt (`0.2-0.8%`) twins around near-equilibrium states."""
    B = int(cell_0.shape[0])
    N = int(species.shape[0])
    device = frac_0.device
    if B == 0 or N == 0:
        return {
            "frac_delta": frac_0.clone(),
            "cell_delta": cell_0.clone(),
            "du_rms_b": torch.zeros((B,), dtype=torch.float32, device=device),
            "deps_frob_b": torch.zeros((B,), dtype=torch.float32, device=device),
        }

    is_voigt = torch.rand((B,), device=device, generator=generator) < float(voigt_prob)
    r_lo, r_hi = float(rattle_amp_range[0]), float(rattle_amp_range[1])
    s_lo, s_hi = float(voigt_strain_range[0]), float(voigt_strain_range[1])

    amp_b = r_lo + (r_hi - r_lo) * torch.rand((B,), device=device, generator=generator)
    amp_b = torch.where(is_voigt, 0.25 * amp_b, amp_b)
    noise = torch.randn((N, 3), dtype=torch.float64, device=device, generator=generator)
    noise_z = project_zero_com(noise, batch=batch, num_graphs=B)
    counts = torch.bincount(batch.long(), minlength=B).clamp_min(1).to(torch.float64)
    sq_b = torch.zeros((B,), dtype=torch.float64, device=device)
    sq_b.index_add_(0, batch.long(), torch.sum(noise_z * noise_z, dim=-1))
    rms_cur = torch.sqrt(sq_b / counts + 1e-18)
    du_cart = noise_z * (amp_b.to(torch.float64) / rms_cur).index_select(0, batch).unsqueeze(-1)

    c64 = cell_0.to(torch.float64)
    inv_c = torch.linalg.inv(c64)
    df = torch.bmm(du_cart.unsqueeze(-2), inv_c.index_select(0, batch)).squeeze(-2)
    frac_delta = mod_unit_interval(frac_0.to(torch.float64) + df).to(frac_0.dtype)

    m_raw = torch.randn((B, 3, 3), dtype=torch.float64, device=device, generator=generator)
    m_sym = 0.5 * (m_raw + m_raw.transpose(-1, -2))
    m_frob = torch.sqrt(torch.sum(m_sym.reshape(B, 9) ** 2, dim=-1) + 1e-18)
    s_amp = s_lo + (s_hi - s_lo) * torch.rand((B,), device=device, generator=generator)
    s_amp = torch.where(is_voigt, s_amp, torch.zeros_like(s_amp))
    deps = m_sym * (s_amp.to(torch.float64) / m_frob).view(B, 1, 1)
    cell_delta = exp_strain_step(cell=c64, w_strain=deps, lam=1.0).to(cell_0.dtype)

    du_sq = torch.zeros((B,), dtype=torch.float64, device=device)
    du_sq.index_add_(0, batch.long(), torch.sum(du_cart * du_cart, dim=-1))
    du_rms_b = torch.sqrt(du_sq / counts).to(torch.float32)
    deps_frob_b = torch.sqrt(torch.sum(deps.reshape(B, 9) ** 2, dim=-1)).to(torch.float32)

    return {
        "frac_delta": frac_delta,
        "cell_delta": cell_delta,
        "du_rms_b": du_rms_b,
        "deps_frob_b": deps_frob_b,
    }


def paired_finite_difference_hessian_loss(
    f_pred_0: torch.Tensor,
    f_pred_d: torch.Tensor,
    f_ref_0: torch.Tensor,
    f_ref_d: torch.Tensor,
    s_pred_0_eva3: torch.Tensor,
    s_pred_d_eva3: torch.Tensor,
    s_ref_0_eva3: torch.Tensor,
    s_ref_d_eva3: torch.Tensor,
    du_rms_b: torch.Tensor,
    deps_frob_b: torch.Tensor,
    batch: torch.Tensor,
    elastic_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Domain `D4` Paired Finite-Difference Stiffness / Phonon Curvature Loss `L_FD_Hess`."""
    B = int(s_pred_0_eva3.shape[0])
    if B == 0 or f_pred_0.numel() == 0:
        return f_pred_0.sum() * 0.0, {"k_phonon_srme_proxy": 0.0}

    denom_u = (du_rms_b.to(torch.float32).index_select(0, batch) + 0.005).unsqueeze(-1)
    df_pred = (f_pred_d.to(torch.float32) - f_pred_0.to(torch.float32)) / denom_u
    df_ref = (f_ref_d.to(torch.float32) - f_ref_0.to(torch.float32)) / denom_u
    loss_h = F.smooth_l1_loss(df_pred, df_ref, beta=0.25)

    voigt_active = deps_frob_b > 1e-4
    if bool(voigt_active.any()):
        denom_e = (deps_frob_b[voigt_active].to(torch.float32) + 0.002).view(-1, 1, 1)
        ds_pred = (
            (s_pred_d_eva3[voigt_active].to(torch.float32) - s_pred_0_eva3[voigt_active].to(torch.float32))
            * EV_PER_A3_TO_GPA
            / denom_e
        )
        ds_ref = (
            (s_ref_d_eva3[voigt_active].to(torch.float32) - s_ref_0_eva3[voigt_active].to(torch.float32))
            * EV_PER_A3_TO_GPA
            / denom_e
        )
        loss_c = F.smooth_l1_loss(ds_pred, ds_ref, beta=2.0)
    else:
        loss_c = loss_h * 0.0

    with torch.no_grad():
        df_p_raw = f_pred_d.to(torch.float32) - f_pred_0.to(torch.float32)
        df_r_raw = f_ref_d.to(torch.float32) - f_ref_0.to(torch.float32)
        num = torch.linalg.norm(df_p_raw - df_r_raw, dim=-1)
        den = 0.5 * (torch.linalg.norm(df_p_raw, dim=-1) + torch.linalg.norm(df_r_raw, dim=-1)) + 0.005
        srme_proxy = float(torch.mean(num / den).item())

    return loss_h + float(elastic_weight) * loss_c, {"k_phonon_srme_proxy": srme_proxy}


def evaluate_pes_multitask_frame_loss(
    pes_model: V50StatePurePES,
    species: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    e_target_pa_64: torch.Tensor,
    f_target: torch.Tensor,
    s_target_eva3: torch.Tensor,
    composition_id: Optional[torch.Tensor] = None,
    e_hull_ref: Optional[torch.Tensor] = None,
    is_true_dft: Optional[torch.Tensor] = None,
    is_near_equilibrium: Optional[torch.Tensor] = None,
    cons_subbatch_fraction: float = 0.35,
    w_energy: float = 1.0,
    w_force_dir: float = 1.0,
    w_stress_dir: float = 0.35,
    w_force_cons: float = 1.25,
    w_stress_cons: float = 0.40,
    w_cons_dir_align: float = 0.25,
    enable_dft_corrector: bool = False,
    detach_base_for_dft: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Computes split Energy (`loss_e`) and Force/Stress/Conservative (`loss_fs`) objectives on an arbitrary-frame batch.

    By default `enable_dft_corrector=False` on Teacher-supervised batches (`0.0` gradient to `dft_residual_mlp`!).
    On True-DFT `MPtrj` batches (`is_true_dft=True`), pass `enable_dft_corrector=True, detach_base_for_dft=True`
    to train `dft_residual_mlp` strictly orthogonally on the true VASP-Prophet energy residual!
    """
    B = int(cell.shape[0])
    device = cell.device
    out_dir = pes_model.forward_energy_and_direct(
        species=species,
        frac_coords=frac_coords,
        cell=cell,
        batch=batch,
        enable_dft_corrector=enable_dft_corrector,
        detach_base_for_dft=detach_base_for_dft,
    )

    loss_e, e_metrics = stoichiometry_safe_energy_loss(
        pred_e_pa_64=out_dir["energy_per_atom"],
        target_e_pa_64=e_target_pa_64,
        composition_id=composition_id,
        e_hull_ref=e_hull_ref,
        is_true_dft=is_true_dft,
        is_near_equilibrium=is_near_equilibrium,
    )

    if detach_base_for_dft:
        # Pure True-DFT residual corrector update: trunk & direct/conservative forces stay untouched!
        zero_fs = loss_e * 0.0
        return {
            "loss_e": float(w_energy) * loss_e,
            "loss_fs": zero_fs,
            "loss_total": float(w_energy) * loss_e,
            "out_dir": out_dir,
            "metrics": {**e_metrics, "f_dir_mae_meV_A": 0.0, "f_cons_mae_meV_A": 0.0, "f_dir_cos": 1.0, "loss_e": float(loss_e.detach().item()), "loss_fs": 0.0},
        }

    loss_f_dir = asinh_charbonnier_vec_loss(out_dir["pred_forces_dir"], f_target)
    loss_s_dir = asinh_charbonnier_stress_loss(out_dir["pred_stress_dir"], s_target_eva3)

    loss_f_cons = loss_f_dir * 0.0
    loss_s_cons = loss_f_dir * 0.0
    loss_align = loss_f_dir * 0.0
    f_cons_mae_mev = 0.0

    if B > 0 and float(cons_subbatch_fraction) > 0.0:
        b_sub = max(1, int(round(float(cons_subbatch_fraction) * B)))
        perm, _ = torch.sort(torch.randperm(B, device=device, generator=generator)[:b_sub])
        remap = torch.full((B,), -1, dtype=torch.long, device=device)
        remap[perm] = torch.arange(b_sub, dtype=torch.long, device=device)
        b_new = remap.index_select(0, batch)
        n_mask = b_new >= 0

        if bool(n_mask.any()):
            out_cons = pes_model.forward_conservative(
                species=species[n_mask],
                frac_coords=frac_coords[n_mask],
                cell=cell.index_select(0, perm),
                batch=b_new[n_mask],
                enable_dft_corrector=enable_dft_corrector,
                create_graph=True,
            )
            f_tgt_sub = f_target[n_mask]
            s_tgt_sub = s_target_eva3.index_select(0, perm)
            loss_f_cons = asinh_charbonnier_vec_loss(out_cons["forces_cons"], f_tgt_sub)
            loss_s_cons = asinh_charbonnier_stress_loss(out_cons["stress_cons"], s_tgt_sub)
            loss_align = (
                F.smooth_l1_loss(
                    out_dir["pred_forces_dir"][n_mask].to(torch.float32),
                    out_cons["forces_cons"].detach().to(torch.float32),
                    beta=0.01,
                )
                + 0.20
                * asinh_charbonnier_stress_loss(
                    out_dir["pred_stress_dir"].index_select(0, perm),
                    out_cons["stress_cons"].detach(),
                )
            )
            f_cons_mae_mev = float(
                torch.mean(torch.linalg.norm(out_cons["forces_cons"].detach() - f_tgt_sub, dim=-1)).item() * 1000.0
            )

    total_e = float(w_energy) * loss_e
    total_fs = (
        float(w_force_dir) * loss_f_dir
        + float(w_stress_dir) * loss_s_dir
        + float(w_force_cons) * loss_f_cons
        + float(w_stress_cons) * loss_s_cons
        + float(w_cons_dir_align) * loss_align
    )

    with torch.no_grad():
        f_dir_mae_mev = (
            float(torch.mean(torch.linalg.norm(out_dir["pred_forces_dir"].detach() - f_target, dim=-1)).item() * 1000.0)
            if f_target.numel() > 0
            else 0.0
        )
        active_f = torch.linalg.norm(f_target, dim=-1) > 0.02
        f_cos = (
            float(
                F.cosine_similarity(
                    out_dir["pred_forces_dir"].detach()[active_f].float(),
                    f_target[active_f].float(),
                    dim=-1,
                )
                .mean()
                .item()
            )
            if bool(active_f.any())
            else 1.0
        )

    metrics = {
        **e_metrics,
        "f_dir_mae_meV_A": f_dir_mae_mev,
        "f_cons_mae_meV_A": f_cons_mae_mev,
        "f_dir_cos": f_cos,
        "loss_e": float(total_e.detach().item()),
        "loss_fs": float(total_fs.detach().item()),
    }
    return {
        "loss_e": total_e,
        "loss_fs": total_fs,
        "loss_total": total_e + total_fs,
        "out_dir": out_dir,
        "metrics": metrics,
    }


@torch.no_grad()
def anchored_symmetric_pcgrad_step(
    g1_flow: torch.Tensor,
    g2_ene: torch.Tensor,
    g3_fstr: torch.Tensor,
    ema_norms: torch.Tensor,
    w_ene: float = 0.35,
    w_fstr: float = 0.50,
    ema_beta: float = 0.99,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """DDP-deterministic Anchored-Symmetric PCGrad guaranteeing `<g_final, g1_flow> >= ||g1_flow||^2`!"""
    g1 = g1_flow.to(torch.float64)
    g2 = g2_ene.to(torch.float64)
    g3 = g3_fstr.to(torch.float64)

    dot23 = torch.dot(g2, g3)
    n2_sq = torch.dot(g2, g2)
    n3_sq = torch.dot(g3, g3)
    if float(dot23.item()) < 0.0:
        g2_p = g2 - (dot23 / (n3_sq + eps)) * g3
        g3_p = g3 - (dot23 / (n2_sq + eps)) * g2
    else:
        g2_p, g3_p = g2, g3

    cur_norms = torch.stack([g1.norm(), g2_p.norm(), g3_p.norm()]).to(ema_norms.dtype)
    ema_norms.mul_(float(ema_beta)).add_(cur_norms, alpha=1.0 - float(ema_beta))

    n1_sq = torch.dot(g1, g1)
    if float(n1_sq.item()) > eps:
        ref_norm = float(ema_norms[0].clamp_min(1e-6).item())
        s2 = min(max(ref_norm / (float(ema_norms[1].item()) + 1e-8), 0.05), 5.0)
        s3 = min(max(ref_norm / (float(ema_norms[2].item()) + 1e-8), 0.05), 5.0)
    else:
        s2, s3 = 1.0, 1.0

    g_pes = (float(w_ene) * s2) * g2_p + (float(w_fstr) * s3) * g3_p

    dot_pes_flow = torch.dot(g_pes, g1)
    cos_pes_flow_raw = float(dot_pes_flow.item() / (float(g_pes.norm().item()) * float(torch.sqrt(n1_sq).item()) + eps))
    if float(n1_sq.item()) > eps and float(dot_pes_flow.item()) < 0.0:
        g_pes = g_pes - (dot_pes_flow / (n1_sq + eps)) * g1

    g_final = (g1 + g_pes).to(g1_flow.dtype)
    cos_ef = float(dot23.item() / (float(torch.sqrt(n2_sq * n3_sq).item()) + eps))
    return g_final, {
        "pcgrad_cos_e_f": cos_ef,
        "pcgrad_cos_pes_flow_raw": cos_pes_flow_raw,
        "pcgrad_scale_e": float(s2),
        "pcgrad_scale_f": float(s3),
    }


def flatten_param_grads(params: Sequence[nn.Parameter], grads: Sequence[Optional[torch.Tensor]]) -> torch.Tensor:
    pieces: List[torch.Tensor] = []
    for p, g in zip(params, grads):
        if g is None:
            pieces.append(torch.zeros((p.numel(),), dtype=torch.float32, device=p.device))
        else:
            pieces.append(g.detach().to(torch.float32).reshape(-1))
    if not pieces:
        return torch.zeros((0,), dtype=torch.float32)
    return torch.cat(pieces, dim=0).contiguous()


@torch.no_grad()
def assign_flattened_grads_(params: Sequence[nn.Parameter], flat_grad: torch.Tensor) -> None:
    off = 0
    for p in params:
        n = int(p.numel())
        if n == 0:
            continue
        sl = flat_grad.narrow(0, off, n).view_as(p).to(dtype=p.dtype).contiguous()
        if p.grad is None:
            p.grad = sl.clone()
        else:
            p.grad.copy_(sl)
        off += n


def sync_flat_grad_matrix_ddp(grad_mat: torch.Tensor, world_size: int) -> torch.Tensor:
    """Single fused `all_reduce` on `[K, D_shared]` BEFORE `PCGrad` so all DDP ranks stay bit-identical!"""
    out = grad_mat.contiguous()
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        out.mul_(1.0 / float(world_size))
    return out
