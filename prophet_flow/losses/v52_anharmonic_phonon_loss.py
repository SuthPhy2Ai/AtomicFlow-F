r"""Anharmonic `FC2 + FC3` Symmetric 3-Point (`0, +δ, -δ`) Phonon Curvature Distillation Losses for `AtomicFlow V5.2`.

Targets soft-optical-mode polar halides / hydrides / chalcogenides (e.g. `CuH`, `AgBr`, `AgCl`, `CuCl`, `BaO`, `PbS`, `NaF`)
strictly inside zero-leakage training corpora (`0%` Val, `0%` WBM, `0%` PhononDB-103):
  1. `build_symmetric_anharmonic_triplets`:
     - Constructs exact antipodal zero-CoM Cartesian displacements `±du_cart` (`δ ∈ [0.015, 0.045] Å`) in `FP64` so:
       - `frac_plus  = mod_unit_interval(frac_0 + df)`
       - `frac_minus = mod_unit_interval(frac_0 - df)`
     - Pure phonon modes (`~is_voigt`) keep `cell_0` identically fixed across `(0, +δ, -δ)` so odd-order `FC2` and even-order `FC3`
       separate cleanly without cell-strain cross-contamination; `voigt_prob` crystals apply exact symmetric log-metric strains
       `exp_strain(+deps)` and `exp_strain(-deps)` (`det(C_+) * det(C_-) == det(C_0)^2`).
  2. `symmetric_fc2_fc3_anharmonic_loss`:
     - Exact `O(δ^2)`-accurate symmetric harmonic difference (`FC2`):
       `D2 = 0.5 * (F(+δ) - F(-δ)) / δ_rms` (cancels even-order anharmonic bias identically!).
     - Exact `O(δ^2)`-accurate 3rd-order anharmonic curvature (`FC3 ∝ d³E/du³`, governing 3-phonon lifetimes `τ^{-1} ∝ |V3|^2`):
       `D3 = (F(+δ) + F(-δ) - 2 F(0)) / δ_rms²` (identically `0.0` on any harmonic potential, isolating pure `FC3`!).
     - Soft polar-ionic graph upweighting (`polar_loss_weight = 1.5x`) computed strictly from `arch_metadata["atomic_numbers"]`.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from prophet_flow.losses.v50_multitask_pes_flow_loss import (
    asinh_charbonnier_stress_loss,
    asinh_charbonnier_vec_loss,
)
from prophet_flow.manifold.crystal_quotient import mod_unit_interval, project_zero_com
from prophet_flow.manifold.log_metric_strain import exp_strain_step

# Soft-optical-mode / strongly anharmonic polar anions & polarizable cations (atomic numbers Z)
POLAR_HYDRIDE_HALIDE_Z: Set[int] = {1, 9, 17, 35, 53}  # H, F, Cl, Br, I
POLAR_CHALCOGEN_Z: Set[int] = {8, 16, 34, 52}  # O, S, Se, Te
POLAR_SOFT_CATION_Z: Set[int] = {
    3, 11, 19, 37, 55,  # Li, Na, K, Rb, Cs
    12, 20, 38, 56,     # Mg, Ca, Sr, Ba
    29, 47, 79,         # Cu, Ag, Au
    30, 48, 80,         # Zn, Cd, Hg
    50, 81, 82, 83,     # Sn, Tl, Pb, Bi
}


def build_polar_species_index_sets(atomic_numbers: Sequence[int]) -> Tuple[Set[int], Set[int], Set[int]]:
    """Maps atomic numbers `Z` in `arch_metadata['atomic_numbers']` to `0..88` species indices."""
    hh_idx = {i for i, z in enumerate(atomic_numbers) if int(z) in POLAR_HYDRIDE_HALIDE_Z}
    ch_idx = {i for i, z in enumerate(atomic_numbers) if int(z) in POLAR_CHALCOGEN_Z}
    cat_idx = {i for i, z in enumerate(atomic_numbers) if int(z) in POLAR_SOFT_CATION_Z}
    return hh_idx, ch_idx, cat_idx


def is_polar_anharmonic_species_list(
    species_indices: Sequence[int],
    hh_idx: Set[int],
    ch_idx: Set[int],
    cat_idx: Set[int],
) -> bool:
    """Returns True if crystal contains a hydride/halide OR a soft-cation chalcogenide/oxide."""
    s_set = {int(x) for x in species_indices}
    if s_set & hh_idx:
        return True
    return bool((s_set & ch_idx) and (s_set & cat_idx))


@torch.no_grad()
def compute_polar_anharmonic_graph_mask(
    species: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    hh_idx: Set[int],
    ch_idx: Set[int],
    cat_idx: Set[int],
) -> torch.Tensor:
    """Returns `(B,)` bool tensor identifying polar halide / hydride / soft-cation chalcogenide graphs."""
    device = species.device
    if num_graphs <= 0 or species.numel() == 0:
        return torch.zeros((max(0, num_graphs),), dtype=torch.bool, device=device)

    max_sp = max(int(species.max().item()) + 1, max(hh_idx | ch_idx | cat_idx, default=0) + 1)
    lu_hh = torch.zeros((max_sp,), dtype=torch.float32, device=device)
    lu_ch = torch.zeros((max_sp,), dtype=torch.float32, device=device)
    lu_cat = torch.zeros((max_sp,), dtype=torch.float32, device=device)
    for i in hh_idx:
        if 0 <= i < max_sp:
            lu_hh[i] = 1.0
    for i in ch_idx:
        if 0 <= i < max_sp:
            lu_ch[i] = 1.0
    for i in cat_idx:
        if 0 <= i < max_sp:
            lu_cat[i] = 1.0

    sp_l = species.long().clamp(0, max_sp - 1)
    bt_l = batch.long()
    g_hh = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
    g_ch = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
    g_cat = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
    g_hh.scatter_reduce_(0, bt_l, lu_hh.index_select(0, sp_l), reduce="amax", include_self=True)
    g_ch.scatter_reduce_(0, bt_l, lu_ch.index_select(0, sp_l), reduce="amax", include_self=True)
    g_cat.scatter_reduce_(0, bt_l, lu_cat.index_select(0, sp_l), reduce="amax", include_self=True)
    return (g_hh > 0.5) | ((g_ch > 0.5) & (g_cat > 0.5))


@torch.no_grad()
def build_symmetric_anharmonic_triplets(
    species: torch.Tensor,
    frac_0: torch.Tensor,
    cell_0: torch.Tensor,
    batch: torch.Tensor,
    rattle_amp_range: Tuple[float, float] = (0.015, 0.045),
    voigt_strain_range: Tuple[float, float] = (0.002, 0.008),
    voigt_prob: float = 0.25,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Generates exact antipodal `(0, +δ, -δ)` triplets for clean `FC2` + `FC3` anharmonic phonon supervision."""
    B = int(cell_0.shape[0])
    N = int(species.shape[0])
    device = frac_0.device
    if B == 0 or N == 0:
        z_b = torch.zeros((B,), dtype=torch.float32, device=device)
        return {
            "frac_plus": frac_0.clone(),
            "cell_plus": cell_0.clone(),
            "frac_minus": frac_0.clone(),
            "cell_minus": cell_0.clone(),
            "du_rms_b": z_b,
            "deps_frob_b": z_b.clone(),
            "is_voigt_b": torch.zeros((B,), dtype=torch.bool, device=device),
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

    # Guard 1-atom primitive cells where zero-CoM projection makes noise_z identically zero
    has_disp = rms_cur > 1e-8
    scale_n = torch.where(has_disp, amp_b.to(torch.float64) / rms_cur, torch.zeros_like(rms_cur))
    du_cart = noise_z * scale_n.index_select(0, batch).unsqueeze(-1)

    c64 = cell_0.to(torch.float64)
    inv_c = torch.linalg.inv(c64)
    df = torch.bmm(du_cart.unsqueeze(-2), inv_c.index_select(0, batch)).squeeze(-2)
    f0_64 = frac_0.to(torch.float64)
    frac_plus = mod_unit_interval(f0_64 + df).to(frac_0.dtype)
    frac_minus = mod_unit_interval(f0_64 - df).to(frac_0.dtype)

    m_raw = torch.randn((B, 3, 3), dtype=torch.float64, device=device, generator=generator)
    m_sym = 0.5 * (m_raw + m_raw.transpose(-1, -2))
    m_frob = torch.sqrt(torch.sum(m_sym.reshape(B, 9) ** 2, dim=-1) + 1e-18)
    s_amp = s_lo + (s_hi - s_lo) * torch.rand((B,), device=device, generator=generator)
    s_amp = torch.where(is_voigt, s_amp, torch.zeros_like(s_amp))
    deps = m_sym * (s_amp.to(torch.float64) / m_frob).view(B, 1, 1)

    cell_plus = exp_strain_step(cell=c64, w_strain=deps, lam=1.0).to(cell_0.dtype)
    cell_minus = exp_strain_step(cell=c64, w_strain=-deps, lam=1.0).to(cell_0.dtype)

    du_sq = torch.zeros((B,), dtype=torch.float64, device=device)
    du_sq.index_add_(0, batch.long(), torch.sum(du_cart * du_cart, dim=-1))
    du_rms_b = torch.sqrt(du_sq / counts).to(torch.float32)
    deps_frob_b = torch.sqrt(torch.sum(deps.reshape(B, 9) ** 2, dim=-1)).to(torch.float32)

    return {
        "frac_plus": frac_plus,
        "cell_plus": cell_plus,
        "frac_minus": frac_minus,
        "cell_minus": cell_minus,
        "du_rms_b": du_rms_b,
        "deps_frob_b": deps_frob_b,
        "is_voigt_b": is_voigt,
    }


def _weighted_asinh_charbonnier_vec(
    pred: torch.Tensor,
    target: torch.Tensor,
    node_weight: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    diff = pred.float() - target.float()
    norm = torch.sqrt(torch.sum(diff * diff, dim=-1) + eps * eps)
    per_node = float(scale) * torch.asinh(norm / float(scale))
    w = node_weight.float()
    return torch.sum(per_node * w) / torch.clamp(torch.sum(w), min=1e-6)


def symmetric_fc2_fc3_anharmonic_loss(
    f_pred_0: torch.Tensor,
    f_pred_p: torch.Tensor,
    f_pred_m: torch.Tensor,
    f_ref_0: torch.Tensor,
    f_ref_p: torch.Tensor,
    f_ref_m: torch.Tensor,
    s_pred_0: torch.Tensor,
    s_pred_p: torch.Tensor,
    s_pred_m: torch.Tensor,
    s_ref_0: torch.Tensor,
    s_ref_p: torch.Tensor,
    s_ref_m: torch.Tensor,
    du_rms_b: torch.Tensor,
    deps_frob_b: torch.Tensor,
    is_voigt_b: torch.Tensor,
    batch: torch.Tensor,
    polar_graph_mask: Optional[torch.Tensor] = None,
    polar_loss_weight: float = 1.5,
    elastic_weight: float = 0.08,
    fc2_scale: float = 0.50,
    fc3_scale: float = 2.00,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Computes decoupled symmetric harmonic (`FC2`), 3rd-order anharmonic (`FC3`), & equilibrium (`F(0)`) losses."""
    device = f_pred_0.device
    B = int(du_rms_b.shape[0])
    zero = (f_pred_0.sum() + f_pred_p.sum() + f_pred_m.sum()) * 0.0
    if B == 0 or f_pred_0.shape[0] == 0:
        return zero, zero, zero, {"k_fc2_srme_p": 0.0, "k_fc3_srme_p": 0.0, "f_anh_mae_meV_A": 0.0}

    g_weight = torch.ones((B,), dtype=torch.float32, device=device)
    if polar_graph_mask is not None and polar_graph_mask.numel() == B:
        g_weight = torch.where(
            polar_graph_mask.to(device=device, dtype=torch.bool),
            torch.full_like(g_weight, float(polar_loss_weight)),
            g_weight,
        )
    bt_l = batch.long()
    n_weight_all = g_weight.index_select(0, bt_l)

    # 1. Exact symmetric harmonic difference `FC2`: `0.5 * (F(+δ) - F(-δ)) / δ_rms`
    active_du_g = du_rms_b > 5.0e-3
    du_safe_n = du_rms_b.clamp_min(1.0e-2).index_select(0, bt_l).unsqueeze(-1)
    active_du_n = active_du_g.index_select(0, bt_l)

    df_harm_p = 0.5 * (f_pred_p.float() - f_pred_m.float()) / du_safe_n
    df_harm_r = 0.5 * (f_ref_p.float() - f_ref_m.float()) / du_safe_n

    if bool(active_du_n.any()):
        w_du = n_weight_all[active_du_n]
        loss_fc2_vec = _weighted_asinh_charbonnier_vec(
            df_harm_p[active_du_n], df_harm_r[active_du_n], w_du, scale=float(fc2_scale)
        )
        # Relative SRME-aligned harmonic stiffness surrogate
        np_h = torch.linalg.norm(df_harm_p[active_du_n], dim=-1)
        nr_h = torch.linalg.norm(df_harm_r[active_du_n], dim=-1)
        nd_h = torch.linalg.norm(df_harm_p[active_du_n] - df_harm_r[active_du_n], dim=-1)
        srme_h_node = nd_h / (0.5 * (np_h + nr_h) + 0.15)
        loss_fc2_srme = torch.sum(srme_h_node * w_du) / torch.clamp(torch.sum(w_du), min=1e-6)
        loss_fc2 = loss_fc2_vec + 0.35 * loss_fc2_srme
        fc2_srme_val = float(srme_h_node.detach().mean().item())
    else:
        loss_fc2 = zero
        fc2_srme_val = 0.0

    # Symmetric Voigt elastic stiffness `(σ(+ε) - σ(-ε)) / (2 ε)` on strained graphs
    active_voigt = is_voigt_b.to(torch.bool) & (deps_frob_b > 5.0e-4)
    if float(elastic_weight) > 0.0 and bool(active_voigt.any()):
        dep_v = deps_frob_b[active_voigt].clamp_min(1.0e-3).view(-1, 1, 1)
        ds_p = 0.5 * (s_pred_p[active_voigt].float() - s_pred_m[active_voigt].float()) / dep_v
        ds_r = 0.5 * (s_ref_p[active_voigt].float() - s_ref_m[active_voigt].float()) / dep_v
        loss_fc2 = loss_fc2 + float(elastic_weight) * asinh_charbonnier_stress_loss(ds_p, ds_r, s0_gpa=5.0)

    # 2. Exact 3rd-order anharmonic curvature `FC3`: `(F(+δ) + F(-δ) - 2 F(0)) / δ_rms²` (strictly fixed-cell `~is_voigt`!)
    active_fc3_g = (~is_voigt_b.to(torch.bool)) & (du_rms_b >= 1.0e-2)
    active_fc3_n = active_fc3_g.index_select(0, bt_l)
    if bool(active_fc3_n.any()):
        du2_safe_n = (du_rms_b.clamp_min(1.2e-2) ** 2).index_select(0, bt_l).unsqueeze(-1)
        d3_p = (f_pred_p.float() + f_pred_m.float() - 2.0 * f_pred_0.float()) / du2_safe_n
        d3_r = (f_ref_p.float() + f_ref_m.float() - 2.0 * f_ref_0.float()) / du2_safe_n
        w_fc3 = n_weight_all[active_fc3_n]
        loss_fc3_vec = _weighted_asinh_charbonnier_vec(
            d3_p[active_fc3_n], d3_r[active_fc3_n], w_fc3, scale=float(fc3_scale)
        )
        np_3 = torch.linalg.norm(d3_p[active_fc3_n], dim=-1)
        nr_3 = torch.linalg.norm(d3_r[active_fc3_n], dim=-1)
        nd_3 = torch.linalg.norm(d3_p[active_fc3_n] - d3_r[active_fc3_n], dim=-1)
        srme_3_node = nd_3 / (0.5 * (np_3 + nr_3) + 0.50)
        loss_fc3_srme = torch.sum(srme_3_node * w_fc3) / torch.clamp(torch.sum(w_fc3), min=1e-6)
        loss_fc3 = loss_fc3_vec + 0.35 * loss_fc3_srme
        fc3_srme_val = float(srme_3_node.detach().mean().item())
        f_anh_mae = float(
            torch.linalg.norm(
                (f_pred_p[active_fc3_n] + f_pred_m[active_fc3_n] - 2.0 * f_pred_0[active_fc3_n])
                - (f_ref_p[active_fc3_n] + f_ref_m[active_fc3_n] - 2.0 * f_ref_0[active_fc3_n]),
                dim=-1,
            )
            .detach()
            .mean()
            .item()
            * 1000.0
        )
    else:
        loss_fc3 = zero
        fc3_srme_val = 0.0
        f_anh_mae = 0.0

    # 3. Equilibrium force & stress anchor `F(0), σ(0)`
    loss_eq0 = _weighted_asinh_charbonnier_vec(f_pred_0, f_ref_0, n_weight_all, scale=0.05) + 0.15 * asinh_charbonnier_stress_loss(
        s_pred_0.float(), s_ref_0.float()
    )

    metrics = {
        "k_fc2_srme_p": round(fc2_srme_val, 5),
        "k_fc3_srme_p": round(fc3_srme_val, 5),
        "f_anh_mae_meV_A": round(f_anh_mae, 3),
    }
    return loss_fc2, loss_fc3, loss_eq0, metrics
