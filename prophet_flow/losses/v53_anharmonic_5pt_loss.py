"""Localized Symmetry-Breaking 5-Point `(0, ±δ, ±2δ)` `FC2 + FC3` Anharmonic & Stress Distillation Losses for `AtomicFlow V5.3`.

Directly addresses the exact physical root causes uncovered in Phase-0 forensics on `V5.2`:
  1. **Localized Single/Pair-Atom Symmetry-Breaking Mode (`50%` of fixed-cell quintets)**:
     - Global Gaussian rattles preserve average site inversion symmetry in centrosymmetric cubic rocksalts
       (`NaF`, `NaCl`, `NaBr`, `AgBr`, `AgCl`), leaving `37%–96%` `FC3` relative error in `V5.2`.
     - Displacing 1–2 atoms by `(±δ, ±2δ)` (with tiny zero-CoM recoil `-du / (N-1)` on remaining atoms)
       replicates `phono3py`'s exact local symmetry-breaking displacement geometry on zero-leakage training crystals!
  2. **Exact 5-Point Richardson Stencil `(0, +δ, -δ, +2δ, -2δ)` (`δ ∈ [0.020, 0.040] Å`, `2δ ∈ [0.040, 0.080] Å`)**:
     - 4th-order accurate harmonic `FC2`: `(-F(+2δ) + 8 F(+δ) - 8 F(-δ) + F(-2δ)) / (12 δ_char)` (`O(δ⁴)` — completely
       cancels cubic `FC3` contamination!).
     - Dual-amplitude `FC3` (`d³E/du³`, strictly fixed-cell `~is_voigt_b`): BOTH `(F(+δ) + F(-δ) - 2 F(0)) / δ_char²`
       AND `(F(+2δ) + F(-2δ) - 2 F(0)) / (4 δ_char²)` (`2δ` amplifies `FC3` signal `4×` cleanly above noise floor!),
       plus bounded quartic/cubic consistency `(F(+2δ) - 2 F(+δ) + 2 F(-δ) - F(-2δ)) / (2 δ_char³)`.
     - Uses size-invariant characteristic excitation amplitude `du_char_b` (active-atom RMS in `[0.015, 0.045] Å`) so
       localized 1-atom and collective `N`-atom displacements share identical `O(1)` physical units `eV/Å³`!
  3. **Tight Equilibrium Conservative Stress Anchor + 5-Point Symmetric Voigt Elastic Stiffness (`C_ijkl`)**:
     - Eliminates the `0.17–0.45 GPa` student-vs-teacher equilibrium stress offset on soft polar halides/hydrides/III-V
       antimonides (`CuH`, `NaF`, `NaCl`, `CuCl`, `GaSb`, `AlSb`) strictly inside zero-leakage training pools.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Set, Tuple

import torch

from prophet_flow.losses.v50_multitask_pes_flow_loss import (
    asinh_charbonnier_stress_loss,
)

# Raw atomic numbers Z for soft polar halides, hydrides, chalcogenides, and III-V/IV-VI pnictides
_HALIDE_HYDRIDE_Z: Set[int] = {1, 9, 17, 35, 53}          # H, F, Cl, Br, I
_CHALCOGEN_Z: Set[int] = {8, 16, 34, 52}                  # O, S, Se, Te
_SOFT_CATION_Z: Set[int] = {
    3, 11, 19, 37, 55,                                     # Li, Na, K, Rb, Cs
    12, 20, 38, 56,                                        # Mg, Ca, Sr, Ba
    29, 47, 30, 48, 81, 82, 50, 83,                        # Cu, Ag, Zn, Cd, Tl, Pb, Sn, Bi
}
_PNICTIDE_ANION_Z: Set[int] = {15, 33, 51}                 # P, As, Sb
_POST_TRANS_III_Z: Set[int] = {13, 31, 49}                 # Al, Ga, In


def build_v53_priority_species_index_sets(
    atomic_numbers: Sequence[int],
) -> Tuple[Set[int], Set[int], Set[int], Set[int], Set[int]]:
    """Maps raw `Z` sets to `0..len(atomic_numbers)-1` species indices (NEVER compares raw `Z` to `0..88` indices!)."""
    z2idx = {int(z): i for i, z in enumerate(atomic_numbers)}
    hh = {z2idx[z] for z in _HALIDE_HYDRIDE_Z if z in z2idx}
    ch = {z2idx[z] for z in _CHALCOGEN_Z if z in z2idx}
    cat = {z2idx[z] for z in _SOFT_CATION_Z if z in z2idx}
    pnic = {z2idx[z] for z in _PNICTIDE_ANION_Z if z in z2idx}
    iii = {z2idx[z] for z in _POST_TRANS_III_Z if z in z2idx}
    return hh, ch, cat, pnic, iii


def is_v53_soft_anharmonic_species_list(
    species_indices: Iterable[int],
    hh_idx: Set[int],
    ch_idx: Set[int],
    cat_idx: Set[int],
    pnic_idx: Set[int],
    iii_idx: Set[int],
) -> bool:
    """True for soft polar halides/hydrides, polar soft-cation chalcogenides, or III-V/IV-VI pnictides."""
    s = {int(x) for x in species_indices}
    if s & hh_idx:
        return True
    if (s & ch_idx) and (s & cat_idx):
        return True
    if (s & pnic_idx) and ((s & iii_idx) or (s & cat_idx)):
        return True
    return False


def compute_v53_priority_graph_mask(
    species: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    hh_idx: Set[int],
    ch_idx: Set[int],
    cat_idx: Set[int],
    pnic_idx: Set[int],
    iii_idx: Set[int],
) -> torch.Tensor:
    """Vectorized `[B]` boolean mask for priority soft-ionic & III-V/IV-VI anharmonic crystals."""
    dev = species.device
    sp_l = species.long()
    bt_l = batch.long()

    def _has_any(idx_set: Set[int]) -> torch.Tensor:
        if not idx_set:
            return torch.zeros((num_graphs,), dtype=torch.bool, device=dev)
        tbl = torch.tensor(sorted(idx_set), dtype=torch.long, device=dev)
        hit = torch.isin(sp_l, tbl).to(torch.int32)
        out = torch.zeros((num_graphs,), dtype=torch.int32, device=dev)
        out.index_add_(0, bt_l, hit)
        return out > 0

    has_hh = _has_any(hh_idx)
    has_ch = _has_any(ch_idx)
    has_cat = _has_any(cat_idx)
    has_pnic = _has_any(pnic_idx)
    has_iii = _has_any(iii_idx)
    return has_hh | (has_ch & has_cat) | (has_pnic & (has_iii | has_cat))


def supercell_tile_factors_for_atom_count(n_atoms: int) -> Tuple[int, int, int]:
    """Returns supercell tiling `(tx, ty, tz)` to break primitive-cell periodic inversion aliasing on rocksalts.

    Group-theoretic proof (`Fm-3m` / `Pm-3m`): A 2-atom primitive rocksalt (`(0,0,0)` & `(0.5,0.5,0.5)`) maps `+δ`
    identically onto `-δ` via `-0.5 ≡ +0.5 (mod 1)`, forcing `F(+δ) + F(-δ) - 2F(0) ≡ 0`! Expanding `2 <= n <= 4`
    by `(2, 2, 2)` (`16..32` atoms, fractional `{0, 0.25, 0.5, 0.75}`) and `5 <= n <= 6` by `(2, 2, 1)` (`20..24` atoms)
    unlocks genuine zone-boundary `X/L` Umklapp 3-phonon `FC3` distillation just like `phono3py`!
    """
    n = int(n_atoms)
    if 2 <= n <= 4:
        return (2, 2, 2)
    if 5 <= n <= 6:
        return (2, 2, 1)
    return (1, 1, 1)


@torch.no_grad()
def tile_small_crystals_to_supercell_for_5pt(
    species: torch.Tensor,
    frac_0: torch.Tensor,
    cell_0: torch.Tensor,
    batch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expands small `2..6`-atom primitive cells in a Pass-B subbatch into `(2,2,2)` / `(2,2,1)` supercells."""
    dev = frac_0.device
    B = int(cell_0.shape[0])
    bt_l = batch.long()
    sp_out, fc_out, cl_out, bt_out = [], [], [], []
    for gid in range(B):
        m = bt_l == gid
        sp_g = species[m]
        fc_g = frac_0[m].double()
        cl_g = cell_0[gid].double()
        n_g = int(sp_g.numel())
        tx, ty, tz = supercell_tile_factors_for_atom_count(n_g)
        if (tx, ty, tz) == (1, 1, 1):
            sp_out.append(sp_g)
            fc_out.append(fc_g.float())
            cl_out.append(cl_g.float())
            bt_out.append(torch.full((n_g,), gid, dtype=torch.long, device=dev))
            continue
        shifts = torch.tensor(
            [[ix, iy, iz] for ix in range(tx) for iy in range(ty) for iz in range(tz)],
            dtype=torch.float64,
            device=dev,
        )  # [M, 3]
        M = int(shifts.shape[0])
        scale_t = torch.tensor([float(tx), float(ty), float(tz)], dtype=torch.float64, device=dev)
        # [M, n_g, 3] -> [M*n_g, 3]
        fc_sc = (fc_g.unsqueeze(0) + shifts.unsqueeze(1)) / scale_t.view(1, 1, 3)
        fc_sc = torch.remainder(fc_sc.reshape(M * n_g, 3), 1.0).float()
        sp_sc = sp_g.repeat(M)
        cl_sc = (cl_g * scale_t.view(3, 1)).float()
        sp_out.append(sp_sc)
        fc_out.append(fc_sc)
        cl_out.append(cl_sc)
        bt_out.append(torch.full((M * n_g,), gid, dtype=torch.long, device=dev))
    return torch.cat(sp_out, dim=0), torch.cat(fc_out, dim=0), torch.stack(cl_out, dim=0), torch.cat(bt_out, dim=0)


@torch.no_grad()
def build_v53_5pt_anharmonic_quintets(
    species: torch.Tensor,
    frac_0: torch.Tensor,
    cell_0: torch.Tensor,
    batch: torch.Tensor,
    rattle_amp_range: Tuple[float, float] = (0.020, 0.040),
    voigt_strain_range: Tuple[float, float] = (0.0020, 0.0065),
    voigt_prob: float = 0.25,
    localized_prob: float = 0.55,
) -> Dict[str, torch.Tensor]:
    """Generates exact antipodal 5-point `(0, +δ, -δ, +2δ, -2δ)` quintets in FP64.

    Three mutually-exclusive excitation modes per crystal:
      - `is_voigt_b = True` (`voigt_prob`): symmetric Voigt cell strains `expm(±ε), expm(±2ε)` with exact
        volume symmetry `det(C_+) det(C_-) == det(C_0)²` and `det(C_+2) det(C_-2) == det(C_0)²`, plus small
        internal atomic rattle (`0.006–0.015 Å`). Strictly excluded from `FC3`!
      - `is_voigt_b = False, is_local_b = True` (`(1 - voigt_prob) * localized_prob`): **Localized single- or
        pair-atom symmetry-breaking displacement** (1–2 randomly selected atoms kicked by `amp_b ∈ rattle_amp_range`,
        with exact zero-CoM recoil distributed over the remaining `N-1` atoms) at `±1×` and `±2×`! Breaks local
        inversion symmetry in cubic/rocksalt crystals just like `phono3py`!
      - `is_voigt_b = False, is_local_b = False`: collective zero-CoM Gaussian rattle across all atoms at `±1×` and `±2×`.
    """
    dev = frac_0.device
    B = int(cell_0.shape[0])
    N = int(frac_0.shape[0])
    bt_l = batch.long()

    f0_64 = frac_0.double()
    c0_64 = cell_0.double()
    counts = torch.bincount(bt_l, minlength=B).clamp_min(1)

    is_voigt_b = torch.rand((B,), device=dev) < float(voigt_prob)
    is_local_b = (~is_voigt_b) & (torch.rand((B,), device=dev) < float(localized_prob)) & (counts >= 2)

    amp_lo, amp_hi = float(rattle_amp_range[0]), float(rattle_amp_range[1])
    amp_b = amp_lo + (amp_hi - amp_lo) * torch.rand((B,), dtype=torch.float64, device=dev)
    voigt_rat_b = 0.006 + 0.009 * torch.rand((B,), dtype=torch.float64, device=dev)
    target_amp_b = torch.where(is_voigt_b, voigt_rat_b, amp_b)

    # Build raw displacement direction per crystal
    raw_du = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    du_char_b = torch.zeros((B,), dtype=torch.float64, device=dev)

    # Collective Gaussian direction for non-local graphs
    g_noise = torch.randn((N, 3), dtype=torch.float64, device=dev)
    sum_g = torch.zeros((B, 3), dtype=torch.float64, device=dev)
    sum_g.index_add_(0, bt_l, g_noise)
    g_zc = g_noise - (sum_g / counts.double().unsqueeze(-1)).index_select(0, bt_l)
    sq_g = torch.zeros((B,), dtype=torch.float64, device=dev)
    sq_g.index_add_(0, bt_l, (g_zc ** 2).sum(dim=-1))
    rms_g = torch.sqrt((sq_g / counts.double()).clamp_min(1e-24))
    scale_g = torch.where(rms_g > 1e-8, target_amp_b / rms_g.clamp_min(1e-8), torch.zeros_like(rms_g))
    du_global = g_zc * scale_g.index_select(0, bt_l).unsqueeze(-1)
    du_global_char = torch.where(rms_g > 1e-8, target_amp_b, torch.zeros_like(target_amp_b))

    raw_du.copy_(du_global)
    du_char_b.copy_(du_global_char)

    # Localized single/pair-atom symmetry-breaking displacements (exact zero-CoM, size-invariant `du_char_b = amp_b`)
    if bool(is_local_b.any()):
        local_gids = torch.nonzero(is_local_b, as_tuple=False).view(-1).tolist()
        for gid in local_gids:
            n_idx = torch.nonzero(bt_l == gid, as_tuple=False).view(-1)
            n_g = int(n_idx.numel())
            if n_g < 2:
                continue
            # 70% single-atom kick (exact phono3py FC2/FC3 local geometry), 30% pair-atom kick (off-diagonal FC3!)
            k_kick = 1 if (n_g == 2 or float(torch.rand((), device=dev).item()) < 0.70) else 2
            perm = torch.randperm(n_g, device=dev)[:k_kick]
            active_nodes = n_idx.index_select(0, perm)
            dirs = torch.randn((k_kick, 3), dtype=torch.float64, device=dev)
            dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True).clamp_min(1e-8)
            loc_du = torch.zeros((n_g, 3), dtype=torch.float64, device=dev)
            loc_du.index_copy_(0, perm, dirs * target_amp_b[gid])
            # Exact zero-CoM recoil so net translation is identically 0
            loc_du = loc_du - loc_du.mean(dim=0, keepdim=True)
            # Re-normalize active atoms' RMS displacement to exact `target_amp_b[gid]`!
            act_rms = torch.sqrt((loc_du.index_select(0, perm) ** 2).sum(dim=-1).mean().clamp_min(1e-24))
            if float(act_rms.item()) > 1e-8:
                loc_du = loc_du * (target_amp_b[gid] / act_rms)
                raw_du.index_copy_(0, n_idx, loc_du)
                du_char_b[gid] = target_amp_b[gid]
            else:
                raw_du.index_copy_(0, n_idx, torch.zeros_like(loc_du))
                du_char_b[gid] = 0.0

    # Symmetric Voigt strain matrices `(0, ±ε, ±2ε)` on `is_voigt_b`
    e_lo, e_hi = float(voigt_strain_range[0]), float(voigt_strain_range[1])
    raw_sym = torch.randn((B, 3, 3), dtype=torch.float64, device=dev)
    raw_sym = 0.5 * (raw_sym + raw_sym.transpose(-1, -2))
    frob = torch.linalg.norm(raw_sym.reshape(B, 9), dim=-1).clamp_min(1e-8)
    s_amp = e_lo + (e_hi - e_lo) * torch.rand((B,), dtype=torch.float64, device=dev)
    eps_mat = raw_sym * (s_amp / frob).view(B, 1, 1)
    eps_mat = torch.where(is_voigt_b.view(B, 1, 1), eps_mat, torch.zeros_like(eps_mat))
    deps_frob_b = torch.linalg.norm(eps_mat.reshape(B, 9), dim=-1)

    c_p1 = torch.bmm(c0_64, torch.matrix_exp(eps_mat))
    c_m1 = torch.bmm(c0_64, torch.matrix_exp(-eps_mat))
    c_p2 = torch.bmm(c0_64, torch.matrix_exp(2.0 * eps_mat))
    c_m2 = torch.bmm(c0_64, torch.matrix_exp(-2.0 * eps_mat))

    # Convert Cartesian `±du, ±2du` to fractional displacements via `c0_64^{-1}`
    c0_inv_n = torch.linalg.inv(c0_64).index_select(0, bt_l)
    df_1 = torch.bmm(raw_du.unsqueeze(1), c0_inv_n).squeeze(1)

    frac_p1 = torch.remainder(f0_64 + df_1, 1.0).float()
    frac_m1 = torch.remainder(f0_64 - df_1, 1.0).float()
    frac_p2 = torch.remainder(f0_64 + 2.0 * df_1, 1.0).float()
    frac_m2 = torch.remainder(f0_64 - 2.0 * df_1, 1.0).float()

    # Global RMS displacement per graph (for diagnostics)
    sq_tot = torch.zeros((B,), dtype=torch.float64, device=dev)
    sq_tot.index_add_(0, bt_l, (raw_du ** 2).sum(dim=-1))
    du_rms_b = torch.sqrt((sq_tot / counts.double()).clamp_min(0.0))

    return {
        "frac_p1": frac_p1,
        "frac_m1": frac_m1,
        "frac_p2": frac_p2,
        "frac_m2": frac_m2,
        "cell_p1": c_p1.float(),
        "cell_m1": c_m1.float(),
        "cell_p2": c_p2.float(),
        "cell_m2": c_m2.float(),
        "du_char_b": du_char_b.float(),
        "du_rms_b": du_rms_b.float(),
        "deps_frob_b": deps_frob_b.float(),
        "is_voigt_b": is_voigt_b,
        "is_local_b": is_local_b,
    }


def _weighted_asinh_charbonnier_vec(
    pred: torch.Tensor,
    target: torch.Tensor,
    node_weight: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    diff_norm = torch.linalg.norm(pred.float() - target.float(), dim=-1)
    val = torch.asinh(torch.sqrt(diff_norm * diff_norm + eps * eps) / float(scale))
    return torch.sum(val * node_weight.float()) / torch.clamp(torch.sum(node_weight.float()), min=1e-6)


def symmetric_5pt_fc2_fc3_stress_loss(
    f_pred_0: torch.Tensor,
    f_pred_p1: torch.Tensor,
    f_pred_m1: torch.Tensor,
    f_pred_p2: torch.Tensor,
    f_pred_m2: torch.Tensor,
    f_ref_0: torch.Tensor,
    f_ref_p1: torch.Tensor,
    f_ref_m1: torch.Tensor,
    f_ref_p2: torch.Tensor,
    f_ref_m2: torch.Tensor,
    s_pred_0: torch.Tensor,
    s_pred_p1: torch.Tensor,
    s_pred_m1: torch.Tensor,
    s_pred_p2: torch.Tensor,
    s_pred_m2: torch.Tensor,
    s_ref_0: torch.Tensor,
    s_ref_p1: torch.Tensor,
    s_ref_m1: torch.Tensor,
    s_ref_p2: torch.Tensor,
    s_ref_m2: torch.Tensor,
    du_char_b: torch.Tensor,
    deps_frob_b: torch.Tensor,
    is_voigt_b: torch.Tensor,
    batch: torch.Tensor,
    priority_graph_mask: torch.Tensor | None = None,
    priority_loss_weight: float = 1.65,
    fc2_scale: float = 1.0,
    fc3_scale: float = 1.5,
    fc4_weight: float = 0.12,
    elastic_weight: float = 0.12,
    eq_stress_weight: float = 0.30,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """5-Point Richardson `FC2` (`O(δ⁴)`), Dual-Amplitude `FC3` (`±δ` & `±2δ`), & Tight Stress/Elastic Loss.

    Returns `(loss_fc2, loss_fc3, loss_eq0, metrics)` where `loss_eq0` anchors BOTH equilibrium force `F(0)` AND
    equilibrium conservative stress `σ(0)` (`s0_gpa = 0.10 GPa`) to eliminate soft-salt volume drift!
    """
    dev = f_pred_0.device
    B = int(du_char_b.shape[0])
    bt_l = batch.long()
    zero = (f_pred_0.float() * 0.0).sum()

    if priority_graph_mask is not None:
        g_weight = torch.where(
            priority_graph_mask.to(device=dev, dtype=torch.bool),
            torch.full((B,), float(priority_loss_weight), dtype=torch.float32, device=dev),
            torch.ones((B,), dtype=torch.float32, device=dev),
        )
    else:
        g_weight = torch.ones((B,), dtype=torch.float32, device=dev)
    n_weight_all = g_weight.index_select(0, bt_l)

    # 1. 4th-order Richardson harmonic `FC2`: `(-F(+2δ) + 8 F(+δ) - 8 F(-δ) + F(-2δ)) / (12 δ_char)`
    active_du_g = du_char_b > 2.0e-3
    active_du_n = active_du_g.index_select(0, bt_l)
    if bool(active_du_n.any()):
        du_safe_n = du_char_b.clamp_min(4.0e-3).index_select(0, bt_l).unsqueeze(-1)
        df_r_p = (-f_pred_p2.float() + 8.0 * f_pred_p1.float() - 8.0 * f_pred_m1.float() + f_pred_m2.float()) / (12.0 * du_safe_n)
        df_r_t = (-f_ref_p2.float() + 8.0 * f_ref_p1.float() - 8.0 * f_ref_m1.float() + f_ref_m2.float()) / (12.0 * du_safe_n)
        w_du = n_weight_all[active_du_n]
        loss_fc2_vec = _weighted_asinh_charbonnier_vec(df_r_p[active_du_n], df_r_t[active_du_n], w_du, scale=float(fc2_scale))
        np_h = torch.linalg.norm(df_r_p[active_du_n], dim=-1)
        nr_h = torch.linalg.norm(df_r_t[active_du_n], dim=-1)
        nd_h = torch.linalg.norm(df_r_p[active_du_n] - df_r_t[active_du_n], dim=-1)
        srme_h = nd_h / (0.5 * (np_h + nr_h) + 0.15)
        loss_fc2 = loss_fc2_vec + 0.35 * (torch.sum(srme_h * w_du) / torch.clamp(torch.sum(w_du), min=1e-6))
        fc2_srme_val = float(srme_h.detach().mean().item())
    else:
        loss_fc2 = zero
        fc2_srme_val = 0.0

    # 5-point Richardson Voigt elastic stiffness `C_ijkl` on strained graphs (`s0_gpa = 5.0 GPa`!)
    active_voigt = is_voigt_b.to(torch.bool) & (deps_frob_b > 5.0e-4)
    if float(elastic_weight) > 0.0 and bool(active_voigt.any()):
        dep_v = deps_frob_b[active_voigt].clamp_min(1.0e-3).view(-1, 1, 1)
        ds_p = (
            -s_pred_p2[active_voigt].float()
            + 8.0 * s_pred_p1[active_voigt].float()
            - 8.0 * s_pred_m1[active_voigt].float()
            + s_pred_m2[active_voigt].float()
        ) / (12.0 * dep_v)
        ds_r = (
            -s_ref_p2[active_voigt].float()
            + 8.0 * s_ref_p1[active_voigt].float()
            - 8.0 * s_ref_m1[active_voigt].float()
            + s_ref_m2[active_voigt].float()
        ) / (12.0 * dep_v)
        loss_fc2 = loss_fc2 + float(elastic_weight) * asinh_charbonnier_stress_loss(ds_p, ds_r, s0_gpa=5.0)

    # 2. Dual-amplitude 3rd-order anharmonic `FC3` (`±δ` & `±2δ`) strictly on fixed-cell `~is_voigt_b`!
    active_fc3_g = (~is_voigt_b.to(torch.bool)) & (du_char_b >= 1.0e-2)
    active_fc3_n = active_fc3_g.index_select(0, bt_l)
    if bool(active_fc3_n.any()):
        du_n = du_char_b.clamp_min(1.2e-2).index_select(0, bt_l).unsqueeze(-1)
        du2_n = du_n * du_n
        # Amplitude-1 (`±δ`) FC3
        d3_1_p = (f_pred_p1.float() + f_pred_m1.float() - 2.0 * f_pred_0.float()) / du2_n
        d3_1_r = (f_ref_p1.float() + f_ref_m1.float() - 2.0 * f_ref_0.float()) / du2_n
        # Amplitude-2 (`±2δ`) FC3 — 4x stronger physical signal on soft rocksalts!
        d3_2_p = (f_pred_p2.float() + f_pred_m2.float() - 2.0 * f_pred_0.float()) / (4.0 * du2_n)
        d3_2_r = (f_ref_p2.float() + f_ref_m2.float() - 2.0 * f_ref_0.float()) / (4.0 * du2_n)

        w_fc3 = n_weight_all[active_fc3_n]
        l_fc3_1 = _weighted_asinh_charbonnier_vec(d3_1_p[active_fc3_n], d3_1_r[active_fc3_n], w_fc3, scale=float(fc3_scale))
        l_fc3_2 = _weighted_asinh_charbonnier_vec(d3_2_p[active_fc3_n], d3_2_r[active_fc3_n], w_fc3, scale=float(fc3_scale))

        # SRME on the high-SNR `±2δ` anharmonic curvature
        np_3 = torch.linalg.norm(d3_2_p[active_fc3_n], dim=-1)
        nr_3 = torch.linalg.norm(d3_2_r[active_fc3_n], dim=-1)
        nd_3 = torch.linalg.norm(d3_2_p[active_fc3_n] - d3_2_r[active_fc3_n], dim=-1)
        srme_3 = nd_3 / (0.5 * (np_3 + nr_3) + 0.35)
        l_fc3_srme = torch.sum(srme_3 * w_fc3) / torch.clamp(torch.sum(w_fc3), min=1e-6)

        # Bounded quartic/cubic consistency (`F(+2δ) - 2F(+δ) + 2F(-δ) - F(-2δ)` ~ `2 δ³ F'''`)
        du3_n = du2_n * du_n
        d4_p = (f_pred_p2.float() - 2.0 * f_pred_p1.float() + 2.0 * f_pred_m1.float() - f_pred_m2.float()) / (2.0 * du3_n)
        d4_r = (f_ref_p2.float() - 2.0 * f_ref_p1.float() + 2.0 * f_ref_m1.float() - f_ref_m2.float()) / (2.0 * du3_n)
        l_fc4 = _weighted_asinh_charbonnier_vec(d4_p[active_fc3_n], d4_r[active_fc3_n], w_fc3, scale=50.0)

        loss_fc3 = 0.40 * l_fc3_1 + 0.60 * l_fc3_2 + 0.40 * l_fc3_srme + float(fc4_weight) * l_fc4
        fc3_srme_val = float(srme_3.detach().mean().item())
        f_anh_mae = float(
            torch.linalg.norm(
                (f_pred_p2.float() + f_pred_m2.float() - 2.0 * f_pred_0.float())[active_fc3_n]
                - (f_ref_p2.float() + f_ref_m2.float() - 2.0 * f_ref_0.float())[active_fc3_n],
                dim=-1,
            ).detach().mean().item() * 1000.0
        )
    else:
        loss_fc3 = zero
        fc3_srme_val = 0.0
        f_anh_mae = 0.0

    # 3. Tight equilibrium anchor: `F(0)` + tight `σ(0)` (`s0_gpa = 0.10 GPa` to kill soft-salt volume drift!)
    loss_eq0_f = _weighted_asinh_charbonnier_vec(f_pred_0, f_ref_0, n_weight_all, scale=0.05)
    loss_eq0_s = asinh_charbonnier_stress_loss(s_pred_0, s_ref_0, s0_gpa=0.10)
    loss_eq0 = loss_eq0_f + float(eq_stress_weight) * loss_eq0_s

    metrics = {
        "k_fc2_srme_5pt": fc2_srme_val,
        "k_fc3_srme_5pt": fc3_srme_val,
        "f_anh_2d_mae_meV_A": f_anh_mae,
        "loss_fc2_5pt": float(loss_fc2.detach().item()),
        "loss_fc3_5pt": float(loss_fc3.detach().item()),
    }
    return loss_fc2, loss_fc3, loss_eq0, metrics
