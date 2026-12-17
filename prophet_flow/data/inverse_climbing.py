"""Multi-Mechanism Inverse Physical Climbing with Quartic Repulsive-Core Guard.

Implements the 4 complementary upward climbing / prior-bridge mechanisms from Consensus #13:
- Mode 0 (`gad_softmode`, 35%): Gentlest Ascent Dynamics (Soft-Mode Dimer/GAD) on Prophet's C^2 PES,
  ascending the lowest-curvature phonon mode while relaxing orthogonal stiff bond-compression modes,
  explicitly capturing saddle/ridge states `x_ridge` (`is_saddle_or_ridge=True`).
- Mode 1 (`langevin_hight`, 40%): 500-3000K BAOAB Langevin burst + Voigt symmetric log-strain.
- Mode 2 (`bridge_wyckoff`, 12.5%): Wyckoff-symmetry-preserving pure symmetric lattice strain
  (zero internal displacement, directly matching WBM high-symmetry elemental substitutions).
- Mode 3 (`bridge_csp`, 12.5%): Metric-aware Cartesian zero-CoM rattle + symmetric strain + core projection.

All mechanisms strictly enforce min_{i != j} d_ij >= alpha_core * (r_i^{cov} + r_j^{cov}) (alpha_core = 0.72).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from ase.data import atomic_masses, covalent_radii

from .batched_prophet_fire import (
    BatchedProphetEvaluator,
    build_pbc_radius_graph_gpu,
    sym_matrix_exp,
)

KB_EV_PER_K = 8.617333262e-5
# ASE metal/fs unit conversion: 1 eV / (amu * A) = 0.0096485332 A / fs^2
EV_PER_AMU_A_TO_A_FS2 = 0.00964853322

CLIMB_MODE_NAMES = {
    0: "gad_softmode",
    1: "langevin_hight",
    2: "bridge_wyckoff",
    3: "bridge_csp",
}
CLIMB_NAME_TO_ID = {v: k for k, v in CLIMB_MODE_NAMES.items()}

_COV_RADII_NP = np.maximum(np.asarray(covalent_radii, dtype=np.float32), 0.32)
_MASSES_NP = np.maximum(np.asarray(atomic_masses, dtype=np.float32), 1.008)


def get_covalent_radii_tensor(device: torch.device) -> torch.Tensor:
    return torch.from_numpy(_COV_RADII_NP).to(device)


def get_masses_tensor(device: torch.device) -> torch.Tensor:
    return torch.from_numpy(_MASSES_NP).to(device)


def min_covalent_distance_ratio(
    atomic_numbers: np.ndarray,
    frac_coords: np.ndarray,
    cell: np.ndarray,
    cutoff: float = 6.0,
) -> float:
    """Compute min_{i,j,S != 0} d_ij / (r_i^cov + r_j^cov) under full 3D PBC."""
    device = torch.device("cpu")
    z = torch.as_tensor(atomic_numbers, dtype=torch.long, device=device)
    f = torch.remainder(torch.as_tensor(frac_coords, dtype=torch.float32, device=device), 1.0)
    c = torch.as_tensor(cell, dtype=torch.float32, device=device).unsqueeze(0)
    pos = f @ c[0]
    batch = torch.zeros((len(z),), dtype=torch.long, device=device)
    ei, sh, _ = build_pbc_radius_graph_gpu(pos, c, batch, cutoff=cutoff, num_graphs=1)
    if ei.shape[1] == 0:
        return 99.0
    r_vec = pos[ei[0]] - pos[ei[1]] + sh @ c[0]
    dists = torch.linalg.norm(r_vec, dim=-1)
    rc = get_covalent_radii_tensor(device)[z]
    rsum = rc[ei[0]] + rc[ei[1]]
    return float((dists / rsum.clamp(min=0.4)).amin().item())


def compute_quartic_core_guard(
    atomic_numbers: torch.Tensor,
    positions: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    alpha_core: float = 0.72,
    kappa_core: float = 50.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth C^3 quartic repulsive-core potential & forces for d_ij < alpha_core * (r_i + r_j).

    U_core = sum_{pairs} (kappa / 4) * max(0, 1 - d_ij / d_min)^4.
    Note: build_pbc_radius_graph_gpu emits directed edges (both i->j and j->i), so each
    unordered pair appears twice -> multiply by 0.5 for exact energy & force!
    """
    device = positions.device
    B = int(cell.shape[0])
    rc = get_covalent_radii_tensor(device)[atomic_numbers]
    max_dmin = float(alpha_core * 2.0 * rc.amax().item()) + 0.25
    ei, sh, _ = build_pbc_radius_graph_gpu(positions, cell, batch, cutoff=max_dmin, num_graphs=B)
    e_core = torch.zeros((B,), dtype=positions.dtype, device=device)
    f_core = torch.zeros_like(positions)
    min_ratio = torch.full((B,), 99.0, dtype=positions.dtype, device=device)

    if ei.shape[1] == 0:
        return e_core, f_core, min_ratio

    dst, src = ei[0], ei[1]
    eb = batch[dst]
    # r_vec points from src (i) to dst (j): r_j - r_i + S @ L
    r_vec = positions[dst] - positions[src] + torch.bmm(sh.unsqueeze(1), cell[eb]).squeeze(1)
    dist = torch.linalg.norm(r_vec, dim=-1).clamp(min=1e-4)
    rsum = (rc[dst] + rc[src]).clamp(min=0.5)
    ratio = dist / rsum
    min_ratio.scatter_reduce_(0, eb, ratio, reduce="amin", include_self=True)

    d_min = alpha_core * rsum
    active = dist < d_min
    if torch.any(active):
        dst_a = dst[active]
        eb_a = eb[active]
        dist_a = dist[active]
        dmin_a = d_min[active]
        r_unit = r_vec[active] / dist_a.unsqueeze(-1)
        u = 1.0 - dist_a / dmin_a  # > 0
        # 0.5 factor accounts for directed double-counting (i->j and j->i)
        e_pair = 0.5 * (0.25 * kappa_core) * (u ** 4)
        e_core.scatter_add_(0, eb_a, e_pair)
        # Force on dst (j) pushes along +r_unit (away from src i)
        f_mag = (kappa_core / dmin_a) * (u ** 3)  # summed over both directed edges via scatter on dst
        f_core.scatter_add_(0, dst_a.unsqueeze(-1).expand(-1, 3), f_mag.unsqueeze(-1) * r_unit)

    return e_core, f_core, min_ratio


def enforce_hard_core_guard(
    atomic_numbers: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    n_node: torch.Tensor,
    alpha_core: float = 0.72,
    preserve_frac_exact: bool = False,
    max_iters: int = 25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Guarantee min_{i != j} d_ij / (r_i + r_j) >= alpha_core via damped zero-CoM core projection
    plus isotropic cell breathing fallback (for Wyckoff-locked or ultra-dense states)."""
    f = torch.remainder(frac_coords.clone(), 1.0)
    c = cell.clone()
    B = int(c.shape[0])
    safety_target = alpha_core + 0.008

    if not preserve_frac_exact:
        for _ in range(max_iters):
            pos = torch.bmm(f.unsqueeze(1), c[batch]).squeeze(1)
            _, f_core, min_ratio = compute_quartic_core_guard(
                atomic_numbers, pos, c, batch, alpha_core=safety_target, kappa_core=80.0
            )
            if bool(torch.all(min_ratio >= alpha_core).item()):
                break
            # Zero-CoM force projection
            f_mean = torch.zeros((B, 3), dtype=pos.dtype, device=pos.device)
            f_mean.scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), f_core)
            f_mean = f_mean / n_node.unsqueeze(-1).to(pos.dtype).clamp(min=1)
            f_zc = f_core - f_mean[batch]
            f_norm = torch.linalg.norm(f_zc, dim=-1, keepdim=True).clamp(min=1e-8)
            step_cart = torch.clamp(0.015 * f_zc, min=-0.08, max=0.08)
            high = f_norm.squeeze(-1) > 5.0
            if torch.any(high):
                step_cart[high] = 0.05 * (f_zc[high] / f_norm[high])
            inv_c = torch.linalg.inv(c.double()).to(pos.dtype)
            df = torch.bmm(step_cart.unsqueeze(1), inv_c[batch]).squeeze(1)
            df_mean = torch.zeros((B, 3), dtype=pos.dtype, device=pos.device)
            df_mean.scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df)
            df = df - (df_mean / n_node.unsqueeze(-1).to(pos.dtype).clamp(min=1))[batch]
            f = torch.remainder(f + df, 1.0)

    # Final exact check & isotropic breathing guarantee (preserves Wyckoff coordinates 100%!)
    pos = torch.bmm(f.unsqueeze(1), c[batch]).squeeze(1)
    _, _, min_ratio = compute_quartic_core_guard(
        atomic_numbers, pos, c, batch, alpha_core=safety_target, kappa_core=50.0
    )
    violated = min_ratio < alpha_core
    if torch.any(violated):
        scale = torch.ones((B,), dtype=c.dtype, device=c.device)
        scale[violated] = (safety_target / min_ratio[violated].clamp(min=0.05)).clamp(max=2.5)
        c = c * scale.view(B, 1, 1)
    return f, c


def sample_voigt_log_strain(
    batch_size: int,
    sigma_iso: float,
    sigma_dev: float,
    max_frob: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample symmetric log-strain Sigma in Sym(3) decomposing hydrostatic (0e) & deviatoric (2e) modes."""
    iso = torch.randn((batch_size, 1, 1), generator=generator, device=device) * sigma_iso
    dev_raw = torch.randn((batch_size, 3, 3), generator=generator, device=device) * sigma_dev
    dev_sym = 0.5 * (dev_raw + dev_raw.transpose(-1, -2))
    dev_trace = (dev_sym[:, 0, 0] + dev_sym[:, 1, 1] + dev_sym[:, 2, 2]).view(batch_size, 1, 1) / 3.0
    eye = torch.eye(3, device=device).unsqueeze(0)
    sigma = iso * eye + (dev_sym - dev_trace * eye)
    frob = torch.linalg.norm(sigma.reshape(batch_size, -1), dim=-1).clamp(min=1e-8)
    clip_scale = torch.clamp(max_frob / frob, max=1.0).view(batch_size, 1, 1)
    return sigma * clip_scale


def check_cell_angles_ok(cell: torch.Tensor, min_angle_deg: float = 45.0, max_angle_deg: float = 135.0) -> torch.Tensor:
    """Return BoolTensor (B,) verifying unit cell inter-axial angles remain non-degenerate."""
    a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
    na = torch.linalg.norm(a, dim=-1).clamp(min=1e-6)
    nb = torch.linalg.norm(b, dim=-1).clamp(min=1e-6)
    nc = torch.linalg.norm(c, dim=-1).clamp(min=1e-6)
    cos_alpha = torch.clamp(torch.sum(b * c, dim=-1) / (nb * nc), -0.999, 0.999)
    cos_beta = torch.clamp(torch.sum(a * c, dim=-1) / (na * nc), -0.999, 0.999)
    cos_gamma = torch.clamp(torch.sum(a * b, dim=-1) / (na * nb), -0.999, 0.999)
    angles = torch.rad2deg(torch.acos(torch.stack([cos_alpha, cos_beta, cos_gamma], dim=-1)))
    return (angles.amin(dim=-1) >= min_angle_deg) & (angles.amax(dim=-1) <= max_angle_deg)


@dataclass
class ClimbedCrystalSample:
    anchor_index: int
    climb_mode: int
    atomic_numbers: np.ndarray     # (N,) int64
    frac_0: np.ndarray             # (N, 3) float32 climbed unrelaxed start x_0
    cell_0: np.ndarray             # (3, 3) float32 climbed cell L_0
    has_ridge: bool
    ridge_frac: np.ndarray         # (N, 3) float32 saddle/ridge decoy coordinates
    ridge_cell: np.ndarray         # (3, 3) float32 saddle/ridge decoy cell
    ridge_e_per_atom: float
    ridge_fmax: float


class InversePhysicalClimber:
    """GPU batched multi-mechanism physical climber from equilibrium anchors."""

    def __init__(
        self,
        evaluator: BatchedProphetEvaluator,
        alpha_core: float = 0.72,
        kappa_core: float = 50.0,
        seed: int = 42,
    ) -> None:
        self.evaluator = evaluator
        self.alpha_core = alpha_core
        self.kappa_core = kappa_core
        self.seed = seed
        self._call_counter = 0

    def _make_gen(self) -> torch.Generator:
        g = torch.Generator(device=self.evaluator.device)
        g.manual_seed(self.seed + 10007 * self._call_counter)
        self._call_counter += 1
        return g

    def climb_batch(
        self,
        anchors: Sequence[Dict[str, np.ndarray]],
        mode: int,
        gad_steps: int = 16,
        langevin_steps: int = 18,
        max_atoms_per_subbatch: int = 1600,
    ) -> List[ClimbedCrystalSample]:
        """Climb a batch of equilibrium anchors using specified mechanism `mode` in {0, 1, 2, 3},
        automatically splitting dense multi-atom batches so total atoms per GPU pass <= 1600."""
        if len(anchors) == 0:
            return []
        total_atoms = sum(int(len(a["atomic_numbers"])) for a in anchors)
        if len(anchors) > 1 and total_atoms > max_atoms_per_subbatch:
            combined: List[ClimbedCrystalSample] = []
            sub_anchors: List[Dict[str, np.ndarray]] = []
            sub_atoms = 0
            base_idx = 0
            for anc in anchors:
                na = int(len(anc["atomic_numbers"]))
                if sub_anchors and (sub_atoms + na > max_atoms_per_subbatch):
                    part = self._climb_batch_single(
                        sub_anchors, mode=mode, gad_steps=gad_steps, langevin_steps=langevin_steps
                    )
                    for loc_i, item in enumerate(part):
                        item.anchor_index = base_idx + loc_i
                    combined.extend(part)
                    base_idx += len(sub_anchors)
                    sub_anchors = []
                    sub_atoms = 0
                sub_anchors.append(anc)
                sub_atoms += na
            if sub_anchors:
                part = self._climb_batch_single(
                    sub_anchors, mode=mode, gad_steps=gad_steps, langevin_steps=langevin_steps
                )
                for loc_i, item in enumerate(part):
                    item.anchor_index = base_idx + loc_i
                combined.extend(part)
            return combined
        return self._climb_batch_single(anchors, mode=mode, gad_steps=gad_steps, langevin_steps=langevin_steps)

    def _climb_batch_single(
        self,
        anchors: Sequence[Dict[str, np.ndarray]],
        mode: int,
        gad_steps: int = 16,
        langevin_steps: int = 18,
    ) -> List[ClimbedCrystalSample]:
        if len(anchors) == 0:
            return []
        device = self.evaluator.device
        gen = self._make_gen()
        B = len(anchors)

        z_list = [np.asarray(a["atomic_numbers"], dtype=np.int64) for a in anchors]
        f_list = [np.mod(np.asarray(a["frac_coords"], dtype=np.float32), 1.0) for a in anchors]
        c_list = [np.asarray(a["cell"], dtype=np.float32) for a in anchors]

        n_node = torch.tensor([len(z) for z in z_list], dtype=torch.long, device=device)
        batch = torch.repeat_interleave(torch.arange(B, device=device), n_node)
        offsets = torch.zeros((B + 1,), dtype=torch.long, device=device)
        offsets[1:] = torch.cumsum(n_node, dim=0)

        z_t = torch.cat([torch.from_numpy(z).to(device) for z in z_list], dim=0)
        sp_t = self.evaluator.z_to_species(z_t)
        frac = torch.cat([torch.from_numpy(f).to(device) for f in f_list], dim=0)
        cell = torch.stack([torch.from_numpy(c).to(device) for c in c_list], dim=0)

        # Evaluate anchor baseline energy per atom if not provided
        pos_init = torch.bmm(frac.unsqueeze(1), cell[batch]).squeeze(1)
        _, e_anchor_pa, _, _ = self.evaluator.evaluate(sp_t, pos_init, cell, batch, n_node)

        # Track best saddle/ridge candidate per graph along climb
        ridge_frac = frac.clone()
        ridge_cell = cell.clone()
        ridge_e_pa = e_anchor_pa.clone()
        ridge_fmax = torch.zeros((B,), dtype=torch.float32, device=device)
        has_ridge = torch.zeros((B,), dtype=torch.bool, device=device)

        if mode == 0:
            # --- Mode 0: Soft-Mode Gentlest Ascent Dynamics (GAD) on Prophet's C^2 PES ---
            sigma_0 = sample_voigt_log_strain(B, sigma_iso=0.025, sigma_dev=0.02, max_frob=0.12, generator=gen, device=device)
            cand_cell = torch.bmm(cell, sym_matrix_exp(sigma_0))
            ok_ang = check_cell_angles_ok(cand_cell)
            cell = torch.where(ok_ang.view(B, 1, 1), cand_cell, cell)

            # Zero-CoM random unit soft-mode vector n_vec per graph + initial symmetry-breaking kick
            n_vec = torch.randn(frac.shape, generator=gen, device=device)
            n_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), n_vec)
            n_vec = n_vec - (n_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
            n_norm_b = torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(n_vec * n_vec, dim=-1)).sqrt().clamp(min=1e-8)
            n_vec = n_vec / n_norm_b[batch].unsqueeze(-1)

            kick_amp = (0.04 + 0.04 * torch.rand((B,), generator=gen, device=device)) * torch.sqrt(n_node.float())
            dr_0 = kick_amp[batch].unsqueeze(-1) * n_vec
            inv_c = torch.linalg.inv(cell.double()).to(frac.dtype)
            frac = torch.remainder(frac + torch.bmm(dr_0.unsqueeze(1), inv_c[batch]).squeeze(1), 1.0)
            frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=self.alpha_core)

            # Log-uniform target excitation energy in [0.04, 0.55] eV/atom
            u_rand = torch.rand((B,), generator=gen, device=device)
            de_target = 0.04 * ((0.55 / 0.04) ** u_rand)
            active_climb = torch.ones((B,), dtype=torch.bool, device=device)
            eps_fd = 1e-2

            for _ in range(gad_steps):
                if not bool(torch.any(active_climb).item()):
                    break
                pos = torch.bmm(frac.unsqueeze(1), cell[batch]).squeeze(1)
                ei, sh, ne = build_pbc_radius_graph_gpu(pos, cell, batch, cutoff=self.evaluator.cutoff, num_graphs=B)
                _, e_pa, forces, _ = self.evaluator.evaluate(sp_t, pos, cell, batch, n_node, ei, sh, ne)
                _, f_core, _ = compute_quartic_core_guard(z_t, pos, cell, batch, alpha_core=self.alpha_core + 0.03, kappa_core=self.kappa_core)

                # Finite-difference Hessian-vector product H n = -(F(r + eps*n) - F(r)) / eps
                pos_pert = pos + eps_fd * n_vec
                _, _, forces_pert, _ = self.evaluator.evaluate(sp_t, pos_pert, cell, batch, n_node, ei, sh, ne)
                hn = -(forces_pert - forces) / eps_fd
                hn_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), hn)
                hn = hn - (hn_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]

                # Rotate n_vec toward lowest-curvature soft mode: dn = -(I - n n^T) H n
                n_dot_hn = torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(n_vec * hn, dim=-1))
                dn = -(hn - n_dot_hn[batch].unsqueeze(-1) * n_vec)
                n_vec = n_vec + 0.15 * dn
                n_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), n_vec)
                n_vec = n_vec - (n_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
                n_norm_b = torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(n_vec * n_vec, dim=-1)).sqrt().clamp(min=1e-8)
                n_vec = n_vec / n_norm_b[batch].unsqueeze(-1)

                # GAD vector field: g_GAD = +F_tot - 2 <F_tot, n> n? Wait:
                # Potential gradient is grad E = -F. GAD ascends along n (+grad_n E = -(F.n) n)
                # while descending orthogonal stiff modes (-grad_perp E = +F - (F.n) n):
                # => g_GAD = F - 2 * <F, n> * n + F_core!
                # Check: <g_GAD, n> = <F, n> - 2 <F, n> = -<F, n> = +<grad E, n> (ASCENDS E along n!)
                #        g_GAD_perp = +F_perp (DESCENDS E along stiff orthogonal bond-compression modes!)
                f_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), forces)
                f_zc = forces - (f_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
                f_dot_n = torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(f_zc * n_vec, dim=-1))
                # Ensure upward push along n even when |<F, n>| is tiny near equilibrium/saddle
                up_proj = -f_dot_n
                boost = torch.where(up_proj >= 0, up_proj.clamp(min=0.35), up_proj.clamp(max=-0.35))
                g_gad = (f_zc - f_dot_n[batch].unsqueeze(-1) * n_vec) + boost[batch].unsqueeze(-1) * n_vec + f_core

                # Track highest-energy ridge/saddle state along climb
                f_norms = torch.linalg.norm(f_zc, dim=-1)
                fmax_cur = torch.zeros((B,), device=device).scatter_reduce_(0, batch, f_norms, reduce="amax", include_self=False)
                de_cur = e_pa - e_anchor_pa
                better_ridge = (de_cur > 0.015) & (e_pa > ridge_e_pa)
                if torch.any(better_ridge):
                    has_ridge = has_ridge | better_ridge
                    ridge_e_pa = torch.where(better_ridge, e_pa, ridge_e_pa)
                    ridge_fmax = torch.where(better_ridge, fmax_cur, ridge_fmax)
                    ridge_cell = torch.where(better_ridge.view(B, 1, 1), cell, ridge_cell)
                    b_mask_atom = better_ridge[batch].unsqueeze(-1)
                    ridge_frac = torch.where(b_mask_atom, frac, ridge_frac)

                active_climb = active_climb & (de_cur < de_target)
                step_cart = 0.035 * g_gad
                max_st = torch.zeros((B,), device=device).scatter_reduce_(
                    0, batch, torch.linalg.norm(step_cart, dim=-1), reduce="amax", include_self=False
                ).clamp(min=1e-8)
                clip_st = torch.clamp(0.06 / max_st, max=1.0)[batch].unsqueeze(-1)
                step_cart = step_cart * clip_st * active_climb[batch].unsqueeze(-1).to(pos.dtype)

                inv_c = torch.linalg.inv(cell.double()).to(pos.dtype)
                df = torch.bmm(step_cart.unsqueeze(1), inv_c[batch]).squeeze(1)
                df_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df)
                df = df - (df_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
                frac = torch.remainder(frac + df, 1.0)

            frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=self.alpha_core)
            ridge_frac, ridge_cell = enforce_hard_core_guard(z_t, ridge_frac, ridge_cell, batch, n_node, alpha_core=self.alpha_core)

        elif mode == 1:
            # --- Mode 1: High-T (500K - 3000K) BAOAB Langevin Burst + Voigt Symmetric Log-Strain ---
            sigma_0 = sample_voigt_log_strain(B, sigma_iso=0.045, sigma_dev=0.03, max_frob=0.22, generator=gen, device=device)
            cand_cell = torch.bmm(cell, sym_matrix_exp(sigma_0))
            cell = torch.where(check_cell_angles_ok(cand_cell).view(B, 1, 1), cand_cell, cell)
            frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=self.alpha_core)

            temp_k = 500.0 * ((3000.0 / 500.0) ** torch.rand((B,), generator=gen, device=device))  # (B,)
            masses = get_masses_tensor(device)[z_t]  # (N_tot,) amu
            # Thermal velocity std in A/fs: sqrt(k_B T / m * EV_PER_AMU_A_TO_A_FS2)
            v_std = torch.sqrt(KB_EV_PER_K * temp_k[batch] / masses * EV_PER_AMU_A_TO_A_FS2).unsqueeze(-1)
            vel = torch.randn(frac.shape, generator=gen, device=device) * v_std
            # Mass-weighted zero-CoM momentum
            p_tot = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), masses.unsqueeze(-1) * vel)
            m_tot = torch.zeros((B,), device=device).scatter_add_(0, batch, masses).clamp(min=1.0)
            vel = vel - (p_tot / m_tot.unsqueeze(-1))[batch]

            dt_fs = 1.5
            gamma_fs = 0.05
            c1 = float(np.exp(-gamma_fs * dt_fs))
            c2 = float(np.sqrt(max(1.0 - c1 * c1, 0.0)))

            pos = torch.bmm(frac.unsqueeze(1), cell[batch]).squeeze(1)
            _, e_pa, forces, _ = self.evaluator.evaluate(sp_t, pos, cell, batch, n_node)
            _, f_core, _ = compute_quartic_core_guard(z_t, pos, cell, batch, alpha_core=self.alpha_core + 0.03, kappa_core=self.kappa_core)
            acc = ((forces + f_core) / masses.unsqueeze(-1)) * EV_PER_AMU_A_TO_A_FS2

            for _ in range(langevin_steps):
                # B-A-O-A-B step
                vel = vel + 0.5 * dt_fs * acc
                dr1 = 0.5 * dt_fs * vel
                eta = torch.randn(frac.shape, generator=gen, device=device)
                vel = c1 * vel + c2 * v_std * eta
                p_tot = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), masses.unsqueeze(-1) * vel)
                vel = vel - (p_tot / m_tot.unsqueeze(-1))[batch]
                dr_tot = torch.clamp(dr1 + 0.5 * dt_fs * vel, min=-0.12, max=0.12)

                inv_c = torch.linalg.inv(cell.double()).to(frac.dtype)
                df = torch.bmm(dr_tot.unsqueeze(1), inv_c[batch]).squeeze(1)
                df_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df)
                df = df - (df_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
                frac = torch.remainder(frac + df, 1.0)

                pos = torch.bmm(frac.unsqueeze(1), cell[batch]).squeeze(1)
                _, e_pa, forces, _ = self.evaluator.evaluate(sp_t, pos, cell, batch, n_node)
                _, f_core, _ = compute_quartic_core_guard(z_t, pos, cell, batch, alpha_core=self.alpha_core + 0.03, kappa_core=self.kappa_core)
                acc = ((forces + f_core) / masses.unsqueeze(-1)) * EV_PER_AMU_A_TO_A_FS2

                f_norms = torch.linalg.norm(forces, dim=-1)
                fmax_cur = torch.zeros((B,), device=device).scatter_reduce_(0, batch, f_norms, reduce="amax", include_self=False)
                better = ((e_pa - e_anchor_pa) > 0.03) & (e_pa > ridge_e_pa)
                if torch.any(better):
                    has_ridge = has_ridge | better
                    ridge_e_pa = torch.where(better, e_pa, ridge_e_pa)
                    ridge_fmax = torch.where(better, fmax_cur, ridge_fmax)
                    ridge_cell = torch.where(better.view(B, 1, 1), cell, ridge_cell)
                    ridge_frac = torch.where(better[batch].unsqueeze(-1), frac, ridge_frac)

            frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=self.alpha_core)
            ridge_frac, ridge_cell = enforce_hard_core_guard(z_t, ridge_frac, ridge_cell, batch, n_node, alpha_core=self.alpha_core)

        elif mode == 2:
            # --- Mode 2: Wyckoff-Preserving Pure Symmetric Lattice Strain Bridge (C1) ---
            sigma_0 = sample_voigt_log_strain(B, sigma_iso=0.055, sigma_dev=0.04, max_frob=0.26, generator=gen, device=device)
            # Ensure non-trivial strain norm >= 0.015
            frob = torch.linalg.norm(sigma_0.reshape(B, -1), dim=-1, keepdim=True).unsqueeze(-1)
            tiny = frob < 0.015
            eye = torch.eye(3, device=device).unsqueeze(0)
            sigma_0 = torch.where(tiny, 0.025 * eye, sigma_0)
            cand_cell = torch.bmm(cell, sym_matrix_exp(sigma_0))
            cell = torch.where(check_cell_angles_ok(cand_cell).view(B, 1, 1), cand_cell, cell)
            # Preserve exact fractional Wyckoff coordinates (preserve_frac_exact=True)
            frac, cell = enforce_hard_core_guard(
                z_t, frac, cell, batch, n_node, alpha_core=self.alpha_core, preserve_frac_exact=True
            )

        elif mode == 3:
            # --- Mode 3: Metric-Aware Cartesian Zero-CoM Rattle + Strain CSP Bridge (C2) ---
            sigma_0 = sample_voigt_log_strain(B, sigma_iso=0.05, sigma_dev=0.04, max_frob=0.28, generator=gen, device=device)
            cand_cell = torch.bmm(cell, sym_matrix_exp(sigma_0))
            cell = torch.where(check_cell_angles_ok(cand_cell).view(B, 1, 1), cand_cell, cell)

            sigma_cart = 0.02 * ((0.65 / 0.02) ** torch.rand((B,), generator=gen, device=device))
            dr = torch.randn(frac.shape, generator=gen, device=device) * sigma_cart[batch].unsqueeze(-1)
            dr_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), dr)
            dr = dr - (dr_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]

            inv_c = torch.linalg.inv(cell.double()).to(frac.dtype)
            df = torch.bmm(dr.unsqueeze(1), inv_c[batch]).squeeze(1)
            frac = torch.remainder(frac + df, 1.0)
            frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=self.alpha_core)
        else:
            raise ValueError(f"Unknown climb mode: {mode}")

        out: List[ClimbedCrystalSample] = []
        for b in range(B):
            sl = slice(int(offsets[b].item()), int(offsets[b + 1].item()))
            out.append(
                ClimbedCrystalSample(
                    anchor_index=b,
                    climb_mode=int(mode),
                    atomic_numbers=z_list[b].copy(),
                    frac_0=frac[sl].detach().cpu().numpy().astype(np.float32),
                    cell_0=cell[b].detach().cpu().numpy().astype(np.float32),
                    has_ridge=bool(has_ridge[b].item()),
                    ridge_frac=ridge_frac[sl].detach().cpu().numpy().astype(np.float32),
                    ridge_cell=ridge_cell[b].detach().cpu().numpy().astype(np.float32),
                    ridge_e_per_atom=float(ridge_e_pa[b].item()),
                    ridge_fmax=float(ridge_fmax[b].item()),
                )
            )
        return out
