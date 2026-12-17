"""Isolated V2.6 Heavy-Tail Shear & Sublattice Ionic-Shock Trajectory Dataset.

Subclasses TrajectoryLMDBDataset without modifying prophet_flow/data/trajectory_lmdb.py:
  1. Breaks the ||Sigma_dev||_F <= 0.065 shear ceiling with 30% heavy-tail
     LogUniform(0.065, 0.30) deviatoric strain (exact spectral matrix exp via eigh);
  2. Injects single-sublattice local ionic-radius breathing shocks + alpha_core = 0.66
     to faithfully match WBM elemental-substitution local short-bond clashes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from prophet_flow.data.trajectory_lmdb import (
    _COV_RADII_A,
    MultiLMDBTrajectoryDataset,
    TrajectoryLMDBDataset,
    _project_pbc_core_guard_fast,
    _zero_com_align_frac0_to_frac1,
)


def _exact_sym_matrix_exp_3x3(sym_mat: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Exact spectral exp(scale * sym_mat) for 3x3 symmetric matrices (valid for arbitrary shear)."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (sym_mat + sym_mat.T))
    exp_vals = np.exp(np.clip(scale * eigvals, -2.0, 2.0))
    out = (eigvecs * exp_vals[None, :]) @ eigvecs.T
    return 0.5 * (out + out.T)


def _apply_sublattice_ionic_radius_shock(
    frac_base: np.ndarray,
    cell_0: np.ndarray,
    inv_cell_0: np.ndarray,
    z_arr: np.ndarray,
    rng: np.random.Generator,
    shock_amp_A: float,
    multi_sublattice_prob: float = 0.0,
) -> np.ndarray:
    """Simulates localized ionic-radius expansion/contraction across 1..3 substituted sublattices (retaining host reference)."""
    n = len(z_arr)
    if n <= 1:
        return frac_base.copy()

    uniq_z, counts = np.unique(z_arr, return_counts=True)
    order = np.argsort(counts)
    # Require >= 3 distinct elements for multi-sublattice shock and retain >= 1 host sublattice to prevent binary cancellation
    if len(uniq_z) >= 3 and float(rng.random()) < multi_sublattice_prob:
        k_sub = min(len(uniq_z) - 1, int(rng.choice([2, 3], p=[0.60, 0.40])))
        chosen_zs = uniq_z[order[:k_sub]] if float(rng.random()) < 0.70 else rng.choice(uniq_z, size=k_sub, replace=False)
    else:
        chosen_zs = np.array([uniq_z[order[0]] if float(rng.random()) < 0.75 else rng.choice(uniq_z)], dtype=uniq_z.dtype)

    scale_k = 1.0 / np.sqrt(float(max(1, len(chosen_zs))))
    disp_cart = np.zeros((n, 3), dtype=np.float64)

    for z_val in chosen_zs:
        centers = np.where(z_arr == z_val)[0]
        if len(centers) == n:
            centers = np.array([int(rng.integers(0, n))], dtype=np.int64)
        sign = 1.0 if float(rng.random()) < 0.65 else -1.0
        amp_k = sign * shock_amp_A * scale_k
        for c_idx in centers:
            df = (frac_base - frac_base[c_idx : c_idx + 1] + 0.5) % 1.0 - 0.5
            dr = df @ cell_0
            dist = np.linalg.norm(dr, axis=-1, keepdims=True)
            mask = (dist[:, 0] > 0.4) & (dist[:, 0] < 3.6)
            if np.any(mask):
                unit_dir = dr[mask] / np.maximum(dist[mask], 1e-6)
                decay = np.exp(-(((dist[mask, 0] - 2.0) / 0.85) ** 2))[:, None]
                disp_cart[mask] += amp_k * decay * unit_dir

    # O(3)-equivariant radial soft-cap against multi-center constructive interference in anion-rich supercells
    max_atom_disp = 1.40 * float(shock_amp_A)
    if max_atom_disp > 0.0:
        atom_norms = np.linalg.norm(disp_cart, axis=-1, keepdims=True)
        cap_scale = np.minimum(1.0, max_atom_disp / np.maximum(atom_norms, 1e-12))
        disp_cart *= cap_scale

    disp_cart -= np.mean(disp_cart, axis=0, keepdims=True)
    return frac_base + (disp_cart @ inv_cell_0)


def synthesize_v26_heavy_tail_static_sample(
    rec: Dict[str, Any],
    role: str,
    rng: np.random.Generator,
    fixed_point_prob: float = 0.0,
    heavy_tail_shear_prob: float = 0.30,
    sublattice_shock_prob: float = 0.45,
    multi_sublattice_prob: float = 0.0,
    alpha_core: float = 0.66,
) -> Dict[str, Any]:
    """V2.6 WBM-aligned heavy-tail shear + local sublattice ionic-shock OTF synthesizer."""
    z_arr = rec["atomic_numbers"]
    sp_arr = rec["species"]
    n = int(rec["num_atoms"])

    frac_1 = np.asarray(rec["frac_1"], dtype=np.float32).copy()
    cell_1 = np.asarray(rec["cell_1"], dtype=np.float32).copy()
    cell_1_f64 = cell_1.astype(np.float64)
    if np.linalg.det(cell_1_f64) < 0.0:
        cell_1_f64 = -cell_1_f64

    if role == "any" and fixed_point_prob > 0.0 and float(rng.random()) < fixed_point_prob:
        role = "fixed_point"

    if role == "fixed_point":
        return {
            "species": torch.from_numpy(sp_arr).long(),
            "atomic_numbers": torch.from_numpy(z_arr).long(),
            "frac_t": torch.from_numpy(frac_1.copy()).float(),
            "cell_t": torch.from_numpy(cell_1.copy()).float(),
            "lam": 1.0,
            "t": 1.0,
            "d": 0.0,
            "frac_target_step": torch.from_numpy(frac_1.copy()).float(),
            "cell_target_step": torch.from_numpy(cell_1.copy()).float(),
            "frac_1": torch.from_numpy(frac_1).float(),
            "cell_1": torch.from_numpy(cell_1).float(),
            "e_t": float("nan"),
            "e_1": float("nan"),
            "e_ridge": 0.0,
            "e_decoy": 0.0,
            "has_ridge": False,
            "has_decoy": False,
            "s_phys": 1.0,
            "basin_id": int(rec["basin_id"]),
            "composition_id": int(rec["composition_id"]),
            "is_saddle_or_ridge": False,
            "is_fixed_point": True,
            "is_tunneled": False,
            "is_static_inverse": True,
            "is_dft_spliced": False,
            "forces_t": torch.zeros((n, 3), dtype=torch.float32),
            "stress_t": torch.zeros((3, 3), dtype=torch.float32),
            "forces_1": torch.full((n, 3), float("nan"), dtype=torch.float32),
            "stress_1": torch.full((3, 3), float("nan"), dtype=torch.float32),
        }

    is_near = role.startswith("near_basin")
    is_heavy_tail = (not is_near) and (float(rng.random()) < heavy_tail_shear_prob)

    if is_near:
        iso_sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        iso_delta = iso_sign * float(rng.uniform(0.012, 0.055))
        shear_amp = float(rng.uniform(0.005, 0.035))
        disp_rmsd = float(rng.uniform(0.025, 0.120))
    elif is_heavy_tail:
        iso_sign = -1.0 if float(rng.random()) < 0.55 else 1.0
        iso_mag = float(np.exp(rng.uniform(np.log(0.055), np.log(0.185))))
        iso_delta = float(np.clip(iso_sign * iso_mag, -0.165, 0.210))
        shear_amp = float(np.exp(rng.uniform(np.log(0.065), np.log(0.300))))
        disp_rmsd = float(rng.uniform(0.140, 0.460))
    else:
        iso_sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        iso_delta = iso_sign * float(rng.uniform(0.035, 0.145))
        shear_amp = float(rng.uniform(0.020, 0.065))
        disp_rmsd = float(rng.uniform(0.100, 0.360))

    raw_s = rng.standard_normal((3, 3))
    sym_s = 0.5 * (raw_s + raw_s.T)
    sym_s -= (np.trace(sym_s) / 3.0) * np.eye(3)
    s_norm = float(np.linalg.norm(sym_s))
    if s_norm > 1e-8:
        sym_s = sym_s * (shear_amp / s_norm)
    else:
        sym_s = np.diag([shear_amp, -0.5 * shear_amp, -0.5 * shear_amp]) * (1.0 / np.sqrt(1.5))

    exp_s = _exact_sym_matrix_exp_3x3(sym_s, scale=1.0)
    stretch_0 = (1.0 + iso_delta) * exp_s
    strain_frob = float(np.sqrt(3.0 * (np.log(1.0 + iso_delta) ** 2) + np.sum(sym_s * sym_s)))
    cell_0_f64 = cell_1_f64 @ stretch_0
    cell_0 = cell_0_f64.astype(np.float32)
    inv_cell_0 = np.linalg.inv(cell_0_f64)

    if n > 1:
        f_base = frac_1.astype(np.float64)
        if float(rng.random()) < sublattice_shock_prob:
            shock_amp = float(rng.uniform(0.08, 0.28 if is_heavy_tail else 0.18))
            f_base = _apply_sublattice_ionic_radius_shock(
                frac_base=f_base,
                cell_0=cell_0_f64,
                inv_cell_0=inv_cell_0,
                z_arr=z_arr,
                rng=rng,
                shock_amp_A=shock_amp,
                multi_sublattice_prob=multi_sublattice_prob,
            )
        u_cart = rng.standard_normal((n, 3))
        u_cart -= np.mean(u_cart, axis=0, keepdims=True)
        cur_rms = float(np.sqrt(np.mean(np.sum(u_cart * u_cart, axis=-1))))
        if cur_rms > 1e-8:
            u_cart *= disp_rmsd / cur_rms
        f_init = f_base + (u_cart @ inv_cell_0)
    else:
        f_init = frac_1.astype(np.float64).copy()

    radii = _COV_RADII_A[np.clip(z_arr, 0, len(_COV_RADII_A) - 1)]
    f_proj = _project_pbc_core_guard_fast(
        f_init=f_init,
        cell=cell_0_f64,
        inv_cell=inv_cell_0,
        radii=radii,
        alpha_core=alpha_core,
        max_iters=4,
    )
    frac_0 = _zero_com_align_frac0_to_frac1(f_proj, frac_1)

    df_0 = (frac_0.astype(np.float64) - frac_1.astype(np.float64) + 0.5) % 1.0 - 0.5
    if n > 1:
        df_0 -= np.mean(df_0, axis=0, keepdims=True)

    is_1step_role = role.endswith("1step") or (role == "one_step")
    if is_1step_role:
        t_val = 0.0
        d_val = 1.0
        lam_val = 1.0
        frac_t_out = frac_0
        cell_t_out = cell_0
        frac_step_out = frac_1.copy()
        cell_step_out = cell_1.copy()
    else:
        if float(rng.random()) < 0.50:
            t_val = 0.0 if float(rng.random()) < 0.60 else float(rng.uniform(0.0, 0.45))
            lam_val = 0.5
            d_val = 0.5 * (1.0 - t_val)
        else:
            t_val = float(rng.uniform(0.15, 0.70))
            lam_val = 1.0
            d_val = 1.0 - t_val

        alpha_t = 1.0 - t_val
        if abs(alpha_t - 1.0) < 1e-7:
            frac_t_out = frac_0
            cell_t_out = cell_0
        else:
            exp_a_t = _exact_sym_matrix_exp_3x3(sym_s, scale=alpha_t)
            stretch_t = ((1.0 + iso_delta) ** alpha_t) * exp_a_t
            cell_t_out = (cell_1_f64 @ stretch_t).astype(np.float32)
            frac_t_out = np.mod(frac_1.astype(np.float64) + alpha_t * df_0, 1.0).astype(np.float32)

        u_next = min(1.0, t_val + d_val)
        alpha_next = 1.0 - u_next
        if alpha_next < 1e-7:
            frac_step_out = frac_1.copy()
            cell_step_out = cell_1.copy()
        else:
            exp_a_n = _exact_sym_matrix_exp_3x3(sym_s, scale=alpha_next)
            stretch_n = ((1.0 + iso_delta) ** alpha_next) * exp_a_n
            cell_step_out = (cell_1_f64 @ stretch_n).astype(np.float32)
            frac_step_out = np.mod(frac_1.astype(np.float64) + alpha_next * df_0, 1.0).astype(np.float32)

    rem_frac = 1.0 - t_val
    actual_disp_rmsd = float(np.sqrt(np.mean(np.sum((df_0 @ cell_0_f64) ** 2, axis=-1)))) if n > 1 else 0.0
    e_proxy = 0.85 * ((actual_disp_rmsd * rem_frac) ** 2) + 1.40 * ((strain_frob * rem_frac) ** 2)
    s_phys = float(1.0 - np.clip(e_proxy / 0.25, 0.04 if is_near else 0.18, 0.96))

    return {
        "species": torch.from_numpy(sp_arr).long(),
        "atomic_numbers": torch.from_numpy(z_arr).long(),
        "frac_t": torch.from_numpy(frac_t_out).float(),
        "cell_t": torch.from_numpy(cell_t_out).float(),
        "lam": float(lam_val),
        "t": float(t_val),
        "d": float(d_val),
        "frac_target_step": torch.from_numpy(frac_step_out).float(),
        "cell_target_step": torch.from_numpy(cell_step_out).float(),
        "frac_1": torch.from_numpy(frac_1).float(),
        "cell_1": torch.from_numpy(cell_1).float(),
        "e_t": float("nan"),
        "e_1": float("nan"),
        "e_ridge": 0.0,
        "e_decoy": 0.0,
        "has_ridge": False,
        "has_decoy": False,
        "s_phys": s_phys,
        "basin_id": int(rec["basin_id"]),
        "composition_id": int(rec["composition_id"]),
        "is_saddle_or_ridge": False,
        "is_fixed_point": False,
        "is_tunneled": False,
        "is_static_inverse": True,
        "is_dft_spliced": False,
        "forces_t": torch.zeros((n, 3), dtype=torch.float32),
        "stress_t": torch.zeros((3, 3), dtype=torch.float32),
        "forces_1": torch.full((n, 3), float("nan"), dtype=torch.float32),
        "stress_1": torch.full((3, 3), float("nan"), dtype=torch.float32),
    }


class V26HeavyTailTrajectoryDataset(TrajectoryLMDBDataset):
    """Isolated V2.6 subclass overriding static OTF perturbations with heavy-tail shear & ionic shocks."""

    def __init__(
        self,
        db_dir: Union[str, Path],
        indices: Optional[Sequence[int]] = None,
        fixed_point_prob: float = 0.0,
        one_step_prob: float = 0.55,
        ridge_prob: float = 0.06,
        dyadic_levels: Sequence[int] = (1, 2, 4, 8, 16),
        heavy_tail_shear_prob: float = 0.30,
        sublattice_shock_prob: float = 0.45,
        multi_sublattice_prob: float = 0.0,
        static_alpha_core: float = 0.66,
        seed: int = 42,
    ) -> None:
        super().__init__(
            db_dir=db_dir,
            indices=indices,
            fixed_point_prob=fixed_point_prob,
            one_step_prob=one_step_prob,
            ridge_prob=ridge_prob,
            dyadic_levels=dyadic_levels,
            seed=seed,
        )
        self.heavy_tail_shear_prob = float(heavy_tail_shear_prob)
        self.sublattice_shock_prob = float(sublattice_shock_prob)
        self.multi_sublattice_prob = float(multi_sublattice_prob)
        self.static_alpha_core = float(static_alpha_core)

    def __getitem__(self, spec: Union[int, Tuple[int, str]]) -> Dict[str, Any]:
        if isinstance(spec, tuple):
            pos, role = int(spec[0]), str(spec[1])
        else:
            pos, role = int(spec), "any"

        rec = self.read_raw_record(pos)
        if bool(rec.get("is_static_equilibrium", False)):
            cur_pid = os.getpid()
            if self._rng is None or self._rng_pid != cur_pid:
                worker_info = torch.utils.data.get_worker_info()
                w_seed = 0 if worker_info is None else (worker_info.id + 1) * 1_000_003
                mix = (self.seed + w_seed + cur_pid * 7919 + int(torch.randint(0, 2**30, (1,)).item())) % (2**32 - 1)
                self._rng = np.random.default_rng(mix)
                self._rng_pid = cur_pid
            return synthesize_v26_heavy_tail_static_sample(
                rec=rec,
                role=role,
                rng=self._rng,
                fixed_point_prob=self.fixed_point_prob,
                heavy_tail_shear_prob=self.heavy_tail_shear_prob,
                sublattice_shock_prob=self.sublattice_shock_prob,
                multi_sublattice_prob=self.multi_sublattice_prob,
                alpha_core=self.static_alpha_core,
            )

        return super().__getitem__(spec)


def build_v26_trajectory_dataset(
    db_dirs: Union[str, Path, Sequence[Union[str, Path]]],
    fixed_point_prob: float = 0.0,
    one_step_prob: float = 0.55,
    ridge_prob: float = 0.06,
    dyadic_levels: Sequence[int] = (1, 2, 4, 8, 16),
    heavy_tail_shear_prob: float = 0.30,
    sublattice_shock_prob: float = 0.45,
    multi_sublattice_prob: float = 0.0,
    static_alpha_core: float = 0.66,
    seed: int = 42,
) -> Union[V26HeavyTailTrajectoryDataset, MultiLMDBTrajectoryDataset]:
    """Builds single or multi-LMDB V2.6 Heavy-Tail dataset."""
    if isinstance(db_dirs, (str, Path)):
        paths = [Path(p.strip()) for p in str(db_dirs).split(",") if p.strip()]
    else:
        paths = [Path(p) for p in db_dirs]

    if not paths:
        raise ValueError("No LMDB directories provided to build_v26_trajectory_dataset")

    children = [
        V26HeavyTailTrajectoryDataset(
            db_dir=p,
            fixed_point_prob=fixed_point_prob,
            one_step_prob=one_step_prob,
            ridge_prob=ridge_prob,
            dyadic_levels=dyadic_levels,
            heavy_tail_shear_prob=heavy_tail_shear_prob,
            sublattice_shock_prob=sublattice_shock_prob,
            multi_sublattice_prob=multi_sublattice_prob,
            static_alpha_core=static_alpha_core,
            seed=seed + i * 101,
        )
        for i, p in enumerate(paths)
    ]
    if len(children) == 1:
        return children[0]
    return MultiLMDBTrajectoryDataset(children)
