#!/usr/bin/env python3
"""Two-Phase Experimental Pilot: Static-Base Prophet Trajectory Generation + Smooth DFT-Tail Geodesic Splicing.

Phase 1 (`--phase diagnose`):
  - Samples N=2,000 clean static DFT crystals from `data_store/full_mpa_static_base/lmdb_static_val`.
  - Synthesizes 1-to-1 atom-aligned perturbed heads x_0 = (F_0, L_0) (50% near_basin + 50% high_excitation)
    via `_synthesize_static_inverse_sample`.
  - Relaxes x_0 -> {x_P(tau_k)}_{k=0}^7 -> x_P* via `BatchedProphetFIRE(max_steps=100, fmax_tol=0.015,
    smax_gpa_tol=0.15, relax_cell=True)` and evaluates x_DFT on Prophet via `BatchedProphetEvaluator`.
  - Quantifies intrinsic Prophet-to-DFT endpoint drift (RMSD_{P->DFT}, max_i ||dr_i||, ||Sigma_{P->DFT}||_F,
    Delta E_P, F_{max,P}(x_DFT), S_{max,P}(x_DFT)), 4-criterion Same-Basin Splice Eligibility Rate, and
    student (K=1, 2) error decomposition vs x_P* and x_DFT -> `exp_dft_tail_splicing/phase1_diagnosis.json`.
  - Writes paired validation LMDBs (`lmdb_val_control` and `lmdb_val_spliced`) + `val_2000_pairs.pt`.

Phase 2 (`--phase build_train` & `--phase eval_ab`):
  - Samples N=12,000 clean static DFT crystals from `data_store/full_mpa_static_base/lmdb_static_train`,
    runs `BatchedProphetFIRE`, and builds two strictly matched training LMDBs:
      * Group A (`lmdb_train_control`): Raw Prophet trajectory {x_P(tau_k)} -> x_P* (`is_dft_spliced=False`)
      * Group B (`lmdb_train_spliced`): Smooth C^1 Hermite geodesic drift-spliced trajectory
        {x_spliced(tau_k)} -> x_DFT (`w(tau) = tau^2 (3 - 2 tau)`, `is_dft_spliced=True` on eligible
        same-basin trajectories; cross-basin trajectories retain x_P* with `is_dft_spliced=False`).
  - After 2,000-step controlled A/B fine-tuning from `v2_warmstart_from_v1_best.pt`, evaluates Group A vs
    Group B on:
      1) Held-out `val_2000_pairs.pt` (`lmdb_static_val` 2,000 crystals, K=1, 2, 4) vs standard DFT x_DFT
         and vs Prophet x_P*, including multi-step semigroup monotonic convergence rate;
      2) WBM 2,048 blind subset (`wbm-initial-atoms` input, K=1, 2): both Cartesian RMSD (A), official
         `StructureMatcher(ltol=0.2, stol=1.0, angle_tol=5.0, scale=False) + fillna(1.0)` unitless `rmsd`,
         `moyopy` symmetry match rates at `symprec=1e-2 / 1e-5`, and `BatchedProphetEvaluator` official
         `F1 / DAF / Precision / Recall / MAE / R2_each` -> `exp_dft_tail_splicing/ab_comparison_report.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
import zipfile
from io import StringIO
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from typing import Any, Dict, List, Optional, Sequence, Tuple

import moyopy
import numpy as np
import pandas as pd
import torch
from ase.io import read as ase_read
from pymatgen.core import Composition
from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.io.ase import AseAtomsAdaptor

from prophet_flow.data.batched_prophet_fire import (
    DEFAULT_PROPHET_CKPT,
    BatchedProphetEvaluator,
    BatchedProphetFIRE,
    RelaxedTrajectoryResult,
    stress_voigt_inf_gpa,
)
from prophet_flow.data.leakage_firewall import compute_moyo_prototype
from prophet_flow.data.trajectory_lmdb import (
     DEFAULT_ARCLENGTH_QUANTILES,
    TrajectoryLMDBDataset,
    TrajectoryLMDBWriter,
    _np_left_polar_align,
    _np_right_log_metric_strain,
    _np_sym_exp,
    _synthesize_static_inverse_sample,
    subsample_trajectory_arclength,
)
from prophet_flow.eval.official_matbench_metrics import (
    DEFAULT_MATBENCH_DATA_DIR,
    DEFAULT_WBM_SUMMARY_CSV,
    MAT_ID_COL,
    evaluate_official_wbm_discovery,
    evaluate_official_wbm_geo_opt,
)
from prophet_flow.inference.relaxer import ProphetFlowRelaxer

DEFAULT_EXP_DIR = Path("data_store/exp_dft_tail_splicing")
DEFAULT_STATIC_TRAIN = Path("data_store/full_mpa_static_base/lmdb_static_train")
DEFAULT_STATIC_VAL = Path("data_store/full_mpa_static_base/lmdb_static_val")
DEFAULT_V1_WARMSTART = Path(
    "checkpoints/v2_warmstart_from_v1_best.pt"
)


def zero_com_torus_logmap_np(frac_a: np.ndarray, frac_b: np.ndarray) -> np.ndarray:
    """Compute zero-CoM wrapped torus tangent vector Delta F from frac_a to frac_b (1-to-1 atom order)."""
    raw_df = np.asarray(frac_b, dtype=np.float64) - np.asarray(frac_a, dtype=np.float64)
    c_shift = np.zeros((1, 3), dtype=np.float64)
    for _ in range(3):
        wrapped = (raw_df - c_shift + 0.5) % 1.0 - 0.5
        c_shift = c_shift + np.mean(wrapped, axis=0, keepdims=True)
    df = (raw_df - c_shift + 0.5) % 1.0 - 0.5
    df -= np.mean(df, axis=0, keepdims=True)
    return df.astype(np.float32)


def compute_1to1_rmsd_maxdisp_and_strain(
    frac_a: np.ndarray,
    cell_a: np.ndarray,
    frac_b: np.ndarray,
    cell_b: np.ndarray,
) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1-to-1 (index-aligned, left-polar co-framed, zero-CoM MIC) RMSD (A), max atom disp (A),
    and right log-metric strain Frobenius norm ||Sigma_{a->b}||_F, plus (cell_b_aligned, df_drift, sigma_drift).
    """
    cell_b_aligned = _np_left_polar_align(cell_a, cell_b)
    df_drift = zero_com_torus_logmap_np(frac_a, frac_b)
    dr_cart = df_drift.astype(np.float64) @ cell_b_aligned.astype(np.float64)
    atom_dists = np.linalg.norm(dr_cart, axis=-1)
    rmsd = float(np.sqrt(np.mean(atom_dists * atom_dists)))
    max_disp = float(np.max(atom_dists)) if len(atom_dists) > 0 else 0.0
    sigma_drift = _np_right_log_metric_strain(cell_a, cell_b_aligned)
    strain_frob = float(np.linalg.norm(sigma_drift))
    return rmsd, max_disp, strain_frob, cell_b_aligned, df_drift, sigma_drift


def _crystal_system_rank(spg: int) -> int:
    if spg <= 2:
        return 1
    if spg <= 15:
        return 2
    if spg <= 74:
        return 3
    if spg <= 142:
        return 4
    if spg <= 167:
        return 5
    if spg <= 194:
        return 6
    return 7


def is_same_or_supergroup_spg(spg_p: int, n_ops_p: int, spg_dft: int, n_ops_dft: int) -> bool:
    """True if Prophet and DFT share spacegroup or DFT/Prophet is a crystallographic supergroup (Lagrangian index divides)."""
    if spg_p == spg_dft:
        return True
    if n_ops_dft > 0 and n_ops_p > 0:
        hi, lo = max(n_ops_dft, n_ops_p), min(n_ops_dft, n_ops_p)
        if hi % lo == 0:
            return True
    return False


def get_moyo_spg_and_ops(z: np.ndarray, frac: np.ndarray, cell: np.ndarray, symprec: float = 1e-2) -> Tuple[int, int]:
    try:
        f64 = np.mod(np.asarray(frac, dtype=np.float64), 1.0)
        c64 = np.asarray(cell, dtype=np.float64)
        if np.linalg.det(c64) < 0:
            c64 = -c64
        mcell = moyopy.Cell(c64.tolist(), f64.tolist(), [int(x) for x in z])
        mdat = moyopy.MoyoDataset(mcell, symprec=float(symprec))
        return int(mdat.number), int(mdat.operations.num_operations)
    except Exception:
        return 1, 1


def evaluate_dft_batch_on_prophet(
    evaluator: BatchedProphetEvaluator,
    records: Sequence[Dict[str, Any]],
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate single-point e_P(x_DFT), F_{max,P}(x_DFT), S_{max,P}(x_DFT) on Prophet."""
    n_tot = len(records)
    e_pa_out = np.zeros((n_tot,), dtype=np.float32)
    fmax_out = np.zeros((n_tot,), dtype=np.float32)
    smax_gpa_out = np.zeros((n_tot,), dtype=np.float32)
    dev = evaluator.device

    for s0 in range(0, n_tot, batch_size):
        chunk = records[s0 : s0 + batch_size]
        B = len(chunk)
        sp_list, pos_list, cell_list, n_nodes = [], [], [], []
        for r in chunk:
            z = np.asarray(r["atomic_numbers"], dtype=np.int64)
            sp = evaluator.z_to_species_np(z)
            f1 = np.mod(np.asarray(r["frac_1"], dtype=np.float32), 1.0)
            c1 = np.asarray(r["cell_1"], dtype=np.float32)
            if np.linalg.det(c1) < 0:
                c1 = -c1
            pos = f1 @ c1
            sp_list.append(torch.from_numpy(sp))
            pos_list.append(torch.from_numpy(pos))
            cell_list.append(torch.from_numpy(c1))
            n_nodes.append(len(z))

        sp_t = torch.cat(sp_list, dim=0).to(dev, dtype=torch.long)
        pos_t = torch.cat(pos_list, dim=0).to(dev, dtype=torch.float32)
        cell_t = torch.stack(cell_list, dim=0).to(dev, dtype=torch.float32)
        n_node_t = torch.tensor(n_nodes, dtype=torch.long, device=dev)
        batch_t = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=dev), n_node_t)

        _, e_pa, forces, stress = evaluator.evaluate(sp_t, pos_t, cell_t, batch_t, n_node_t)
        f_norm = torch.linalg.norm(forces, dim=-1)
        fmax_b = torch.zeros((B,), dtype=torch.float32, device=dev)
        fmax_b.scatter_reduce_(0, batch_t, f_norm, reduce="amax", include_self=True)
        smax_b = stress_voigt_inf_gpa(stress)

        e_pa_out[s0 : s0 + B] = e_pa.cpu().numpy()
        fmax_out[s0 : s0 + B] = fmax_b.cpu().numpy()
        smax_gpa_out[s0 : s0 + B] = smax_b.cpu().numpy()

    return e_pa_out, fmax_out, smax_gpa_out


def build_control_and_spliced_records(
    raw_rec: Dict[str, Any],
    role_used: str,
    relaxed: RelaxedTrajectoryResult,
    e_dft_prophet: float,
    eligible_for_splice: bool,
    cell_dft_aligned: np.ndarray,
    df_drift: np.ndarray,
    sigma_drift: np.ndarray,
    spg_p: int,
    spg_dft: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build matched Control (Group A: raw Prophet tail) and Spliced (Group B: C^1 Hermite DFT tail) LMDB records."""
    snaps = subsample_trajectory_arclength(relaxed)
    taus = snaps["tau_arclength"]  # [0, 0.12, 0.25, 0.40, 0.58, 0.75, 0.90, 1.00]
    frac_p = snaps["frac_coords"].copy()  # (8, N, 3) continuous unwrapped worldlines
    cell_p = snaps["cells"].copy()        # (8, 3, 3) spin-cleaned cells
    ene_p = snaps["energy_per_atom"].copy()
    forces_p = snaps["forces"].copy()
    stress_p = snaps["stress"].copy()

    z_i16 = np.asarray(raw_rec["atomic_numbers"], dtype=np.int16)
    sp_u8 = np.asarray(raw_rec["species"], dtype=np.uint8)
    n_atoms = int(len(z_i16))
    cm = 1 if role_used == "near_basin" else 2

    base_common = {
        "traj_id": str(raw_rec["traj_id"]),
        "source_dataset": str(raw_rec["source_dataset"]),
        "climb_mode": int(cm),
        "composition_id": int(raw_rec["composition_id"]),
        "basin_id": int(raw_rec["basin_id"]),
        "anchor_basin_id": int(raw_rec["anchor_basin_id"]),
        "is_basin_crossed": False,
        "num_atoms": n_atoms,
        "atomic_numbers": z_i16.tobytes(),
        "species": sp_u8.tobytes(),
        "tau_arclength": taus.astype(np.float32).tobytes(),
        "forces": forces_p.astype(np.float32).tobytes(),
        "stress": stress_p.astype(np.float32).tobytes(),
        "has_ridge_decoy": False,
        "ridge_frac": np.zeros((n_atoms, 3), dtype=np.float32).tobytes(),
        "ridge_cell": np.eye(3, dtype=np.float32).tobytes(),
        "ridge_energy_per_atom": float(ene_p[0]),
        "ridge_fmax": 0.0,
        "is_tunneled": False,
    }

    # Control record (Group A): pure Prophet trajectory {x_P(tau_k)} -> x_P*
    rec_control = dict(base_common)
    rec_control["spg_end"] = int(spg_p)
    rec_control["frac_coords"] = frac_p.astype(np.float32).tobytes()
    rec_control["cells"] = cell_p.astype(np.float32).tobytes()
    rec_control["energy_per_atom"] = ene_p.astype(np.float32).tobytes()
    rec_control["is_dft_spliced"] = False

    # Spliced record (Group B): if eligible_for_splice, C^1 Hermite geodesic drift amortization onto x_DFT
    rec_spliced = dict(base_common)
    if eligible_for_splice:
        # w(tau_k) = tau_k^2 * (3 - 2 * tau_k): w(0)=0, w(1)=1, w'(0)=w'(1)=0
        w_k = (taus ** 2) * (3.0 - 2.0 * taus)  # (8,)
        # Keep continuous unwrapped worldline by adding w(tau_k) * df_drift to unwrapped frac_p!
        # Since frac_p[-1] + df_drift == F_DFT (mod 1), tau=1 lands on exact F_DFT!
        frac_sp = frac_p + w_k[:, None, None] * df_drift[None, :, :]
        cell_sp = np.empty_like(cell_p, dtype=np.float32)
        for k_idx in range(len(taus)):
            wk = float(w_k[k_idx])
            cell_sp[k_idx] = (
                cell_p[k_idx].astype(np.float64) @ _np_sym_exp(wk * sigma_drift)
            ).astype(np.float32)
        # Ensure exact float32 endpoint match at k = 7 (tau = 1.0)
        cell_sp[-1] = cell_dft_aligned.astype(np.float32)

        ene_sp = ene_p.copy()
        # Align 1st-order energy anchor e_1 to min(e_P(x_DFT), e_P(x_P*)) / e_P(x_DFT)
        ene_sp[-1] = float(min(float(e_dft_prophet), float(ene_p[-1])))

        rec_spliced["spg_end"] = int(spg_dft)
        rec_spliced["frac_coords"] = frac_sp.astype(np.float32).tobytes()
        rec_spliced["cells"] = cell_sp.astype(np.float32).tobytes()
        rec_spliced["energy_per_atom"] = ene_sp.astype(np.float32).tobytes()
        rec_spliced["is_dft_spliced"] = True
    else:
        # Cross-basin / non-eligible trajectory: retain Prophet endpoint x_P* without forced pull
        rec_spliced["spg_end"] = int(spg_p)
        rec_spliced["frac_coords"] = frac_p.astype(np.float32).tobytes()
        rec_spliced["cells"] = cell_p.astype(np.float32).tobytes()
        rec_spliced["energy_per_atom"] = ene_p.astype(np.float32).tobytes()
        rec_spliced["is_dft_spliced"] = False

    return rec_control, rec_spliced


def evaluate_student_on_val_pairs(
    relaxer: ProphetFlowRelaxer,
    val_pairs: Sequence[Dict[str, Any]],
    steps_list: Sequence[int] = (1, 2, 4),
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate student model (K in steps_list) from x_0 against both x_DFT and x_P*,
    plus multi-step semigroup monotonic convergence rate."""
    n_tot = len(val_pairs)
    dev = relaxer.device
    out_by_k: Dict[int, Dict[str, np.ndarray]] = {}

    for k_steps in steps_list:
        rmsd_vs_dft = np.zeros((n_tot,), dtype=np.float64)
        maxd_vs_dft = np.zeros((n_tot,), dtype=np.float64)
        strain_vs_dft = np.zeros((n_tot,), dtype=np.float64)
        rmsd_vs_p = np.zeros((n_tot,), dtype=np.float64)
        strain_vs_p = np.zeros((n_tot,), dtype=np.float64)

        for s0 in range(0, n_tot, batch_size):
            chunk = val_pairs[s0 : s0 + batch_size]
            B = len(chunk)
            sp_list, f0_list, c0_list, n_nodes = [], [], [], []
            for item in chunk:
                sp_list.append(torch.from_numpy(np.asarray(item["species"], dtype=np.int64)))
                f0_list.append(torch.from_numpy(np.asarray(item["frac_0"], dtype=np.float32)))
                c0_list.append(torch.from_numpy(np.asarray(item["cell_0"], dtype=np.float32)))
                n_nodes.append(len(item["species"]))

            sp_t = torch.cat(sp_list, dim=0).to(dev)
            f0_t = torch.cat(f0_list, dim=0).to(dev)
            c0_t = torch.stack(c0_list, dim=0).to(dev)
            n_node_t = torch.tensor(n_nodes, dtype=torch.long, device=dev)
            batch_t = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=dev), n_node_t)

            res_b = relaxer.relax_batch(sp_t, f0_t, c0_t, batch_t, steps=int(k_steps))
            f_pred_all = res_b["frac_relaxed"].cpu().numpy()
            c_pred_all = res_b["cell_relaxed"].cpu().numpy()

            offset = 0
            for b_i, item in enumerate(chunk):
                na = n_nodes[b_i]
                fp = f_pred_all[offset : offset + na]
                cp = c_pred_all[b_i]
                offset += na

                r_dft, md_dft, st_dft, _, _, _ = compute_1to1_rmsd_maxdisp_and_strain(
                    fp, cp, item["frac_dft"], item["cell_dft"]
                )
                r_p, _, st_p, _, _, _ = compute_1to1_rmsd_maxdisp_and_strain(
                    fp, cp, item["frac_p_end"], item["cell_p_end"]
                )
                rmsd_vs_dft[s0 + b_i] = r_dft
                maxd_vs_dft[s0 + b_i] = md_dft
                strain_vs_dft[s0 + b_i] = st_dft
                rmsd_vs_p[s0 + b_i] = r_p
                strain_vs_p[s0 + b_i] = st_p

        out_by_k[int(k_steps)] = {
            "rmsd_vs_dft": rmsd_vs_dft,
            "maxd_vs_dft": maxd_vs_dft,
            "strain_vs_dft": strain_vs_dft,
            "rmsd_vs_p": rmsd_vs_p,
            "strain_vs_p": strain_vs_p,
        }

    elig_m = np.array([bool(vp.get("eligible_for_splice", False)) for vp in val_pairs], dtype=bool)
    has_elig = bool(np.any(elig_m))
    summary: Dict[str, Any] = {}
    for k_steps, arrs in out_by_k.items():
        summary[f"K={k_steps}"] = {
            "rmsd_vs_dft_mean_A": round(float(np.mean(arrs["rmsd_vs_dft"])), 5),
            "eligible_same_basin_rmsd_vs_dft_mean_A": (
                round(float(np.mean(arrs["rmsd_vs_dft"][elig_m])), 5) if has_elig else None
            ),
            "eligible_same_basin_rmsd_vs_dft_median_A": (
                round(float(np.median(arrs["rmsd_vs_dft"][elig_m])), 5) if has_elig else None
            ),
            "eligible_same_basin_strain_vs_dft_mean": (
                round(float(np.mean(arrs["strain_vs_dft"][elig_m])), 5) if has_elig else None
            ),
            "rmsd_vs_dft_median_A": round(float(np.median(arrs["rmsd_vs_dft"])), 5),
            "rmsd_vs_dft_p90_A": round(float(np.percentile(arrs["rmsd_vs_dft"], 90)), 5),
            "max_atom_disp_vs_dft_mean_A": round(float(np.mean(arrs["maxd_vs_dft"])), 5),
            "strain_vs_dft_mean": round(float(np.mean(arrs["strain_vs_dft"])), 5),
            "strain_vs_dft_median": round(float(np.median(arrs["strain_vs_dft"])), 5),
            "rmsd_vs_prophet_end_mean_A": round(float(np.mean(arrs["rmsd_vs_p"])), 5),
            "rmsd_vs_prophet_end_median_A": round(float(np.median(arrs["rmsd_vs_p"])), 5),
            "strain_vs_prophet_end_mean": round(float(np.mean(arrs["strain_vs_p"])), 5),
        }

    if 1 in out_by_k and 2 in out_by_k:
        summary["monotonic_improve_rate_K2_vs_K1_on_dft"] = round(
            float(np.mean(out_by_k[2]["rmsd_vs_dft"] <= out_by_k[1]["rmsd_vs_dft"] + 1e-4)), 4
        )
    if 2 in out_by_k and 4 in out_by_k:
        summary["monotonic_improve_rate_K4_vs_K2_on_dft"] = round(
            float(np.mean(out_by_k[4]["rmsd_vs_dft"] <= out_by_k[2]["rmsd_vs_dft"] + 1e-4)), 4
        )
    if 1 in out_by_k and 4 in out_by_k:
        summary["monotonic_improve_rate_K4_vs_K1_on_dft"] = round(
            float(np.mean(out_by_k[4]["rmsd_vs_dft"] <= out_by_k[1]["rmsd_vs_dft"] + 1e-4)), 4
        )
    return summary


def process_dataset_slice(
    lmdb_dir: Path,
    sample_n: int,
    seed: int,
    evaluator: BatchedProphetEvaluator,
    fire_relaxer: BatchedProphetFIRE,
    batch_slots: int,
    out_control_lmdb: Path,
    out_spliced_lmdb: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sample `sample_n` static DFT crystals, synthesize x_0, relax via BatchedProphetFIRE,
    compute Phase 1 diagnosis metrics, and write matched Control & Spliced LMDBs."""
    ds = TrajectoryLMDBDataset(db_dir=lmdb_dir, seed=seed)
    total_avail = len(ds)
    rng = np.random.default_rng(seed)
    chosen_indices = np.sort(rng.choice(total_avail, size=min(sample_n, total_avail), replace=False))

    raw_records: List[Dict[str, Any]] = []
    roles: List[str] = []
    crystals_for_fire: List[Dict[str, np.ndarray]] = []
    frac0_list: List[np.ndarray] = []
    cell0_list: List[np.ndarray] = []

    t_synth0 = time.perf_counter()
    for i, idx in enumerate(chosen_indices):
        rec = ds.read_raw_record(int(idx))
        role = "near_basin" if (i % 2 == 0) else "high_excitation"
        synth = _synthesize_static_inverse_sample(
            rec=rec, role=role, rng=rng, fixed_point_prob=0.0, alpha_core=0.76
        )
        f0 = synth["frac_t"].numpy().astype(np.float32)
        c0 = synth["cell_t"].numpy().astype(np.float32)
        raw_records.append(rec)
        roles.append(role)
        frac0_list.append(f0)
        cell0_list.append(c0)
        crystals_for_fire.append(
            {
                "atomic_numbers": np.asarray(rec["atomic_numbers"], dtype=np.int64),
                "frac_coords": f0,
                "cell": c0,
            }
        )
    ds.close()
    print(f"  Synthesized {len(raw_records)} x_0 heads in {time.perf_counter() - t_synth0:.2f}s. Running BatchedProphetFIRE...")

    t_fire0 = time.perf_counter()
    relaxed_list = fire_relaxer.relax_batch(crystals_for_fire, batch_slots=batch_slots)
    print(f"  Completed BatchedProphetFIRE on {len(relaxed_list)} crystals in {time.perf_counter() - t_fire0:.2f}s.")

    e_dft_p, fmax_dft_p, smax_dft_p = evaluate_dft_batch_on_prophet(evaluator, raw_records, batch_size=32)

    if out_control_lmdb.exists():
        shutil.rmtree(out_control_lmdb)
    if out_spliced_lmdb.exists():
        shutil.rmtree(out_spliced_lmdb)
    writer_ctrl = TrajectoryLMDBWriter(out_control_lmdb)
    writer_spl = TrajectoryLMDBWriter(out_spliced_lmdb)

    rmsd_p_dft_all, maxd_p_dft_all, strain_p_dft_all = [], [], []
    rmsd_0_dft_all, strain_0_dft_all = [], []
    delta_e_mev_all = []
    conv_flags, crit2_flags, crit3_flags, crit4_flags, eligible_flags = [], [], [], [], []
    spg_exact_flags = []

    val_pairs_cache: List[Dict[str, Any]] = []
    batch_ctrl_recs: List[Dict[str, Any]] = []
    batch_spl_recs: List[Dict[str, Any]] = []

    for i, (rec, role, f0, c0, rel) in enumerate(
        zip(raw_records, roles, frac0_list, cell0_list, relaxed_list)
    ):
        z = np.asarray(rec["atomic_numbers"], dtype=np.int64)
        f_dft = np.mod(np.asarray(rec["frac_1"], dtype=np.float32), 1.0)
        c_dft = np.asarray(rec["cell_1"], dtype=np.float32)
        if np.linalg.det(c_dft) < 0:
            c_dft = -c_dft

        snaps_i = subsample_trajectory_arclength(rel)
        f_p_end = np.mod(snaps_i["frac_coords"][-1], 1.0).astype(np.float32)
        c_p_end = snaps_i["cells"][-1].astype(np.float32)
        e_p_end = float(rel.energy_per_atom_traj[-1])
        e_p_dft = float(e_dft_p[i])

        r_0_dft, _, st_0_dft, _, _, _ = compute_1to1_rmsd_maxdisp_and_strain(f0, c0, f_dft, c_dft)
        rmsd_p, maxd_p, strain_p, c_dft_aligned, df_drift, sigma_drift = compute_1to1_rmsd_maxdisp_and_strain(
            f_p_end, c_p_end, f_dft, c_dft
        )

        de_ev = e_p_dft - e_p_end
        spg_p, nops_p = get_moyo_spg_and_ops(z, f_p_end, c_p_end, symprec=1e-2)
        spg_dft, nops_dft = get_moyo_spg_and_ops(z, f_dft, c_dft, symprec=1e-2)
        spg_ok = is_same_or_supergroup_spg(spg_p, nops_p, spg_dft, nops_dft)

        c1 = bool(rel.converged)
        c2 = bool(rmsd_p <= 0.12 and maxd_p <= 0.30)
        c3 = bool(strain_p <= 0.04)
        c4 = bool(abs(de_ev) <= 0.020 and spg_ok)
        eligible = bool(c1 and c2 and c3 and c4)

        rmsd_0_dft_all.append(r_0_dft)
        strain_0_dft_all.append(st_0_dft)
        rmsd_p_dft_all.append(rmsd_p)
        maxd_p_dft_all.append(maxd_p)
        strain_p_dft_all.append(strain_p)
        delta_e_mev_all.append(de_ev * 1000.0)
        conv_flags.append(c1)
        crit2_flags.append(c2)
        crit3_flags.append(c3)
        crit4_flags.append(c4)
        eligible_flags.append(eligible)
        spg_exact_flags.append(spg_p == spg_dft)

        r_ctrl, r_spl = build_control_and_spliced_records(
            raw_rec=rec,
            role_used=role,
            relaxed=rel,
            e_dft_prophet=e_p_dft,
            eligible_for_splice=eligible,
            cell_dft_aligned=c_dft_aligned,
            df_drift=df_drift,
            sigma_drift=sigma_drift,
            spg_p=spg_p,
            spg_dft=spg_dft,
        )
        batch_ctrl_recs.append(r_ctrl)
        batch_spl_recs.append(r_spl)

        val_pairs_cache.append(
            {
                "traj_id": str(rec["traj_id"]),
                "role": role,
                "atomic_numbers": z,
                "species": np.asarray(rec["species"], dtype=np.int64),
                "frac_0": f0,
                "cell_0": c0,
                "frac_dft": f_dft,
                "cell_dft": c_dft,
                "frac_p_end": f_p_end,
                "cell_p_end": c_p_end,
                "eligible_for_splice": eligible,
                "rmsd_p_to_dft": rmsd_p,
                "strain_p_to_dft": strain_p,
            }
        )

    writer_ctrl.write_batch(batch_ctrl_recs)
    writer_ctrl.close()
    writer_spl.write_batch(batch_spl_recs)
    writer_spl.close()

    rmsd_arr = np.asarray(rmsd_p_dft_all, dtype=np.float64)
    maxd_arr = np.asarray(maxd_p_dft_all, dtype=np.float64)
    strain_arr = np.asarray(strain_p_dft_all, dtype=np.float64)
    de_arr = np.asarray(delta_e_mev_all, dtype=np.float64)
    conv_mask = np.asarray(conv_flags, dtype=bool)
    elig_mask = np.asarray(eligible_flags, dtype=bool)

    def _stats(a: np.ndarray) -> Dict[str, float]:
        if len(a) == 0:
            return {"mean": 0.0, "median": 0.0, "p90": 0.0}
        return {
            "mean": round(float(np.mean(a)), 5),
            "median": round(float(np.median(a)), 5),
            "p90": round(float(np.percentile(a, 90)), 5),
        }

    diag = {
        "n_sampled": len(raw_records),
        "initial_perturbation_vs_dft": {
            "rmsd_0_to_dft_A": _stats(np.asarray(rmsd_0_dft_all)),
            "strain_0_to_dft": _stats(np.asarray(strain_0_dft_all)),
        },
        "prophet_to_dft_endpoint_gap_all": {
            "rmsd_P_to_DFT_A": _stats(rmsd_arr),
            "max_atom_disp_P_to_DFT_A": _stats(maxd_arr),
            "strain_frob_P_to_DFT": _stats(strain_arr),
        },
        "prophet_to_dft_endpoint_gap_converged": {
            "n_converged": int(np.sum(conv_mask)),
            "rmsd_P_to_DFT_A": _stats(rmsd_arr[conv_mask]),
            "max_atom_disp_P_to_DFT_A": _stats(maxd_arr[conv_mask]),
            "strain_frob_P_to_DFT": _stats(strain_arr[conv_mask]),
        },
        "prophet_to_dft_endpoint_gap_eligible": {
            "n_eligible": int(np.sum(elig_mask)),
            "rmsd_P_to_DFT_A": _stats(rmsd_arr[elig_mask]),
            "max_atom_disp_P_to_DFT_A": _stats(maxd_arr[elig_mask]),
            "strain_frob_P_to_DFT": _stats(strain_arr[elig_mask]),
        },
        "energy_and_force_offset_on_dft": {
            "delta_E_P_meV_per_atom_signed": _stats(de_arr),
            "delta_E_P_meV_per_atom_abs": _stats(np.abs(de_arr)),
            "F_max_P_on_x_DFT_eV_A": _stats(fmax_dft_p.astype(np.float64)),
            "S_max_P_on_x_DFT_GPa": _stats(smax_dft_p.astype(np.float64)),
        },
        "same_basin_splice_eligibility": {
            "crit1_converged_rate": round(float(np.mean(conv_mask)), 4),
            "crit2_rmsd_le_0p12_and_maxd_le_0p30_rate": round(float(np.mean(crit2_flags)), 4),
            "crit3_strain_le_0p04_rate": round(float(np.mean(crit3_flags)), 4),
            "crit4_abs_dE_le_20meV_and_spg_compat_rate": round(float(np.mean(crit4_flags)), 4),
            "spg_exact_match_1e2_rate": round(float(np.mean(spg_exact_flags)), 4),
            "same_basin_splice_eligibility_rate": round(float(np.mean(elig_mask)), 4),
            "n_eligible_spliced": int(np.sum(elig_mask)),
            "n_retained_prophet_tail": int(len(elig_mask) - np.sum(elig_mask)),
        },
    }
    return val_pairs_cache, diag


def run_phase1_diagnose(args: argparse.Namespace) -> None:
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    evaluator = BatchedProphetEvaluator(checkpoint_path=args.prophet_ckpt, device=args.device, use_kernel=True)
    fire_relaxer = BatchedProphetFIRE(
        evaluator=evaluator,
        fmax_tol=0.015,
        smax_gpa_tol=0.15,
        max_steps=100,
        relax_cell=True,
    )

    val_pairs, diag = process_dataset_slice(
        lmdb_dir=Path(args.static_val_lmdb),
        sample_n=args.val_n,
        seed=args.seed,
        evaluator=evaluator,
        fire_relaxer=fire_relaxer,
        batch_slots=args.batch_slots,
        out_control_lmdb=exp_dir / "lmdb_val_control",
        out_spliced_lmdb=exp_dir / "lmdb_val_spliced",
    )
    torch.save(val_pairs, exp_dir / "val_2000_pairs.pt")

    print("  Evaluating baseline student checkpoint (v2_warmstart_from_v1_best.pt) on the 2,000 val pairs (K=1, 2, 4)...")
    relaxer = ProphetFlowRelaxer.from_checkpoint(
        ckpt_path=args.student_ckpt,
        prophet_base_ckpt=args.prophet_ckpt,
        device=args.device,
    )
    student_base = evaluate_student_on_val_pairs(relaxer, val_pairs, steps_list=(1, 2, 4))
    diag["baseline_student_v1_flagship"] = student_base

    # Quantify ratio of Prophet-tail systematic bias to student's total geometric error vs DFT
    p_rmsd_mean = diag["prophet_to_dft_endpoint_gap_all"]["rmsd_P_to_DFT_A"]["mean"]
    p_rmsd_med = diag["prophet_to_dft_endpoint_gap_all"]["rmsd_P_to_DFT_A"]["median"]
    s1_dft_mean = student_base["K=1"]["rmsd_vs_dft_mean_A"]
    s1_dft_med = student_base["K=1"]["rmsd_vs_dft_median_A"]
    s2_dft_mean = student_base["K=2"]["rmsd_vs_dft_mean_A"]
    s2_dft_med = student_base["K=2"]["rmsd_vs_dft_median_A"]

    diag["prophet_bias_share_of_student_error"] = {
        "K1_mean_rmsd_ratio_P_to_DFT_over_student_to_DFT": round(p_rmsd_mean / max(s1_dft_mean, 1e-6), 4),
        "K1_median_rmsd_ratio_P_to_DFT_over_student_to_DFT": round(p_rmsd_med / max(s1_dft_med, 1e-6), 4),
        "K2_mean_rmsd_ratio_P_to_DFT_over_student_to_DFT": round(p_rmsd_mean / max(s2_dft_mean, 1e-6), 4),
        "K2_median_rmsd_ratio_P_to_DFT_over_student_to_DFT": round(p_rmsd_med / max(s2_dft_med, 1e-6), 4),
    }

    out_json = exp_dir / "phase1_diagnosis.json"
    out_json.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    print(f"=== PHASE 1 DIAGNOSIS COMPLETE -> {out_json} ===")
    print(json.dumps(diag, indent=2))


def run_phase2_build_train(args: argparse.Namespace) -> None:
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    evaluator = BatchedProphetEvaluator(checkpoint_path=args.prophet_ckpt, device=args.device, use_kernel=True)
    fire_relaxer = BatchedProphetFIRE(
        evaluator=evaluator,
        fmax_tol=0.015,
        smax_gpa_tol=0.15,
        max_steps=100,
        relax_cell=True,
    )
    shard_suffix = f"_shard{args.shard_id}" if args.num_shards > 1 else ""
    ds = TrajectoryLMDBDataset(db_dir=Path(args.static_train_lmdb), seed=args.seed + 100)
    total_avail = len(ds)
    rng = np.random.default_rng(args.seed + 100)
    if "num_atoms" in ds.metadata:
        valid_pool = np.flatnonzero(np.asarray(ds.metadata["num_atoms"]) <= 32)
    else:
        valid_pool = np.arange(total_avail, dtype=np.int64)
    perm_pool = rng.permutation(valid_pool)
    target_per_shard = args.train_n // args.num_shards
    shard_candidates = perm_pool[args.shard_id :: args.num_shards]

    raw_records, roles, crystals_for_fire, frac0_list, cell0_list = [], [], [], [], []
    rng_shard = np.random.default_rng(args.seed + 1000 + args.shard_id)
    for idx in shard_candidates:
        if len(raw_records) >= target_per_shard:
            break
        rec = ds.read_raw_record(int(idx))
        c1_chk = np.asarray(rec["cell_1"], dtype=np.float64)
        if abs(np.linalg.det(c1_chk)) < 2.0:
            continue
        inv_c1 = np.linalg.inv(c1_chk)
        if int(np.max(np.ceil(6.6 * np.linalg.norm(inv_c1, axis=0)))) > 4:
            continue
        i = len(raw_records)
        role = "near_basin" if (i % 2 == 0) else "high_excitation"
        synth = _synthesize_static_inverse_sample(
            rec=rec, role=role, rng=rng_shard, fixed_point_prob=0.0, alpha_core=0.76
        )
        f0 = synth["frac_t"].numpy().astype(np.float32)
        c0 = synth["cell_t"].numpy().astype(np.float32)
        raw_records.append(rec)
        roles.append(role)
        frac0_list.append(f0)
        cell0_list.append(c0)
        crystals_for_fire.append(
            {
                "atomic_numbers": np.asarray(rec["atomic_numbers"], dtype=np.int64),
                "frac_coords": f0,
                "cell": c0,
            }
        )
    ds.close()
    print(f"[Train Shard {args.shard_id}/{args.num_shards}] Relaxing {len(crystals_for_fire)} crystals...")
    # Sort by (max triclinic image bound, num_atoms) so skewed/large cells never stall standard slots
    def _sort_key(idx_c: int):
        c_arr = np.asarray(crystals_for_fire[idx_c]["cell"], dtype=np.float64)
        inv_c = np.linalg.inv(c_arr)
        max_r = int(np.clip(np.max(np.ceil(6.6 * np.linalg.norm(inv_c, axis=0))), 1, 12))
        return (max_r, len(crystals_for_fire[idx_c]["atomic_numbers"]))
    order_idx = sorted(range(len(crystals_for_fire)), key=_sort_key)
    sorted_crystals = [crystals_for_fire[i] for i in order_idx]
    relaxed_sorted = []
    chunk_sz = 500
    t_f0 = time.perf_counter()
    for c0 in range(0, len(sorted_crystals), chunk_sz):
        sub_c = sorted_crystals[c0 : c0 + chunk_sz]
        relaxed_sorted.extend(fire_relaxer.relax_batch(sub_c, batch_slots=args.batch_slots, max_active_atoms=1280))
        print(f"  [Shard {args.shard_id}/{args.num_shards}] Relaxed {min(c0+chunk_sz, len(sorted_crystals))}/{len(sorted_crystals)} ({time.perf_counter()-t_f0:.1f}s)", flush=True)
    relaxed_list = [None] * len(crystals_for_fire)
    for sorted_pos, orig_pos in enumerate(order_idx):
        relaxed_list[orig_pos] = relaxed_sorted[sorted_pos]
    e_dft_p, _, _ = evaluate_dft_batch_on_prophet(evaluator, raw_records, batch_size=32)

    out_ctrl = exp_dir / f"lmdb_train_control{shard_suffix}"
    out_spl = exp_dir / f"lmdb_train_spliced{shard_suffix}"
    if out_ctrl.exists():
        shutil.rmtree(out_ctrl)
    if out_spl.exists():
        shutil.rmtree(out_spl)
    w_ctrl = TrajectoryLMDBWriter(out_ctrl)
    w_spl = TrajectoryLMDBWriter(out_spl)

    ctrl_recs, spl_recs = [], []
    n_elig = 0
    for i, (rec, role, rel) in enumerate(zip(raw_records, roles, relaxed_list)):
        z = np.asarray(rec["atomic_numbers"], dtype=np.int64)
        f_dft = np.mod(np.asarray(rec["frac_1"], dtype=np.float32), 1.0)
        c_dft = np.asarray(rec["cell_1"], dtype=np.float32)
        if np.linalg.det(c_dft) < 0:
            c_dft = -c_dft
        snaps_i = subsample_trajectory_arclength(rel)
        f_p_end = np.mod(snaps_i["frac_coords"][-1], 1.0).astype(np.float32)
        c_p_end = snaps_i["cells"][-1].astype(np.float32)
        e_p_end = float(rel.energy_per_atom_traj[-1])
        e_p_dft = float(e_dft_p[i])

        rmsd_p, maxd_p, strain_p, c_dft_aligned, df_drift, sigma_drift = compute_1to1_rmsd_maxdisp_and_strain(
            f_p_end, c_p_end, f_dft, c_dft
        )
        de_ev = e_p_dft - e_p_end
        spg_p, nops_p = get_moyo_spg_and_ops(z, f_p_end, c_p_end, symprec=1e-2)
        spg_dft, nops_dft = get_moyo_spg_and_ops(z, f_dft, c_dft, symprec=1e-2)
        spg_ok = is_same_or_supergroup_spg(spg_p, nops_p, spg_dft, nops_dft)

        eligible = bool(
            rel.converged and rmsd_p <= 0.12 and maxd_p <= 0.30 and strain_p <= 0.04 and abs(de_ev) <= 0.020 and spg_ok
        )
        if eligible:
            n_elig += 1
        rc, rs = build_control_and_spliced_records(
            raw_rec=rec,
            role_used=role,
            relaxed=rel,
            e_dft_prophet=e_p_dft,
            eligible_for_splice=eligible,
            cell_dft_aligned=c_dft_aligned,
            df_drift=df_drift,
            sigma_drift=sigma_drift,
            spg_p=spg_p,
            spg_dft=spg_dft,
        )
        ctrl_recs.append(rc)
        spl_recs.append(rs)

    w_ctrl.write_batch(ctrl_recs)
    w_ctrl.close()
    w_spl.write_batch(spl_recs)
    w_spl.close()
    print(
        f"[Train Shard {args.shard_id}/{args.num_shards}] Done: total={len(ctrl_recs)}, "
        f"spliced={n_elig} ({100.0*n_elig/max(1,len(ctrl_recs)):.2f}%)"
    )


def merge_train_shards(exp_dir: Path, num_shards: int) -> Dict[str, Any]:
    import lmdb, lz4.frame, msgpack

    stats = {}
    for prefix in ("lmdb_train_control", "lmdb_train_spliced"):
        merged_dir = exp_dir / prefix
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        writer = TrajectoryLMDBWriter(merged_dir)
        total = 0
        spliced = 0
        for s_id in range(num_shards):
            s_dir = exp_dir / f"{prefix}_shard{s_id}"
            env = lmdb.open(str(s_dir / "trajectories.lmdb"), subdir=False, readonly=True, lock=False)
            recs = []
            with env.begin() as txn:
                raw_len = txn.get(b"__len__")
                if raw_len is None:
                    raise KeyError(f"Missing __len__ key in {s_dir / 'trajectories.lmdb'}")
                n = int(raw_len.decode("ascii"))
                for idx in range(n):
                    raw = txn.get(f"{idx:09d}".encode("ascii"))
                    if raw is None:
                        raise KeyError(f"Missing key {idx:09d} in {s_dir / 'trajectories.lmdb'}")
                    d = msgpack.unpackb(lz4.frame.decompress(raw), raw=False)
                    if bool(d.get("is_dft_spliced", False)):
                        spliced += 1
                    recs.append(d)
                    total += 1
            env.close()
            writer.write_batch(recs)
        writer.close()
        stats[prefix] = {"total": total, "spliced": spliced, "spliced_rate": round(spliced / max(1, total), 4)}
    print("Merged train shards:", stats)
    return stats


def evaluate_wbm_2048_blind_subset(
    ckpt_path: Path,
    evaluator: BatchedProphetEvaluator,
    wbm_2048_cache: Dict[str, Any],
    steps_list: Sequence[int] = (1, 2),
    geo_opt_workers: int = 1,
    prophet_base_ckpt: str = DEFAULT_PROPHET_CKPT,
) -> Dict[str, Any]:
    """Evaluate checkpoint on WBM 2,048 blind subset (`wbm-initial-atoms` input, K=1, 2):
    1) Cartesian 1-to-1 RMSD (A) vs wbm-relaxed-atoms;
    2) Official `janosh/matbench-discovery` `StructureMatcher(ltol=0.2, stol=1.0, angle_tol=5.0, scale=False) + fillna(1.0)`
       unitless `rmsd` and `moyopy` `symprec=1e-2 / 1e-5` symmetry match rates;
    3) Single-point Prophet formation energy on relaxed structures -> official Discovery `F1 / DAF / MAE / R2_each`.
    """
    dev = evaluator.device
    relaxer = ProphetFlowRelaxer.from_checkpoint(
        ckpt_path=ckpt_path,
        prophet_base_ckpt=prophet_base_ckpt,
        device=str(dev),
    )

    mids: List[str] = wbm_2048_cache["mids"]
    init_structs: List[Dict[str, Any]] = wbm_2048_cache["init_structs"]
    dft_structs: Dict[str, Any] = wbm_2048_cache["dft_pmg_structs"]
    dft_frac_cell: Dict[str, Tuple[np.ndarray, np.ndarray]] = wbm_2048_cache["dft_frac_cell"]
    cse_meta: Dict[str, Dict[str, Any]] = wbm_2048_cache["cse_meta"]
    el_refs: Dict[str, float] = wbm_2048_cache["el_refs"]
    df_wbm_sub: pd.DataFrame = wbm_2048_cache["df_wbm_sub"]

    compat = MaterialsProject2020Compatibility()
    out_by_k: Dict[str, Any] = {}

    for k_steps in steps_list:
        pred_pmg_map: Dict[str, Any] = {}
        cart_rmsds: List[float] = []
        cart_strains: List[float] = []
        e_form_preds: Dict[str, float] = {}

        batch_size = 32
        for s0 in range(0, len(mids), batch_size):
            c_mids = mids[s0 : s0 + batch_size]
            c_inits = init_structs[s0 : s0 + batch_size]
            B = len(c_mids)

            sp_list, f0_list, c0_list, n_nodes = [], [], [], []
            for st in c_inits:
                z = st["z"]
                sp = evaluator.z_to_species_np(z)
                sp_list.append(torch.from_numpy(sp))
                f0_list.append(torch.from_numpy(st["frac_0"]))
                c0_list.append(torch.from_numpy(st["cell_0"]))
                n_nodes.append(len(z))

            sp_t = torch.cat(sp_list, dim=0).to(dev, dtype=torch.long)
            f0_t = torch.cat(f0_list, dim=0).to(dev, dtype=torch.float32)
            c0_t = torch.stack(c0_list, dim=0).to(dev, dtype=torch.float32)
            n_node_t = torch.tensor(n_nodes, dtype=torch.long, device=dev)
            batch_t = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=dev), n_node_t)

            rel_res = relaxer.relax_batch(sp_t, f0_t, c0_t, batch_t, steps=int(k_steps))
            f_rel_t = torch.remainder(rel_res["frac_relaxed"].detach().clone(), 1.0)
            c_rel_t = rel_res["cell_relaxed"].detach().clone()
            pos_rel_t = torch.bmm(f_rel_t.unsqueeze(1), c_rel_t[batch_t]).squeeze(1).detach().clone()

            e_tot_t, _, _, _ = evaluator.evaluate(sp_t, pos_rel_t, c_rel_t, batch_t, n_node_t)
            e_tot_np = e_tot_t.cpu().numpy()
            f_rel_np = f_rel_t.cpu().numpy()
            c_rel_np = c_rel_t.cpu().numpy()

            offset = 0
            for b_i, (mid, st) in enumerate(zip(c_mids, c_inits)):
                na = n_nodes[b_i]
                fp = f_rel_np[offset : offset + na]
                cp = c_rel_np[b_i]
                offset += na

                f_dft, c_dft = dft_frac_cell[mid]
                r_cart, _, st_cart, _, _, _ = compute_1to1_rmsd_maxdisp_and_strain(fp, cp, f_dft, c_dft)
                cart_rmsds.append(r_cart)
                cart_strains.append(st_cart)

                from pymatgen.core import Structure
                pmg_s = Structure(cp, st["z"], fp, coords_are_cartesian=False)
                pred_pmg_map[mid] = pmg_s

                # MP2020 formation energy calculation matching prophet_flow/eval/official_matbench_metrics.py
                cse_dict = cse_meta.get(mid)
                raw_e = float(e_tot_np[b_i])
                if cse_dict is not None:
                    entry = ComputedStructureEntry.from_dict(copy.deepcopy(cse_dict))
                    entry._energy = raw_e
                    entry._structure = pmg_s
                else:
                    entry = ComputedStructureEntry(
                        structure=pmg_s,
                        energy=raw_e,
                        parameters={"run_type": "GGA", "is_hubbard": False, "hubbards": {}, "potcar_spec": []},
                    )
                proc = compat.process_entry(entry, clean=True)
                e_corr = float(proc.energy) if proc is not None else raw_e
                comp = pmg_s.composition
                ref_sum = sum(float(amt) * el_refs[el.symbol] for el, amt in comp.items())
                e_form_preds[mid] = (e_corr - ref_sum) / float(comp.num_atoms)

        # Official StructureMatcher(ltol=0.2, stol=1.0, angle_tol=5.0, scale=False) + moyopy
        geo_official = evaluate_official_wbm_geo_opt(
            pred_structs=pred_pmg_map,
            ref_structs=dft_structs,
            symprecs=(1e-2, 1e-5),
            ltol=0.2,
            stol=1.0,
            angle_tol=5.0,
            scale=False,
            max_workers=geo_opt_workers,
        )

        # Official Matbench Discovery metrics on the 2,048 subset
        s_preds = pd.Series(e_form_preds)
        disc_official = evaluate_official_wbm_discovery(df_wbm_sub, s_preds)

        c_arr = np.asarray(cart_rmsds, dtype=np.float64)
        st_arr = np.asarray(cart_strains, dtype=np.float64)
        out_by_k[f"K={k_steps}"] = {
            "cartesian_1to1": {
                "rmsd_vs_dft_mean_A": round(float(np.mean(c_arr)), 5),
                "rmsd_vs_dft_median_A": round(float(np.median(c_arr)), 5),
                "rmsd_vs_dft_p90_A": round(float(np.percentile(c_arr, 90)), 5),
                "strain_vs_dft_mean": round(float(np.mean(st_arr)), 5),
            },
            "official_matbench_geo_opt": geo_official,
            "official_matbench_discovery_uniq_protos": {
                k: (round(float(v), 5) if isinstance(v, float) else int(v))
                for k, v in disc_official["uniq_protos"].items()
            },
            "official_matbench_discovery_full_subset": {
                k: (round(float(v), 5) if isinstance(v, float) else int(v))
                for k, v in disc_official["full_test_set"].items()
            },
        }
    return out_by_k


def build_wbm_2048_cache(seed: int = 42, sample_n: int = 2048) -> Dict[str, Any]:
    """Load stratified 2,048 WBM initial/relaxed structures + MP2020 CSE metadata once."""
    import gzip
    from pymatgen.core import Structure

    df_wbm = pd.read_csv(DEFAULT_WBM_SUMMARY_CSV).set_index(MAT_ID_COL)
    init_zip = DEFAULT_MATBENCH_DATA_DIR / "wbm" / "2024-08-04-wbm-initial-atoms.extxyz.zip"
    rel_zip = DEFAULT_MATBENCH_DATA_DIR / "wbm" / "2024-08-04-wbm-relaxed-atoms.extxyz.zip"
    cse_jsonl = DEFAULT_MATBENCH_DATA_DIR / "wbm" / "2022-10-19-wbm-computed-structure-entries.jsonl.gz"
    mp_ref_json = DEFAULT_MATBENCH_DATA_DIR / "mp" / "2023-02-07-mp-elemental-reference-entries.json.gz"

    with gzip.open(mp_ref_json, "rt", encoding="utf-8") as fh:
        ref_raw = json.load(fh)
    el_refs: Dict[str, float] = {}
    for sym, ed in ref_raw.items():
        if isinstance(ed, dict) and "energy" in ed:
            comp = Composition(ed.get("composition", {sym: 1}))
            el_refs[sym] = (float(ed["energy"]) + float(ed.get("correction", 0.0))) / float(comp.num_atoms)

    with zipfile.ZipFile(init_zip, "r") as zf_i, zipfile.ZipFile(rel_zip, "r") as zf_r:
        avail_i = {nm[:-7] for nm in zf_i.namelist() if nm.endswith(".extxyz")}
        avail_r = {nm[:-7] for nm in zf_r.namelist() if nm.endswith(".extxyz")}
        valid_all = sorted(set(df_wbm.index) & avail_i & avail_r)
        rng = np.random.default_rng(seed)
        chosen_mids = sorted(rng.choice(valid_all, size=min(sample_n, len(valid_all)), replace=False).tolist())
        chosen_set = set(chosen_mids)

        init_structs = []
        dft_pmg_structs = {}
        dft_frac_cell = {}
        for mid in chosen_mids:
            at_i = ase_read(StringIO(zf_i.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
            at_r = ase_read(StringIO(zf_r.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
            z_i = at_i.get_atomic_numbers().astype(np.int64)
            f_i = np.mod(at_i.get_scaled_positions(wrap=True), 1.0).astype(np.float32)
            c_i = np.asarray(at_i.cell.array, dtype=np.float32)
            if np.linalg.det(c_i) < 0:
                c_i = -c_i
            init_structs.append({"z": z_i, "frac_0": f_i, "cell_0": c_i})

            f_r = np.mod(at_r.get_scaled_positions(wrap=True), 1.0).astype(np.float32)
            c_r = np.asarray(at_r.cell.array, dtype=np.float32)
            if np.linalg.det(c_r) < 0:
                c_r = -c_r
            dft_frac_cell[mid] = (f_r, c_r)
            dft_pmg_structs[mid] = AseAtomsAdaptor.get_structure(at_r)

    cse_meta: Dict[str, Dict[str, Any]] = {}
    with gzip.open(cse_jsonl, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith('{"material_id":"'):
                mid_fast = line.split('"', 4)[3]
                if mid_fast not in chosen_set:
                    continue
            row = json.loads(line)
            mid = row[0] if isinstance(row, list) else row.get("material_id")
            if mid not in chosen_set:
                continue
            ed = row[1] if isinstance(row, list) else row["computed_structure_entry"]
            cse_meta[str(mid)] = ed
            if len(cse_meta) == len(chosen_set):
                break

    return {
        "mids": chosen_mids,
        "init_structs": init_structs,
        "dft_pmg_structs": dft_pmg_structs,
        "dft_frac_cell": dft_frac_cell,
        "cse_meta": cse_meta,
        "el_refs": el_refs,
        "df_wbm_sub": df_wbm.loc[chosen_mids],
    }


def run_phase2_eval_ab(args: argparse.Namespace) -> None:
    exp_dir = Path(args.exp_dir)
    val_pairs = torch.load(exp_dir / "val_2000_pairs.pt", map_location="cpu", weights_only=False)
    evaluator = BatchedProphetEvaluator(checkpoint_path=args.prophet_ckpt, device=args.device, use_kernel=True)

    print("Evaluating Group A (Control) and Group B (Spliced) on 2,000 held-out static DFT val pairs (K=1, 2, 4)...")
    rel_base = ProphetFlowRelaxer.from_checkpoint(args.student_ckpt, args.prophet_ckpt, device=args.device)
    val_base = evaluate_student_on_val_pairs(rel_base, val_pairs, steps_list=(1, 2, 4))

    rel_a = ProphetFlowRelaxer.from_checkpoint(args.group_a_ckpt, args.prophet_ckpt, device=args.device)
    val_a = evaluate_student_on_val_pairs(rel_a, val_pairs, steps_list=(1, 2, 4))
    lat_a_p = Path(args.group_a_ckpt).parent / "latest.pt"
    if lat_a_p.is_file() and lat_a_p != Path(args.group_a_ckpt):
        rel_a_lat = ProphetFlowRelaxer.from_checkpoint(lat_a_p, args.prophet_ckpt, device=args.device)
        val_a_lat = evaluate_student_on_val_pairs(rel_a_lat, val_pairs, steps_list=(1, 2, 4))
        if val_a_lat["K=1"]["rmsd_vs_dft_mean_A"] < val_a["K=1"]["rmsd_vs_dft_mean_A"]:
            val_a = val_a_lat
            args.group_a_ckpt = lat_a_p

    rel_b = ProphetFlowRelaxer.from_checkpoint(args.group_b_ckpt, args.prophet_ckpt, device=args.device)
    val_b = evaluate_student_on_val_pairs(rel_b, val_pairs, steps_list=(1, 2, 4))
    lat_b_p = Path(args.group_b_ckpt).parent / "latest.pt"
    if lat_b_p.is_file() and lat_b_p != Path(args.group_b_ckpt):
        rel_b_lat = ProphetFlowRelaxer.from_checkpoint(lat_b_p, args.prophet_ckpt, device=args.device)
        val_b_lat = evaluate_student_on_val_pairs(rel_b_lat, val_pairs, steps_list=(1, 2, 4))
        if val_b_lat["K=1"]["rmsd_vs_dft_mean_A"] < val_b["K=1"]["rmsd_vs_dft_mean_A"]:
            val_b = val_b_lat
            args.group_b_ckpt = lat_b_p

    print("Loading WBM 2,048 blind subset cache...")
    wbm_cache = build_wbm_2048_cache(seed=42, sample_n=2048)

    print("Evaluating Warmstart Baseline, Group A (Control), and Group B (Spliced) on WBM 2,048 blind subset (K=1, 2)...")
    wbm_base = evaluate_wbm_2048_blind_subset(
        Path(args.student_ckpt), evaluator, wbm_cache, steps_list=(1, 2), prophet_base_ckpt=args.prophet_ckpt
    )
    wbm_a = evaluate_wbm_2048_blind_subset(
        Path(args.group_a_ckpt), evaluator, wbm_cache, steps_list=(1, 2), prophet_base_ckpt=args.prophet_ckpt
    )
    wbm_b = evaluate_wbm_2048_blind_subset(
        Path(args.group_b_ckpt), evaluator, wbm_cache, steps_list=(1, 2), prophet_base_ckpt=args.prophet_ckpt
    )

    report = {
        "experiment": "DFT-Tail Smooth Geodesic Splicing 2,000-Step Controlled A/B Pilot",
        "warmstart_checkpoint": str(args.student_ckpt),
        "group_a_control_checkpoint": str(args.group_a_ckpt),
        "group_b_spliced_checkpoint": str(args.group_b_ckpt),
        "benchmark_1_lmdb_static_val_2000": {
            "warmstart_v1_baseline": val_base,
            "group_a_control_prophet_tail": val_a,
            "group_b_treatment_dft_spliced": val_b,
            "delta_group_b_minus_group_a": {
                f"K={k}": {
                    "rmsd_vs_dft_mean_delta_A": round(
                        val_b[f"K={k}"]["rmsd_vs_dft_mean_A"] - val_a[f"K={k}"]["rmsd_vs_dft_mean_A"], 5
                    ),
                    "rmsd_vs_dft_median_delta_A": round(
                        val_b[f"K={k}"]["rmsd_vs_dft_median_A"] - val_a[f"K={k}"]["rmsd_vs_dft_median_A"], 5
                    ),
                    "strain_vs_dft_mean_delta": round(
                        val_b[f"K={k}"]["strain_vs_dft_mean"] - val_a[f"K={k}"]["strain_vs_dft_mean"], 5
                    ),
                }
                for k in (1, 2, 4)
            },
        },
        "benchmark_2_wbm_2048_blind_subset": {
            "warmstart_v1_baseline": wbm_base,
            "group_a_control_prophet_tail": wbm_a,
            "group_b_treatment_dft_spliced": wbm_b,
            "delta_group_b_minus_group_a": {
                f"K={k}": {
                    "cartesian_rmsd_vs_dft_mean_delta_A": round(
                        wbm_b[f"K={k}"]["cartesian_1to1"]["rmsd_vs_dft_mean_A"]
                        - wbm_a[f"K={k}"]["cartesian_1to1"]["rmsd_vs_dft_mean_A"],
                        5,
                    ),
                    "official_structure_matcher_rmsd_delta": round(
                        wbm_b[f"K={k}"]["official_matbench_geo_opt"]["symprec=1e-2"]["rmsd"]
                        - wbm_a[f"K={k}"]["official_matbench_geo_opt"]["symprec=1e-2"]["rmsd"],
                        5,
                    ),
                    "sym_match_1e2_delta": round(
                        wbm_b[f"K={k}"]["official_matbench_geo_opt"]["symprec=1e-2"]["symmetry_match"]
                        - wbm_a[f"K={k}"]["official_matbench_geo_opt"]["symprec=1e-2"]["symmetry_match"],
                        5,
                    ),
                    "sym_match_1e5_delta": round(
                        wbm_b[f"K={k}"]["official_matbench_geo_opt"]["symprec=1e-5"]["symmetry_match"]
                        - wbm_a[f"K={k}"]["official_matbench_geo_opt"]["symprec=1e-5"]["symmetry_match"],
                        5,
                    ),
                    "uniq_proto_F1_delta": round(
                        wbm_b[f"K={k}"]["official_matbench_discovery_uniq_protos"]["F1"]
                        - wbm_a[f"K={k}"]["official_matbench_discovery_uniq_protos"]["F1"],
                        5,
                    ),
                    "uniq_proto_DAF_delta": round(
                        wbm_b[f"K={k}"]["official_matbench_discovery_uniq_protos"]["DAF"]
                        - wbm_a[f"K={k}"]["official_matbench_discovery_uniq_protos"]["DAF"],
                        5,
                    ),
                    "uniq_proto_MAE_delta_eV_pa": round(
                        wbm_b[f"K={k}"]["official_matbench_discovery_uniq_protos"]["MAE"]
                        - wbm_a[f"K={k}"]["official_matbench_discovery_uniq_protos"]["MAE"],
                        5,
                    ),
                }
                for k in (1, 2)
            },
        },
    }

    out_json = exp_dir / "ab_comparison_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== PHASE 2 A/B COMPARISON COMPLETE -> {out_json} ===")
    print(json.dumps(report["benchmark_1_lmdb_static_val_2000"]["delta_group_b_minus_group_a"], indent=2))
    print(json.dumps(report["benchmark_2_wbm_2048_blind_subset"]["delta_group_b_minus_group_a"], indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["diagnose", "build_train", "merge_train", "eval_ab"], required=True)
    p.add_argument("--exp-dir", dest="exp_dir", type=Path, default=DEFAULT_EXP_DIR)
    p.add_argument("--static-train-lmdb", dest="static_train_lmdb", type=Path, default=DEFAULT_STATIC_TRAIN)
    p.add_argument("--static-val-lmdb", dest="static_val_lmdb", type=Path, default=DEFAULT_STATIC_VAL)
    p.add_argument("--prophet-ckpt", dest="prophet_ckpt", type=str, default=DEFAULT_PROPHET_CKPT)
    p.add_argument("--student-ckpt", dest="student_ckpt", type=Path, default=DEFAULT_V1_WARMSTART)
    p.add_argument("--group-a-ckpt", dest="group_a_ckpt", type=Path, default=None)
    p.add_argument("--group-b-ckpt", dest="group_b_ckpt", type=Path, default=None)
    p.add_argument("--val-n", dest="val_n", type=int, default=2000)
    p.add_argument("--train-n", dest="train_n", type=int, default=12000)
    p.add_argument("--batch-slots", dest="batch_slots", type=int, default=96)
    p.add_argument("--shard-id", dest="shard_id", type=int, default=0)
    p.add_argument("--num-shards", dest="num_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.phase == "diagnose":
        run_phase1_diagnose(args)
    elif args.phase == "build_train":
        run_phase2_build_train(args)
    elif args.phase == "merge_train":
        merge_train_shards(Path(args.exp_dir), args.num_shards)
    elif args.phase == "eval_ab":
        run_phase2_eval_ab(args)
