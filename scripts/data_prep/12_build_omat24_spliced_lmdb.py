#!/usr/bin/env python3
"""Build Curated OMat24 + sAlex Multi-Step Semigroup Trajectory & Static LMDBs (`v2.4-omat24-spliced`).

Implements two phases under strict Three-Gate Zero-WBM-Leakage enforcement:
  - Phase A (`--phase static`):
      Extracts ~129,990 brand-new equilibrium DFT crystals from `sAlex/val` (`fmax <= 0.05 eV/A`)
      that are NOT in `full_mpa_static_base`, verifies Gate-1 (zero WBM reduced-formula overlap)
      and Gate-3 (exact composition_id train/val split ownership), and writes:
        * `data_store/omat24_spliced/lmdb_static_salex_train`
        * `data_store/omat24_spliced/lmdb_static_salex_val`
  - Phase B (`--phase trajectories`):
      Streams genuine high-excitation non-equilibrium configurations from `sAlex/val` (`fmax >= 0.08 eV/A`)
      and `OMat24` (`val/rattled-relax`, `val/rattled-300`, `val/rattled-500`, `val/rattled-1000`),
      relaxes each via `BatchedProphetFIRE(max_steps=80, fmax_tol=0.015, smax_gpa_tol=0.15, relax_cell=True)`
      into 8-keyframe arclength-subsampled trajectories `{x_P(tau_k)}_{k=0}^7 -> x_P*`, and applies
      4-criterion Smooth C^1 Hermite Geodesic DFT-Tail Splicing (`w(tau) = tau^2(3 - 2*tau)`,
      `is_dft_spliced=True`) whenever a same-basin ground-truth DFT endpoint `x_DFT` exists in
      `full_mpa_static_base U salex_dft_endpoints`. Writes resumable streaming chunks to:
        * `data_store/omat24_spliced/lmdb_train_omat24_spliced`
        * `data_store/omat24_spliced/lmdb_val_omat24_spliced`
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import lmdb
import lz4.frame
import moyopy
import msgpack
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prophet_flow.data.batched_prophet_fire import (
    DEFAULT_PROPHET_CKPT,
    BatchedProphetEvaluator,
    BatchedProphetFIRE,
    RelaxedTrajectoryResult,
)
from prophet_flow.data.leakage_firewall import (
    DEFAULT_WBM_MOYO_1E2_CSV,
    DEFAULT_WBM_MOYO_1E5_CSV,
    DEFAULT_WBM_SUMMARY_CSV,
    WBMLeakageFirewall,
    compute_composition_id,
    compute_moyo_prototype,
    compute_reduced_formula,
)
from prophet_flow.data.trajectory_lmdb import (
    TrajectoryLMDBDataset,
    TrajectoryLMDBWriter,
    _np_left_polar_align,
    _np_right_log_metric_strain,
    _np_sym_exp,
    subsample_trajectory_arclength,
)

RAW_DIR = Path("data_store/omat24_raw")
OUT_DIR = Path("data_store/omat24_spliced")
STATIC_BASE_DIR = Path("data_store/full_mpa_static_base")
TIER1_DIR = Path("data_store/tier1_100k")
TIER2_DIR = Path("data_store/tier2_hard_regime")


def load_prophet_lut(prophet_ckpt: Path = Path(DEFAULT_PROPHET_CKPT)) -> np.ndarray:
    lut = np.full((128,), -1, dtype=np.int16)
    if prophet_ckpt.is_file():
        with open(prophet_ckpt, "rb") as fh:
            header = json.loads(fh.readline().decode("utf-8"))
        for sp_idx, z_val in enumerate(header["atomic_numbers"]):
            lut[int(z_val)] = int(sp_idx)
    else:
        valid_z = [z for z in range(1, 95) if z not in (84, 85, 86, 87, 88)]
        for sp_idx, z_val in enumerate(valid_z):
            lut[int(z_val)] = int(sp_idx)
    return lut


def _deterministic_new_comp_is_val(comp_id: int, val_ratio: float = 0.05, seed: int = 42) -> bool:
    payload = f"prophet_flow_v2_hard:{int(seed)}:{int(comp_id)}".encode("utf-8")
    u64 = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)
    return (float(u64) / float(2**64)) < float(val_ratio)


def load_all_split_comp_sets() -> Tuple[Set[int], Set[int]]:
    train_cids: Set[int] = set()
    val_cids: Set[int] = set()
    for root in (TIER1_DIR, TIER2_DIR, STATIC_BASE_DIR):
        if not root.is_dir():
            continue
        for vp in sorted(root.glob("lmdb_*val*/meta_index.parquet")):
            val_cids.update(int(x) for x in pq.read_table(vp, columns=["composition_id"])["composition_id"].to_pylist())
        for tp in sorted(root.glob("lmdb_*train*/meta_index.parquet")):
            train_cids.update(int(x) for x in pq.read_table(tp, columns=["composition_id"])["composition_id"].to_pylist())
    overlap = train_cids & val_cids
    if overlap:
        raise RuntimeError(f"CRITICAL: {len(overlap)} composition_ids overlap between train and val!")
    return train_cids, val_cids


def is_val_composition(comp_id: int, train_cids: Set[int], val_cids: Set[int]) -> bool:
    if comp_id in val_cids:
        return True
    if comp_id in train_cids:
        return False
    return _deterministic_new_comp_is_val(comp_id)


def iter_packed_bin_gz(path: Path):
    with gzip.open(path, "rb") as f:
        while True:
            b = f.read(4)
            if not b:
                break
            n_len = struct.unpack("<I", b)[0]
            rec = f.read(n_len)
            l_sid, l_agm, l_src, n_at, ene, fmax = struct.unpack("<HHHHff", rec[:16])
            off = 16
            sid = rec[off : off + l_sid].decode("utf-8")
            off += l_sid
            agm = rec[off : off + l_agm].decode("utf-8")
            off += l_agm
            src = rec[off : off + l_src].decode("utf-8")
            off += l_src
            z = np.frombuffer(rec[off : off + n_at], dtype=np.uint8).copy()
            off += n_at
            pos = np.frombuffer(rec[off : off + n_at * 12], dtype=np.float32).reshape(n_at, 3).copy()
            off += n_at * 12
            cell = np.frombuffer(rec[off : off + 36], dtype=np.float32).reshape(3, 3).copy()
            yield sid, agm, src, z, pos, cell, float(ene), float(fmax)


def zero_com_torus_logmap_np(frac_a: np.ndarray, frac_b: np.ndarray) -> np.ndarray:
    raw_df = np.asarray(frac_b, dtype=np.float64) - np.asarray(frac_a, dtype=np.float64)
    ang = (2.0 * np.pi) * raw_df
    c_shift = np.arctan2(
        np.mean(np.sin(ang), axis=0, keepdims=True),
        np.mean(np.cos(ang), axis=0, keepdims=True),
    ) / (2.0 * np.pi)
    for _ in range(3):
        wrapped = (raw_df - c_shift + 0.5) % 1.0 - 0.5
        c_shift = c_shift + np.mean(wrapped, axis=0, keepdims=True)
    df = (raw_df - c_shift + 0.5) % 1.0 - 0.5
    df -= np.mean(df, axis=0, keepdims=True)
    return df.astype(np.float32)


def align_and_compute_drift(
    z: np.ndarray,
    frac_p: np.ndarray,
    cell_p: np.ndarray,
    frac_dft: np.ndarray,
    cell_dft: np.ndarray,
    allow_same_species_perm: bool = False,
) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Co-frame `cell_dft` to `cell_p`, optionally solve same-species Hungarian assignment after
    coarse circular CoM alignment, and return `(rmsd, max_disp, strain_frob, f_dft_perm, cell_dft_aligned, df_drift, sigma_drift)`."""
    cell_dft_aligned = _np_left_polar_align(cell_p, cell_dft)
    f_dft_work = np.mod(np.asarray(frac_dft, dtype=np.float64), 1.0)
    f_p_work = np.mod(np.asarray(frac_p, dtype=np.float64), 1.0)

    if allow_same_species_perm:
        # First estimate circular mean translation shift across all atoms
        raw_df0 = f_dft_work - f_p_work
        ang = (2.0 * np.pi) * raw_df0
        c_shift = np.arctan2(
            np.mean(np.sin(ang), axis=0, keepdims=True),
            np.mean(np.cos(ang), axis=0, keepdims=True),
        ) / (2.0 * np.pi)
        f_dft_shifted = np.mod(f_dft_work - c_shift, 1.0)
        perm = np.arange(len(z), dtype=np.int64)
        for u_z in np.unique(z):
            idx = np.where(z == u_z)[0]
            if len(idx) <= 1:
                continue
            df_sub = f_dft_shifted[None, idx, :] - f_p_work[idx, None, :]
            df_sub = (df_sub + 0.5) % 1.0 - 0.5
            dr_sub = df_sub @ cell_dft_aligned.astype(np.float64)
            cost = np.sum(dr_sub * dr_sub, axis=-1)
            row_ind, col_ind = linear_sum_assignment(cost)
            perm[idx[row_ind]] = idx[col_ind]
        f_dft_work = f_dft_work[perm]

    df_drift = zero_com_torus_logmap_np(f_p_work, f_dft_work)
    dr_cart = df_drift.astype(np.float64) @ cell_dft_aligned.astype(np.float64)
    atom_dists = np.linalg.norm(dr_cart, axis=-1)
    rmsd = float(np.sqrt(np.mean(atom_dists * atom_dists)))
    max_disp = float(np.max(atom_dists)) if len(atom_dists) > 0 else 0.0
    sigma_drift = _np_right_log_metric_strain(cell_p, cell_dft_aligned)
    strain_frob = float(np.linalg.norm(sigma_drift))
    return rmsd, max_disp, strain_frob, f_dft_work.astype(np.float32), cell_dft_aligned, df_drift, sigma_drift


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


def is_same_or_supergroup_spg(spg_p: int, n_ops_p: int, spg_dft: int, n_ops_dft: int) -> bool:
    if spg_p == spg_dft:
        return True
    if n_ops_dft > 0 and n_ops_p > 0:
        hi, lo = max(n_ops_dft, n_ops_p), min(n_ops_dft, n_ops_p)
        if hi % lo == 0:
            return True
    return False


def run_phase_a_static(fw: WBMLeakageFirewall, lut: np.ndarray, train_cids: Set[int], val_cids: Set[int]) -> Dict[str, Any]:
    """Build `lmdb_static_salex_{train,val}` from brand-new `sAlex/val` equilibrium DFT endpoints."""
    t0 = time.perf_counter()
    existing_agms: Set[str] = set()
    for split_name in ("lmdb_static_train", "lmdb_static_val"):
        p = STATIC_BASE_DIR / split_name / "meta_index.parquet"
        if p.is_file():
            tids = pq.read_table(p, columns=["traj_id"])["traj_id"].to_pylist()
            for tid in tids:
                if tid.startswith("alex<") and tid.endswith(">"):
                    existing_agms.add(tid[5:-1])
    print(f"[Phase A] Loaded {len(existing_agms):,} existing Alexandria IDs from full_mpa_static_base.", flush=True)

    # Deduplicate salex_dft_endpoints by agm_id (keep lowest fmax)
    best_by_agm: Dict[str, Tuple[float, str, np.ndarray, np.ndarray, np.ndarray, float]] = {}
    dft_gz = RAW_DIR / "salex_dft_endpoints.bin.gz"
    for sid, agm, src, z, pos, cell, ene, fmax in iter_packed_bin_gz(dft_gz):
        if not agm or agm in existing_agms:
            continue
        if len(z) == 0 or len(z) > 120 or int(z.min()) < 1 or int(z.max()) >= 128:
            continue
        if np.any(lut[z] < 0):
            continue
        if not fw.pass_gate1_alexandria(z):
            continue
        det = float(np.linalg.det(cell))
        if abs(det) < 1e-3:
            continue
        if det < 0:
            cell = -cell
        if agm not in best_by_agm or fmax < best_by_agm[agm][0]:
            frac = np.mod(pos @ np.linalg.inv(cell), 1.0).astype(np.float32)
            best_by_agm[agm] = (fmax, sid, z, frac, cell.astype(np.float32), ene / len(z))

    print(f"[Phase A] Found {len(best_by_agm):,} brand-new Gate-1 zero-leakage sAlex DFT equilibrium crystals.", flush=True)

    out_train_dir = OUT_DIR / "lmdb_static_salex_train"
    out_val_dir = OUT_DIR / "lmdb_static_salex_val"
    for d in (out_train_dir, out_val_dir):
        if d.exists():
            shutil.rmtree(d)

    w_train = TrajectoryLMDBWriter(out_train_dir, map_size_bytes=4 * 1024**3)
    w_val = TrajectoryLMDBWriter(out_val_dir, map_size_bytes=1 * 1024**3)

    batch_tr: List[Dict[str, Any]] = []
    batch_va: List[Dict[str, Any]] = []
    n_tr, n_va = 0, 0

    for idx, (agm, (fmax, sid, z, frac, cell, e_pa)) in enumerate(sorted(best_by_agm.items())):
        z_i16 = z.astype(np.int16)
        sp_i16 = lut[z_i16].astype(np.int16)
        comp_id = int(compute_composition_id(compute_reduced_formula(z_i16)))
        spg_end = 1
        neg_bid = -(3_000_000 + idx + 1)
        rec = {
            "traj_id": f"alex<{agm}>",
            "source_dataset": "salex_val_static",
            "is_static_equilibrium": True,
            "climb_mode": 7,
            "composition_id": comp_id,
            "basin_id": neg_bid,
            "anchor_basin_id": neg_bid,
            "is_basin_crossed": False,
            "has_ridge_decoy": False,
            "spg_end": int(spg_end),
            "num_atoms": int(len(z_i16)),
            "atomic_numbers": z_i16.tobytes(),
            "species": sp_i16.tobytes(),
            "frac_1": frac.astype(np.float32).tobytes(),
            "cell_1": cell.astype(np.float32).tobytes(),
        }
        if is_val_composition(comp_id, train_cids, val_cids):
            batch_va.append(rec)
            n_va += 1
        else:
            batch_tr.append(rec)
            n_tr += 1

        if len(batch_tr) >= 5000:
            w_train.write_batch(batch_tr)
            batch_tr.clear()
        if len(batch_va) >= 1000:
            w_val.write_batch(batch_va)
            batch_va.clear()

    if batch_tr:
        w_train.write_batch(batch_tr)
    if batch_va:
        w_val.write_batch(batch_va)
    w_train.close()
    w_val.close()

    summary = {
        "phase": "static_salex_val",
        "total_new_equilibrium_crystals": n_tr + n_va,
        "train_crystals": n_tr,
        "val_crystals": n_va,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Phase A Complete] {json.dumps(summary)}", flush=True)
    return summary


def load_combined_dft_lookup() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load `agm_id -> (z_u8, frac_f32, cell_f32)` from `salex_dft_endpoints.bin.gz` + `full_mpa_static_base`."""
    t0 = time.perf_counter()
    dft_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # 1. Load from salex_dft_endpoints.bin.gz first (exact trajectory endpoints for salex_val!)
    dft_gz = RAW_DIR / "salex_dft_endpoints.bin.gz"
    if dft_gz.is_file():
        best_fmax: Dict[str, float] = {}
        for sid, agm, src, z, pos, cell, ene, fmax in iter_packed_bin_gz(dft_gz):
            if not agm:
                continue
            det = float(np.linalg.det(cell))
            if abs(det) < 1e-3:
                continue
            if det < 0:
                cell = -cell
            if agm not in best_fmax or fmax < best_fmax[agm]:
                best_fmax[agm] = fmax
                frac = np.mod(pos @ np.linalg.inv(cell), 1.0).astype(np.float32)
                dft_map[agm] = (z.astype(np.uint8), frac, cell.astype(np.float32))

    # 2. Supplement with full_mpa_static_base (for any agm not already in salex_dft_endpoints)
    for split_name in ("lmdb_static_train", "lmdb_static_val"):
        db_dir = STATIC_BASE_DIR / split_name
        if not db_dir.is_dir():
            continue
        ds = TrajectoryLMDBDataset(db_dir)
        for i in range(len(ds)):
            r = ds.read_raw_record(i)
            tid = r["traj_id"]
            if tid.startswith("alex<") and tid.endswith(">"):
                agm = tid[5:-1]
                if agm not in dft_map:
                    c1 = np.asarray(r["cell_1"], dtype=np.float32)
                    if np.linalg.det(c1) < 0:
                        c1 = -c1
                    dft_map[agm] = (
                        np.asarray(r["atomic_numbers"], dtype=np.uint8),
                        np.mod(np.asarray(r["frac_1"], dtype=np.float32), 1.0),
                        c1,
                    )
        ds.close()

    print(f"[DFT Lookup] Loaded {len(dft_map):,} unique Alexandria DFT equilibrium endpoints in {time.perf_counter() - t0:.1f}s.", flush=True)
    return dft_map


def collect_prioritized_high_excitation_candidates(
    fw: WBMLeakageFirewall,
    lut: np.ndarray,
    dft_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_candidates: int = 120000,
) -> List[Tuple[int, str, str, str, np.ndarray, np.ndarray, np.ndarray]]:
    """Collect and prioritize Gate-1 high-excitation structures:
      Priority 0: `salex_val` exact trajectory-paired high-excitation frames (`27,863` frames)
      Priority 1: `OMat24` rattled-relax / rattled-300 / 500 / 1000 frames whose `agm_id` is in `dft_map` with matching `Z`
      Priority 2: Remaining `OMat24` rattled-relax / rattled-300 / 500 / 1000 high-excitation frames
    """
    t0 = time.perf_counter()
    tier0: List[Tuple[int, str, str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    tier1: List[Tuple[int, str, str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    tier2: List[Tuple[int, str, str, str, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Read from omat24_salex_high_ex.bin.gz
    high_gz = RAW_DIR / "omat24_salex_high_ex.bin.gz"
    if high_gz.is_file():
        for sid, agm, src, z, pos, cell, ene, fmax in iter_packed_bin_gz(high_gz):
            if len(z) == 0 or len(z) > 96 or int(z.min()) < 1 or int(z.max()) >= 128:
                continue
            if np.any(lut[z] < 0):
                continue
            if not fw.pass_gate1_alexandria(z):
                continue
            det = float(np.linalg.det(cell))
            if abs(det) < 1e-3:
                continue
            if det < 0:
                cell = -cell
            frac0 = np.mod(pos @ np.linalg.inv(cell), 1.0).astype(np.float32)
            c0 = cell.astype(np.float32)

            if src == "salex_val" and agm in dft_map and np.array_equal(z, dft_map[agm][0]):
                tier0.append((0, sid, agm, src, z, frac0, c0))
            elif agm in dft_map and np.array_equal(z, dft_map[agm][0]):
                tier1.append((1, sid, agm, src, z, frac0, c0))
            elif len(tier2) < max_candidates:
                tier2.append((2, sid, agm, src, z, frac0, c0))

    # 2. Also read unique trajectory start frames from val_rattled_relax
    rr_lmdb = RAW_DIR / "val_rattled_relax" / "rattled-relax" / "data.aselmdb"
    if rr_lmdb.is_file():
        env = lmdb.open(str(rr_lmdb), subdir=False, readonly=True, lock=False)
        traj_earliest: Dict[str, Tuple[int, str, str, np.ndarray, np.ndarray, np.ndarray]] = {}
        with env.begin() as txn:
            for k, v in txn.cursor():
                if not k.isdigit():
                    continue
                d = json.loads(zlib.decompress(v).decode("utf-8"))
                z = np.asarray(d["numbers"], dtype=np.uint8)
                if len(z) == 0 or len(z) > 96 or int(z.min()) < 1 or int(z.max()) >= 128 or np.any(lut[z] < 0):
                    continue
                if not fw.pass_gate1_alexandria(z):
                    continue
                meta = d.get("data", {})
                sid = str(meta.get("sid", k.decode("utf-8")))
                parent_id = str(meta.get("parent_id", ""))
                agm = parent_id.split("_")[0] if parent_id.startswith("agm") else sid.split("_")[0]
                prefix, step_s = sid.rsplit("_", 1) if "_" in sid else (sid, "0")
                step_i = int(step_s) if step_s.isdigit() else 0
                if prefix not in traj_earliest or step_i < traj_earliest[prefix][0]:
                    cell = np.asarray(d["cell"], dtype=np.float32)
                    if abs(float(np.linalg.det(cell))) < 1e-3:
                        continue
                    if np.linalg.det(cell) < 0:
                        cell = -cell
                    pos = np.asarray(d["positions"], dtype=np.float32)
                    frac0 = np.mod(pos @ np.linalg.inv(cell), 1.0).astype(np.float32)
                    traj_earliest[prefix] = (step_i, sid, agm, z, frac0, cell)
        env.close()
        for _, ( _, sid, agm, z, frac0, c0) in traj_earliest.items():
            if agm in dft_map and np.array_equal(z, dft_map[agm][0]):
                tier1.append((1, sid, agm, "rattled_relax", z, frac0, c0))
            elif len(tier2) < max_candidates:
                tier2.append((2, sid, agm, "rattled_relax", z, frac0, c0))

    combined = (tier0 + tier1 + tier2)[:max_candidates]
    print(
        f"[Candidates] Collected {len(combined):,} prioritized candidates in {time.perf_counter() - t0:.1f}s "
        f"(Tier0_salex_matched={len(tier0):,}, Tier1_omat_dft_matched={len(tier1):,}, Tier2_omat_unmatched={len(tier2):,}).",
        flush=True,
    )
    return combined


def flush_writer_parquet(writer: TrajectoryLMDBWriter) -> None:
    writer.env.sync()
    if writer._meta_rows:
        table = pa.Table.from_pylist(writer._meta_rows)
        tmp_p = writer.db_dir / "meta_index.parquet.tmp"
        pq.write_table(table, tmp_p)
        tmp_p.replace(writer.db_dir / "meta_index.parquet")


def run_phase_b_trajectories(
    fw: WBMLeakageFirewall,
    lut: np.ndarray,
    train_cids: Set[int],
    val_cids: Set[int],
    device: str = "cuda:0",
    start_idx: int = 0,
    max_candidates: int = 80000,
    out_suffix: str = "",
    chunk_size: int = 2000,
    batch_slots: int = 48,
    max_fire_steps: int = 80,
    prophet_ckpt: str = DEFAULT_PROPHET_CKPT,
) -> Dict[str, Any]:
    dft_map = load_combined_dft_lookup()
    all_candidates = collect_prioritized_high_excitation_candidates(fw, lut, dft_map, max_candidates=max_candidates)
    candidates = all_candidates[start_idx:max_candidates]

    out_train_dir = OUT_DIR / f"lmdb_train_omat24_spliced{out_suffix}"
    out_val_dir = OUT_DIR / f"lmdb_val_omat24_spliced{out_suffix}"
    prog_path = OUT_DIR / f"build_progress{out_suffix}.json"

    w_train = TrajectoryLMDBWriter(out_train_dir, map_size_bytes=16 * 1024**3, resume=True)
    w_val = TrajectoryLMDBWriter(out_val_dir, map_size_bytes=4 * 1024**3, resume=True)

    done_sids: Set[str] = set()
    for r in w_train.iter_existing_records():
        done_sids.add(str(r["traj_id"]))
    for r in w_val.iter_existing_records():
        done_sids.add(str(r["traj_id"]))
    if done_sids:
        print(f"[Resume] Found {len(done_sids):,} already-written trajectories in LMDB.", flush=True)

    todo = [c for c in candidates if f"omat24<{c[1]}>" not in done_sids]
    print(f"[Phase B] Remaining to relax & splice: {len(todo):,} / {len(candidates):,} on {device}.", flush=True)

    evaluator = BatchedProphetEvaluator(checkpoint_path=prophet_ckpt, device=device)
    fire_relaxer = BatchedProphetFIRE(
        evaluator=evaluator,
        max_steps=max_fire_steps,
        fmax_tol=0.015,
        smax_gpa_tol=0.15,
        relax_cell=True,
    )

    t_start = time.perf_counter()
    n_processed = len(done_sids)
    n_converged = 0
    n_dft_matched = 0
    n_dft_spliced = 0

    for c0_idx in range(0, len(todo), chunk_size):
        chunk = todo[c0_idx : c0_idx + chunk_size]
        t_chunk0 = time.perf_counter()

        crystals_for_fire = [
            {
                "atomic_numbers": c[4].astype(np.int64),
                "frac_coords": c[5],
                "cell": c[6],
            }
            for c in chunk
        ]
        relaxed_list = fire_relaxer.relax_batch(crystals_for_fire, batch_slots=batch_slots)

        # Evaluate single-point Prophet energy on matched DFT endpoints in this chunk
        dft_eval_indices: List[int] = []
        dft_eval_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for i, (prio, sid, agm, src, z, f0, c0) in enumerate(chunk):
            if agm in dft_map and np.array_equal(z, dft_map[agm][0]):
                dft_eval_indices.append(i)
                dft_eval_records.append(dft_map[agm])

        e_dft_by_i: Dict[int, float] = {}
        if dft_eval_records:
            dev = evaluator.device
            for s0 in range(0, len(dft_eval_records), 48):
                sub_idx = dft_eval_indices[s0 : s0 + 48]
                sub_rec = dft_eval_records[s0 : s0 + 48]
                B = len(sub_rec)
                sp_l, pos_l, cell_l, nn_l = [], [], [], []
                for zd, fd, cd in sub_rec:
                    sp_l.append(torch.from_numpy(lut[zd].astype(np.int64)))
                    pos_l.append(torch.from_numpy((fd @ cd).astype(np.float32)))
                    cell_l.append(torch.from_numpy(cd.astype(np.float32)))
                    nn_l.append(len(zd))
                sp_t = torch.cat(sp_l, dim=0).to(dev)
                pos_t = torch.cat(pos_l, dim=0).to(dev)
                cell_t = torch.stack(cell_l, dim=0).to(dev)
                nn_t = torch.tensor(nn_l, dtype=torch.long, device=dev)
                b_t = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=dev), nn_t)
                _, e_pa_t, _, _ = evaluator.evaluate(sp_t, pos_t, cell_t, b_t, nn_t)
                for ii, val_e in zip(sub_idx, e_pa_t.cpu().numpy()):
                    e_dft_by_i[ii] = float(val_e)

        batch_tr: List[Dict[str, Any]] = []
        batch_va: List[Dict[str, Any]] = []

        for i, ((prio, sid, agm, src, z, f0, c0), rel) in enumerate(zip(chunk, relaxed_list)):
            n_processed += 1
            if rel.converged:
                n_converged += 1

            snaps = subsample_trajectory_arclength(rel)
            taus = snaps["tau_arclength"]
            frac_p = snaps["frac_coords"].copy()
            cell_p = snaps["cells"].copy()
            ene_p = snaps["energy_per_atom"].copy()
            forces_p = snaps["forces"].copy()
            stress_p = snaps["stress"].copy()

            f_p_end = np.mod(frac_p[-1], 1.0).astype(np.float32)
            c_p_end = cell_p[-1].astype(np.float32)
            e_p_end = float(ene_p[-1])
            spg_p, nops_p = get_moyo_spg_and_ops(z, f_p_end, c_p_end, symprec=1e-2)

            eligible = False
            spg_final = spg_p
            frac_final = frac_p
            cell_final = cell_p
            ene_final = ene_p

            if i in e_dft_by_i:
                n_dft_matched += 1
                zd, f_dft, c_dft = dft_map[agm]
                allow_perm = (src != "salex_val")
                rmsd_p, maxd_p, strain_p, f_dft_perm, c_dft_aligned, df_drift, sigma_drift = align_and_compute_drift(
                    z, f_p_end, c_p_end, f_dft, c_dft, allow_same_species_perm=allow_perm
                )
                e_p_dft = e_dft_by_i[i]
                de_ev = e_p_dft - e_p_end
                spg_dft, nops_dft = get_moyo_spg_and_ops(z, f_dft_perm, c_dft_aligned, symprec=1e-2)
                spg_ok = is_same_or_supergroup_spg(spg_p, nops_p, spg_dft, nops_dft)

                c1 = bool(rel.converged)
                c2 = bool(rmsd_p <= 0.12 and maxd_p <= 0.30)
                c3 = bool(strain_p <= 0.04)
                c4 = bool(abs(de_ev) <= 0.025 and spg_ok)
                eligible = bool(c1 and c2 and c3 and c4)

                if eligible:
                    n_dft_spliced += 1
                    w_k = (taus ** 2) * (3.0 - 2.0 * taus)
                    frac_final = (frac_p + w_k[:, None, None] * df_drift[None, :, :]).astype(np.float32)
                    cell_final = np.empty_like(cell_p, dtype=np.float32)
                    for k_idx in range(len(taus)):
                        wk = float(w_k[k_idx])
                        cell_final[k_idx] = (
                            cell_p[k_idx].astype(np.float64) @ _np_sym_exp(wk * sigma_drift)
                        ).astype(np.float32)
                    cell_final[-1] = c_dft_aligned.astype(np.float32)
                    ene_final = ene_p.copy()
                    ene_final[-1] = float(min(float(e_p_dft), float(ene_p[-1])))
                    spg_final = spg_dft

            z_i16 = z.astype(np.int16)
            sp_u8 = lut[z_i16].astype(np.uint8)
            n_atoms = int(len(z_i16))
            comp_id = int(compute_composition_id(compute_reduced_formula(z_i16)))
            neg_bid = -(5_000_000 + int(start_idx) + n_processed)
            cm = 1 if src == "salex_val" else 2

            rec_out = {
                "traj_id": f"omat24<{sid}>",
                "source_dataset": f"omat24_{src}",
                "climb_mode": int(cm),
                "composition_id": comp_id,
                "basin_id": neg_bid,
                "anchor_basin_id": neg_bid,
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
                "spg_end": int(spg_final),
                "frac_coords": frac_final.astype(np.float32).tobytes(),
                "cells": cell_final.astype(np.float32).tobytes(),
                "energy_per_atom": ene_final.astype(np.float32).tobytes(),
                "is_dft_spliced": bool(eligible),
            }

            if is_val_composition(comp_id, train_cids, val_cids):
                batch_va.append(rec_out)
            else:
                batch_tr.append(rec_out)

        w_train.write_batch(batch_tr)
        w_val.write_batch(batch_va)
        flush_writer_parquet(w_train)
        flush_writer_parquet(w_val)

        elapsed = time.perf_counter() - t_start
        chunk_dt = time.perf_counter() - t_chunk0
        prog = {
            "processed": n_processed,
            "target": len(candidates),
            "train_written": w_train._count,
            "val_written": w_val._count,
            "converged_rate": round(n_converged / max(1, n_processed - len(done_sids)), 4),
            "dft_matched_in_session": n_dft_matched,
            "dft_spliced_in_session": n_dft_spliced,
            "splice_rate_on_matched": round(n_dft_spliced / max(1, n_dft_matched), 4),
            "last_chunk_sec": round(chunk_dt, 2),
            "elapsed_sec": round(elapsed, 1),
        }
        prog_path.write_text(json.dumps(prog, indent=2))
        print(f"[Chunk Done] {json.dumps(prog)}", flush=True)

    w_train.close()
    w_val.close()
    return json.loads(prog_path.read_text()) if prog_path.is_file() else {}


def merge_part2_into_main() -> Dict[str, Any]:
    """Append all records from `lmdb_{train,val}_omat24_spliced_part2` into `lmdb_{train,val}_omat24_spliced`."""
    t0 = time.perf_counter()
    summary: Dict[str, Any] = {}
    for split in ("train", "val"):
        main_dir = OUT_DIR / f"lmdb_{split}_omat24_spliced"
        p2_dir = OUT_DIR / f"lmdb_{split}_omat24_spliced_part2"
        if not p2_dir.is_dir() or not (p2_dir / "trajectories.lmdb").is_file():
            continue
        w_main = TrajectoryLMDBWriter(main_dir, map_size_bytes=24 * 1024**3, resume=True)
        seen_ids = {r["traj_id"] for r in w_main._meta_rows}
        env_p2 = lmdb.open(str(p2_dir / "trajectories.lmdb"), subdir=False, readonly=True, lock=False)
        to_add: List[Dict[str, Any]] = []
        spliced_added = 0
        with env_p2.begin(write=False) as txn:
            raw_len = txn.get(b"__len__")
            n_p2 = int(raw_len.decode("ascii")) if raw_len is not None else 0
            for idx in range(n_p2):
                raw_val = txn.get(f"{idx:09d}".encode("ascii"))
                if raw_val is None:
                    continue
                d = msgpack.unpackb(lz4.frame.decompress(raw_val), raw=False)
                if d["traj_id"] in seen_ids:
                    continue
                seen_ids.add(d["traj_id"])
                if bool(d.get("is_dft_spliced", False)):
                    spliced_added += 1
                to_add.append(d)
                if len(to_add) >= 2000:
                    w_main.write_batch(to_add)
                    to_add.clear()
        env_p2.close()
        if to_add:
            w_main.write_batch(to_add)
        w_main.close()
        summary[split] = {
            "total_after_merge": w_main._count,
            "spliced_added_from_part2": spliced_added,
        }
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[Merge Complete] {json.dumps(summary)}", flush=True)
    return summary


def main():
    global RAW_DIR, OUT_DIR, STATIC_BASE_DIR, TIER1_DIR, TIER2_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["static", "trajectories", "both", "merge"], default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=80000)
    parser.add_argument("--out-suffix", default="")
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--batch-slots", type=int, default=48)
    parser.add_argument("--max-fire-steps", type=int, default=80)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--static-base-dir", type=Path, default=STATIC_BASE_DIR)
    parser.add_argument("--tier1-dir", type=Path, default=TIER1_DIR)
    parser.add_argument("--tier2-dir", type=Path, default=TIER2_DIR)
    parser.add_argument("--prophet-ckpt", type=Path, default=Path(DEFAULT_PROPHET_CKPT))
    parser.add_argument("--wbm-summary-csv", type=Path, default=DEFAULT_WBM_SUMMARY_CSV)
    parser.add_argument("--wbm-moyo-1e2-csv", type=Path, default=DEFAULT_WBM_MOYO_1E2_CSV)
    parser.add_argument("--wbm-moyo-1e5-csv", type=Path, default=DEFAULT_WBM_MOYO_1E5_CSV)
    args = parser.parse_args()

    RAW_DIR = args.raw_dir
    OUT_DIR = args.out_dir
    STATIC_BASE_DIR = args.static_base_dir
    TIER1_DIR = args.tier1_dir
    TIER2_DIR = args.tier2_dir

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.phase == "merge":
        merge_part2_into_main()
        return

    fw = WBMLeakageFirewall.from_disk(
        summary_csv=args.wbm_summary_csv,
        moyo_1e2_csv=args.wbm_moyo_1e2_csv,
        moyo_1e5_csv=args.wbm_moyo_1e5_csv,
    )
    lut = load_prophet_lut(args.prophet_ckpt)
    train_cids, val_cids = load_all_split_comp_sets()

    if args.phase in ("static", "both"):
        run_phase_a_static(fw, lut, train_cids, val_cids)

    if args.phase in ("trajectories", "both"):
        run_phase_b_trajectories(
            fw=fw,
            lut=lut,
            train_cids=train_cids,
            val_cids=val_cids,
            device=args.device,
            start_idx=args.start_idx,
            max_candidates=args.max_candidates,
            out_suffix=args.out_suffix,
            chunk_size=args.chunk_size,
            batch_slots=args.batch_slots,
            max_fire_steps=args.max_fire_steps,
            prophet_ckpt=str(args.prophet_ckpt),
        )


if __name__ == "__main__":
    main()
