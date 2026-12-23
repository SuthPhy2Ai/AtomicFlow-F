#!/usr/bin/env python3
"""V2.0 Hard-Regime (0.45-1.60 A) Inverse Trajectory Generator & Teacher-Surpassing Basin Tunneling.

Strictly additive V2.0 data pipeline producing LMDB records 100% schema-identical to Tier-1
(`TrajectoryLMDBWriter` + `meta_index.parquet`) inside isolated `data_store/tier2_hard_regime/`:

1. Strict Zero-Leakage & Split Disjointness:
   - 0% reduced-formula overlap with all 168,150 WBM formulas (`2026-11-19-wbm-summary.csv.gz`)
     across ALL generated & chemically transmuted structures, plus Gate-2 Moyo prototype verification.
   - 0% `composition_id` overlap between `train` and `val` (enforced against both Tier-1 anchors/LMDBs
     and deterministic Blake2b split ownership for newly transmuted compositions).

2. Three Hard-Regime Large-Displacement Initial State Generators (before `BatchedProphetFIRE`,
   `max_steps=350`, `fmax_thresh=0.03`):
   - `climb_mode=4` (35%): Controlled Pure Gradient Ascent (`-F_zc / rms(F_zc)` = `+grad_r E / ||grad_r E||`
     + uphill virial cell expansion/shear) pushing `0.45-1.25 A` across high energy barriers with
     hard repulsive-core guard `d_ij >= 0.76 * (r_i + r_j)`.
   - `climb_mode=5` (35%): WBM-Style Chemical Transmutation / Ionic-Radius Shock — substitutes an
     element in a clean anchor with a chemically compatible same/adjacent-group Prophet-supported
     element (verified 0% WBM formula overlap & 0% opposite-split overlap), rescaling cell volume by
     covalent-radius cubed ratio + anisotropic cell/site shock (`0.40-1.30 A`) with `d_ij >= 0.76*(r_i+r_j)`.
   - `climb_mode=6` (30%): High-Disorder Random / Symmetry-Broken Packing (`0.60-1.60 A` RMSD) —
     large SPD cell strain (`+-18-30%`) + heavy fractional randomization (`sigma = 0.25-0.45` frac /
     `0.8-1.8 A` Cart) followed by vectorized PBC soft-sphere repulsion projection `d_ij >= 0.78*(r_i+r_j)`.

3. Teacher-Surpassing Lowest-Basin Relabeling (`global_basin_tunneling`):
   - Within each composition cluster (including clean DFT/Prophet anchors & multi-trajectory endpoints),
     identifies global lowest-energy Prophet polymorph `(x_1*, L_1*)`.
   - Records `tunnel_frac_1` / `tunnel_cell_1` whenever a deeper basin (`<= E_local - 0.015 eV/atom`)
     lies within `< 1.50 A` Hungarian RMSD, and relabels shallow kinetic-trap endpoints
     (`E_end - E_ground > 0.025 eV/atom` and `rmsd_to_ground < 1.20 A`) to the exact O(3) x T^3 x S_N
     co-aligned ground-state basin so 1-step Flow learns to tunnel across local FIRE2.0 traps.

4. Crash-Safe Sharding & Tier-1 + Tier-2 Non-Destructive Merging:
   - Supports `--shard_id` / `--num_shards`, automatic crash-safe per-`macro_chunk` resume,
     `--merge_only` (merges Tier-2 shards + global cross-shard tunneling check), and
     `--merge_with_tier1` (builds `tier2_hard_regime/lmdb_{train,val}_combined` without touching `tier1_100k`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import pickle
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import lmdb
import lz4.frame
import msgpack
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from ase.data import covalent_radii
from scipy.optimize import linear_sum_assignment

from prophet_flow.data import (
    BatchedProphetEvaluator,
    BatchedProphetFIRE,
    ClimbedCrystalSample,
    PolymorphBasinRegistry,
    RelaxedTrajectoryResult,
    TrajectoryLMDBWriter,
    WBMLeakageFirewall,
    compute_composition_id,
    compute_reduced_formula,
    min_covalent_distance_ratio,
    parse_formula_string,
    subsample_trajectory_arclength,
    unpack_lmdb_bytes,
)
from prophet_flow.data.leakage_firewall import DEFAULT_FIREWALL_CACHE_V3
from prophet_flow.data.batched_prophet_fire import build_pbc_radius_graph_gpu, sym_matrix_exp
from prophet_flow.data.inverse_climbing import (
    check_cell_angles_ok,
    compute_quartic_core_guard,
    enforce_hard_core_guard,
    sample_voigt_log_strain,
)
from prophet_flow.data.trajectory_lmdb import _np_left_polar_align, _np_right_log_metric_strain

HARD_MODE_NAMES = {
    4: "pure_grad_ascent",
    5: "wbm_chem_transmute",
    6: "high_disorder_pack",
}

DEFAULT_TIER1_ROOT = "data_store/tier1_100k"
DEFAULT_OUTPUT_ROOT = "data_store/tier2_hard_regime"
DEFAULT_PROPHET_CKPT = "checkpoints/prophet-oame-mbd.pt"
DEFAULT_WBM_SUMMARY_CSV = "data/wbm/2026-11-19-wbm-summary.csv.gz"
DEFAULT_WBM_MOYO_1E2_CSV = "data/wbm/2026-11-19-dft-geo-opt-symprec=1e-2-moyo=0.22.0.csv.gz"
DEFAULT_WBM_MOYO_1E5_CSV = "data/wbm/2026-11-19-dft-geo-opt-symprec=1e-5-moyo=0.22.0.csv.gz"

_COV_RADII = np.maximum(np.asarray(covalent_radii, dtype=np.float64), 0.32)

# Periodic families (ordered by chemical similarity; adjacent-group neighbors appended below)
_PERIODIC_FAMILIES: List[List[int]] = [
    [1, 9, 17, 35, 53],                                              # H + Halogens
    [3, 11, 19, 37, 55],                                             # Alkali metals
    [4, 12, 20, 38, 56],                                             # Alkaline earth metals
    [21, 39, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71],  # Group 3 + Lanthanides
    [89, 90, 91, 92, 93, 94],                                        # Light Actinides
    [22, 40, 72],                                                    # Group 4 (Ti, Zr, Hf)
    [23, 41, 73],                                                    # Group 5 (V, Nb, Ta)
    [24, 42, 74],                                                    # Group 6 (Cr, Mo, W)
    [25, 43, 75],                                                    # Group 7 (Mn, Tc, Re)
    [26, 44, 76],                                                    # Group 8 (Fe, Ru, Os)
    [27, 45, 77],                                                    # Group 9 (Co, Rh, Ir)
    [28, 46, 78],                                                    # Group 10 (Ni, Pd, Pt)
    [29, 47, 79],                                                    # Group 11 (Cu, Ag, Au)
    [30, 48, 80],                                                    # Group 12 (Zn, Cd, Hg)
    [5, 13, 31, 49, 81],                                             # Group 13 (B, Al, Ga, In, Tl)
    [6, 14, 32, 50, 82],                                             # Group 14 (C, Si, Ge, Sn, Pb)
    [7, 15, 33, 51, 83],                                             # Group 15 (N, P, As, Sb, Bi)
    [8, 16, 34, 52],                                                 # Group 16 (O, S, Se, Te)
    [2, 10, 18, 36, 54],                                             # Noble gases
]

# Cross-group chemically compatible neighbors (adjacent transition-metal rows & diagonal relationships)
_ADJACENT_GROUP_PAIRS: List[Tuple[List[int], List[int]]] = [
    ([3, 11], [12, 20]),
    ([12, 20, 38], [30, 48, 21, 39]),
    ([21, 39, 57], [22, 40, 72, 13, 31, 49]),
    ([22, 40, 72], [23, 41, 73, 50]),
    ([23, 41, 73], [24, 42, 74]),
    ([24, 42, 74], [25, 43, 75, 26]),
    ([25, 43, 75], [26, 44, 76, 27]),
    ([26, 44, 76], [27, 45, 77, 28]),
    ([27, 45, 77], [28, 46, 78, 29]),
    ([28, 46, 78], [29, 47, 79, 30]),
    ([29, 47, 79], [30, 48, 80, 11]),
    ([30, 48, 80], [12, 31, 49]),
    ([5, 13, 31, 49, 81], [14, 32, 50, 21, 39]),
    ([6, 14, 32, 50, 82], [13, 31, 15, 33, 51]),
    ([7, 15, 33, 51, 83], [14, 32, 16, 34, 52]),
    ([8, 16, 34, 52], [9, 17, 35, 53, 7, 15]),
]


def load_prophet_supported_z(prophet_ckpt: str = DEFAULT_PROPHET_CKPT) -> Set[int]:
    """Read Prophet's supported atomic numbers from the 1st-line JSON header (zero GPU memory)."""
    p = Path(prophet_ckpt)
    if p.is_file():
        try:
            with open(p, "rb") as f:
                header = json.loads(f.readline().decode("utf-8"))
            if "atomic_numbers" in header:
                return {int(z) for z in header["atomic_numbers"]}
        except Exception:
            pass
    # Fallback to Prophet-OAME-MBD canonical 89-element table (Z=1..94 minus Po, At, Rn, Fr, Ra)
    return {z for z in range(1, 95) if z not in (84, 85, 86, 87, 88)}


def build_chemical_substitution_table(supported_z: Set[int]) -> Dict[int, List[int]]:
    """Build prioritized chemical transmutation candidates per element (isovalent first, adjacent second)."""
    same_fam: Dict[int, List[int]] = defaultdict(list)
    adj_fam: Dict[int, List[int]] = defaultdict(list)

    for fam in _PERIODIC_FAMILIES:
        valid_fam = [z for z in fam if z in supported_z]
        for z in valid_fam:
            peers = [p for p in valid_fam if p != z]
            # Sort same-group peers by closeness in covalent radius
            peers.sort(key=lambda p: abs(float(_COV_RADII[p] - _COV_RADII[z])))
            for p in peers:
                if p not in same_fam[z]:
                    same_fam[z].append(p)

    for grp_a, grp_b in _ADJACENT_GROUP_PAIRS:
        va = [z for z in grp_a if z in supported_z]
        vb = [z for z in grp_b if z in supported_z]
        for za in va:
            for zb in vb:
                if zb != za and zb not in same_fam[za] and zb not in adj_fam[za]:
                    adj_fam[za].append(zb)
                if za != zb and za not in same_fam[zb] and za not in adj_fam[zb]:
                    adj_fam[zb].append(za)

    table: Dict[int, List[int]] = {}
    for z in sorted(supported_z):
        adj_sorted = sorted(
            adj_fam[z],
            key=lambda p: abs(float(_COV_RADII[p] - _COV_RADII[z])),
        )
        combined = same_fam[z] + [p for p in adj_sorted if p not in same_fam[z]]
        # Filter out extreme radius mismatches (> 1.85x or < 0.52x) that would shatter coordination
        filtered = [
            p
            for p in combined
            if 0.52 <= float(_COV_RADII[p] / max(_COV_RADII[z], 0.32)) <= 1.85
        ]
        table[z] = filtered if filtered else combined
    return table


class HardRegimeSplitGuard:
    """Enforces 100% zero WBM formula overlap AND 100% zero train-val composition overlap."""

    def __init__(
        self,
        wbm_reduced_formulas: Set[str],
        known_train_comp_ids: Set[int],
        known_val_comp_ids: Set[int],
        val_ratio: float = 0.05,
        seed: int = 42,
    ) -> None:
        overlap = known_train_comp_ids & known_val_comp_ids
        if overlap:
            raise ValueError(
                f"CRITICAL LEAKAGE: {len(overlap)} composition_ids overlap between known train and val!"
            )
        self.wbm_reduced_formulas = {parse_formula_string(str(rf)) for rf in wbm_reduced_formulas}
        self.known_train_comp_ids = set(known_train_comp_ids)
        self.known_val_comp_ids = set(known_val_comp_ids)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)

    def _deterministic_new_comp_owner(self, comp_id: int) -> str:
        payload = f"prophet_flow_v2_hard:{self.seed}:{int(comp_id)}".encode("utf-8")
        u64 = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)
        u01 = float(u64) / float(2**64)
        return "val" if u01 < self.val_ratio else "train"

    def is_valid_for_split(self, reduced_formula: str, comp_id: int, split_name: str) -> bool:
        rf = parse_formula_string(str(reduced_formula))
        if rf in self.wbm_reduced_formulas:
            return False
        cid = compute_composition_id(rf)
        raw_cid = int(comp_id) if comp_id is not None and int(comp_id) > 0 else cid
        cids_to_check = {cid, raw_cid}
        if split_name == "train":
            if cids_to_check & self.known_val_comp_ids:
                return False
            if cids_to_check & self.known_train_comp_ids:
                return True
            return self._deterministic_new_comp_owner(cid) == "train"
        if split_name == "val":
            if cids_to_check & self.known_train_comp_ids:
                return False
            if cids_to_check & self.known_val_comp_ids:
                return True
            return self._deterministic_new_comp_owner(cid) == "val"
        raise ValueError(f"Unknown split_name: {split_name}")


def load_or_cache_firewall(
    summary_csv: Path = Path(DEFAULT_WBM_SUMMARY_CSV),
    moyo_1e2_csv: Path = Path(DEFAULT_WBM_MOYO_1E2_CSV),
    moyo_1e5_csv: Path = Path(DEFAULT_WBM_MOYO_1E5_CSV),
    cache_dir: Optional[Path] = None,
) -> WBMLeakageFirewall:
    """Load v3 3-Gate WBM firewall using built-in `.wbm_firewall_cache_v3.pkl` (<0.5s reload)."""
    cache_path = (
        Path(cache_dir) / ".wbm_firewall_cache_v3.pkl"
        if cache_dir is not None
        else DEFAULT_FIREWALL_CACHE_V3
    )
    return WBMLeakageFirewall.from_disk(
        summary_csv=Path(summary_csv),
        moyo_1e2_csv=Path(moyo_1e2_csv),
        moyo_1e5_csv=Path(moyo_1e5_csv),
        cache_path=cache_path,
    )


def _normalize_anchor_dict(raw: Dict[str, Any], idx: int) -> Dict[str, Any]:
    z = np.asarray(raw["atomic_numbers"], dtype=np.int64).reshape(-1)
    f = np.mod(np.asarray(raw["frac_coords"], dtype=np.float32).reshape(len(z), 3), 1.0)
    c = np.asarray(raw["cell"], dtype=np.float32).reshape(3, 3)
    if np.linalg.det(c) < 0:
        c = -c
    rf = parse_formula_string(str(raw.get("reduced_formula") or compute_reduced_formula(z)))
    cid = int(raw.get("composition_id") or compute_composition_id(rf))
    aid = str(raw.get("anchor_id") or f"anc_{idx:06d}")
    src = str(raw.get("source_dataset") or "tier1_anchor")
    epa = float(raw.get("energy_per_atom", 0.0))
    bid = int(raw.get("basin_id") or PolymorphBasinRegistry._mint_basin_id(cid, int(raw.get("spg_num", 1)), epa, 0))
    return {
        "anchor_id": aid,
        "source_dataset": src,
        "reduced_formula": rf,
        "composition_id": cid,
        "basin_id": bid,
        "spg_num": int(raw.get("spg_num", 1)),
        "atomic_numbers": z,
        "frac_coords": f,
        "cell": c,
        "energy_per_atom": epa,
        "final_fmax": float(raw.get("final_fmax", 0.0)),
        "final_smax_gpa": float(raw.get("final_smax_gpa", 0.0)),
    }


def load_anchors_auto(
    anchors_dir: Path,
    split_name: str,
    explicit_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Auto-detect and load anchor list from `.parquet` or `.pt` (`anchors_{split}.parquet` or `{split}_anchors.pt`)."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            anchors_dir / f"anchors_{split_name}.parquet",
            anchors_dir / f"{split_name}_anchors.parquet",
            anchors_dir / f"{split_name}_anchors.pt",
            anchors_dir / f"anchors_{split_name}.pt",
        ]
    )
    chosen: Optional[Path] = None
    for p in candidates:
        if p.is_file():
            chosen = p
            break
    if chosen is None:
        raise FileNotFoundError(
            f"Could not find {split_name} anchors in {anchors_dir} (checked {[str(c) for c in candidates]})"
        )

    if chosen.suffix == ".parquet":
        df = pd.read_parquet(chosen)
        rows = df.to_dict(orient="records")
        return [_normalize_anchor_dict(r, i) for i, r in enumerate(rows)]

    raw_list = torch.load(chosen, map_location="cpu", weights_only=False)
    return [_normalize_anchor_dict(r, i) for i, r in enumerate(raw_list)]


def select_chemical_transmutation(
    atomic_numbers: np.ndarray,
    split_name: str,
    sub_table: Dict[int, List[int]],
    split_guard: HardRegimeSplitGuard,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, str, int, float]]:
    """Select a chemically compatible substitution `z_new` with 0% WBM overlap and 0% split leakage.

    Returns `(z_new, reduced_formula_new, comp_id_new, linear_radius_scale)` or `None`.
    """
    z_orig = np.asarray(atomic_numbers, dtype=np.int64)
    uniq_elems = sorted(set(int(x) for x in z_orig))
    rng_order = list(uniq_elems)
    rng.shuffle(rng_order)

    orig_vol_proxy = float(np.sum(_COV_RADII[z_orig] ** 3))

    # Pass 1: Full species substitution (classic WBM step-1/2 prototype elemental substitution)
    for z_src in rng_order:
        cands = list(sub_table.get(z_src, []))
        if not cands:
            continue
        # Mix top chemically closest peers with controlled stochasticity
        top_k = cands[: min(6, len(cands))]
        rest = cands[min(6, len(cands)) :]
        rng.shuffle(top_k)
        rng.shuffle(rest)
        for z_dst in top_k + rest:
            z_new = z_orig.copy()
            z_new[z_new == z_src] = int(z_dst)
            rf_new = compute_reduced_formula(z_new)
            cid_new = compute_composition_id(rf_new)
            if split_guard.is_valid_for_split(rf_new, cid_new, split_name):
                new_vol_proxy = float(np.sum(_COV_RADII[z_new] ** 3))
                s_rad = float((new_vol_proxy / max(orig_vol_proxy, 1e-6)) ** (1.0 / 3.0))
                s_rad = float(np.clip(s_rad, 0.78, 1.32))
                return z_new, rf_new, cid_new, s_rad

    # Pass 2: Ordered partial site substitution when full substitution hits WBM formulas
    for z_src in rng_order:
        sites = np.where(z_orig == z_src)[0]
        if len(sites) < 2:
            continue
        cands = list(sub_table.get(z_src, []))
        rng.shuffle(cands)
        n_sub = max(1, len(sites) // 2)
        for z_dst in cands[:8]:
            chosen_sites = rng.choice(sites, size=n_sub, replace=False)
            z_new = z_orig.copy()
            z_new[chosen_sites] = int(z_dst)
            rf_new = compute_reduced_formula(z_new)
            cid_new = compute_composition_id(rf_new)
            if split_guard.is_valid_for_split(rf_new, cid_new, split_name):
                new_vol_proxy = float(np.sum(_COV_RADII[z_new] ** 3))
                s_rad = float((new_vol_proxy / max(orig_vol_proxy, 1e-6)) ** (1.0 / 3.0))
                s_rad = float(np.clip(s_rad, 0.78, 1.32))
                return z_new, rf_new, cid_new, s_rad

    return None


def compute_initial_displacement_rmsd(
    frac_a: np.ndarray,
    cell_a: np.ndarray,
    frac_b: np.ndarray,
    cell_b: np.ndarray,
) -> float:
    """Compute combined atomic minimum-image + lattice deformation RMSD (in A) from anchor to initial state."""
    df = np.asarray(frac_b, dtype=np.float64) - np.asarray(frac_a, dtype=np.float64)
    df = df - np.round(df)
    df = df - np.mean(df, axis=0, keepdims=True)
    c_mid = 0.5 * (np.asarray(cell_a, dtype=np.float64) + np.asarray(cell_b, dtype=np.float64))
    dr_atom = df @ c_mid
    msd_atom = float(np.mean(np.sum(dr_atom ** 2, axis=-1)))
    # Include lattice metric mismatch contribution at characteristic 2.5 A bond scale
    sig = _np_right_log_metric_strain(cell_a, cell_b)
    msd_cell = float((2.2 ** 2) * np.sum(sig ** 2) / 3.0)
    return float(np.sqrt(msd_atom + msd_cell))


def generate_mode4_pure_gradient_ascent_batch(
    anchors: Sequence[Dict[str, Any]],
    evaluator: BatchedProphetEvaluator,
    seed: int = 42,
    ascent_steps: int = 14,
    alpha_core: float = 0.76,
    min_disp_a: float = 0.45,
    max_disp_a: float = 1.25,
    max_atoms_per_subbatch: int = 1600,
) -> List[ClimbedCrystalSample]:
    """`climb_mode=4` (35%): Controlled Pure Gradient Ascent (`-F_zc / rms(F_zc)` = `+grad_r E / ||grad_r E||`
    + uphill virial cell expansion/shear) pushing `0.45-1.25 A` across energy barriers with core guard >= 0.76."""
    if not anchors:
        return []

    total_atoms = sum(int(len(a["atomic_numbers"])) for a in anchors)
    if len(anchors) > 1 and total_atoms > max_atoms_per_subbatch:
        combined: List[ClimbedCrystalSample] = []
        sub: List[Dict[str, Any]] = []
        sub_n = 0
        base = 0
        for anc in anchors:
            na = int(len(anc["atomic_numbers"]))
            if sub and (sub_n + na > max_atoms_per_subbatch):
                part = generate_mode4_pure_gradient_ascent_batch(
                    sub,
                    evaluator=evaluator,
                    seed=seed + 977 * (base + 1),
                    ascent_steps=ascent_steps,
                    alpha_core=alpha_core,
                    min_disp_a=min_disp_a,
                    max_disp_a=max_disp_a,
                    max_atoms_per_subbatch=max_atoms_per_subbatch,
                )
                for loc_i, item in enumerate(part):
                    item.anchor_index = base + loc_i
                combined.extend(part)
                base += len(sub)
                sub = []
                sub_n = 0
            sub.append(anc)
            sub_n += na
        if sub:
            part = generate_mode4_pure_gradient_ascent_batch(
                sub,
                evaluator=evaluator,
                seed=seed + 977 * (base + 1),
                ascent_steps=ascent_steps,
                alpha_core=alpha_core,
                min_disp_a=min_disp_a,
                max_disp_a=max_disp_a,
                max_atoms_per_subbatch=max_atoms_per_subbatch,
            )
            for loc_i, item in enumerate(part):
                item.anchor_index = base + loc_i
            combined.extend(part)
        return combined

    device = evaluator.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    B = len(anchors)

    z_list = [np.asarray(a["atomic_numbers"], dtype=np.int64) for a in anchors]
    f_anc_list = [np.mod(np.asarray(a["frac_coords"], dtype=np.float32), 1.0) for a in anchors]
    c_anc_list = [np.asarray(a["cell"], dtype=np.float32) for a in anchors]
    n_list = [len(z) for z in z_list]
    offsets_cpu = [0] + list(itertools.accumulate(n_list))
    total_n = offsets_cpu[-1]

    n_node = torch.tensor(n_list, dtype=torch.long, device=device)
    batch = torch.repeat_interleave(torch.arange(B, device=device), n_node, output_size=total_n)
    z_t = torch.cat([torch.from_numpy(z).to(device) for z in z_list], dim=0)
    sp_t = torch.cat([torch.from_numpy(evaluator.z_to_species_np(z)).to(device) for z in z_list], dim=0)
    frac_anc = torch.cat([torch.from_numpy(f).to(device) for f in f_anc_list], dim=0)
    cell_anc = torch.stack([torch.from_numpy(c).to(device) for c in c_anc_list], dim=0)

    # Target RMSD per crystal in [0.45, 1.25] A
    target_rmsd = min_disp_a + (max_disp_a - min_disp_a) * torch.rand((B,), generator=gen, device=device)

    # 1) Initial symmetry-breaking zero-CoM kick (0.22-0.34 A) + tensile/shear strain kick
    # so exact equilibrium forces become non-zero and dense 2-atom cells have clearance for 0.45-1.25 A climb.
    eye = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
    sig_init = sample_voigt_log_strain(B, sigma_iso=0.055, sigma_dev=0.055, max_frob=0.22, generator=gen, device=device)
    sig_init = sig_init + 0.055 * eye  # tensile expansion clearance for barrier crossing without core jam
    cand_cell = torch.bmm(cell_anc, sym_matrix_exp(sig_init))
    cell = torch.where(check_cell_angles_ok(cand_cell, 48.0, 132.0).view(B, 1, 1), cand_cell, cell_anc * 1.08)

    kick_dir = torch.randn((total_n, 3), generator=gen, device=device)
    k_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), kick_dir)
    kick_dir = kick_dir - (k_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
    k_rms = torch.sqrt(
        torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(kick_dir * kick_dir, dim=-1))
        / n_node.float().clamp(min=1.0)
    ).clamp(min=1e-8)
    kick_amp = 0.24 + 0.10 * torch.rand((B,), generator=gen, device=device)
    dr_init = (kick_amp / k_rms)[batch].unsqueeze(-1) * kick_dir
    inv_c = torch.linalg.inv(cell.double()).to(frac_anc.dtype)
    df_init = torch.bmm(dr_init.unsqueeze(1), inv_c[batch]).squeeze(1)
    df_init_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df_init)
    df_init = df_init - (df_init_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
    frac_unwrap = frac_anc + df_init

    frac_w, cell = enforce_hard_core_guard(z_t, frac_unwrap, cell, batch, n_node, alpha_core=alpha_core)
    # Recover unwrapped displacement relative to frac_anc
    df_cur = frac_w - frac_anc
    df_cur = df_cur - torch.round(df_cur)
    df_cur_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df_cur)
    df_cur = df_cur - (df_cur_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
    frac_unwrap = frac_anc + df_cur

    pos0 = torch.bmm(torch.remainder(frac_anc, 1.0).unsqueeze(1), cell_anc[batch]).squeeze(1)
    _, e_anc_pa, _, _ = evaluator.evaluate(sp_t, pos0, cell_anc, batch, n_node)

    ridge_frac = torch.remainder(frac_unwrap, 1.0).clone()
    ridge_cell = cell.clone()
    ridge_e_pa = e_anc_pa.clone()
    ridge_fmax = torch.zeros((B,), dtype=torch.float32, device=device)
    has_ridge = torch.zeros((B,), dtype=torch.bool, device=device)

    step_size_a = 0.135
    strain_step = 0.016

    for _ in range(ascent_steps):
        # Measure current unwrapped RMSD from anchor
        df_rel = frac_unwrap - frac_anc
        c_mid = 0.5 * (cell_anc + cell)
        dr_rel = torch.bmm(df_rel.unsqueeze(1), c_mid[batch]).squeeze(1)
        cur_rmsd = torch.sqrt(
            torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(dr_rel * dr_rel, dim=-1))
            / n_node.float().clamp(min=1.0)
        )
        active = cur_rmsd < target_rmsd
        if not bool(torch.any(active).item()):
            break

        pos = torch.bmm(torch.remainder(frac_unwrap, 1.0).unsqueeze(1), cell[batch]).squeeze(1)
        _, e_pa, forces, stress = evaluator.evaluate(sp_t, pos, cell, batch, n_node)
        _, f_core, _ = compute_quartic_core_guard(
            z_t, pos, cell, batch, alpha_core=alpha_core + 0.04, kappa_core=65.0
        )

        # Record highest-barrier ridge state along uphill ascent
        f_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), forces)
        f_zc = forces - (f_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
        f_norms = torch.linalg.norm(f_zc, dim=-1)
        fmax_b = torch.zeros((B,), device=device).scatter_reduce_(0, batch, f_norms, reduce="amax", include_self=False)
        better_ridge = ((e_pa - e_anc_pa) > 0.02) & (e_pa > ridge_e_pa)
        if bool(torch.any(better_ridge).item()):
            has_ridge = has_ridge | better_ridge
            ridge_e_pa = torch.where(better_ridge, e_pa, ridge_e_pa)
            ridge_fmax = torch.where(better_ridge, fmax_b, ridge_fmax)
            ridge_cell = torch.where(better_ridge.view(B, 1, 1), cell, ridge_cell)
            ridge_frac = torch.where(better_ridge[batch].unsqueeze(-1), torch.remainder(frac_unwrap, 1.0), ridge_frac)

        # Pure potential energy gradient is grad_r E = -F_zc (climbs UPHILL away from minimum!)
        # Combine normalized uphill gradient with repulsive core guard f_core so atoms never fuse.
        grad_up = -f_zc
        g_rms = torch.sqrt(
            torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(grad_up * grad_up, dim=-1))
            / n_node.float().clamp(min=1.0)
        ).clamp(min=1e-6)
        dir_up = grad_up / g_rms[batch].unsqueeze(-1)
        rem_dist = (target_rmsd - cur_rmsd).clamp(min=0.0, max=step_size_a)
        dr_step = rem_dist[batch].unsqueeze(-1) * dir_up + torch.clamp(0.015 * f_core, min=-0.06, max=0.06)
        dr_step = torch.clamp(dr_step, min=-0.14, max=0.14) * active[batch].unsqueeze(-1).float()

        # Uphill virial cell expansion/shear (+sym(stress) normalized, biased slightly expansive)
        st_sym = 0.5 * (stress + stress.transpose(-1, -2))
        st_norm = torch.linalg.norm(st_sym.reshape(B, 9), dim=-1).clamp(min=1e-6).view(B, 1, 1)
        d_sig = (strain_step * (st_sym / st_norm) + 0.0025 * eye) * active.view(B, 1, 1).float()
        cand_cell = torch.bmm(cell, sym_matrix_exp(d_sig))
        ok_ang = check_cell_angles_ok(cand_cell, 48.0, 132.0)
        # Keep total cell strain Frobenius norm <= 0.24
        inv_anc = torch.linalg.inv(cell_anc.double()).to(cell.dtype)
        rel_ratio = torch.bmm(cand_cell, inv_anc) - eye
        ok_strain = torch.linalg.norm(rel_ratio.reshape(B, 9), dim=-1) <= 0.28
        cell = torch.where((ok_ang & ok_strain).view(B, 1, 1), cand_cell, cell)

        inv_c = torch.linalg.inv(cell.double()).to(frac_anc.dtype)
        df_step = torch.bmm(dr_step.unsqueeze(1), inv_c[batch]).squeeze(1)
        df_step_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df_step)
        df_step = df_step - (df_step_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
        frac_unwrap = frac_unwrap + df_step

    # Enforce hard repulsive-core guard d_ij >= 0.76 * (r_i + r_j) and clamp RMSD in [0.45, 1.25] A
    frac_final = torch.remainder(frac_unwrap, 1.0)
    frac_final, cell = enforce_hard_core_guard(z_t, frac_final, cell, batch, n_node, alpha_core=alpha_core, max_iters=30)

    # Guarantee combined RMSD in [min_disp_a, max_disp_a] even if core projection relaxed a ultra-dense 2-atom cell
    df_chk = frac_final - frac_anc
    df_chk = df_chk - torch.round(df_chk)
    df_chk_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df_chk)
    df_chk = df_chk - (df_chk_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
    c_mid_f = 0.5 * (cell_anc + cell)
    dr_chk = torch.bmm(df_chk.unsqueeze(1), c_mid_f[batch]).squeeze(1)
    msd_atom = (
        torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(dr_chk * dr_chk, dim=-1))
        / n_node.float().clamp(min=1.0)
    )
    # Clip excessive atomic excursion > max_disp_a * 0.92 before final core guard
    over_mask = msd_atom > ((max_disp_a * 0.92) ** 2)
    if bool(torch.any(over_mask).item()):
        shrink = torch.where(over_mask, (max_disp_a * 0.90) / torch.sqrt(msd_atom.clamp(min=1e-6)), torch.ones_like(msd_atom))
        frac_final = torch.remainder(frac_anc + df_chk * shrink[batch].unsqueeze(-1), 1.0)
        frac_final, cell = enforce_hard_core_guard(
            z_t, frac_final, cell, batch, n_node, alpha_core=alpha_core, max_iters=25
        )
        df_chk = frac_final - frac_anc
        df_chk = df_chk - torch.round(df_chk)
        df_chk_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df_chk)
        df_chk = df_chk - (df_chk_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
        c_mid_f = 0.5 * (cell_anc + cell)
        dr_chk = torch.bmm(df_chk.unsqueeze(1), c_mid_f[batch]).squeeze(1)
        msd_atom = (
            torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(dr_chk * dr_chk, dim=-1))
            / n_node.float().clamp(min=1.0)
        )

    inv_anc_f = torch.linalg.inv(cell_anc.double()).to(cell.dtype)
    approx_sig = 0.5 * ((torch.bmm(cell, inv_anc_f) - eye) + (torch.bmm(cell, inv_anc_f) - eye).transpose(-1, -2))
    msd_cell = (2.2 ** 2) * torch.sum(approx_sig.reshape(B, 9) ** 2, dim=-1) / 3.0
    tot_rmsd = torch.sqrt(msd_atom + msd_cell)
    too_small = tot_rmsd < (min_disp_a + 0.03)
    if bool(torch.any(too_small).item()):
        extra_sig = sample_voigt_log_strain(B, sigma_iso=0.14, sigma_dev=0.11, max_frob=0.34, generator=gen, device=device)
        extra_sig = extra_sig + 0.12 * eye  # tensile boost opens cell & guarantees >= 0.45 A combined RMSD
        ef = torch.linalg.norm(extra_sig.reshape(B, 9), dim=-1).clamp(min=1e-6)
        extra_sig = torch.where((ef < 0.36).view(B, 1, 1), extra_sig * (0.38 / ef).view(B, 1, 1), extra_sig)
        cand_c2 = torch.bmm(cell_anc, sym_matrix_exp(extra_sig))
        cand_c2 = torch.where(check_cell_angles_ok(cand_c2, 48.0, 132.0).view(B, 1, 1), cand_c2, cell_anc * 1.24)
        cell = torch.where(too_small.view(B, 1, 1), cand_c2, cell)
        frac_final, cell = enforce_hard_core_guard(
            z_t, frac_final, cell, batch, n_node, alpha_core=alpha_core, max_iters=30
        )

    ridge_frac, ridge_cell = enforce_hard_core_guard(
        z_t, ridge_frac, ridge_cell, batch, n_node, alpha_core=alpha_core, max_iters=20
    )

    frac_np = frac_final.detach().cpu().numpy().astype(np.float32)
    cell_np = cell.detach().cpu().numpy().astype(np.float32)
    r_frac_np = ridge_frac.detach().cpu().numpy().astype(np.float32)
    r_cell_np = ridge_cell.detach().cpu().numpy().astype(np.float32)
    has_r_np = has_ridge.detach().cpu().tolist()
    r_epa_np = ridge_e_pa.detach().cpu().tolist()
    r_fm_np = ridge_fmax.detach().cpu().tolist()

    out: List[ClimbedCrystalSample] = []
    for b in range(B):
        i0, i1 = offsets_cpu[b], offsets_cpu[b + 1]
        out.append(
            ClimbedCrystalSample(
                anchor_index=b,
                climb_mode=4,
                atomic_numbers=z_list[b].copy(),
                frac_0=frac_np[i0:i1].copy(),
                cell_0=cell_np[b].copy(),
                has_ridge=bool(has_r_np[b]),
                ridge_frac=r_frac_np[i0:i1].copy(),
                ridge_cell=r_cell_np[b].copy(),
                ridge_e_per_atom=float(r_epa_np[b]),
                ridge_fmax=float(r_fm_np[b]),
            )
        )
    return out


def generate_mode5_transmutation_batch(
    transmute_tasks: Sequence[Dict[str, Any]],
    device: torch.device,
    seed: int = 42,
    alpha_core: float = 0.76,
) -> List[ClimbedCrystalSample]:
    """`climb_mode=5` (35%): WBM-Style Chemical Transmutation / Ionic-Radius Shock (`0.40-1.30 A`)
    with covalent-radius volume rescaling + symmetry-breaking cell/site jitter + `d_ij >= 0.76*(r_i+r_j)`."""
    if not transmute_tasks:
        return []

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    B = len(transmute_tasks)

    z_list = [np.asarray(t["z_transmuted"], dtype=np.int64) for t in transmute_tasks]
    f_list = [np.mod(np.asarray(t["anchor"]["frac_coords"], dtype=np.float32), 1.0) for t in transmute_tasks]
    c_list = [
        (np.asarray(t["anchor"]["cell"], dtype=np.float32) * float(t["s_rad"])).astype(np.float32)
        for t in transmute_tasks
    ]
    n_list = [len(z) for z in z_list]
    offsets_cpu = [0] + list(itertools.accumulate(n_list))
    total_n = offsets_cpu[-1]

    n_node = torch.tensor(n_list, dtype=torch.long, device=device)
    batch = torch.repeat_interleave(torch.arange(B, device=device), n_node, output_size=total_n)
    z_t = torch.cat([torch.from_numpy(z).to(device) for z in z_list], dim=0)
    frac = torch.cat([torch.from_numpy(f).to(device) for f in f_list], dim=0)
    cell_scaled = torch.stack([torch.from_numpy(c).to(device) for c in c_list], dim=0)

    # WBM-like pre-relaxation lattice strain mismatch (+-8-22%) + site displacement shock (0.35-0.85 A)
    sig_shock = sample_voigt_log_strain(
        B, sigma_iso=0.075, sigma_dev=0.065, max_frob=0.26, generator=gen, device=device
    )
    frob = torch.linalg.norm(sig_shock.reshape(B, 9), dim=-1).clamp(min=1e-6)
    sig_shock = torch.where((frob < 0.08).view(B, 1, 1), sig_shock * (0.10 / frob).view(B, 1, 1), sig_shock)
    cand_cell = torch.bmm(cell_scaled, sym_matrix_exp(sig_shock))
    cell = torch.where(check_cell_angles_ok(cand_cell, 48.0, 132.0).view(B, 1, 1), cand_cell, cell_scaled)

    # Target per-crystal internal Cartesian shock in [0.38, 0.88] A so total shock lies in 0.40-1.30 A
    amp_cart = 0.38 + 0.50 * torch.rand((B,), generator=gen, device=device)
    noise = torch.randn((total_n, 3), generator=gen, device=device)
    noise_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), noise)
    noise = noise - (noise_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
    n_rms = torch.sqrt(
        torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(noise * noise, dim=-1))
        / n_node.float().clamp(min=1.0)
    ).clamp(min=1e-6)
    dr = (amp_cart / n_rms)[batch].unsqueeze(-1) * noise

    inv_c = torch.linalg.inv(cell.double()).to(frac.dtype)
    df = torch.bmm(dr.unsqueeze(1), inv_c[batch]).squeeze(1)
    df_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df)
    df = df - (df_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]
    frac = torch.remainder(frac + df, 1.0)

    frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=alpha_core, max_iters=35)

    frac_np = frac.detach().cpu().numpy().astype(np.float32)
    cell_np = cell.detach().cpu().numpy().astype(np.float32)

    out: List[ClimbedCrystalSample] = []
    for b in range(B):
        i0, i1 = offsets_cpu[b], offsets_cpu[b + 1]
        out.append(
            ClimbedCrystalSample(
                anchor_index=b,
                climb_mode=5,
                atomic_numbers=z_list[b].copy(),
                frac_0=frac_np[i0:i1].copy(),
                cell_0=cell_np[b].copy(),
                has_ridge=False,
                ridge_frac=frac_np[i0:i1].copy(),
                ridge_cell=cell_np[b].copy(),
                ridge_e_per_atom=0.0,
                ridge_fmax=0.0,
            )
        )
    return out


def generate_mode6_high_disorder_batch(
    anchors: Sequence[Dict[str, Any]],
    device: torch.device,
    seed: int = 42,
    alpha_core: float = 0.78,
) -> List[ClimbedCrystalSample]:
    """`climb_mode=6` (30%): High-Disorder Random / Symmetry-Broken Packing (`0.60-1.60 A` RMSD) —
    large SPD cell strain (`+-18-30%`) + heavy fractional coordinate randomization (`sigma = 0.25-0.45` frac /
    `0.8-1.8 A` Cart) + vectorized PBC soft-sphere repulsion projection (`d_ij >= 0.78*(r_i + r_j)`)."""
    if not anchors:
        return []

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    B = len(anchors)

    z_list = [np.asarray(a["atomic_numbers"], dtype=np.int64) for a in anchors]
    f_list = [np.mod(np.asarray(a["frac_coords"], dtype=np.float32), 1.0) for a in anchors]
    c_list = [np.asarray(a["cell"], dtype=np.float32) for a in anchors]
    n_list = [len(z) for z in z_list]
    offsets_cpu = [0] + list(itertools.accumulate(n_list))
    total_n = offsets_cpu[-1]

    n_node = torch.tensor(n_list, dtype=torch.long, device=device)
    batch = torch.repeat_interleave(torch.arange(B, device=device), n_node, output_size=total_n)
    z_t = torch.cat([torch.from_numpy(z).to(device) for z in z_list], dim=0)
    frac_anc = torch.cat([torch.from_numpy(f).to(device) for f in f_list], dim=0)
    cell_anc = torch.stack([torch.from_numpy(c).to(device) for c in c_list], dim=0)

    # 1) Large SPD cell strain (+-18% to +-30% linear / Frobenius norm in [0.18, 0.34])
    eye = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
    iso_mag = 0.18 + 0.10 * torch.rand((B, 1, 1), generator=gen, device=device)
    # Bias 65% expansive / 35% compressive so high-disorder packing doesn't over-jam
    iso_sign = torch.where(
        torch.rand((B, 1, 1), generator=gen, device=device) < 0.65,
        torch.ones((B, 1, 1), device=device),
        -0.85 * torch.ones((B, 1, 1), device=device),
    )
    dev_raw = torch.randn((B, 3, 3), generator=gen, device=device) * 0.085
    dev_sym = 0.5 * (dev_raw + dev_raw.transpose(-1, -2))
    dev_tr = (dev_sym[:, 0, 0] + dev_sym[:, 1, 1] + dev_sym[:, 2, 2]).view(B, 1, 1) / 3.0
    sigma_spd = (iso_mag * iso_sign) * eye + (dev_sym - dev_tr * eye)
    frob = torch.linalg.norm(sigma_spd.reshape(B, 9), dim=-1).clamp(min=1e-6)
    clip_hi = torch.clamp(0.36 / frob, max=1.0).view(B, 1, 1)
    sigma_spd = sigma_spd * clip_hi

    cand_cell = torch.bmm(cell_anc, sym_matrix_exp(sigma_spd))
    cell = torch.where(check_cell_angles_ok(cand_cell, 48.0, 132.0).view(B, 1, 1), cand_cell, cell_anc * 1.20)

    # 2) Heavy coordinate randomization: blend fractional sigma in [0.25, 0.45] capped to [0.85, 1.65] A Cart RMSD
    sigma_frac = 0.25 + 0.20 * torch.rand((B, 1), generator=gen, device=device)
    df_raw = torch.randn((total_n, 3), generator=gen, device=device) * sigma_frac[batch]
    df_raw = df_raw - torch.round(df_raw)
    df_mean = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df_raw)
    df_raw = df_raw - (df_mean / n_node.unsqueeze(-1).clamp(min=1))[batch]

    dr_cart = torch.bmm(df_raw.unsqueeze(1), cell[batch]).squeeze(1)
    cur_rms = torch.sqrt(
        torch.zeros((B,), device=device).scatter_add_(0, batch, torch.sum(dr_cart * dr_cart, dim=-1))
        / n_node.float().clamp(min=1.0)
    ).clamp(min=1e-6)
    target_cart_rms = 0.85 + 0.70 * torch.rand((B,), generator=gen, device=device)  # [0.85, 1.55] A
    dr_scaled = dr_cart * (target_cart_rms / cur_rms)[batch].unsqueeze(-1)
    inv_c = torch.linalg.inv(cell.double()).to(frac_anc.dtype)
    df = torch.bmm(dr_scaled.unsqueeze(1), inv_c[batch]).squeeze(1)
    df_m2 = torch.zeros((B, 3), device=device).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 3), df)
    df = df - (df_m2 / n_node.unsqueeze(-1).clamp(min=1))[batch]
    frac = torch.remainder(frac_anc + df, 1.0)

    # 3) Fast vectorized PBC soft-sphere repulsion projection: d_ij >= 0.78 * (r_i + r_j)
    frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=alpha_core, max_iters=40)

    frac_np = frac.detach().cpu().numpy().astype(np.float32)
    cell_np = cell.detach().cpu().numpy().astype(np.float32)

    out: List[ClimbedCrystalSample] = []
    for b in range(B):
        i0, i1 = offsets_cpu[b], offsets_cpu[b + 1]
        out.append(
            ClimbedCrystalSample(
                anchor_index=b,
                climb_mode=6,
                atomic_numbers=z_list[b].copy(),
                frac_0=frac_np[i0:i1].copy(),
                cell_0=cell_np[b].copy(),
                has_ridge=False,
                ridge_frac=frac_np[i0:i1].copy(),
                ridge_cell=cell_np[b].copy(),
                ridge_e_per_atom=0.0,
                ridge_fmax=0.0,
            )
        )
    return out


@dataclass
class GroundBasinCandidate:
    basin_id: int
    spg_num: int
    energy_per_atom: float
    atomic_numbers: np.ndarray
    frac_coords: np.ndarray
    cell: np.ndarray


def align_ground_basin_to_endpoint(
    z_traj: np.ndarray,
    frac_end_unwrapped: np.ndarray,
    cell_end: np.ndarray,
    cell_prev: np.ndarray,
    cand: GroundBasinCandidate,
    max_strain_norm: float = 0.35,
) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """Co-align candidate basin `(cand.frac_coords, cand.cell)` to trajectory endpoint `(frac_end_unwrapped, cell_end)`
    under exact `SO(3) x T^3 x S_N` symmetry.

    Returns `(rmsd_A, strain_norm, frac_tunnel_unwrapped, cell_tunnel_spin_free)`.
    """
    za = np.asarray(z_traj, dtype=np.int64)
    zb = np.asarray(cand.atomic_numbers, dtype=np.int64)
    if len(za) != len(zb) or sorted(za.tolist()) != sorted(zb.tolist()):
        return float("inf"), float("inf"), None, None

    # 1. Left-polar align candidate cell into rotational frame of `cell_end`
    # Since L_aligned @ L_aligned^T == cand.cell @ cand.cell^T, `cand.frac_coords` in `L_aligned`
    # is an EXACT rigid SO(3) rotation of `(cand.frac_coords, cand.cell)`!
    sig_strain = _np_right_log_metric_strain(cell_end, cand.cell)
    strain_norm = float(np.linalg.norm(sig_strain))
    if strain_norm > max_strain_norm:
        return float("inf"), strain_norm, None, None

    cell_aligned_to_prev = _np_left_polar_align(cell_prev, cand.cell)
    c_mid = 0.5 * (np.asarray(cell_end, dtype=np.float64) + np.asarray(cell_aligned_to_prev, dtype=np.float64))

    fa_wrap = np.mod(np.asarray(frac_end_unwrapped, dtype=np.float64), 1.0)
    fb_wrap = np.mod(np.asarray(cand.frac_coords, dtype=np.float64), 1.0)

    counts = Counter(za.tolist())
    anchor_sp = min(counts, key=lambda sp: counts[sp])
    idx_a0 = int(np.where(za == anchor_sp)[0][0])
    cand_b_indices = np.where(zb == anchor_sp)[0]

    best_rmsd = float("inf")
    best_df: Optional[np.ndarray] = None

    for jb in cand_b_indices:
        shift = fb_wrap[jb] - fa_wrap[idx_a0]
        fb_shifted = fb_wrap - shift[None, :]
        perm = np.empty(len(za), dtype=np.int64)
        for sp in counts:
            ia = np.where(za == sp)[0]
            ib = np.where(zb == sp)[0]
            diff = fb_shifted[ib][None, :, :] - fa_wrap[ia][:, None, :]
            diff = diff - np.round(diff)
            cart_diff = diff.reshape(-1, 3) @ c_mid
            cost = np.sum(cart_diff ** 2, axis=-1).reshape(len(ia), len(ib))
            r_ind, c_ind = linear_sum_assignment(cost)
            perm[ia[r_ind]] = ib[c_ind]

        df = fb_shifted[perm] - fa_wrap
        df = df - np.round(df)
        for _ in range(2):
            df = df - np.mean(df, axis=0, keepdims=True)
            df = df - np.round(df)
        # Final exact zero-CoM projection so unwrapped worldline mean shift == 0
        df = df - np.mean(df, axis=0, keepdims=True)
        dr = df @ c_mid
        rmsd = float(np.sqrt(np.mean(np.sum(dr ** 2, axis=-1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_df = df

    if best_df is None:
        return float("inf"), strain_norm, None, None

    frac_tunnel_unwrapped = (np.asarray(frac_end_unwrapped, dtype=np.float64) + best_df).astype(np.float32)
    return best_rmsd, strain_norm, frac_tunnel_unwrapped, cell_aligned_to_prev.astype(np.float32)


def apply_global_basin_tunneling(
    packed_records: List[Dict[str, Any]],
    extra_ground_candidates: Sequence[GroundBasinCandidate] = (),
    pair_energy_margin_ev_pa: float = 0.015,
    pair_max_rmsd_a: float = 1.50,
    relabel_energy_margin_ev_pa: float = 0.025,
    relabel_max_rmsd_a: float = 1.20,
) -> Tuple[int, int]:
    """Teacher-Surpassing Lowest-Basin Relabeling (`global_basin_tunneling`) within a single composition cluster.

    - Collects all converged Prophet minima for this composition (both `packed_records` endpoints
      and Prophet-polished `extra_ground_candidates` anchors).
    - Whenever a deeper basin exists with `E_cand <= E_end - 0.015 eV/atom` and `rmsd < 1.50 A`,
      records `tunnel_frac_1`, `tunnel_cell_1`, `tunnel_energy_pa`, `tunnel_basin_id`.
    - Whenever the trajectory is trapped in a shallow kinetic trap (`E_end - E_best > 0.025 eV/atom`
      and `rmsd_to_ground < 1.20 A`), relabels keyframe `k=7` (`frac_coords[-1]`, `cells[-1]`,
      `energy_per_atom[-1]`, zero forces/stress) and `basin_id` / `spg_end` / `is_basin_crossed=True`
      to tunnel directly into the deeper thermodynamic basin while preserving 100% LMDB schema parity!

    Returns `(num_relabelled, num_tunnel_paired)`.
    """
    if not packed_records:
        return 0, 0

    all_cands: List[GroundBasinCandidate] = list(extra_ground_candidates)
    decoded_list: List[Dict[str, Any]] = []

    for rec in packed_records:
        n = int(rec["num_atoms"])
        k = 8
        z = np.frombuffer(rec["atomic_numbers"], dtype=np.int16).astype(np.int64)
        fracs = np.frombuffer(rec["frac_coords"], dtype=np.float32).reshape(k, n, 3).copy()
        cells = np.frombuffer(rec["cells"], dtype=np.float32).reshape(k, 3, 3).copy()
        enes = np.frombuffer(rec["energy_per_atom"], dtype=np.float32).copy()
        forces = np.frombuffer(rec["forces"], dtype=np.float32).reshape(k, n, 3).copy()
        stress = np.frombuffer(rec["stress"], dtype=np.float32).reshape(k, 3, 3).copy()
        decoded = {
            "z": z,
            "fracs": fracs,
            "cells": cells,
            "enes": enes,
            "forces": forces,
            "stress": stress,
        }
        decoded_list.append(decoded)
        all_cands.append(
            GroundBasinCandidate(
                basin_id=int(rec["basin_id"]),
                spg_num=int(rec["spg_end"]),
                energy_per_atom=float(enes[-1]),
                atomic_numbers=z,
                frac_coords=np.mod(fracs[-1], 1.0),
                cell=cells[-1],
            )
        )

    # Deduplicate candidates by basin_id (keep lowest energy representative per basin_id & atom count)
    best_by_key: Dict[Tuple[int, int], GroundBasinCandidate] = {}
    for c in all_cands:
        key = (int(c.basin_id), len(c.atomic_numbers))
        if key not in best_by_key or c.energy_per_atom < best_by_key[key].energy_per_atom:
            best_by_key[key] = c
    sorted_cands = sorted(best_by_key.values(), key=lambda x: x.energy_per_atom)

    n_relabelled = 0
    n_paired = 0

    for rec, dec in zip(packed_records, decoded_list):
        e_end = float(dec["enes"][-1])
        cur_bid = int(rec["basin_id"])
        z_tr = dec["z"]
        f_end_u = dec["fracs"][-1]
        c_end = dec["cells"][-1]
        c_prev = dec["cells"][-2]

        # Search candidates in ascending energy order (deepest thermodynamic ground state first!)
        chosen_pair: Optional[Tuple[GroundBasinCandidate, float, np.ndarray, np.ndarray]] = None
        for cand in sorted_cands:
            if cand.basin_id == cur_bid:
                continue
            de = e_end - float(cand.energy_per_atom)
            if de < pair_energy_margin_ev_pa:
                # Since sorted_cands is sorted by ascending energy, no later candidate has larger de
                break
            if len(cand.atomic_numbers) != len(z_tr):
                continue
            rmsd, _, f_tun_u, c_tun = align_ground_basin_to_endpoint(
                z_tr, f_end_u, c_end, c_prev, cand
            )
            if f_tun_u is not None and c_tun is not None and rmsd < pair_max_rmsd_a:
                chosen_pair = (cand, rmsd, f_tun_u, c_tun)
                break

        if chosen_pair is None:
            rec["is_tunneled"] = False
            continue

        cand, rmsd, f_tun_u, c_tun = chosen_pair
        de = e_end - float(cand.energy_per_atom)
        n_paired += 1
        rec["has_tunnel_pair"] = True
        rec["tunnel_basin_id"] = int(cand.basin_id)
        rec["tunnel_energy_pa"] = float(cand.energy_per_atom)
        rec["tunnel_delta_e_pa"] = float(de)
        rec["tunnel_rmsd_A"] = float(rmsd)
        rec["tunnel_frac_1"] = np.mod(f_tun_u, 1.0).astype(np.float32).tobytes()
        rec["tunnel_cell_1"] = c_tun.astype(np.float32).tobytes()

        if de > relabel_energy_margin_ev_pa and rmsd < relabel_max_rmsd_a:
            # Relabel shallow kinetic trap endpoint to tunnel into the deeper ground-state polymorph!
            dec["fracs"][-1] = f_tun_u
            dec["cells"][-1] = c_tun
            dec["enes"][-1] = float(cand.energy_per_atom)
            dec["forces"][-1] = np.zeros_like(dec["forces"][-1], dtype=np.float32)
            dec["stress"][-1] = np.zeros((3, 3), dtype=np.float32)

            rec["frac_coords"] = dec["fracs"].astype(np.float32).tobytes()
            rec["cells"] = dec["cells"].astype(np.float32).tobytes()
            rec["energy_per_atom"] = dec["enes"].astype(np.float32).tobytes()
            rec["forces"] = dec["forces"].astype(np.float32).tobytes()
            rec["stress"] = dec["stress"].astype(np.float32).tobytes()
            rec["pre_tunnel_basin_id"] = int(rec["basin_id"])
            rec["pre_tunnel_energy_pa"] = float(e_end)
            rec["basin_id"] = int(cand.basin_id)
            rec["spg_end"] = int(cand.spg_num)
            rec["is_basin_crossed"] = bool(int(cand.basin_id) != int(rec["anchor_basin_id"]))
            rec["is_tunneled"] = True
            n_relabelled += 1
        else:
            rec["is_tunneled"] = False

    return n_relabelled, n_paired


def pack_hard_regime_trajectory(
    traj_id: str,
    source_dataset: str,
    climb_mode: int,
    expected_comp_id: int,
    expected_reduced_formula: str,
    ref_anchor_basin_id: Optional[int],
    ref_energy_per_atom: Optional[float],
    ref_volume: float,
    climbed: ClimbedCrystalSample,
    relaxed: RelaxedTrajectoryResult,
    basin_registry: PolymorphBasinRegistry,
    split_guard: HardRegimeSplitGuard,
    split_name: str,
    firewall: Optional[WBMLeakageFirewall] = None,
    max_excess_energy_ev_pa: float = 0.65,
    min_cov_ratio_end: float = 0.74,
) -> Optional[Dict[str, Any]]:
    """Validate converged Hard-Regime relaxation, enforce strict 0% WBM formula + Gate-2 prototype checks,
    and pack into the exact Tier-1 msgpack record layout."""
    if not relaxed.converged or not np.all(np.isfinite(relaxed.energy_per_atom_traj)):
        return None

    f_end = np.mod(relaxed.frac_trajectory[-1], 1.0)
    c_end = relaxed.cell_trajectory[-1]
    e_start = float(relaxed.energy_per_atom_traj[0])
    e_end = float(relaxed.energy_per_atom_traj[-1])
    vol_end = abs(float(np.linalg.det(c_end)))

    if not (-25.0 <= e_end <= 5.0):
        return None
    # Relaxation must not climb uphill
    if e_end > e_start + 0.02:
        return None

    vol_ratio = vol_end / max(float(ref_volume), 1e-6)
    if not (0.52 <= vol_ratio <= 2.05):
        return None

    if ref_energy_per_atom is not None:
        if (e_end - float(ref_energy_per_atom)) > max_excess_energy_ev_pa:
            return None

    if min_covalent_distance_ratio(relaxed.atomic_numbers, f_end, c_end) < min_cov_ratio_end:
        return None

    rf = compute_reduced_formula(relaxed.atomic_numbers)
    comp_id = compute_composition_id(rf)
    if rf != expected_reduced_formula or comp_id != expected_comp_id:
        return None

    # Strict 0% WBM formula overlap + 0% train-val overlap
    if not split_guard.is_valid_for_split(rf, comp_id, split_name):
        return None
    if firewall is not None:
        if not firewall.pass_gate1_alexandria(rf):
            return None
        if not firewall.pass_gate2_prototype(relaxed.atomic_numbers, f_end, c_end):
            return None

    # Determine canonical anchor_basin_id for transmuted compositions
    existing_basins = basin_registry._by_comp.get(comp_id, [])
    effective_anchor_bid = ref_anchor_basin_id
    if effective_anchor_bid is None and existing_basins:
        effective_anchor_bid = min(existing_basins, key=lambda b: b.energy_per_atom).basin_id

    end_basin_id, spg_end, is_crossed = basin_registry.resolve_or_register(
        atomic_numbers=relaxed.atomic_numbers,
        frac_coords=f_end,
        cell=c_end,
        energy_per_atom=e_end,
        anchor_basin_id=effective_anchor_bid,
    )
    if effective_anchor_bid is None:
        effective_anchor_bid = int(end_basin_id)
        is_crossed = False

    snaps = subsample_trajectory_arclength(relaxed)

    return {
        "traj_id": str(traj_id),
        "source_dataset": str(source_dataset),
        "climb_mode": int(climb_mode),
        "composition_id": int(comp_id),
        "basin_id": int(end_basin_id),
        "anchor_basin_id": int(effective_anchor_bid),
        "is_basin_crossed": bool(is_crossed),
        "spg_end": int(spg_end),
        "num_atoms": int(len(relaxed.atomic_numbers)),
        "atomic_numbers": relaxed.atomic_numbers.astype(np.int16).tobytes(),
        "species": relaxed.species.astype(np.int16).tobytes(),
        "tau_arclength": snaps["tau_arclength"].tobytes(),
        "frac_coords": snaps["frac_coords"].tobytes(),
        "cells": snaps["cells"].tobytes(),
        "energy_per_atom": snaps["energy_per_atom"].tobytes(),
        "forces": snaps["forces"].tobytes(),
        "stress": snaps["stress"].tobytes(),
        "has_ridge_decoy": bool(climbed.has_ridge),
        "ridge_frac": climbed.ridge_frac.astype(np.float32).tobytes(),
        "ridge_cell": climbed.ridge_cell.astype(np.float32).tobytes(),
        "ridge_energy_per_atom": float(climbed.ridge_e_per_atom),
        "ridge_fmax": float(climbed.ridge_fmax),
    }


def plan_global_hard_tasks(
    split_name: str,
    anchors: Sequence[Dict[str, Any]],
    sub_table: Dict[int, List[int]],
    split_guard: HardRegimeSplitGuard,
    trajs_per_anchor: int = 1,
    mode_weights: Tuple[float, float, float] = (0.35, 0.35, 0.30),
    all_three_modes: bool = False,
    max_anchors: Optional[int] = None,
    target_trajs: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically build the full split task list on CPU BEFORE sharding so `target_composition_id`
    is 100% known upfront and all polymorphs/transmutations of a composition land on the same shard."""
    rng = np.random.default_rng(int(seed) + (0 if split_name == "train" else 7919))

    # Filter anchors that pass split_guard for modes 4 & 6; mode 5 can also transmute any clean anchor
    clean_non_wbm_anchors = [
        a for a in anchors if split_guard.is_valid_for_split(a["reduced_formula"], a["composition_id"], split_name)
    ]

    if max_anchors is not None and len(clean_non_wbm_anchors) > int(max_anchors):
        # Subsample by composition cluster so polymorph families stay intact
        comp_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for a in clean_non_wbm_anchors:
            comp_groups[int(a["composition_id"])].append(a)
        comp_keys = sorted(comp_groups.keys())
        rng.shuffle(comp_keys)
        picked: List[Dict[str, Any]] = []
        for cid in comp_keys:
            if len(picked) >= int(max_anchors):
                break
            picked.extend(comp_groups[cid])
        clean_non_wbm_anchors = picked[: int(max_anchors)]

    probs = np.asarray(mode_weights, dtype=np.float64)
    probs = probs / probs.sum()
    modes_arr = np.array([4, 5, 6], dtype=np.int64)

    planned: List[Dict[str, Any]] = []
    for anc in clean_non_wbm_anchors:
        chosen = (
            [4, 5, 6]
            if all_three_modes
            else rng.choice(modes_arr, size=max(1, int(trajs_per_anchor)), p=probs).tolist()
        )
        for rep_i, m_id in enumerate(chosen):
            m_int = int(m_id)
            if m_int == 5:
                tr_res = select_chemical_transmutation(
                    anc["atomic_numbers"], split_name, sub_table, split_guard, rng
                )
                if tr_res is None:
                    # Fallback to mode 6 high-disorder packing on this already-verified non-WBM anchor
                    m_int = 6
                    planned.append(
                        {
                            "traj_id": f"{anc['anchor_id']}_h{m_int}_r{rep_i}",
                            "mode": m_int,
                            "anchor": anc,
                            "target_comp_id": int(anc["composition_id"]),
                            "target_rf": str(anc["reduced_formula"]),
                            "z_transmuted": None,
                            "s_rad": 1.0,
                        }
                    )
                else:
                    z_new, rf_new, cid_new, s_rad = tr_res
                    planned.append(
                        {
                            "traj_id": f"{anc['anchor_id']}_h5_{rf_new}_r{rep_i}",
                            "mode": 5,
                            "anchor": anc,
                            "target_comp_id": int(cid_new),
                            "target_rf": str(rf_new),
                            "z_transmuted": z_new,
                            "s_rad": float(s_rad),
                        }
                    )
            else:
                planned.append(
                    {
                        "traj_id": f"{anc['anchor_id']}_h{m_int}_r{rep_i}",
                        "mode": m_int,
                        "anchor": anc,
                        "target_comp_id": int(anc["composition_id"]),
                        "target_rf": str(anc["reduced_formula"]),
                        "z_transmuted": None,
                        "s_rad": 1.0,
                    }
                )

    if target_trajs is not None and len(planned) > int(target_trajs):
        by_comp: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t in planned:
            by_comp[int(t["target_comp_id"])].append(t)
        ckeys = sorted(by_comp.keys())
        rng.shuffle(ckeys)
        trimmed: List[Dict[str, Any]] = []
        for cid in ckeys:
            if len(trimmed) >= int(target_trajs):
                break
            trimmed.extend(by_comp[cid])
        planned = trimmed[: int(target_trajs)]

    # Sort deterministically by (target_comp_id, traj_id) so composition clusters stay contiguous!
    planned.sort(key=lambda t: (int(t["target_comp_id"]), str(t["traj_id"])))
    return planned


def build_comp_aligned_macro_chunks(
    tasks: Sequence[Dict[str, Any]],
    target_chunk_size: int,
) -> List[List[Dict[str, Any]]]:
    """Partition `tasks` (already sorted by `target_comp_id`) into macro_chunks without splitting any composition."""
    if not tasks:
        return []
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    n_tot = len(tasks)
    i = 0
    while i < n_tot:
        cid = int(tasks[i]["target_comp_id"])
        j = i + 1
        while j < n_tot and int(tasks[j]["target_comp_id"]) == cid:
            j += 1
        comp_slice = list(tasks[i:j])
        if cur and (len(cur) + len(comp_slice) > target_chunk_size):
            chunks.append(cur)
            cur = []
        cur.extend(comp_slice)
        i = j
    if cur:
        chunks.append(cur)
    return chunks


def _reset_lmdb_dir(db_dir: Path) -> None:
    db_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("trajectories.lmdb", "trajectories.lmdb-lock", "meta_index.parquet", "shard_completed.json"):
        fpath = db_dir / fname
        if fpath.exists():
            fpath.unlink()


def _peak_gpu_mib(device_str: str) -> float:
    if torch.cuda.is_available() and "cuda" in device_str:
        return float(torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024**2))
    return 0.0


def process_hard_split(
    split_name: str,
    anchors: List[Dict[str, Any]],
    out_root: Path,
    evaluator: BatchedProphetEvaluator,
    firewall: WBMLeakageFirewall,
    split_guard: HardRegimeSplitGuard,
    sub_table: Dict[int, List[int]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    shard_suffix = f"_{split_name}" if args.num_shards == 1 else f"_{split_name}_shard{args.shard_id}"
    lmdb_dir = out_root / f"lmdb{shard_suffix}"
    done_marker = lmdb_dir / "shard_completed.json"

    if args.overwrite:
        _reset_lmdb_dir(lmdb_dir)
    elif done_marker.is_file() and (lmdb_dir / "trajectories.lmdb").is_file() and (lmdb_dir / "meta_index.parquet").is_file():
        with open(done_marker, "r", encoding="utf-8") as fh:
            saved_summary = json.load(fh)
        print(
            f"[hard_regime][{split_name}][shard {args.shard_id}/{args.num_shards}] "
            f"Already completed ({saved_summary.get('written_trajectories', 0)} trajs); skipping on crash-safe resume.",
            flush=True,
        )
        saved_summary["resumed_completed"] = True
        return saved_summary

    max_anc_this = args.max_anchors if split_name == "train" else args.max_val_anchors
    if split_name == "val" and max_anc_this is None and args.max_anchors is not None:
        max_anc_this = max(1, int(round(int(args.max_anchors) * 0.05)))
    tgt_trajs_this = args.target_trajs if split_name == "train" else (
        max(1, int(round(int(args.target_trajs) * 0.05))) if args.target_trajs is not None else None
    )

    all_tasks = plan_global_hard_tasks(
        split_name=split_name,
        anchors=anchors,
        sub_table=sub_table,
        split_guard=split_guard,
        trajs_per_anchor=int(args.trajs_per_anchor),
        mode_weights=(float(args.w_mode4), float(args.w_mode5), float(args.w_mode6)),
        all_three_modes=bool(args.all_three_modes),
        max_anchors=max_anc_this,
        target_trajs=tgt_trajs_this,
        seed=int(args.seed),
    )

    # Composition-grouped sharding across unique target_comp_ids
    unique_target_comps = sorted({int(t["target_comp_id"]) for t in all_tasks})
    shard_comps = {
        cid
        for idx_c, cid in enumerate(unique_target_comps)
        if (idx_c % int(args.num_shards)) == int(args.shard_id)
    }
    shard_tasks = [t for t in all_tasks if int(t["target_comp_id"]) in shard_comps]

    map_bytes = int(float(args.lmdb_map_size_gb) * (1024**3))
    if not shard_tasks:
        _reset_lmdb_dir(lmdb_dir)
        writer = TrajectoryLMDBWriter(lmdb_dir, map_size_bytes=map_bytes, resume=False)
        with writer.env.begin(write=True) as txn:
            txn.put(b"__len__", b"0")
        writer.close()
        empty_tbl = pa.Table.from_pydict(
            {
                "idx": pa.array([], type=pa.int64()),
                "traj_id": pa.array([], type=pa.string()),
                "source_dataset": pa.array([], type=pa.string()),
                "climb_mode": pa.array([], type=pa.int64()),
                "composition_id": pa.array([], type=pa.int64()),
                "basin_id": pa.array([], type=pa.int64()),
                "anchor_basin_id": pa.array([], type=pa.int64()),
                "is_basin_crossed": pa.array([], type=pa.bool_()),
                "has_ridge_decoy": pa.array([], type=pa.bool_()),
                "spg_end": pa.array([], type=pa.int64()),
                "num_atoms": pa.array([], type=pa.int64()),
            }
        )
        pq.write_table(empty_tbl, lmdb_dir / "meta_index.parquet")
        summary_empty = {
            "split": split_name,
            "shard_id": int(args.shard_id),
            "num_shards": int(args.num_shards),
            "lmdb_dir": str(lmdb_dir),
            "planned_tasks": 0,
            "attempted_trajectories": 0,
            "converged_trajectories": 0,
            "written_trajectories": 0,
            "basin_crossed_polymorphs": 0,
            "tunneled_trajectories": 0,
            "tunnel_paired_trajectories": 0,
            "elapsed_sec": 0.0,
        }
        with open(done_marker, "w", encoding="utf-8") as fh:
            json.dump(summary_empty, fh, indent=2)
        return summary_empty

    # Pre-warm PolymorphBasinRegistry & ground-state anchor table ONLY for shard_comps (fast!)
    registry = PolymorphBasinRegistry()
    anchor_ground_by_comp: Dict[int, List[GroundBasinCandidate]] = defaultdict(list)
    clean_shard_anchors = [
        a
        for a in anchors
        if int(a["composition_id"]) in shard_comps
        and split_guard.is_valid_for_split(a["reduced_formula"], a["composition_id"], split_name)
    ]
    for anc in clean_shard_anchors:
        bid, spg_a, _ = registry.resolve_or_register(
            anc["atomic_numbers"],
            anc["frac_coords"],
            anc["cell"],
            float(anc["energy_per_atom"]),
        )
        if int(bid) != int(anc["basin_id"]):
            entries = registry._by_comp[int(anc["composition_id"])]
            if entries and entries[-1].basin_id == bid:
                entries[-1].basin_id = int(anc["basin_id"])
        anchor_ground_by_comp[int(anc["composition_id"])].append(
            GroundBasinCandidate(
                basin_id=int(anc["basin_id"]),
                spg_num=int(anc.get("spg_num", spg_a)),
                energy_per_atom=float(anc["energy_per_atom"]),
                atomic_numbers=anc["atomic_numbers"],
                frac_coords=anc["frac_coords"],
                cell=anc["cell"],
            )
        )

    batch_slots = int(args.batch_slots)
    macro_chunk_size = max(batch_slots * 6, 192)
    macro_chunks = build_comp_aligned_macro_chunks(shard_tasks, target_chunk_size=macro_chunk_size)

    relaxer = BatchedProphetFIRE(
        evaluator=evaluator,
        fmax_tol=float(args.fmax_thresh),
        smax_gpa_tol=float(args.smax_gpa_tol),
        max_steps=int(args.max_steps),
        r_skin=0.60,
    )

    writer = TrajectoryLMDBWriter(lmdb_dir, map_size_bytes=map_bytes, resume=not args.overwrite)
    done_traj_ids: Set[str] = set()
    total_attempted = 0
    total_converged = 0
    total_written = 0
    total_crossed = 0
    total_tunneled = 0
    total_tunnel_paired = 0
    init_rmsds_by_mode: Dict[int, List[float]] = {4: [], 5: [], 6: []}

    if not args.overwrite and writer._count > 0:
        for rec_old in writer.iter_existing_records():
            done_traj_ids.add(str(rec_old["traj_id"]))
            registry.resolve_or_register(
                rec_old["atomic_numbers"],
                rec_old["frac_coords"][-1],
                rec_old["cells"][-1],
                float(rec_old["energy_per_atom"][-1]),
            )
        total_written = writer._count
        total_crossed = sum(1 for r in writer._meta_rows if r["is_basin_crossed"])
        print(
            f"[hard_regime][{split_name}][shard {args.shard_id}/{args.num_shards}] "
            f"Crash-safe resume active: {total_written} existing records loaded from {lmdb_dir}",
            flush=True,
        )

    t0 = time.perf_counter()
    session_attempted = 0
    total_planned = len(shard_tasks)

    for mc_idx, mchunk in enumerate(macro_chunks, start=1):
        pending_tasks = [t for t in mchunk if str(t["traj_id"]) not in done_traj_ids]
        if not pending_tasks:
            total_attempted += len(mchunk)
            continue

        # 1) Generate Hard-Regime initial states grouped by mode (4, 5, 6), preserving pending_tasks order
        climbed_by_pos: List[Optional[ClimbedCrystalSample]] = [None] * len(pending_tasks)
        idx_m4 = [i for i, t in enumerate(pending_tasks) if t["mode"] == 4]
        idx_m5 = [i for i, t in enumerate(pending_tasks) if t["mode"] == 5]
        idx_m6 = [i for i, t in enumerate(pending_tasks) if t["mode"] == 6]

        chunk_seed_base = int(args.seed) + 100003 * (args.shard_id + 1) + 997 * mc_idx

        if idx_m4:
            for s0 in range(0, len(idx_m4), batch_slots):
                sub_pos = idx_m4[s0 : s0 + batch_slots]
                sub_ancs = [pending_tasks[i]["anchor"] for i in sub_pos]
                cl_sub = generate_mode4_pure_gradient_ascent_batch(
                    sub_ancs,
                    evaluator=evaluator,
                    seed=chunk_seed_base + s0 + 4,
                    alpha_core=0.76,
                )
                for p_i, cl_item in zip(sub_pos, cl_sub):
                    climbed_by_pos[p_i] = cl_item

        if idx_m5:
            for s0 in range(0, len(idx_m5), batch_slots):
                sub_pos = idx_m5[s0 : s0 + batch_slots]
                sub_tasks = [pending_tasks[i] for i in sub_pos]
                cl_sub = generate_mode5_transmutation_batch(
                    sub_tasks,
                    device=evaluator.device,
                    seed=chunk_seed_base + s0 + 5,
                    alpha_core=0.76,
                )
                for p_i, cl_item in zip(sub_pos, cl_sub):
                    climbed_by_pos[p_i] = cl_item

        if idx_m6:
            for s0 in range(0, len(idx_m6), batch_slots):
                sub_pos = idx_m6[s0 : s0 + batch_slots]
                sub_ancs = [pending_tasks[i]["anchor"] for i in sub_pos]
                cl_sub = generate_mode6_high_disorder_batch(
                    sub_ancs,
                    device=evaluator.device,
                    seed=chunk_seed_base + s0 + 6,
                    alpha_core=0.78,
                )
                for p_i, cl_item in zip(sub_pos, cl_sub):
                    climbed_by_pos[p_i] = cl_item

        climbed_list: List[ClimbedCrystalSample] = [c for c in climbed_by_pos if c is not None]
        if len(climbed_list) != len(pending_tasks):
            raise RuntimeError(
                f"Climbed sample count mismatch: got {len(climbed_list)} for {len(pending_tasks)} pending tasks"
            )
        for t_info, cl_s in zip(pending_tasks, climbed_list):
            anc = t_info["anchor"]
            c_ref = anc["cell"] * float(t_info["s_rad"])
            init_rmsds_by_mode[int(t_info["mode"])].append(
                compute_initial_displacement_rmsd(anc["frac_coords"], c_ref, cl_s.frac_0, cl_s.cell_0)
            )

        # 2) Batched GPU Prophet FIRE2.0 relaxation (max_steps=350, fmax_thresh=0.03)
        relax_inputs = [
            {"atomic_numbers": c.atomic_numbers, "frac_coords": c.frac_0, "cell": c.cell_0}
            for c in climbed_list
        ]
        relaxed_list = relaxer.relax_batch(relax_inputs, batch_slots=batch_slots)

        # 3) Curate & pack converged records by composition cluster
        records_by_comp: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t_info, cl_s, rl_s in zip(pending_tasks, climbed_list, relaxed_list):
            total_attempted += 1
            if rl_s.converged:
                total_converged += 1
            anc = t_info["anchor"]
            m_id = int(t_info["mode"])
            if m_id == 5:
                ref_bid = None
                ref_epa = None
                ref_vol = abs(float(np.linalg.det(anc["cell"]))) * (float(t_info["s_rad"]) ** 3)
                src_label = f"{anc['source_dataset']}_transmuted"
            else:
                ref_bid = int(anc["basin_id"])
                ref_epa = float(anc["energy_per_atom"])
                ref_vol = abs(float(np.linalg.det(anc["cell"])))
                src_label = str(anc["source_dataset"])

            rec = pack_hard_regime_trajectory(
                traj_id=str(t_info["traj_id"]),
                source_dataset=src_label,
                climb_mode=m_id,
                expected_comp_id=int(t_info["target_comp_id"]),
                expected_reduced_formula=str(t_info["target_rf"]),
                ref_anchor_basin_id=ref_bid,
                ref_energy_per_atom=ref_epa,
                ref_volume=ref_vol,
                climbed=cl_s,
                relaxed=rl_s,
                basin_registry=registry,
                split_guard=split_guard,
                split_name=split_name,
                firewall=firewall,
            )
            if rec is not None:
                records_by_comp[int(rec["composition_id"])].append(rec)

        # 4) Apply Teacher-Surpassing Lowest-Basin Relabeling (`global_basin_tunneling`) per composition!
        packed_batch: List[Dict[str, Any]] = []
        for cid in sorted(records_by_comp.keys()):
            comp_recs = records_by_comp[cid]
            if not args.disable_global_tunneling:
                n_rel, n_pair = apply_global_basin_tunneling(
                    comp_recs,
                    extra_ground_candidates=anchor_ground_by_comp.get(cid, []),
                )
                total_tunneled += n_rel
                total_tunnel_paired += n_pair
            for r in comp_recs:
                packed_batch.append(r)
                total_written += 1
                if r["is_basin_crossed"]:
                    total_crossed += 1

        writer.write_batch(packed_batch)
        del climbed_list, relaxed_list
        gc.collect()

        session_attempted += len(pending_tasks)
        elapsed_now = max(time.perf_counter() - t0, 1e-6)
        rate = session_attempted / elapsed_now
        eta_s = max(0.0, (total_planned - total_attempted) / max(rate, 1e-6))
        conv_pct = 100.0 * total_converged / max(session_attempted, 1)
        peak_mib = _peak_gpu_mib(args.device)
        print(
            f"[hard_regime][{split_name}][shard {args.shard_id}/{args.num_shards}] "
            f"chunk={mc_idx}/{len(macro_chunks)} tasks={total_attempted}/{total_planned} "
            f"written={total_written} conv={conv_pct:.1f}% crossed={total_crossed} "
            f"tunneled={total_tunneled} (paired={total_tunnel_paired}) "
            f"speed={rate:.2f} traj/s peak_mem={peak_mib:.0f}MiB ETA={eta_s:.1f}s",
            flush=True,
        )

    if total_written == 0:
        with writer.env.begin(write=True) as txn:
            txn.put(b"__len__", b"0")
    writer.close()

    rmsd_stats = {
        HARD_MODE_NAMES[m]: {
            "count": len(vals),
            "mean_A": round(float(np.mean(vals)), 4) if vals else 0.0,
            "p10_A": round(float(np.percentile(vals, 10)), 4) if vals else 0.0,
            "p50_A": round(float(np.percentile(vals, 50)), 4) if vals else 0.0,
            "p90_A": round(float(np.percentile(vals, 90)), 4) if vals else 0.0,
        }
        for m, vals in init_rmsds_by_mode.items()
    }

    summary = {
        "split": split_name,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "lmdb_dir": str(lmdb_dir),
        "planned_tasks": int(total_planned),
        "attempted_trajectories": int(total_attempted),
        "converged_trajectories": int(total_converged),
        "written_trajectories": int(total_written),
        "basin_crossed_polymorphs": int(total_crossed),
        "tunneled_trajectories": int(total_tunneled),
        "tunnel_paired_trajectories": int(total_tunnel_paired),
        "initial_rmsd_stats_A": rmsd_stats,
        "zero_wbm_formula_overlap": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(done_marker, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def merge_hard_regime_shards(
    split_name: str,
    out_root: Path,
    num_shards: int,
    map_size_gb: float = 8.0,
) -> Dict[str, Any]:
    """Stream-merge `lmdb_{split}_shard0..{K-1}` into `out_root / lmdb_{split}` (CPU-only)."""
    t0 = time.perf_counter()
    if num_shards == 1 and (out_root / f"lmdb_{split_name}" / "trajectories.lmdb").is_file():
        dst_dir = out_root / f"lmdb_{split_name}"
        tbl = pq.read_table(dst_dir / "meta_index.parquet")
        return {
            "split": split_name,
            "lmdb_dir": str(dst_dir),
            "num_shards": 1,
            "written_trajectories": len(tbl),
            "unique_compositions": len(set(tbl["composition_id"].to_pylist())) if len(tbl) else 0,
            "unique_basins": len(set(tbl["basin_id"].to_pylist())) if len(tbl) else 0,
            "elapsed_sec": 0.0,
        }

    shard_dirs = [out_root / f"lmdb_{split_name}_shard{s}" for s in range(num_shards)]
    missing = [str(d) for d in shard_dirs if not (d / "trajectories.lmdb").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Hard-Regime shard LMDBs for '{split_name}': {missing}")

    dst_dir = out_root / f"lmdb_{split_name}"
    _reset_lmdb_dir(dst_dir)
    dst_env = lmdb.open(
        str(dst_dir / "trajectories.lmdb"),
        map_size=int(map_size_gb * (1024**3) * max(1, num_shards)),
        subdir=False,
        meminit=False,
        map_async=True,
    )

    global_idx = 0
    total_crossed = 0
    merged_tables: List[pa.Table] = []
    per_shard_counts: List[int] = []
    txn_batch = 4096

    for s, s_dir in enumerate(shard_dirs):
        src_env = lmdb.open(
            str(s_dir / "trajectories.lmdb"),
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,
            max_readers=128,
        )
        with src_env.begin(write=False) as src_txn:
            raw_len = src_txn.get(b"__len__")
            shard_n = int(raw_len.decode("ascii")) if raw_len is not None else 0
            start_global = global_idx
            for b0 in range(0, shard_n, txn_batch):
                b1 = min(b0 + txn_batch, shard_n)
                with dst_env.begin(write=True) as dst_txn:
                    for loc_i in range(b0, b1):
                        raw_val = src_txn.get(f"{loc_i:09d}".encode("ascii"))
                        if raw_val is None:
                            raise KeyError(f"Missing key {loc_i:09d} in {s_dir}")
                        dst_txn.put(f"{global_idx:09d}".encode("ascii"), raw_val)
                        global_idx += 1
        src_env.close()
        per_shard_counts.append(shard_n)

        meta_f = s_dir / "meta_index.parquet"
        if shard_n > 0 and meta_f.is_file():
            tbl = pq.read_table(meta_f)
            idx_pos = tbl.schema.get_field_index("idx")
            tbl = tbl.set_column(
                idx_pos, "idx", pa.array(np.arange(start_global, start_global + len(tbl), dtype=np.int64))
            )
            merged_tables.append(tbl)
            if "is_basin_crossed" in tbl.column_names:
                total_crossed += int(np.sum(tbl["is_basin_crossed"].to_numpy()))

    with dst_env.begin(write=True) as dst_txn:
        dst_txn.put(b"__len__", str(global_idx).encode("ascii"))
    dst_env.sync()
    dst_env.close()

    unique_comps = 0
    unique_basins = 0
    if merged_tables:
        full_tbl = pa.concat_tables(merged_tables)
        pq.write_table(full_tbl, dst_dir / "meta_index.parquet")
        unique_comps = len(set(full_tbl["composition_id"].to_pylist()))
        unique_basins = len(set(full_tbl["basin_id"].to_pylist()))

    return {
        "split": split_name,
        "lmdb_dir": str(dst_dir),
        "num_shards": int(num_shards),
        "per_shard_written": per_shard_counts,
        "written_trajectories": int(global_idx),
        "basin_crossed_polymorphs": int(total_crossed),
        "unique_compositions": int(unique_comps),
        "unique_basins": int(unique_basins),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def merge_tier1_and_tier2_lmdbs(
    split_name: str,
    tier1_lmdb_dir: Path,
    tier2_lmdb_dir: Path,
    combined_lmdb_dir: Path,
    tier1_mix_ratio: float = 1.0,
    map_size_gb: float = 16.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Non-destructively stream-merge `tier1_lmdb_dir` + `tier2_lmdb_dir` into `combined_lmdb_dir`
    (`lmdb_{split}_combined`) without modifying `tier1_100k`."""
    t0 = time.perf_counter()
    for src_d in (tier1_lmdb_dir, tier2_lmdb_dir):
        if not (src_d / "trajectories.lmdb").is_file() or not (src_d / "meta_index.parquet").is_file():
            raise FileNotFoundError(f"Cannot merge missing LMDB directory: {src_d}")

    tbl1 = pq.read_table(tier1_lmdb_dir / "meta_index.parquet")
    tbl2 = pq.read_table(tier2_lmdb_dir / "meta_index.parquet")
    n1_full = len(tbl1)
    n2_full = len(tbl2)

    rng = np.random.default_rng(int(seed) + (0 if split_name == "train" else 313))
    if float(tier1_mix_ratio) < 1.0 and n1_full > 0:
        keep_n1 = min(n1_full, max(1, int(round(n1_full * float(tier1_mix_ratio)))))
        sel1 = np.sort(rng.choice(n1_full, size=keep_n1, replace=False))
        tbl1 = tbl1.take(pa.array(sel1))
    else:
        sel1 = np.arange(n1_full, dtype=np.int64)

    _reset_lmdb_dir(combined_lmdb_dir)
    dst_env = lmdb.open(
        str(combined_lmdb_dir / "trajectories.lmdb"),
        map_size=int(map_size_gb * (1024**3)),
        subdir=False,
        meminit=False,
        map_async=True,
    )

    global_idx = 0
    txn_batch = 4096

    def _copy_selected(src_dir: Path, selected_indices: np.ndarray) -> None:
        nonlocal global_idx
        if len(selected_indices) == 0:
            return
        src_env = lmdb.open(
            str(src_dir / "trajectories.lmdb"),
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,
            max_readers=128,
        )
        with src_env.begin(write=False) as src_txn:
            for b0 in range(0, len(selected_indices), txn_batch):
                sub_idx = selected_indices[b0 : b0 + txn_batch]
                with dst_env.begin(write=True) as dst_txn:
                    for src_i in sub_idx:
                        raw_val = src_txn.get(f"{int(src_i):09d}".encode("ascii"))
                        if raw_val is None:
                            raise KeyError(f"Missing key {int(src_i):09d} in {src_dir}")
                        dst_txn.put(f"{global_idx:09d}".encode("ascii"), raw_val)
                        global_idx += 1
        src_env.close()

    _copy_selected(tier1_lmdb_dir, sel1)
    _copy_selected(tier2_lmdb_dir, np.arange(n2_full, dtype=np.int64))

    with dst_env.begin(write=True) as dst_txn:
        dst_txn.put(b"__len__", str(global_idx).encode("ascii"))
    dst_env.sync()
    dst_env.close()

    # Align schema types cleanly before concatenating meta_index.parquet
    common_cols = [
        "idx",
        "traj_id",
        "source_dataset",
        "climb_mode",
        "composition_id",
        "basin_id",
        "anchor_basin_id",
        "is_basin_crossed",
        "has_ridge_decoy",
        "spg_end",
        "num_atoms",
    ]
    rows_combined = tbl1.select(common_cols).to_pylist() + tbl2.select(common_cols).to_pylist()
    for new_i, row in enumerate(rows_combined):
        row["idx"] = int(new_i)
    full_tbl = pa.Table.from_pylist(rows_combined)
    pq.write_table(full_tbl, combined_lmdb_dir / "meta_index.parquet")

    return {
        "split": split_name,
        "combined_lmdb_dir": str(combined_lmdb_dir),
        "tier1_count": int(len(sel1)),
        "tier2_count": int(n2_full),
        "combined_total": int(global_idx),
        "unique_compositions": len(set(full_tbl["composition_id"].to_pylist())) if global_idx else 0,
        "unique_basins": len(set(full_tbl["basin_id"].to_pylist())) if global_idx else 0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate V2.0 Hard-Regime (0.45-1.60 A) Prophet-Flow Trajectories + Global Basin Tunneling."
    )
    p.add_argument("--config", type=str, default=None, help="Optional YAML override config.")
    p.add_argument("--tier1_root", type=str, default=DEFAULT_TIER1_ROOT)
    p.add_argument("--anchors_dir", "--anchor_dir", dest="anchors_dir", type=str, default=None)
    p.add_argument("--anchors_train", type=str, default=None)
    p.add_argument("--anchors_val", type=str, default=None)
    p.add_argument("--output_root", "--output_dir", dest="output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--prophet_checkpoint", type=str, default=DEFAULT_PROPHET_CKPT)
    p.add_argument("--wbm_summary_csv", type=str, default=DEFAULT_WBM_SUMMARY_CSV)
    p.add_argument("--wbm_moyo_1e2_csv", type=str, default=DEFAULT_WBM_MOYO_1E2_CSV)
    p.add_argument("--wbm_moyo_1e5_csv", type=str, default=DEFAULT_WBM_MOYO_1E5_CSV)

    p.add_argument("--split", type=str, default="both", choices=["train", "val", "both"])
    p.add_argument("--trajs_per_anchor", type=int, default=1)
    p.add_argument("--max_anchors", type=int, default=None)
    p.add_argument("--max_val_anchors", type=int, default=None)
    p.add_argument("--target_trajs", type=int, default=None)
    p.add_argument("--w_mode4", type=float, default=0.35, help="Weight for climb_mode=4 (Pure Gradient Ascent).")
    p.add_argument("--w_mode5", type=float, default=0.35, help="Weight for climb_mode=5 (Chemical Transmutation).")
    p.add_argument("--w_mode6", type=float, default=0.30, help="Weight for climb_mode=6 (High-Disorder Packing).")
    p.add_argument("--all_three_modes", action="store_true", help="Run all 3 modes (4, 5, 6) per anchor.")

    p.add_argument("--max_steps", type=int, default=350)
    p.add_argument("--fmax_thresh", "--fmax_tol", dest="fmax_thresh", type=float, default=0.03)
    p.add_argument("--smax_gpa_tol", "--smax_thresh", dest="smax_gpa_tol", type=float, default=0.25)
    p.add_argument("--batch_slots", type=int, default=64)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--use_kernel", action="store_true", default=True)
    p.add_argument("--no_kernel", dest="use_kernel", action="store_false")
    p.add_argument("--lmdb_map_size_gb", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Crash-safe resume from committed LMDB macro_chunks (enabled by default).",
    )
    p.add_argument("--overwrite", action="store_true", help="Wipe shard output and regenerate from scratch.")
    p.add_argument(
        "--merge_only",
        "--merge_shards",
        dest="merge_only",
        action="store_true",
        help="CPU-only merge of `lmdb_{split}_shard0..{K-1}` into `lmdb_{split}`.",
    )
    p.add_argument(
        "--merge_with_tier1",
        action="store_true",
        help="Build `tier2_hard_regime/lmdb_{train,val}_combined` mixing Tier-1 + Tier-2 without modifying Tier-1.",
    )
    p.add_argument("--tier1_mix_ratio", type=float, default=1.0)
    p.add_argument("--disable_global_tunneling", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.config is not None and Path(args.config).is_file():
        with open(args.config, "r", encoding="utf-8") as fh:
            cfg_over = yaml.safe_load(fh) or {}
        for k, v in cfg_over.items():
            if hasattr(args, k):
                setattr(args, k, v)

    if args.num_shards < 1:
        raise ValueError(f"--num_shards must be >= 1, got {args.num_shards}")

    tier1_root = Path(args.tier1_root)
    anchors_dir = Path(args.anchors_dir) if args.anchors_dir else (tier1_root / "anchors")
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val"] if args.split == "both" else [args.split]

    # CPU-only merge / Tier-1 combination modes
    if args.merge_only or args.merge_with_tier1:
        report: Dict[str, Any] = {"merged_shards": [], "combined_with_tier1": []}
        if args.merge_only:
            for sp in splits:
                st = merge_hard_regime_shards(
                    sp, out_root=out_root, num_shards=int(args.num_shards), map_size_gb=float(args.lmdb_map_size_gb)
                )
                report["merged_shards"].append(st)

        if args.merge_with_tier1:
            for sp in splits:
                t2_dir = out_root / f"lmdb_{sp}"
                if not (t2_dir / "trajectories.lmdb").is_file() and args.num_shards > 1:
                    st = merge_hard_regime_shards(
                        sp, out_root=out_root, num_shards=int(args.num_shards), map_size_gb=float(args.lmdb_map_size_gb)
                    )
                    report["merged_shards"].append(st)
                t1_dir = tier1_root / f"lmdb_{sp}"
                comb_dir = out_root / f"lmdb_{sp}_combined"
                comb_st = merge_tier1_and_tier2_lmdbs(
                    split_name=sp,
                    tier1_lmdb_dir=t1_dir,
                    tier2_lmdb_dir=t2_dir,
                    combined_lmdb_dir=comb_dir,
                    tier1_mix_ratio=float(args.tier1_mix_ratio),
                    map_size_gb=max(16.0, float(args.lmdb_map_size_gb) * 2.0),
                    seed=int(args.seed),
                )
                report["combined_with_tier1"].append(comb_st)

            # Verify strict 0% train-val composition overlap across final combined LMDBs!
            comb_tr = out_root / "lmdb_train_combined" / "meta_index.parquet"
            comb_va = out_root / "lmdb_val_combined" / "meta_index.parquet"
            if comb_tr.is_file() and comb_va.is_file():
                tr_cids = set(pq.read_table(comb_tr, columns=["composition_id"])["composition_id"].to_pylist())
                va_cids = set(pq.read_table(comb_va, columns=["composition_id"])["composition_id"].to_pylist())
                overlap = tr_cids & va_cids
                if overlap:
                    raise RuntimeError(f"CRITICAL: Combined train/val overlap on {len(overlap)} compositions!")
                report["zero_combined_train_val_comp_overlap"] = True

        out_json = out_root / "hard_regime_merge_summary.json"
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(json.dumps(report, indent=2), flush=True)
        return

    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"--shard_id must be in [0, {args.num_shards - 1}], got {args.shard_id}")

    # Load BOTH train and val anchors at startup so HardRegimeSplitGuard knows ALL Tier-1 compositions!
    train_anchors = load_anchors_auto(anchors_dir, "train", explicit_path=args.anchors_train)
    val_anchors = load_anchors_auto(anchors_dir, "val", explicit_path=args.anchors_val)

    known_train_cids = {int(a["composition_id"]) for a in train_anchors}
    known_val_cids = {int(a["composition_id"]) for a in val_anchors}
    for sp_name, cid_set in (("train", known_train_cids), ("val", known_val_cids)):
        t1_meta = tier1_root / f"lmdb_{sp_name}" / "meta_index.parquet"
        if t1_meta.is_file():
            cid_set.update(
                int(x) for x in pq.read_table(t1_meta, columns=["composition_id"])["composition_id"].to_pylist()
            )

    firewall = load_or_cache_firewall(
        summary_csv=Path(args.wbm_summary_csv),
        moyo_1e2_csv=Path(args.wbm_moyo_1e2_csv),
        moyo_1e5_csv=Path(args.wbm_moyo_1e5_csv),
    )
    split_guard = HardRegimeSplitGuard(
        wbm_reduced_formulas=firewall.wbm_reduced_formulas,
        known_train_comp_ids=known_train_cids,
        known_val_comp_ids=known_val_cids,
        val_ratio=0.05,
        seed=int(args.seed),
    )
    supported_z = load_prophet_supported_z(args.prophet_checkpoint)
    sub_table = build_chemical_substitution_table(supported_z)

    use_kernel_eff = bool(args.use_kernel) and str(args.device).startswith("cuda")
    evaluator = BatchedProphetEvaluator(
        checkpoint_path=args.prophet_checkpoint,
        device=args.device,
        use_kernel=use_kernel_eff,
    )

    anchors_by_split = {"train": train_anchors, "val": val_anchors}
    shard_summaries = []
    for sp in splits:
        st = process_hard_split(
            split_name=sp,
            anchors=anchors_by_split[sp],
            out_root=out_root,
            evaluator=evaluator,
            firewall=firewall,
            split_guard=split_guard,
            sub_table=sub_table,
            args=args,
        )
        shard_summaries.append(st)

    summary_file = out_root / f"hard_regime_summary_shard{args.shard_id}.json"
    with open(summary_file, "w", encoding="utf-8") as fh:
        json.dump(shard_summaries, fh, indent=2)
    print(json.dumps(shard_summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
