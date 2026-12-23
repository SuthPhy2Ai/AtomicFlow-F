#!/usr/bin/env python3
"""Route 3 (V2.7): Multi-Element (`k in {2, 3, 4, 5}`) Cross-Phase-Transition Trajectory Generator.

Isolated, crash-safe, 2-GPU shardable trajectory builder producing 100% Tier-1/Tier-2 schema-identical
LMDB records (`climb_mode = 5`, `source_dataset = "multi_transmute_v27"`) inside
`data_store/v27_multi_transmute/lmdb_train_multi_transmute`:

1. Strictly Clean Train-Only Parent Anchors:
   - Samples clean equilibrium parent crystals ONLY from non-WBM train stores
     (`full_mpa_static_base/lmdb_static_train` + `tier1_100k/lmdb_train`; NEVER touches any `val` store).
2. First-Principles Multi-Element (`k in {2, 3, 4, 5}`) Combinatorial Chemical Substitution:
   - Performs 2..5 simultaneous chemical substitutions per crystal (including crystallographic
     superlattice wavevector site-splitting on binary/ternary parents to form ordered 3..5 element
     chemistries such as double perovskites, quaternary chalcogenides, oxyhalides, and intermetallics).
   - Uses ONLY first-principles periodic-table chemical similarity groups (explicitly covering
     open-shell 3d magnetic `{Ti,V,Cr,Mn,Fe,Co,Ni,Cu,Mo,W}`, 4f/5f `{La..Lu,Ac,Th,Pa,U,Np,Pu}`,
     halides/chalcogenides, and hydrides/p-block — ZERO use of WBM test formulas or WBM structures).
3. Initial Perturbation & `BatchedProphetFIRE` Relaxation:
   - Covalent-radius cubed volume rescaling + mild anisotropic shear (`0.02-0.08`) + symmetry-breaking
     fractional/Cartesian jitter (`0.06-0.22 A`) + hard repulsive-core guard (`d_ij >= 0.76 * (r_i + r_j)`),
     relaxed with `BatchedProphetFIRE` (`max_steps=300`, `fmax_thresh=0.03`, `batch_size=64`).
4. Ironclad 3-Layer Zero-WBM-Leakage & Zero-Val-Leakage Firewall:
   - Gate 1 (Pre-FIRE): Independent `pymatgen.core.Composition.reduced_formula` + `compute_reduced_formula`
     + `compute_composition_id` rejecting 100% of WBM's 256,963 rows (168,150 unique reduced formulas),
     100% of all validation splits across `data_store/`, and `KNOWN_BENCHMARK_AUDIT_IDS`.
   - Gate 2 (Pre-FIRE): `WBMLeakageFirewall.pass_gate1_alexandria` + `filter_structure(..., source="transmute")`
     on the exact initial substituted structure `(z_new, frac_0, cell_0)`.
   - Gate 3 (Post-FIRE): `WBMLeakageFirewall.pass_gate1_alexandria` + `filter_structure(..., source="transmute")`
     + independent `pymatgen` formula/val check AGAIN on the final float32 relaxed endpoint `(f_end_f32, c_end_f32)`
     (and again if `global_basin_tunneling` relabels a shallow kinetic trap).
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import itertools
import json
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

warnings.filterwarnings("ignore", message="No Pauling electronegativity.*")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lmdb
import lz4.frame
import msgpack
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ase.data import chemical_symbols, covalent_radii
from pymatgen.core import Composition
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
)
from prophet_flow.data.batched_prophet_fire import sym_matrix_exp
from prophet_flow.data.inverse_climbing import check_cell_angles_ok, enforce_hard_core_guard
from prophet_flow.data.leakage_firewall import (
    DEFAULT_FIREWALL_CACHE_V3,
    DEFAULT_WBM_MOYO_1E2_CSV,
    DEFAULT_WBM_MOYO_1E5_CSV,
    DEFAULT_WBM_SUMMARY_CSV,
)
from prophet_flow.data.trajectory_lmdb import _np_left_polar_align, _np_right_log_metric_strain

SOURCE_DATASET_LABEL = "multi_transmute_v27"
CLIMB_MODE_TRANSMUTE = 5

DEFAULT_DATA_STORE = ROOT / "data_store"
DEFAULT_STATIC_TRAIN_LMDB = DEFAULT_DATA_STORE / "full_mpa_static_base" / "lmdb_static_train"
DEFAULT_TIER1_TRAIN_LMDB = DEFAULT_DATA_STORE / "tier1_100k" / "lmdb_train"
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_STORE / "v27_multi_transmute"
DEFAULT_PROPHET_CKPT = ROOT / "checkpoints" / "prophet-oame-mbd.pt"

KNOWN_BENCHMARK_AUDIT_IDS: Set[str] = {
    "mp-2235359",
    "mp15w-20459",
    "row-12739",
    "row-16097",
    "alex<agm002246990>",
    "alex<agm002275377>",
    "alex<agm003284273>",
    "wbm-1-40122",
    "wbm-3-58204",
    "wbm-1-50526",
    "wbm-3-9828",
    "wbm-1-44693",
}

_NOBLE_GAS_Z: Set[int] = {2, 10, 18, 36, 54, 86}
_COV_RADII = np.maximum(np.asarray(covalent_radii, dtype=np.float64), 0.32)

# Priority physical families (100% first-principles periodic-table blocks; zero WBM usage):
# Open-shell 3d magnetic + 4d/5d Hubbard-U, 4f lanthanides, 5f actinides, hydrides/p-block, chalcogenides/halides
_PRIORITY_CORRELATED_AND_LIGHT_Z: Set[int] = {
    1,                                           # Hydride / interstitial H
    22, 23, 24, 25, 26, 27, 28, 29, 42, 74,      # Open-shell 3d magnetic + Mo/W
    57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,  # 4f La..Lu
    89, 90, 91, 92, 93, 94,                      # 5f Ac, Th, Pa, U, Np, Pu
}

_PERIODIC_FAMILIES: List[List[int]] = [
    [1, 9, 17, 35, 53],                                              # H + Halogens
    [3, 11, 19, 37, 55],                                             # Alkali metals
    [4, 12, 20, 38, 56],                                             # Alkaline-earth metals
    [21, 39, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71],  # Group 3 + 4f Lanthanides
    [89, 90, 91, 92, 93, 94],                                        # 5f Actinides (Ac..Pu)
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
    [8, 16, 34, 52],                                                 # Group 16 Chalcogens (O, S, Se, Te)
]

_ADJACENT_GROUP_PAIRS: List[Tuple[List[int], List[int]]] = [
    ([1], [3, 5, 6, 7, 9]),                                          # Hydride / light interstitial peers
    ([3, 11, 19], [12, 20, 29, 47]),                                 # Monovalent / divalent alkali-AE-coinage
    ([4, 12, 20, 38, 56], [30, 48, 21, 39, 63, 70]),                 # AE <-> Zn/Cd, Sc/Y, divalent Eu/Yb
    ([21, 39, 57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71], [89, 90, 91, 92, 93, 94]),  # 4f <-> 5f
    ([22, 40, 72], [58, 90, 91, 92, 93, 94, 23, 41, 73, 50]),        # Tetravalent Group 4 <-> Ce/Th..Pu & Group 5
    ([22, 23, 24, 25, 26, 27, 28, 29], [22, 23, 24, 25, 26, 27, 28, 29, 42, 74]),  # Open-shell 3d magnetic + Mo/W
    ([23, 41, 73], [24, 42, 74]),
    ([24, 42, 74], [25, 43, 75, 26]),
    ([25, 43, 75], [26, 44, 76, 27]),
    ([26, 44, 76], [27, 45, 77, 28]),
    ([27, 45, 77], [28, 46, 78, 29]),
    ([28, 46, 78], [29, 47, 79, 30]),
    ([30, 48, 80], [12, 13, 31, 49]),
    ([5, 13, 31, 49, 81], [6, 14, 32, 50, 21, 39, 24, 26]),          # Al/Ga/In <-> 3d/Group-14/Sc/Y
    ([6, 14, 32, 50, 82], [5, 13, 31, 7, 15, 33, 51, 22, 40]),
    ([7, 15, 33, 51, 83], [6, 14, 32, 8, 16, 34, 52]),
    ([8, 16, 34, 52], [9, 17, 35, 53, 7, 15]),                       # Chalcogenides <-> Halides / Pnictides
]

_SUPERLATTICE_QVECS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts} | multi_transmute] {msg}", flush=True)


def canonical_pmg_reduced_formula(z_arr: Sequence[int]) -> str:
    el_counts: Dict[str, int] = {}
    for z_val in z_arr:
        sym = chemical_symbols[int(z_val)]
        el_counts[sym] = el_counts.get(sym, 0) + 1
    return Composition(el_counts).reduced_formula


def load_prophet_supported_z(prophet_ckpt: str = DEFAULT_PROPHET_CKPT) -> Set[int]:
    p = Path(prophet_ckpt)
    if p.is_file():
        try:
            with open(p, "rb") as fh:
                header = json.loads(fh.readline().decode("utf-8"))
            if "atomic_numbers" in header:
                return {int(z) for z in header["atomic_numbers"]} - _NOBLE_GAS_Z
        except Exception:
            pass
    return {z for z in range(1, 95) if z not in (84, 85, 86, 87, 88)} - _NOBLE_GAS_Z


def build_multi_element_substitution_table(supported_z: Set[int]) -> Dict[int, List[int]]:
    """Build first-principles periodic-table chemical substitution candidates per atomic number."""
    same_fam: Dict[int, List[int]] = defaultdict(list)
    adj_fam: Dict[int, List[int]] = defaultdict(list)

    for fam in _PERIODIC_FAMILIES:
        valid_fam = [z for z in fam if z in supported_z]
        for z in valid_fam:
            peers = sorted(
                [p for p in valid_fam if p != z],
                key=lambda p: abs(float(_COV_RADII[p] - _COV_RADII[z])),
            )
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
    for z in sorted(supported_z | _NOBLE_GAS_Z):
        adj_sorted = sorted(
            adj_fam[z],
            key=lambda p: abs(float(_COV_RADII[p] - _COV_RADII[z])),
        )
        combined = same_fam[z] + [p for p in adj_sorted if p not in same_fam[z]]
        filtered = [
            p
            for p in combined
            if (p in supported_z) and (0.50 <= float(_COV_RADII[p] / max(_COV_RADII[z], 0.32)) <= 1.90)
        ]
        table[z] = filtered if filtered else [p for p in combined if p in supported_z]
    return table


def load_wbm_pymatgen_reduced_formulas(summary_csv: Path) -> Tuple[Set[str], int]:
    """Independently parse all 256,963 WBM summary formulas via `pymatgen.core.Composition`."""
    raw_cache: Dict[str, str] = {}
    wbm_pmg_rfs: Set[str] = set()
    n_rows = 0
    with gzip.open(summary_csv, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            f_str = row["formula"].strip()
            rf = raw_cache.get(f_str)
            if rf is None:
                rf = Composition(f_str).reduced_formula
                raw_cache[f_str] = rf
            wbm_pmg_rfs.add(rf)
    return wbm_pmg_rfs, n_rows


def collect_all_val_and_train_sets(
    data_store: Path,
) -> Tuple[Set[str], Set[str], Set[int], Set[int]]:
    """Collect 100% of validation `(pmg_rf, pf_rf, composition_id)` across EVERY val split in `data_store`."""
    val_lmdb_dirs = [
        data_store / "full_mpa_static_base" / "lmdb_static_val",
        data_store / "tier1_100k" / "lmdb_val",
        data_store / "tier2_hard_regime" / "lmdb_val_combined",
        data_store / "exp_dft_tail_splicing" / "lmdb_val_spliced",
        data_store / "exp_dft_tail_splicing" / "lmdb_val_control",
        data_store / "omat24_spliced" / "lmdb_static_salex_val",
        data_store / "omat24_spliced" / "lmdb_val_omat24_spliced",
    ]
    train_meta_dirs = [
        data_store / "full_mpa_static_base" / "lmdb_static_train",
        data_store / "tier1_100k" / "lmdb_train",
        data_store / "tier2_hard_regime" / "lmdb_train_combined",
        data_store / "exp_dft_tail_splicing" / "lmdb_train_spliced",
        data_store / "omat24_spliced" / "lmdb_train_omat24_spliced",
        data_store / "omat24_spliced" / "lmdb_static_salex_train",
    ]

    val_pmg_rfs: Set[str] = set()
    val_pf_rfs: Set[str] = set()
    val_cids: Set[int] = set()
    stoich_cache: Dict[bytes, Tuple[str, str, int]] = {}

    for vdir in val_lmdb_dirs:
        lmdb_f = vdir / "trajectories.lmdb"
        if not lmdb_f.is_file():
            continue
        env = lmdb.open(str(lmdb_f), subdir=False, readonly=True, lock=False, readahead=True, meminit=False)
        with env.begin(write=False) as txn:
            raw_len = txn.get(b"__len__")
            n_tot = int(raw_len.decode("ascii")) if raw_len is not None else 0
            for idx in range(n_tot):
                raw = txn.get(f"{idx:09d}".encode("ascii"))
                if raw is None:
                    continue
                rec = msgpack.unpackb(lz4.frame.decompress(raw), raw=False)
                z_arr = np.frombuffer(rec["atomic_numbers"], dtype=np.int16)
                z_key = np.sort(z_arr).tobytes()
                cached = stoich_cache.get(z_key)
                if cached is None:
                    pmg_rf = canonical_pmg_reduced_formula(z_arr)
                    pf_rf = parse_formula_string(compute_reduced_formula(z_arr))
                    cid_calc = compute_composition_id(pf_rf)
                    cached = (pmg_rf, pf_rf, cid_calc)
                    stoich_cache[z_key] = cached
                val_pmg_rfs.add(cached[0])
                val_pf_rfs.add(cached[1])
                val_cids.add(cached[2])
                val_cids.add(int(rec["composition_id"]))
        env.close()

    val_pairs_pt = data_store / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    if val_pairs_pt.is_file():
        vp_list = torch.load(val_pairs_pt, map_location="cpu", weights_only=False)
        for item in vp_list:
            z_arr = np.asarray(item["atomic_numbers"], dtype=np.int16)
            z_key = np.sort(z_arr).tobytes()
            cached = stoich_cache.get(z_key)
            if cached is None:
                pmg_rf = canonical_pmg_reduced_formula(z_arr)
                pf_rf = parse_formula_string(compute_reduced_formula(z_arr))
                cid_calc = compute_composition_id(pf_rf)
                cached = (pmg_rf, pf_rf, cid_calc)
                stoich_cache[z_key] = cached
            val_pmg_rfs.add(cached[0])
            val_pf_rfs.add(cached[1])
            val_cids.add(cached[2])

    train_cids: Set[int] = set()
    for tdir in train_meta_dirs:
        mpq = tdir / "meta_index.parquet"
        if mpq.is_file():
            tbl = pq.read_table(mpq, columns=["composition_id"])
            train_cids.update(int(x) for x in tbl["composition_id"].to_pylist())
    train_cids -= val_cids
    return val_pmg_rfs, val_pf_rfs, val_cids, train_cids


class MultiTransmuteLeakageGuard:
    """Ironclad 3-Layer Zero-WBM-Leakage & Zero-Val-Leakage Firewall with per-gate counters."""

    def __init__(
        self,
        firewall: WBMLeakageFirewall,
        wbm_pmg_rfs: Set[str],
        val_pmg_rfs: Set[str],
        val_pf_rfs: Set[str],
        val_comp_ids: Set[int],
        known_train_comp_ids: Set[int],
        val_ratio: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.firewall = firewall
        self.wbm_pmg_rfs = set(wbm_pmg_rfs)
        self.wbm_pf_rfs = {parse_formula_string(str(rf)) for rf in firewall.wbm_reduced_formulas}
        self.val_pmg_rfs = set(val_pmg_rfs)
        self.val_pf_rfs = set(val_pf_rfs)
        self.val_comp_ids = set(val_comp_ids)
        self.known_train_comp_ids = set(known_train_comp_ids) - self.val_comp_ids
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)
        self._stoich_cache: Dict[bytes, Tuple[str, str, int, bool]] = {}

        self.gate1_checked = 0
        self.gate1_rejected = 0
        self.gate2_checked = 0
        self.gate2_rejected = 0
        self.gate3_checked = 0
        self.gate3_rejected = 0

    def _deterministic_new_comp_is_train(self, comp_id: int) -> bool:
        if comp_id in self.val_comp_ids:
            return False
        if comp_id in self.known_train_comp_ids:
            return True
        payload = f"prophet_flow_v2_hard:{self.seed}:{int(comp_id)}".encode("utf-8")
        u64 = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)
        return (float(u64) / float(2**64)) >= self.val_ratio

    @staticmethod
    def is_banned_id(identifier: str) -> bool:
        s = str(identifier).strip()
        if not s:
            return False
        base = s.split("_")[0]
        return (s in KNOWN_BENCHMARK_AUDIT_IDS) or (base in KNOWN_BENCHMARK_AUDIT_IDS)

    def check_formula_and_split(self, z_arr: np.ndarray) -> Tuple[bool, str, str, int]:
        z_i16 = np.asarray(z_arr, dtype=np.int16)
        z_key = np.sort(z_i16).tobytes()
        cached = self._stoich_cache.get(z_key)
        if cached is not None:
            return cached[3], cached[0], cached[1], cached[2]

        pmg_rf = canonical_pmg_reduced_formula(z_i16)
        pf_rf = parse_formula_string(compute_reduced_formula(z_i16))
        cid = int(compute_composition_id(pf_rf))

        ok = (
            (pmg_rf not in self.wbm_pmg_rfs)
            and (pf_rf not in self.wbm_pf_rfs)
            and self.firewall.pass_gate1_alexandria(z_i16.tolist())
            and (pmg_rf not in self.val_pmg_rfs)
            and (pf_rf not in self.val_pf_rfs)
            and (cid not in self.val_comp_ids)
            and self._deterministic_new_comp_is_train(cid)
        )
        self._stoich_cache[z_key] = (pmg_rf, pf_rf, cid, bool(ok))
        return bool(ok), pmg_rf, pf_rf, cid

    def pass_gate1_pre_fire(
        self,
        z_arr: np.ndarray,
        traj_id: str = "",
        parent_id: str = "",
    ) -> Tuple[bool, str, str, int]:
        """Gate 1 (Pre-FIRE): Independent pymatgen + firewall formula + split + banned-ID exclusion."""
        self.gate1_checked += 1
        if self.is_banned_id(traj_id) or self.is_banned_id(parent_id):
            self.gate1_rejected += 1
            return False, "", "", -1
        ok, pmg_rf, pf_rf, cid = self.check_formula_and_split(z_arr)
        if not ok:
            self.gate1_rejected += 1
        return ok, pmg_rf, pf_rf, cid

    def pass_gate2_pre_fire_structure(
        self,
        z_arr: np.ndarray,
        frac_0: np.ndarray,
        cell_0: np.ndarray,
        traj_id: str = "",
    ) -> bool:
        """Gate 2 (Pre-FIRE): Formula + Moyo/spglib/AFLOW prototype check on initial substituted crystal."""
        self.gate2_checked += 1
        if self.is_banned_id(traj_id):
            self.gate2_rejected += 1
            return False
        ok_f, _, _, _ = self.check_formula_and_split(z_arr)
        if not ok_f:
            self.gate2_rejected += 1
            return False
        if not self.firewall.pass_gate1_alexandria(z_arr.tolist()):
            self.gate2_rejected += 1
            return False
        if not self.firewall.filter_structure(z_arr.tolist(), frac_0, cell_0, source="transmute"):
            self.gate2_rejected += 1
            return False
        return True

    def pass_gate3_post_fire_endpoint(
        self,
        z_arr: np.ndarray,
        frac_end_f32: np.ndarray,
        cell_end_f32: np.ndarray,
        traj_id: str = "",
    ) -> bool:
        """Gate 3 (Post-FIRE): Formula + Moyo/spglib/AFLOW prototype check on final float32 relaxed crystal."""
        self.gate3_checked += 1
        if self.is_banned_id(traj_id):
            self.gate3_rejected += 1
            return False
        ok_f, _, _, _ = self.check_formula_and_split(z_arr)
        if not ok_f:
            self.gate3_rejected += 1
            return False
        f32 = np.mod(np.asarray(frac_end_f32, dtype=np.float32), np.float32(1.0))
        c32 = np.asarray(cell_end_f32, dtype=np.float32)
        if not self.firewall.pass_gate1_alexandria(z_arr.tolist()):
            self.gate3_rejected += 1
            return False
        if not self.firewall.filter_structure(z_arr.tolist(), f32, c32, source="transmute"):
            self.gate3_rejected += 1
            return False
        return True


def _assert_not_val_path(path: Path) -> None:
    for part in path.parts:
        low = part.lower()
        if low == "val" or low.startswith("val_") or low.endswith("_val") or "_val_" in low:
            raise ValueError(f"CRITICAL SAFETY VIOLATION: Parent anchor source {path} looks like a val split!")


def _split_sublattice_wavevector(
    sites: np.ndarray,
    frac_coords: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a sublattice (`len(sites) >= 2`) into two ordered crystallographic sub-sublattices."""
    q_idx = int(rng.integers(0, len(_SUPERLATTICE_QVECS)))
    q_vec = _SUPERLATTICE_QVECS[q_idx]
    phase = float(rng.uniform(0.0, 1.0))
    tie_jitter = rng.uniform(-1e-4, 1e-4, size=len(sites))
    score = np.cos(2.0 * np.pi * (frac_coords[sites] @ q_vec + phase)) + tie_jitter
    order = np.argsort(score)
    m_half = max(1, len(sites) // 2)
    return np.sort(sites[order[:m_half]]), np.sort(sites[order[m_half:]])


def _sample_weighted_replacement(
    cands: Sequence[int],
    forbidden: Set[int],
    rng: np.random.Generator,
) -> Optional[int]:
    avail = [int(z) for z in cands if int(z) not in forbidden]
    if not avail:
        return None
    weights = np.empty(len(avail), dtype=np.float64)
    for idx, z_c in enumerate(avail):
        rank_w = 1.0 if idx < 5 else 0.55
        corr_w = 2.2 if z_c in _PRIORITY_CORRELATED_AND_LIGHT_Z else 1.0
        weights[idx] = rank_w * corr_w
    weights /= weights.sum()
    return int(rng.choice(avail, p=weights))


def select_multi_element_transmutation(
    z_orig: np.ndarray,
    frac_orig: np.ndarray,
    parent_id: str,
    sub_table: Dict[int, List[int]],
    guard: MultiTransmuteLeakageGuard,
    rng: np.random.Generator,
    max_tries: int = 48,
) -> Optional[Tuple[np.ndarray, str, str, int, float, int]]:
    """Perform genuine `k in {2, 3, 4, 5}` combinatorial chemical substitutions (with site-splitting).

    Guarantees:
      - `actual_k in {2, 3, 4, 5}` distinct `(z_src -> z_dst)` chemical substitutions (`z_dst != z_src`);
      - `2 <= len(set(z_new)) <= 5` distinct elements in the resulting compound;
      - 100% Gate-1 pass (0% WBM reduced-formula overlap, 0% val overlap, 0% banned IDs).
    """
    z0 = np.asarray(z_orig, dtype=np.int64).reshape(-1)
    n_atoms = len(z0)
    if n_atoms < 2:
        return None

    max_k = min(5, n_atoms)
    k_choices = np.arange(2, max_k + 1, dtype=np.int64)
    raw_k_probs = np.array([0.25, 0.35, 0.25, 0.15][: len(k_choices)], dtype=np.float64)
    raw_k_probs /= raw_k_probs.sum()

    uniq_orig = sorted(set(int(x) for x in z0))
    orig_vol_proxy = float(np.sum(_COV_RADII[z0] ** 3))

    for _ in range(max_tries):
        target_k = int(rng.choice(k_choices, p=raw_k_probs))
        groups: List[Tuple[int, np.ndarray]] = [(z_val, np.where(z0 == z_val)[0]) for z_val in uniq_orig]

        # Site-splitting on binary/ternary/homoatomic parents to reach `target_k` or 3..5 element chemistries
        want_groups = target_k
        if len(groups) <= 3 and n_atoms >= 4 and float(rng.random()) < 0.55:
            want_groups = max(want_groups, min(5, n_atoms, len(groups) + 1))

        while len(groups) < want_groups:
            splittable = [gi for gi, (_, g_sites) in enumerate(groups) if len(g_sites) >= 2]
            if not splittable:
                break
            # Prefer splitting the largest sublattice
            splittable.sort(key=lambda gi: len(groups[gi][1]), reverse=True)
            pick_gi = splittable[0] if len(splittable) == 1 or float(rng.random()) < 0.70 else int(rng.choice(splittable))
            z_sp, sites_sp = groups.pop(pick_gi)
            g_a, g_b = _split_sublattice_wavevector(sites_sp, frac_orig, rng)
            groups.append((z_sp, g_a))
            groups.append((z_sp, g_b))

        if len(groups) < 2:
            continue
        eff_k = min(target_k, len(groups))

        # Order candidate groups: prioritize minority/cation sublattices slightly while allowing anion mixing
        grp_indices = list(range(len(groups)))
        grp_weights = np.array([1.0 / np.sqrt(float(len(groups[gi][1]))) for gi in grp_indices], dtype=np.float64)
        grp_weights /= grp_weights.sum()
        chosen_gis = rng.choice(grp_indices, size=eff_k, replace=False, p=grp_weights).tolist()

        z_new = z0.copy()
        used_for_parent_z: Dict[int, Set[int]] = defaultdict(set)
        untouched_elems = {
            int(groups[gi][0]) for gi in range(len(groups)) if gi not in set(chosen_gis)
        }
        chosen_targets_so_far: Set[int] = set(untouched_elems)
        sub_ok = True

        for gi in chosen_gis:
            z_src, g_sites = groups[gi]
            cands = sub_table.get(int(z_src), [])
            if not cands:
                sub_ok = False
                break
            # Avoid assigning the original element or duplicating a sibling split's target element
            forbid = {int(z_src)} | used_for_parent_z[int(z_src)]
            # Keep total distinct elements <= 5
            if len(chosen_targets_so_far) >= 5:
                allowed = [c for c in cands if c in chosen_targets_so_far and c not in forbid]
                z_dst = _sample_weighted_replacement(allowed, set(), rng)
            else:
                # Prefer introducing distinct new elements rather than collapsing two sublattices into 1 element
                forbid_collapse = forbid | (chosen_targets_so_far if len(chosen_targets_so_far) >= 1 else set())
                z_dst = _sample_weighted_replacement(cands, forbid_collapse, rng)
                if z_dst is None:
                    z_dst = _sample_weighted_replacement(cands, forbid, rng)

            if z_dst is None:
                sub_ok = False
                break
            z_new[g_sites] = int(z_dst)
            used_for_parent_z[int(z_src)].add(int(z_dst))
            chosen_targets_so_far.add(int(z_dst))

        if not sub_ok:
            continue

        n_uniq_new = len(set(z_new.tolist()))
        if not (2 <= n_uniq_new <= 5):
            continue

        sub_pairs = {(int(a), int(b)) for a, b in zip(z0, z_new) if int(a) != int(b)}
        actual_k = len(sub_pairs)
        if not (2 <= actual_k <= 5):
            continue

        ok_g1, pmg_rf, pf_rf, cid_new = guard.pass_gate1_pre_fire(z_new, parent_id=parent_id)
        if not ok_g1:
            continue

        new_vol_proxy = float(np.sum(_COV_RADII[z_new] ** 3))
        s_rad = float(np.clip((new_vol_proxy / max(orig_vol_proxy, 1e-6)) ** (1.0 / 3.0), 0.78, 1.32))
        return z_new, pmg_rf, pf_rf, cid_new, s_rad, actual_k

    return None


def _extract_parent_equilibrium_from_lmdb_rec(
    rec: Dict[str, Any],
    source_tag: str,
    row_idx: int,
) -> Optional[Dict[str, Any]]:
    tid = str(rec.get("traj_id", f"{source_tag}_{row_idx:07d}"))
    mp_id = str(rec.get("mp_id", ""))
    if MultiTransmuteLeakageGuard.is_banned_id(tid) or MultiTransmuteLeakageGuard.is_banned_id(mp_id):
        return None

    n = int(rec["num_atoms"])
    z = np.frombuffer(rec["atomic_numbers"], dtype=np.int16).astype(np.int64)
    if len(z) != n or n < 2:
        return None
    if any(int(zv) in _NOBLE_GAS_Z for zv in z):
        return None

    if bool(rec.get("is_static_equilibrium", False)) or ("frac_1" in rec and "cell_1" in rec):
        frac = np.mod(np.frombuffer(rec["frac_1"], dtype=np.float32).reshape(n, 3), 1.0).copy()
        cell = np.frombuffer(rec["cell_1"], dtype=np.float32).reshape(3, 3).copy()
    else:
        frac_all = np.frombuffer(rec["frac_coords"], dtype=np.float32).reshape(-1, n, 3)
        cell_all = np.frombuffer(rec["cells"], dtype=np.float32).reshape(-1, 3, 3)
        frac = np.mod(frac_all[-1], 1.0).copy()
        cell = cell_all[-1].copy()

    if not (np.all(np.isfinite(frac)) and np.all(np.isfinite(cell))):
        return None
    det = float(np.linalg.det(cell))
    if abs(det) < 1.0:
        return None
    if det < 0.0:
        cell = -cell

    return {
        "anchor_id": tid,
        "parent_source": f"{source_tag}:{rec.get('source_dataset', source_tag)}",
        "composition_id": int(rec["composition_id"]),
        "basin_id": int(rec["basin_id"]),
        "atomic_numbers": z,
        "frac_coords": frac,
        "cell": cell,
    }


def plan_global_multi_transmute_tasks(
    static_train_dir: Path,
    tier1_train_dir: Path,
    sub_table: Dict[int, List[int]],
    guard: MultiTransmuteLeakageGuard,
    max_tasks: int = 28000,
    max_parent_atoms: int = 64,
    trajs_per_parent: int = 1,
    seed: int = 2703,
) -> List[Dict[str, Any]]:
    """Deterministically plan `max_tasks` Gate-1-verified multi-element transmutation tasks on CPU."""
    _assert_not_val_path(static_train_dir)
    _assert_not_val_path(tier1_train_dir)

    rng = np.random.default_rng(int(seed))

    def _collect_candidates(db_dir: Path, tag: str) -> List[Tuple[str, Path, int, int]]:
        meta_pq = db_dir / "meta_index.parquet"
        lmdb_f = db_dir / "trajectories.lmdb"
        if not meta_pq.is_file() or not lmdb_f.is_file():
            raise FileNotFoundError(f"Missing train anchor LMDB or meta_index.parquet in {db_dir}")
        tbl = pq.read_table(meta_pq, columns=["idx", "traj_id", "composition_id", "basin_id", "num_atoms"])
        idxs = tbl["idx"].to_pylist()
        tids = tbl["traj_id"].to_pylist()
        cids = tbl["composition_id"].to_pylist()
        bids = tbl["basin_id"].to_pylist()
        natoms = tbl["num_atoms"].to_pylist()

        seen_basins: Set[int] = set()
        pool_rows: List[Tuple[str, Path, int, int]] = []
        for row_i, tid, cid, bid, na in zip(idxs, tids, cids, bids, natoms):
            na_i = int(na)
            cid_i = int(cid)
            bid_i = int(bid)
            if na_i < 2 or na_i > int(max_parent_atoms):
                continue
            if cid_i in guard.val_comp_ids:
                continue
            if MultiTransmuteLeakageGuard.is_banned_id(str(tid)):
                continue
            if bid_i in seen_basins:
                continue
            seen_basins.add(bid_i)
            pool_rows.append((tag, lmdb_f, int(row_i), na_i))
        return pool_rows

    static_pool = _collect_candidates(static_train_dir, "static_train")
    tier1_pool = _collect_candidates(tier1_train_dir, "tier1_train")
    rng.shuffle(static_pool)
    rng.shuffle(tier1_pool)

    # Interleave ~65% static_train (diverse MP+sAlex prototypes) + ~35% tier1_train (MPtrj ground states)
    interleaved: List[Tuple[str, Path, int, int]] = []
    i_s, i_t = 0, 0
    while i_s < len(static_pool) or i_t < len(tier1_pool):
        for _ in range(2):
            if i_s < len(static_pool):
                interleaved.append(static_pool[i_s])
                i_s += 1
        if i_t < len(tier1_pool):
            interleaved.append(tier1_pool[i_t])
            i_t += 1

    envs: Dict[str, lmdb.Environment] = {}
    planned: List[Dict[str, Any]] = []
    seen_traj_ids: Set[str] = set()

    try:
        for tag, lmdb_path, row_idx, _ in interleaved:
            if len(planned) >= int(max_tasks):
                break
            key_str = str(lmdb_path)
            if key_str not in envs:
                envs[key_str] = lmdb.open(
                    key_str, subdir=False, readonly=True, lock=False, readahead=False, meminit=False
                )
            with envs[key_str].begin(write=False) as txn:
                raw = txn.get(f"{row_idx:09d}".encode("ascii"))
            if raw is None:
                continue
            rec = msgpack.unpackb(lz4.frame.decompress(raw), raw=False)
            anc = _extract_parent_equilibrium_from_lmdb_rec(rec, tag, row_idx)
            if anc is None:
                continue

            for rep_i in range(max(1, int(trajs_per_parent))):
                if len(planned) >= int(max_tasks):
                    break
                tr_res = select_multi_element_transmutation(
                    z_orig=anc["atomic_numbers"],
                    frac_orig=anc["frac_coords"],
                    parent_id=anc["anchor_id"],
                    sub_table=sub_table,
                    guard=guard,
                    rng=rng,
                )
                if tr_res is None:
                    continue
                z_new, pmg_rf, pf_rf, cid_new, s_rad, actual_k = tr_res
                traj_id = f"r3m_{anc['anchor_id']}_k{actual_k}_{pf_rf}_r{rep_i}"
                if traj_id in seen_traj_ids or MultiTransmuteLeakageGuard.is_banned_id(traj_id):
                    continue
                seen_traj_ids.add(traj_id)
                planned.append(
                    {
                        "traj_id": traj_id,
                        "anchor": anc,
                        "target_comp_id": int(cid_new),
                        "target_pf_rf": str(pf_rf),
                        "target_pmg_rf": str(pmg_rf),
                        "z_transmuted": z_new,
                        "s_rad": float(s_rad),
                        "k_sub": int(actual_k),
                    }
                )
    finally:
        for env in envs.values():
            env.close()

    # Sort deterministically by `(target_comp_id, traj_id)` so composition clusters stay contiguous on shards
    planned.sort(key=lambda t: (int(t["target_comp_id"]), str(t["traj_id"])))
    return planned


def build_comp_aligned_macro_chunks(
    tasks: Sequence[Dict[str, Any]],
    target_chunk_size: int,
) -> List[List[Dict[str, Any]]]:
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


def generate_multi_transmute_initial_batch(
    transmute_tasks: Sequence[Dict[str, Any]],
    device: torch.device,
    seed: int = 2703,
    alpha_core: float = 0.76,
    shear_min: float = 0.02,
    shear_max: float = 0.08,
    jitter_min_a: float = 0.06,
    jitter_max_a: float = 0.22,
) -> List[ClimbedCrystalSample]:
    """Build rescaled + mildly sheared (`0.02-0.08`) + symmetry-broken (`0.06-0.22 A`) initial crystals
    with strict repulsive-core guard `d_ij >= 0.76 * (r_i + r_j)`."""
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

    # 1. Mild anisotropic traceless shear in [0.02, 0.08] + mild isotropic breathing in [-0.025, +0.035]
    eye = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
    raw_dev = torch.randn((B, 3, 3), generator=gen, device=device)
    sym_dev = 0.5 * (raw_dev + raw_dev.transpose(-1, -2))
    tr_dev = (sym_dev[:, 0, 0] + sym_dev[:, 1, 1] + sym_dev[:, 2, 2]).view(B, 1, 1) / 3.0
    sym_dev = sym_dev - tr_dev * eye
    dev_frob = torch.linalg.norm(sym_dev.reshape(B, 9), dim=-1).clamp(min=1e-6).view(B, 1, 1)
    target_shear = (shear_min + (shear_max - shear_min) * torch.rand((B,), generator=gen, device=device)).view(B, 1, 1)
    sym_dev = sym_dev * (target_shear / dev_frob)

    iso_jitter = (-0.025 + 0.060 * torch.rand((B,), generator=gen, device=device)).view(B, 1, 1) * eye
    sig_total = sym_dev + iso_jitter
    cand_cell = torch.bmm(cell_scaled, sym_matrix_exp(sig_total))
    cell = torch.where(check_cell_angles_ok(cand_cell, 45.0, 135.0).view(B, 1, 1), cand_cell, cell_scaled)

    # 2. Symmetry-breaking zero-CoM Cartesian jitter in [0.06, 0.22] A -> fractional pullback
    amp_cart = jitter_min_a + (jitter_max_a - jitter_min_a) * torch.rand((B,), generator=gen, device=device)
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

    # 3. Hard repulsive-core guard: d_ij >= 0.76 * (r_i + r_j)
    frac, cell = enforce_hard_core_guard(z_t, frac, cell, batch, n_node, alpha_core=alpha_core, max_iters=35)

    frac_np = frac.detach().cpu().numpy().astype(np.float32)
    cell_np = cell.detach().cpu().numpy().astype(np.float32)

    out: List[ClimbedCrystalSample] = []
    for b in range(B):
        i0, i1 = offsets_cpu[b], offsets_cpu[b + 1]
        f_b = np.mod(frac_np[i0:i1].copy(), np.float32(1.0))
        c_b = cell_np[b].copy()
        # Final scalar PBC core-ratio check; gently expand cell if ultra-dense substitution remained < 0.755
        min_rat = min_covalent_distance_ratio(z_list[b], f_b, c_b)
        if min_rat < (alpha_core - 0.005):
            scale_fix = float(np.clip((alpha_core + 0.01) / max(min_rat, 0.35), 1.01, 1.28))
            c_b = (c_b * scale_fix).astype(np.float32)
        out.append(
            ClimbedCrystalSample(
                anchor_index=b,
                climb_mode=CLIMB_MODE_TRANSMUTE,
                atomic_numbers=z_list[b].copy(),
                frac_0=f_b,
                cell_0=c_b,
                has_ridge=False,
                ridge_frac=f_b.copy(),
                ridge_cell=c_b.copy(),
                ridge_e_per_atom=0.0,
                ridge_fmax=0.0,
            )
        )
    return out


def safe_relax_batch(
    relaxer: BatchedProphetFIRE,
    relax_inputs: List[Dict[str, Any]],
    batch_slots: int,
) -> List[Optional[RelaxedTrajectoryResult]]:
    """Crash-isolated wrapper around `BatchedProphetFIRE.relax_batch` so a single pathological
    transmuted crystal can never abort a multi-hour shard."""
    if not relax_inputs:
        return []
    try:
        res = relaxer.relax_batch(
            relax_inputs,
            batch_slots=min(batch_slots, len(relax_inputs)),
            max_active_atoms=max(2048, batch_slots * 44),
        )
        return list(res)
    except Exception as exc:
        if torch.cuda.is_available():
            dev = getattr(getattr(relaxer, "evaluator", None), "device", None)
            if dev is not None and getattr(dev, "type", None) == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()
        if len(relax_inputs) == 1:
            log(f"WARNING: Isolated single pathological crystal in FIRE ({exc}); skipping item.")
            return [None]
        mid = len(relax_inputs) // 2
        left = safe_relax_batch(relaxer, relax_inputs[:mid], batch_slots=max(1, batch_slots // 2))
        right = safe_relax_batch(relaxer, relax_inputs[mid:], batch_slots=max(1, batch_slots // 2))
        return left + right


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
    za = np.asarray(z_traj, dtype=np.int64)
    zb = np.asarray(cand.atomic_numbers, dtype=np.int64)
    if len(za) != len(zb) or sorted(za.tolist()) != sorted(zb.tolist()):
        return float("inf"), float("inf"), None, None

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
    guard: MultiTransmuteLeakageGuard,
    pair_energy_margin_ev_pa: float = 0.015,
    pair_max_rmsd_a: float = 1.50,
    relabel_energy_margin_ev_pa: float = 0.025,
    relabel_max_rmsd_a: float = 1.20,
) -> Tuple[int, int]:
    """Within-composition basin tunneling with Post-Tunneling Gate-3 Firewall verification."""
    if len(packed_records) <= 1:
        for rec in packed_records:
            rec["is_tunneled"] = False
        return 0, 0

    all_cands: List[GroundBasinCandidate] = []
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
        decoded_list.append(
            {"z": z, "fracs": fracs, "cells": cells, "enes": enes, "forces": forces, "stress": stress}
        )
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

        chosen_pair: Optional[Tuple[GroundBasinCandidate, float, np.ndarray, np.ndarray]] = None
        for cand in sorted_cands:
            if cand.basin_id == cur_bid:
                continue
            de = e_end - float(cand.energy_per_atom)
            if de < pair_energy_margin_ev_pa:
                break
            if len(cand.atomic_numbers) != len(z_tr):
                continue
            rmsd, _, f_tun_u, c_tun = align_ground_basin_to_endpoint(z_tr, f_end_u, c_end, c_prev, cand)
            if f_tun_u is not None and c_tun is not None and rmsd < pair_max_rmsd_a:
                f_tun_w = np.mod(f_tun_u, np.float32(1.0)).astype(np.float32)
                c_tun_f32 = c_tun.astype(np.float32)
                if guard.pass_gate3_post_fire_endpoint(z_tr, f_tun_w, c_tun_f32, traj_id=str(rec["traj_id"])):
                    chosen_pair = (cand, rmsd, f_tun_u, c_tun_f32)
                    break

        if chosen_pair is None:
            rec["is_tunneled"] = False
            continue

        cand, rmsd, f_tun_u, c_tun_f32 = chosen_pair
        de = e_end - float(cand.energy_per_atom)
        n_paired += 1
        rec["has_tunnel_pair"] = True
        rec["tunnel_basin_id"] = int(cand.basin_id)
        rec["tunnel_energy_pa"] = float(cand.energy_per_atom)
        rec["tunnel_delta_e_pa"] = float(de)
        rec["tunnel_rmsd_A"] = float(rmsd)
        rec["tunnel_frac_1"] = np.mod(f_tun_u, np.float32(1.0)).astype(np.float32).tobytes()
        rec["tunnel_cell_1"] = c_tun_f32.tobytes()

        if de > relabel_energy_margin_ev_pa and rmsd < relabel_max_rmsd_a:
            dec["fracs"][-1] = f_tun_u
            dec["cells"][-1] = c_tun_f32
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


def pack_multi_transmute_trajectory(
    task: Dict[str, Any],
    climbed: ClimbedCrystalSample,
    relaxed: Optional[RelaxedTrajectoryResult],
    basin_registry: PolymorphBasinRegistry,
    guard: MultiTransmuteLeakageGuard,
    min_cov_ratio_end: float = 0.74,
) -> Optional[Dict[str, Any]]:
    """Validate converged FIRE trajectory, enforce Gate-3 Post-FIRE Firewall on float32 endpoint,
    and pack into the exact 8-keyframe msgpack LMDB schema."""
    if relaxed is None or not relaxed.converged:
        return None
    if not (
        np.all(np.isfinite(relaxed.energy_per_atom_traj))
        and np.all(np.isfinite(relaxed.frac_trajectory))
        and np.all(np.isfinite(relaxed.cell_trajectory))
    ):
        return None

    snaps = subsample_trajectory_arclength(relaxed)
    f_end_f32 = np.mod(snaps["frac_coords"][-1].astype(np.float32), np.float32(1.0))
    c_end_f32 = snaps["cells"][-1].astype(np.float32)
    e_start = float(relaxed.energy_per_atom_traj[0])
    e_end = float(snaps["energy_per_atom"][-1])
    vol_end = abs(float(np.linalg.det(c_end_f32)))

    if not (-25.0 <= e_end <= 5.0):
        return None
    if e_end > e_start + 0.02:
        return None

    anc = task["anchor"]
    ref_vol = abs(float(np.linalg.det(anc["cell"]))) * (float(task["s_rad"]) ** 3)
    vol_ratio = vol_end / max(ref_vol, 1e-6)
    if not (0.52 <= vol_ratio <= 2.05):
        return None

    c_t = torch.from_numpy(c_end_f32).unsqueeze(0)
    if not bool(check_cell_angles_ok(c_t, 35.0, 145.0).item()):
        return None

    if min_covalent_distance_ratio(relaxed.atomic_numbers, f_end_f32, c_end_f32) < min_cov_ratio_end:
        return None

    pf_rf = parse_formula_string(compute_reduced_formula(relaxed.atomic_numbers))
    pmg_rf = canonical_pmg_reduced_formula(relaxed.atomic_numbers)
    comp_id = int(compute_composition_id(pf_rf))
    if (
        pf_rf != str(task["target_pf_rf"])
        or pmg_rf != str(task["target_pmg_rf"])
        or comp_id != int(task["target_comp_id"])
    ):
        return None

    # Gate 3 (Post-FIRE): Re-verify WBM formula + Moyo/spglib/AFLOW prototype on final float32 endpoint!
    if not guard.pass_gate3_post_fire_endpoint(
        relaxed.atomic_numbers, f_end_f32, c_end_f32, traj_id=str(task["traj_id"])
    ):
        return None

    existing_basins = basin_registry._by_comp.get(comp_id, [])
    effective_anchor_bid = (
        min(existing_basins, key=lambda b: b.energy_per_atom).basin_id if existing_basins else None
    )
    end_basin_id, spg_end, is_crossed = basin_registry.resolve_or_register(
        atomic_numbers=relaxed.atomic_numbers,
        frac_coords=f_end_f32,
        cell=c_end_f32,
        energy_per_atom=e_end,
        anchor_basin_id=effective_anchor_bid,
    )
    if effective_anchor_bid is None:
        effective_anchor_bid = int(end_basin_id)
        is_crossed = False

    return {
        "traj_id": str(task["traj_id"]),
        "source_dataset": SOURCE_DATASET_LABEL,
        "climb_mode": CLIMB_MODE_TRANSMUTE,
        "k_transmute": int(task["k_sub"]),
        "parent_anchor_id": str(anc["anchor_id"]),
        "parent_source": str(anc["parent_source"]),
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


def _resolve_lmdb_dirs(out_dir: Path, num_shards: int, shard_id: int) -> Tuple[Path, Path]:
    """Return `(merged_lmdb_dir, shard_lmdb_dir)` without redundant nested folder names."""
    if out_dir.name == "lmdb_train_multi_transmute":
        merged_dir = out_dir
        base_root = out_dir.parent
    else:
        base_root = out_dir
        merged_dir = base_root / "lmdb_train_multi_transmute"
    shard_dir = merged_dir if num_shards == 1 else (base_root / f"lmdb_train_multi_transmute_shard{shard_id}")
    return merged_dir, shard_dir


def _reset_lmdb_dir(db_dir: Path) -> None:
    db_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("trajectories.lmdb", "trajectories.lmdb-lock", "meta_index.parquet", "shard_completed.json"):
        fpath = db_dir / fname
        if fpath.exists():
            fpath.unlink()


def _write_empty_lmdb_and_parquet(lmdb_dir: Path, map_bytes: int) -> None:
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


def merge_multi_transmute_shards(
    out_dir: Path,
    num_shards: int,
    map_size_gb: float = 8.0,
) -> Dict[str, Any]:
    """Stream-merge `lmdb_train_multi_transmute_shard0..{K-1}` into `lmdb_train_multi_transmute` (CPU-only)."""
    t0 = time.perf_counter()
    merged_dir, _ = _resolve_lmdb_dirs(out_dir, num_shards=num_shards, shard_id=0)
    if num_shards == 1 and (merged_dir / "trajectories.lmdb").is_file():
        tbl = pq.read_table(merged_dir / "meta_index.parquet")
        return {
            "lmdb_dir": str(merged_dir),
            "num_shards": 1,
            "written_trajectories": len(tbl),
            "unique_compositions": len(set(tbl["composition_id"].to_pylist())) if len(tbl) else 0,
            "unique_basins": len(set(tbl["basin_id"].to_pylist())) if len(tbl) else 0,
            "zero_cross_shard_composition_overlap": True,
            "elapsed_sec": 0.0,
        }

    shard_dirs = [_resolve_lmdb_dirs(out_dir, num_shards=num_shards, shard_id=s)[1] for s in range(num_shards)]
    missing = [str(d) for d in shard_dirs if not (d / "trajectories.lmdb").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Route-3 shard LMDBs: {missing}")

    _reset_lmdb_dir(merged_dir)
    dst_env = lmdb.open(
        str(merged_dir / "trajectories.lmdb"),
        map_size=int(map_size_gb * (1024**3) * max(1, num_shards)),
        subdir=False,
        meminit=False,
        map_async=True,
    )

    global_idx = 0
    total_crossed = 0
    merged_tables: List[pa.Table] = []
    per_shard_counts: List[int] = []
    shard_comp_sets: List[Set[int]] = []
    txn_batch = 4096

    for s_dir in shard_dirs:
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
            cids_s = set(int(x) for x in tbl["composition_id"].to_pylist())
            for prev_set in shard_comp_sets:
                inter = prev_set & cids_s
                if inter:
                    raise RuntimeError(f"CRITICAL: Cross-shard composition overlap ({len(inter)} cids) during merge!")
            shard_comp_sets.append(cids_s)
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

    if merged_tables:
        full_tbl = pa.concat_tables(merged_tables)
        pq.write_table(full_tbl, merged_dir / "meta_index.parquet")
        unique_comps = len(set(full_tbl["composition_id"].to_pylist()))
        unique_basins = len(set(full_tbl["basin_id"].to_pylist()))
    else:
        _write_empty_lmdb_and_parquet(merged_dir, int(map_size_gb * (1024**3)))
        unique_comps = 0
        unique_basins = 0

    summary = {
        "lmdb_dir": str(merged_dir),
        "num_shards": int(num_shards),
        "per_shard_written": per_shard_counts,
        "written_trajectories": int(global_idx),
        "basin_crossed_polymorphs": int(total_crossed),
        "unique_compositions": int(unique_comps),
        "unique_basins": int(unique_basins),
        "zero_cross_shard_composition_overlap": True,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_json = merged_dir.parent / "multi_transmute_merge_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _peak_gpu_mib(device_str: str) -> float:
    if torch.cuda.is_available() and "cuda" in device_str:
        return float(torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024**2))
    return 0.0


def run_shard(
    args: argparse.Namespace,
    guard: MultiTransmuteLeakageGuard,
    sub_table: Dict[int, List[int]],
    evaluator: BatchedProphetEvaluator,
) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    _, lmdb_dir = _resolve_lmdb_dirs(out_dir, num_shards=int(args.num_shards), shard_id=int(args.shard_id))
    done_marker = lmdb_dir / "shard_completed.json"
    map_bytes = int(float(args.lmdb_map_size_gb) * (1024**3))

    if args.overwrite:
        _reset_lmdb_dir(lmdb_dir)
    elif (
        done_marker.is_file()
        and (lmdb_dir / "trajectories.lmdb").is_file()
        and (lmdb_dir / "meta_index.parquet").is_file()
    ):
        saved = json.loads(done_marker.read_text(encoding="utf-8"))
        log(
            f"[shard {args.shard_id}/{args.num_shards}] Already completed "
            f"({saved.get('written_trajectories', 0)} trajs); skipping on crash-safe resume."
        )
        saved["resumed_completed"] = True
        return saved

    t_plan0 = time.perf_counter()
    all_tasks = plan_global_multi_transmute_tasks(
        static_train_dir=Path(args.static_train_lmdb),
        tier1_train_dir=Path(args.tier1_train_lmdb),
        sub_table=sub_table,
        guard=guard,
        max_tasks=int(args.max_tasks),
        max_parent_atoms=int(args.max_parent_atoms),
        trajs_per_parent=int(args.trajs_per_parent),
        seed=int(args.seed),
    )
    unique_target_comps = sorted({int(t["target_comp_id"]) for t in all_tasks})
    shard_comps = {
        cid for idx_c, cid in enumerate(unique_target_comps) if (idx_c % int(args.num_shards)) == int(args.shard_id)
    }
    shard_tasks = [t for t in all_tasks if int(t["target_comp_id"]) in shard_comps]
    log(
        f"[shard {args.shard_id}/{args.num_shards}] Planned {len(all_tasks):,} global Gate-1 tasks "
        f"({len(shard_tasks):,} on this shard, {len(shard_comps):,} unique compositions) in {time.perf_counter()-t_plan0:.2f}s "
        f"[Gate1 checked={guard.gate1_checked:,}, rejected={guard.gate1_rejected:,}]."
    )

    if not shard_tasks:
        _write_empty_lmdb_and_parquet(lmdb_dir, map_bytes)
        empty_summary = {
            "shard_id": int(args.shard_id),
            "num_shards": int(args.num_shards),
            "lmdb_dir": str(lmdb_dir),
            "planned_tasks": 0,
            "written_trajectories": 0,
            "zero_wbm_leakage": True,
            "zero_val_leakage": True,
        }
        done_marker.write_text(json.dumps(empty_summary, indent=2) + "\n", encoding="utf-8")
        return empty_summary

    batch_size = int(args.batch_size)
    macro_chunk_size = max(batch_size * 4, 128) if len(shard_tasks) >= batch_size * 4 else len(shard_tasks)
    macro_chunks = build_comp_aligned_macro_chunks(shard_tasks, target_chunk_size=macro_chunk_size)

    relaxer = BatchedProphetFIRE(
        evaluator=evaluator,
        fmax_tol=float(args.fmax_thresh),
        smax_gpa_tol=float(args.smax_gpa_tol),
        max_steps=int(args.max_steps),
        r_skin=0.60,
    )
    registry = PolymorphBasinRegistry()
    writer = TrajectoryLMDBWriter(lmdb_dir, map_size_bytes=map_bytes, resume=not args.overwrite)

    done_traj_ids: Set[str] = set()
    total_attempted = 0
    total_converged = 0
    total_written = 0
    total_crossed = 0
    total_tunneled = 0
    total_tunnel_paired = 0
    k_counts: Counter[str] = Counter()
    nel_counts: Counter[str] = Counter()
    priority_z_trajs = 0

    if not args.overwrite and writer._count > 0:
        for rec_old in writer.iter_existing_records():
            tid_old = str(rec_old["traj_id"])
            done_traj_ids.add(tid_old)
            z_old = np.asarray(rec_old["atomic_numbers"], dtype=np.int64)
            registry.resolve_or_register(
                z_old,
                rec_old["frac_coords"][-1],
                rec_old["cells"][-1],
                float(rec_old["energy_per_atom"][-1]),
            )
            k_old = rec_old.get("k_transmute", None)
            if k_old is None:
                for tok in tid_old.split("_"):
                    if len(tok) == 2 and tok.startswith("k") and tok[1].isdigit():
                        k_old = int(tok[1])
                        break
            k_counts[f"k={int(k_old if k_old is not None else 2)}"] += 1
            nel_counts[f"{len(set(z_old.tolist()))}_elements"] += 1
            if any(int(zv) in _PRIORITY_CORRELATED_AND_LIGHT_Z for zv in z_old):
                priority_z_trajs += 1
        total_written = writer._count
        total_crossed = sum(1 for r in writer._meta_rows if r["is_basin_crossed"])
        log(f"[shard {args.shard_id}/{args.num_shards}] Crash-safe resume loaded {total_written:,} existing trajectories.")

    t0 = time.perf_counter()
    session_processed = 0
    tasks_processed = 0
    total_planned = len(shard_tasks)

    for mc_idx, mchunk in enumerate(macro_chunks, start=1):
        pending = [t for t in mchunk if str(t["traj_id"]) not in done_traj_ids]
        if not pending:
            tasks_processed += len(mchunk)
            continue

        chunk_seed = int(args.seed) + 100_003 * (int(args.shard_id) + 1) + 997 * mc_idx
        climbed_all: List[ClimbedCrystalSample] = []
        for s0 in range(0, len(pending), batch_size):
            sub_tasks = pending[s0 : s0 + batch_size]
            cl_sub = generate_multi_transmute_initial_batch(
                sub_tasks,
                device=evaluator.device,
                seed=chunk_seed + s0,
                alpha_core=0.76,
            )
            climbed_all.extend(cl_sub)

        # Gate 2 (Pre-FIRE): Verify formula + Moyo/spglib/AFLOW prototype on exact initial substituted structure
        g2_tasks: List[Dict[str, Any]] = []
        g2_climbed: List[ClimbedCrystalSample] = []
        for t_info, cl_s in zip(pending, climbed_all):
            if guard.pass_gate2_pre_fire_structure(
                cl_s.atomic_numbers, cl_s.frac_0, cl_s.cell_0, traj_id=str(t_info["traj_id"])
            ):
                g2_tasks.append(t_info)
                g2_climbed.append(cl_s)

        relax_inputs = [
            {"atomic_numbers": c.atomic_numbers, "frac_coords": c.frac_0, "cell": c.cell_0}
            for c in g2_climbed
        ]
        relaxed_list = safe_relax_batch(relaxer, relax_inputs, batch_slots=batch_size)

        records_by_comp: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t_info, cl_s, rl_s in zip(g2_tasks, g2_climbed, relaxed_list):
            total_attempted += 1
            if rl_s is not None and rl_s.converged:
                total_converged += 1
            rec = pack_multi_transmute_trajectory(
                task=t_info,
                climbed=cl_s,
                relaxed=rl_s,
                basin_registry=registry,
                guard=guard,
            )
            if rec is not None:
                records_by_comp[int(rec["composition_id"])].append(rec)

        packed_batch: List[Dict[str, Any]] = []
        for cid in sorted(records_by_comp.keys()):
            comp_recs = records_by_comp[cid]
            if not args.disable_global_tunneling:
                n_rel, n_pair = apply_global_basin_tunneling(comp_recs, guard=guard)
                total_tunneled += n_rel
                total_tunnel_paired += n_pair
            for r in comp_recs:
                packed_batch.append(r)
                total_written += 1
                if r["is_basin_crossed"]:
                    total_crossed += 1
                k_counts[f"k={int(r.get('k_transmute', 2))}"] += 1
                z_r = np.frombuffer(r["atomic_numbers"], dtype=np.int16)
                nel_counts[f"{len(set(z_r.tolist()))}_elements"] += 1
                if any(int(zv) in _PRIORITY_CORRELATED_AND_LIGHT_Z for zv in z_r):
                    priority_z_trajs += 1

        if packed_batch:
            writer.write_batch(packed_batch)
        del climbed_all, g2_climbed, relaxed_list
        gc.collect()

        tasks_processed += len(mchunk)
        session_processed += len(pending)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        rate = session_processed / elapsed
        eta_s = max(0.0, (total_planned - tasks_processed) / max(rate, 1e-6))
        conv_pct = 100.0 * total_converged / max(1, total_attempted)
        log(
            f"[shard {args.shard_id}/{args.num_shards}] chunk={mc_idx}/{len(macro_chunks)} "
            f"tasks={tasks_processed}/{total_planned} written={total_written} conv={conv_pct:.1f}% "
            f"crossed={total_crossed} tunneled={total_tunneled} "
            f"g2_rej={guard.gate2_rejected} g3_rej={guard.gate3_rejected} "
            f"speed={rate:.2f} traj/s VRAM={_peak_gpu_mib(args.device):.0f}MiB ETA={eta_s:.1f}s"
        )

    if total_written == 0:
        with writer.env.begin(write=True) as txn:
            txn.put(b"__len__", b"0")
    writer.close()

    summary = {
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "lmdb_dir": str(lmdb_dir),
        "source_dataset": SOURCE_DATASET_LABEL,
        "climb_mode": CLIMB_MODE_TRANSMUTE,
        "planned_tasks": int(total_planned),
        "fire_attempted": int(total_attempted),
        "fire_converged": int(total_converged),
        "written_trajectories": int(total_written),
        "basin_crossed_polymorphs": int(total_crossed),
        "tunneled_trajectories": int(total_tunneled),
        "tunnel_paired_trajectories": int(total_tunnel_paired),
        "k_substitution_counts": dict(sorted(k_counts.items())),
        "element_arity_counts": dict(sorted(nel_counts.items())),
        "priority_3d_4f_5f_H_trajectories": int(priority_z_trajs),
        "firewall_telemetry": {
            "gate1_pre_fire_checked": int(guard.gate1_checked),
            "gate1_pre_fire_rejected": int(guard.gate1_rejected),
            "gate2_pre_fire_checked": int(guard.gate2_checked),
            "gate2_pre_fire_rejected": int(guard.gate2_rejected),
            "gate3_post_fire_checked": int(guard.gate3_checked),
            "gate3_post_fire_rejected": int(guard.gate3_rejected),
        },
        "zero_wbm_leakage": True,
        "zero_val_leakage": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    done_marker.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-store", "--data_store", dest="data_store", type=Path, default=DEFAULT_DATA_STORE)
    p.add_argument(
        "--static-train-lmdb",
        "--static_train_lmdb",
        dest="static_train_lmdb",
        type=Path,
        default=DEFAULT_STATIC_TRAIN_LMDB,
    )
    p.add_argument(
        "--tier1-train-lmdb",
        "--tier1_train_lmdb",
        dest="tier1_train_lmdb",
        type=Path,
        default=DEFAULT_TIER1_TRAIN_LMDB,
    )
    p.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        "--output_root",
        dest="output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    p.add_argument("--prophet-checkpoint", "--prophet_checkpoint", dest="prophet_checkpoint", type=str, default=DEFAULT_PROPHET_CKPT)
    p.add_argument("--wbm-summary-csv", "--wbm_summary_csv", dest="wbm_summary_csv", type=Path, default=DEFAULT_WBM_SUMMARY_CSV)
    p.add_argument("--wbm-moyo-1e2-csv", "--wbm_moyo_1e2_csv", dest="wbm_moyo_1e2_csv", type=Path, default=DEFAULT_WBM_MOYO_1E2_CSV)
    p.add_argument("--wbm-moyo-1e5-csv", "--wbm_moyo_1e5_csv", dest="wbm_moyo_1e5_csv", type=Path, default=DEFAULT_WBM_MOYO_1E5_CSV)

    p.add_argument("--max-tasks", "--max_tasks", "--target-trajs", "--target_trajs", dest="max_tasks", type=int, default=28000)
    p.add_argument("--max-parent-atoms", "--max_parent_atoms", dest="max_parent_atoms", type=int, default=64)
    p.add_argument("--trajs-per-parent", "--trajs_per_parent", dest="trajs_per_parent", type=int, default=1)

    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=300)
    p.add_argument("--fmax-thresh", "--fmax_thresh", "--fmax-tol", "--fmax_tol", dest="fmax_thresh", type=float, default=0.03)
    p.add_argument("--smax-gpa-tol", "--smax_gpa_tol", dest="smax_gpa_tol", type=float, default=0.25)
    p.add_argument("--batch-size", "--batch_size", "--batch-slots", "--batch_slots", dest="batch_size", type=int, default=64)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--use-kernel", "--use_kernel", dest="use_kernel", action="store_true", default=True)
    p.add_argument("--no-kernel", "--no_kernel", dest="use_kernel", action="store_false")
    p.add_argument("--lmdb-map-size-gb", "--lmdb_map_size_gb", dest="lmdb_map_size_gb", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=2703)

    p.add_argument("--shard-id", "--shard_id", dest="shard_id", type=int, default=0)
    p.add_argument("--num-shards", "--num_shards", dest="num_shards", type=int, default=1)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--merge-only", "--merge_only", "--merge-shards", "--merge_shards", dest="merge_only", action="store_true")
    p.add_argument("--disable-global-tunneling", "--disable_global_tunneling", dest="disable_global_tunneling", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if int(args.num_shards) < 1:
        raise ValueError(f"--num-shards must be >= 1, got {args.num_shards}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        st = merge_multi_transmute_shards(
            out_dir=out_dir,
            num_shards=int(args.num_shards),
            map_size_gb=float(args.lmdb_map_size_gb),
        )
        print(json.dumps(st, indent=2), flush=True)
        return

    if not (0 <= int(args.shard_id) < int(args.num_shards)):
        raise ValueError(f"--shard-id must be in [0, {int(args.num_shards) - 1}], got {args.shard_id}")

    _assert_not_val_path(Path(args.static_train_lmdb))
    _assert_not_val_path(Path(args.tier1_train_lmdb))

    t_init = time.perf_counter()
    wbm_pmg_rfs, wbm_rows = load_wbm_pymatgen_reduced_formulas(Path(args.wbm_summary_csv))
    firewall = WBMLeakageFirewall.from_disk(
        summary_csv=Path(args.wbm_summary_csv),
        moyo_1e2_csv=Path(args.wbm_moyo_1e2_csv),
        moyo_1e5_csv=Path(args.wbm_moyo_1e5_csv),
        cache_path=DEFAULT_FIREWALL_CACHE_V3,
    )
    val_pmg_rfs, val_pf_rfs, val_cids, train_cids = collect_all_val_and_train_sets(Path(args.data_store))
    guard = MultiTransmuteLeakageGuard(
        firewall=firewall,
        wbm_pmg_rfs=wbm_pmg_rfs,
        val_pmg_rfs=val_pmg_rfs,
        val_pf_rfs=val_pf_rfs,
        val_comp_ids=val_cids,
        known_train_comp_ids=train_cids,
        val_ratio=0.05,
        seed=42,
    )
    supported_z = load_prophet_supported_z(args.prophet_checkpoint)
    sub_table = build_multi_element_substitution_table(supported_z)
    log(
        f"Initialized 3-Gate Zero-Leakage Firewall in {time.perf_counter()-t_init:.2f}s "
        f"(wbm_rows={wbm_rows:,}, wbm_pmg_rfs={len(wbm_pmg_rfs):,}, "
        f"val_pmg_rfs={len(val_pmg_rfs):,}, val_cids={len(val_cids):,}, supported_z={len(supported_z)})."
    )

    effective_kernel = bool(args.use_kernel and str(args.device).startswith("cuda") and torch.cuda.is_available())
    evaluator = BatchedProphetEvaluator(
        checkpoint_path=args.prophet_checkpoint,
        device=args.device,
        use_kernel=effective_kernel,
    )

    summary = run_shard(args=args, guard=guard, sub_table=sub_table, evaluator=evaluator)
    summary_path = out_dir / f"multi_transmute_summary_shard{args.shard_id}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
