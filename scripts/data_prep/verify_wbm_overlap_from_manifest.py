#!/usr/bin/env python3
"""Independent Zero-WBM-Overlap Verifier for AtomicFlow-F Published Manifest & 65,212 Transmuted Structures.

Verifies the exported AtomicFlow-F training manifest (`training_structures_manifest.tsv.gz`)
and synthetic transmuted structure archive (`transmuted_structures_65212.jsonl.gz`) against
the official Matbench Discovery WBM reference files (`2026-11-19-wbm-summary.csv.gz` and
`moyopy 0.22.0` geo-opt tables):

  1. Gate-1 Reduced-Formula Audit (100% of 1,072,352 active records, explicit 4-way partition):
     - Non-MP real pools (`Alexandria`/`sAlex`/`OMat24`, 699,767 records)
     - Non-MPtrj MP entries (`mp15w_non_mptrj_gate1`, 6,928 records)
     - Synthetic transmuted records (`65,212` records)
     - Standard public `MPtrj` records (`300,445` records, polymorph candidates forwarded to Gate-2)
     Cross-checks every non-MPtrj & synthetic record against all 256,963 WBM formulas using BOTH
     `prophet_flow.data.leakage_firewall.parse_formula_string` and independent
     `pymatgen.core.Composition(formula).reduced_formula`.
  2. Full Structure-Level Gate-2 Prototype Audit on all 65,212 Transmuted Structures:
     - Verifies BOTH initial (`cell_init`, `frac_init`) and relaxed (`cell_relaxed`,
       `frac_relaxed`) structures against `WBMLeakageFirewall` (`moyopy`, `spglib`, and
       initial/relaxed AFLOW `protostructure_spglib`).
  3. Optional Full Disk Gate-2 Prototype Audit (`--data-store`):
     - For every standard `MPtrj` structure whose reduced formula appears in WBM (polymorph
       candidates), loads the exact crystal coordinates from disk and runs the full
       `WBMLeakageFirewall.pass_gate2_prototype` cascade against BOTH all 256,963 WBM entries
       and the `unique_prototype == True` (215,488) subset, preserving canonical manifest
       `parent_id` deduplication across augmented trajectory views.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import json
import multiprocessing as mp
import os
import pathlib
import pickle
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Any

warnings.filterwarnings("ignore", message="No Pauling electronegativity.*")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"pymatgen\.analysis\.prototypes.*")

import lmdb
import lz4.frame
import msgpack
import numpy as np
import pyarrow.parquet as pq
from pymatgen.core import Composition

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prophet_flow.data.leakage_firewall import (
    WBMLeakageFirewall,
    compute_reduced_formula,
    parse_formula_string,
)

# Worker globals initialized once per worker process
_G_FW_ALL: WBMLeakageFirewall | None = None
_G_FW_UNIQ: WBMLeakageFirewall | None = None


def _init_worker_objects(fw_all: WBMLeakageFirewall, fw_uniq: WBMLeakageFirewall) -> None:
    global _G_FW_ALL, _G_FW_UNIQ
    _G_FW_ALL = fw_all
    _G_FW_UNIQ = fw_uniq


def _init_worker_from_cache(cache_path: str) -> None:
    global _G_FW_ALL, _G_FW_UNIQ
    with open(cache_path, "rb") as fh:
        fw_all, fw_uniq = pickle.load(fh)
    _G_FW_ALL = fw_all
    _G_FW_UNIQ = fw_uniq


def _check_gate2_chunk(
    items: list[tuple[str, str, str, str, list[int], np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    """Run full WBMLeakageFirewall.pass_gate2_prototype on a chunk against all WBM & unique-proto WBM."""
    assert _G_FW_ALL is not None and _G_FW_UNIQ is not None
    hits: list[dict[str, Any]] = []
    for pool_key, rec_id, parent_id, rf, z_list, frac, cell in items:
        ok_all = _G_FW_ALL.pass_gate2_prototype(z_list, frac, cell)
        if not ok_all:
            hits_uniq = not _G_FW_UNIQ.pass_gate2_prototype(z_list, frac, cell)
            hits.append(
                {
                    "pool": pool_key,
                    "record_id": rec_id,
                    "parent_id": parent_id,
                    "reduced_formula": rf,
                    "hits_wbm_unique_prototype": bool(hits_uniq),
                }
            )
    return hits


def load_wbm_pymatgen_formulas(summary_csv: pathlib.Path) -> tuple[set[str], set[str], int, int]:
    """Return `(canon_rfs, pymatgen_rfs, n_rows, n_unique_proto_rows)` across WBM summary rows."""
    canon_cache: dict[str, str] = {}
    pmg_cache: dict[str, str] = {}
    canon_rfs: set[str] = set()
    pmg_rfs: set[str] = set()
    n_rows = 0
    n_uniq_rows = 0
    with gzip.open(summary_csv, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            up_raw = str(row.get("unique_prototype", "")).strip().lower()
            if up_raw in ("true", "1", "yes"):
                n_uniq_rows += 1
            f_str = row["formula"].strip()
            c_rf = canon_cache.get(f_str)
            if c_rf is None:
                c_rf = parse_formula_string(f_str)
                canon_cache[f_str] = c_rf
            canon_rfs.add(c_rf)

            p_rf = pmg_cache.get(f_str)
            if p_rf is None:
                p_rf = Composition(f_str).reduced_formula
                pmg_cache[f_str] = p_rf
            pmg_rfs.add(p_rf)
    return canon_rfs, pmg_rfs, n_rows, n_uniq_rows


def _unpack_atomic_numbers(rec: dict[str, Any], num_atoms: int) -> list[int]:
    raw = rec["atomic_numbers"]
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) == 2 * num_atoms:
            return np.frombuffer(raw, dtype=np.int16).astype(int).tolist()
        if len(raw) == 4 * num_atoms:
            return np.frombuffer(raw, dtype=np.int32).astype(int).tolist()
        if len(raw) == 8 * num_atoms:
            return np.frombuffer(raw, dtype=np.int64).astype(int).tolist()
        if len(raw) == num_atoms:
            return np.frombuffer(raw, dtype=np.uint8).astype(int).tolist()
        raise ValueError(f"Unexpected atomic_numbers bytes len {len(raw)} for N={num_atoms}")
    return [int(x) for x in raw]


def run_verification(
    manifest_tsv_gz: pathlib.Path,
    transmuted_jsonl_gz: pathlib.Path,
    wbm_summary_csv: pathlib.Path,
    wbm_moyo_1e2_csv: pathlib.Path,
    wbm_moyo_1e5_csv: pathlib.Path,
    out_json: pathlib.Path,
    data_store: pathlib.Path | None = None,
    workers: int = 16,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[0.0s] Loading WBMLeakageFirewall (all + unique_prototype) from {wbm_summary_csv.name} ...", flush=True)
    fw = WBMLeakageFirewall.from_disk(
        summary_csv=wbm_summary_csv,
        moyo_1e2_csv=wbm_moyo_1e2_csv,
        moyo_1e5_csv=wbm_moyo_1e5_csv,
        cache_path=None,
        unique_prototypes_only=False,
    )
    fw_uniq = WBMLeakageFirewall.from_disk(
        summary_csv=wbm_summary_csv,
        moyo_1e2_csv=wbm_moyo_1e2_csv,
        moyo_1e5_csv=wbm_moyo_1e5_csv,
        cache_path=None,
        unique_prototypes_only=True,
    )
    wbm_canon_rfs, wbm_pmg_rfs, n_wbm_rows, n_wbm_uniq_rows = load_wbm_pymatgen_formulas(wbm_summary_csv)
    print(
        f"[{time.perf_counter() - t0:6.1f}s] WBM loaded: rows={n_wbm_rows:,} (unique_prototype={n_wbm_uniq_rows:,}), "
        f"canon_rfs={len(wbm_canon_rfs):,}, pmg_rfs={len(wbm_pmg_rfs):,}, "
        f"protos_1e2={len(fw.wbm_protos_1e2):,}, protos_1e5={len(fw.wbm_protos_1e5):,}, "
        f"aflow_prim={len(fw.wbm_aflow_prim_protos):,}",
        flush=True,
    )

    # 1. Scan full manifest with explicit 4-way partition:
    #    (a) transmuted_manifest_rows (65,212)
    #    (b) non_mptrj_mp_real_rows (6,928 — source_dataset contains "non_mptrj")
    #    (c) non_mp_real_rows (699,767 — Alexandria / sAlex / OMat24)
    #    (d) mptrj_real_rows (300,445 — standard public MPtrj)
    pmg_rf_cache: dict[str, str] = {}

    def _to_pmg_rf(rf: str) -> str:
        val = pmg_rf_cache.get(rf)
        if val is None:
            val = Composition(rf).reduced_formula
            pmg_rf_cache[rf] = val
        return val

    total_rows = 0
    per_pool_rows: Counter[str] = Counter()

    non_mp_real_rows = 0
    non_mp_real_wbm_canon_total = 0
    non_mp_real_wbm_pmg_total = 0
    non_mp_real_wbm_canon_sample: list[dict[str, str]] = []
    non_mp_real_wbm_pmg_sample: list[dict[str, str]] = []
    per_pool_non_mp_wbm_hits: Counter[str] = Counter()
    per_pool_non_mp_wbm_pmg_hits: Counter[str] = Counter()

    non_mptrj_mp_real_rows = 0
    non_mptrj_mp_by_pool: Counter[str] = Counter()
    non_mptrj_mp_wbm_canon_total = 0
    non_mptrj_mp_wbm_pmg_total = 0
    non_mptrj_mp_wbm_hits_sample: list[dict[str, str]] = []

    transmuted_manifest_rows = 0
    transmuted_manifest_wbm_canon_hits: list[dict[str, str]] = []
    transmuted_manifest_wbm_pmg_hits: list[dict[str, str]] = []

    mptrj_real_rows = 0
    mptrj_real_by_pool: Counter[str] = Counter()
    mptrj_formula_match_by_pool: Counter[str] = Counter()
    mptrj_formula_match_parent: dict[str, dict[str, str]] = defaultdict(dict)

    with gzip.open(manifest_tsv_gz, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            total_rows += 1
            pool = row["pool"]
            rec_id = row["record_id"]
            fam = row["parent_family"]
            pid = row["parent_id"]
            src = row["source_dataset"]
            src_l = src.lower()
            rf = row["reduced_formula"]
            is_trans = row["is_transmuted"] == "1"
            per_pool_rows[pool] += 1

            in_canon = rf in wbm_canon_rfs
            in_pmg = _to_pmg_rf(rf) in wbm_pmg_rfs

            if is_trans:
                transmuted_manifest_rows += 1
                if in_canon:
                    transmuted_manifest_wbm_canon_hits.append({"pool": pool, "record_id": rec_id, "formula": rf})
                if in_pmg:
                    transmuted_manifest_wbm_pmg_hits.append({"pool": pool, "record_id": rec_id, "formula": rf})
            elif "non_mptrj" in src_l:
                non_mptrj_mp_real_rows += 1
                non_mptrj_mp_by_pool[pool] += 1
                if in_canon:
                    non_mptrj_mp_wbm_canon_total += 1
                if in_pmg:
                    non_mptrj_mp_wbm_pmg_total += 1
                if (in_canon or in_pmg) and len(non_mptrj_mp_wbm_hits_sample) < 20:
                    non_mptrj_mp_wbm_hits_sample.append(
                        {"pool": pool, "record_id": rec_id, "parent_id": pid, "formula": rf}
                    )
            elif fam != "MP" or "alex" in src_l:
                non_mp_real_rows += 1
                if in_canon:
                    non_mp_real_wbm_canon_total += 1
                    per_pool_non_mp_wbm_hits[pool] += 1
                    if len(non_mp_real_wbm_canon_sample) < 20:
                        non_mp_real_wbm_canon_sample.append(
                            {"pool": pool, "record_id": rec_id, "parent_id": pid, "formula": rf}
                        )
                if in_pmg:
                    non_mp_real_wbm_pmg_total += 1
                    per_pool_non_mp_wbm_pmg_hits[pool] += 1
                    if len(non_mp_real_wbm_pmg_sample) < 20:
                        non_mp_real_wbm_pmg_sample.append(
                            {"pool": pool, "record_id": rec_id, "parent_id": pid, "formula": rf}
                        )
            else:
                mptrj_real_rows += 1
                mptrj_real_by_pool[pool] += 1
                if in_canon or in_pmg:
                    mptrj_formula_match_by_pool[pool] += 1
                    mptrj_formula_match_parent[pool][rec_id] = pid

    non_mptrj_plus_synth = non_mp_real_rows + non_mptrj_mp_real_rows + transmuted_manifest_rows
    print(
        f"[{time.perf_counter() - t0:6.1f}s] Manifest scanned: total={total_rows:,} "
        f"| non_mp_real={non_mp_real_rows:,} (hits_c={non_mp_real_wbm_canon_total}, hits_p={non_mp_real_wbm_pmg_total}) "
        f"| non_mptrj_mp={non_mptrj_mp_real_rows:,} (hits_c={non_mptrj_mp_wbm_canon_total}, hits_p={non_mptrj_mp_wbm_pmg_total}) "
        f"| transmuted={transmuted_manifest_rows:,} (hits_c={len(transmuted_manifest_wbm_canon_hits)}, hits_p={len(transmuted_manifest_wbm_pmg_hits)}) "
        f"| mptrj_real={mptrj_real_rows:,} (formula_polymorph_candidates={sum(mptrj_formula_match_by_pool.values()):,})",
        flush=True,
    )

    # 2. Verify all transmuted structures directly from transmuted_structures_65212.jsonl.gz
    tr_scanned = 0
    tr_formula_mismatch = 0
    tr_init_gate1_hits = 0
    tr_init_gate2_hits = 0
    tr_rel_gate2_hits = 0
    tr_k_counts: Counter[int] = Counter()
    tr_pool_counts: Counter[str] = Counter()
    tr_unique_formulas: set[str] = set()
    tr_gate2_candidates: list[tuple[str, str, str, str, list[int], np.ndarray, np.ndarray]] = []

    with gzip.open(transmuted_jsonl_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            tr_scanned += 1
            z_list = [int(z) for z in obj["atomic_numbers"]]
            rf_recomp = compute_reduced_formula(z_list)
            if rf_recomp != obj["reduced_formula"]:
                tr_formula_mismatch += 1
            tr_unique_formulas.add(rf_recomp)
            tr_k_counts[int(obj["k_transmute"])] += 1
            tr_pool_counts[str(obj["pool"])] += 1

            c0 = np.asarray(obj["cell_init"], dtype=np.float64)
            f0 = np.asarray(obj["frac_init"], dtype=np.float64)
            c1 = np.asarray(obj["cell_relaxed"], dtype=np.float64)
            f1 = np.asarray(obj["frac_relaxed"], dtype=np.float64)
            if c0.shape != (3, 3) or c1.shape != (3, 3) or f0.shape != (len(z_list), 3) or f1.shape != (len(z_list), 3):
                raise ValueError(f"Malformed coordinates in transmuted record {obj['record_id']}")
            if not (np.isfinite(c0).all() and np.isfinite(c1).all() and np.isfinite(f0).all() and np.isfinite(f1).all()):
                raise ValueError(f"Non-finite coordinates in transmuted record {obj['record_id']}")

            if not fw.pass_gate1_alexandria(z_list) or _to_pmg_rf(rf_recomp) in wbm_pmg_rfs:
                tr_init_gate1_hits += 1
                tr_gate2_candidates.append(
                    (f"{obj['pool']}:init", obj["record_id"], obj["parent_id"], rf_recomp, z_list, f0, c0)
                )
                tr_gate2_candidates.append(
                    (f"{obj['pool']}:relaxed", obj["record_id"], obj["parent_id"], rf_recomp, z_list, f1, c1)
                )

    if tr_gate2_candidates:
        for pool_tag, rec_id, pid, rf, z_list, frac, cell in tr_gate2_candidates:
            if not fw.pass_gate2_prototype(z_list, frac, cell):
                if pool_tag.endswith(":init"):
                    tr_init_gate2_hits += 1
                else:
                    tr_rel_gate2_hits += 1

    tr_count_matches_manifest = tr_scanned == transmuted_manifest_rows and tr_scanned > 0
    tr_zero_verified = (
        tr_count_matches_manifest
        and tr_formula_mismatch == 0
        and tr_init_gate1_hits == 0
        and tr_init_gate2_hits == 0
        and tr_rel_gate2_hits == 0
    )
    print(
        f"[{time.perf_counter() - t0:6.1f}s] Transmuted archive verified: count={tr_scanned:,} "
        f"(manifest={transmuted_manifest_rows:,}), unique_formulas={len(tr_unique_formulas):,}, "
        f"formula_mismatch={tr_formula_mismatch}, gate1_wbm_hits={tr_init_gate1_hits}, "
        f"gate2_init_hits={tr_init_gate2_hits}, gate2_relaxed_hits={tr_rel_gate2_hits}",
        flush=True,
    )

    # 3. Optional full Gate-2 structure-level audit of ALL standard MPtrj formula-matching structures on disk
    disk_gate2_report: dict[str, Any] = {"enabled": data_store is not None}
    if data_store is not None:
        pool_rel_map = {
            "tier2_train_combined": ("tier2_hard_regime/lmdb_train_combined", False),
            "exp_dft_tail_spliced": ("exp_dft_tail_splicing/lmdb_train_spliced", False),
            "omat24_train_spliced": ("omat24_spliced/lmdb_train_omat24_spliced", False),
            "v27_multi_transmute": ("v27_multi_transmute/lmdb_train_multi_transmute", False),
            "v40_p3_multi_transmute": ("v40_p3_multi_transmute_extra40k/lmdb_train_multi_transmute", False),
            "full_mpa_static_train": ("full_mpa_static_base/lmdb_static_train", True),
            "salex_val_static_train": ("omat24_spliced/lmdb_static_salex_train", True),
        }

        tasks: list[tuple[str, str, str, str, list[int], np.ndarray, np.ndarray]] = []
        checked_by_pool: Counter[str] = Counter()

        # First load all pure-CPU LMDB pools (zero torch import so forkserver stays minimal)
        for pool_key, cand_parent_map in sorted(mptrj_formula_match_parent.items()):
            if not cand_parent_map or pool_key == "v50_mptrj_dft_frames_l1":
                continue
            rel, is_static = pool_rel_map[pool_key]
            pool_dir = data_store / rel
            tbl = pq.read_table(pool_dir / "meta_index.parquet", columns=["idx", "traj_id"])
            idxs = tbl["idx"].to_pylist()
            tids = tbl["traj_id"].to_pylist()
            env = lmdb.open(
                str(pool_dir / "trajectories.lmdb"), subdir=False, readonly=True, lock=False, readahead=False
            )
            try:
                with env.begin(write=False) as txn:
                    for idx_val, tid in zip(idxs, tids):
                        tid_s = str(tid)
                        if tid_s not in cand_parent_map:
                            continue
                        canon_pid = cand_parent_map[tid_s]
                        raw_val = txn.get(f"{int(idx_val):09d}".encode("ascii"))
                        if raw_val is None:
                            raise KeyError(f"Missing LMDB key {int(idx_val):09d} in {pool_key}")
                        rec = msgpack.unpackb(lz4.frame.decompress(raw_val), raw=False)
                        n_at = int(rec["num_atoms"])
                        z_list = _unpack_atomic_numbers(rec, n_at)
                        rf = compute_reduced_formula(z_list)
                        if is_static or "cell_1" in rec:
                            cell = np.frombuffer(rec["cell_1"], dtype=np.float32).reshape(3, 3).astype(np.float64)
                            frac = np.frombuffer(rec["frac_1"], dtype=np.float32).reshape(n_at, 3).astype(np.float64)
                            tasks.append((pool_key, tid_s, canon_pid, rf, z_list, frac, cell))
                            checked_by_pool[pool_key] += 1
                        else:
                            cells = np.frombuffer(rec["cells"], dtype=np.float32).reshape(-1, 3, 3).astype(np.float64)
                            fracs = (
                                np.frombuffer(rec["frac_coords"], dtype=np.float32)
                                .reshape(-1, n_at, 3)
                                .astype(np.float64)
                            )
                            # Check BOTH initial and final frames of trajectory using canonical manifest parent_id
                            tasks.append((f"{pool_key}:init", tid_s, canon_pid, rf, z_list, fracs[0], cells[0]))
                            tasks.append((f"{pool_key}:final", tid_s, canon_pid, rf, z_list, fracs[-1], cells[-1]))
                            checked_by_pool[f"{pool_key}:init"] += 1
                            checked_by_pool[f"{pool_key}:final"] += 1
            finally:
                env.close()

        # Start clean worker pool (with single temp pickle file) BEFORE lazy-importing torch!
        all_hits: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="af_wbm_audit_") as tmp_dir:
            fw_cache_file = str(pathlib.Path(tmp_dir) / "fw_pair.pkl")
            use_mp = workers > 1
            ex: ProcessPoolExecutor | None = None
            if use_mp:
                with open(fw_cache_file, "wb") as pfh:
                    pickle.dump((fw, fw_uniq), pfh, protocol=pickle.HIGHEST_PROTOCOL)
                start_method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
                mp_ctx = mp.get_context(start_method)
                ex = ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp_ctx,
                    initializer=_init_worker_from_cache,
                    initargs=(fw_cache_file,),
                )
            else:
                _init_worker_objects(fw, fw_uniq)

            try:
                # Now safely lazy-import torch in the parent process ONLY (workers never import torch!)
                v50_cand_map = mptrj_formula_match_parent.get("v50_mptrj_dft_frames_l1", {})
                if v50_cand_map:
                    import torch

                    mp_frames = torch.load(
                        data_store / "v50_autonomous_calib" / "v50_mptrj_dft_frames.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    for frame_i, fr in enumerate(mp_frames):
                        mid = str(fr.get("mp_id", fr.get("material_id", fr.get("traj_id", "")))).strip()
                        rec_id = f"{mid}#frame{frame_i:06d}"
                        if rec_id not in v50_cand_map:
                            continue
                        canon_pid = v50_cand_map[rec_id]
                        z_list = [int(x) for x in np.asarray(fr["atomic_numbers"]).tolist()]
                        rf = compute_reduced_formula(z_list)
                        frac = np.asarray(fr["frac_coords"], dtype=np.float64)
                        cell = np.asarray(fr["cell"], dtype=np.float64)
                        tasks.append(("v50_mptrj_dft_frames_l1", rec_id, canon_pid, rf, z_list, frac, cell))
                        checked_by_pool["v50_mptrj_dft_frames_l1"] += 1
                    del mp_frames

                print(
                    f"[{time.perf_counter() - t0:6.1f}s] Running full Gate-2 (moyopy+spglib+AFLOW, all + unique_proto) "
                    f"on {len(tasks):,} standard MPtrj formula-matching frames across {workers} CPU workers ...",
                    flush=True,
                )
                chunk_size = max(1, min(256, len(tasks) // max(1, workers * 4) + 1))
                chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
                if ex is not None and len(chunks) > 1:
                    for ch_hits in ex.map(_check_gate2_chunk, chunks):
                        all_hits.extend(ch_hits)
                else:
                    if ex is not None:
                        _init_worker_objects(fw, fw_uniq)
                    for ch in chunks:
                        all_hits.extend(_check_gate2_chunk(ch))
            finally:
                if ex is not None:
                    ex.shutdown(wait=True)

        hits_by_pool = Counter(h["pool"] for h in all_hits)
        hits_uniq_true_by_pool = Counter(h["pool"] for h in all_hits if h["hits_wbm_unique_prototype"])
        hits_uniq_false_by_pool = Counter(h["pool"] for h in all_hits if not h["hits_wbm_unique_prototype"])
        hits_unique_parents = sorted({h["parent_id"] for h in all_hits})

        parents_by_pool: dict[str, set[str]] = defaultdict(set)
        traj_union_parents: set[str] = set()
        samples_by_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for h in all_hits:
            pk = h["pool"]
            parents_by_pool[pk].add(h["parent_id"])
            if pk.startswith("tier2_train_combined:") or pk.startswith("exp_dft_tail_spliced:"):
                traj_union_parents.add(h["parent_id"])
            if len(samples_by_pool[pk]) < 10:
                samples_by_pool[pk].append(h)

        disk_gate2_report = {
            "enabled": True,
            "total_mp_formula_matching_frames_checked": len(tasks),
            "frames_checked_by_pool": dict(sorted(checked_by_pool.items())),
            "total_gate2_prototype_hits": len(all_hits),
            "gate2_prototype_hits_by_pool": dict(sorted(hits_by_pool.items())),
            "gate2_prototype_hits_unique_prototype_true": sum(hits_uniq_true_by_pool.values()),
            "gate2_prototype_hits_unique_prototype_true_by_pool": dict(sorted(hits_uniq_true_by_pool.items())),
            "gate2_prototype_hits_unique_prototype_false_only": sum(hits_uniq_false_by_pool.values()),
            "gate2_prototype_hits_unique_prototype_false_only_by_pool": dict(sorted(hits_uniq_false_by_pool.items())),
            "gate2_hit_unique_parent_count": len(hits_unique_parents),
            "gate2_hit_unique_parent_count_trajectory_pools_union": len(traj_union_parents),
            "gate2_hit_unique_parent_count_by_pool": {
                k: len(v) for k, v in sorted(parents_by_pool.items())
            },
            "gate2_hit_sample_records_by_pool": dict(sorted(samples_by_pool.items())),
            "gate2_hit_sample_records": all_hits[:25],
        }
        print(
            f"[{time.perf_counter() - t0:6.1f}s] Disk Gate-2 complete: "
            f"checked={len(tasks):,} frames, hits={len(all_hits):,} "
            f"(uniq_proto_true={sum(hits_uniq_true_by_pool.values()):,}, "
            f"uniq_proto_false_only={sum(hits_uniq_false_by_pool.values()):,}, "
            f"unique_parents_all={len(hits_unique_parents):,}, "
            f"unique_parents_traj={len(traj_union_parents):,}, "
            f"by_pool={dict(hits_by_pool)})",
            flush=True,
        )

    strict_zero_leakage_passed = (
        total_rows > 0
        and non_mp_real_wbm_canon_total == 0
        and non_mp_real_wbm_pmg_total == 0
        and non_mptrj_mp_wbm_canon_total == 0
        and non_mptrj_mp_wbm_pmg_total == 0
        and len(transmuted_manifest_wbm_canon_hits) == 0
        and len(transmuted_manifest_wbm_pmg_hits) == 0
        and tr_zero_verified
    )

    report = {
        "schema_version": "1.1.0",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "verifier_script": "scripts/data_prep/verify_wbm_overlap_from_manifest.py",
        "strict_zero_leakage_passed": bool(strict_zero_leakage_passed),
        "wbm_reference": {
            "summary_csv": wbm_summary_csv.name,
            "moyo_1e2_csv": wbm_moyo_1e2_csv.name,
            "moyo_1e5_csv": wbm_moyo_1e5_csv.name,
            "total_wbm_structures": n_wbm_rows,
            "unique_prototype_wbm_structures": n_wbm_uniq_rows,
            "unique_canonical_reduced_formulas": len(wbm_canon_rfs),
            "unique_pymatgen_reduced_formulas": len(wbm_pmg_rfs),
            "wbm_protos_1e2_count": len(fw.wbm_protos_1e2),
            "wbm_protos_1e5_count": len(fw.wbm_protos_1e5),
            "wbm_aflow_prim_protos_count": len(fw.wbm_aflow_prim_protos),
            "wbm_spglib_protostructures_count": len(fw.wbm_spglib_protostructures),
            "unique_prototype_wbm_protos_1e2_count": len(fw_uniq.wbm_protos_1e2),
            "unique_prototype_wbm_protos_1e5_count": len(fw_uniq.wbm_protos_1e5),
            "unique_prototype_wbm_aflow_prim_protos_count": len(fw_uniq.wbm_aflow_prim_protos),
        },
        "manifest_audit": {
            "manifest_file": manifest_tsv_gz.name,
            "total_active_records": total_rows,
            "per_pool_records": dict(sorted(per_pool_rows.items())),
            "non_mp_real_records": non_mp_real_rows,
            "non_mp_real_wbm_formula_hits_canonical": non_mp_real_wbm_canon_total,
            "non_mp_real_wbm_formula_hits_pymatgen": non_mp_real_wbm_pmg_total,
            "non_mp_real_wbm_formula_hits_by_pool": dict(sorted(per_pool_non_mp_wbm_hits.items())),
            "non_mp_real_wbm_formula_hits_pymatgen_by_pool": dict(sorted(per_pool_non_mp_wbm_pmg_hits.items())),
            "non_mp_real_wbm_formula_hits_canonical_sample": non_mp_real_wbm_canon_sample,
            "non_mp_real_wbm_formula_hits_pymatgen_sample": non_mp_real_wbm_pmg_sample,
            "non_mptrj_mp_real_records": non_mptrj_mp_real_rows,
            "non_mptrj_mp_real_records_by_pool": dict(sorted(non_mptrj_mp_by_pool.items())),
            "non_mptrj_mp_wbm_formula_hits_canonical": non_mptrj_mp_wbm_canon_total,
            "non_mptrj_mp_wbm_formula_hits_pymatgen": non_mptrj_mp_wbm_pmg_total,
            "non_mptrj_mp_wbm_formula_hits_sample": non_mptrj_mp_wbm_hits_sample,
            "transmuted_manifest_records": transmuted_manifest_rows,
            "transmuted_manifest_wbm_formula_hits_canonical": len(transmuted_manifest_wbm_canon_hits),
            "transmuted_manifest_wbm_formula_hits_pymatgen": len(transmuted_manifest_wbm_pmg_hits),
            "non_mptrj_plus_synthetic_total_records": non_mptrj_plus_synth,
            "mptrj_real_records": mptrj_real_rows,
            "mptrj_real_records_by_pool": dict(sorted(mptrj_real_by_pool.items())),
            "mptrj_real_wbm_formula_polymorph_candidates_total": sum(mptrj_formula_match_by_pool.values()),
            "mptrj_real_wbm_formula_polymorph_candidates_by_pool": dict(sorted(mptrj_formula_match_by_pool.items())),
        },
        "transmuted_structures_archive_audit": {
            "archive_file": transmuted_jsonl_gz.name,
            "records_verified": tr_scanned,
            "matches_manifest_count": tr_count_matches_manifest,
            "unique_reduced_formulas": len(tr_unique_formulas),
            "by_pool": dict(sorted(tr_pool_counts.items())),
            "by_k_transmute": {str(k): int(v) for k, v in sorted(tr_k_counts.items())},
            "formula_recomputation_mismatches": tr_formula_mismatch,
            "gate1_wbm_formula_hits": tr_init_gate1_hits,
            "gate2_init_wbm_prototype_hits": tr_init_gate2_hits,
            "gate2_relaxed_wbm_prototype_hits": tr_rel_gate2_hits,
            "zero_wbm_overlap_verified": bool(tr_zero_verified),
        },
        "disk_mp_gate2_prototype_audit": disk_gate2_report,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[AUDIT WRITTEN in {report['elapsed_sec']}s] {out_json}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Independently verify zero WBM overlap on AtomicFlow-F training manifest.")
    ap.add_argument("--manifest-tsv-gz", type=pathlib.Path, required=True)
    ap.add_argument("--transmuted-jsonl-gz", type=pathlib.Path, required=True)
    ap.add_argument(
        "--wbm-summary-csv",
        type=pathlib.Path,
        default=pathlib.Path("data/wbm/2026-11-19-wbm-summary.csv.gz"),
    )
    ap.add_argument(
        "--wbm-moyo-1e2-csv",
        type=pathlib.Path,
        default=pathlib.Path("data/wbm/2026-11-19-dft-geo-opt-symprec=1e-2-moyo=0.22.0.csv.gz"),
    )
    ap.add_argument(
        "--wbm-moyo-1e5-csv",
        type=pathlib.Path,
        default=pathlib.Path("data/wbm/2026-11-19-dft-geo-opt-symprec=1e-5-moyo=0.22.0.csv.gz"),
    )
    ap.add_argument("--data-store", type=pathlib.Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    ap.add_argument(
        "--no-strict-exit",
        action="store_true",
        help="Exit 0 even if Gate-1 / transmuted WBM leakage or count mismatches are detected.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_k, "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    args = parse_args(argv)
    report = run_verification(
        manifest_tsv_gz=args.manifest_tsv_gz,
        transmuted_jsonl_gz=args.transmuted_jsonl_gz,
        wbm_summary_csv=args.wbm_summary_csv,
        wbm_moyo_1e2_csv=args.wbm_moyo_1e2_csv,
        wbm_moyo_1e5_csv=args.wbm_moyo_1e5_csv,
        out_json=args.out_json,
        data_store=args.data_store,
        workers=args.workers,
    )
    if not args.no_strict_exit and not report["strict_zero_leakage_passed"]:
        print("ERROR: Strict zero-leakage verification FAILED; see audit JSON for details.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
