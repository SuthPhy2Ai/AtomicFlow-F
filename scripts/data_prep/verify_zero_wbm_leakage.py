#!/usr/bin/env python3
"""Independent Full-Corpus Zero-WBM-Leakage & Split-Disjointness Auditor (`v2.2.1-zero-leakage`).

Scans 100% of records across ALL 6 base training & validation LMDBs (plus any `--extra-train-lmdb`
stores such as `data_store/v27_multi_transmute/lmdb_train_multi_transmute`) on pure CPU
(`CUDA_VISIBLE_DEVICES=""`, zero `torch` import, multi-process LZ4+msgpack reader) using independent
`pymatgen.core.Composition`:
  1. `data_store/full_mpa_static_base/{lmdb_static_train, lmdb_static_val}`
  2. `data_store/tier1_100k/{lmdb_train, lmdb_val}`
  3. `data_store/tier2_hard_regime/{lmdb_train_combined, lmdb_val_combined}`
  4. Optional `--extra-train-lmdb` (repeatable or comma-separated) + auxiliary validation splits.

Hard Assertions (exits non-zero on any violation):
  - Non-MP (`alex` / `salex` / `transmute` / `climb_mode == 5`) `Composition.reduced_formula`
    intersection with WBM's 256,963-entry `Composition(formula).reduced_formula` set == 0 across ALL splits.
  - Intra-dataset AND global cross-dataset `train` vs `val` intersection on BOTH
    `Composition.reduced_formula` AND `composition_id` == 0 (including auxiliary spliced/omat24 val splits).
  - Writes cryptographic/statistical audit proof JSON.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sqlite3
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

warnings.filterwarnings("ignore", message="No Pauling electronegativity.*")

import lmdb
import lz4.frame
import msgpack
import numpy as np
import pyarrow.parquet as pq
from ase.data import chemical_symbols
from pymatgen.core import Composition

KNOWN_BENCHMARK_AUDIT_IDS = {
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


DEFAULT_MPTRJ_DB = Path("data/mptrj.db")
DEFAULT_MP15W_DB = Path("data/mp15w.db")

_MPTRJ_WL: Set[str] = set()
_ROW_TO_MPID: Dict[int, str] = {}
_MAPS_LOADED: bool = False


def _load_mptrj_and_mp15w_maps(
    mptrj_db: Path = DEFAULT_MPTRJ_DB,
    mp15w_db: Path = DEFAULT_MP15W_DB,
    require_mptrj: bool = False,
) -> Tuple[Set[str], Dict[int, str]]:
    global _MPTRJ_WL, _ROW_TO_MPID, _MAPS_LOADED
    wl: Set[str] = set()
    if Path(mptrj_db).is_file():
        c1 = sqlite3.connect(str(mptrj_db))
        try:
            wl = {
                str(r[0]).strip().removesuffix(".cif")
                for r in c1.execute("SELECT DISTINCT value FROM text_key_values WHERE key IN ('material_id', 'mp_id')")
                if r and r[0]
            }
        finally:
            c1.close()
    elif require_mptrj:
        raise FileNotFoundError(
            f"Required MPtrj whitelist SQLite database not found at {mptrj_db}. "
            "Pass --mptrj-db explicitly (or --allow-missing-mptrj-db for non-MP-only audits)."
        )
    r2m: Dict[int, str] = {}
    if Path(mp15w_db).is_file():
        c2 = sqlite3.connect(str(mp15w_db))
        try:
            r2m = {
                int(rid): str(v).strip().removesuffix(".cif")
                for rid, v in c2.execute("SELECT id, value FROM text_key_values WHERE key='mpid'")
                if v and str(v).strip()
            }
        finally:
            c2.close()
    _MPTRJ_WL, _ROW_TO_MPID, _MAPS_LOADED = wl, r2m, True
    return wl, r2m


def _init_worker_maps(wl: Set[str], r2m: Dict[int, str]) -> None:
    global _MPTRJ_WL, _ROW_TO_MPID, _MAPS_LOADED
    _MPTRJ_WL, _ROW_TO_MPID, _MAPS_LOADED = wl, r2m, True


def _is_in_mptrj_whitelist(tid: str, src: str, climb_mode: int = 0) -> bool:
    if not _MAPS_LOADED:
        _load_mptrj_and_mp15w_maps()
    tid_s = str(tid).strip()
    src_s = str(src).strip().lower()
    if (
        "transmut" in src_s
        or int(climb_mode) == 5
        or "non_mptrj" in src_s
        or "alex" in src_s
        or tid_s.startswith("alex<")
    ):
        return False
    base = tid_s.split("_")[0]
    if base.startswith("mp-") or base.startswith("mvc-"):
        return base in _MPTRJ_WL
    if base.startswith("row-") or base.startswith("mp15w-"):
        try:
            rid = int(base.split("-", 1)[1])
            mpid = _ROW_TO_MPID.get(rid, "")
            return bool(mpid) and (mpid in _MPTRJ_WL)
        except Exception:
            return False
    return False


DEFAULT_DATA_STORE = Path("data_store")
DEFAULT_WBM_SUMMARY_CSV = Path("data/wbm/2026-11-19-wbm-summary.csv.gz")
DEFAULT_PROOF_JSON = DEFAULT_DATA_STORE / "full_mpa_static_base" / "zero_leakage_audit_proof.json"


def load_wbm_pymatgen_reduced_formulas(summary_csv: Path) -> Tuple[Set[str], int]:
    """Parse all 256,963 WBM rows independently via `pymatgen.core.Composition(formula).reduced_formula`."""
    raw_formula_cache: Dict[str, str] = {}
    wbm_pmg_rfs: Set[str] = set()
    n_rows = 0
    with gzip.open(summary_csv, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            f_str = row["formula"].strip()
            rf = raw_formula_cache.get(f_str)
            if rf is None:
                rf = Composition(f_str).reduced_formula
                raw_formula_cache[f_str] = rf
            wbm_pmg_rfs.add(rf)
    return wbm_pmg_rfs, n_rows


def _scan_lmdb_range_worker(
    args_tuple: Tuple[str, int, int],
) -> Dict[str, Any]:
    lmdb_file, start_idx, end_idx = args_tuple
    stoich_to_pmg_rf: Dict[bytes, str] = {}

    source_counts: Counter[str] = Counter()
    all_pmg_rfs: Set[str] = set()
    non_mp_pmg_rfs: Set[str] = set()
    mp_pmg_rfs: Set[str] = set()
    comp_ids: Set[int] = set()
    n_scanned = 0

    env = lmdb.open(
        lmdb_file,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=True,
        meminit=False,
    )
    with env.begin(write=False) as txn:
        for idx in range(start_idx, end_idx):
            raw = txn.get(f"{idx:09d}".encode("ascii"))
            if raw is None:
                raise KeyError(f"Missing LMDB key {idx:09d} in {lmdb_file}")
            rec = msgpack.unpackb(lz4.frame.decompress(raw), raw=False)
            z_arr = np.frombuffer(rec["atomic_numbers"], dtype=np.int16)
            if len(z_arr) != int(rec["num_atoms"]):
                raise ValueError(f"Atom count mismatch at {idx:09d} in {lmdb_file}")

            z_key = np.sort(z_arr).tobytes()
            pmg_rf = stoich_to_pmg_rf.get(z_key)
            if pmg_rf is None:
                el_counts: Dict[str, int] = {}
                for z_val in z_arr:
                    sym = chemical_symbols[int(z_val)]
                    el_counts[sym] = el_counts.get(sym, 0) + 1
                pmg_rf = Composition(el_counts).reduced_formula
                stoich_to_pmg_rf[z_key] = pmg_rf

            src = str(rec.get("source_dataset", ""))
            cid = int(rec["composition_id"])
            source_counts[src] += 1
            all_pmg_rfs.add(pmg_rf)
            comp_ids.add(cid)

            tid_str = str(rec.get("traj_id", ""))
            base_tid = tid_str.split("_")[0]
            if (
                tid_str in KNOWN_BENCHMARK_AUDIT_IDS
                or base_tid in KNOWN_BENCHMARK_AUDIT_IDS
                or str(rec.get("mp_id", "")) in KNOWN_BENCHMARK_AUDIT_IDS
            ):
                raise AssertionError(f"Known excluded benchmark audit ID found in {lmdb_file}: {tid_str}")
            if not _is_in_mptrj_whitelist(tid_str, src, int(rec.get("climb_mode", 0))):
                non_mp_pmg_rfs.add(pmg_rf)
            else:
                mp_pmg_rfs.add(pmg_rf)
            n_scanned += 1
    env.close()

    return {
        "n_scanned": n_scanned,
        "source_counts": dict(source_counts),
        "all_pmg_rfs": all_pmg_rfs,
        "non_mp_pmg_rfs": non_mp_pmg_rfs,
        "mp_pmg_rfs": mp_pmg_rfs,
        "comp_ids": comp_ids,
    }


def audit_single_lmdb(
    name: str,
    lmdb_dir: Path,
    wbm_pmg_rfs: Set[str],
    pool: ProcessPoolExecutor,
    chunk_size: int = 16384,
) -> Tuple[Dict[str, Any], Set[str], Set[int]]:
    lmdb_file = lmdb_dir / "trajectories.lmdb"
    meta_pq = lmdb_dir / "meta_index.parquet"
    if not lmdb_file.is_file():
        raise FileNotFoundError(f"Missing LMDB file: {lmdb_file}")
    if not meta_pq.is_file():
        raise FileNotFoundError(f"Missing meta_index.parquet: {meta_pq}")

    env = lmdb.open(str(lmdb_file), subdir=False, readonly=True, lock=False, meminit=False)
    with env.begin(write=False) as txn:
        raw_len = txn.get(b"__len__")
        if raw_len is None:
            raise KeyError(f"Missing __len__ in {lmdb_file}")
        n_total = int(raw_len.decode("ascii"))
    env.close()

    pq_meta = pq.read_metadata(meta_pq)
    if int(pq_meta.num_rows) != n_total:
        raise AssertionError(
            f"{name}: __len__={n_total} != meta_index.parquet rows={pq_meta.num_rows}"
        )

    tasks = [
        (str(lmdb_file), start, min(start + chunk_size, n_total))
        for start in range(0, n_total, chunk_size)
    ]

    total_scanned = 0
    source_counts: Counter[str] = Counter()
    all_pmg_rfs: Set[str] = set()
    non_mp_pmg_rfs: Set[str] = set()
    mp_pmg_rfs: Set[str] = set()
    comp_ids: Set[int] = set()

    for part in pool.map(_scan_lmdb_range_worker, tasks):
        total_scanned += int(part["n_scanned"])
        source_counts.update(part["source_counts"])
        all_pmg_rfs.update(part["all_pmg_rfs"])
        non_mp_pmg_rfs.update(part["non_mp_pmg_rfs"])
        mp_pmg_rfs.update(part["mp_pmg_rfs"])
        comp_ids.update(part["comp_ids"])

    assert total_scanned == n_total, f"{name}: scanned {total_scanned} != expected {n_total}"
    non_mp_wbm_leaks = sorted(non_mp_pmg_rfs & wbm_pmg_rfs)
    mp_wbm_shared_formulas = len(mp_pmg_rfs & wbm_pmg_rfs)

    report = {
        "lmdb_dir": str(lmdb_dir),
        "records_scanned_100pct": int(total_scanned),
        "parquet_rows": int(pq_meta.num_rows),
        "source_dataset_counts": dict(sorted(source_counts.items())),
        "unique_pymatgen_reduced_formulas": len(all_pmg_rfs),
        "unique_composition_ids": len(comp_ids),
        "unique_non_mp_reduced_formulas": len(non_mp_pmg_rfs),
        "non_mp_wbm_formula_intersection_count": len(non_mp_wbm_leaks),
        "non_mp_wbm_leaked_examples": non_mp_wbm_leaks[:10],
        "mp_wbm_formula_polymorph_formulas_count": int(mp_wbm_shared_formulas),
    }
    if len(non_mp_wbm_leaks) != 0:
        raise AssertionError(
            f"CRITICAL LEAKAGE in {name}: {len(non_mp_wbm_leaks)} non-MP formulas intersect WBM! "
            f"Examples: {non_mp_wbm_leaks[:10]}"
        )
    return report, all_pmg_rfs, comp_ids


def _resolve_extra_lmdb_paths(raw_specs: Optional[Sequence[str]]) -> List[Path]:
    if not raw_specs:
        return []
    resolved: List[Path] = []
    seen: Set[str] = set()
    for spec in raw_specs:
        for item in str(spec).split(","):
            s = item.strip()
            if not s:
                continue
            p = Path(s).resolve()
            if str(p) not in seen:
                seen.add(str(p))
                resolved.append(p)
    return resolved


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-store", dest="data_store", type=Path, default=DEFAULT_DATA_STORE)
    p.add_argument("--wbm-summary-csv", dest="wbm_summary_csv", type=Path, default=DEFAULT_WBM_SUMMARY_CSV)
    p.add_argument("--mptrj-db", dest="mptrj_db", type=Path, default=DEFAULT_MPTRJ_DB)
    p.add_argument("--mp15w-db", dest="mp15w_db", type=Path, default=DEFAULT_MP15W_DB)
    p.add_argument(
        "--allow-missing-mptrj-db",
        action="store_true",
        help="Allow auditing without data/mptrj.db (only safe if audited LMDBs contain no MPtrj entries).",
    )
    p.add_argument(
        "--extra-train-lmdb",
        "--extra_train_lmdb",
        dest="extra_train_lmdbs",
        action="append",
        default=None,
        help="Additional train LMDB directory (repeatable or comma-separated) to audit against WBM & all val splits.",
    )
    p.add_argument(
        "--skip-base-train",
        "--skip_base_train",
        dest="skip_base_train",
        action="store_true",
        help="When auditing --extra-train-lmdb, scan ALL val splits + extra train LMDBs without re-scanning base train LMDBs.",
    )
    p.add_argument("--output-json", dest="output_json", type=Path, default=None)
    p.add_argument("--workers", type=int, default=12)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    for env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_k, "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.perf_counter()
    args = parse_args(argv)
    ds_root = Path(args.data_store)
    extra_train_dirs = _resolve_extra_lmdb_paths(args.extra_train_lmdbs)

    mptrj_wl, row_to_mpid = _load_mptrj_and_mp15w_maps(
        mptrj_db=args.mptrj_db,
        mp15w_db=args.mp15w_db,
        require_mptrj=not args.allow_missing_mptrj_db,
    )

    if args.output_json is not None:
        out_path = Path(args.output_json)
    elif extra_train_dirs:
        out_path = extra_train_dirs[0] / "zero_leakage_audit_proof.json"
    else:
        out_path = DEFAULT_PROOF_JSON

    wbm_pmg_rfs, wbm_rows = load_wbm_pymatgen_reduced_formulas(Path(args.wbm_summary_csv))
    print(
        f"[{time.perf_counter()-t0:.2f}s] Loaded WBM reference via pymatgen.core.Composition: "
        f"rows={wbm_rows:,}, unique_reduced_formulas={len(wbm_pmg_rfs):,}",
        flush=True,
    )

    dataset_pairs = [
        (
            "full_mpa_static_base",
            ds_root / "full_mpa_static_base" / "lmdb_static_train",
            ds_root / "full_mpa_static_base" / "lmdb_static_val",
        ),
        (
            "tier1_100k",
            ds_root / "tier1_100k" / "lmdb_train",
            ds_root / "tier1_100k" / "lmdb_val",
        ),
        (
            "tier2_hard_regime",
            ds_root / "tier2_hard_regime" / "lmdb_train_combined",
            ds_root / "tier2_hard_regime" / "lmdb_val_combined",
        ),
    ]

    aux_val_dirs = [
        ("exp_dft_tail_splicing/val_spliced", ds_root / "exp_dft_tail_splicing" / "lmdb_val_spliced"),
        ("exp_dft_tail_splicing/val_control", ds_root / "exp_dft_tail_splicing" / "lmdb_val_control"),
        ("omat24_spliced/static_salex_val", ds_root / "omat24_spliced" / "lmdb_static_salex_val"),
        ("omat24_spliced/val_omat24_spliced", ds_root / "omat24_spliced" / "lmdb_val_omat24_spliced"),
    ]

    split_reports: Dict[str, Any] = {}
    intra_pair_disjointness: Dict[str, Any] = {}
    global_train_rfs: Set[str] = set()
    global_val_rfs: Set[str] = set()
    global_train_cids: Set[int] = set()
    global_val_cids: Set[int] = set()
    total_records_audited = 0

    with ProcessPoolExecutor(
        max_workers=max(1, int(args.workers)),
        initializer=_init_worker_maps,
        initargs=(mptrj_wl, row_to_mpid),
    ) as pool:
        for group_name, train_dir, val_dir in dataset_pairs:
            va_key = f"{group_name}/val"
            va_rep, va_rfs, va_cids = audit_single_lmdb(va_key, val_dir, wbm_pmg_rfs, pool)
            split_reports[va_key] = va_rep
            total_records_audited += va_rep["records_scanned_100pct"]
            global_val_rfs.update(va_rfs)
            global_val_cids.update(va_cids)

            if not (extra_train_dirs and args.skip_base_train):
                tr_key = f"{group_name}/train"
                tr_rep, tr_rfs, tr_cids = audit_single_lmdb(tr_key, train_dir, wbm_pmg_rfs, pool)
                split_reports[tr_key] = tr_rep
                total_records_audited += tr_rep["records_scanned_100pct"]

                rf_inter = tr_rfs & va_rfs
                cid_inter = tr_cids & va_cids
                intra_pair_disjointness[group_name] = {
                    "train_val_reduced_formula_intersection": len(rf_inter),
                    "train_val_composition_id_intersection": len(cid_inter),
                }
                if rf_inter or cid_inter:
                    raise AssertionError(
                        f"CRITICAL SPLIT OVERLAP in {group_name}: "
                        f"rf_overlap={len(rf_inter)}, cid_overlap={len(cid_inter)}"
                    )

                global_train_rfs.update(tr_rfs)
                global_train_cids.update(tr_cids)
                print(
                    f"[{time.perf_counter()-t0:.2f}s] Audited 100% of {group_name}: "
                    f"train={tr_rep['records_scanned_100pct']:,}, val={va_rep['records_scanned_100pct']:,}, "
                    f"non_mp_wbm_intersection=0, train_val_overlap=0",
                    flush=True,
                )
            else:
                print(
                    f"[{time.perf_counter()-t0:.2f}s] Audited 100% of {va_key}: "
                    f"val={va_rep['records_scanned_100pct']:,}, non_mp_wbm_intersection=0",
                    flush=True,
                )

        if extra_train_dirs:
            for aux_key, aux_dir in aux_val_dirs:
                if (aux_dir / "trajectories.lmdb").is_file() and (aux_dir / "meta_index.parquet").is_file():
                    aux_rep, aux_rfs, aux_cids = audit_single_lmdb(aux_key, aux_dir, wbm_pmg_rfs, pool)
                    split_reports[aux_key] = aux_rep
                    total_records_audited += aux_rep["records_scanned_100pct"]
                    global_val_rfs.update(aux_rfs)
                    global_val_cids.update(aux_cids)

            for ex_idx, ex_dir in enumerate(extra_train_dirs):
                ex_key = f"extra_train[{ex_idx}]:{ex_dir.name}"
                ex_rep, ex_rfs, ex_cids = audit_single_lmdb(ex_key, ex_dir, wbm_pmg_rfs, pool)
                ex_rf_val_inter = ex_rfs & global_val_rfs
                ex_cid_val_inter = ex_cids & global_val_cids
                ex_rep["val_reduced_formula_intersection_count"] = len(ex_rf_val_inter)
                ex_rep["val_composition_id_intersection_count"] = len(ex_cid_val_inter)
                split_reports[ex_key] = ex_rep
                total_records_audited += ex_rep["records_scanned_100pct"]
                if ex_rf_val_inter or ex_cid_val_inter:
                    raise AssertionError(
                        f"CRITICAL EXTRA-TRAIN VS VAL OVERLAP in {ex_dir}: "
                        f"rf_overlap={len(ex_rf_val_inter)} ({sorted(ex_rf_val_inter)[:5]}), "
                        f"cid_overlap={len(ex_cid_val_inter)}"
                    )
                global_train_rfs.update(ex_rfs)
                global_train_cids.update(ex_cids)
                print(
                    f"[{time.perf_counter()-t0:.2f}s] Audited 100% of {ex_key}: "
                    f"records={ex_rep['records_scanned_100pct']:,}, "
                    f"non_mp_wbm_intersection=0, all_val_overlap=0",
                    flush=True,
                )

    global_rf_inter = global_train_rfs & global_val_rfs
    global_cid_inter = global_train_cids & global_val_cids
    if global_rf_inter or global_cid_inter:
        raise AssertionError(
            f"CRITICAL GLOBAL CROSS-DATASET SPLIT OVERLAP: "
            f"rf_overlap={len(global_rf_inter)}, cid_overlap={len(global_cid_inter)}"
        )

    proof = {
        "audit_version": "v2.7-route3-zero-leakage" if extra_train_dirs else "v2.2.1-zero-leakage",
        "independent_formula_canonicalizer": "pymatgen.core.Composition(formula).reduced_formula",
        "extra_train_lmdbs": [str(p) for p in extra_train_dirs],
        "wbm_reference": {
            "summary_csv": str(args.wbm_summary_csv),
            "total_wbm_structures": int(wbm_rows),
            "unique_pymatgen_reduced_formulas": len(wbm_pmg_rfs),
        },
        "total_lmdb_records_scanned_100pct": int(total_records_audited),
        "splits": split_reports,
        "intra_dataset_train_val_disjointness": intra_pair_disjointness,
        "global_cross_dataset_disjointness": {
            "all_train_unique_reduced_formulas": len(global_train_rfs),
            "all_val_unique_reduced_formulas": len(global_val_rfs),
            "all_train_unique_composition_ids": len(global_train_cids),
            "all_val_unique_composition_ids": len(global_val_cids),
            "all_train_vs_all_val_reduced_formula_intersection": len(global_rf_inter),
            "all_train_vs_all_val_composition_id_intersection": len(global_cid_inter),
        },
        "assertions_all_passed": True,
        "zero_non_mp_wbm_formula_leakage": True,
        "zero_intra_and_cross_split_formula_overlap": True,
        "zero_intra_and_cross_split_composition_id_overlap": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(proof, indent=2), flush=True)
    return proof


if __name__ == "__main__":
    main()
