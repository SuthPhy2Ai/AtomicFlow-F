#!/usr/bin/env python3
"""Build Clean `MP15w + sAlex` Static DFT Equilibrium LMDB Base (`v2.2.1-redteam-zero-leakage`).

Strict Three-Gate Red-Team Decontamination Architecture (Pure CPU, Zero-Torch, CoW Parallel):
1. Gate 1 (100% Mandatory Hard Exclusion on ALL non-MP / `Alex-MP-20` entries):
   - Every non-MP (`salex_full`) structure whose canonical `reduced_formula` appears in WBM's
     168,150+ unique reduced formulas is UNCONDITIONALLY REJECTED (`0` WBM formulas allowed in
     `lmdb_static_train` or `lmdb_static_val` from Alexandria).
2. Gate 2 (Full Upgraded Primitive-Cell + Cheshire + Initial/Final AFLOW Check on ALL `mp15w.db` entries):
   - Zero `(reduced_formula, num_atoms)` shortcuts: EVERY `mp15w.db` structure whose `reduced_formula`
     appears in WBM runs the full `firewall.pass_gate2_prototype(z, frac, cell)` cascade:
     * `moyopy` `prim_std_cell` + Cheshire Euclidean normalizer canonicalization (`1e-2` & `1e-5`);
     * `spglib` primitive cell standardization + Cheshire canonicalization (`1e-2` & `1e-5`);
     * `get_protostructure_label_from_spglib` (`init_symprec=0.1` & `1e-2`) against all 513,926 WBM
       `protostructure_spglib` (relaxed) and `protostructure_spglib_initial_structure` (initial) labels.
3. Gate 3 (Strict Zero Train/Val Composition Overlap):
   - Enforces 0% overlap in BOTH `reduced_formula` and `composition_id` across `train` and `val`,
     preserving exact split ownership from `tier1_100k` and `tier2_hard_regime`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import lmdb
import lz4.frame
import msgpack
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pymatgen.symmetry.groups import SpaceGroup

_FW_PATH = Path(__file__).resolve().parents[2] / "prophet_flow" / "data" / "leakage_firewall.py"
_FW_MOD_CACHE: Optional[Any] = None


def _get_fw_mod() -> Any:
    """Lazily load `leakage_firewall.py` without triggering `prophet_flow/data/__init__.py` (`import torch`)."""
    global _FW_MOD_CACHE
    if _FW_MOD_CACHE is not None:
        return _FW_MOD_CACHE
    existing = sys.modules.get("prophet_flow.data.leakage_firewall")
    if existing is not None:
        _FW_MOD_CACHE = existing
        return existing
    spec = importlib.util.spec_from_file_location("_pf_leakage_firewall_notorch", str(_FW_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_pf_leakage_firewall_notorch"] = mod
    spec.loader.exec_module(mod)
    _FW_MOD_CACHE = mod
    return mod


DEFAULT_WBM_SUMMARY_CSV = Path("data/wbm/2026-11-19-wbm-summary.csv.gz")
DEFAULT_WBM_MOYO_1E2_CSV = Path("data/wbm/2026-11-19-dft-geo-opt-symprec=1e-2-moyo=0.22.0.csv.gz")
DEFAULT_WBM_MOYO_1E5_CSV = Path("data/wbm/2026-11-19-dft-geo-opt-symprec=1e-5-moyo=0.22.0.csv.gz")
DEFAULT_FIREWALL_CACHE_V3 = Path("data_store/.wbm_firewall_cache_v4.pkl")
DEFAULT_MPTRJ_DB = Path("data/mptrj.db")

DEFAULT_MP15W_DB = "data/mp15w.db"
DEFAULT_ALEX_MP20_DIR = "data/Alex-MP-20"
DEFAULT_PROPHET_CKPT = "checkpoints/prophet-oame-mbd.pt"
DEFAULT_TIER1_ROOT = "data_store/tier1_100k"
DEFAULT_TIER2_ROOT = "data_store/tier2_hard_regime"
DEFAULT_OUT_ROOT = "data_store/full_mpa_static_base"

_GLOBAL_FIREWALL: Optional[Any] = None


def _init_worker(
    summary_csv: str,
    moyo_1e2_csv: str,
    moyo_1e5_csv: str,
    cache_path: str,
) -> None:
    global _GLOBAL_FIREWALL
    if _GLOBAL_FIREWALL is None:
        fw_mod = _get_fw_mod()
        _GLOBAL_FIREWALL = fw_mod.WBMLeakageFirewall.from_disk(
            summary_csv=Path(summary_csv),
            moyo_1e2_csv=Path(moyo_1e2_csv),
            moyo_1e5_csv=Path(moyo_1e5_csv),
            cache_path=Path(cache_path),
        )
        _GLOBAL_FIREWALL._get_rf_sets("")


def _warmup_worker(_x: int) -> int:
    return os.getpid()


def _gate2_worker_chunk(
    chunk: List[Tuple[int, int, bytes, bytes, bytes]],
) -> List[Tuple[int, bool, int]]:
    fw = _GLOBAL_FIREWALL
    assert fw is not None
    compute_moyo_prototype = _get_fw_mod().compute_moyo_prototype
    out: List[Tuple[int, bool, int]] = []
    for cand_idx, n_atoms, z_b, frac_b, cell_b in chunk:
        z = np.frombuffer(z_b, dtype=np.int16)
        frac = np.frombuffer(frac_b, dtype=np.float32).reshape(n_atoms, 3)
        cell = np.frombuffer(cell_b, dtype=np.float32).reshape(3, 3)
        passed = bool(fw.pass_gate2_prototype(z, frac, cell))
        spg_moyo = int(compute_moyo_prototype(z, frac, cell, symprec=1e-2)[0]) if passed else 0
        out.append((cand_idx, passed, spg_moyo))
    return out


def _encode_lmdb_worker_chunk(
    items: List[Tuple[int, str, str, int, int, int, bytes, bytes, bytes, bytes]],
) -> List[Tuple[bytes, bytes]]:
    encoded: List[Tuple[bytes, bytes]] = []
    for idx, anchor_id, src_ds, comp_id, spg_end, n_atoms, z_b, sp_b, frac_b, cell_b in items:
        neg_bid = -(int(idx) + 1)
        rec = {
            "traj_id": anchor_id,
            "source_dataset": src_ds,
            "is_static_equilibrium": True,
            "climb_mode": 7,
            "composition_id": int(comp_id),
            "basin_id": neg_bid,
            "anchor_basin_id": neg_bid,
            "is_basin_crossed": False,
            "has_ridge_decoy": False,
            "spg_end": int(spg_end),
            "num_atoms": int(n_atoms),
            "atomic_numbers": z_b,  # int16 bytes (2 * N)
            "species": sp_b,         # int16 bytes (2 * N), Prophet 0..88 LUT
            "frac_1": frac_b,        # float32 bytes (N, 3)
            "cell_1": cell_b,        # float32 bytes (3, 3)
        }
        encoded.append(
            (f"{int(idx):09d}".encode("ascii"), lz4.frame.compress(msgpack.packb(rec, use_bin_type=True)))
        )
    return encoded


def load_prophet_lut(prophet_ckpt: Path) -> np.ndarray:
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


def load_cached_wbm_firewall(
    summary_csv: Path = DEFAULT_WBM_SUMMARY_CSV,
    moyo_1e2_csv: Path = DEFAULT_WBM_MOYO_1E2_CSV,
    moyo_1e5_csv: Path = DEFAULT_WBM_MOYO_1E5_CSV,
    cache_path: Path = DEFAULT_FIREWALL_CACHE_V3,
) -> Any:
    return _get_fw_mod().WBMLeakageFirewall.from_disk(
        summary_csv=summary_csv,
        moyo_1e2_csv=moyo_1e2_csv,
        moyo_1e5_csv=moyo_1e5_csv,
        cache_path=cache_path,
    )


def _deterministic_new_comp_is_val(comp_id: int, val_ratio: float = 0.05, seed: int = 42) -> bool:
    payload = f"prophet_flow_v2_hard:{int(seed)}:{int(comp_id)}".encode("utf-8")
    u64 = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)
    return (float(u64) / float(2**64)) < float(val_ratio)


def load_split_comp_sets_parquet_only(tier1_root: Path, tier2_root: Path) -> Tuple[Set[int], Set[int]]:
    train_cids: Set[int] = set()
    val_cids: Set[int] = set()

    for vp in sorted(tier1_root.glob("lmdb_val*/meta_index.parquet")):
        val_cids.update(int(x) for x in pq.read_table(vp, columns=["composition_id"])["composition_id"].to_pylist())
    for tp in sorted(tier1_root.glob("lmdb_train*/meta_index.parquet")):
        train_cids.update(int(x) for x in pq.read_table(tp, columns=["composition_id"])["composition_id"].to_pylist())

    if tier2_root.is_dir():
        for vp in sorted(tier2_root.glob("lmdb_val*/meta_index.parquet")):
            val_cids.update(int(x) for x in pq.read_table(vp, columns=["composition_id"])["composition_id"].to_pylist())
        for tp in sorted(tier2_root.glob("lmdb_train*/meta_index.parquet")):
            train_cids.update(int(x) for x in pq.read_table(tp, columns=["composition_id"])["composition_id"].to_pylist())

    overlap = train_cids & val_cids
    if overlap:
        raise RuntimeError(f"CRITICAL: {len(overlap)} composition_ids overlap across Tier-1/Tier-2 train and val!")
    return train_cids, val_cids


def _resolve_spg_symbol_map(unique_symbols: Set[Any]) -> Dict[Any, int]:
    spg_map: Dict[Any, int] = {None: 0, "": 0}
    for sym in unique_symbols:
        if sym in spg_map:
            continue
        if isinstance(sym, (int, np.integer)):
            spg_map[sym] = int(sym)
            continue
        s_str = str(sym).strip()
        if not s_str:
            spg_map[sym] = 0
            continue
        if s_str.isdigit():
            spg_map[sym] = int(s_str)
            continue
        try:
            spg_map[sym] = int(SpaceGroup(s_str).int_number)
        except Exception:
            spg_map[sym] = 0
    return spg_map


def _reset_lmdb_dir(db_dir: Path) -> None:
    db_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("trajectories.lmdb", "trajectories.lmdb-lock", "meta_index.parquet"):
        fp = db_dir / fname
        if fp.exists():
            fp.unlink()


def write_static_lmdb_split(
    db_dir: Path,
    records: List[Tuple[str, str, int, int, int, bytes, bytes, bytes, bytes, str]],
    pool: Any,
    map_size_gb: float,
    txn_batch_size: int = 16384,
) -> Dict[str, int]:
    _reset_lmdb_dir(db_dir)
    n_total = len(records)
    env = lmdb.open(
        str(db_dir / "trajectories.lmdb"),
        map_size=int(float(map_size_gb) * (1024**3)),
        subdir=False,
        meminit=False,
        map_async=True,
    )

    if n_total > 0:
        chunk_sz = 4096
        chunks = [
            [
                (
                    idx,
                    records[idx][0],
                    records[idx][1],
                    records[idx][2],
                    records[idx][3],
                    records[idx][4],
                    records[idx][5],
                    records[idx][6],
                    records[idx][7],
                    records[idx][8],
                )
                for idx in range(i, min(i + chunk_sz, n_total))
            ]
            for i in range(0, n_total, chunk_sz)
        ]
        pending_kv: List[Tuple[bytes, bytes]] = []
        for enc_chunk in pool.map(_encode_lmdb_worker_chunk, chunks):
            pending_kv.extend(enc_chunk)
            if len(pending_kv) >= txn_batch_size:
                with env.begin(write=True) as txn:
                    for k_b, v_b in pending_kv:
                        txn.put(k_b, v_b)
                pending_kv = []
        if pending_kv:
            with env.begin(write=True) as txn:
                for k_b, v_b in pending_kv:
                    txn.put(k_b, v_b)

    with env.begin(write=True) as txn:
        txn.put(b"__len__", str(n_total).encode("ascii"))
    env.sync()
    env.close()

    idxs = np.arange(n_total, dtype=np.int64)
    neg_bids = -(idxs + 1)
    zeros_bool = np.zeros(n_total, dtype=bool)
    sevens = np.full(n_total, 7, dtype=np.int64)

    table = pa.Table.from_pydict(
        {
            "idx": idxs,
            "traj_id": [r[0] for r in records],
            "source_dataset": [r[1] for r in records],
            "climb_mode": sevens,
            "composition_id": np.array([r[2] for r in records], dtype=np.int64),
            "basin_id": neg_bids,
            "anchor_basin_id": neg_bids,
            "is_basin_crossed": zeros_bool,
            "has_ridge_decoy": zeros_bool,
            "spg_end": np.array([r[3] for r in records], dtype=np.int64),
            "num_atoms": np.array([r[4] for r in records], dtype=np.int64),
        }
    )
    pq.write_table(table, db_dir / "meta_index.parquet")
    return {
        "written_records": n_total,
        "unique_compositions": len({r[2] for r in records}),
        "unique_reduced_formulas": len({r[9] for r in records}),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mp15w-db", dest="mp15w_db", type=Path, default=Path(DEFAULT_MP15W_DB))
    p.add_argument("--mptrj-db", dest="mptrj_db", type=Path, default=Path(DEFAULT_MPTRJ_DB))
    p.add_argument("--alex-dir", dest="alex_dir", type=Path, default=Path(DEFAULT_ALEX_MP20_DIR))
    p.add_argument("--prophet-ckpt", dest="prophet_ckpt", type=Path, default=Path(DEFAULT_PROPHET_CKPT))
    p.add_argument("--tier1-root", dest="tier1_root", type=Path, default=Path(DEFAULT_TIER1_ROOT))
    p.add_argument("--tier2-root", dest="tier2_root", type=Path, default=Path(DEFAULT_TIER2_ROOT))
    p.add_argument("--output-root", dest="output_root", type=Path, default=Path(DEFAULT_OUT_ROOT))
    p.add_argument("--min-atoms", dest="min_atoms", type=int, default=2)
    p.add_argument("--max-atoms", dest="max_atoms", type=int, default=56)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--train-map-size-gb", dest="train_map_size_gb", type=float, default=2.5)
    p.add_argument("--val-map-size-gb", dest="val_map_size_gb", type=float, default=0.5)
    p.add_argument("--limit-mp", dest="limit_mp", type=int, default=None)
    p.add_argument("--limit-alex", dest="limit_alex", type=int, default=None)
    p.add_argument("--wbm-summary-csv", dest="wbm_summary_csv", type=Path, default=DEFAULT_WBM_SUMMARY_CSV)
    p.add_argument("--wbm-moyo-1e2-csv", dest="wbm_moyo_1e2_csv", type=Path, default=DEFAULT_WBM_MOYO_1E2_CSV)
    p.add_argument("--wbm-moyo-1e5-csv", dest="wbm_moyo_1e5_csv", type=Path, default=DEFAULT_WBM_MOYO_1E5_CSV)
    p.add_argument("--firewall-cache", dest="firewall_cache", type=Path, default=DEFAULT_FIREWALL_CACHE_V3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    global _GLOBAL_FIREWALL
    for env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_k, "1")
    os.environ.setdefault("ARROW_IO_THREADS", "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.perf_counter()
    args = parse_args(argv)
    fw_mod = _get_fw_mod()
    compute_composition_id = fw_mod.compute_composition_id
    compute_reduced_formula = fw_mod.compute_reduced_formula
    load_mptrj_whitelist = fw_mod.load_mptrj_whitelist

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    lut = load_prophet_lut(args.prophet_ckpt)
    mptrj_wl = load_mptrj_whitelist(args.mptrj_db) if args.mptrj_db.is_file() else set()
    firewall = load_cached_wbm_firewall(
        summary_csv=args.wbm_summary_csv,
        moyo_1e2_csv=args.wbm_moyo_1e2_csv,
        moyo_1e5_csv=args.wbm_moyo_1e5_csv,
        cache_path=args.firewall_cache,
    )
    # Pre-build per-formula prototype lookup index BEFORE spawning workers
    firewall._get_rf_sets("")
    _GLOBAL_FIREWALL = firewall
    wbm_rf_set = firewall.wbm_reduced_formulas

    n_workers = max(1, int(args.workers))
    pool: Any
    try:
        pool = ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(
                str(args.wbm_summary_csv),
                str(args.wbm_moyo_1e2_csv),
                str(args.wbm_moyo_1e5_csv),
                str(args.firewall_cache),
            ),
        )
        _ = list(pool.map(_warmup_worker, range(n_workers)))
        pool_kind = f"{n_workers} worker processes"
    except OSError:
        pool = ThreadPoolExecutor(max_workers=max(4, n_workers))
        pool_kind = "in-process + LZ4 threads (CommitLimit fallback)"

    known_train_cids, known_val_cids = load_split_comp_sets_parquet_only(args.tier1_root, args.tier2_root)
    print(
        f"[{time.perf_counter()-t0:.2f}s] Initialized ({pool_kind}) + loaded v3 WBM firewall "
        f"(formulas={len(wbm_rf_set):,}, protos_1e2={len(firewall.wbm_protos_1e2):,}, "
        f"protos_1e5={len(firewall.wbm_protos_1e5):,}, aflow_prim={len(firewall.wbm_aflow_prim_protos):,}, "
        f"known_val_comps={len(known_val_cids):,})",
        flush=True,
    )

    stoich_cache: Dict[bytes, Tuple[str, int, bool]] = {}

    def _lookup_stoich(z_i16: np.ndarray) -> Tuple[str, int, bool]:
        key = np.sort(z_i16).astype(np.uint8).tobytes()
        hit = stoich_cache.get(key)
        if hit is not None:
            return hit
        rf = compute_reduced_formula(z_i16)
        cid = compute_composition_id(rf)
        in_wbm = rf in wbm_rf_set
        res = (rf, cid, in_wbm)
        stoich_cache[key] = res
        return res

    candidates: List[List[Any]] = []
    seen_ids: Set[str] = set()

    # --- 1. Read MP15w SQLite directly (Subject to FULL Upgraded Gate 2) ---
    mp_scanned = 0
    mp_pre_kept = 0
    if args.mp15w_db.is_file():
        conn = sqlite3.connect(str(args.mp15w_db))
        q = (
            "SELECT id, unique_id, numbers, positions, cell, key_value_pairs, natoms "
            "FROM systems WHERE natoms >= ? AND natoms <= ? ORDER BY id"
        )
        for row_id, _uniq_id, num_blob, pos_blob, cell_blob, kvp_str, natoms in conn.execute(
            q, (int(args.min_atoms), int(args.max_atoms))
        ):
            mp_scanned += 1
            if args.limit_mp is not None and mp_pre_kept >= int(args.limit_mp):
                break
            n = int(natoms)
            z_raw = np.frombuffer(num_blob, dtype=np.int32)
            if len(z_raw) != n or int(z_raw.min()) < 1 or int(z_raw.max()) >= 128:
                continue
            sp_i16 = lut[z_raw]
            if np.any(sp_i16 < 0):
                continue

            cell_f64 = np.frombuffer(cell_blob, dtype=np.float64).reshape(3, 3)
            det = float(np.linalg.det(cell_f64))
            if abs(det) <= 1.0 or not np.all(np.isfinite(cell_f64)):
                continue
            if det < 0.0:
                cell_f64 = -cell_f64

            aid = f"mp15w-{row_id}"
            if kvp_str:
                try:
                    kv = json.loads(kvp_str)
                    raw_mpid = kv.get("mpid") or kv.get("mp_id") or kv.get("material_id")
                    if raw_mpid:
                        aid = str(raw_mpid).strip().removesuffix(".cif")
                except Exception:
                    pass
            if aid in seen_ids:
                continue

            pos_f64 = np.frombuffer(pos_blob, dtype=np.float64).reshape(n, 3)
            try:
                inv_c = np.linalg.inv(cell_f64)
            except np.linalg.LinAlgError:
                continue
            frac_f32 = np.mod(pos_f64 @ inv_c, 1.0).astype(np.float32)
            cell_f32 = cell_f64.astype(np.float32)
            if not (np.all(np.isfinite(frac_f32)) and np.all(np.isfinite(cell_f32))):
                continue

            z_i16 = z_raw.astype(np.int16)
            rf, cid, in_wbm = _lookup_stoich(z_i16)
            is_mptrj_wl = bool(aid in mptrj_wl)
            if (not is_mptrj_wl) and in_wbm:
                continue
            seen_ids.add(aid)
            mp_pre_kept += 1
            candidates.append(
                [
                    aid,
                    "mp15w_full" if is_mptrj_wl else "mp15w_non_mptrj_gate1",
                    rf,
                    cid,
                    0,
                    n,
                    z_i16.tobytes(),
                    sp_i16.tobytes(),
                    frac_f32.tobytes(),
                    cell_f32.tobytes(),
                    in_wbm,
                ]
            )
        conn.close()
    print(
        f"[{time.perf_counter()-t0:.2f}s] MP15w ingested: scanned={mp_scanned:,}, pre_gate2={mp_pre_kept:,}",
        flush=True,
    )

    # --- 2. Stream Alex-MP-20/{train,val,test}.parquet (100% Mandatory Gate 1 Formula Ban) ---
    alex_scanned = 0
    alex_skipped_mp = 0
    salex_gate1_dropped = 0
    alex_kept_clean = 0
    spg_cache: Dict[Any, int] = {None: 0, "": 0}

    for pq_name in ("train.parquet", "val.parquet", "test.parquet"):
        pq_path = args.alex_dir / pq_name
        if not pq_path.is_file():
            continue
        pf = pq.ParquetFile(pq_path)
        avail_cols = set(pf.schema_arrow.names)
        read_cols = ["material_id", "positions", "cell", "atomic_numbers"]
        has_spg = "space_group" in avail_cols
        if has_spg:
            read_cols.append("space_group")

        for batch in pf.iter_batches(batch_size=16384, columns=read_cols):
            if args.limit_alex is not None and alex_kept_clean >= int(args.limit_alex):
                break
            mids = batch.column("material_id").to_pylist()
            nb = len(mids)
            alex_scanned += nb
            spgs_raw = batch.column("space_group").to_pylist() if has_spg else [0] * nb

            unseen_spg = {s for s in spgs_raw if s not in spg_cache}
            if unseen_spg:
                spg_cache.update(_resolve_spg_symbol_map(unseen_spg))

            z_col = batch.column("atomic_numbers")
            z_off = z_col.offsets.to_numpy()
            n_per_row = z_off[1:] - z_off[:-1]
            z_flat = z_col.values.to_numpy(zero_copy_only=False)
            c_flat = batch.column("cell").values.values.to_numpy(zero_copy_only=False).reshape(nb, 3, 3).astype(
                np.float64, copy=False
            )
            p_flat = batch.column("positions").values.values.to_numpy(zero_copy_only=False).reshape(z_off[-1], 3)

            dets = np.linalg.det(c_flat)
            valid_row_mask = (
                (n_per_row >= int(args.min_atoms))
                & (n_per_row <= int(args.max_atoms))
                & (np.abs(dets) > 1.0)
                & np.isfinite(dets)
            )
            valid_indices = np.nonzero(valid_row_mask)[0]
            if len(valid_indices) == 0:
                continue

            c_sel = c_flat[valid_indices].copy()
            neg_det = dets[valid_indices] < 0.0
            if np.any(neg_det):
                c_sel[neg_det] = -c_sel[neg_det]
            inv_c_sel = np.linalg.inv(c_sel)

            for loc_k, row_i in enumerate(valid_indices):
                if args.limit_alex is not None and alex_kept_clean >= int(args.limit_alex):
                    break
                mid = str(mids[row_i])
                if mid.startswith("mp-"):
                    alex_skipped_mp += 1
                    continue
                if mid in seen_ids:
                    continue

                i0, i1 = int(z_off[row_i]), int(z_off[row_i + 1])
                z_row = z_flat[i0:i1]
                if int(z_row.min()) < 1 or int(z_row.max()) >= 128:
                    continue
                sp_i16 = lut[z_row]
                if np.any(sp_i16 < 0):
                    continue

                z_i16 = z_row.astype(np.int16)
                rf, cid, in_wbm = _lookup_stoich(z_i16)
                # STRICT GATE 1: 100% hard exclusion of ANY non-MP entry whose formula is in WBM!
                if in_wbm:
                    salex_gate1_dropped += 1
                    continue

                pos_row = p_flat[i0:i1]
                frac_f32 = np.mod(pos_row @ inv_c_sel[loc_k], 1.0).astype(np.float32)
                cell_f32 = c_sel[loc_k].astype(np.float32)
                if not (np.all(np.isfinite(frac_f32)) and np.all(np.isfinite(cell_f32))):
                    continue

                seen_ids.add(mid)
                alex_kept_clean += 1
                candidates.append(
                    [
                        mid,
                        "salex_full",
                        rf,
                        cid,
                        int(spg_cache.get(spgs_raw[row_i], 0)),
                        i1 - i0,
                        z_i16.tobytes(),
                        sp_i16.tobytes(),
                        frac_f32.tobytes(),
                        cell_f32.tobytes(),
                        False,
                    ]
                )
        print(
            f"[{time.perf_counter()-t0:.2f}s] {pq_name} streamed: alex_scanned={alex_scanned:,}, "
            f"salex_gate1_dropped={salex_gate1_dropped:,}, salex_clean_kept={alex_kept_clean:,} "
            f"(mp_prefixed_skipped={alex_skipped_mp:,})",
            flush=True,
        )

    # --- 3. Full Upgraded Gate-2 Check on ALL WBM-Formula MP15w Candidates (ZERO (rf, N) shortcut!) ---
    need_gate2_items: List[Tuple[int, int, bytes, bytes, bytes]] = [
        (idx_c, int(c[5]), c[6], c[8], c[9])
        for idx_c, c in enumerate(candidates)
        if c[1] == "mp15w_full" and bool(c[10])
    ]
    print(
        f"[{time.perf_counter()-t0:.2f}s] Running FULL upgraded Gate-2 (prim_std_cell + Cheshire + "
        f"initial/final AFLOW) on ALL {len(need_gate2_items):,} WBM-formula MP15w candidates "
        f"across {n_workers} workers...",
        flush=True,
    )

    keep_flags = np.ones(len(candidates), dtype=bool)
    g_sz = 256
    g_chunks = [need_gate2_items[i : i + g_sz] for i in range(0, len(need_gate2_items), g_sz)]

    with pool:
        if g_chunks:
            for chunk_res in pool.map(_gate2_worker_chunk, g_chunks):
                for cand_idx, passed, spg_moyo in chunk_res:
                    if not passed:
                        keep_flags[cand_idx] = False
                    elif candidates[cand_idx][4] == 0 and spg_moyo > 0:
                        candidates[cand_idx][4] = int(spg_moyo)

        train_records: List[Tuple[str, str, int, int, int, bytes, bytes, bytes, bytes, str]] = []
        val_records: List[Tuple[str, str, int, int, int, bytes, bytes, bytes, bytes, str]] = []

        mp_kept = 0
        mp_non_mptrj_gate1_kept = 0
        mp_gate2_dropped = 0
        mp_wbm_formula_kept = 0
        salex_kept = 0
        salex_wbm_formula_kept = 0

        for idx_c, c in enumerate(candidates):
            src_ds = c[1]
            rf_c = str(c[2])
            if not keep_flags[idx_c]:
                mp_gate2_dropped += 1
                continue

            if src_ds == "mp15w_full":
                mp_kept += 1
                if c[10]:
                    mp_wbm_formula_kept += 1
            elif src_ds == "mp15w_non_mptrj_gate1":
                mp_non_mptrj_gate1_kept += 1
                if c[10] or rf_c in wbm_rf_set:
                    salex_wbm_formula_kept += 1
            else:
                salex_kept += 1
                if c[10] or rf_c in wbm_rf_set:
                    salex_wbm_formula_kept += 1

            cid = int(c[3])
            if cid in known_val_cids:
                is_val = True
            elif cid in known_train_cids:
                is_val = False
            else:
                is_val = _deterministic_new_comp_is_val(cid, val_ratio=0.05, seed=int(args.seed))

            rec_tuple = (c[0], src_ds, cid, int(c[4]), int(c[5]), c[6], c[7], c[8], c[9], rf_c)
            if is_val:
                val_records.append(rec_tuple)
            else:
                train_records.append(rec_tuple)

        del candidates
        assert salex_wbm_formula_kept == 0, f"CRITICAL: {salex_wbm_formula_kept} Gate-1 WBM formulas leaked!"
        print(
            f"[{time.perf_counter()-t0:.2f}s] Firewall complete! "
            f"mp_kept={mp_kept + mp_non_mptrj_gate1_kept:,} "
            f"(mptrj_wl={mp_kept:,}, non_mptrj_gate1={mp_non_mptrj_gate1_kept:,}, "
            f"gate2_drop={mp_gate2_dropped:,}, mp_wbm_formula_non_dup_kept={mp_wbm_formula_kept:,}), "
            f"salex_kept={salex_kept:,} (gate1_drop={salex_gate1_dropped:,}, gate1_wbm_formula_kept={salex_wbm_formula_kept}) | "
            f"Writing lmdb_static_train ({len(train_records):,}) & lmdb_static_val ({len(val_records):,})...",
            flush=True,
        )

        tr_stats = write_static_lmdb_split(
            out_root / "lmdb_static_train",
            train_records,
            pool=pool,
            map_size_gb=float(args.train_map_size_gb),
        )
        va_stats = write_static_lmdb_split(
            out_root / "lmdb_static_val",
            val_records,
            pool=pool,
            map_size_gb=float(args.val_map_size_gb),
        )

    tr_cids_final = {r[2] for r in train_records}
    va_cids_final = {r[2] for r in val_records}
    tr_rfs_final = {r[9] for r in train_records}
    va_rfs_final = {r[9] for r in val_records}
    assert len(tr_cids_final & va_cids_final) == 0, "Train/val static composition_id overlap!"
    assert len(tr_rfs_final & va_rfs_final) == 0, "Train/val static reduced_formula overlap!"
    assert len(tr_cids_final & known_val_cids) == 0, "Static train leaked into Tier-1/2 val compositions!"
    assert len(va_cids_final & known_train_cids) == 0, "Static val leaked into Tier-1/2 train compositions!"

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "version": "v2.2.1-redteam-zero-leakage",
        "output_root": str(out_root),
        "gate1_salex_hard_formula_exclusion": True,
        "gate2_prim_std_cell_cheshire_aflow_initial_and_final": True,
        "mp15w": {
            "scanned": int(mp_scanned),
            "pre_gate2_valid": int(mp_pre_kept),
            "wbm_formula_candidates_checked_by_gate2": int(len(need_gate2_items)),
            "gate2_prototype_dropped": int(mp_gate2_dropped),
            "mptrj_whitelist_kept_after_gate2_prototype_dedup_only": int(mp_wbm_formula_kept),
            "mptrj_whitelist_kept": int(mp_kept),
            "non_mptrj_gate1_kept": int(mp_non_mptrj_gate1_kept),
            "kept": int(mp_kept + mp_non_mptrj_gate1_kept),
        },
        "salex_pure": {
            "scanned_parquet_rows": int(alex_scanned),
            "skipped_mp_prefixed": int(alex_skipped_mp),
            "gate1_wbm_formula_dropped": int(salex_gate1_dropped),
            "wbm_formula_kept": int(salex_wbm_formula_kept),
            "kept": int(salex_kept),
        },
        "total_compliant_static_crystals": int(mp_kept + mp_non_mptrj_gate1_kept + salex_kept),
        "lmdb_static_train": {
            "lmdb_dir": str(out_root / "lmdb_static_train"),
            **tr_stats,
        },
        "lmdb_static_val": {
            "lmdb_dir": str(out_root / "lmdb_static_val"),
            **va_stats,
        },
        "zero_salex_wbm_formula_overlap": True,
        "zero_static_train_val_comp_overlap": True,
        "zero_static_train_val_formula_overlap": True,
        "zero_cross_tier1_tier2_split_leakage": True,
        "elapsed_sec": elapsed,
    }
    summary_path = out_root / "full_mpa_static_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
