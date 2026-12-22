#!/usr/bin/env python3
"""Deterministic Exporter for AtomicFlow-F Training Structure Manifest & 65,212 Transmuted Structures.

Exports three verifiable, gzip-compressed public provenance artifacts across all 8 active
AtomicFlow-F (V5.3c) disk training pools, applying the exact runtime exclusion filter of
`scripts/73_train_v53c_cascade.py` and `scripts/data_prep/audit_independent_parent_crystals.py`:

  1. `training_structures_manifest.tsv.gz`
     All 1,072,352 active training records (7 LMDB pools + L1 MPtrj `.pt` frames) with
     canonical reduced formula (recomputed directly from stored `atomic_numbers`),
     deduplicated parent crystal ID/family, pool, source dataset, transmutation flags,
     space group, and L1 near-equilibrium indicator.

  2. `unique_parent_crystals_725317.tsv.gz`
     All 725,317 deduplicated public DFT parent crystals (`mp-*`, `mvc-*`, `mp15w_nompid_*`,
     `agm*`) with pool membership, active record counts, and transmuted-child counts.

  3. `transmuted_structures_65212.jsonl.gz`
     All 65,212 active synthetic element-transmuted structures (`3,875` k=1 in
     `tier2_hard_regime` + `20,322` k=2..5 in `v27_multi_transmute` + `41,015` k=2..5 in
     `v40_p3_multi_transmute_extra40k`) with full initial and relaxed crystal coordinates
     (`atomic_numbers`, `cell_init`, `frac_init`, `cell_relaxed`, `frac_relaxed`) and
     parent seed provenance so third parties can independently verify zero WBM overlap.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import lmdb
import lz4.frame
import msgpack
import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prophet_flow.data.leakage_firewall import compute_reduced_formula

RE_AGM = re.compile(r"(agm\d+)")
RE_MP = re.compile(r"((?:mp|mvc)-\d+)")
RE_ROW = re.compile(r"(?:^|_)(?:row|mp15w)-(\d+)")

TRANSMUTE_SOURCES = frozenset({"multi_transmute_v27", "salex_clean_transmuted", "mptrj_transmuted"})

LMDB_POOLS: list[tuple[str, str, str]] = [
    ("tier2_train_combined", "A_distilled_traj", "tier2_hard_regime/lmdb_train_combined"),
    ("exp_dft_tail_spliced", "A_distilled_traj", "exp_dft_tail_splicing/lmdb_train_spliced"),
    ("omat24_train_spliced", "A_distilled_traj", "omat24_spliced/lmdb_train_omat24_spliced"),
    ("v27_multi_transmute", "A_distilled_traj_synthetic", "v27_multi_transmute/lmdb_train_multi_transmute"),
    ("v40_p3_multi_transmute", "A_distilled_traj_synthetic", "v40_p3_multi_transmute_extra40k/lmdb_train_multi_transmute"),
    ("full_mpa_static_train", "B_static_dft_anchor", "full_mpa_static_base/lmdb_static_train"),
    ("salex_val_static_train", "B_static_dft_anchor", "omat24_spliced/lmdb_static_salex_train"),
]


def _f32_list(arr: np.ndarray) -> list[Any]:
    """Lossless compact JSON representation of float32 coordinates/cells (IEEE-754 9 significant digits)."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite float32 coordinate/cell encountered during export")
    if a.ndim == 1:
        return [float(f"{float(v):.9g}") for v in a]
    return [_f32_list(sub) for sub in a]


def _open_deterministic_gzip_text(path: pathlib.Path, compresslevel: int = 6) -> tuple[Any, gzip.GzipFile, io.TextIOWrapper]:
    """Open a gzip text writer with fixed `mtime=0` and empty filename header for reproducible SHA-256."""
    raw_fh = path.open("wb")
    gz_fh = gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=compresslevel, mtime=0)
    txt_fh = io.TextIOWrapper(gz_fh, encoding="utf-8", newline="\n")
    return raw_fh, gz_fh, txt_fh


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest(), int(path.stat().st_size)


def extract_mp_tokens(raw: Any) -> set[str]:
    s = str(raw or "").strip()
    if not s:
        return set()
    toks = set(RE_MP.findall(s))
    toks.add(s)
    return toks


def load_exclude_ids(
    data_store: pathlib.Path,
    phonon_json: pathlib.Path | None,
    phonon_ref_gz: pathlib.Path | None,
    strict_v53c_assertions: bool = True,
) -> tuple[set[str], set[str], set[str]]:
    """Exact match to `73_train_v53c_cascade.py` / `audit_independent_parent_crystals.py`."""
    calib_dir = data_store / "v50_autonomous_calib"
    val_excl: set[str] = set()

    side_p = calib_dir / "val_2000_pes_phonon_ref.pt"
    if side_p.is_file():
        vs = torch.load(side_p, map_location="cpu", weights_only=False)
        for fr in vs.get("val_true_dft_equilibria", []):
            for k in ("mp_id", "material_id", "traj_id"):
                val_excl |= extract_mp_tokens(fr.get(k, ""))
        del vs
    elif strict_v53c_assertions:
        raise FileNotFoundError(f"Missing required calibration file: {side_p}")

    vp_p = data_store / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    if vp_p.is_file():
        vp_raw = torch.load(vp_p, map_location="cpu", weights_only=False)
        vp_list = list(vp_raw if isinstance(vp_raw, list) else vp_raw.get("pairs", vp_raw))
        for it in vp_list:
            for k in ("traj_id", "mp_id", "material_id"):
                val_excl |= extract_mp_tokens(it.get(k, ""))
        del vp_raw
    elif strict_v53c_assertions:
        raise FileNotFoundError(f"Missing required validation pairs file: {vp_p}")

    ph_excl: set[str] = set()
    if phonon_json is not None and phonon_json.is_file():
        doc = json.loads(phonon_json.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("per_material"), list):
            for item in doc["per_material"]:
                for tok in extract_mp_tokens(item.get("material_id", "")):
                    if RE_MP.fullmatch(tok):
                        ph_excl.add(tok)
    if len(ph_excl) < 103 and phonon_ref_gz is not None and phonon_ref_gz.is_file():
        with gzip.open(phonon_ref_gz, "rt", encoding="utf-8") as gfh:
            fdoc = json.load(gfh)
        if isinstance(fdoc, dict):
            for k_raw, v_raw in fdoc.items():
                for tok in extract_mp_tokens(k_raw):
                    if RE_MP.fullmatch(tok):
                        ph_excl.add(tok)
                if isinstance(v_raw, dict):
                    for k_id in ("material_id", "mp_id"):
                        for tok in extract_mp_tokens(v_raw.get(k_id, "")):
                            if RE_MP.fullmatch(tok):
                                ph_excl.add(tok)
        elif isinstance(fdoc, list):
            for item in fdoc:
                if isinstance(item, dict):
                    for k_id in ("material_id", "mp_id"):
                        for tok in extract_mp_tokens(item.get(k_id, "")):
                            if RE_MP.fullmatch(tok):
                                ph_excl.add(tok)

    if strict_v53c_assertions and len(ph_excl) != 103:
        raise RuntimeError(f"Expected 103 PhononDB-103 MP IDs, got {len(ph_excl)}")
    return val_excl, ph_excl, (val_excl | ph_excl)


def load_mp15w_mapping(mp15w_db: pathlib.Path | None, strict: bool = False) -> dict[int, str]:
    if mp15w_db is None or not mp15w_db.is_file():
        if strict:
            raise FileNotFoundError(f"Missing required mp15w SQLite database: {mp15w_db}")
        return {}
    conn = sqlite3.connect(str(mp15w_db))
    try:
        rows = conn.execute("SELECT id, value FROM text_key_values WHERE key='mpid'").fetchall()
    finally:
        conn.close()
    mp_map: dict[int, str] = {}
    for rid, val in rows:
        if val and str(val).strip():
            norm = str(val).strip().removesuffix(".cif")
            if norm:
                mp_map[int(rid)] = norm
    return mp_map


def resolve_parent(raw_tid: str, mp15w_map: dict[int, str]) -> tuple[str, str, str]:
    """Return `(family, subkind, canonical_parent_id)` matching `audit_independent_parent_crystals.py`."""
    s = str(raw_tid).strip()
    if s.startswith("r3m_"):
        s = re.sub(r"_k\d+_[A-Za-z0-9]+_r\d+$", "", s[4:])
    if s.startswith("omat24<") and ">" in s:
        inner = s[7 : s.index(">")]
        m_agm = RE_AGM.search(inner)
        if m_agm:
            return ("Alexandria", "agm_id", m_agm.group(1))
        m_mp = RE_MP.search(inner)
        if m_mp:
            sub = "mvc_id" if m_mp.group(1).startswith("mvc-") else "mp_id"
            return ("MP", sub, m_mp.group(1))
        raise RuntimeError(f"Unparsed omat24 inner ID: {raw_tid!r}")
    m_agm = RE_AGM.search(s)
    if m_agm:
        return ("Alexandria", "agm_id", m_agm.group(1))
    m_row = RE_ROW.search(s)
    if m_row:
        rid = int(m_row.group(1))
        if rid in mp15w_map:
            mapped = mp15w_map[rid]
            sub = "mvc_id" if mapped.startswith("mvc-") else "mp_id"
            return ("MP", sub, mapped)
        return ("MP", "mp15w_unlabeled_row", f"mp15w_nompid_{rid}")
    m_mp = RE_MP.search(s)
    if m_mp:
        sub = "mvc_id" if m_mp.group(1).startswith("mvc-") else "mp_id"
        return ("MP", sub, m_mp.group(1))
    raise RuntimeError(f"Unparsed traj_id: {raw_tid!r}")


def _unpack_atomic_numbers(rec: dict[str, Any], num_atoms: int) -> np.ndarray:
    raw = rec["atomic_numbers"]
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) == 2 * num_atoms:
            return np.frombuffer(raw, dtype=np.int16)
        if len(raw) == 4 * num_atoms:
            return np.frombuffer(raw, dtype=np.int32)
        if len(raw) == 8 * num_atoms:
            return np.frombuffer(raw, dtype=np.int64)
        if len(raw) == num_atoms:
            return np.frombuffer(raw, dtype=np.uint8).astype(np.int16)
        raise ValueError(f"Unexpected atomic_numbers byte len {len(raw)} for num_atoms={num_atoms}")
    return np.asarray(raw, dtype=np.int32)


def export_all(
    data_store: pathlib.Path,
    mp15w_db: pathlib.Path | None,
    phonon_json: pathlib.Path | None,
    phonon_ref_gz: pathlib.Path | None,
    out_dir: pathlib.Path,
    strict_v53c_assertions: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    mp15w_map = load_mp15w_mapping(mp15w_db, strict=strict_v53c_assertions)
    val_excl, ph_excl, excl_all = load_exclude_ids(
        data_store,
        phonon_json,
        phonon_ref_gz,
        strict_v53c_assertions=strict_v53c_assertions,
    )

    manifest_path = out_dir / "training_structures_manifest.tsv.gz"
    parents_path = out_dir / "unique_parent_crystals_725317.tsv.gz"
    transmuted_path = out_dir / "transmuted_structures_65212.jsonl.gz"
    summary_path = out_dir / "manifest_export_summary.json"

    per_pool_summary: list[dict[str, Any]] = []
    k_transmute_counts: Counter[int] = Counter()
    transmute_parent_family_counts: Counter[str] = Counter()
    transmute_parent_source_counts: Counter[str] = Counter()
    transmute_pool_counts: Counter[str] = Counter()
    all_trans_parents: set[tuple[str, str]] = set()

    # Track unique parents across all 8 active pools
    parent_info: dict[tuple[str, str, str], dict[str, Any]] = {}

    total_lmdb_raw = 0
    total_lmdb_excl = 0
    total_lmdb_active = 0
    total_transmuted_active = 0

    header_cols = [
        "pool",
        "record_id",
        "parent_family",
        "parent_subkind",
        "parent_id",
        "source_dataset",
        "reduced_formula",
        "num_atoms",
        "is_transmuted",
        "climb_mode",
        "k_transmute",
        "spg_end",
        "is_static",
        "is_dft_spliced",
        "is_l1_neareq",
    ]

    mf_raw, mf_gz, mf_fh = _open_deterministic_gzip_text(manifest_path, compresslevel=6)
    tr_raw, tr_gz, tr_fh = _open_deterministic_gzip_text(transmuted_path, compresslevel=6)
    try:
        mf_fh.write("\t".join(header_cols) + "\n")

        for pool_key, category, rel in LMDB_POOLS:
            pool_dir = data_store / rel
            pq_path = pool_dir / "meta_index.parquet"
            lmdb_path = pool_dir / "trajectories.lmdb"
            if not pq_path.is_file() or not lmdb_path.is_file():
                if strict_v53c_assertions:
                    raise FileNotFoundError(f"Missing parquet or LMDB in {pool_dir}")
                continue

            schema_cols = set(pq.ParquetFile(pq_path).schema.names)
            id_cols = [c for c in ("traj_id", "mp_id", "material_id") if c in schema_cols]
            read_cols = list(
                dict.fromkeys(
                    id_cols + ["idx", "traj_id", "source_dataset", "climb_mode", "spg_end", "num_atoms"]
                )
            )
            tbl = pq.read_table(pq_path, columns=read_cols)
            idxs = tbl["idx"].to_pylist()
            tids = tbl["traj_id"].to_pylist()
            id_col_lists = [tbl[c].to_pylist() for c in id_cols]
            srcs = tbl["source_dataset"].to_pylist()
            cmodes = tbl["climb_mode"].to_pylist()
            spgs = tbl["spg_end"].to_pylist()
            natoms_col = tbl["num_atoms"].to_pylist()

            n_raw = len(tids)
            total_lmdb_raw += n_raw
            n_excl = 0
            n_kept = 0
            n_trans = 0
            is_static_pool = category.startswith("B_")
            pool_parents: set[tuple[str, str]] = set()
            pool_trans_parents: set[tuple[str, str]] = set()

            env = lmdb.open(str(lmdb_path), subdir=False, readonly=True, lock=False, readahead=False)
            try:
                with env.begin(write=False) as txn:
                    for row_i in range(n_raw):
                        tid = str(tids[row_i])
                        src = str(srcs[row_i])
                        cmode = int(cmodes[row_i])
                        spg = int(spgs[row_i])
                        n_at = int(natoms_col[row_i])
                        idx_val = int(idxs[row_i])

                        fam, subk, pid = resolve_parent(tid, mp15w_map)

                        hit_excl = False
                        for cl in id_col_lists:
                            val = cl[row_i]
                            if val is not None:
                                s_val = str(val).strip()
                                if s_val in excl_all or any(m in excl_all for m in RE_MP.findall(s_val)):
                                    hit_excl = True
                                    break
                        if hit_excl:
                            n_excl += 1
                            total_lmdb_excl += 1
                            continue

                        raw_val = txn.get(f"{idx_val:09d}".encode("ascii"))
                        if raw_val is None:
                            raise KeyError(f"Missing LMDB key {idx_val:09d} in {pool_key}")
                        rec = msgpack.unpackb(lz4.frame.decompress(raw_val), raw=False)

                        rec_natoms = int(rec["num_atoms"])
                        if rec_natoms != n_at:
                            raise ValueError(
                                f"num_atoms mismatch in {pool_key} idx={idx_val}: parquet={n_at} vs lmdb={rec_natoms}"
                            )
                        z_arr = _unpack_atomic_numbers(rec, rec_natoms)
                        rf = compute_reduced_formula(z_arr)

                        is_trans_by_src = src in TRANSMUTE_SOURCES
                        is_trans_by_cmode = cmode == 5
                        if is_trans_by_src != is_trans_by_cmode:
                            raise AssertionError(
                                f"Transmutation flag mismatch in {pool_key} tid={tid}: src={src}, climb_mode={cmode}"
                            )
                        is_trans = is_trans_by_src
                        k_trans = int(rec.get("k_transmute", 1)) if is_trans else 0
                        is_static = bool(rec.get("is_static_equilibrium", is_static_pool))
                        is_dft_spliced = bool(rec.get("is_dft_spliced", False))

                        mf_fh.write(
                            f"{pool_key}\t{tid}\t{fam}\t{subk}\t{pid}\t{src}\t{rf}\t{rec_natoms}\t"
                            f"{int(is_trans)}\t{cmode}\t{k_trans}\t{spg}\t{int(is_static)}\t"
                            f"{int(is_dft_spliced)}\t0\n"
                        )

                        n_kept += 1
                        total_lmdb_active += 1
                        pool_parents.add((fam, pid))

                        pkey3 = (fam, subk, pid)
                        p_entry = parent_info.get(pkey3)
                        if p_entry is None:
                            p_entry = {
                                "pools": set(),
                                "n_active": 0,
                                "n_real": 0,
                                "n_transmuted": 0,
                                "real_formulas": set(),
                            }
                            parent_info[pkey3] = p_entry
                        p_entry["pools"].add(pool_key)
                        p_entry["n_active"] += 1
                        if is_trans:
                            p_entry["n_transmuted"] += 1
                        else:
                            p_entry["n_real"] += 1
                            p_entry["real_formulas"].add(rf)

                        if is_trans:
                            n_trans += 1
                            total_transmuted_active += 1
                            pool_trans_parents.add((fam, pid))
                            all_trans_parents.add((fam, pid))
                            k_transmute_counts[k_trans] += 1
                            transmute_parent_family_counts[fam] += 1
                            p_src = str(rec.get("parent_source", f"tier2:{src}"))
                            transmute_parent_source_counts[p_src] += 1
                            transmute_pool_counts[pool_key] += 1

                            cells = np.frombuffer(rec["cells"], dtype=np.float32).reshape(-1, 3, 3)
                            fracs = np.frombuffer(rec["frac_coords"], dtype=np.float32).reshape(-1, rec_natoms, 3)
                            if cells.shape[0] < 2 or fracs.shape[0] != cells.shape[0]:
                                raise ValueError(
                                    f"Malformed trajectory shapes in {pool_key} idx={idx_val}: "
                                    f"cells={cells.shape}, fracs={fracs.shape}"
                                )
                            tr_obj = {
                                "pool": pool_key,
                                "record_id": tid,
                                "source_dataset": src,
                                "parent_family": fam,
                                "parent_subkind": subk,
                                "parent_id": pid,
                                "parent_anchor_id": str(rec.get("parent_anchor_id", "")),
                                "parent_source": p_src,
                                "reduced_formula": rf,
                                "num_atoms": rec_natoms,
                                "climb_mode": cmode,
                                "k_transmute": k_trans,
                                "spg_end": spg,
                                "atomic_numbers": [int(z) for z in z_arr.tolist()],
                                "cell_init": _f32_list(cells[0]),
                                "frac_init": _f32_list(fracs[0]),
                                "cell_relaxed": _f32_list(cells[-1]),
                                "frac_relaxed": _f32_list(fracs[-1]),
                            }
                            tr_fh.write(json.dumps(tr_obj, separators=(",", ":"), allow_nan=False) + "\n")
            finally:
                env.close()

            per_pool_summary.append(
                {
                    "pool_key": pool_key,
                    "category": category,
                    "relative_path": rel,
                    "raw_rows": n_raw,
                    "excluded_rows": n_excl,
                    "active_rows": n_kept,
                    "active_transmuted_rows": n_trans,
                    "unique_parents_active": len(pool_parents),
                    "unique_transmute_seed_parents": len(pool_trans_parents),
                }
            )
            print(
                f"[{time.perf_counter() - t0:6.1f}s] Exported {pool_key}: "
                f"active={n_kept:,} (excl={n_excl:,}, transmuted={n_trans:,}, parents={len(pool_parents):,})",
                flush=True,
            )

        # Pool 8: L1 PES v50_mptrj_dft_frames.pt
        mptrj_pt_path = data_store / "v50_autonomous_calib" / "v50_mptrj_dft_frames.pt"
        n_mp_raw = 0
        n_mp_excl_ph = 0
        n_mp_excl_val = 0
        n_mp_active = 0
        n_mp_neareq = 0
        mp_parents: set[tuple[str, str]] = set()
        if mptrj_pt_path.is_file():
            mp_frames = torch.load(mptrj_pt_path, map_location="cpu", weights_only=False)
            n_mp_raw = len(mp_frames)

            for frame_i, fr in enumerate(mp_frames):
                mid = str(fr.get("mp_id", fr.get("material_id", fr.get("traj_id", "")))).strip()
                toks_mid = extract_mp_tokens(mid)
                fam, subk, pid = resolve_parent(mid, mp15w_map)
                if toks_mid & ph_excl:
                    n_mp_excl_ph += 1
                    continue
                if toks_mid & excl_all:
                    n_mp_excl_val += 1
                    continue

                z_arr = np.asarray(fr["atomic_numbers"], dtype=np.int32)
                rec_natoms = int(len(z_arr))
                rf = compute_reduced_formula(z_arr)
                is_neareq = bool(
                    1 <= len(fr["species"]) <= 120
                    and float(fr.get("fmax_vasp", 0.0)) <= 0.40
                    and float(fr.get("stress_kbar_norm", 0.0)) <= 35.0
                )
                if is_neareq:
                    n_mp_neareq += 1
                spg = int(fr.get("spg", fr.get("spg_num", 0)))
                rec_id = f"{mid}#frame{frame_i:06d}"

                mf_fh.write(
                    f"v50_mptrj_dft_frames_l1\t{rec_id}\t{fam}\t{subk}\t{pid}\tv50_mptrj_clean_frames\t"
                    f"{rf}\t{rec_natoms}\t0\t-1\t0\t{spg}\t0\t0\t{int(is_neareq)}\n"
                )

                n_mp_active += 1
                mp_parents.add((fam, pid))
                pkey3 = (fam, subk, pid)
                p_entry = parent_info.get(pkey3)
                if p_entry is None:
                    p_entry = {
                        "pools": set(),
                        "n_active": 0,
                        "n_real": 0,
                        "n_transmuted": 0,
                        "real_formulas": set(),
                    }
                    parent_info[pkey3] = p_entry
                p_entry["pools"].add("v50_mptrj_dft_frames_l1")
                p_entry["n_active"] += 1
                p_entry["n_real"] += 1
                p_entry["real_formulas"].add(rf)

            per_pool_summary.append(
                {
                    "pool_key": "v50_mptrj_dft_frames_l1",
                    "category": "B_static_dft_anchor_l1_pes",
                    "relative_path": "v50_autonomous_calib/v50_mptrj_dft_frames.pt",
                    "raw_rows": n_mp_raw,
                    "excluded_rows": n_mp_excl_ph + n_mp_excl_val,
                    "excluded_phonondb103_frames": n_mp_excl_ph,
                    "excluded_val2000_frames": n_mp_excl_val,
                    "active_rows": n_mp_active,
                    "active_l1_neareq_rows": n_mp_neareq,
                    "active_transmuted_rows": 0,
                    "unique_parents_active": len(mp_parents),
                }
            )
            print(
                f"[{time.perf_counter() - t0:6.1f}s] Exported v50_mptrj_dft_frames_l1: "
                f"active={n_mp_active:,} (excl_ph={n_mp_excl_ph}, neareq={n_mp_neareq:,}, parents={len(mp_parents):,})",
                flush=True,
            )
        elif strict_v53c_assertions:
            raise FileNotFoundError(f"Missing required MPtrj L1 calibration pool: {mptrj_pt_path}")
    finally:
        mf_fh.close()
        mf_gz.close()
        mf_raw.close()
        tr_fh.close()
        tr_gz.close()
        tr_raw.close()

    # Write deduplicated parent crystal table with deterministic mtime=0 gzip header
    pf_raw, pf_gz, pf_fh = _open_deterministic_gzip_text(parents_path, compresslevel=6)
    try:
        pf_fh.write(
            "parent_family\tparent_subkind\tparent_id\tn_active_records\tn_real_records\t"
            "n_transmuted_children\tpools\treal_reduced_formulas\n"
        )
        for fam, subk, pid in sorted(parent_info.keys()):
            info = parent_info[(fam, subk, pid)]
            pools_str = ",".join(sorted(info["pools"]))
            rf_str = ",".join(sorted(info["real_formulas"]))
            pf_fh.write(
                f"{fam}\t{subk}\t{pid}\t{info['n_active']}\t{info['n_real']}\t"
                f"{info['n_transmuted']}\t{pools_str}\t{rf_str}\n"
            )
    finally:
        pf_fh.close()
        pf_gz.close()
        pf_raw.close()

    total_active = total_lmdb_active + n_mp_active
    unique_parent_pairs = {(fam, pid) for fam, _, pid in parent_info.keys()}
    n_unique_parents = len(unique_parent_pairs)
    by_family = {
        "MP": sum(1 for fam, _ in unique_parent_pairs if fam == "MP"),
        "Alexandria": sum(1 for fam, _ in unique_parent_pairs if fam == "Alexandria"),
    }
    by_subkind = Counter(subk for _, subk, _ in parent_info.keys())

    if strict_v53c_assertions:
        assert len(excl_all) == 3394, f"Expected 3,394 forbidden tokens, got {len(excl_all)}"
        assert total_lmdb_excl == 65, f"Expected 65 excluded LMDB rows, got {total_lmdb_excl}"
        assert total_lmdb_active == 912402, f"Expected 912,402 active LMDB rows, got {total_lmdb_active}"
        assert n_mp_excl_ph == 50, f"Expected 50 excluded PhononDB-103 MPtrj frames, got {n_mp_excl_ph}"
        assert n_mp_neareq == 102449, f"Expected 102,449 L1 near-eq frames, got {n_mp_neareq}"
        assert total_active == 1072352, f"Expected 1,072,352 total active rows, got {total_active}"
        assert n_unique_parents == 725317, f"Expected 725,317 unique parents, got {n_unique_parents}"
        assert total_transmuted_active == 65212, f"Expected 65,212 transmuted rows, got {total_transmuted_active}"
        assert len(parent_info) == n_unique_parents, "Subkind collision on (family, pid)"

    mf_sha, mf_bytes = sha256_file(manifest_path)
    pf_sha, pf_bytes = sha256_file(parents_path)
    tr_sha, tr_bytes = sha256_file(transmuted_path)

    summary = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "exporter_script": "scripts/data_prep/export_training_manifest.py",
        "runtime_exclusion_tokens": len(excl_all),
        "totals": {
            "total_raw_records_8_pools": total_lmdb_raw + n_mp_raw,
            "total_excluded_records": total_lmdb_excl + n_mp_excl_ph + n_mp_excl_val,
            "total_active_records_8_pools": total_active,
            "total_active_lmdb_records": total_lmdb_active,
            "total_active_mptrj_records": n_mp_active,
            "total_active_mptrj_l1_neareq_records": n_mp_neareq,
            "total_active_transmuted_records": total_transmuted_active,
            "unique_parent_crystals": n_unique_parents,
            "unique_parents_by_family": by_family,
            "unique_parents_by_subkind": dict(sorted(by_subkind.items())),
        },
        "transmuted_breakdown": {
            "total_active_transmuted_records": total_transmuted_active,
            "unique_transmute_seed_parents_union": len(all_trans_parents),
            "by_pool": dict(sorted(transmute_pool_counts.items())),
            "by_k_transmute": {str(k): int(v) for k, v in sorted(k_transmute_counts.items())},
            "by_parent_family": dict(sorted(transmute_parent_family_counts.items())),
            "by_parent_source": dict(sorted(transmute_parent_source_counts.items())),
        },
        "per_pool_summary": per_pool_summary,
        "exported_artifacts": {
            manifest_path.name: {"size_bytes": mf_bytes, "sha256": mf_sha},
            parents_path.name: {"size_bytes": pf_bytes, "sha256": pf_sha},
            transmuted_path.name: {"size_bytes": tr_bytes, "sha256": tr_sha},
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[DONE in {summary['elapsed_sec']}s] Exported {total_active:,} active records, "
        f"{n_unique_parents:,} unique parents, {total_transmuted_active:,} transmuted structures -> {out_dir}",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export AtomicFlow-F training structure manifest and transmuted structures.")
    ap.add_argument("--data-store", type=pathlib.Path, default=pathlib.Path("data_store"))
    ap.add_argument("--mp15w-db", type=pathlib.Path, default=pathlib.Path("data/mp15w.db"))
    ap.add_argument(
        "--phonon-json",
        type=pathlib.Path,
        default=None,
        help="Optional per-material PhononDB-103 JSON containing `per_material` list (fallback: --phonon-ref-gz).",
    )
    ap.add_argument(
        "--phonon-ref-gz",
        type=pathlib.Path,
        default=pathlib.Path("data/phonons/2024-11-09-kappas-phononDB-PBE-noNAC.json.gz"),
    )
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--no-strict-v53c-assertions", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    export_all(
        data_store=args.data_store,
        mp15w_db=args.mp15w_db,
        phonon_json=args.phonon_json,
        phonon_ref_gz=args.phonon_ref_gz,
        out_dir=args.out_dir,
        strict_v53c_assertions=not args.no_strict_v53c_assertions,
    )


if __name__ == "__main__":
    main()
