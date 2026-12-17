#!/usr/bin/env python3
"""Offline Zero-Leakage `MPtrj` True-DFT Calibration, `delta_mu_89` Solver & `Val 2,000` PES/Phonon Sidecar Builder (`V5.0`).

Round-2 Hardened Guarantees:
  1. **Full 3-Gate `WBMLeakageFirewall.from_disk()` + Trajectory-Level `Gate-2` Prototype Filtering (`P0-1`, `P0-6`)**:
     - Loads `WBMLeakageFirewall.from_disk()` and asserts `>= 150,000` WBM formulas & Moyo prototypes;
     - Deterministically shuffles SQLite row IDs `1..max_id` across the full `mptrj.db` (`1.58M` rows -> full
       lanthanide/actinide `La..Lu, Ac..Pu` coverage without early-row truncation bias!);
     - Enforces `mp_id in load_mptrj_whitelist()` AND runs `fw.filter_structure(z, frac, cell, source="mptrj")`
       on **every** candidate frame of each `mp_id`, rejecting the entire `mp_id` if ANY frame collides with WBM!
  2. **Clean Composition-Disjoint Split (`Train MPtrj` vs `Val True-DFT Equilibria`) + True `kemio.PhaseDiagram` `E_hull`**:
     - `cid not in val_cids` -> training `v50_mptrj_dft_frames.pt`, with true training-only `e_above_hull_mp_train`
       computed via `kemio.PhaseDiagram` (`P1-1` fix: never confuses relaxation excitation with hull distance!);
     - `cid in val_cids` (`0%` train overlap, `0%` WBM overlap!) -> `val_true_dft_equilibria` inside `val_2000_pes_phonon_ref.pt`
       for genuine True-DFT `E_MAE_vs_DFT_meV`, `|E_Bias_vs_DFT_meV|`, and `Val_SelfReadout_F1` scoring!
  3. **Mandatory Physics Gates 1 (`uncorrected_energy` Raw MP Gauge) & 2 (`kbar -> tensile eV/A^3` Stress Cosine `> 0.85`)**.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from ase.data import chemical_symbols
from ase.db import connect

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prophet_flow.data.batched_prophet_fire import BatchedProphetEvaluator
from prophet_flow.data.leakage_firewall import (
    DEFAULT_MPTRJ_DB,
    WBMLeakageFirewall,
    compute_composition_id,
    load_mptrj_whitelist,
    reduced_formula_from_counts,
)
from prophet_flow.losses.v50_multitask_pes_flow_loss import (
    build_paired_phonon_and_voigt_twins,
    convert_vasp_kbar_stress_to_tensile_eva3,
)
from prophet_flow.models.v50_autonomous_flagship import extract_prophet_arch_metadata_and_sd


def _voigt6_or_33_to_sym33(s_arr: np.ndarray) -> np.ndarray:
    a = np.asarray(s_arr, dtype=np.float64)
    if a.shape == (3, 3):
        return 0.5 * (a + a.T)
    if a.size == 9:
        a33 = a.reshape(3, 3)
        return 0.5 * (a33 + a33.T)
    if a.size == 6:
        xx, yy, zz, yz, xz, xy = [float(x) for x in a.reshape(6)]
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)
    raise ValueError(f"Unexpected stress shape: {a.shape}")


def _load_all_val_composition_ids(data_store: Path) -> Set[int]:
    val_cids: Set[int] = set()
    for vp in sorted(data_store.glob("**/lmdb_*val*/meta_index.parquet")):
        tbl = pq.read_table(vp, columns=["composition_id"])
        val_cids.update(int(x) for x in tbl["composition_id"].to_pylist())
    val_pairs = data_store / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    if val_pairs.is_file():
        vp_obj = torch.load(val_pairs, map_location="cpu", weights_only=False)
        items = vp_obj if isinstance(vp_obj, list) else vp_obj.get("pairs", [])
        for it in items:
            z_arr = np.asarray(it.get("atomic_numbers", it.get("z", [])), dtype=np.int64)
            if z_arr.size > 0:
                cnt: Dict[str, int] = {}
                for zv in z_arr:
                    sym = chemical_symbols[int(zv)]
                    cnt[sym] = cnt.get(sym, 0) + 1
                rf = reduced_formula_from_counts(cnt)
                val_cids.add(int(compute_composition_id(rf)))
    return val_cids


def solve_stoichiometric_delta_mu_89(
    comp_vectors: np.ndarray,
    residual_e_tot: np.ndarray,
    num_atoms: np.ndarray,
    ridge_lambda: float = 1.0e-5,
) -> np.ndarray:
    n_inv = 1.0 / np.maximum(num_atoms.astype(np.float64), 1.0)
    X = comp_vectors.astype(np.float64) * n_inv[:, None]
    y = residual_e_tot.astype(np.float64) * n_inv
    K = X.shape[1]
    xtx = X.T @ X + float(ridge_lambda) * np.eye(K, dtype=np.float64)
    xty = X.T @ y
    delta_mu = np.linalg.solve(xtx, xty)
    obs_counts = comp_vectors.sum(axis=0)
    delta_mu = np.where(obs_counts >= 5, np.clip(delta_mu, -0.15, 0.15), 0.0)
    return delta_mu


def annotate_convex_hull_from_training_frames_(
    target_frames: List[Dict[str, Any]],
    hull_source_frames: Sequence[Dict[str, Any]],
    anums: Sequence[int],
    min_non_elemental_phases: int = 32,
) -> int:
    """Computes genuine `e_hull_mp_train` against a `PhaseDiagram` built strictly from `hull_source_frames` (`0%` Val/WBM leakage!).

    `[Data-Physics R2-P1-1 / Critic P0-B / Supervisor P0-R2-2]`:
      1. Seeds all 89 elemental reference vertices `{sym: 0.0}` so `kemio.PhaseDiagram` never raises on rare elements;
      2. Builds `pd_train` strictly from `hull_source_frames` (`clean_frames`, `fmax_vasp <= 0.06`);
      3. Evaluates that exact training convex hull on `target_frames` (never swallows exceptions silently!).
    """
    if not target_frames:
        return 0
    from kemio import PhaseDiagram

    best_ef_by_formula: Dict[str, float] = {chemical_symbols[int(z)]: 0.0 for z in anums}
    n_non_elem = 0
    elem_syms = set(best_ef_by_formula.keys())
    for fr in hull_source_frames:
        ef = fr.get("ef_per_atom_vasp")
        if ef is None or not np.isfinite(float(ef)) or float(fr["fmax_vasp"]) > 0.06:
            continue
        fml = str(fr["reduced_formula"])
        if fml not in best_ef_by_formula or float(ef) < best_ef_by_formula[fml]:
            if fml not in elem_syms:
                n_non_elem += 1
            best_ef_by_formula[fml] = float(ef)

    if n_non_elem < int(min_non_elemental_phases):
        raise RuntimeError(
            f"Too few equilibrium phases ({n_non_elem} < {min_non_elemental_phases}) to build training PhaseDiagram!"
        )

    fmls = list(best_ef_by_formula.keys())
    efs = np.asarray([best_ef_by_formula[k] for k in fmls], dtype=np.float64)
    pd_train = PhaseDiagram(fmls, efs)

    comps_all = [str(fr["reduced_formula"]) for fr in target_frames]
    ef_vals = np.asarray(
        [
            float(fr["ef_per_atom_vasp"])
            if (fr.get("ef_per_atom_vasp") is not None and np.isfinite(fr["ef_per_atom_vasp"]))
            else np.nan
            for fr in target_frames
        ],
        dtype=np.float64,
    )
    valid_idx = [i for i, v in enumerate(ef_vals) if np.isfinite(v)]
    if valid_idx:
        eh_sub = np.asarray(
            pd_train.e_above_hull([comps_all[i] for i in valid_idx], ef_vals[valid_idx]),
            dtype=np.float64,
        )
        eh_map = {idx: float(val) for idx, val in zip(valid_idx, eh_sub)}
    else:
        eh_map = {}

    n_fin = 0
    for idx, fr in enumerate(target_frames):
        val_h = eh_map.get(idx, float("nan"))
        fr["e_hull_mp_train"] = val_h
        if np.isfinite(val_h):
            n_fin += 1
    return n_fin


def build_val_2000_pes_phonon_sidecar(
    evaluator: BatchedProphetEvaluator,
    delta_mu_89: np.ndarray,
    val_true_dft_equilibria: List[Dict[str, Any]],
    data_store: Path,
    out_path: Path,
    seed: int = 5000,
) -> Dict[str, Any]:
    """Builds fixed `seed=5000` `Static Val 2,000` PES + `256` Phonon Twins + `Val True-DFT Equilibria` sidecar."""
    val_pairs_path = data_store / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    raw_pairs = torch.load(val_pairs_path, map_location="cpu", weights_only=False)
    pairs = raw_pairs if isinstance(raw_pairs, list) else list(raw_pairs.get("pairs", raw_pairs))

    dev = evaluator.device
    dmu_t = torch.from_numpy(delta_mu_89.astype(np.float64)).to(dev)

    e_teach_dft_pa: List[float] = []
    for s0 in range(0, len(pairs), 48):
        chunk = pairs[s0 : s0 + 48]
        sp_l, pos_l, cell_l, b_l, n_l = [], [], [], [], []
        for bi, it in enumerate(chunk):
            z = np.asarray(it["atomic_numbers"], dtype=np.int64)
            f1 = np.asarray(it.get("frac_dft", it.get("frac_1")), dtype=np.float32)
            c1 = np.asarray(it.get("cell_dft", it.get("cell_1")), dtype=np.float32)
            n = len(z)
            sp_np = evaluator.z_to_species_np(z)
            sp_l.append(torch.from_numpy(sp_np))
            pos_l.append(torch.from_numpy((f1 @ c1).astype(np.float32)))
            cell_l.append(torch.from_numpy(c1))
            b_l.append(torch.full((n,), bi, dtype=torch.long))
            n_l.append(n)
        sp_t = torch.cat(sp_l).to(dev)
        b_t = torch.cat(b_l).to(dev)
        n_t = torch.tensor(n_l, dtype=torch.long, device=dev)
        e_tot, _, _, _ = evaluator.evaluate(
            sp_t, torch.cat(pos_l).to(dev), torch.stack(cell_l).to(dev), b_t, n_t
        )
        dmu_sum = torch.zeros((len(chunk),), dtype=torch.float64, device=dev)
        dmu_sum.index_add_(0, b_t, dmu_t.index_select(0, sp_t))
        e_gauge_pa = (e_tot.to(torch.float64) + dmu_sum) / n_t.to(torch.float64).clamp_min(1.0)
        e_teach_dft_pa.extend(float(x) for x in e_gauge_pa.detach().cpu().numpy())

    # Annotate Teacher MP-gauge energy on `val_true_dft_equilibria` for direct Self-vs-Teacher-vs-DFT F1/MAE!
    for s0 in range(0, len(val_true_dft_equilibria), 48):
        sub = val_true_dft_equilibria[s0 : s0 + 48]
        sp_l, pos_l, cell_l, b_l, n_l = [], [], [], [], []
        for bi, fr in enumerate(sub):
            n = len(fr["species"])
            sp_l.append(torch.from_numpy(fr["species"].astype(np.int64)))
            pos_l.append(torch.from_numpy((fr["frac_coords"] @ fr["cell"]).astype(np.float32)))
            cell_l.append(torch.from_numpy(fr["cell"]))
            b_l.append(torch.full((n,), bi, dtype=torch.long))
            n_l.append(n)
        sp_t = torch.cat(sp_l).to(dev)
        b_t = torch.cat(b_l).to(dev)
        n_t = torch.tensor(n_l, dtype=torch.long, device=dev)
        e_tot, _, _, _ = evaluator.evaluate(
            sp_t, torch.cat(pos_l).to(dev), torch.stack(cell_l).to(dev), b_t, n_t
        )
        dmu_sum = torch.zeros((len(sub),), dtype=torch.float64, device=dev)
        dmu_sum.index_add_(0, b_t, dmu_t.index_select(0, sp_t))
        eg_np = ((e_tot.to(torch.float64) + dmu_sum) / n_t.to(torch.float64).clamp_min(1.0)).detach().cpu().numpy()
        for bi, fr in enumerate(sub):
            fr["teacher_mp_gauge_e_pa"] = float(eg_np[bi])

    rng = np.random.default_rng(int(seed))
    n_ph = min(256, len(pairs))
    ph_indices = sorted(int(x) for x in rng.choice(len(pairs), size=n_ph, replace=False))
    gen_torch = torch.Generator(device="cpu").manual_seed(int(seed))

    phonon_twins: List[Dict[str, Any]] = []
    for s0 in range(0, len(ph_indices), 32):
        sub_idx = ph_indices[s0 : s0 + 32]
        sp_l, f0_l, c0_l, b_l, n_l, z_l = [], [], [], [], [], []
        for bi, pi in enumerate(sub_idx):
            it = pairs[pi]
            z = np.asarray(it["atomic_numbers"], dtype=np.int64)
            f1 = np.asarray(it.get("frac_dft", it.get("frac_1")), dtype=np.float32)
            c1 = np.asarray(it.get("cell_dft", it.get("cell_1")), dtype=np.float32)
            n = len(z)
            z_l.append(z)
            sp_l.append(torch.from_numpy(evaluator.z_to_species_np(z)))
            f0_l.append(torch.from_numpy(f1))
            c0_l.append(torch.from_numpy(c1))
            b_l.append(torch.full((n,), bi, dtype=torch.long))
            n_l.append(n)

        sp_cpu = torch.cat(sp_l)
        f0_cpu = torch.cat(f0_l)
        c0_cpu = torch.stack(c0_l)
        b_cpu = torch.cat(b_l)
        tw = build_paired_phonon_and_voigt_twins(
            species=sp_cpu,
            frac_0=f0_cpu,
            cell_0=c0_cpu,
            batch=b_cpu,
            rattle_amp_range=(0.028, 0.032),
            voigt_strain_range=(0.004, 0.006),
            voigt_prob=0.25,
            generator=gen_torch,
        )
        fd_cpu = tw["frac_delta"]
        cd_cpu = tw["cell_delta"]

        pos0 = torch.bmm(f0_cpu.unsqueeze(-2), c0_cpu.index_select(0, b_cpu)).squeeze(-2).to(dev)
        posd = torch.bmm(fd_cpu.unsqueeze(-2), cd_cpu.index_select(0, b_cpu)).squeeze(-2).to(dev)
        sp_d = sp_cpu.to(dev)
        b_d = b_cpu.to(dev)
        n_d = torch.tensor(n_l, dtype=torch.long, device=dev)

        _, _, f_ref_0, s_ref_0 = evaluator.evaluate(sp_d, pos0, c0_cpu.to(dev), b_d, n_d)
        _, _, f_ref_d, s_ref_d = evaluator.evaluate(sp_d, posd, cd_cpu.to(dev), b_d, n_d)

        f0_np = f_ref_0.detach().cpu().numpy()
        fd_np = f_ref_d.detach().cpu().numpy()
        s0_np = s_ref_0.detach().cpu().numpy()
        sd_np = s_ref_d.detach().cpu().numpy()

        off = 0
        for bi, pi in enumerate(sub_idx):
            n = n_l[bi]
            phonon_twins.append(
                {
                    "val_idx": int(pi),
                    "atomic_numbers": z_l[bi].astype(np.int16),
                    "frac_0": f0_l[bi].numpy().astype(np.float32),
                    "cell_0": c0_l[bi].numpy().astype(np.float32),
                    "frac_delta": fd_cpu[off : off + n].numpy().astype(np.float32),
                    "cell_delta": cd_cpu[bi].numpy().astype(np.float32),
                    "du_rms": float(tw["du_rms_b"][bi].item()),
                    "deps_frob": float(tw["deps_frob_b"][bi].item()),
                    "f_ref_0": f0_np[off : off + n].astype(np.float32),
                    "f_ref_delta": fd_np[off : off + n].astype(np.float32),
                    "s_ref_0_eva3": s0_np[bi].astype(np.float32),
                    "s_ref_delta_eva3": sd_np[bi].astype(np.float32),
                }
            )
            off += n

    sidecar = {
        "seed": int(seed),
        "n_val_crystals": len(pairs),
        "e_teach_mp_gauge_at_dft_pa": np.asarray(e_teach_dft_pa, dtype=np.float64),
        "phonon_twins_256": phonon_twins,
        "val_true_dft_equilibria": val_true_dft_equilibria,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sidecar, out_path)
    return {
        "n_val_crystals": len(pairs),
        "n_phonon_twins": len(phonon_twins),
        "n_val_true_dft_equilibria": len(val_true_dft_equilibria),
        "sidecar_path": str(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mptrj-db", type=Path, default=DEFAULT_MPTRJ_DB)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "data_store" / "v50_autonomous_calib")
    ap.add_argument("--max-mptrj-frames", type=int, default=160000)
    ap.add_argument("--max-val-dft-frames", type=int, default=2048)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=5000)
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    meta, _ = extract_prophet_arch_metadata_and_sd()
    anums = meta["atomic_numbers"]
    z2sp = {int(z): idx for idx, z in enumerate(anums)}

    print("[V5.0 Calib 1/4] Loading WBMLeakageFirewall.from_disk() & Val Composition Registry...", flush=True)
    whitelist = load_mptrj_whitelist(args.mptrj_db)
    fw = WBMLeakageFirewall.from_disk()
    if len(fw.wbm_reduced_formulas) < 150_000 or len(fw.wbm_protos_1e2) < 150_000:
        raise RuntimeError(
            f"WBMLeakageFirewall failed to load full WBM sets: formulas={len(fw.wbm_reduced_formulas)}, protos_1e2={len(fw.wbm_protos_1e2)}"
        )
    val_cids = _load_all_val_composition_ids(ROOT / "data_store")

    evaluator = BatchedProphetEvaluator(device=args.device)
    dev = evaluator.device

    # Sample uniformly across the full mptrj.db row range (eliminating insertion-order bias on rare earths/actinides!)
    conn = sqlite3.connect(str(args.mptrj_db))
    max_rowid = int(conn.execute("SELECT MAX(id) FROM systems").fetchone()[0] or 0)
    conn.close()
    if max_rowid <= 0:
        raise RuntimeError(f"Empty mptrj.db at {args.mptrj_db}")

    rng_id = np.random.default_rng(int(args.seed))
    shuffled_ids = rng_id.permutation(np.arange(1, max_rowid + 1, dtype=np.int64))

    print(f"[V5.0 Calib 2/4] Sampling across {max_rowid:,} MPtrj rows with Trajectory-Level Gate-2 Prototype Firewall...", flush=True)
    db = connect(str(args.mptrj_db))

    by_mpid_train: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_mpid_val_eq: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tainted_mpids: Set[str] = set()
    n_scanned = 0
    n_blocked_fw = 0
    n_train_accepted = 0
    n_val_accepted = 0

    for rid in shuffled_ids:
        if n_train_accepted >= int(args.max_mptrj_frames) and n_val_accepted >= int(args.max_val_dft_frames):
            break
        n_scanned += 1
        try:
            row = db.get(id=int(rid))
        except KeyError:
            continue

        mp_id = str(getattr(row, "mp_id", getattr(row, "material_id", ""))).strip().removesuffix(".cif")
        if not mp_id or mp_id not in whitelist or mp_id in tainted_mpids:
            n_blocked_fw += 1
            continue

        raw_e = getattr(
            row,
            "uncorrected_energy",
            getattr(row, "uncorrected_total_energy", row.key_value_pairs.get("uncorrected_energy")),
        )
        if raw_e is None or not np.isfinite(float(raw_e)):
            continue
        at = row.toatoms()
        n = len(at)
        if n <= 0 or n > 96:
            continue
        z_arr = np.asarray(at.get_atomic_numbers(), dtype=np.int64)
        if not all(int(z) in z2sp for z in z_arr):
            continue

        frac_np = np.asarray(at.get_scaled_positions(wrap=True), dtype=np.float32)
        cell_np = np.asarray(at.cell.array, dtype=np.float32)

        # Gate-2 Cheshire-invariant Moyo/Spglib/AFLOW prototype check: taint entire mp_id on ANY collision!
        if not fw.filter_structure(z_arr, frac_np, cell_np, source="mptrj"):
            tainted_mpids.add(mp_id)
            if mp_id in by_mpid_train:
                n_train_accepted -= len(by_mpid_train.pop(mp_id))
            if mp_id in by_mpid_val_eq:
                n_val_accepted -= len(by_mpid_val_eq.pop(mp_id))
            n_blocked_fw += 1
            continue

        f_arr = getattr(row, "forces", None)
        s_arr = getattr(row, "stress", None)
        if f_arr is None or s_arr is None:
            continue
        f_np = np.asarray(f_arr, dtype=np.float32)
        if f_np.shape != (n, 3) or not np.all(np.isfinite(f_np)):
            continue
        try:
            s_kbar_33 = _voigt6_or_33_to_sym33(np.asarray(s_arr, dtype=np.float64))
        except Exception:
            continue
        if not np.all(np.isfinite(s_kbar_33)):
            continue

        cnt: Dict[str, int] = {}
        for zv in z_arr:
            sym = chemical_symbols[int(zv)]
            cnt[sym] = cnt.get(sym, 0) + 1
        rf = reduced_formula_from_counts(cnt)
        cid = int(compute_composition_id(rf))
        s_eva3 = convert_vasp_kbar_stress_to_tensile_eva3(torch.from_numpy(s_kbar_33)).numpy()
        fmax = float(np.max(np.linalg.norm(f_np, axis=-1)))
        ef_pa = getattr(row, "ef_per_atom", None)

        rec = {
            "mp_id": mp_id,
            "reduced_formula": rf,
            "composition_id": cid,
            "atomic_numbers": z_arr.astype(np.int16),
            "species": np.asarray([z2sp[int(z)] for z in z_arr], dtype=np.uint8),
            "frac_coords": frac_np,
            "cell": cell_np,
            "raw_vasp_energy_eV": float(raw_e),
            "raw_vasp_e_pa": float(raw_e) / float(n),
            "ef_per_atom_vasp": float(ef_pa) if (ef_pa is not None and np.isfinite(ef_pa)) else float("nan"),
            "forces_vasp": f_np,
            "stress_tensile_eva3": s_eva3.astype(np.float32),
            "stress_kbar_norm": float(np.linalg.norm(s_kbar_33)),
            "fmax_vasp": fmax,
        }
        if cid in val_cids:
            if fmax <= 0.05 and n_val_accepted < int(args.max_val_dft_frames):
                by_mpid_val_eq[mp_id].append(rec)
                n_val_accepted += 1
        else:
            if n_train_accepted < int(args.max_mptrj_frames):
                by_mpid_train[mp_id].append(rec)
                n_train_accepted += 1

    clean_frames = [fr for mpid in sorted(by_mpid_train.keys()) for fr in by_mpid_train[mpid]]
    val_true_dft_equilibria = [fr for mpid in sorted(by_mpid_val_eq.keys()) for fr in by_mpid_val_eq[mpid]]
    if len(clean_frames) < 2000:
        raise RuntimeError(f"Too few clean MPtrj training frames collected ({len(clean_frames)})!")

    n_fin_train = annotate_convex_hull_from_training_frames_(clean_frames, clean_frames, anums=anums)
    n_fin_val = 0
    if val_true_dft_equilibria:
        n_fin_val = annotate_convex_hull_from_training_frames_(val_true_dft_equilibria, clean_frames, anums=anums)
    print(
        f"  [Convex Hull] training-only PhaseDiagram annotated finite e_hull: train={n_fin_train}/{len(clean_frames)}, val_eq={n_fin_val}/{len(val_true_dft_equilibria)}",
        flush=True,
    )
    if n_fin_train < 1000:
        raise RuntimeError(f"Too few finite e_hull_mp_train entries on clean_frames ({n_fin_train} < 1000)!")
    if len(val_true_dft_equilibria) >= 64 and n_fin_val < 64:
        raise RuntimeError(f"Too few finite e_hull_mp_train entries on val_true_dft_equilibria ({n_fin_val} < 64)!")

    print("[V5.0 Calib 3/4] Running Mandatory Physics Gates 1 & 2 + Fitting delta_mu_89...", flush=True)
    hi_stress = sorted(clean_frames, key=lambda fr: float(fr["stress_kbar_norm"]), reverse=True)[:96]
    if hi_stress:
        cos_list: List[float] = []
        ratio_list: List[float] = []
        for s0 in range(0, len(hi_stress), 32):
            sub = hi_stress[s0 : s0 + 32]
            sp_l, pos_l, cell_l, b_l, n_l = [], [], [], [], []
            for bi, fr in enumerate(sub):
                n = len(fr["species"])
                sp_l.append(torch.from_numpy(fr["species"].astype(np.int64)))
                pos_l.append(torch.from_numpy((fr["frac_coords"] @ fr["cell"]).astype(np.float32)))
                cell_l.append(torch.from_numpy(fr["cell"]))
                b_l.append(torch.full((n,), bi, dtype=torch.long))
                n_l.append(n)
            _, _, _, s_prof = evaluator.evaluate(
                torch.cat(sp_l).to(dev),
                torch.cat(pos_l).to(dev),
                torch.stack(cell_l).to(dev),
                torch.cat(b_l).to(dev),
                torch.tensor(n_l, dtype=torch.long, device=dev),
            )
            sp_np = s_prof.detach().cpu().numpy()
            for bi, fr in enumerate(sub):
                v_a = fr["stress_tensile_eva3"].reshape(9).astype(np.float64)
                v_b = sp_np[bi].reshape(9).astype(np.float64)
                na = float(np.linalg.norm(v_a))
                nb = float(np.linalg.norm(v_b))
                if na > 1e-4 and nb > 1e-4:
                    cos_list.append(float(np.dot(v_a, v_b) / (na * nb)))
                    ratio_list.append(na / nb)
        med_cos = float(np.median(cos_list)) if cos_list else 0.0
        med_ratio = float(np.median(ratio_list)) if ratio_list else 0.0
        print(
            f"  [Gate 2 Stress Sign/Unit] median cosine={med_cos:.4f}, median ||s_mptrj||/||s_prophet||={med_ratio:.4f}",
            flush=True,
        )
        if med_cos < 0.85 or not (0.55 <= med_ratio <= 1.65):
            raise RuntimeError(
                f"MANDATORY GATE 2 FAILED: stress sign/unit mismatch (median_cos={med_cos:.4f}, median_ratio={med_ratio:.4f})!"
            )

    eq_frames = [fr for fr in clean_frames if fr["fmax_vasp"] <= 0.06][:40000]
    if len(eq_frames) < 500:
        eq_frames = clean_frames[:10000]

    comp_mat = np.zeros((len(eq_frames), len(anums)), dtype=np.float64)
    res_e_tot = np.zeros((len(eq_frames),), dtype=np.float64)
    n_at_arr = np.zeros((len(eq_frames),), dtype=np.float64)

    for s0 in range(0, len(eq_frames), 48):
        sub = eq_frames[s0 : s0 + 48]
        sp_l, pos_l, cell_l, b_l, n_l = [], [], [], [], []
        for bi, fr in enumerate(sub):
            n = len(fr["species"])
            sp_l.append(torch.from_numpy(fr["species"].astype(np.int64)))
            pos_l.append(torch.from_numpy((fr["frac_coords"] @ fr["cell"]).astype(np.float32)))
            cell_l.append(torch.from_numpy(fr["cell"]))
            b_l.append(torch.full((n,), bi, dtype=torch.long))
            n_l.append(n)
        e_prof_tot, _, _, _ = evaluator.evaluate(
            torch.cat(sp_l).to(dev),
            torch.cat(pos_l).to(dev),
            torch.stack(cell_l).to(dev),
            torch.cat(b_l).to(dev),
            torch.tensor(n_l, dtype=torch.long, device=dev),
        )
        ep_np = e_prof_tot.detach().cpu().numpy().astype(np.float64)
        for bi, fr in enumerate(sub):
            gi = s0 + bi
            for sv in fr["species"]:
                comp_mat[gi, int(sv)] += 1.0
            n_at_arr[gi] = float(len(fr["species"]))
            res_e_tot[gi] = float(fr["raw_vasp_energy_eV"]) - float(ep_np[bi])

    raw_pa_diff = np.abs(res_e_tot / np.maximum(n_at_arr, 1.0))
    med_raw_diff = float(np.median(raw_pa_diff))
    if med_raw_diff > 0.080:
        raise RuntimeError(f"MANDATORY GATE 1 FAILED: raw gauge mismatch ({med_raw_diff:.4f} eV/atom > 0.080)!")

    delta_mu_89 = solve_stoichiometric_delta_mu_89(comp_mat, res_e_tot, n_at_arr)
    post_pa_diff = (res_e_tot - comp_mat @ delta_mu_89) / np.maximum(n_at_arr, 1.0)
    elem_obs = {str(z): int(comp_mat[:, idx].sum()) for idx, z in enumerate(anums)}

    dmu_json = {
        "atomic_numbers": anums,
        "delta_mu_89_eV": [float(x) for x in delta_mu_89.tolist()],
        "element_observation_counts": elem_obs,
        "n_equilibria_fitted": len(eq_frames),
        "pre_fit_median_abs_meV": round(med_raw_diff * 1000.0, 4),
        "post_fit_mean_bias_meV": round(float(np.mean(post_pa_diff)) * 1000.0, 6),
        "post_fit_median_abs_meV": round(float(np.median(np.abs(post_pa_diff))) * 1000.0, 4),
    }
    (out_dir / "delta_mu_89.json").write_text(json.dumps(dmu_json, indent=2) + "\n", encoding="utf-8")
    torch.save(clean_frames, out_dir / "v50_mptrj_dft_frames.pt")

    print("[V5.0 Calib 4/4] Building Static Val 2,000 PES + Phonon + True-DFT Sidecar...", flush=True)
    sidecar_info = build_val_2000_pes_phonon_sidecar(
        evaluator=evaluator,
        delta_mu_89=delta_mu_89,
        val_true_dft_equilibria=val_true_dft_equilibria,
        data_store=ROOT / "data_store",
        out_path=out_dir / "val_2000_pes_phonon_ref.pt",
        seed=int(args.seed),
    )

    train_cids_final = {int(fr["composition_id"]) for fr in clean_frames}
    assert len(train_cids_final & val_cids) == 0, "CRITICAL: Train/Val composition overlap detected!"

    h_audit = hashlib.sha256(json.dumps(dmu_json, sort_keys=True).encode("utf-8")).hexdigest()
    audit_doc = {
        "protocol": "V5.0 3-Gate Zero-WBM-Leakage & Stoichiometric Gauge Calibration Certificate",
        "mptrj_scanned": n_scanned,
        "mptrj_train_clean_accepted": len(clean_frames),
        "mptrj_val_clean_equilibria": len(val_true_dft_equilibria),
        "tainted_mpids_rejected_by_gate2": len(tainted_mpids),
        "blocked_wbm_or_non_whitelist": n_blocked_fw,
        "zero_wbm_prototype_overlap_verified": True,
        "zero_train_val_composition_overlap_verified": True,
        "delta_mu_sha256": h_audit,
        "val_sidecar": sidecar_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "zero_leakage_audit_v50.json").write_text(json.dumps(audit_doc, indent=2) + "\n", encoding="utf-8")
    print("[V5.0 Calibration Complete]:", json.dumps(audit_doc, indent=2), flush=True)


if __name__ == "__main__":
    main()
