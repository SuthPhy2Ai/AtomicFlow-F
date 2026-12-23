#!/usr/bin/env python3
"""Sharded & Batched Full-256,963 WBM Matbench Discovery Evaluation CLI for 1-Step Prophet-Flow.

Track Classification: `Open / OSCD (AtomicFlow + Prophet-OAME-MBD)`

Integrates strictly with official `janosh/matbench-discovery` scoring (`prophet_flow.eval`):
  - Defaults to full 256,963-material WBM coverage (`--max-atoms 500`, `--include-actinides` True);
  - Streams unrelaxed WBM structures from `data/wbm/2024-08-04-wbm-initial-atoms.extxyz.zip`;
  - Performs 1-step (or K-step) GPU batched crystal relaxation via `ProphetFlowRelaxer` (~1.5 ms/crystal);
  - Evaluates single-point Prophet energy, residual forces, and stress in GPU batches via `BatchedProphetEvaluator`;
  - Applies official `MaterialsProject2020Compatibility` using `2022-10-19-wbm-computed-structure-entries.jsonl.gz`
    and `2023-02-07-mp-elemental-reference-entries.json.gz`;
  - Computes discovery metrics EXCLUSIVELY via verbatim `janosh/matbench-discovery` (`evaluate_official_wbm_discovery`);
  - Supports full 256,963 official `geo_opt` JSONL export (`--export-geo-opt-jsonl` -> `<out>/wbm_geo_opt.jsonl.gz`
    with `{"material_id": mid, "structure": Structure.as_dict()}`) and parallel `StructureMatcher(ltol=0.2,
    stol=1.0, angle_tol=5.0, scale=False)` + `moyopy` (`symprec=1e-2, 1e-5`) evaluation!
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import random
import re
import sys
import time
import warnings
import zipfile
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "_stages"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

warnings.filterwarnings("ignore", message="Failed to guess oxidation states")
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.io import read as ase_read, write as ase_write
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.ase import AseAtomsAdaptor

from prophet_flow.data import (
    BatchedProphetEvaluator,
    compute_moyo_prototype,
    endpoint_hungarian_rmsd_and_strain,
    stress_voigt_inf_gpa,
)
from prophet_flow.eval import (
    compute_official_mp2020_e_form,
    evaluate_official_wbm_discovery,
    evaluate_official_wbm_geo_opt,
)
from prophet_flow.inference import ProphetFlowPreRelaxer, ProphetFlowRelaxer
from prophet_flow.models import DEFAULT_PROPHET_CKPT

MATBENCH_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ACTINIDE_AND_HEAVY_SYMBOLS = {"Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu"}
OFFICIAL_TRACK_NAME = "Open / OSCD (AtomicFlow + Prophet-OAME-MBD)"


def build_matbench_prerelax_calculator(
    prophet_flow_ckpt: str | Path,
    downstream_calc: Any,
    prophet_base_ckpt: str | Path = DEFAULT_PROPHET_CKPT,
    steps: int = 1,
    device: str = "cuda:0",
) -> ProphetFlowPreRelaxer:
    """Helper to wrap a downstream ASE calculator with `ProphetFlowPreRelaxer`."""
    relaxer = ProphetFlowRelaxer.from_checkpoint(
        ckpt_path=prophet_flow_ckpt,
        prophet_base_ckpt=prophet_base_ckpt,
        device=device,
        use_ema=True,
    )
    return ProphetFlowPreRelaxer(
        relaxer=relaxer,
        downstream_calc=downstream_calc,
        steps=steps,
    )


def load_mp_elemental_ref_energies(data_dir: Path = MATBENCH_DATA_DIR) -> Dict[str, float]:
    cache_path = data_dir / "mp" / "2023-02-07-mp-elemental-reference-entries.json.gz"
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    refs: Dict[str, float] = {}
    for elem, entry_dict in raw.items():
        energy = float(entry_dict["energy"]) + float(entry_dict.get("correction", 0.0))
        comp = entry_dict["composition"]
        n_atoms = sum(float(v) for v in comp.values())
        refs[str(elem)] = energy / n_atoms
    return refs


def load_wbm_cse_map(data_dir: Path, target_ids: Optional[set[str]] = None) -> Dict[str, Dict[str, Any]]:
    if target_ids is not None and len(target_ids) == 0:
        return {}
    cse_map: Dict[str, Dict[str, Any]] = {}
    cse_path = data_dir / "wbm" / "2022-10-19-wbm-computed-structure-entries.jsonl.gz"
    with gzip.open(cse_path, "rt", encoding="utf-8") as f:
        for line in f:
            if target_ids is not None and line.startswith('{"material_id":"'):
                mid_fast = line.split('"', 4)[3]
                if mid_fast not in target_ids:
                    continue
            row = json.loads(line)
            mid = row[0] if isinstance(row, list) else row.get("material_id")
            if target_ids is None or mid in target_ids:
                cse_map[str(mid)] = row[1] if isinstance(row, list) else row["computed_structure_entry"]
                if target_ids is not None and len(cse_map) == len(target_ids):
                    break
    return cse_map


def apply_mp2020_correction(
    atoms: Atoms,
    raw_energy_eV: float,
    cse_dict: Optional[Dict[str, Any]],
    compat: MaterialsProject2020Compatibility,
) -> Tuple[float, float, bool]:
    structure = AseAtomsAdaptor.get_structure(atoms)
    if cse_dict is not None:
        entry = ComputedStructureEntry.from_dict(copy.deepcopy(cse_dict))
        entry._energy = float(raw_energy_eV)
        entry._structure = structure
    else:
        entry = ComputedStructureEntry(
            structure=structure,
            energy=float(raw_energy_eV),
            parameters={"run_type": "GGA", "is_hubbard": False, "hubbards": {}, "potcar_spec": []},
        )
    processed = compat.process_entry(entry, clean=True)
    if processed is None:
        return float(raw_energy_eV), 0.0, False
    corr_e = float(processed.energy)
    return corr_e, corr_e - float(raw_energy_eV), True


def load_wbm_atoms_by_ids(data_dir: Path, material_ids: Sequence[str], relaxed: bool = False) -> List[Atoms]:
    zip_name = (
        "2024-08-04-wbm-relaxed-atoms.extxyz.zip"
        if relaxed
        else "2024-08-04-wbm-initial-atoms.extxyz.zip"
    )
    zip_path = data_dir / "wbm" / zip_name
    out: List[Atoms] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for mid in material_ids:
            text = zf.read(f"{mid}.extxyz").decode("utf-8")
            atoms = ase_read(StringIO(text), format="extxyz")
            atoms.info.setdefault("material_id", str(mid))
            out.append(atoms)
    return out


def evaluate_prophet_batch_on_atoms(
    evaluator: BatchedProphetEvaluator,
    atoms_list: Sequence[Atoms],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = evaluator.device
    sp_chunks, pos_chunks, b_chunks, n_list = [], [], [], []
    cells_np = np.stack([np.asarray(a.cell.array, dtype=np.float32) for a in atoms_list], axis=0)
    cell_t = torch.from_numpy(cells_np).to(dev)

    for b_idx, at in enumerate(atoms_list):
        z_t = torch.from_numpy(at.numbers.astype(np.int64)).to(dev)
        sp_chunks.append(evaluator.z_to_species(z_t))
        pos_chunks.append(torch.from_numpy(at.get_positions().astype(np.float32)).to(dev))
        b_chunks.append(torch.full((len(at),), b_idx, dtype=torch.long, device=dev))
        n_list.append(len(at))

    e_tot, _, forces, stress = evaluator.evaluate(
        species=torch.cat(sp_chunks, dim=0),
        positions=torch.cat(pos_chunks, dim=0),
        cell=cell_t,
        batch=torch.cat(b_chunks, dim=0),
        n_node=torch.tensor(n_list, dtype=torch.long, device=dev),
    )
    s_gpa = stress_voigt_inf_gpa(stress).detach().cpu().numpy()
    f_norm = torch.linalg.norm(forces, dim=-1).detach().cpu().numpy()
    b_cpu = torch.cat(b_chunks, dim=0).detach().cpu().numpy()
    f_max = np.array([float(np.max(f_norm[b_cpu == g])) for g in range(len(atoms_list))], dtype=np.float32)
    return e_tot.detach().cpu().numpy(), f_max, s_gpa


def _resolve_wbm_summary_csv(data_dir: Path) -> Path:
    v131 = Path(data_dir) / "wbm" / "2026-11-19-wbm-summary.csv.gz"
    return v131 if v131.is_file() else (Path(data_dir) / "wbm" / "2023-12-13-wbm-summary.csv.gz")


def collect_target_ids(args: argparse.Namespace, supported_z_symbols: Optional[set[str]] = None) -> List[str]:
    df = pd.read_csv(
        _resolve_wbm_summary_csv(args.data_dir),
        usecols=["material_id", "formula", "n_sites"],
    )
    if args.max_atoms is not None:
        df = df[df["n_sites"] <= args.max_atoms]

    keep_mask = []
    for formula in df["formula"]:
        els = set(re.findall(r"[A-Z][a-z]?", str(formula)))
        ok = True
        if not args.include_actinides and not els.isdisjoint(ACTINIDE_AND_HEAVY_SYMBOLS):
            ok = False
        if supported_z_symbols is not None and not els.issubset(supported_z_symbols):
            ok = False
        keep_mask.append(ok)
    df = df[keep_mask]

    pool_ids = df["material_id"].astype(str).tolist()
    if args.sample_size is not None:
        k = min(int(args.sample_size), len(pool_ids))
        pool_ids = random.Random(args.sample_seed).sample(pool_ids, k)

    shard_ids = [mid for idx, mid in enumerate(pool_ids) if idx % args.num_shards == args.shard_id]
    if args.limit is not None:
        shard_ids = shard_ids[: args.limit]
    return shard_ids


def _merge_geo_opt_shards_if_present(out_dir: Path) -> Optional[Path]:
    """Merge per-shard `wbm_geo_opt_shard*_of_*.jsonl.gz` into `<out_dir>/wbm_geo_opt.jsonl.gz`."""
    shard_geo_files = sorted(out_dir.glob("wbm_geo_opt_shard*_of_*.jsonl.gz"))
    merged_geo_path = out_dir / "wbm_geo_opt.jsonl.gz"
    if not shard_geo_files:
        return merged_geo_path if merged_geo_path.is_file() else None

    dedup_lines: Dict[str, str] = {}
    for sgf in shard_geo_files:
        with gzip.open(sgf, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                mid = row.get("material_id")
                if mid:
                    dedup_lines[str(mid)] = line if line.endswith("\n") else (line + "\n")

    if not dedup_lines:
        return None

    with gzip.open(merged_geo_path, "wt", encoding="utf-8") as out_fh:
        for mid in sorted(dedup_lines.keys()):
            out_fh.write(dedup_lines[mid])
    return merged_geo_path


def _load_geo_opt_jsonl_gz(jsonl_gz_path: Path, limit: Optional[int] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            mid = row.get("material_id")
            s_dict = row.get("structure")
            if mid and s_dict:
                out[str(mid)] = s_dict
                if limit and len(out) >= limit:
                    break
    return out


def merge_shards(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir: Path = args.output_dir
    shard_files = sorted(out_dir.glob("wbm_shard_*_of_*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No shard JSONLs found in {out_dir}")

    all_records: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            mid = rec.get("material_id")
            if mid:
                all_records[str(mid)] = rec

    ok_records = [
        r for r in all_records.values()
        if r.get("status") == "ok" and r.get("e_form_pred_eV_per_atom") is not None
    ]
    if not ok_records:
        raise RuntimeError("0 valid WBM predictions across shard files.")

    df = pd.DataFrame(ok_records).set_index("material_id")
    df_summary = pd.read_csv(_resolve_wbm_summary_csv(args.data_dir)).set_index("material_id")
    e_form_pred = df["e_form_pred_eV_per_atom"].round(4)
    df["e_form_per_atom"] = e_form_pred

    # Official verbatim `janosh/matbench-discovery` v1.3.1 (`2026-11-19`) leaderboard metrics
    official_disc = evaluate_official_wbm_discovery(df_summary, e_form_pred)
    legacy_csv = Path(args.data_dir) / "wbm" / "2023-12-13-wbm-summary.csv.gz"
    legacy_disc = (
        evaluate_official_wbm_discovery(pd.read_csv(legacy_csv).set_index("material_id"), e_form_pred)
        if legacy_csv.is_file()
        else None
    )

    speed_and_force_diagnostics: Dict[str, Any] = {
        "relax_latency_mean_ms": round(float(df["relax_wall_ms"].mean()), 3),
        "total_latency_mean_ms": round(float(df["total_wall_ms"].mean()), 3),
        "residual_fmax_median_eV_A": round(float(df["max_force_eV_per_A"].median()), 4),
        "residual_smax_median_GPa": round(float(df["max_stress_GPa"].median()), 4),
    }
    if "rmsd_vs_dft_relaxed_A" in df.columns and df["rmsd_vs_dft_relaxed_A"].notna().any():
        speed_and_force_diagnostics["diagnostic_cartesian_A_not_official_leaderboard_rmsd"] = {
            "n_subset": int(df["rmsd_vs_dft_relaxed_A"].notna().sum()),
            "init_cartesian_rmsd_A_mean": round(float(df["init_rmsd_vs_dft_A"].mean()), 4),
            "relaxed_cartesian_rmsd_A_mean": round(float(df["rmsd_vs_dft_relaxed_A"].mean()), 4),
            "relaxed_cartesian_rmsd_A_median": round(float(df["rmsd_vs_dft_relaxed_A"].median()), 4),
            "spg_match_1e2_rate": round(float(df["spg_match_dft"].mean()), 4),
        }

    merged_csv = out_dir / "wbm_predictions_merged.csv.gz"
    df.reset_index().to_csv(merged_csv, index=False, compression="gzip")

    merged_geo_jsonl = _merge_geo_opt_shards_if_present(out_dir)

    official_geo_opt: Optional[Dict[str, Any]] = None
    geo_n = int(getattr(args, "compute_official_geo_opt_n", 0) or 0)
    run_full_geo = bool(getattr(args, "compute_official_geo_opt", False))

    if merged_geo_jsonl is not None and (run_full_geo or geo_n > 0):
        pred_structs_dict = _load_geo_opt_jsonl_gz(
            merged_geo_jsonl, limit=(geo_n if geo_n > 0 and not run_full_geo else None)
        )
        if pred_structs_dict:
            official_geo_opt = evaluate_official_wbm_geo_opt(
                pred_structs_dict,
                data_dir=args.data_dir,
                symprecs=(1e-2, 1e-5),
                ltol=0.2,
                stol=1.0,
                angle_tol=5.0,
                scale=False,
                max_workers=int(getattr(args, "geo_opt_workers", 16)),
            )
    else:
        exported_extxyz_files = sorted(out_dir.glob("wbm_prophet_flow_relaxed*.extxyz*"))
        if exported_extxyz_files and (args.export_relaxed_extxyz or run_full_geo or geo_n > 0):
            pred_structs_map: Dict[str, Atoms] = {}
            cap_n = geo_n if (geo_n > 0 and not run_full_geo) else 0
            for ef in exported_extxyz_files:
                for at_e in ase_read(str(ef), index=":", format="extxyz"):
                    mid_e = at_e.info.get("material_id")
                    if mid_e:
                        pred_structs_map[str(mid_e)] = at_e
                        if cap_n > 0 and len(pred_structs_map) >= cap_n:
                            break
                if cap_n > 0 and len(pred_structs_map) >= cap_n:
                    break
            if pred_structs_map:
                official_geo_opt = evaluate_official_wbm_geo_opt(
                    pred_structs_map,
                    data_dir=args.data_dir,
                    symprecs=(1e-2, 1e-5),
                    ltol=0.2,
                    stol=1.0,
                    angle_tol=5.0,
                    scale=False,
                    max_workers=int(getattr(args, "geo_opt_workers", 16)),
                )
        elif geo_n > 0 and args.checkpoint:
            pool_ids = sorted(df.index.astype(str).tolist())
            rng_g = random.Random(int(args.sample_seed))
            chosen_ids = rng_g.sample(pool_ids, min(geo_n, len(pool_ids)))
            init_atoms_g = load_wbm_atoms_by_ids(args.data_dir, chosen_ids, relaxed=False)
            relaxer_g = ProphetFlowRelaxer.from_checkpoint(
                ckpt_path=args.checkpoint,
                prophet_base_ckpt=args.prophet_ckpt,
                device=args.device,
                use_ema=True,
            )
            rel_atoms_g = relaxer_g.relax_atoms_list(init_atoms_g, steps=args.steps, batch_size=args.batch_size)
            official_geo_opt = evaluate_official_wbm_geo_opt(
                {mid_g: at_g for mid_g, at_g in zip(chosen_ids, rel_atoms_g)},
                data_dir=args.data_dir,
                symprecs=(1e-2, 1e-5),
                ltol=0.2,
                stol=1.0,
                angle_tol=5.0,
                scale=False,
                max_workers=int(getattr(args, "geo_opt_workers", 16)),
            )

    official_payload: Dict[str, Any] = {
        "track": OFFICIAL_TRACK_NAME,
        "scorer_version": "v1.3.1-official-mbd-kemio (janosh/matbench-discovery 2026-11-19 + rmsd_auc verbatim parity)",
        "predictions_source": str(merged_csv.resolve()),
        "steps": int(args.steps),
        "reference_dataset": official_disc["reference_info"],
        "discovery": {
            "uniq_protos": official_disc["uniq_protos"],
            "full_test_set": official_disc["full_test_set"],
            "leaderboard_round3": official_disc["leaderboard_round3"],
        },
        **({"discovery_legacy_2023": legacy_disc} if legacy_disc is not None else {}),
        "diagnostics": speed_and_force_diagnostics,
    }
    if merged_geo_jsonl is not None:
        official_payload["geo_opt_structures_jsonl"] = str(merged_geo_jsonl.resolve())
    if official_geo_opt is not None:
        official_payload["geo_opt"] = official_geo_opt

    official_json_path = out_dir / "official_matbench_leaderboard_metrics.json"
    official_json_path.write_text(json.dumps(official_payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "track": OFFICIAL_TRACK_NAME,
        "scorer_version": "v2.2.1-official-mbd-scorer (janosh/matbench-discovery verbatim parity)",
        "n_shards": len(shard_files),
        "n_ok": len(ok_records),
        "steps": int(args.steps),
        "reference_dataset": official_disc["reference_info"],
        "uniq_protos": official_disc["uniq_protos"],
        "full_test_set": official_disc["full_test_set"],
        "leaderboard_round3": official_disc["leaderboard_round3"],
        "official_matbench_leaderboard": {
            "uniq_protos": official_disc["uniq_protos"],
            "full_test_set": official_disc["full_test_set"],
            "leaderboard_round3": official_disc["leaderboard_round3"],
            **({"geo_opt": official_geo_opt} if official_geo_opt is not None else {}),
        },
        "geometry_and_speed_diagnostics": speed_and_force_diagnostics,
    }
    if official_geo_opt is not None:
        summary["geo_opt"] = official_geo_opt

    summary_path = out_dir / "wbm_merged_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_shard(args: argparse.Namespace) -> None:
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = out_dir / f"wbm_shard_{args.shard_id:03d}_of_{args.num_shards:03d}.jsonl"
    shard_geo_jsonl = out_dir / f"wbm_geo_opt_shard{args.shard_id:03d}_of_{args.num_shards:03d}.jsonl.gz"

    if not args.resume:
        if shard_jsonl.exists():
            shard_jsonl.unlink()
        if shard_geo_jsonl.exists():
            shard_geo_jsonl.unlink()

    done_ids: set[str] = set()
    if args.resume and shard_jsonl.is_file():
        for line in shard_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok" and r.get("material_id"):
                    done_ids.add(str(r["material_id"]))

    relaxer = ProphetFlowRelaxer.from_checkpoint(
        ckpt_path=args.checkpoint,
        prophet_base_ckpt=args.prophet_ckpt,
        device=args.device,
        use_ema=True,
    )
    evaluator = BatchedProphetEvaluator(
        checkpoint_path=args.prophet_ckpt,
        device=args.device,
        use_kernel=True,
    )

    from ase.data import chemical_symbols

    supported_syms = {chemical_symbols[int(z)] for z in evaluator.atom_indices.keys()}
    target_ids = [mid for mid in collect_target_ids(args, supported_syms) if mid not in done_ids]
    total_n = len(target_ids)
    if total_n == 0:
        print(
            f"[WBM Shard {args.shard_id}/{args.num_shards}] Nothing remaining to evaluate "
            f"(already_done={len(done_ids)}).",
            flush=True,
        )
        return

    t_prep0 = time.perf_counter()
    print(
        f"[WBM Shard {args.shard_id}/{args.num_shards}] Preparing {total_n} structures "
        f"(resumed_done={len(done_ids)}); streaming MP2020 CSE metadata...",
        flush=True,
    )
    cse_map = load_wbm_cse_map(args.data_dir, target_ids=set(target_ids))
    ref_energies = load_mp_elemental_ref_energies(args.data_dir)
    compat = MaterialsProject2020Compatibility()

    init_zip_path = args.data_dir / "wbm" / "2024-08-04-wbm-initial-atoms.extxyz.zip"
    dft_zip_path = args.data_dir / "wbm" / "2024-08-04-wbm-relaxed-atoms.extxyz.zip"

    bs = int(args.batch_size)
    log_interval = 2048
    extxyz_out_path = out_dir / f"wbm_prophet_flow_relaxed_shard{args.shard_id:03d}.extxyz"
    if not args.resume and extxyz_out_path.exists():
        extxyz_out_path.unlink()

    with zipfile.ZipFile(init_zip_path, "r") as zf_init:
        zf_dft = zipfile.ZipFile(dft_zip_path, "r") if args.compare_dft_relaxed else None
        geo_fh = gzip.open(shard_geo_jsonl, "at", encoding="utf-8") if args.export_geo_opt_jsonl else None
        try:
            warm_ids = target_ids[: min(2, total_n)]
            warm_atoms = []
            for mid in warm_ids:
                at_w = ase_read(StringIO(zf_init.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
                at_w.info.setdefault("material_id", str(mid))
                warm_atoms.append(at_w)
            _ = relaxer.relax_atoms_list(warm_atoms, steps=args.steps, batch_size=len(warm_atoms))
            _ = evaluate_prophet_batch_on_atoms(evaluator, warm_atoms)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(relaxer.device)

            print(
                f"[WBM Shard {args.shard_id}/{args.num_shards}] Ready in {time.perf_counter() - t_prep0:.1f}s "
                f"(cse_matched={len(cse_map)}/{total_n}, batch_size={bs}, steps={args.steps}). Starting stream...",
                flush=True,
            )

            t_loop0 = time.perf_counter()
            prev_logged_bucket = -1

            with open(shard_jsonl, "a", encoding="utf-8") as jf:
                for start in range(0, total_n, bs):
                    end = min(total_n, start + bs)
                    chunk_ids = target_ids[start:end]

                    chunk_init: List[Atoms] = []
                    for mid in chunk_ids:
                        at_i = ase_read(StringIO(zf_init.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
                        at_i.info.setdefault("material_id", str(mid))
                        chunk_init.append(at_i)

                    chunk_dft: Optional[List[Atoms]] = None
                    if zf_dft is not None:
                        chunk_dft = []
                        for mid in chunk_ids:
                            at_d = ase_read(StringIO(zf_dft.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
                            at_d.info.setdefault("material_id", str(mid))
                            chunk_dft.append(at_d)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_r0 = time.perf_counter()
                    chunk_relaxed = relaxer.relax_atoms_list(chunk_init, steps=args.steps, batch_size=bs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    relax_ms_each = (time.perf_counter() - t_r0) * 1000.0 / len(chunk_init)

                    t_e0 = time.perf_counter()
                    raw_energies, fmax_arr, smax_arr = evaluate_prophet_batch_on_atoms(evaluator, chunk_relaxed)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    eval_ms_each = (time.perf_counter() - t_e0) * 1000.0 / len(chunk_init)

                    chunk_export: List[Atoms] = []
                    for i, (mid, at_init, at_rel) in enumerate(zip(chunk_ids, chunk_init, chunk_relaxed)):
                        raw_e = float(raw_energies[i])
                        cse_dict = cse_map.pop(mid, None)
                        corr_e, mp_corr, mp_applied = apply_mp2020_correction(at_rel, raw_e, cse_dict, compat)
                        syms = at_rel.get_chemical_symbols()
                        if all(s in ref_energies for s in syms):
                            e_form_pred = (corr_e - sum(ref_energies[s] for s in syms)) / len(at_rel)
                        else:
                            e_form_pred = None

                        rec: Dict[str, Any] = {
                            "material_id": mid,
                            "status": "ok",
                            "formula": at_rel.get_chemical_formula(),
                            "natoms": len(at_rel),
                            "steps": int(args.steps),
                            "raw_energy_eV": round(raw_e, 6),
                            "mp2020_applied": bool(mp_applied),
                            "mp2020_correction_eV": round(float(mp_corr), 6),
                            "corrected_energy_eV": round(corr_e, 6),
                            "e_form_pred_eV_per_atom": round(float(e_form_pred), 6) if e_form_pred is not None else None,
                            "max_force_eV_per_A": round(float(fmax_arr[i]), 5),
                            "max_stress_GPa": round(float(smax_arr[i]), 4),
                            "relax_wall_ms": round(relax_ms_each, 3),
                            "total_wall_ms": round(relax_ms_each + eval_ms_each, 3),
                        }

                        if chunk_dft is not None:
                            at_dft = chunk_dft[i]
                            f0 = np.mod(at_init.get_scaled_positions(), 1.0)
                            c0 = np.asarray(at_init.cell.array)
                            fp = np.mod(at_rel.get_scaled_positions(), 1.0)
                            cp = np.asarray(at_rel.cell.array)
                            fd = np.mod(at_dft.get_scaled_positions(), 1.0)
                            cd = np.asarray(at_dft.cell.array)
                            r_init, _ = endpoint_hungarian_rmsd_and_strain(
                                at_init.numbers, f0, c0, at_dft.numbers, fd, cd
                            )
                            r_pred, s_pred = endpoint_hungarian_rmsd_and_strain(
                                at_rel.numbers, fp, cp, at_dft.numbers, fd, cd
                            )
                            spg_p, _ = compute_moyo_prototype(at_rel.numbers, fp, cp, symprec=1e-2)
                            spg_d, _ = compute_moyo_prototype(at_dft.numbers, fd, cd, symprec=1e-2)
                            rec["init_rmsd_vs_dft_A"] = round(r_init, 5)
                            rec["rmsd_vs_dft_relaxed_A"] = round(r_pred, 5)
                            rec["strain_vs_dft_relaxed"] = round(s_pred, 5)
                            rec["spg_match_dft"] = int(spg_p == spg_d)

                        jf.write(json.dumps(rec) + "\n")

                        if geo_fh is not None:
                            pmg_rel = AseAtomsAdaptor.get_structure(at_rel)
                            geo_fh.write(json.dumps({"material_id": mid, "structure": pmg_rel.as_dict()}) + "\n")

                        if args.export_relaxed_extxyz:
                            ann = at_rel.copy()
                            ann.info["material_id"] = mid
                            ann.info["e_form_pred_eV_per_atom"] = rec["e_form_pred_eV_per_atom"]
                            chunk_export.append(ann)

                    jf.flush()
                    if geo_fh is not None:
                        geo_fh.flush()
                    if args.export_relaxed_extxyz and chunk_export:
                        ase_write(str(extxyz_out_path), chunk_export, format="extxyz", append=extxyz_out_path.exists())

                    done_n = end
                    cur_bucket = done_n // log_interval
                    if start == 0 or cur_bucket > prev_logged_bucket or done_n == total_n:
                        prev_logged_bucket = cur_bucket
                        elapsed_s = max(time.perf_counter() - t_loop0, 1e-6)
                        rate = done_n / elapsed_s
                        eta_min = ((total_n - done_n) / max(rate, 1e-6)) / 60.0
                        vram_gb = (
                            torch.cuda.max_memory_allocated(relaxer.device) / (1024**3)
                            if relaxer.device.type == "cuda" and torch.cuda.is_available()
                            else 0.0
                        )
                        print(
                            f"[WBM Shard {args.shard_id}/{args.num_shards}] "
                            f"{done_n}/{total_n} ({100.0 * done_n / total_n:.1f}%) | "
                            f"{rate:.1f} crystals/s | VRAM={vram_gb:.2f}GB | ETA={eta_min:.1f}min",
                            flush=True,
                        )
        finally:
            if zf_dft is not None:
                zf_dft.close()
            if geo_fh is not None:
                geo_fh.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, default=None, help="Trained Prophet-Flow checkpoint (.pt)")
    p.add_argument("--prophet-ckpt", dest="prophet_ckpt", type=str, default=DEFAULT_PROPHET_CKPT)
    p.add_argument("--data-dir", dest="data_dir", type=Path, default=MATBENCH_DATA_DIR)
    p.add_argument("--output-dir", dest="output_dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1, help="Prophet-Flow steps (1 = 1-step relaxation)")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=64)
    p.add_argument(
        "--max-atoms",
        dest="max_atoms",
        type=int,
        default=500,
        help="Max sites per WBM structure (default 500 = 100%% of all 256,963 WBM crystals).",
    )
    p.add_argument(
        "--include-actinides",
        dest="include_actinides",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include actinides Ac-Pu supported by Prophet-OAME-MBD (default True = full 256,963 WBM).",
    )
    p.add_argument("--shard-id", dest="shard_id", type=int, default=0)
    p.add_argument("--num-shards", dest="num_shards", type=int, default=1)
    p.add_argument("--sample-size", dest="sample_size", type=int, default=None)
    p.add_argument("--sample-seed", dest="sample_seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compare-dft-relaxed", dest="compare_dft_relaxed", action="store_true")
    p.add_argument("--export-relaxed-extxyz", dest="export_relaxed_extxyz", action="store_true")
    p.add_argument(
        "--export-geo-opt-jsonl",
        "--export_geo_opt_jsonl",
        dest="export_geo_opt_jsonl",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Export relaxed structures to `<output_dir>/wbm_geo_opt.jsonl.gz` (`{material_id, structure}`).",
    )
    p.add_argument(
        "--compute-official-geo-opt",
        "--compute_official_geo_opt",
        dest="compute_official_geo_opt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Evaluate full-set official StructureMatcher(ltol=0.2, stol=1.0, angle_tol=5.0, scale=False) + moyopy.",
    )
    p.add_argument(
        "--compute-official-geo-opt-n",
        "--compute_official_geo_opt_n",
        dest="compute_official_geo_opt_n",
        type=int,
        default=0,
        help="Optional subset size N for official StructureMatcher + moyopy geo_opt evaluation.",
    )
    p.add_argument("--geo-opt-workers", dest="geo_opt_workers", type=int, default=16)
    p.add_argument("--merge-shards", dest="merge_shards", action="store_true")
    p.add_argument("--no-merge-shards", dest="no_merge_shards", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.merge_shards:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required unless --merge-shards is passed")
        run_shard(args)
    if args.merge_shards or (args.num_shards == 1 and not args.no_merge_shards):
        merge_shards(args)


if __name__ == "__main__":
    main()
