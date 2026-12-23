#!/usr/bin/env python3
"""Zero-Teacher Autonomous WBM Evaluator for AtomicFlow-F (5-Step Force-Free Flow + Terminal Readout).

Enforced Guarantees:
  1. Verbatim `official_matbench_metrics.py` API calls:
     - `compute_official_mp2020_e_form(raw_energies_eV={...}, relaxed_structs={...}, data_dir=...)["e_form_per_atom"]`,
     - `evaluate_official_wbm_discovery(pd.read_csv(wbm_summary_path), pred_series)`,
     - `evaluate_official_wbm_geo_opt(pred_structs, data_dir=...)`.
  2. Shards zip member names BEFORE decompression, sets `at.info.setdefault("material_id", Path(name).stem)`,
     and uses stratified `--seed` across `wbm-1..5` when `--max-crystals > 0`.
  3. Runs strictly inside `ZeroTeacherFirewall(strict=True)` (`teacher_loaded == False`, `teacher_calls == 0`,
     `teacher_fire_steps == 0`, `total_inference_loaded_params < 62,296,064`), writes `n_steps` & `converged: None`,
     and isolates `--mode posthoc_teacher_compare` in a separate process with OOM-safe sub-batching.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import gzip
from io import StringIO
import json
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")
os.environ.setdefault("RAYON_NUM_THREADS", "8")

import numpy as np
import pandas as pd
import torch
import torch.nn.utils.parametrize as parametrize
from ase import Atoms
from ase.io import read as ase_read

ROOT = Path(os.environ.get("PROPHET_FLOW_ROOT", str(Path(__file__).resolve().parents[1])))
for _p in (ROOT, ROOT / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from prophet_flow.eval.official_matbench_metrics import (
    DEFAULT_MATBENCH_DATA_DIR,
    DEFAULT_WBM_SUMMARY_CSV,
    LEGACY_2023_WBM_SUMMARY_CSV,
    compute_official_mp2020_e_form,
    evaluate_official_wbm_discovery,
    evaluate_official_wbm_geo_opt,
)
from prophet_flow.eval.zero_teacher_firewall import (
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
    max_force_per_graph,
    stress_voigt_inf_gpa,
)
from prophet_flow.models.autonomous_pes_cascade import V50AutonomousCascadeModule
from prophet_flow.models.v51_energy_trunk_asvd import load_autonomous_cascade_any_version

DEFAULT_WBM_INIT_EXTXYZ_ZIP = Path(
    os.environ.get(
        "WBM_INIT_EXTXYZ_ZIP",
        str(Path(os.environ.get("MATBENCH_DATA_DIR", str(DEFAULT_MATBENCH_DATA_DIR))) / "wbm" / "2024-08-04-wbm-initial-atoms.extxyz.zip"),
    )
)


def _is_cuda_oom(exc: BaseException) -> bool:
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, torch.cuda.OutOfMemoryError):
            return True
        msg = f"{type(cur).__name__}: {cur}".lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg or "cublas_status_alloc_failed" in msg:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)


def _load_wbm_initial_atoms_shard(
    extxyz_zip_path: Path,
    shard_id: int,
    num_shards: int,
    supported_z: set[int],
    max_atoms: int = 500,
    max_crystals: int = 0,
    seed: int = 42,
) -> List[Atoms]:
    """Shards zip member names BEFORE decompression; enforces stratified `wbm-1..5` sampling on smoke subsets!"""
    atoms_out: List[Atoms] = []
    with zipfile.ZipFile(extxyz_zip_path, "r") as zf:
        all_names = sorted(n for n in zf.namelist() if n.endswith((".extxyz", ".xyz")))

        if int(max_crystals) > 0 and int(max_crystals) < len(all_names):
            # Stratified sampling across `wbm-1-*` .. `wbm-5-*` difficulty tiers
            by_tier: Dict[str, List[str]] = defaultdict(list)
            for nm in all_names:
                stem = Path(nm).stem
                parts = stem.split("-")
                tier = parts[1] if len(parts) >= 3 and parts[0] == "wbm" else "other"
                by_tier[tier].append(nm)
            rng = np.random.default_rng(int(seed))
            selected: List[str] = []
            tiers = sorted(by_tier.keys())
            for ti, tk in enumerate(tiers):
                pool = by_tier[tk]
                k_take = int(round(float(max_crystals) * len(pool) / max(len(all_names), 1)))
                if ti == len(tiers) - 1:
                    k_take = max(0, int(max_crystals) - len(selected))
                k_take = min(len(pool), max(0, k_take))
                if k_take > 0:
                    chosen_idx = sorted(int(x) for x in rng.choice(len(pool), size=k_take, replace=False))
                    selected.extend(pool[i] for i in chosen_idx)
            all_names = sorted(selected[: int(max_crystals)])

        shard_names = [nm for idx, nm in enumerate(all_names) if (idx % int(num_shards)) == int(shard_id)]
        for name in shard_names:
            stem_mid = Path(name).stem
            text = zf.read(name).decode("utf-8")
            parsed = list(ase_read(StringIO(text), index=":", format="extxyz"))
            for sub_i, at in enumerate(parsed):
                mid = stem_mid if len(parsed) == 1 else f"{stem_mid}_{sub_i}"
                at.info.setdefault("material_id", str(mid))
                if len(at) == 0 or len(at) > int(max_atoms):
                    continue
                if not all(int(z) in supported_z for z in at.get_atomic_numbers()):
                    continue
                atoms_out.append(at)
    return atoms_out


def _split_by_max_atoms(atoms_list: Sequence[Atoms], batch_size: int = 48, max_batch_atoms: int = 2048) -> List[List[Atoms]]:
    batches: List[List[Atoms]] = []
    cur: List[Atoms] = []
    cur_n = 0
    for at in atoms_list:
        n = len(at)
        if cur and (len(cur) >= batch_size or cur_n + n > max_batch_atoms):
            batches.append(cur)
            cur = []
            cur_n = 0
        cur.append(at)
        cur_n += n
    if cur:
        batches.append(cur)
    return batches


def _autonomous_relax_and_score_chunk(
    cascade: Any,
    chunk: Sequence[Atoms],
    device: torch.device,
) -> List[Dict[str, Any]]:
    if not chunk:
        return []
    z_list, frac_list, cell_list, batch_list, counts = [], [], [], [], []
    for b_idx, at in enumerate(chunk):
        n = len(at)
        counts.append(n)
        z_list.append(torch.from_numpy(np.asarray(at.get_atomic_numbers(), dtype=np.int64)))
        frac_list.append(torch.from_numpy(np.asarray(at.get_scaled_positions(wrap=True), dtype=np.float32)))
        cell_list.append(torch.from_numpy(np.asarray(at.cell.array, dtype=np.float32)))
        batch_list.append(torch.full((n,), b_idx, dtype=torch.long))

    z_cat = torch.cat(z_list, dim=0).to(device)
    sp = cascade.pes_model.map_atomic_numbers(z_cat)
    fc = torch.cat(frac_list, dim=0).to(device=device, dtype=torch.float32)
    cl = torch.stack(cell_list, dim=0).to(device=device, dtype=torch.float32)
    bt = torch.cat(batch_list, dim=0).to(device=device, dtype=torch.long)
    B = len(chunk)

    with torch.inference_mode(), parametrize.cached():
        res = cascade.relax_and_readout_batch(species=sp, frac_coords=fc, cell=cl, batch=bt, enable_dft_corrector=None)
        assert int(res["teacher_fire_steps"]) == 0 and int(res["teacher_calls"]) == 0
        fmax_b = max_force_per_graph(res["pred_forces_terminal"], bt, B).cpu().numpy()
        smax_b = stress_voigt_inf_gpa(res["pred_stress_terminal"]).cpu().numpy()
        raw_e_np = res["raw_energy_eV"].cpu().numpy()  # Exact FP64!
        e_pa_np = res["energy_per_atom"].cpu().numpy()  # Exact FP64!
        frac_np = res["frac_relaxed"].cpu().numpy()
        cell_np = res["cell_relaxed"].cpu().numpy()

    rows: List[Dict[str, Any]] = []
    off = 0
    for b_idx, at in enumerate(chunk):
        n = counts[b_idx]
        mid = str(at.info["material_id"])
        f_sub = frac_np[off : off + n]
        c_sub = cell_np[b_idx]
        off += n
        rows.append(
            {
                "material_id": mid,
                "num_atoms": int(n),
                "atomic_numbers": [int(z) for z in at.get_atomic_numbers()],
                "frac_relaxed": f_sub.tolist(),
                "cell_relaxed": c_sub.tolist(),
                "raw_energy_eV": float(raw_e_np[b_idx]),
                "raw_energy_per_atom_eV": float(e_pa_np[b_idx]),
                "student_fmax_eV_A": float(fmax_b[b_idx]),
                "student_smax_GPa": float(smax_b[b_idx]),
                "n_steps": int(getattr(cascade, "macro_steps", 2) + getattr(cascade, "micro_steps", 3)),
                "converged": None,
                "teacher_loaded": False,
                "teacher_calls": 0,
                "teacher_fire_steps": 0,
            }
        )
    return rows


def _eval_chunk_with_oom_retry(
    cascade: Any,
    chunk: Sequence[Atoms],
    device: torch.device,
) -> List[Dict[str, Any]]:
    oom = False
    try:
        return _autonomous_relax_and_score_chunk(cascade, chunk, device)
    except BaseException as exc:
        if not _is_cuda_oom(exc) or len(chunk) <= 1:
            raise
        traceback.clear_frames(exc.__traceback__)
        oom = True
    if oom:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        mid = len(chunk) // 2
        return _eval_chunk_with_oom_retry(cascade, chunk[:mid], device) + _eval_chunk_with_oom_retry(cascade, chunk[mid:], device)
    raise RuntimeError("Unreachable")


def run_autonomous_shard(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = out_dir / f"wbm_v50_shard_{args.shard_id:02d}_of_{args.num_shards:02d}.jsonl.gz"

    dev = torch.device(args.device)
    if dev.type == "cuda" and dev.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(dev)

    with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
        cascade = load_autonomous_cascade_any_version(
            bundle_or_path=args.autonomous_bundle,
            device=dev,
            max_total_params=V50_EXACT_TEACHER_PARAM_CEILING,
        )
        cascade.eval()
        cascade.requires_grad_(False)
        attestation = fw.build_attestation(
            modules=[cascade],
            extra_shared_tensors=cascade.base_trunk_tensors.values(),
            loaded_ckpt_paths=[args.autonomous_bundle],
            max_params=V50_EXACT_TEACHER_PARAM_CEILING,
        )

        supported_z = set(int(z) for z in cascade.pes_model.atomic_numbers)
        atoms_shard = _load_wbm_initial_atoms_shard(
            Path(args.wbm_init_zip),
            shard_id=int(args.shard_id),
            num_shards=int(args.num_shards),
            supported_z=supported_z,
            max_atoms=int(args.max_atoms),
            max_crystals=int(args.max_crystals),
            seed=int(args.seed),
        )
        batches = _split_by_max_atoms(atoms_shard, batch_size=int(args.batch_size), max_batch_atoms=int(args.max_batch_atoms))

        done_ids: set[str] = set()
        existing_rows: List[str] = []
        if args.resume and shard_jsonl.is_file():
            with gzip.open(shard_jsonl, "rt", encoding="utf-8") as gf:
                for line in gf:
                    if line.strip():
                        obj = json.loads(line)
                        done_ids.add(str(obj["material_id"]))
                        existing_rows.append(line if line.endswith("\n") else line + "\n")

        t0 = time.perf_counter()
        n_done = len(done_ids)
        tmp_out = out_dir / f".{shard_jsonl.name}.tmp.{os.getpid()}"
        with gzip.open(tmp_out, "wt", encoding="utf-8") as out_f:
            for old_l in existing_rows:
                out_f.write(old_l)

            for b_i, sub_b in enumerate(batches):
                todo = [at for at in sub_b if str(at.info["material_id"]) not in done_ids]
                if not todo:
                    continue
                if b_i % 50 == 0:
                    fw.assert_clean()
                recs = _eval_chunk_with_oom_retry(cascade, todo, dev)
                for r in recs:
                    out_f.write(json.dumps(r) + "\n")
                n_done += len(recs)
                if b_i % 25 == 0 or b_i + 1 == len(batches):
                    dt = time.perf_counter() - t0
                    ms_c = (dt * 1000.0) / max(n_done - len(done_ids), 1)
                    print(
                        f"[AtomicFlow WBM Autonomous Shard {args.shard_id}/{args.num_shards}] "
                        f"{n_done}/{len(atoms_shard)} crystals ({ms_c:.2f} ms/cryst, 0 Teacher)",
                        flush=True,
                    )

        fw.assert_clean()
        os.replace(tmp_out, shard_jsonl)
        att_file = out_dir / f"zero_teacher_attestation_shard_{args.shard_id:02d}.json"
        _atomic_write_text(att_file, json.dumps(attestation, indent=2) + "\n")


def merge_autonomous_shards_and_score(args: argparse.Namespace) -> None:
    from pymatgen.core import Structure as PmgStructure

    out_dir = Path(args.output_dir)
    shard_files = sorted(out_dir.glob(f"wbm_v50_shard_*_of_{args.num_shards:02d}.jsonl.gz"))
    if len(shard_files) != int(args.num_shards):
        raise FileNotFoundError(f"Expected {args.num_shards} shard files in {out_dir}, found {len(shard_files)}")

    by_mid: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        with gzip.open(sf, "rt", encoding="utf-8") as gf:
            for line in gf:
                if line.strip():
                    r = json.loads(line)
                    if r.get("teacher_loaded", True) or int(r.get("teacher_calls", 1)) != 0 or int(r.get("teacher_fire_steps", 1)) != 0:
                        raise RuntimeError(f"ZERO-TEACHER VIOLATION in shard record {r.get('material_id')}")
                    by_mid[str(r["material_id"])] = r

    records = [by_mid[k] for k in sorted(by_mid.keys())]
    is_smoke = int(args.max_crystals) > 0
    if not is_smoke and len(records) < 256_960:
        raise RuntimeError(f"Incomplete WBM shard merge: {len(records)} < 256,960 (official WBM = 256,963)!")

    raw_e_map = {r["material_id"]: float(r["raw_energy_eV"]) for r in records}
    struct_map = {
        r["material_id"]: PmgStructure(r["cell_relaxed"], r["atomic_numbers"], r["frac_relaxed"], coords_are_cartesian=False)
        for r in records
    }

    data_dir = Path(args.matbench_data_dir)
    wbm_summary_csv = data_dir / "wbm" / DEFAULT_WBM_SUMMARY_CSV.name
    if not wbm_summary_csv.is_file():
        wbm_summary_csv = DEFAULT_WBM_SUMMARY_CSV
    df_wbm_v131 = pd.read_csv(wbm_summary_csv)
    df_ef = compute_official_mp2020_e_form(
        raw_energies_eV=raw_e_map,
        relaxed_structs=struct_map,
        data_dir=data_dir,
        df_wbm_summary=df_wbm_v131,
    )
    e_form_series = df_ef["e_form_per_atom"]

    mids = [r["material_id"] for r in records]
    pred_df = pd.DataFrame(
        {
            "material_id": mids,
            "e_form_per_atom_v50_autonomous": [float(e_form_series.get(m, np.nan)) for m in mids],
            "raw_energy_eV": [float(r["raw_energy_eV"]) for r in records],
            "student_fmax_eV_A": [float(r["student_fmax_eV_A"]) for r in records],
            "student_smax_GPa": [float(r["student_smax_GPa"]) for r in records],
        }
    )
    pred_csv = out_dir / "wbm_predictions_merged.csv.gz"
    tmp_csv = out_dir / f".{pred_csv.name}.tmp.{os.getpid()}"
    pred_df.to_csv(tmp_csv, index=False, compression="gzip")
    os.replace(tmp_csv, pred_csv)

    geo_jsonl = out_dir / "wbm_geo_opt.jsonl.gz"
    tmp_geo = out_dir / f".{geo_jsonl.name}.tmp.{os.getpid()}"
    b_hdr = (
        torch.load(args.autonomous_bundle, map_location="cpu", weights_only=True)
        if Path(args.autonomous_bundle).is_file()
        else {}
    )
    _macro_steps = int(b_hdr.get("macro_steps", 2))
    _micro_steps = int(b_hdr.get("micro_steps", 3))
    _n_steps = _macro_steps + _micro_steps
    with gzip.open(tmp_geo, "wt", encoding="utf-8") as gf:
        for m in mids:
            gf.write(
                json.dumps(
                    {
                        "material_id": m,
                        "structure": struct_map[m].as_dict(),
                        "n_steps": _n_steps,
                        "converged": None,
                    }
                )
                + "\n"
            )
    os.replace(tmp_geo, geo_jsonl)

    pred_s_indexed = pred_df.set_index("material_id")["e_form_per_atom_v50_autonomous"]
    disc_v131 = evaluate_official_wbm_discovery(df_wbm_v131, pred_s_indexed)
    legacy_summary_csv = data_dir / "wbm" / LEGACY_2023_WBM_SUMMARY_CSV.name
    if not legacy_summary_csv.is_file():
        legacy_summary_csv = LEGACY_2023_WBM_SUMMARY_CSV
    disc_leg = (
        evaluate_official_wbm_discovery(pd.read_csv(legacy_summary_csv), pred_s_indexed)
        if Path(legacy_summary_csv).is_file()
        else None
    )
    geo_metrics = evaluate_official_wbm_geo_opt(struct_map, data_dir=data_dir)

    att_files = sorted(out_dir.glob("zero_teacher_attestation_shard_*.json"))
    att_0 = json.loads(att_files[0].read_text(encoding="utf-8")) if att_files else {}
    is_v51 = str(b_hdr.get("format_version", "")) == "v5.1_energy_trunk_first_bundle"
    ver_tag = "V5.1" if is_v51 else "V5.0"
    scorer_ver = "v5.1.0-mbd-v1.4.0-zero-teacher-10l-asvd" if is_v51 else "v5.0.0-mbd-v1.4.0-zero-teacher"

    official_payload = {
        "track": f"Open / OSCD (AtomicFlow {ver_tag} 100% Zero-Teacher Autonomous Flagship, <62.30M)",
        "scorer_version": scorer_ver,
        "pure_student_compliance": {
            "is_pure_student": True,
            "is_autonomous_zero_teacher_student": True,
            "autonomous_bundle": str(Path(args.autonomous_bundle).resolve()),
            "macro_steps": _macro_steps,
            "micro_steps": _micro_steps,
            "n_steps": _n_steps,
            "converged": None,
            "pes_terminal_passes": 1,
            "total_student_forward_passes": _n_steps + 1,
            "autograd_passes_at_inference": 0,
            "teacher_loaded": False,
            "teacher_calls": 0,
            "teacher_fire_steps": 0,
            "teacher_role": "none_100pct_autonomous_student_relax_and_readout",
        },
        "zero_teacher_compliance": att_0,
        "reference_dataset": disc_v131["reference_info"],
        "predictions_source": str(pred_csv),
        "geo_opt_structures_jsonl": str(geo_jsonl),
        "n_evaluated": len(records),
        "discovery": disc_v131,
        "discovery_legacy_2023": disc_leg,
        "geo_opt": geo_metrics,
        "diagnostics": {
            "residual_student_fmax_median_eV_A": round(float(np.median(pred_df["student_fmax_eV_A"])), 5),
            "residual_student_smax_median_GPa": round(float(np.median(pred_df["student_smax_GPa"])), 5),
        },
    }

    target_name = "smoke_wbm_subset_metrics.json" if is_smoke else "official_matbench_leaderboard_metrics.json"
    _atomic_write_text(out_dir / target_name, json.dumps(official_payload, indent=2) + "\n")
    print(
        f"[{ver_tag} Autonomous WBM Scored -> {out_dir / target_name}] "
        f"Uniq F1={disc_v131['uniq_protos']['F1']:.6f} | Full F1={disc_v131['full_test_set']['F1']:.6f} | "
        f"RMSD_AUC={geo_metrics.get('rmsd_auc', -1):.6f}",
        flush=True,
    )


def run_posthoc_teacher_comparison(args: argparse.Namespace) -> None:
    """Isolated Phase-B diagnostic comparing V5.0 self-readout vs 10L Prophet SP on identical V5.0 geometries."""
    from pymatgen.core import Structure as PmgStructure
    from prophet_flow.data.batched_prophet_fire import BatchedProphetEvaluator

    out_dir = Path(args.output_dir)
    pred_csv = out_dir / "wbm_predictions_merged.csv.gz"
    geo_jsonl = out_dir / "wbm_geo_opt.jsonl.gz"
    if not (pred_csv.is_file() and geo_jsonl.is_file()):
        raise FileNotFoundError(f"Phase-A autonomous artifacts missing in {out_dir}; run --mode autonomous first!")

    df_self = pd.read_csv(pred_csv)
    mids: List[str] = []
    pmg_structs: List[PmgStructure] = []
    with gzip.open(geo_jsonl, "rt", encoding="utf-8") as gf:
        for line in gf:
            if line.strip():
                obj = json.loads(line)
                mids.append(str(obj["material_id"]))
                pmg_structs.append(PmgStructure.from_dict(obj["structure"]))

    evaluator = BatchedProphetEvaluator(device=args.device)
    dev = evaluator.device

    def _eval_teach_chunk(sub_s: Sequence[PmgStructure]) -> List[float]:
        oom = False
        try:
            sp_l, pos_l, cell_l, b_l, n_l = [], [], [], [], []
            for bi, st in enumerate(sub_s):
                z = np.asarray([site.specie.Z for site in st], dtype=np.int64)
                n = len(z)
                sp_l.append(torch.from_numpy(evaluator.z_to_species_np(z)))
                pos_l.append(torch.from_numpy(np.asarray(st.cart_coords, dtype=np.float32)))
                cell_l.append(torch.from_numpy(np.asarray(st.lattice.matrix, dtype=np.float32)))
                b_l.append(torch.full((n,), bi, dtype=torch.long))
                n_l.append(n)
            e_tot, _, _, _ = evaluator.evaluate(
                torch.cat(sp_l).to(dev),
                torch.cat(pos_l).to(dev),
                torch.stack(cell_l).to(dev),
                torch.cat(b_l).to(dev),
                torch.tensor(n_l, dtype=torch.long, device=dev),
            )
            return [float(x) for x in e_tot.detach().cpu().numpy()]
        except BaseException as exc:
            if not _is_cuda_oom(exc) or len(sub_s) <= 1:
                raise
            oom = True
        if oom:
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            mid_i = len(sub_s) // 2
            return _eval_teach_chunk(sub_s[:mid_i]) + _eval_teach_chunk(sub_s[mid_i:])
        raise RuntimeError("Unreachable")

    raw_e_teach_map: Dict[str, float] = {}
    struct_map = {m: st for m, st in zip(mids, pmg_structs)}
    cur_m: List[str] = []
    cur_s: List[PmgStructure] = []
    cur_atoms = 0
    for m, st in zip(mids, pmg_structs):
        na = len(st)
        if cur_s and (len(cur_s) >= 48 or cur_atoms + na > 2048):
            for mm, ee in zip(cur_m, _eval_teach_chunk(cur_s)):
                raw_e_teach_map[mm] = ee
            cur_m, cur_s, cur_atoms = [], [], 0
        cur_m.append(m)
        cur_s.append(st)
        cur_atoms += na
    if cur_s:
        for mm, ee in zip(cur_m, _eval_teach_chunk(cur_s)):
            raw_e_teach_map[mm] = ee

    wbm_summary_csv = Path(args.matbench_data_dir) / "wbm" / DEFAULT_WBM_SUMMARY_CSV.name
    if not wbm_summary_csv.is_file():
        wbm_summary_csv = DEFAULT_WBM_SUMMARY_CSV
    df_wbm_v131 = pd.read_csv(wbm_summary_csv)
    df_ef_teach = compute_official_mp2020_e_form(
        raw_energies_eV=raw_e_teach_map,
        relaxed_structs=struct_map,
        data_dir=Path(args.matbench_data_dir),
        df_wbm_summary=df_wbm_v131,
    )
    ef_teach = df_ef_teach["e_form_per_atom"]
    disc_teach = evaluate_official_wbm_discovery(df_wbm_v131, ef_teach)

    s_self = df_self.set_index("material_id")["e_form_per_atom_v50_autonomous"]
    disc_self = evaluate_official_wbm_discovery(df_wbm_v131, s_self)

    common = s_self.index.intersection(ef_teach.index)
    diff_mev = (s_self.loc[common] - ef_teach.loc[common]).dropna().to_numpy(dtype=np.float64) * 1000.0
    audit = {
        "note": "INTERNAL DIAGNOSTIC ONLY: Phase-B comparison on identical V5.0-relaxed structures (never mutates Phase-A official metrics).",
        "n_compared": int(len(diff_mev)),
        "v50_autonomous_uniq_F1": disc_self["uniq_protos"]["F1"],
        "teacher_sp_on_v50_geo_uniq_F1": disc_teach["uniq_protos"]["F1"],
        "delta_uniq_F1_self_minus_teacher": float(disc_self["uniq_protos"]["F1"] - disc_teach["uniq_protos"]["F1"]),
        "v50_autonomous_uniq_MAE": disc_self["uniq_protos"]["MAE"],
        "teacher_sp_on_v50_geo_uniq_MAE": disc_teach["uniq_protos"]["MAE"],
        "self_vs_teacher_eform_mae_meV": float(np.mean(np.abs(diff_mev))),
        "self_vs_teacher_eform_p95_meV": float(np.percentile(np.abs(diff_mev), 95.0)),
        "self_vs_teacher_eform_bias_meV": float(np.mean(diff_mev)),
    }
    audit_txt = json.dumps(audit, indent=2) + "\n"
    _atomic_write_text(out_dir / "diagnostic_self_vs_teacher_readout_audit.json", audit_txt)
    _atomic_write_text(out_dir / "posthoc_teacher_comparison.json", audit_txt)
    print("[V5.0 Phase-B Self-vs-Teacher Audit]:", json.dumps(audit, indent=2), flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["autonomous", "posthoc_teacher_compare"], default="autonomous")
    ap.add_argument("--autonomous-bundle", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--wbm-init-zip", type=str, default=str(DEFAULT_WBM_INIT_EXTXYZ_ZIP))
    ap.add_argument("--matbench-data-dir", type=str, default=str(DEFAULT_MATBENCH_DATA_DIR))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-batch-atoms", type=int, default=2048)
    ap.add_argument("--max-atoms", type=int, default=500)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--no-merge-shards", action="store_true")
    ap.add_argument("--max-crystals", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "posthoc_teacher_compare":
        run_posthoc_teacher_comparison(args)
        return
    if args.merge_shards:
        merge_autonomous_shards_and_score(args)
        return
    run_autonomous_shard(args)
    if not args.no_merge_shards and int(args.num_shards) == 1:
        merge_autonomous_shards_and_score(args)


if __name__ == "__main__":
    main()
