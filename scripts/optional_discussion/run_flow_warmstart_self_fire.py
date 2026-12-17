#!/usr/bin/env python3
"""
[OPEN DISCUSSION / NON-PRIMARY PARADIGM]
AtomicFlow-F (V5.3c Single Checkpoint, 62,248,732 params, 0 Teacher Calls)
Optional Flow Warm-Start (2 Macro + 3 Micro) + Continuous-Batched GPU Self-PES
FIRE Refinement (ASE FrechetCellFilter + FIRE) across Full 256,963 WBM Test Set.

NOTE: Pure 6-step force-free flow relaxation (0 FIRE steps, 0 autograd passes)
is the primary paradigm of AtomicFlow-F. This script is provided strictly as an
open-ended scientific discussion exploring the upper-bound accuracy attainable
when the same single checkpoint's conservative force head (F = -dE/dr) is
optionally used for brief post-flow FIRE polishing (~18.1 steps mean, 0 teacher).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
REPO_ROOT = Path(__file__).resolve().parents[2]
PROPHET_VENDOR = REPO_ROOT / "third_party" / "prophet"
os.environ.setdefault("MBD_CACHE_DIR", str(REPO_ROOT / "data" / "mbd_cache"))

import argparse
import gc
import gzip
import importlib.metadata
import json
import math
import multiprocessing as mp
import time
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FORBIDDEN_OUT_TOKENS = (
    "model_vault",
    "checkpoints",
    "matbench_submission",
)

for _p in (REPO_ROOT, PROPHET_VENDOR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EXPECT_L1C_LOCK_SHA256 = "98aee6948f9f6d8739ac9e9852b89a08170df06d4c25eebeea4414589ca1885c"
OFFICIAL_L1C_KAPPA_SRME = 0.087567  # L1c official PhononDB-103 (EFS_G conservative PES, 0/103 imaginary)
FULL_WBM_COUNT = 256963
DEFAULT_BUNDLE = str(REPO_ROOT / "checkpoints" / "autonomous_champion.pt")
DEFAULT_FLOW_GEO = str(REPO_ROOT / "wbm_eval_out" / "wbm_geo_opt.jsonl.gz")
DEFAULT_FLOW_PRED = str(REPO_ROOT / "wbm_eval_out" / "wbm_predictions_merged.csv.gz")
DEFAULT_WBM_CSE = str(
    Path(os.environ["MBD_CACHE_DIR"]) / "wbm" / "2022-10-19-wbm-computed-structure-entries.jsonl.gz"
)
DEFAULT_ASE_REF_DIR = str(REPO_ROOT / "wbm_self_fire_ase_ref")


class _UnexpectedUnbatchedCalcError(RuntimeError):
    """Raised if ASE ever bypasses injected batch results; must NEVER be swallowed."""


def _assert_isolated_out_dir(out_dir: str | Path) -> Path:
    resolved = Path(out_dir).resolve()
    s = str(resolved)
    for tok in FORBIDDEN_OUT_TOKENS:
        if f"/{tok}" in s or s.endswith(tok):
            raise RuntimeError(f"[ISOLATION ABORT] Refusing to write into protected path ({tok!r}): {s}")
    return resolved


def _cell_min_height(cell: np.ndarray) -> float:
    vol = abs(float(np.linalg.det(cell)))
    if not math.isfinite(vol) or vol <= 0.0:
        return 0.0
    cross_norms = np.linalg.norm(
        np.cross(np.roll(cell, 1, axis=0), np.roll(cell, 2, axis=0)), axis=1
    )
    heights = vol / np.maximum(cross_norms, 1e-12)
    return float(np.min(heights))


def _is_structure_physically_sane(
    atoms: Any,
    max_vol_ratio: float = 5.0,
    ref_vol: float | None = None,
    ref_min_h: float | None = None,
) -> bool:
    """Fast every-step sanity guard: finite coords/cell, volume ratio, relative triclinic height, min_dist >= 0.40 A."""
    cell = atoms.get_cell().array
    if not np.all(np.isfinite(cell)):
        return False
    vol = abs(float(np.linalg.det(cell)))
    if not math.isfinite(vol) or vol < 1.0:
        return False
    if ref_vol is not None and ref_vol > 1.0:
        if vol > ref_vol * max_vol_ratio or vol < ref_vol / max_vol_ratio:
            return False
    # [P0-1] Relative face-height floor protects valid skew primitive triclinic cells while stopping shear collapse
    h_floor = max(0.25, min(1.0, 0.5 * ref_min_h)) if (ref_min_h is not None and ref_min_h > 0.0) else 1.0
    if _cell_min_height(cell) < h_floor:
        return False
    pos = atoms.get_positions()
    if not np.all(np.isfinite(pos)):
        return False
    if len(atoms) >= 2:
        dists = atoms.get_all_distances(mic=True)
        np.fill_diagonal(dists, np.inf)
        if float(np.min(dists)) < 0.40:
            return False
    return True


def _compute_fmax(forces: np.ndarray) -> float:
    if forces.size == 0:
        return 0.0
    norms = np.linalg.norm(forces, axis=1)
    return float(np.max(norms)) if np.all(np.isfinite(norms)) else float("inf")


def _estimate_edges(atoms: Any, r_cut: float = 7.0) -> int:
    n = len(atoms)
    vol = max(abs(float(atoms.get_volume())), 1.0)
    rho = n / vol
    exp_deg = (4.0 / 3.0) * math.pi * (r_cut**3) * rho
    return max(int(math.ceil(n * max(exp_deg, 1.0) * 1.25)), n)


def _make_injected_calculator_cls() -> type:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.stress import full_3x3_to_voigt_6_stress

    class _InjectedBatchCalculator(Calculator):
        """Zero-compute ASE Calculator fed by batched GPU AtomicFlowCalculator._forward_batch_conservative."""

        implemented_properties = ["energy", "free_energy", "forces", "stress"]

        def inject(self, atoms: Any, energy_ev: float, forces_np: np.ndarray, stress_3x3: np.ndarray) -> None:
            self.atoms = atoms.copy()
            self.results = {
                "energy": float(energy_ev),
                "free_energy": float(energy_ev),
                "forces": np.asarray(forces_np, dtype=np.float64),
                "stress": full_3x3_to_voigt_6_stress(np.asarray(stress_3x3, dtype=np.float64)),
            }

        def calculate(self, atoms=None, properties=None, system_changes=all_changes) -> None:
            raise _UnexpectedUnbatchedCalcError(
                "Unexpected unbatched calculate() call on _InjectedBatchCalculator! "
                "Batch result must be injected before querying ASE properties."
            )

    return _InjectedBatchCalculator


@dataclass
class _RelaxSlot:
    material_id: str
    atoms: Any
    calc: Any
    fcf: Any
    opt: Any
    ref_vol: float
    ref_min_h: float
    init_struct_dict: dict[str, Any]
    flow_fallback_e: float
    step: int = 0
    last_good: dict[str, Any] | None = None


def _eval_subbatch_with_oom_bisect(
    gpu_calc: Any, atoms_list: list[Any]
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Evaluate heterogeneous list of Atoms in one batched GPU conservative pass; bisect on OOM, survive single-crystal failure."""
    import torch
    from prophet_flow.calculator import _is_cuda_oom

    if not atoms_list:
        return np.zeros((0,), dtype=np.float64), [], np.zeros((0, 3, 3), dtype=np.float64)

    hit_oom = False
    try:
        e_arr, f_list, s_arr, _ = gpu_calc._forward_batch_conservative(atoms_list)
        return e_arr, f_list, s_arr
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "ZeroTeacherFirewall" in msg or "SHA-256" in msg:
            raise
        if len(atoms_list) == 1:
            print(f"[WARN] Single-crystal forward_conservative error (N={len(atoms_list[0])}): {exc}", flush=True)
            traceback.clear_frames(exc.__traceback__)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n0 = len(atoms_list[0])
            return (
                np.array([np.nan], dtype=np.float64),
                [np.full((n0, 3), np.nan, dtype=np.float64)],
                np.full((1, 3, 3), np.nan, dtype=np.float64),
            )
        if not _is_cuda_oom(exc):
            # Bisect on non-OOM runtime error too so one bad crystal never poisons a 128-crystal batch
            pass
        traceback.clear_frames(exc.__traceback__)
        hit_oom = True

    assert hit_oom
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mid = len(atoms_list) // 2
    e1, f1, s1 = _eval_subbatch_with_oom_bisect(gpu_calc, atoms_list[:mid])
    e2, f2, s2 = _eval_subbatch_with_oom_bisect(gpu_calc, atoms_list[mid:])
    return np.concatenate([e1, e2], axis=0), f1 + f2, np.concatenate([s1, s2], axis=0)


def _eval_active_proactively_chunked(
    gpu_calc: Any,
    active: list[_RelaxSlot],
    max_atoms: int,
    max_edges: int,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Proactively split active list into VRAM-safe sub-chunks before GPU evaluation (never triggers OOM on neighbor GPU)."""
    e_parts: list[np.ndarray] = []
    f_all: list[np.ndarray] = []
    s_parts: list[np.ndarray] = []
    edge_cap = int(1.20 * max_edges)

    cur_atoms_list: list[Any] = []
    cur_n = 0
    cur_e = 0
    for slot in active:
        n_at = len(slot.atoms)
        est_e = _estimate_edges(slot.atoms)
        if cur_atoms_list and (cur_n + n_at > max_atoms or cur_e + est_e > edge_cap):
            e_p, f_p, s_p = _eval_subbatch_with_oom_bisect(gpu_calc, cur_atoms_list)
            e_parts.append(e_p)
            f_all.extend(f_p)
            s_parts.append(s_p)
            cur_atoms_list = []
            cur_n = 0
            cur_e = 0
        cur_atoms_list.append(slot.atoms)
        cur_n += n_at
        cur_e += est_e

    if cur_atoms_list:
        e_p, f_p, s_p = _eval_subbatch_with_oom_bisect(gpu_calc, cur_atoms_list)
        e_parts.append(e_p)
        f_all.extend(f_p)
        s_parts.append(s_p)

    return np.concatenate(e_parts, axis=0), f_all, np.concatenate(s_parts, axis=0)


def _retire_record(slot: _RelaxSlot, diverged: bool, fmax_tol: float) -> dict[str, Any]:
    from pymatgen.io.ase import AseAtomsAdaptor

    if slot.last_good is not None:
        st_dict = AseAtomsAdaptor.get_structure(slot.last_good["atoms"]).as_dict()
        return {
            "material_id": slot.material_id,
            "structure": st_dict,
            "raw_energy_eV": float(slot.last_good["raw_energy_eV"]),
            "steps_used": int(slot.last_good["steps_used"]),
            "atom_fmax_eV_A": float(slot.last_good["atom_fmax_eV_A"]),
            "fcf_fmax_eV_A": float(slot.last_good["fcf_fmax_eV_A"]),
            "converged": bool((slot.last_good["fcf_fmax_eV_A"] <= fmax_tol) and not diverged),
            "diverged": bool(diverged),
        }
    # [P0-3] Guaranteed finite Flow fallback at Step 0 (never drops a valid V5.3c prediction to NaN)
    return {
        "material_id": slot.material_id,
        "structure": slot.init_struct_dict,
        "raw_energy_eV": float(slot.flow_fallback_e),
        "steps_used": 0,
        "atom_fmax_eV_A": float("inf"),
        "fcf_fmax_eV_A": float("inf"),
        "converged": False,
        "diverged": True,
    }


def relax_stream_batched(
    items: list[tuple[str, dict[str, Any], float]],
    gpu_calc: Any,
    fmax_tol: float,
    max_steps: int,
    max_active_crystals: int,
    max_active_atoms: int,
    max_active_edges: int,
    on_retire: Any,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Continuous dynamic-slot batched relaxation using exact ASE FrechetCellFilter + FIRE(maxstep=0.20)."""
    import inspect
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    _fire_step_takes_f = len(inspect.signature(FIRE.step).parameters) >= 2
    InjectedCalc = _make_injected_calculator_cls()
    queue = deque(items)
    active: list[_RelaxSlot] = []

    t0 = time.perf_counter()
    n_done = 0
    n_conv = 0
    n_div = 0
    total_steps_sum = 0
    n_gpu_batches = 0
    n_total = len(items)

    def _refill() -> None:
        cur_atoms = sum(len(s.atoms) for s in active)
        cur_edges = sum(_estimate_edges(s.atoms) for s in active)
        while queue and len(active) < max_active_crystals:
            mid, st_dict, fb_e = queue[0]
            n_at = len(st_dict["sites"])
            if active and (cur_atoms + n_at > max_active_atoms):
                break
            atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(st_dict))
            est_e = _estimate_edges(atoms)
            if active and (cur_edges + est_e > max_active_edges):
                break
            queue.popleft()
            ref_vol = abs(float(atoms.get_volume()))
            ref_min_h = _cell_min_height(atoms.get_cell().array)
            ic = InjectedCalc()
            atoms.calc = ic
            fcf = FrechetCellFilter(atoms)
            opt = FIRE(fcf, maxstep=0.20, logfile=None)
            slot = _RelaxSlot(
                material_id=mid,
                atoms=atoms,
                calc=ic,
                fcf=fcf,
                opt=opt,
                ref_vol=ref_vol,
                ref_min_h=ref_min_h,
                init_struct_dict=st_dict,
                flow_fallback_e=float(fb_e),
                step=0,
                last_good=None,
            )
            active.append(slot)
            cur_atoms += n_at
            cur_edges += est_e

    _refill()
    while active:
        e_arr, f_list, s_arr = _eval_active_proactively_chunked(
            gpu_calc, active, max_atoms=max_active_atoms, max_edges=max_active_edges
        )
        n_gpu_batches += 1

        next_active: list[_RelaxSlot] = []
        for idx, slot in enumerate(active):
            e_i = float(e_arr[idx])
            f_i = f_list[idx]
            st_i = s_arr[idx]

            # [P0-1/P0-3] Always save finite Step-0 energy before deciding whether Step 0 can safely step
            if slot.step == 0 and math.isfinite(e_i):
                slot.last_good = {
                    "atoms": slot.atoms.copy(),
                    "raw_energy_eV": e_i,
                    "atom_fmax_eV_A": float("inf"),
                    "fcf_fmax_eV_A": float("inf"),
                    "steps_used": 0,
                }

            # [P1-2] Geometry sanity was already checked right after opt.step() for step > 0; check once at step == 0
            geom_ok = True if slot.step > 0 else _is_structure_physically_sane(
                slot.atoms, ref_vol=slot.ref_vol, ref_min_h=slot.ref_min_h
            )
            finite_ok = (
                math.isfinite(e_i)
                and bool(np.all(np.isfinite(f_i)))
                and bool(np.all(np.isfinite(st_i)))
            )
            if not (finite_ok and geom_ok):
                rec = _retire_record(slot, diverged=True, fmax_tol=fmax_tol)
                on_retire(rec)
                n_done += 1
                n_div += 1
                total_steps_sum += int(rec["steps_used"])
                continue

            slot.calc.inject(slot.atoms, e_i, f_i, st_i)
            fcf_f = slot.fcf.get_forces()
            atom_fm = _compute_fmax(f_i)
            fcf_fm = _compute_fmax(fcf_f)
            if not (math.isfinite(atom_fm) and math.isfinite(fcf_fm)):
                rec = _retire_record(slot, diverged=True, fmax_tol=fmax_tol)
                on_retire(rec)
                n_done += 1
                n_div += 1
                total_steps_sum += int(rec["steps_used"])
                continue

            slot.last_good = {
                "atoms": slot.atoms.copy(),
                "raw_energy_eV": e_i,
                "atom_fmax_eV_A": atom_fm,
                "fcf_fmax_eV_A": fcf_fm,
                "steps_used": slot.step,
            }

            if fcf_fm <= fmax_tol or slot.step >= max_steps:
                rec = _retire_record(slot, diverged=False, fmax_tol=fmax_tol)
                on_retire(rec)
                n_done += 1
                if rec["converged"]:
                    n_conv += 1
                total_steps_sum += int(rec["steps_used"])
                continue

            # [P1-2 & P0-2] Pass precomputed fcf_f directly to opt.step(fcf_f) (~50% lower expm_frechet CPU cost);
            # never swallow _UnexpectedUnbatchedCalcError!
            try:
                if _fire_step_takes_f:
                    slot.opt.step(fcf_f)
                else:
                    slot.opt.step()
                slot.step += 1
                if not _is_structure_physically_sane(
                    slot.atoms, ref_vol=slot.ref_vol, ref_min_h=slot.ref_min_h
                ):
                    raise RuntimeError("Proposed FIRE step violated physical sanity")
                next_active.append(slot)
            except (_UnexpectedUnbatchedCalcError, TypeError, AttributeError, NameError):
                raise
            except Exception:
                rec = _retire_record(slot, diverged=True, fmax_tol=fmax_tol)
                on_retire(rec)
                n_done += 1
                n_div += 1
                total_steps_sum += int(rec["steps_used"])

        active = next_active
        _refill()

        if n_done > 0 and (n_gpu_batches % 200 == 0 or not active):
            dt = time.perf_counter() - t0
            rate = n_done / max(dt, 1e-6)
            eta_m = (n_total - n_done) / max(rate, 1e-6) / 60.0
            print(
                f"{log_prefix} {n_done}/{n_total} done ({100.0*n_done/max(1,n_total):.1f}%) | "
                f"mean_steps={total_steps_sum/n_done:.2f} conv={100.0*n_conv/n_done:.1f}% div={n_div} | "
                f"batches={n_gpu_batches} active={len(active)} | {1000.0/max(rate,1e-6):.1f} ms/cryst | ETA={eta_m:.1f}m",
                flush=True,
            )

    dt_tot = time.perf_counter() - t0
    return {
        "n_done": n_done,
        "n_converged": n_conv,
        "n_diverged": n_div,
        "mean_steps": round(total_steps_sum / max(1, n_done), 3),
        "n_gpu_batches": n_gpu_batches,
        "wall_s": round(dt_tot, 2),
        "ms_per_crystal": round(1000.0 * dt_tot / max(1, n_done), 2),
    }


def _load_clean_shard_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    valid_lines: list[str] = []
    dirty = False
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                dirty = True
                continue
            try:
                rec = json.loads(s)
                mid = str(rec["material_id"])
                if mid not in done and isinstance(rec.get("structure"), dict):
                    done.add(mid)
                    valid_lines.append(s)
                else:
                    dirty = True
            except Exception:
                dirty = True
    if dirty:
        tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
        tmp.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
        os.replace(tmp, path)
    return done


def run_shard(args: argparse.Namespace) -> None:
    import torch
    from prophet_flow.calculator import AtomicFlowCalculator

    torch.set_num_threads(1)
    out_dir = _assert_isolated_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.limit > 0:
        (out_dir / "SMOKE_DO_NOT_USE").write_text(
            f"SMOKE/SUBSET run (limit={args.limit} < {FULL_WBM_COUNT}): NEVER report as official leaderboard score.\n",
            encoding="utf-8",
        )
    shard_jsonl = out_dir / f"shard_{args.shard_idx:02d}_of_{args.num_shards:02d}.jsonl"
    meta_path = out_dir / f"shard_{args.shard_idx:02d}_of_{args.num_shards:02d}.meta.json"

    if args.overwrite and shard_jsonl.is_file():
        shard_jsonl.unlink()

    # Cross-shard resume dedup so changing shard count on resume never recomputes finished crystals
    done_ids: set[str] = set()
    if not args.overwrite:
        for existing_sf in sorted(out_dir.glob("shard_*_of_*.jsonl")):
            if existing_sf == shard_jsonl:
                done_ids.update(_load_clean_shard_ids(existing_sf))
            else:
                with existing_sf.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            rec = json.loads(s)
                            if isinstance(rec.get("structure"), dict):
                                done_ids.add(str(rec["material_id"]))
                        except Exception:
                            continue

    # Load V5.3c official Flow raw energies for guaranteed finite Step-0 fallback
    df_fp = pd.read_csv(args.flow_pred_csv, usecols=["material_id", "raw_energy_eV"])
    flow_raw_e_map = dict(zip(df_fp["material_id"].astype(str), df_fp["raw_energy_eV"].astype(float)))
    del df_fp

    items: list[tuple[str, dict[str, Any], float]] = []
    total_shard_rows = 0
    t_load = time.perf_counter()
    with gzip.open(args.flow_geo_jsonl, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if args.limit > 0 and idx >= args.limit:
                break
            if (idx % args.num_shards) != args.shard_idx:
                continue
            total_shard_rows += 1
            rec = json.loads(line)
            mid = str(rec["material_id"])
            if mid in done_ids:
                continue
            items.append((mid, rec["structure"], float(flow_raw_e_map.get(mid, float("nan")))))
    del flow_raw_e_map

    print(
        f"[shard {args.shard_idx}/{args.num_shards}] total={total_shard_rows} already_done={total_shard_rows - len(items)} "
        f"todo={len(items)} (loaded in {time.perf_counter()-t_load:.1f}s)",
        flush=True,
    )
    if not items:
        return

    items.sort(key=lambda kv: len(kv[1]["sites"]))

    gpu_calc = AtomicFlowCalculator(
        checkpoint_path=args.bundle,
        device=args.device,
        enable_dft_corrector=False,
        require_locked_sha256=True,
    )
    assert gpu_calc.locked_energy_sha256 == EXPECT_L1C_LOCK_SHA256, f"SHA mismatch: {gpu_calc.locked_energy_sha256}"
    assert gpu_calc.attestation["teacher_loaded"] is False
    assert gpu_calc.attestation["teacher_calls"] == 0
    assert gpu_calc.attestation["teacher_fire_steps"] == 0
    assert int(gpu_calc.attestation["total_inference_loaded_params"]) < 62296064
    print(
        f"[shard {args.shard_idx}] Loaded V5.3c single-checkpoint (0-ULP SHA={gpu_calc.locked_energy_sha256[:12]}..., "
        f"params={gpu_calc.attestation['total_inference_loaded_params']:,}, 0 Teacher)",
        flush=True,
    )

    buf: list[str] = []
    with shard_jsonl.open("a", encoding="utf-8") as out_fh:
        def _on_retire(rec: dict[str, Any]) -> None:
            buf.append(json.dumps(rec))
            if len(buf) >= 64:
                out_fh.write("\n".join(buf) + "\n")
                out_fh.flush()
                buf.clear()

        stats = relax_stream_batched(
            items=items,
            gpu_calc=gpu_calc,
            fmax_tol=float(args.fmax_tol),
            max_steps=int(args.max_steps),
            max_active_crystals=int(args.max_active_crystals),
            max_active_atoms=int(args.max_active_atoms),
            max_active_edges=int(args.max_active_edges),
            on_retire=_on_retire,
            log_prefix=f"[shard {args.shard_idx}/{args.num_shards}]",
        )
        if buf:
            out_fh.write("\n".join(buf) + "\n")
            out_fh.flush()
            buf.clear()

    meta_doc = {
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "bundle": args.bundle,
        "locked_energy_sha256": gpu_calc.locked_energy_sha256,
        "zero_teacher_attestation": gpu_calc.attestation,
        "fmax_tol_eV_A": float(args.fmax_tol),
        "max_steps": int(args.max_steps),
        "stats": stats,
    }
    meta_path.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
    gpu_calc.close()
    print(f"[shard {args.shard_idx}] COMPLETED: {json.dumps(stats)}", flush=True)


def parity_check_ase(args: argparse.Namespace) -> None:
    """Compare batched GPU FrechetCellFilter+FIRE directly against unbatched ASE across wbm-1..5 (energy, RMSD, volume, steps)."""
    import torch
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    from prophet_flow.calculator import AtomicFlowCalculator

    torch.set_num_threads(1)
    out_dir = _assert_isolated_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.ase_ref_dir)
    ref_files = sorted(ref_dir.glob("shard_*_of_*.jsonl"))
    if not ref_files:
        raise RuntimeError(f"No ASE reference shard files found in {ref_dir}")

    # [P1-1] Load ALL ~2,048 reference records and take a uniformly strided subset spanning wbm-1..5!
    all_ref: dict[str, dict[str, Any]] = {}
    for rf in ref_files:
        with rf.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                all_ref[str(rec["material_id"])] = rec

    all_ids = sorted(all_ref.keys())
    n_sel = min(int(args.n_parity), len(all_ids))
    sel_idx = np.linspace(0, len(all_ids) - 1, n_sel, dtype=int)
    ref_ids = [all_ids[i] for i in sel_idx]
    items = [
        (
            mid,
            all_ref[mid]["flow_plus_self_fire"]["snapshots"]["0"]["structure"],
            float(all_ref[mid]["flow_plus_self_fire"]["snapshots"]["0"]["raw_energy_eV"]),
        )
        for mid in ref_ids
    ]
    step_buckets = {}
    for mid in ref_ids:
        b = mid.split("-")[1]
        step_buckets[b] = step_buckets.get(b, 0) + 1
    print(
        f"[parity] Comparing batched GPU FIRE vs unbatched ASE on N={len(items)} stratified WBM crystals "
        f"(wbm batches={step_buckets}, max_steps=50, fmax=0.02)...",
        flush=True,
    )

    gpu_calc = AtomicFlowCalculator(
        checkpoint_path=args.bundle,
        device=args.device,
        enable_dft_corrector=False,
        require_locked_sha256=True,
    )
    assert gpu_calc.locked_energy_sha256 == EXPECT_L1C_LOCK_SHA256

    batched_out: dict[str, dict[str, Any]] = {}
    stats = relax_stream_batched(
        items=items,
        gpu_calc=gpu_calc,
        fmax_tol=0.02,
        max_steps=50,
        max_active_crystals=int(args.max_active_crystals),
        max_active_atoms=int(args.max_active_atoms),
        max_active_edges=int(args.max_active_edges),
        on_retire=lambda rec: batched_out.__setitem__(rec["material_id"], rec),
        log_prefix="[parity]",
    )
    gpu_calc.close()

    matcher = StructureMatcher(stol=0.5, scale=False)
    e_diffs_mev, step_diffs, rmsds, vol_rel_diffs = [], [], [], []
    conv_match = 0
    matched_cnt = 0
    for mid in ref_ids:
        ref50 = all_ref[mid]["flow_plus_self_fire"]["snapshots"]["50"]
        got = batched_out[mid]
        st_ref = Structure.from_dict(ref50["structure"])
        st_got = Structure.from_dict(got["structure"])
        n_at = len(st_ref)
        de = abs(float(got["raw_energy_eV"]) - float(ref50["raw_energy_eV"])) / max(1, n_at) * 1000.0
        e_diffs_mev.append(de)
        step_diffs.append(abs(int(got["steps_used"]) - int(ref50["steps_used"])))
        vol_rel_diffs.append(abs(st_got.volume - st_ref.volume) / max(1e-6, st_ref.volume))
        r = matcher.get_rms_dist(st_got, st_ref)
        if r is not None:
            matched_cnt += 1
            rmsds.append(float(r[0]))
        if bool(got["converged"]) == bool(ref50["converged"]):
            conv_match += 1

    report = {
        "n_parity": len(ref_ids),
        "wbm_batch_coverage": step_buckets,
        "batched_stats": stats,
        "mean_abs_energy_diff_meV_atom": round(float(np.mean(e_diffs_mev)), 6),
        "median_abs_energy_diff_meV_atom": round(float(np.median(e_diffs_mev)), 6),
        "p95_abs_energy_diff_meV_atom": round(float(np.percentile(e_diffs_mev, 95)), 6),
        "max_abs_energy_diff_meV_atom": round(float(np.max(e_diffs_mev)), 6),
        "struct_match_rate": round(matched_cnt / max(1, len(ref_ids)), 4),
        "median_struct_rmsd_A": round(float(np.median(rmsds)), 6) if rmsds else float("nan"),
        "p95_struct_rmsd_A": round(float(np.percentile(rmsds, 95)), 6) if rmsds else float("nan"),
        "max_vol_rel_diff": round(float(np.max(vol_rel_diffs)), 6),
        "median_abs_step_diff": float(np.median(step_diffs)),
        "mean_abs_step_diff": round(float(np.mean(step_diffs)), 3),
        "max_abs_step_diff": int(np.max(step_diffs)),
        "converged_flag_agreement": round(conv_match / max(1, len(ref_ids)), 4),
    }
    (out_dir / "ase_parity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[parity] REPORT:", json.dumps(report, indent=2), flush=True)
    assert report["median_abs_energy_diff_meV_atom"] < 0.05, f"Median energy drift too large: {report}"
    assert report["mean_abs_energy_diff_meV_atom"] < 0.50, f"Mean energy drift too large: {report}"
    assert report["struct_match_rate"] == 1.0, f"Structure match rate < 1.0: {report}"
    assert report["median_struct_rmsd_A"] < 0.002, f"Median struct RMSD too large: {report}"
    assert report["p95_struct_rmsd_A"] < 0.015, f"p95 struct RMSD too large: {report}"
    assert report["median_abs_step_diff"] <= 1.0, f"Median step diff > 1: {report}"
    assert report["converged_flag_agreement"] >= 0.95, f"Converged flag agreement < 0.95: {report}"
    print("[parity] PASSED ALL ENERGY, STRUCTURAL RMSD, & STEP PARITY GATES!", flush=True)


def _mp2020_batch_worker(payload: tuple[Any, ...]) -> list[tuple[str, float]]:
    refs_loc, batch = payload
    from pymatgen.core import Composition, Structure
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedStructureEntry

    compat = MaterialsProject2020Compatibility()
    out: list[tuple[str, float]] = []
    for mid, e_raw, st_dict, cse_meta, formula in batch:
        ef = float("nan")
        if math.isfinite(e_raw) and isinstance(st_dict, dict):
            try:
                st = Structure.from_dict(st_dict)
                entry = ComputedStructureEntry(
                    structure=st,
                    energy=e_raw,
                    parameters=dict(cse_meta.get("parameters") or {}),
                    data=dict(cse_meta.get("data") or {}),
                    entry_id=mid,
                )
                proc = compat.process_entry(entry)
                if proc is not None:
                    comp = Composition(formula)
                    e_ref = sum(refs_loc[el.symbol] * amt for el, amt in comp.items())
                    ef = (float(proc.energy) - e_ref) / float(comp.num_atoms)
            except Exception:
                pass
        out.append((mid, ef))
    return out


def merge_and_score_discovery(args: argparse.Namespace) -> None:
    import pymatgen.core
    from matbench_discovery.enums import Key
    from matbench_discovery.metrics.discovery import ENERGY_DECIMALS, calc_discovery_metrics
    from matbench_discovery.wbm import load_df_wbm, wbm_elemental_ref_energies

    t0 = time.perf_counter()
    out_dir = _assert_isolated_out_dir(args.out_dir)

    # Read across all shard_*_of_*.jsonl files for resilience across shard-count resumes
    shard_files = sorted(out_dir.glob("shard_*_of_*.jsonl"))
    if not shard_files:
        raise RuntimeError(f"No shard_*_of_*.jsonl files found in {out_dir}")

    df_wbm = load_df_wbm()
    wbm_order = list(df_wbm.index.astype(str))
    is_full = args.limit <= 0

    records: dict[str, dict[str, Any]] = {}
    for sf in shard_files:
        with sf.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                mid = str(rec["material_id"])
                records[mid] = rec

    if is_full:
        expected_ids = set(wbm_order)
        missing = sorted(expected_ids - set(records.keys()))
        if missing:
            raise RuntimeError(f"Missing {len(missing)} WBM IDs (first 5: {missing[:5]})")
        assert len(wbm_order) == FULL_WBM_COUNT
        ordered_ids = wbm_order
    else:
        ordered_ids = sorted(records.keys())

    prefix = "official" if (is_full and len(ordered_ids) == FULL_WBM_COUNT) else "smoke_subset"
    merged_geo = out_dir / "2026-12-17-v53c-self-fire-geo-opt.jsonl.gz"
    tmp_geo = out_dir / f".geo.{os.getpid()}.tmp.gz"
    raw_rows = []
    steps_arr, conv_arr, div_arr = [], [], []
    with gzip.open(tmp_geo, "wt", encoding="utf-8") as gfh:
        for mid in ordered_ids:
            r = records[mid]
            gfh.write(json.dumps({"material_id": mid, "structure": r["structure"]}) + "\n")
            raw_rows.append(
                {
                    "material_id": mid,
                    "raw_energy_eV": float(r["raw_energy_eV"]),
                    "steps_used": int(r["steps_used"]),
                    "atom_fmax_eV_A": float(r["atom_fmax_eV_A"]),
                    "fcf_fmax_eV_A": float(r["fcf_fmax_eV_A"]),
                    "converged": bool(r["converged"]),
                    "diverged": bool(r["diverged"]),
                }
            )
            steps_arr.append(int(r["steps_used"]))
            conv_arr.append(bool(r["converged"]))
            div_arr.append(bool(r["diverged"]))
    os.replace(tmp_geo, merged_geo)
    pd.DataFrame(raw_rows).to_csv(out_dir / "v53c_self_fire_relax_summary.csv.gz", index=False)
    del raw_rows
    print(
        f"[merge] merged {len(ordered_ids)} crystals -> {merged_geo.name} | "
        f"mean_steps={np.mean(steps_arr):.2f} median={np.median(steps_arr):.1f} "
        f"conv={100.0*np.mean(conv_arr):.2f}% div={int(np.sum(div_arr))} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # [P0-3 / P1-1] Low-RAM (<5 GB) MP2020 scoring: store ONLY parameters & data in cse_meta_map (drop ~20 GB DFT structs!)
    refs = wbm_elemental_ref_energies()
    formulas = df_wbm[str(Key.formula)].astype(str).to_dict()
    cse_meta_map: dict[str, dict[str, Any]] = {}
    id_set = set(ordered_ids)
    with gzip.open(args.wbm_cse_jsonl, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            mid = str(row["material_id"])
            if mid in id_set:
                cse = row[str(Key.computed_structure_entry)]
                cse_meta_map[mid] = {
                    "parameters": cse.get("parameters"),
                    "data": cse.get("data"),
                }
                if len(cse_meta_map) == len(id_set):
                    break
    assert len(cse_meta_map) == len(id_set)

    # Windowed dispatch (16,384 crystals/window, popping records) keeps peak RAM < 5 GB
    ctx = mp.get_context("spawn")
    n_workers = max(1, int(args.workers))
    window_sz = 16384
    mids, efs = [], []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for w0 in range(0, len(ordered_ids), window_sz):
            w_ids = ordered_ids[w0 : w0 + window_sz]
            tasks = []
            for mid in w_ids:
                r = records.pop(mid)
                tasks.append((mid, float(r["raw_energy_eV"]), r["structure"], cse_meta_map.pop(mid), formulas[mid]))
            chunk = max(1, math.ceil(len(tasks) / (n_workers * 4)))
            payloads = [(refs, tasks[i : i + chunk]) for i in range(0, len(tasks), chunk)]
            for part in ex.map(_mp2020_batch_worker, payloads):
                for mid, ef in part:
                    mids.append(mid)
                    efs.append(ef)
            del tasks, payloads
    del records, cse_meta_map
    gc.collect()

    s_pred = pd.Series(efs, index=pd.Index(mids, name=str(Key.mat_id)), dtype=float).round(ENERGY_DECIMALS)
    pd.DataFrame({"material_id": s_pred.index, "e_form_per_atom": s_pred.to_numpy()}).to_csv(
        out_dir / "2026-12-17-v53c-self-fire-IS2RE-6dec.csv.gz", index=False
    )

    # calc_discovery_metrics internally calls prepare_model_predictions (5.0 eV/atom outlier mask + pred_hull_dist)
    df_use = df_wbm if (len(ordered_ids) == len(df_wbm)) else df_wbm.loc[ordered_ids]
    m = calc_discovery_metrics(df_use, s_pred)
    disc_metrics = {getattr(k, "value", str(k)): {mk: float(mv) for mk, mv in v.items()} for k, v in m.items()}

    summary: dict[str, Any] = {
        "track": "EFS_G Conservative (AtomicFlow V5.3c Single-Checkpoint Flow Warm-Start + Self-PES FIRE, 0 Teacher, <62.30M)",
        "is_full_256963_official_eval": bool(is_full and len(ordered_ids) == FULL_WBM_COUNT),
        "is_pure_zero_fire_flow": False,
        "is_zero_teacher_single_checkpoint": True,
        "teacher_fire_steps": 0,
        "bundle": args.bundle,
        "locked_energy_sha256": EXPECT_L1C_LOCK_SHA256,
        "pymatgen_version": pymatgen.core.__version__,
        "energy_decimals": int(ENERGY_DECIMALS),
        "n_evaluated": len(ordered_ids),
        "n_missing": int(s_pred.isna().sum()),
        "relaxation_stats": {
            "fmax_tol_eV_A": float(args.fmax_tol),
            "max_steps": int(args.max_steps),
            "mean_steps": round(float(np.mean(steps_arr)), 3),
            "median_steps": round(float(np.median(steps_arr)), 1),
            "converged_rate": round(float(np.mean(conv_arr)), 5),
            "diverged_count": int(np.sum(div_arr)),
        },
        "official_discovery_6dec": disc_metrics,
    }
    if not summary["is_full_256963_official_eval"]:
        summary["WARNING"] = "SMOKE SUBSET (<256,963) — DO NOT REPORT AS LEADERBOARD SCORE"
    out_json = out_dir / f"{prefix}_discovery_6dec.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[discovery] DONE ({out_json.name}) in {time.perf_counter()-t0:.1f}s!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def _write_cps_summary(out_dir: Path, results: dict[str, Any], prefix: str, is_full: bool) -> None:
    disc_path = out_dir / f"{prefix}_discovery_6dec.json"
    if not disc_path.is_file():
        return
    disc = json.loads(disc_path.read_text(encoding="utf-8"))
    d6 = disc["official_discovery_6dec"]
    uniq_key = next(k for k in ("unique_prototypes", "uniq_protos", "Unique Prototypes") if k in d6)
    full_key = next(k for k in ("full_test_set", "Full Test Set") if k in d6)
    f1_u = float(d6[uniq_key]["F1"])
    f1_f = float(d6[full_key]["F1"])
    auc = float(results["rmsd_auc"])
    k_srme = OFFICIAL_L1C_KAPPA_SRME
    cps_exact = 0.5 * f1_u + 0.1 * auc + 0.4 * (1.0 - k_srme / 2.0)
    full_cps_exact = 0.5 * f1_f + 0.1 * auc + 0.4 * (1.0 - k_srme / 2.0)
    cps_yaml = 0.5 * round(f1_u, 3) + 0.1 * round(auc, 4) + 0.4 * (1.0 - round(k_srme, 4) / 2.0)
    cps_doc: dict[str, Any] = {
        "track": results["track"],
        "is_full_256963_official_eval": bool(is_full),
        "is_pure_zero_fire_flow": False,
        "is_zero_teacher_single_checkpoint": True,
        "teacher_fire_steps": 0,
        "n_structures": int(results["n_structures"]),
        "locked_energy_sha256": EXPECT_L1C_LOCK_SHA256,
        "unique_prototypes_F1": round(f1_u, 6),
        "full_test_set_F1": round(f1_f, 6),
        "geo_opt_rmsd_auc": round(auc, 6),
        "phonondb103_kappa_srme_0ulp_l1c": k_srme,
        "CPS_exact_6dec": round(cps_exact, 5),
        "Full_CPS_exact_6dec": round(full_cps_exact, 5),
        "CPS_yaml_rounded": round(cps_yaml, 5),
        "relaxation_stats": disc.get("relaxation_stats"),
    }
    if not is_full:
        cps_doc["WARNING"] = "SMOKE SUBSET (<256,963) — DO NOT REPORT AS LEADERBOARD SCORE"
    (out_dir / f"{prefix}_cps_summary.json").write_text(json.dumps(cps_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[CPS SUMMARY -> {prefix}_cps_summary.json]\n{json.dumps(cps_doc, indent=2)}", flush=True)


def score_geo_opt(args: argparse.Namespace) -> None:
    from pymatgen.core import Structure
    from matbench_discovery import symmetry
    from matbench_discovery.enums import DataFiles, Key
    from matbench_discovery.metrics import geo_opt

    t0 = time.perf_counter()
    out_dir = _assert_isolated_out_dir(args.out_dir)
    geo_path = out_dir / "2026-12-17-v53c-self-fire-geo-opt.jsonl.gz"
    moyo_ver = importlib.metadata.version("moyopy")
    print(f"[geo_opt] moyopy={moyo_ver} streaming {geo_path}...", flush=True)

    # [P2-1] Line-by-line streaming loader saves ~6-8 GB peak RAM vs pd.read_json
    model_structs: dict[str, Structure] = {}
    with gzip.open(geo_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            model_structs[str(rec["material_id"])] = Structure.from_dict(rec["structure"])
    id_set = set(model_structs.keys())
    is_full = len(model_structs) == FULL_WBM_COUNT
    prefix = "official" if is_full else "smoke_subset"
    print(f"[geo_opt] loaded {len(model_structs)} structures in {time.perf_counter()-t0:.1f}s", flush=True)

    dft_structs: dict[str, Structure] = {}
    with gzip.open(DataFiles.wbm_computed_structure_entries.path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            ms = str(row["material_id"])
            if ms in id_set:
                dft_structs[ms] = Structure.from_dict(row[str(Key.computed_structure_entry)][str(Key.structure)])
                if len(dft_structs) == len(id_set):
                    break
    assert len(dft_structs) == len(id_set)

    dft_ref_files = {
        1e-2: DataFiles.wbm_dft_geo_opt_symprec_1e_2.path,
        1e-5: DataFiles.wbm_dft_geo_opt_symprec_1e_5.path,
    }
    results: dict[str, Any] = {
        "track": "EFS_G Conservative (AtomicFlow V5.3c Single-Checkpoint Flow Warm-Start + Self-PES FIRE, 0 Teacher)",
        "is_full_256963_official_eval": bool(is_full),
        "is_pure_zero_fire_flow": False,
        "is_zero_teacher_single_checkpoint": True,
        "teacher_fire_steps": 0,
        "moyo_version": moyo_ver,
        "n_structures": len(model_structs),
    }
    if not is_full:
        results["WARNING"] = "SMOKE SUBSET (<256,963) — DO NOT REPORT AS LEADERBOARD SCORE"

    symprecs = (1e-2,) if args.symprec_1e2_only else (1e-2, 1e-5)
    for symprec in symprecs:
        ts = time.perf_counter()
        tag = "symprec=1e-2" if symprec == 1e-2 else "symprec=1e-5"
        df_dft = pd.read_csv(dft_ref_files[symprec], index_col=0)
        ref_ids = df_dft.index if len(model_structs) == len(df_dft) else df_dft.index.intersection(list(id_set))
        df_dft_use = df_dft.loc[ref_ids]
        df_mod = symmetry.analyze_symmetry(model_structs, symprec=symprec, pbar=False)
        df_cmp = symmetry.pred_vs_ref_struct_symmetry(df_mod, df_dft_use, model_structs, dft_structs, pbar=False)
        df_cmp.to_csv(out_dir / f"2026-12-17-v53c-self-fire-geo-opt-{tag}-moyo={moyo_ver}.csv.gz", compression="gzip")
        m_dict = geo_opt.calc_geo_opt_metrics(df_cmp, df_dft_use.index)
        results[tag] = {k: (float(v) if isinstance(v, (int, float)) or hasattr(v, "item") else v) for k, v in m_dict.items()}
        print(f"[geo_opt] DONE {tag} in {time.perf_counter()-ts:.1f}s -> {json.dumps(results[tag])}", flush=True)
        if symprec == 1e-2:
            # Write official_geo_opt.json & official_cps_summary.json immediately after symprec=1e-2 finishes!
            results["rmsd_auc"] = results["symprec=1e-2"]["rmsd_auc"]
            (out_dir / f"{prefix}_geo_opt.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            _write_cps_summary(out_dir, results, prefix=prefix, is_full=is_full)

    (out_dir / f"{prefix}_geo_opt.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[geo_opt] ALL COMPLETED in {time.perf_counter()-t0:.1f}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("run_shard", "merge_and_score_discovery", "score_geo_opt", "parity_check_ase"),
        required=True,
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE)
    ap.add_argument("--flow-geo-jsonl", default=DEFAULT_FLOW_GEO)
    ap.add_argument("--flow-pred-csv", default=DEFAULT_FLOW_PRED)
    ap.add_argument("--wbm-cse-jsonl", default=DEFAULT_WBM_CSE)
    ap.add_argument("--ase-ref-dir", default=DEFAULT_ASE_REF_DIR)
    ap.add_argument("--fmax-tol", type=float, default=0.02)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--max-active-crystals", type=int, default=128)
    ap.add_argument("--max-active-atoms", type=int, default=1024)
    ap.add_argument("--max-active-edges", type=int, default=56000)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-parity", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symprec-1e2-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    _assert_isolated_out_dir(args.out_dir)

    if args.mode == "run_shard":
        run_shard(args)
    elif args.mode == "parity_check_ase":
        parity_check_ase(args)
    elif args.mode == "merge_and_score_discovery":
        merge_and_score_discovery(args)
    else:
        score_geo_opt(args)


if __name__ == "__main__":
    main()
