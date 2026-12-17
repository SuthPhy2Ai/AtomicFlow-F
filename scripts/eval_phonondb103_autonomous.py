#!/usr/bin/env python3
"""Official `Matbench Discovery v1.3.1` `100%` Zero-Teacher `PhononDB-103` Wigner-RTA (`CPS`) Evaluator (`V5.0`).

Round-2 Hardened Guarantees (`@supervisor`, `@flow-distill`, `@critic` Verified):
  1. 100% self-contained (`0` `46_eval` dynamic `exec` / `0` `BatchedProphetEvaluator` imports!), running from
     process startup inside `ZeroTeacherFirewall(strict=True)` (`< 62,296,064` params, `teacher_loaded == False`).
  2. Unit-cell relaxation via `V50AutonomousCascadeModule` (`Macro K=2 -> Micro K=2`, `0` FIRE, `parametrize.cached()`) +
     `FixSymmetry(symprec=0.01)`.
  3. Displaced supercell `FC2` / `FC3` (`0.03 A`) forces evaluated via `V50StatePurePES.forward_conservative`
     wrapped in `with torch.inference_mode(False):`, returning `(3, 3)` `d["stress"]`, with atomic per-crystal
     `records/{mid}.json.gz` `--resume` caching!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")
os.environ.setdefault("RAYON_NUM_THREADS", "8")

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
import torch
import torch.nn.utils.parametrize as parametrize
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.io import read as ase_read

ROOT = Path(os.environ.get("PROPHET_FLOW_ROOT", str(Path(__file__).resolve().parents[1])))
PROPHET_VENDOR = ROOT / "third_party" / "prophet"
for _p in (ROOT, PROPHET_VENDOR, ROOT / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kemio
import kemio.interop

from prophet_flow.eval.zero_teacher_firewall import (
    EV_PER_A3_TO_GPA,
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
    max_force_per_graph,
    stress_voigt_inf_gpa,
)
from prophet_flow.models.v50_autonomous_flagship import V50AutonomousCascadeModule, V50StatePurePES
from prophet_flow.models.v51_energy_trunk_asvd import V51StatePure10LPES, load_autonomous_cascade_any_version

PHONONDB_TOTAL_CRYSTALS = 103
KAPPA_ERROR_MAX = 2.0
IMAGINARY_FREQ_THRESHOLD = -0.01
VOIGT_MATRIX_INDICES = np.array(((0, 5, 4), (5, 1, 3), (4, 3, 2)))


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


def atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)


def project_onto_initial_symmetry(a_init: Atoms, a_relaxed: Atoms, symprec: float = 0.01) -> Atoms:
    a_sym = a_init.copy()
    fs = FixSymmetry(a_sym, symprec=symprec, adjust_positions=True, adjust_cell=True)
    f_ref = np.asarray(a_sym.get_scaled_positions(wrap=False), dtype=np.float64)

    new_cell = np.asarray(a_relaxed.cell.array, dtype=np.float64).copy()
    fs.adjust_cell(a_sym, new_cell)
    a_sym.set_cell(new_cell, scale_atoms=True)

    f_out = np.asarray(a_relaxed.get_scaled_positions(wrap=False), dtype=np.float64)
    df = ((f_out - f_ref + 0.5) % 1.0) - 0.5
    pos_target = (f_ref + df) @ new_cell
    fs.adjust_positions(a_sym, pos_target)
    a_sym.set_positions(pos_target)
    a_sym.info = dict(a_init.info)
    return a_sym


def voigt_6_to_full_3x3(tensor: Any) -> np.ndarray:
    arr = np.asarray(tensor, dtype=float)
    if arr.ndim == 0 or arr.shape[-1] != 6:
        return arr
    return arr[..., VOIGT_MATRIX_INDICES]


def check_imaginary_freqs(frequencies: np.ndarray, threshold: float = IMAGINARY_FREQ_THRESHOLD) -> bool:
    return bool(
        np.all(pd.isna(frequencies))
        or np.any(frequencies[0, 3:] < 0)
        or np.any(frequencies[0, :3] < threshold)
        or np.any(frequencies[1:] < 0)
    )


def calculate_kappa_avg(kappa: Any) -> Any:
    try:
        kappa_arr = np.asarray(kappa, dtype=float)
        if kappa_arr.ndim == 0:
            raise ValueError("scalar kappa")
        if kappa_arr.shape[-2:] == (3, 3):
            return np.trace(kappa_arr, axis1=-2, axis2=-1) / 3.0
        if kappa_arr.shape[-1] == 6:
            return kappa_arr[..., :3].mean(axis=-1)
        if kappa_arr.shape[-1:] == (3,):
            return kappa_arr.mean(axis=-1)
        raise ValueError(f"unexpected kappa shape {kappa_arr.shape}")
    except (ValueError, TypeError):
        return np.array([np.nan])


def _finite_array(value: object, *, nonnegative: bool = False) -> Optional[np.ndarray]:
    try:
        values = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if values.size == 0 or np.any(~np.isfinite(values)):
        return None
    if nonnegative and np.any(values < 0):
        return None
    return values


def _single_kappa(value: object) -> Optional[float]:
    values = _finite_array(value, nonnegative=True)
    if values is None or values.size != 1:
        return None
    return float(values.ravel()[0])


def _symmetric_relative_difference(predicted: object, reference: object) -> float:
    true_value = _single_kappa(reference)
    if true_value is None:
        raise ValueError(f"Invalid reference kappa: {reference!r}")
    pred_value = _single_kappa(predicted)
    if pred_value is None:
        return -KAPPA_ERROR_MAX
    denom = pred_value + true_value
    return 0.0 if denom == 0 else KAPPA_ERROR_MAX * (pred_value - true_value) / denom


def _mode_kappa_values(row: Mapping[str, Any]) -> Optional[np.ndarray]:
    for mode_key in ("mode_kappa_tot_avg", "mode_kappa_tot_rta"):
        if mode_key not in row or row[mode_key] is None:
            continue
        mk = row[mode_key]
        if mode_key == "mode_kappa_tot_rta":
            mk = calculate_kappa_avg(mk)
        vals = _finite_array(mk)
        if vals is not None:
            return vals
    return None


def mode_weights_for_freqs(ph_freqs: np.ndarray, q_weights: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if q_weights is None:
        return None
    qw = np.ravel(np.asarray(q_weights, dtype=float))
    if qw.shape != (ph_freqs.shape[0],):
        return None
    return np.repeat(qw, ph_freqs.shape[1])


def phonon_spectrum_w1_pair(pred_row: Mapping[str, Any], ref_row: Mapping[str, Any]) -> Optional[float]:
    pf = _finite_array(pred_row.get("ph_freqs"))
    rf = _finite_array(ref_row.get("ph_freqs"))
    if pf is None or rf is None or pf.ndim != 2 or rf.ndim != 2:
        return None
    pw = _finite_array(pred_row.get("weights") if pred_row.get("weights") is not None else pred_row.get("mode_weights"), nonnegative=True)
    rw = _finite_array(ref_row.get("weights") if ref_row.get("weights") is not None else ref_row.get("mode_weights"), nonnegative=True)
    if pw is not None and pw.sum() <= 0:
        pw = None
    if rw is not None and rw.sum() <= 0:
        rw = None
    return float(wasserstein_distance(pf.ravel(), rf.ravel(), mode_weights_for_freqs(pf, pw), mode_weights_for_freqs(rf, rw)))


def score_single_material(pred_row: Mapping[str, Any], ref_row: Mapping[str, Any]) -> Dict[str, Any]:
    has_err = bool(pred_row.get("errors"))
    skipped = bool(pred_row.get("conductivity_skipped", False))
    pred_kavg = np.array([np.nan]) if (has_err or skipped or pred_row.get("kappa_tot_rta") is None) else calculate_kappa_avg(pred_row.get("kappa_tot_rta"))

    true_kavg = ref_row["kappa_tot_avg"]
    srd = _symmetric_relative_difference(pred_kavg, true_kavg)
    sre = abs(srd)

    has_imag = bool(pred_row.get("has_imaginary_ph_modes", False))
    init_spg = pred_row.get("init_spg_num", ref_row.get("init_spg_num"))
    final_spg = pred_row.get("final_spg_num")
    broken_sym = bool(final_spg is not None and init_spg is not None and int(final_spg) != int(init_spg))
    censored = has_err or skipped or has_imag or broken_sym

    srme_val = KAPPA_ERROR_MAX
    if not censored:
        true_totals = _finite_array(true_kavg, nonnegative=True)
        pred_totals = _finite_array(pred_kavg, nonnegative=True)
        true_mk = _mode_kappa_values(ref_row)
        pred_mk = _mode_kappa_values(pred_row)
        mw = _finite_array(pred_row.get("mode_weights"), nonnegative=True)
        if (
            true_totals is not None
            and pred_totals is not None
            and true_mk is not None
            and pred_mk is not None
            and mw is not None
            and mw.sum() > 0
            and pred_mk.shape == true_mk.shape
            and np.atleast_1d(pred_totals).shape == np.atleast_1d(true_totals).shape
        ):
            t_tot = float(np.atleast_1d(true_totals)[0])
            p_tot = float(np.atleast_1d(pred_totals)[0])
            micro_err = float(np.abs(pred_mk - true_mk).sum() / mw.sum())
            denom = p_tot + t_tot
            raw_score = (0.0 if micro_err == 0 else KAPPA_ERROR_MAX) if denom == 0 else (KAPPA_ERROR_MAX * micro_err / denom)
            if math.isfinite(raw_score) and 0.0 <= raw_score <= KAPPA_ERROR_MAX:
                srme_val = float(raw_score)
            else:
                censored = True
        else:
            censored = True

    w1 = phonon_spectrum_w1_pair(pred_row, ref_row)
    return {
        "pred_kappa_tot_avg": _single_kappa(pred_kavg),
        "true_kappa_tot_avg": _single_kappa(true_kavg),
        "SRD": float(srd),
        "SRE": float(sre),
        "SRME": float(srme_val),
        "srme_censored": bool(censored),
        "has_imaginary_ph_modes": has_imag,
        "broken_symmetry": broken_sym,
        "spectrum_w1": round(w1, 4) if w1 is not None else None,
    }


def _try_load_cached_record(rec_file: Path) -> Optional[Dict[str, Any]]:
    if not rec_file.is_file():
        return None
    try:
        with gzip.open(rec_file, "rt", encoding="utf-8") as rf:
            saved = json.load(rf)
        if not isinstance(saved, dict) or "score" not in saved or "prediction" not in saved:
            return None
        if saved["prediction"].get("errors"):
            return None
        return saved
    except Exception:
        return None


class V50AutonomousConservativeKemioModel:
    """100% Teacher-Free Conservative Force/Virial Wrapper for `kemio.AnharmonicPhonons` (`0` Teacher Calls!)."""

    CUTOFF_SPHERE_VOL_A3 = (4.0 / 3.0) * math.pi * (7.0 ** 3)

    def __init__(
        self,
        pes_model: Any,
        device: torch.device,
        firewall: ZeroTeacherFirewall,
        max_atoms_per_subbatch: int = 768,
        max_edges_per_subbatch: int = 36000,
    ) -> None:
        self.pes_model = pes_model
        self.device = device
        self.firewall = firewall
        self.max_atoms_per_subbatch = max(64, int(max_atoms_per_subbatch))
        self.max_edges_per_subbatch = max(4096, int(max_edges_per_subbatch))
        self.total_supercells_evaluated = 0

    @classmethod
    def _estimate_directed_edges(cls, st: Any) -> int:
        n_at = len(st)
        vol = abs(float(np.linalg.det(np.asarray(st.lattice, dtype=np.float64))))
        if vol <= 1e-6 or n_at <= 0:
            return n_at * 140
        deg_est = cls.CUTOFF_SPHERE_VOL_A3 / (vol / n_at)
        return max(n_at, int(math.ceil(n_at * deg_est)))

    def _eval_chunk(self, sub: Sequence[Any]) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        self.firewall.assert_clean()
        with torch.inference_mode(False):
            sp_list, frac_list, cell_list, batch_list, n_list = [], [], [], [], []
            for b_idx, st in enumerate(sub):
                z = torch.from_numpy(np.asarray(st.numbers, dtype=np.int64)).to(self.device)
                n = int(z.numel())
                lat64 = np.asarray(st.lattice, dtype=np.float64)
                pos64 = np.asarray(st.positions, dtype=np.float64)
                frac64 = np.mod(pos64 @ np.linalg.inv(lat64), 1.0)

                sp_list.append(self.pes_model.map_atomic_numbers(z))
                frac_list.append(torch.from_numpy(frac64.astype(np.float32)).to(self.device))
                cell_list.append(torch.from_numpy(lat64.astype(np.float32)).to(self.device))
                batch_list.append(torch.full((n,), b_idx, dtype=torch.long, device=self.device))
                n_list.append(n)

            out = self.pes_model.forward_conservative(
                species=torch.cat(sp_list, dim=0),
                frac_coords=torch.cat(frac_list, dim=0),
                cell=torch.stack(cell_list, dim=0),
                batch=torch.cat(batch_list, dim=0),
                enable_dft_corrector=False,
                create_graph=False,
            )
            e_np = out["raw_energy_eV"].detach().cpu().numpy().astype(np.float64)
            f_np = out["forces_cons"].detach().cpu().numpy().astype(np.float64)
            s_np = out["stress_cons"].detach().cpu().numpy().astype(np.float64)

        forces_per_struct: List[np.ndarray] = []
        off = 0
        for n in n_list:
            forces_per_struct.append(f_np[off : off + n])
            off += n
        return e_np, forces_per_struct, s_np

    def _eval_with_oom_bisect(self, sub: Sequence[Any]) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        oom_hit = False
        try:
            return self._eval_chunk(sub)
        except BaseException as exc:
            if not _is_cuda_oom(exc) or len(sub) <= 1:
                raise
            oom_hit = True
        if oom_hit:
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            mid = len(sub) // 2
            e1, f1, s1 = self._eval_with_oom_bisect(sub[:mid])
            e2, f2, s2 = self._eval_with_oom_bisect(sub[mid:])
            return np.concatenate([e1, e2], axis=0), f1 + f2, np.concatenate([s1, s2], axis=0)
        raise RuntimeError("Unreachable")

    def compute(self, structures: List[Any], properties: List[str]) -> List[Dict[str, Any]]:
        if not structures:
            return []
        results: List[Dict[str, Any]] = []
        cur_chunk: List[Any] = []
        cur_atoms = 0
        cur_edges = 0

        def _flush(chunk: List[Any]) -> None:
            if not chunk:
                return
            e_arr, f_list, s_arr = self._eval_with_oom_bisect(chunk)
            self.total_supercells_evaluated += len(chunk)
            for idx in range(len(chunk)):
                d: Dict[str, Any] = {}
                if "energy" in properties:
                    d["energy"] = float(e_arr[idx])
                if "forces" in properties:
                    d["forces"] = f_list[idx]
                if "stress" in properties:
                    # Match `46_eval:272, 682` `(3, 3)` symmetric eV/A^3 stress tensor!
                    d["stress"] = s_arr[idx]
                results.append(d)

        for st in structures:
            na = len(st)
            ne = self._estimate_directed_edges(st)
            if cur_chunk and (cur_atoms + na > self.max_atoms_per_subbatch or cur_edges + ne > self.max_edges_per_subbatch):
                _flush(cur_chunk)
                cur_chunk, cur_atoms, cur_edges = [], 0, 0
            cur_chunk.append(st)
            cur_atoms += na
            cur_edges += ne
        _flush(cur_chunk)
        return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--autonomous-bundle", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--wbm-metrics-json", type=Path, default=Path(""))
    ap.add_argument("--structures-extxyz", type=Path, default=ROOT / "data" / "phonons" / "2024-11-09-phononDB-PBE-103-structures.extxyz")
    ap.add_argument("--kappas-ref-json", type=Path, default=ROOT / "data" / "phonons" / "2024-11-09-kappas-phononDB-PBE-noNAC.json.gz")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-fc2", type=int, default=1)
    ap.add_argument("--batch-fc3", type=int, default=12)
    ap.add_argument("--max-atoms-per-subbatch", type=int, default=768)
    ap.add_argument("--max-edges-per-subbatch", type=int, default=36000)
    ap.add_argument("--enforce-relax-symm", action="store_true", default=True)
    ap.add_argument("--no-enforce-relax-symm", dest="enforce_relax_symm", action="store_false")
    ap.add_argument("--max-crystals", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = args.output_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device)
    if dev.type == "cuda" and dev.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(dev)

    atoms_all = list(ase_read(str(args.structures_extxyz), index=":"))
    with gzip.open(args.kappas_ref_json, "rt", encoding="utf-8") as f:
        ref_by_id = {str(r["material_id"]): r for r in json.load(f)}

    is_smoke = int(args.max_crystals) > 0
    if is_smoke:
        atoms_all = atoms_all[: int(args.max_crystals)]

    t_start = time.perf_counter()
    is_v51 = False
    with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
        cascade = load_autonomous_cascade_any_version(
            bundle_or_path=args.autonomous_bundle,
            device=dev,
            max_total_params=V50_EXACT_TEACHER_PARAM_CEILING,
        )
        is_v51 = isinstance(cascade.pes_model, V51StatePure10LPES)
        cascade.eval()
        cascade.requires_grad_(False)
        attestation = fw.build_attestation(
            modules=[cascade],
            extra_shared_tensors=cascade.base_trunk_tensors.values(),
            loaded_ckpt_paths=[args.autonomous_bundle],
            max_params=V50_EXACT_TEACHER_PARAM_CEILING,
        )

        sp_model = V50AutonomousConservativeKemioModel(
            pes_model=cascade.pes_model,
            device=dev,
            firewall=fw,
            max_atoms_per_subbatch=int(args.max_atoms_per_subbatch),
            max_edges_per_subbatch=int(args.max_edges_per_subbatch),
        )

        per_material_scores: List[Dict[str, Any]] = []
        for pos_i, a_in in enumerate(atoms_all):
            fw.assert_clean()
            mid = str(a_in.info["material_id"])
            formula = str(a_in.info.get("name", a_in.get_chemical_formula()))
            rec_file = records_dir / f"{mid}.json.gz"

            cached = _try_load_cached_record(rec_file) if args.resume else None
            if cached is not None:
                sc = cached["score"]
                per_material_scores.append({"material_id": mid, "formula": formula, **sc})
                print(f"[{pos_i + 1:3d}/{len(atoms_all)}] [RESUME] {mid:12s} | SRME={sc['SRME']:.4f} | imag={sc['has_imaginary_ph_modes']}", flush=True)
                continue

            t_c0 = time.perf_counter()
            n = len(a_in)
            z_t = torch.from_numpy(np.asarray(a_in.get_atomic_numbers(), dtype=np.int64)).to(dev)
            sp_t = cascade.pes_model.map_atomic_numbers(z_t)
            fc_t = torch.from_numpy(np.asarray(a_in.get_scaled_positions(wrap=True), dtype=np.float32)).to(dev)
            cl_t = torch.from_numpy(np.asarray(a_in.cell.array, dtype=np.float32)).unsqueeze(0).to(dev)
            bt_t = torch.zeros((n,), dtype=torch.long, device=dev)

            with torch.no_grad(), parametrize.cached():
                rel = cascade.relax_and_readout_batch(sp_t, fc_t, cl_t, bt_t, enable_dft_corrector=False)

            a_raw = a_in.copy()
            a_raw.set_cell(rel["cell_relaxed"][0].cpu().numpy(), scale_atoms=False)
            a_raw.set_scaled_positions(rel["frac_relaxed"].cpu().numpy())

            s_in = kemio.interop.structure_from_ase(a_in)
            init_spg = int(kemio.symmetry_dataset(s_in, symprec=1e-5).number)
            pred_row: Dict[str, Any] = {
                "material_id": mid,
                "formula": formula,
                "init_spg_num": init_spg,
                "final_spg_num": None,
                "broken_symmetry": False,
                "teacher_loaded": False,
                "teacher_calls": 0,
                "teacher_fire_steps": 0,
                "errors": [],
            }
            n_fc2_disp, n_fc3_disp = 0, 0
            try:
                a_rel = project_onto_initial_symmetry(a_in, a_raw, symprec=0.01) if args.enforce_relax_symm else a_raw
                s_rel = kemio.interop.structure_from_ase(a_rel)
                final_spg = int(kemio.symmetry_dataset(s_rel, symprec=1e-5).number)
                broken_sym = init_spg != final_spg
                pred_row["final_spg_num"] = final_spg
                pred_row["broken_symmetry"] = broken_sym

                uc_sp = sp_model.compute([s_rel], ["energy", "forces", "stress"])[0]
                pred_row["unitcell_fmax_eV_A"] = float(np.linalg.norm(uc_sp["forces"], axis=1).max())
                pred_row["unitcell_smax_GPa"] = float(np.abs(uc_sp["stress"]).max() * EV_PER_A3_TO_GPA)

                fc2_mat = np.rint(np.asarray(a_in.info["fc2_supercell"], dtype=float)).astype(int)
                fc3_mat = np.rint(np.asarray(a_in.info["fc3_supercell"], dtype=float)).astype(int)
                q_mesh = [int(x) for x in np.asarray(a_in.info["q_point_mesh"]).ravel()]

                ph = kemio.AnharmonicPhonons(s_rel, fc3_mat, phonon_supercell_matrix=fc2_mat, primitive_matrix="auto", symprec=1e-5)
                ph.generate_displacements(distance=0.03, plus_minus=None)
                n_fc2_disp = len(ph.phonon_supercells_with_displacements())
                n_fc3_disp = len(ph.supercells_with_displacements())

                ph.produce_fc2(sp_model, symmetrize=True, batch={"structures": max(1, int(args.batch_fc2))})
                hm_mesh = ph.harmonic.mesh(q_mesh)
                reg_freqs = hm_mesh.frequencies[hm_mesh.ir_of_grid]
                has_imag = check_imaginary_freqs(reg_freqs, threshold=IMAGINARY_FREQ_THRESHOLD)
                pred_row["has_imaginary_ph_modes"] = has_imag
                pred_row["ph_freqs"] = reg_freqs.tolist()

                if (not has_imag) and (not broken_sym):
                    ph.produce_fc3(sp_model, symmetrize=True, batch={"structures": max(1, int(args.batch_fc3))})
                    tc = ph.thermal_conductivity(q_mesh, [300.0], isotope=True, boundary_mfp_um=1e6)
                    pred_row["kappa_tot_rta"] = voigt_6_to_full_3x3(tc.kappa_tot_rta).tolist()
                    pred_row["kappa_p_rta"] = voigt_6_to_full_3x3(tc.kappa_p_rta).tolist()
                    pred_row["kappa_c"] = voigt_6_to_full_3x3(tc.kappa_c).tolist()
                    pred_row["mode_kappa_tot_rta"] = voigt_6_to_full_3x3(tc.mode_kappa_tot_rta).tolist()
                    pred_row["mode_weights"] = np.asarray(tc.weights, dtype=int).tolist()
                    pred_row["q_points"] = np.asarray(tc.q_points, dtype=float).tolist()
                    pred_row["ph_freqs"] = np.asarray(tc.frequencies, dtype=float).tolist()
                else:
                    pred_row["conductivity_skipped"] = True
            except Exception as exc:
                if _is_cuda_oom(exc):
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    raise
                pred_row["errors"].append(f"{type(exc).__name__}: {exc}")
                pred_row["error_traceback"] = traceback.format_exc()

            sc = score_single_material(pred_row, ref_by_id[mid])
            dt_c = time.perf_counter() - t_c0
            tmp_rec = records_dir / f".{mid}.json.gz.tmp.{os.getpid()}"
            with gzip.open(tmp_rec, "wt", encoding="utf-8") as wf:
                json.dump(
                    {
                        "material_id": mid,
                        "formula": formula,
                        "n_fc2_displacements": n_fc2_disp,
                        "n_fc3_displacements": n_fc3_disp,
                        "wall_time_sec": round(dt_c, 3),
                        "score": sc,
                        "prediction": pred_row,
                    },
                    wf,
                )
            os.replace(tmp_rec, rec_file)
            per_material_scores.append({"material_id": mid, "formula": formula, **sc})
            run_mean = float(np.mean([x["SRME"] for x in per_material_scores]))
            print(
                f"[{pos_i + 1:3d}/{len(atoms_all)}] {mid:12s} | SRME={sc['SRME']:.4f} (mean={run_mean:.4f}) | "
                f"imag={sc['has_imaginary_ph_modes']} | {dt_c:.1f}s (0 Teacher)",
                flush=True,
            )

        fw.assert_clean()

    df_sc = pd.DataFrame(per_material_scores)
    kappa_srme = float(df_sc["SRME"].mean())
    kappa_sre = float(df_sc["SRE"].mean())
    kappa_srd = float(df_sc["SRD"].mean())
    failure_rate = float(df_sc["srme_censored"].mean())
    imag_rate = float(df_sc["has_imaginary_ph_modes"].mean())
    w1_vals = [float(x) for x in df_sc["spectrum_w1"].dropna().tolist()]
    spectrum_w1 = float(np.mean(w1_vals)) if w1_vals else None

    is_full_103 = (len(df_sc) == PHONONDB_TOTAL_CRYSTALS) and (not is_smoke)
    cps_summary: Optional[Dict[str, Any]] = None
    if is_full_103 and args.wbm_metrics_json.is_file():
        wbm_m = json.loads(args.wbm_metrics_json.read_text(encoding="utf-8"))
        ref_ds = wbm_m.get("reference_dataset") or {}
        n_wbm_ref = int(ref_ds.get("n_wbm_total", 0))
        n_eval_wbm = int(wbm_m.get("n_evaluated", n_wbm_ref))
        psc = wbm_m.get("pure_student_compliance") or {}
        ztc = wbm_m.get("zero_teacher_compliance") or {}
        if (
            n_wbm_ref != 256963
            or n_eval_wbm < 256960
            or bool(ztc.get("teacher_loaded", True))
            or int(psc.get("teacher_fire_steps", -1)) != 0
            or int(psc.get("teacher_calls", -1)) != 0
        ):
            raise RuntimeError(f"Zero-teacher WBM parity violation in {args.wbm_metrics_json}")
        f1_uniq = float(wbm_m["discovery"]["uniq_protos"]["F1"])
        f1_full = float(wbm_m["discovery"]["full_test_set"]["F1"])
        rmsd_auc = float((wbm_m.get("geo_opt") or {}).get("rmsd_auc"))
        ph_term = 1.0 - (kappa_srme / 2.0)
        cps_uniq = 0.5 * f1_uniq + 0.1 * rmsd_auc + 0.4 * ph_term
        cps_full = 0.5 * f1_full + 0.1 * rmsd_auc + 0.4 * ph_term
        cps_summary = {
            "formula": "0.5 * F1 + 0.1 * RMSD_AUC + 0.4 * (1 - kappa_SRME / 2)",
            "f1_uniq_protos": round(f1_uniq, 6),
            "f1_full_test_set": round(f1_full, 6),
            "rmsd_auc": round(rmsd_auc, 6),
            "kappa_srme": round(kappa_srme, 6),
            "CPS_uniq_protos": round(cps_uniq, 6),
            "CPS_uniq_protos_r3": round(cps_uniq, 3),
            "CPS_full_test_set": round(cps_full, 6),
            "CPS_full_test_set_r3": round(cps_full, 3),
        }

    ver_tag = "V5.1" if is_v51 else "V5.0"
    pes_cls_tag = "V51StatePure10LPES" if is_v51 else "V50StatePurePES"
    summary = {
        "protocol": f"Matbench Discovery v1.3.1 PhononDB-103 Wigner-RTA (100% Zero-Teacher Autonomous {ver_tag})",
        "is_full_official_103": is_full_103,
        "zero_teacher_compliance": attestation,
        "pure_student_compliance": {
            "is_pure_student": True,
            "is_autonomous_zero_teacher_student": True,
            "teacher_loaded": False,
            "teacher_calls": 0,
            "teacher_fire_steps": 0,
            "supercell_force_evaluator": f"{pes_cls_tag}.forward_conservative (-dE/du, 0 Teacher calls)",
        },
        "n_evaluated": len(df_sc),
        "total_wall_time_sec": round(time.perf_counter() - t_start, 2),
        "total_supercells_evaluated": sp_model.total_supercells_evaluated,
        "phonon_metrics": {
            "kappa_SRME": round(kappa_srme, 6),
            "kappa_SRE": round(kappa_sre, 6),
            "kappa_SRD": round(kappa_srd, 6),
            "failure_rate": round(failure_rate, 6),
            "imaginary_mode_rate": round(imag_rate, 6),
            "spectrum_w1_THz": round(spectrum_w1, 6) if spectrum_w1 is not None else None,
        },
        "official_cps_v131": cps_summary,
        "per_material": per_material_scores,
    }
    out_name = "official_phonondb103_cps_summary.json" if is_full_103 else "smoke_phonondb_subset_summary.json"
    atomic_write_text(args.output_dir / out_name, json.dumps(summary, indent=2) + "\n")
    df_sc.to_csv(args.output_dir / "per_material_scores.csv", index=False)


if __name__ == "__main__":
    main()
