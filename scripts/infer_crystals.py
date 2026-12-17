#!/usr/bin/env python3
"""General-Purpose Batch Crystal Inference CLI for AtomicFlow-F (Standard V5.3c).

Supports single structure files, multi-frame `.extxyz`/`.xyz`/`.traj` files, or
directories of `.cif`/`.vasp`/`POSCAR`/`.extxyz` structures.

Primary Mode (Default):
  - Pure 6-step force-free flow relaxation (Macro K=2 + Riemannian Micro K=3 + 1 PES readout)
  - 0 FIRE steps, 0 autograd passes, 0 Teacher calls (`ZeroTeacherFirewall(strict=True)`).

Optional Conservative Force & Stress Evaluation (`--conservative-forces`):
  - Uses the exact same locked 10L PES trunk (`forward_conservative`) to compute
    exact conservative atomic forces (-dE/dr, eV/A) and virial stresses (eV/A^3 & GPa)
    on the flow-relaxed structures.

Examples:
    # Relax a single CIF file (pure 6-step flow, 0 FIRE)
    python scripts/infer_crystals.py \
      --checkpoint checkpoints/autonomous_champion.pt \
      --input my_crystal.cif --output-dir ./infer_out

    # Batch relax a directory of CIFs and also compute conservative forces & stress
    python scripts/infer_crystals.py \
      --checkpoint checkpoints/autonomous_champion.pt \
      --input ./my_cifs/ --output-dir ./infer_out \
      --batch-size 32 --conservative-forces --save-cifs
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import numpy as np
import torch
import torch.nn.utils.parametrize as parametrize
from ase import Atoms
from ase.io import read as ase_read, write as ase_write

CODE_ROOT = Path(__file__).resolve().parents[1]
PROPHET_VENDOR = CODE_ROOT / "third_party" / "prophet"
for _p in (CODE_ROOT, PROPHET_VENDOR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from prophet_flow.eval.zero_teacher_firewall import (  # noqa: E402
    EV_PER_A3_TO_GPA,
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
    max_force_per_graph,
    stress_voigt_inf_gpa,
)
from prophet_flow.models.v51_energy_trunk_asvd import load_autonomous_cascade_any_version  # noqa: E402

SUPPORTED_EXTS = {".cif", ".vasp", ".poscar", ".extxyz", ".xyz", ".traj", ".json"}


def collect_input_structures(input_path: Path) -> List[Atoms]:
    """Load one or more ASE Atoms objects from a file or directory."""
    structures: List[Atoms] = []
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and (p.suffix.lower() in SUPPORTED_EXTS or p.name.upper().startswith("POSCAR"))
        )
        if not files:
            raise FileNotFoundError(f"No supported structure files found in directory: {input_path}")
        for fp in files:
            loaded = ase_read(str(fp), index=":")
            if isinstance(loaded, Atoms):
                loaded = [loaded]
            for idx, at in enumerate(loaded):
                if "material_id" not in at.info:
                    at.info["material_id"] = fp.stem if len(loaded) == 1 else f"{fp.stem}_{idx:04d}"
                structures.append(at)
        return structures

    if not input_path.is_file():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    loaded = ase_read(str(input_path), index=":")
    if isinstance(loaded, Atoms):
        loaded = [loaded]
    for idx, at in enumerate(loaded):
        if "material_id" not in at.info:
            at.info["material_id"] = input_path.stem if len(loaded) == 1 else f"{input_path.stem}_{idx:04d}"
        structures.append(at)
    return structures


def collate_atoms_batch(
    atoms_list: Sequence[Atoms],
    cascade: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z_list, frac_list, cell_list, batch_list = [], [], [], []
    for gi, at in enumerate(atoms_list):
        if not bool(np.all(at.pbc)):
            raise ValueError(f"Structure {at.info.get('material_id', gi)} must have full 3D PBC (pbc=[True,True,True]).")
        z_i = torch.as_tensor(at.get_atomic_numbers(), dtype=torch.long, device=device)
        frac_i = torch.as_tensor(at.get_scaled_positions(wrap=True), dtype=torch.float32, device=device)
        cell_i = torch.as_tensor(at.cell.array, dtype=torch.float32, device=device)
        z_list.append(z_i)
        frac_list.append(frac_i)
        cell_list.append(cell_i)
        batch_list.append(torch.full((len(at),), gi, dtype=torch.long, device=device))
    z_all = torch.cat(z_list, dim=0)
    species = cascade.pes_model.map_atomic_numbers(z_all)
    frac = torch.cat(frac_list, dim=0)
    cell = torch.stack(cell_list, dim=0)
    batch = torch.cat(batch_list, dim=0)
    return species, frac, cell, batch


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AtomicFlow-F general batch crystal relaxation & E/F inference.")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=CODE_ROOT / "checkpoints" / "autonomous_champion.pt",
        help="Path to AtomicFlow-F checkpoint (autonomous_champion.pt).",
    )
    ap.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input structure file (.cif/.vasp/.extxyz/.xyz/.traj) or directory of files.",
    )
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for relaxed structures and metrics.")
    ap.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', 'cuda:0', or 'cpu'.")
    ap.add_argument("--batch-size", type=int, default=32, help="Crystals per GPU batch (pure flow mode).")
    ap.add_argument(
        "--conservative-forces",
        action="store_true",
        help="Also compute exact conservative forces (-dE/dr) and virial stress on relaxed crystals.",
    )
    ap.add_argument(
        "--save-cifs",
        action="store_true",
        help="Also export individual relaxed structures as CIF files under <output-dir>/relaxed_cifs/.",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    atoms_all = collect_input_structures(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cif_dir = args.output_dir / "relaxed_cifs"
    if args.save_cifs:
        cif_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AtomicFlow-F] Loaded {len(atoms_all)} structures from {args.input} | device={device} | batch_size={args.batch_size}")

    relaxed_all: List[Atoms] = []
    summary_rows: List[dict[str, Any]] = []

    with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
        t_load = time.perf_counter()
        cascade = load_autonomous_cascade_any_version(
            bundle_or_path=str(args.checkpoint),
            device=device,
            max_total_params=V50_EXACT_TEACHER_PARAM_CEILING,
        )
        cascade.eval()
        cascade.requires_grad_(False)
        attest = fw.build_attestation(
            modules=[cascade],
            extra_shared_tensors=cascade.base_trunk_tensors.values(),
        )
        print(
            f"[ZeroTeacherFirewall] PASS | unique_params={attest['total_inference_loaded_params']:,} "
            f"| teacher_loaded={attest['teacher_loaded']} | load_s={time.perf_counter() - t_load:.2f}s"
        )

        t_inf0 = time.perf_counter()
        for start in range(0, len(atoms_all), max(1, int(args.batch_size))):
            chunk = atoms_all[start : start + max(1, int(args.batch_size))]
            species, frac, cell, batch = collate_atoms_batch(chunk, cascade, device)
            n_graphs = len(chunk)

            with torch.inference_mode(), parametrize.cached():
                res = cascade.relax_and_readout_batch(
                    species=species,
                    frac_coords=frac,
                    cell=cell,
                    batch=batch,
                    enable_dft_corrector=None,
                )

            raw_e = res["raw_energy_eV"].detach().cpu().numpy()
            e_pa = res["energy_per_atom"].detach().cpu().numpy()
            est_fmax = max_force_per_graph(res["pred_forces_terminal"], batch, n_graphs).detach().cpu().numpy()
            est_smax = stress_voigt_inf_gpa(res["pred_stress_terminal"]).detach().cpu().numpy()
            frac_rel_all = res["frac_relaxed"].detach().cpu().numpy()
            cell_rel_all = res["cell_relaxed"].detach().cpu().numpy()

            f_cons_all = None
            s_cons_all = None
            if args.conservative_forces:
                with torch.inference_mode(False):
                    out_c = cascade.pes_model.forward_conservative(
                        species=species,
                        frac_coords=res["frac_relaxed"].detach().clone(),
                        cell=res["cell_relaxed"].detach().clone(),
                        batch=batch,
                        enable_dft_corrector=False,
                        create_graph=False,
                    )
                f_cons_all = out_c["forces_cons"].detach().cpu().numpy()
                s_cons_all = out_c["stress_cons"].detach().cpu().numpy()

            offset = 0
            for gi, orig in enumerate(chunk):
                na = len(orig)
                mid = str(orig.info.get("material_id", f"struct_{start + gi:06d}"))
                rel = Atoms(
                    numbers=orig.get_atomic_numbers(),
                    scaled_positions=frac_rel_all[offset : offset + na],
                    cell=cell_rel_all[gi],
                    pbc=True,
                )
                rel.info["material_id"] = mid
                rel.info["energy_eV"] = float(raw_e[gi])
                rel.info["energy_per_atom_eV"] = float(e_pa[gi])

                row: dict[str, Any] = {
                    "material_id": mid,
                    "formula": rel.get_chemical_formula(),
                    "n_atoms": na,
                    "volume_A3": round(float(abs(np.linalg.det(cell_rel_all[gi]))), 6),
                    "energy_eV": round(float(raw_e[gi]), 6),
                    "energy_per_atom_eV": round(float(e_pa[gi]), 6),
                    "est_fmax_eV_A": round(float(est_fmax[gi]), 5),
                    "est_smax_GPa": round(float(est_smax[gi]), 5),
                }
                if f_cons_all is not None and s_cons_all is not None:
                    f_i = f_cons_all[offset : offset + na]
                    s_i = s_cons_all[gi]
                    rel.arrays["forces_cons_eV_A"] = f_i
                    rel.info["stress_cons_eV_A3"] = s_i.reshape(-1).tolist()
                    fmax_c = float(np.linalg.norm(f_i, axis=-1).max()) if na > 0 else 0.0
                    smax_c_gpa = float(np.max(np.abs(s_i)) * EV_PER_A3_TO_GPA)
                    row["cons_fmax_eV_A"] = round(fmax_c, 5)
                    row["cons_smax_GPa"] = round(smax_c_gpa, 5)

                relaxed_all.append(rel)
                summary_rows.append(row)
                if args.save_cifs:
                    ase_write(str(cif_dir / f"{mid}.cif"), rel)
                offset += na

        elapsed = time.perf_counter() - t_inf0

    extxyz_path = args.output_dir / "relaxed_structures.extxyz"
    ase_write(str(extxyz_path), relaxed_all, format="extxyz")

    csv_path = args.output_dir / "inference_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = args.output_dir / "inference_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "n_structures": len(summary_rows),
                "wall_time_sec": round(elapsed, 3),
                "ms_per_crystal": round(elapsed * 1000.0 / max(1, len(summary_rows)), 3),
                "conservative_forces_computed": bool(args.conservative_forces),
                "zero_teacher_attestation": {
                    "teacher_loaded": attest["teacher_loaded"],
                    "teacher_calls": attest["teacher_calls"],
                    "teacher_fire_steps": attest["teacher_fire_steps"],
                    "total_inference_loaded_params": attest["total_inference_loaded_params"],
                },
                "structures": summary_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[Done] {len(summary_rows)} structures in {elapsed:.2f}s ({elapsed * 1000.0 / max(1, len(summary_rows)):.2f} ms/crystal) "
        f"-> {extxyz_path}, {csv_path}, {json_path}"
    )


if __name__ == "__main__":
    main()
