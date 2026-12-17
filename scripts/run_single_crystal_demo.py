#!/usr/bin/env python3
"""Minimal End-to-End Inference Demo for AtomicFlow-F (Standard V5.3c, E + F).

Demonstrates:
  1. Loading the single 238 MB zero-teacher checkpoint (`autonomous_champion.pt`, 62,248,732 params,
     locked 10L conservative E+F trunk SHA-256 = 98aee694...885c) strictly inside
     `ZeroTeacherFirewall(strict=True)` (0 Teacher weights, 0 Teacher calls, 0 FIRE steps).
  2. PRIMARY PARADIGM: Performing 5-pass quotient-manifold Riemannian Flow relaxation
     (Macro K=2 + Micro K=3, 0 force evaluations, 0 FIRE steps) + 1x autonomous energy readout.
  3. CONSERVATIVE E + F INTERFACE: Optionally evaluating exact conservative forces (-dE/dr)
     and virial stresses via the same checkpoint's locked 10L PES trunk (`AtomicFlowCalculator`
     or `forward_conservative`) for phonons, MD, or diagnostics.

Usage:
    python scripts/run_single_crystal_demo.py \
        --checkpoint checkpoints/autonomous_champion.pt \
        --device auto --conservative-forces
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import numpy as np
import torch
import torch.nn.utils.parametrize as parametrize
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read, write as ase_write

CODE_ROOT = Path(__file__).resolve().parents[1]
PROPHET_VENDOR = CODE_ROOT / "third_party" / "prophet"
for p in (CODE_ROOT, PROPHET_VENDOR):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prophet_flow.eval.zero_teacher_firewall import (  # noqa: E402
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
    max_force_per_graph,
    stress_voigt_inf_gpa,
)
from prophet_flow.models.v51_energy_trunk_asvd import load_autonomous_cascade_any_version  # noqa: E402


def build_default_perturbed_silicon() -> Atoms:
    """Create a mildly rattled diamond-Si cell when no --input structure is provided."""
    atoms = bulk("Si", "diamond", a=5.55)
    rng = np.random.default_rng(2026)
    atoms.rattle(stdev=0.08, seed=2026)
    cell = atoms.cell.array * (1.0 + rng.uniform(-0.02, 0.02, size=(3, 3)))
    atoms.set_cell(0.5 * (cell + cell.T), scale_atoms=True)
    atoms.info["material_id"] = "demo-perturbed-Si"
    return atoms


def main() -> None:
    parser = argparse.ArgumentParser(description="AtomicFlow-F (V5.3c, E+F) standalone inference demo.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CODE_ROOT / "checkpoints" / "autonomous_champion.pt",
        help="Path to AtomicFlow-F autonomous_champion.pt (238 MB zero-teacher checkpoint).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional structure file readable by ASE (.cif, .vasp, .extxyz, .xyz). Defaults to perturbed Si.",
    )
    parser.add_argument("--index", type=int, default=0, help="Frame index if --input contains multiple structures.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', 'cuda:0', or 'cpu'.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save the relaxed structure.")
    parser.add_argument(
        "--conservative-forces",
        action="store_true",
        help="Also compute exact conservative forces (-dE/dr) and stress on the flow-relaxed crystal.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    atoms = ase_read(str(args.input), index=args.index) if args.input is not None else build_default_perturbed_silicon()
    mat_id = atoms.info.get("material_id", atoms.get_chemical_formula())
    print(f"[AtomicFlow-F] Input crystal: {mat_id} ({atoms.get_chemical_formula()}, {len(atoms)} atoms) | device={device}")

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
            f"(< {attest['teacher_param_ceiling']:,}) | teacher_loaded={attest['teacher_loaded']} "
            f"| load_time={time.perf_counter() - t_load:.2f}s"
        )

        z = torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device)
        species = cascade.pes_model.map_atomic_numbers(z)
        frac = torch.as_tensor(atoms.get_scaled_positions(wrap=True), dtype=torch.float32, device=device)
        cell = torch.as_tensor(atoms.cell.array, dtype=torch.float32, device=device).unsqueeze(0)
        batch = torch.zeros(len(atoms), dtype=torch.long, device=device)

        t0 = time.perf_counter()
        with torch.inference_mode(), parametrize.cached():
            res = cascade.relax_and_readout_batch(
                species=species,
                frac_coords=frac,
                cell=cell,
                batch=batch,
                enable_dft_corrector=None,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        raw_e = float(res["raw_energy_eV"].item())
        e_pa = float(res["energy_per_atom"].item())
        fmax = float(max_force_per_graph(res["pred_forces_terminal"], batch, 1).item())
        smax = float(stress_voigt_inf_gpa(res["pred_stress_terminal"]).item())
        relaxed = Atoms(
            numbers=atoms.get_atomic_numbers(),
            scaled_positions=res["frac_relaxed"].cpu().numpy(),
            cell=res["cell_relaxed"][0].cpu().numpy(),
            pbc=True,
        )
        relaxed.info["material_id"] = mat_id
        relaxed.info["energy_eV"] = raw_e

        print(
            f"[Primary 0-FIRE Pure Flow (2 Macro + 3 Micro + 1 PES Readout)] "
            f"latency={dt_ms:.2f} ms | E_raw={raw_e:.6f} eV ({e_pa:.6f} eV/atom) | "
            f"est_fmax={fmax:.4f} eV/A | est_smax={smax:.4f} GPa"
        )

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
            f_cons = out_c["forces_cons"].detach().cpu().numpy()
            s_cons = out_c["stress_cons"].detach().cpu().numpy()[0]
            fmax_c = float(np.linalg.norm(f_cons, axis=-1).max())
            print(
                f"[Conservative E+F Trunk (-dE/dr)] fmax_cons={fmax_c:.5f} eV/A | "
                f"stress_diag_eV_A3={np.diag(s_cons).round(6).tolist()}"
            )

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            ase_write(str(args.output), relaxed)
            print(f"[Saved] Relaxed structure written to {args.output}")


if __name__ == "__main__":
    main()
