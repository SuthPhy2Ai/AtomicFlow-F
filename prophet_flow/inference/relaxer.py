"""1-Step and Few-Step Batched GPU Crystal Relaxer & Matbench Pre-Relaxer Plugin.

Provides:
  - ProphetFlowRelaxer: 1-step (~1 ms/crystal, ZERO autograd) and K-step semigroup
    batched GPU crystal relaxation with native ASE Atoms / list[Atoms] interfaces.
  - ProphetFlowPreRelaxer: ASE Calculator wrapper & batch pre-processor designed to
    plug directly in front of matbench DeepawHalfCalculator or Prophet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from prophet_flow.models.mcsd_flow_backbone import DEFAULT_PROPHET_CKPT, ProphetFlowModel


class ProphetFlowRelaxer:
    """High-throughput 1-step & K-step GPU crystal structure relaxer."""

    def __init__(
        self,
        model: ProphetFlowModel,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if device is None:
            device = next(model.parameters()).device
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        self.dtype = dtype
        self.model = model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        prophet_base_ckpt: Union[str, Path] = DEFAULT_PROPHET_CKPT,
        device: Optional[Union[str, torch.device]] = None,
        use_ema: bool = True,
        n_layers: Optional[int] = None,
    ) -> "ProphetFlowRelaxer":
        """Load a trained ProphetFlowModel checkpoint (auto-detecting EMA / model keys & V3.3 heads)."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev_obj = torch.device(device)
        use_kern = dev_obj.type == "cuda" and torch.cuda.is_available()
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        if isinstance(payload, dict):
            cfg = payload.get("config", payload.get("model_config", {}))
            if not isinstance(cfg, dict):
                cfg = {}
            if use_ema and "ema_state_dict" in payload and payload["ema_state_dict"] is not None:
                sd = payload["ema_state_dict"]
            elif "model_state_dict" in payload:
                sd = payload["model_state_dict"]
            elif "state_dict" in payload:
                sd = payload["state_dict"]
            else:
                sd = payload
        else:
            cfg = {}
            sd = payload

        # Strip optional DDP "module." or AveragedModel prefixes
        cleaned_sd = {}
        for k, v in sd.items():
            if k == "n_averaged":
                continue
            nk = k[7:] if k.startswith("module.") else k
            cleaned_sd[nk] = v

        if n_layers is None:
            if "n_layers" in cfg:
                n_layers = int(cfg["n_layers"])
            else:
                layer_ids = [
                    int(k.split(".")[1])
                    for k in cleaned_sd
                    if k.startswith("layers.") and k.split(".")[1].isdigit()
                ]
                n_layers = (max(layer_ids) + 1) if layer_ids else 6

        has_edge_spring = bool(
            cfg.get("enable_edge_spring", False)
            or any(k.startswith("edge_spring_head.") for k in cleaned_sd)
        )
        model = ProphetFlowModel.from_pretrained_prophet(
            ckpt_path=prophet_base_ckpt,
            n_layers=n_layers,
            cond_dim=int(cfg.get("cond_dim", 256)),
            use_kernel=use_kern,
            enable_edge_spring=has_edge_spring,
            edge_spring_cutoff=float(cfg.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(cfg.get("edge_spring_hidden_dim", 128)),
            enable_wyckoff_seed=bool(cfg.get("enable_wyckoff_seed", False)),
            wyckoff_seed_amp_A=float(cfg.get("wyckoff_seed_amp_A", 0.0015)),
            wyckoff_shear_amp=float(cfg.get("wyckoff_shear_amp", 5.0e-4)),
            fp32_sh_and_step=bool(cfg.get("fp32_sh_and_step", False)),
            device=dev_obj,
        )
        model.load_state_dict_compat(cleaned_sd, use_kernel=use_kern)
        return cls(model=model, device=dev_obj)

    @torch.inference_mode()
    def relax_batch(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        steps: int = 1,
        reentrant_polish: bool = False,
        record_trajectory: bool = False,
    ) -> Dict[str, Any]:
        """Relax a batch of crystals in steps=1 (default) or steps=K passes.

        For steps=K with reentrant_polish=False, executes exact autonomous
        semigroup completion schedule lam_k = 1 / (K - k) (e.g. K=2: 0.5 -> 1.0),
        rebuilding the 7.0 A PBC neighbor graph on GPU at each step.
        If reentrant_polish=True, applies steps idempotent lam=1.0 passes.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        self.model.eval()
        sp = species.to(device=self.device, dtype=torch.long)
        fc = frac_coords.to(device=self.device, dtype=self.dtype)
        cl = cell.to(device=self.device, dtype=self.dtype)
        bt = batch.to(device=self.device, dtype=torch.long)
        B = cl.shape[0]

        traj: List[Dict[str, torch.Tensor]] = []
        if record_trajectory:
            traj.append({"step": 0, "frac": fc.clone(), "cell": cl.clone()})

        aux_e = torch.zeros(B, dtype=self.dtype, device=self.device)
        for k in range(steps):
            lam_val = 1.0 if reentrant_polish else (1.0 / float(steps - k))
            out = self.model(
                species=sp,
                frac_coords=fc,
                cell=cl,
                batch=bt,
                lam=lam_val,
                return_hidden=False,
            )
            fc = out["frac_next"]
            cl = out["cell_next"]
            aux_e = out["aux_energy_per_atom"]
            if record_trajectory:
                traj.append({"step": k + 1, "frac": fc.clone(), "cell": cl.clone()})

        return {
            "frac_relaxed": fc,
            "cell_relaxed": cl,
            "aux_energy_per_atom": aux_e,
            "trajectory": traj,
        }

    def relax_atoms_list(
        self,
        atoms_list: Sequence[Atoms],
        steps: int = 1,
        batch_size: int = 64,
        reentrant_polish: bool = False,
    ) -> List[Atoms]:
        """Relax a sequence of ASE Atoms objects in batched GPU chunks."""
        if len(atoms_list) == 0:
            return []

        relaxed_all: List[Atoms] = []
        for start in range(0, len(atoms_list), batch_size):
            chunk = atoms_list[start : start + batch_size]
            z_list, frac_list, cell_list, batch_list, counts = [], [], [], [], []

            for b_idx, at in enumerate(chunk):
                n = len(at)
                counts.append(n)
                z_list.append(torch.from_numpy(np.asarray(at.get_atomic_numbers(), dtype=np.int64)))
                frac_list.append(
                    torch.from_numpy(np.asarray(at.get_scaled_positions(wrap=True), dtype=np.float32))
                )
                cell_list.append(torch.from_numpy(np.asarray(at.cell.array, dtype=np.float32)))
                batch_list.append(torch.full((n,), b_idx, dtype=torch.long))

            z_cat = torch.cat(z_list, dim=0).to(self.device)
            species = self.model.map_atomic_numbers(z_cat)
            frac_cat = torch.cat(frac_list, dim=0).to(self.device, dtype=self.dtype)
            cell_cat = torch.stack(cell_list, dim=0).to(self.device, dtype=self.dtype)
            batch_cat = torch.cat(batch_list, dim=0).to(self.device)

            res = self.relax_batch(
                species=species,
                frac_coords=frac_cat,
                cell=cell_cat,
                batch=batch_cat,
                steps=steps,
                reentrant_polish=reentrant_polish,
            )

            frac_np = res["frac_relaxed"].detach().cpu().numpy()
            cell_np = res["cell_relaxed"].detach().cpu().numpy()
            aux_e_np = res["aux_energy_per_atom"].detach().cpu().numpy()

            offset = 0
            for b_idx, at in enumerate(chunk):
                n = counts[b_idx]
                new_at = at.copy()
                new_at.set_pbc(True)
                new_at.set_cell(cell_np[b_idx], scale_atoms=False)
                new_at.set_scaled_positions(frac_np[offset : offset + n])
                new_at.info = dict(at.info)
                new_at.info["prophet_flow_aux_e_per_atom"] = float(aux_e_np[b_idx])
                new_at.info["prophet_flow_steps"] = int(steps)
                relaxed_all.append(new_at)
                offset += n

        return relaxed_all

    def relax_atoms(
        self,
        atoms: Atoms,
        steps: int = 1,
        reentrant_polish: bool = False,
    ) -> Atoms:
        """Relax a single ASE Atoms structure."""
        return self.relax_atoms_list([atoms], steps=steps, batch_size=1, reentrant_polish=reentrant_polish)[0]


class ProphetFlowPreRelaxer(Calculator):
    """Drop-in 1-step pre-relaxer for Matbench Discovery (e.g. DeepawHalfCalculator / Prophet)."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        relaxer: ProphetFlowRelaxer,
        downstream_calc: Optional[Calculator] = None,
        steps: int = 1,
        reentrant_polish: bool = False,
        mutate_atoms_inplace: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.relaxer = relaxer
        self.downstream_calc = downstream_calc
        self.steps = int(steps)
        self.reentrant_polish = bool(reentrant_polish)
        self.mutate_atoms_inplace = bool(mutate_atoms_inplace)
        self.last_relaxed_atoms: Optional[Atoms] = None

    def pre_relax(
        self,
        atoms_or_list: Union[Atoms, Sequence[Atoms]],
        batch_size: int = 64,
    ) -> Union[Atoms, List[Atoms]]:
        """Pre-relax a single Atoms or batch Sequence[Atoms]."""
        if isinstance(atoms_or_list, Atoms):
            return self.relaxer.relax_atoms(
                atoms_or_list, steps=self.steps, reentrant_polish=self.reentrant_polish
            )
        return self.relaxer.relax_atoms_list(
            atoms_or_list,
            steps=self.steps,
            batch_size=batch_size,
            reentrant_polish=self.reentrant_polish,
        )

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties: List[str] = ["energy"],
        system_changes: List[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None

        relaxed = self.relaxer.relax_atoms(
            self.atoms, steps=self.steps, reentrant_polish=self.reentrant_polish
        )
        self.last_relaxed_atoms = relaxed
        if self.mutate_atoms_inplace:
            self.atoms.set_cell(relaxed.cell, scale_atoms=False)
            self.atoms.set_positions(relaxed.get_positions())

        if self.downstream_calc is not None:
            relaxed.calc = self.downstream_calc
            e_tot = float(relaxed.get_potential_energy())
            self.results["energy"] = e_tot
            self.results["free_energy"] = e_tot
            if "forces" in properties:
                self.results["forces"] = relaxed.get_forces().copy()
            if "stress" in properties:
                self.results["stress"] = relaxed.get_stress().copy()
        else:
            e_tot = float(relaxed.info["prophet_flow_aux_e_per_atom"]) * len(relaxed)
            self.results["energy"] = e_tot
            self.results["free_energy"] = e_tot
            self.results["forces"] = np.zeros((len(relaxed), 3), dtype=np.float64)
            self.results["stress"] = np.zeros((6,), dtype=np.float64)
