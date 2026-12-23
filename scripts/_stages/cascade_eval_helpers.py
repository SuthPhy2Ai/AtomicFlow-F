#!/usr/bin/env python3
"""Isolated V3.0 Pure-Student Cascade (`Macro K=2 + Micro K=2`) Full-256,963 WBM Evaluator.

STRICT PURE-STUDENT GUARANTEE:
  - 100% Pure-Student Geometry Relaxation: `K_macro = 2` (`Macro-Jump`) + `K_micro = 2` (`Micro-Refiner`)
    algebraic forward passes under `@torch.inference_mode()` (`0` autograd during relaxation!).
  - `teacher_fire_steps == 0` HARD-ASSERTED at initialization, per-batch, per-shard, and at shard-merge!
  - `BatchedProphetFIRE` is strictly forbidden and verified absent from module globals.
  - Prophet Teacher (`BatchedProphetEvaluator`) is invoked ONCE at the very end SOLELY for single-point
    terminal energy readout (with zero geometry updates), followed by official `MaterialsProject2020Compatibility`
    and verbatim `janosh/matbench-discovery` scoring (`official_matbench_leaderboard_metrics.json`).
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import io
import json
import sys
import time
import warnings
import zipfile
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

warnings.filterwarnings("ignore", message="Failed to guess oxidation states")
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.io import read as ase_read
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "scripts" / "_stages") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "_stages"))

from prophet_flow.data import (
    BatchedProphetEvaluator,
    compute_moyo_prototype,
    endpoint_hungarian_rmsd_and_strain,
)
from prophet_flow.eval import (
    compute_official_mp2020_e_form,
    evaluate_official_wbm_discovery,
    evaluate_official_wbm_geo_opt,
)
from prophet_flow.models import DEFAULT_PROPHET_CKPT, ProphetFlowModel
from prophet_flow.models.v30_micro_refiner import V30MicroRefinerModel

MATBENCH_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_FALLBACK_MACRO_CKPT = Path("checkpoints/base_trunk_6l.pt")
OFFICIAL_TRACK_NAME = "Open / OSCD (AtomicFlow V3.0 Pure-Student Cascade + Prophet-OAME-MBD Readout)"
MIN_FULL_WBM_VALID_PREDS = 256960


def _load_state_compat(model: torch.nn.Module, sd: Dict[str, torch.Tensor], use_kernel: bool) -> None:
    cleaned = {}
    for k, v in sd.items():
        if k == "n_averaged":
            continue
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    if hasattr(model, "load_state_dict_compat"):
        model.load_state_dict_compat(cleaned, use_kernel=use_kernel)
        return
    filtered = {k: v for k, v in cleaned.items() if ".tp." not in k}
    if use_kernel:
        model.load_state_dict(filtered, strict=True)
    else:
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        bad_missing = [k for k in missing if ".tp." not in k]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing}, unexpected={unexpected}")


def _resolve_micro_state_dict(
    mic_payload: Any,
    use_ema: bool = True,
    micro_state_key: str = "auto",
) -> Tuple[Dict[str, torch.Tensor], str]:
    """Resolve state_dict from a V3.0 MicroRefiner checkpoint supporting explicit `ema`/`swa`/`model` keys."""
    if not isinstance(mic_payload, dict):
        return mic_payload, "raw_state_dict"

    key_norm = str(micro_state_key or "auto").strip().lower()
    if key_norm in ("swa", "swa_state_dict"):
        if "swa_state_dict" not in mic_payload or mic_payload["swa_state_dict"] is None:
            raise KeyError("Requested --micro-state-key=swa_state_dict, but 'swa_state_dict' is not in checkpoint!")
        return mic_payload["swa_state_dict"], "swa_state_dict"
    if key_norm in ("ema", "ema_state_dict"):
        if "ema_state_dict" in mic_payload and mic_payload["ema_state_dict"] is not None:
            return mic_payload["ema_state_dict"], "ema_state_dict"
        if "model_state_dict" in mic_payload and mic_payload["model_state_dict"] is not None:
            return mic_payload["model_state_dict"], "model_state_dict"
        return mic_payload, "raw_state_dict"
    if key_norm in ("model", "model_state_dict"):
        if "model_state_dict" in mic_payload and mic_payload["model_state_dict"] is not None:
            return mic_payload["model_state_dict"], "model_state_dict"
        if "ema_state_dict" in mic_payload and mic_payload["ema_state_dict"] is not None:
            return mic_payload["ema_state_dict"], "ema_state_dict"
        return mic_payload, "raw_state_dict"

    # auto mode
    if use_ema and mic_payload.get("ema_state_dict") is not None:
        return mic_payload["ema_state_dict"], "ema_state_dict"
    if mic_payload.get("model_state_dict") is not None:
        return mic_payload["model_state_dict"], "model_state_dict"
    if mic_payload.get("swa_state_dict") is not None:
        return mic_payload["swa_state_dict"], "swa_state_dict"
    return mic_payload, "raw_state_dict"


def _split_atoms_by_max_batch_atoms(
    atoms_list: Sequence[Atoms],
    batch_size: int = 48,
    max_batch_atoms: int = 2048,
) -> List[List[Atoms]]:
    """Split a list of `Atoms` into sub-batches respecting both `batch_size` and `max_batch_atoms`."""
    if not atoms_list:
        return []
    bs = max(1, int(batch_size))
    max_at = max(1, int(max_batch_atoms))
    sub_batches: List[List[Atoms]] = []
    cur_list: List[Atoms] = []
    cur_atoms = 0
    for at in atoms_list:
        n_at = max(1, len(at))
        if cur_list and (len(cur_list) >= bs or (cur_atoms + n_at > max_at)):
            sub_batches.append(cur_list)
            cur_list = []
            cur_atoms = 0
        cur_list.append(at)
        cur_atoms += n_at
    if cur_list:
        sub_batches.append(cur_list)
    return sub_batches


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "cublas_status_alloc_failed" in msg


def resolve_v30_cascade_metadata(
    mic_cfg: Dict[str, Any],
    cli_macro_ckpt: Optional[Union[str, Path]] = None,
    cli_macro_steps: Optional[int] = None,
    cli_micro_steps: Optional[int] = None,
    warn: bool = True,
) -> tuple[Path, int, int]:
    """Auto-resolves parent Macro checkpoint & step counts from V3.0 checkpoint metadata with CLI mismatch warnings."""
    if int(mic_cfg.get("teacher_fire_steps", 0)) != 0:
        raise RuntimeError("PURE-STUDENT VIOLATION: Checkpoint metadata has non-zero teacher_fire_steps!")

    embedded_macro_ckpt = mic_cfg.get("macro_checkpoint", None)
    if cli_macro_ckpt is None:
        eff_macro_ckpt = Path(embedded_macro_ckpt) if embedded_macro_ckpt else DEFAULT_FALLBACK_MACRO_CKPT
    else:
        eff_macro_ckpt = Path(cli_macro_ckpt)
        if warn and embedded_macro_ckpt and eff_macro_ckpt.resolve() != Path(embedded_macro_ckpt).resolve():
            print(
                f"[WARNING] CLI --macro-checkpoint ({eff_macro_ckpt}) differs from micro_checkpoint metadata "
                f"({embedded_macro_ckpt})!",
                flush=True,
            )

    emb_mac_steps = int(mic_cfg.get("macro_steps", 2))
    if cli_macro_steps is None:
        eff_macro_steps = emb_mac_steps
    else:
        eff_macro_steps = int(cli_macro_steps)
        if warn and "macro_steps" in mic_cfg and eff_macro_steps != emb_mac_steps:
            print(
                f"[WARNING] CLI --macro-steps ({eff_macro_steps}) differs from micro_checkpoint metadata ({emb_mac_steps})!",
                flush=True,
            )

    emb_mic_steps = int(mic_cfg.get("micro_steps", 2))
    if cli_micro_steps is None:
        eff_micro_steps = emb_mic_steps
    else:
        eff_micro_steps = int(cli_micro_steps)
        if warn and "micro_steps" in mic_cfg and eff_micro_steps != emb_mic_steps:
            print(
                f"[WARNING] CLI --micro-steps ({eff_micro_steps}) differs from micro_checkpoint metadata ({emb_mic_steps})!",
                flush=True,
            )

    return eff_macro_ckpt, eff_macro_steps, eff_micro_steps


class V30CascadePureStudentRelaxer:
    """100% Pure-Student Two-Stage (`Macro-Jump K=2` + `Micro-Refiner K=2`) Batched Crystal Relaxer."""

    teacher_fire_steps: int = 0

    def __init__(
        self,
        macro_model: ProphetFlowModel,
        micro_model: V30MicroRefinerModel,
        macro_steps: int = 2,
        micro_steps: int = 2,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if "BatchedProphetFIRE" in globals():
            raise RuntimeError("PURE-STUDENT VIOLATION: BatchedProphetFIRE must never be imported in V3.0 evaluator!")
        if macro_steps < 1 or micro_steps < 1:
            raise ValueError(f"Expected macro_steps >= 1 and micro_steps >= 1, got ({macro_steps}, {micro_steps})")
        if device is None:
            device = next(micro_model.parameters()).device
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        self.dtype = dtype
        self.macro_steps = int(macro_steps)
        self.micro_steps = int(micro_steps)
        self.teacher_fire_steps = 0
        self.macro_checkpoint_resolved: str = ""
        self.micro_state_key_resolved: str = "ema_state_dict"

        self.macro_model = macro_model.to(device=self.device, dtype=self.dtype)
        self.macro_model.eval()
        self.macro_model.requires_grad_(False)

        self.micro_model = micro_model.to(device=self.device, dtype=self.dtype)
        self.micro_model.eval()
        self.micro_model.requires_grad_(False)

    @classmethod
    def from_checkpoints(
        cls,
        macro_ckpt_path: Optional[Union[str, Path]],
        micro_ckpt_path: Union[str, Path],
        prophet_base_ckpt: Union[str, Path] = DEFAULT_PROPHET_CKPT,
        macro_steps: Optional[int] = None,
        micro_steps: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        use_ema: bool = True,
        micro_state_key: str = "auto",
    ) -> "V30CascadePureStudentRelaxer":
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dev_obj = torch.device(device)
        use_kernel = dev_obj.type == "cuda"

        mic_payload = torch.load(micro_ckpt_path, map_location="cpu", weights_only=False)
        mic_cfg = mic_payload.get("config", {}) if isinstance(mic_payload, dict) else {}
        eff_macro_ckpt, eff_macro_steps, eff_micro_steps = resolve_v30_cascade_metadata(
            mic_cfg=mic_cfg,
            cli_macro_ckpt=macro_ckpt_path,
            cli_macro_steps=macro_steps,
            cli_micro_steps=micro_steps,
            warn=True,
        )
        if not eff_macro_ckpt.is_file():
            raise FileNotFoundError(f"Macro-Jump checkpoint not found: {eff_macro_ckpt}")

        mac_payload = torch.load(eff_macro_ckpt, map_location="cpu", weights_only=False)
        mac_cfg = mac_payload.get("config", mac_payload.get("model_config", {})) if isinstance(mac_payload, dict) else {}
        mac_sd = (
            (mac_payload.get("ema_state_dict") if use_ema else None)
            or mac_payload.get("model_state_dict")
            or mac_payload
            if isinstance(mac_payload, dict)
            else mac_payload
        )
        mac_layers = int(mac_cfg.get("n_layers", 6))
        mac_cond = int(mac_cfg.get("cond_dim", 256))
        mac_edge_spring = bool(mac_cfg.get("enable_edge_spring", False)) or any(
            k.startswith("edge_spring_head.") or k.startswith("module.edge_spring_head.") for k in mac_sd
        )
        mac_es_cutoff = float(mac_cfg.get("edge_spring_cutoff", 4.5))
        mac_es_hdim = int(mac_cfg.get("edge_spring_hidden_dim", 128))
        mac_wyckoff = bool(mac_cfg.get("enable_wyckoff_seed", False))
        mac_wyckoff_amp = float(mac_cfg.get("wyckoff_seed_amp_A", 0.0015))
        mac_wyckoff_shear = float(mac_cfg.get("wyckoff_shear_amp", 5.0e-4))
        mac_fp32_sh = bool(mac_cfg.get("fp32_sh_and_step", False))

        if use_kernel:
            macro_model = ProphetFlowModel.from_pretrained_prophet(
                ckpt_path=prophet_base_ckpt,
                n_layers=mac_layers,
                cond_dim=mac_cond,
                use_kernel=True,
                device=dev_obj,
                enable_edge_spring=mac_edge_spring,
                edge_spring_cutoff=mac_es_cutoff,
                edge_spring_hidden_dim=mac_es_hdim,
                enable_wyckoff_seed=mac_wyckoff,
                wyckoff_seed_amp_A=mac_wyckoff_amp,
                wyckoff_shear_amp=mac_wyckoff_shear,
                fp32_sh_and_step=mac_fp32_sh,
            )
        else:
            with open(prophet_base_ckpt, "rb") as pf:
                pcfg = json.loads(pf.readline().decode())
                _ = io.BytesIO(pf.read())
            anums = [int(z) for z in pcfg["atomic_numbers"]]
            aenes = [float(pcfg["atom_energies"][str(z)]) for z in anums]
            macro_model = ProphetFlowModel(
                n_species=len(anums),
                lmax=int(pcfg["lmax"]),
                hidden_irreps=pcfg["hidden_irreps"],
                n_layers=mac_layers,
                cutoffs=pcfg["cutoffs"],
                radial_basis_size=int(pcfg["radial_basis_size"]),
                radial_mlp_size=int(pcfg["radial_mlp_size"]),
                radial_mlp_layers=int(pcfg["radial_mlp_layers"]),
                radial_polynomial_p=float(pcfg["radial_polynomial_p"]),
                mlp_init_scale=float(pcfg["mlp_init_scale"]),
                index_weights=bool(pcfg["index_weights"]),
                layer_norm=bool(pcfg["layer_norm"]),
                shift=float(pcfg["shift"]),
                scale=float(pcfg["scale"]),
                avg_n_neighbors=float(pcfg["avg_n_neighbors"]),
                atom_energies=aenes,
                atomic_numbers=anums,
                use_kernel=False,
                model_name=pcfg.get("model_name", "prophet-06"),
                cond_dim=mac_cond,
                enable_edge_spring=mac_edge_spring,
                edge_spring_cutoff=mac_es_cutoff,
                edge_spring_hidden_dim=mac_es_hdim,
                enable_wyckoff_seed=mac_wyckoff,
                wyckoff_seed_amp_A=mac_wyckoff_amp,
                wyckoff_shear_amp=mac_wyckoff_shear,
                fp32_sh_and_step=mac_fp32_sh,
            ).to(dev_obj)
        macro_model.load_state_dict_compat(mac_sd, use_kernel=use_kernel)

        mic_sd, resolved_state_key = _resolve_micro_state_dict(
            mic_payload, use_ema=use_ema, micro_state_key=micro_state_key
        )
        has_edge_spring = bool(mic_cfg.get("enable_edge_spring", False)) or any(
            k.startswith("edge_spring_head.") or k.startswith("module.edge_spring_head.") for k in mic_sd
        )
        has_secant_memory = bool(mic_cfg.get("enable_secant_memory", False)) or any(
            V30MicroRefinerModel.is_secant_param_key(k) for k in mic_sd
        )
        micro_model = V30MicroRefinerModel.from_pretrained_prophet(
            ckpt_path=prophet_base_ckpt,
            n_layers=int(mic_cfg.get("n_layers", 6)),
            cond_dim=int(mic_cfg.get("cond_dim", 256)),
            max_disp_A=float(mic_cfg.get("max_disp_A", 0.50)),
            max_strain=float(mic_cfg.get("max_strain", 0.10)),
            enable_edge_spring=has_edge_spring,
            edge_spring_cutoff=float(mic_cfg.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(mic_cfg.get("edge_spring_hidden_dim", 128)),
            enable_secant_memory=has_secant_memory,
            use_kernel=use_kernel,
            device=dev_obj,
        )
        _load_state_compat(micro_model, mic_sd, use_kernel=use_kernel)

        inst = cls(
            macro_model=macro_model,
            micro_model=micro_model,
            macro_steps=eff_macro_steps,
            micro_steps=eff_micro_steps,
            device=dev_obj,
        )
        inst.macro_checkpoint_resolved = str(eff_macro_ckpt)
        inst.micro_state_key_resolved = resolved_state_key
        return inst

    @torch.no_grad()
    def relax_batch(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
    ) -> Dict[str, Any]:
        """Runs pure-student `Macro (K=2) -> Micro (K=2)` cascade (`0` autograd, `0` teacher FIRE steps!)."""
        assert self.teacher_fire_steps == 0, f"PURE-STUDENT VIOLATION: teacher_fire_steps={self.teacher_fire_steps}"
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)

        sp = species.to(device=self.device, dtype=torch.long)
        fc = frac_coords.to(device=self.device, dtype=self.dtype)
        cl = cell.to(device=self.device, dtype=self.dtype)
        bt = batch.to(device=self.device, dtype=torch.long)
        B = int(cl.shape[0])

        # Stage 1: Coarse Macro-Jump (K_macro passes: 0.5 -> 1.0)
        for k_m in range(self.macro_steps):
            lam_m = 1.0 / float(self.macro_steps - k_m)
            out_m = self.macro_model(
                species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_m, return_hidden=False
            )
            fc = out_m["frac_next"]
            cl = out_m["cell_next"]

        fc_after_macro = fc.clone()
        cl_after_macro = cl.clone()

        # Stage 2: Fine Micro-Refiner (K_micro passes: 0.5 -> 1.0)
        aux_e = torch.zeros((B,), dtype=self.dtype, device=self.device)
        sec_u: Optional[Dict[str, torch.Tensor]] = None
        for k_u in range(self.micro_steps):
            lam_u = 1.0 / float(self.micro_steps - k_u)
            if getattr(self.micro_model, "enable_secant_memory", False) or hasattr(self.micro_model, "is_secant_param_key"):
                out_u = self.micro_model(
                    species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_u, return_hidden=False, secant_state=sec_u
                )
            else:
                out_u = self.micro_model(
                    species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_u, return_hidden=False
                )
            fc = out_u["frac_next"]
            cl = out_u["cell_next"]
            sec_u = out_u.get("secant_state", None)
            if "aux_energy_per_atom" in out_u:
                aux_e = out_u["aux_energy_per_atom"]

        assert self.teacher_fire_steps == 0
        return {
            "frac_macro": fc_after_macro,
            "cell_macro": cl_after_macro,
            "frac_relaxed": fc,
            "cell_relaxed": cl,
            "aux_energy_per_atom": aux_e,
            "teacher_fire_steps": 0,
        }

    def _relax_single_subchunk(self, chunk: Sequence[Atoms]) -> List[Atoms]:
        total_passes = self.macro_steps + self.micro_steps
        z_list, frac_list, cell_list, batch_list, counts = [], [], [], [], []
        for b_idx, at in enumerate(chunk):
            n = len(at)
            counts.append(n)
            z_list.append(torch.from_numpy(np.asarray(at.get_atomic_numbers(), dtype=np.int64)))
            frac_list.append(torch.from_numpy(np.asarray(at.get_scaled_positions(wrap=True), dtype=np.float32)))
            cell_list.append(torch.from_numpy(np.asarray(at.cell.array, dtype=np.float32)))
            batch_list.append(torch.full((n,), b_idx, dtype=torch.long))

        z_cat = torch.cat(z_list, dim=0).to(self.device)
        species = self.macro_model.map_atomic_numbers(z_cat)
        frac_cat = torch.cat(frac_list, dim=0).to(self.device, dtype=self.dtype)
        cell_cat = torch.stack(cell_list, dim=0).to(self.device, dtype=self.dtype)
        batch_cat = torch.cat(batch_list, dim=0).to(self.device)

        res = self.relax_batch(species=species, frac_coords=frac_cat, cell=cell_cat, batch=batch_cat)
        assert int(res["teacher_fire_steps"]) == 0

        frac_np = res["frac_relaxed"].detach().cpu().numpy()
        cell_np = res["cell_relaxed"].detach().cpu().numpy()
        aux_e_np = res["aux_energy_per_atom"].detach().cpu().numpy()

        relaxed_sub: List[Atoms] = []
        offset = 0
        for b_idx, at in enumerate(chunk):
            n = counts[b_idx]
            new_at = at.copy()
            new_at.set_pbc(True)
            new_at.set_cell(cell_np[b_idx], scale_atoms=False)
            new_at.set_scaled_positions(frac_np[offset : offset + n])
            new_at.info = dict(at.info)
            new_at.info["prophet_flow_aux_e_per_atom"] = float(aux_e_np[b_idx])
            new_at.info["v30_macro_steps"] = int(self.macro_steps)
            new_at.info["v30_micro_steps"] = int(self.micro_steps)
            new_at.info["v30_total_student_passes"] = int(total_passes)
            new_at.info["teacher_fire_steps"] = 0
            relaxed_sub.append(new_at)
            offset += n
        return relaxed_sub

    def _relax_subchunk_with_oom_retry(self, chunk: Sequence[Atoms]) -> List[Atoms]:
        try:
            return self._relax_single_subchunk(chunk)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc) or len(chunk) <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(chunk) // 2
            return self._relax_subchunk_with_oom_retry(chunk[:mid]) + self._relax_subchunk_with_oom_retry(chunk[mid:])

    def relax_atoms_list(
        self,
        atoms_list: Sequence[Atoms],
        batch_size: int = 48,
        max_batch_atoms: int = 2048,
    ) -> List[Atoms]:
        assert self.teacher_fire_steps == 0
        if len(atoms_list) == 0:
            return []

        relaxed_all: List[Atoms] = []
        sub_batches = _split_atoms_by_max_batch_atoms(
            atoms_list, batch_size=batch_size, max_batch_atoms=max_batch_atoms
        )
        for sub_chunk in sub_batches:
            relaxed_all.extend(self._relax_subchunk_with_oom_retry(sub_chunk))
        return relaxed_all


def _safe_evaluate_prophet_batch_on_atoms(
    eval05_mod: Any,
    evaluator: BatchedProphetEvaluator,
    atoms_list: Sequence[Atoms],
    batch_size: int = 48,
    max_batch_atoms: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-point terminal energy/force/stress readout with `max_batch_atoms` sub-batching and OOM bisection."""
    if not atoms_list:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty

    def _eval_chunk(chunk: Sequence[Atoms]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            e_arr, f_arr, s_arr = eval05_mod.evaluate_prophet_batch_on_atoms(evaluator, list(chunk))
            return np.asarray(e_arr), np.asarray(f_arr), np.asarray(s_arr)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc) or len(chunk) <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(chunk) // 2
            e1, f1, s1 = _eval_chunk(chunk[:mid])
            e2, f2, s2 = _eval_chunk(chunk[mid:])
            return (
                np.concatenate([e1, e2], axis=0),
                np.concatenate([f1, f2], axis=0),
                np.concatenate([s1, s2], axis=0),
            )

    sub_batches = _split_atoms_by_max_batch_atoms(
        atoms_list, batch_size=batch_size, max_batch_atoms=max_batch_atoms
    )
    e_parts, f_parts, s_parts = [], [], []
    for sub in sub_batches:
        e_s, f_s, s_s = _eval_chunk(sub)
        e_parts.append(e_s)
        f_parts.append(f_s)
        s_parts.append(s_s)
    return (
        np.concatenate(e_parts, axis=0),
        np.concatenate(f_parts, axis=0),
        np.concatenate(s_parts, axis=0),
    )


def run_v30_shard(args: argparse.Namespace) -> None:
    if int(args.teacher_fire_steps) != 0:
        raise ValueError(
            f"PURE-STUDENT RULE VIOLATION: teacher_fire_steps must be strictly 0, got {args.teacher_fire_steps}!"
        )

    eval05 = importlib.import_module("wbm_eval_helpers")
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
                    assert int(r.get("teacher_fire_steps", 0)) == 0
                    done_ids.add(str(r["material_id"]))

    relaxer = V30CascadePureStudentRelaxer.from_checkpoints(
        macro_ckpt_path=args.macro_checkpoint,
        micro_ckpt_path=args.micro_checkpoint,
        prophet_base_ckpt=args.prophet_ckpt,
        macro_steps=args.macro_steps,
        micro_steps=args.micro_steps,
        device=args.device,
        use_ema=True,
        micro_state_key=getattr(args, "micro_state_key", "auto"),
    )
    assert relaxer.teacher_fire_steps == 0
    eff_macro_steps = int(relaxer.macro_steps)
    eff_micro_steps = int(relaxer.micro_steps)
    total_student_steps = eff_macro_steps + eff_micro_steps

    use_kernel = torch.device(args.device).type == "cuda"
    evaluator = BatchedProphetEvaluator(
        checkpoint_path=args.prophet_ckpt,
        device=args.device,
        use_kernel=use_kernel,
    )

    from ase.data import chemical_symbols

    supported_syms = {chemical_symbols[int(z)] for z in evaluator.atom_indices.keys()}
    target_ids = [mid for mid in eval05.collect_target_ids(args, supported_syms) if mid not in done_ids]
    total_n = len(target_ids)
    if total_n == 0:
        print(f"[V3.0 WBM Shard {args.shard_id}/{args.num_shards}] Nothing remaining to evaluate.", flush=True)
        return

    cse_map = eval05.load_wbm_cse_map(args.data_dir, target_ids=set(target_ids))
    ref_energies = eval05.load_mp_elemental_ref_energies(args.data_dir)
    compat = MaterialsProject2020Compatibility()

    init_zip_path = args.data_dir / "wbm" / "2024-08-04-wbm-initial-atoms.extxyz.zip"
    dft_zip_path = args.data_dir / "wbm" / "2024-08-04-wbm-relaxed-atoms.extxyz.zip"
    bs = int(args.batch_size)
    max_batch_atoms = int(getattr(args, "max_batch_atoms", 2048) or 2048)

    with zipfile.ZipFile(init_zip_path, "r") as zf_init:
        zf_dft = zipfile.ZipFile(dft_zip_path, "r") if args.compare_dft_relaxed else None
        geo_fh = gzip.open(shard_geo_jsonl, "at", encoding="utf-8") if args.export_geo_opt_jsonl else None
        try:
            warm_ids = target_ids[: min(2, total_n)]
            warm_atoms = [
                ase_read(StringIO(zf_init.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
                for mid in warm_ids
            ]
            _ = relaxer.relax_atoms_list(warm_atoms, batch_size=len(warm_atoms), max_batch_atoms=max_batch_atoms)
            _ = _safe_evaluate_prophet_batch_on_atoms(
                eval05, evaluator, warm_atoms, batch_size=len(warm_atoms), max_batch_atoms=max_batch_atoms
            )
            if torch.cuda.is_available() and relaxer.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(relaxer.device)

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
                        chunk_dft = [
                            ase_read(StringIO(zf_dft.read(f"{mid}.extxyz").decode("utf-8")), format="extxyz")
                            for mid in chunk_ids
                        ]

                    if torch.cuda.is_available() and relaxer.device.type == "cuda":
                        torch.cuda.synchronize()
                    t_r0 = time.perf_counter()
                    chunk_relaxed = relaxer.relax_atoms_list(
                        chunk_init, batch_size=bs, max_batch_atoms=max_batch_atoms
                    )
                    if torch.cuda.is_available() and relaxer.device.type == "cuda":
                        torch.cuda.synchronize()
                    relax_ms_each = (time.perf_counter() - t_r0) * 1000.0 / len(chunk_init)

                    # Single-point terminal energy readout ONLY (zero geometry update!)
                    t_e0 = time.perf_counter()
                    raw_energies, fmax_arr, smax_arr = _safe_evaluate_prophet_batch_on_atoms(
                        eval05, evaluator, chunk_relaxed, batch_size=bs, max_batch_atoms=max_batch_atoms
                    )
                    if torch.cuda.is_available() and relaxer.device.type == "cuda":
                        torch.cuda.synchronize()
                    eval_ms_each = (time.perf_counter() - t_e0) * 1000.0 / len(chunk_init)

                    for i, (mid, at_init, at_rel) in enumerate(zip(chunk_ids, chunk_init, chunk_relaxed)):
                        assert int(at_rel.info.get("teacher_fire_steps", -1)) == 0
                        raw_e = float(raw_energies[i])
                        cse_dict = cse_map.pop(mid, None)
                        corr_e, mp_corr, mp_applied = eval05.apply_mp2020_correction(at_rel, raw_e, cse_dict, compat)
                        syms = at_rel.get_chemical_symbols()
                        e_form_pred = (
                            (corr_e - sum(ref_energies[s] for s in syms)) / len(at_rel)
                            if all(s in ref_energies for s in syms)
                            else None
                        )
                        rec: Dict[str, Any] = {
                            "material_id": mid,
                            "status": "ok",
                            "formula": at_rel.get_chemical_formula(),
                            "natoms": len(at_rel),
                            "steps": total_student_steps,
                            "macro_steps": eff_macro_steps,
                            "micro_steps": eff_micro_steps,
                            "teacher_fire_steps": 0,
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
                    jf.flush()
                    if geo_fh is not None:
                        geo_fh.flush()
        finally:
            if zf_dft is not None:
                zf_dft.close()
            if geo_fh is not None:
                geo_fh.close()


def merge_v30_shards_and_score(args: argparse.Namespace) -> Dict[str, Any]:
    if int(args.teacher_fire_steps) != 0:
        raise ValueError("PURE-STUDENT VIOLATION: teacher_fire_steps must be strictly 0!")

    eval05 = importlib.import_module("wbm_eval_helpers")
    out_dir: Path = args.output_dir
    expected_shards = int(getattr(args, "num_shards", 0) or 0)
    if expected_shards > 0:
        shard_files = sorted(out_dir.glob(f"wbm_shard_*_of_{expected_shards:03d}.jsonl"))
        if not shard_files and expected_shards == 1:
            shard_files = sorted(out_dir.glob("wbm_shard_*_of_*.jsonl"))
        elif len(shard_files) != expected_shards:
            raise RuntimeError(
                f"Expected {expected_shards} shard JSONL files matching "
                f"wbm_shard_*_of_{expected_shards:03d}.jsonl in {out_dir}, found {len(shard_files)}: "
                f"{[sf.name for sf in shard_files]}"
            )
    else:
        shard_files = sorted(out_dir.glob("wbm_shard_*_of_*.jsonl"))

    if not shard_files:
        raise FileNotFoundError(f"No shard JSONL files found in {out_dir}")

    records_by_id: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if (
                r.get("status") == "ok"
                and r.get("material_id")
                and r.get("e_form_pred_eV_per_atom") is not None
            ):
                if int(r.get("teacher_fire_steps", -1)) != 0:
                    raise RuntimeError(
                        f"PURE-STUDENT VIOLATION in {sf}: material {r.get('material_id')} has teacher_fire_steps={r.get('teacher_fire_steps')}!"
                    )
                records_by_id[str(r["material_id"])] = r

    is_full_wbm_run = (
        getattr(args, "sample_size", None) is None
        and getattr(args, "limit", None) is None
        and not bool(getattr(args, "allow_partial_merge", False))
    )
    if is_full_wbm_run and len(records_by_id) < MIN_FULL_WBM_VALID_PREDS:
        raise RuntimeError(
            f"Incomplete Full-WBM evaluation in {out_dir}: only {len(records_by_id):,} valid predictions "
            f"(expected >= {MIN_FULL_WBM_VALID_PREDS:,} of 256,963). "
            f"Pass --allow-partial-merge or --sample-size/--limit if intentional."
        )

    ok_records = list(records_by_id.values())
    df = pd.DataFrame(ok_records).set_index("material_id")
    df_summary = pd.read_csv(eval05._resolve_wbm_summary_csv(args.data_dir)).set_index("material_id")

    merged_geo_jsonl = eval05._merge_geo_opt_shards_if_present(out_dir)
    geo_n = int(getattr(args, "compute_official_geo_opt_n", 0) or 0)
    run_full_geo = bool(getattr(args, "compute_official_geo_opt", False))
    loaded_geo_structs: Optional[Dict[str, Any]] = None
    if merged_geo_jsonl is not None and (run_full_geo or geo_n > 0):
        loaded_geo_structs = eval05._load_geo_opt_jsonl_gz(
            merged_geo_jsonl, limit=(geo_n if geo_n > 0 and not run_full_geo else None)
        )

    if (
        loaded_geo_structs is not None
        and run_full_geo
        and "raw_energy_eV" in df.columns
        and len(loaded_geo_structs) >= MIN_FULL_WBM_VALID_PREDS
    ):
        df_kemio_mp = compute_official_mp2020_e_form(
            df["raw_energy_eV"].to_dict(),
            loaded_geo_structs,
            data_dir=args.data_dir,
            df_wbm_summary=df_summary,
            rayon_threads=int(args.geo_opt_workers),
        )
        df["e_form_per_atom"] = df_kemio_mp["e_form_per_atom"]
        df["e_form_pred_eV_per_atom"] = df_kemio_mp["e_form_per_atom"]
    else:
        df["e_form_pred_eV_per_atom"] = df["e_form_pred_eV_per_atom"].round(4)
        df["e_form_per_atom"] = df["e_form_pred_eV_per_atom"]

    official_disc = evaluate_official_wbm_discovery(df_summary, df["e_form_pred_eV_per_atom"])
    legacy_csv = Path(args.data_dir) / "wbm" / "2023-12-13-wbm-summary.csv.gz"
    legacy_disc = (
        evaluate_official_wbm_discovery(
            pd.read_csv(legacy_csv).set_index("material_id"), df["e_form_pred_eV_per_atom"]
        )
        if legacy_csv.is_file()
        else None
    )

    merged_csv = out_dir / "wbm_predictions_merged.csv.gz"
    df.reset_index().to_csv(merged_csv, index=False, compression="gzip")

    official_geo_opt: Optional[Dict[str, Any]] = None
    if loaded_geo_structs:
        official_geo_opt = evaluate_official_wbm_geo_opt(
            loaded_geo_structs,
            data_dir=args.data_dir,
            symprecs=(1e-2, 1e-5),
            ltol=0.2,
            stol=1.0,
            angle_tol=5.0,
            scale=False,
            max_workers=int(args.geo_opt_workers),
        )

    diagnostics: Dict[str, Any] = {
        "relax_latency_mean_ms": round(float(df["relax_wall_ms"].mean()), 3),
        "total_latency_mean_ms": round(float(df["total_wall_ms"].mean()), 3),
        "residual_fmax_median_eV_A": round(float(df["max_force_eV_per_A"].median()), 4),
        "residual_smax_median_GPa": round(float(df["max_stress_GPa"].median()), 4),
    }
    if "rmsd_vs_dft_relaxed_A" in df.columns and df["rmsd_vs_dft_relaxed_A"].notna().any():
        diagnostics["diagnostic_cartesian_A_not_official_leaderboard_rmsd"] = {
            "n_subset": int(df["rmsd_vs_dft_relaxed_A"].notna().sum()),
            "init_cartesian_rmsd_A_mean": round(float(df["init_rmsd_vs_dft_A"].mean()), 4),
            "relaxed_cartesian_rmsd_A_mean": round(float(df["rmsd_vs_dft_relaxed_A"].mean()), 4),
            "relaxed_cartesian_rmsd_A_median": round(float(df["rmsd_vs_dft_relaxed_A"].median()), 4),
            "spg_match_1e2_rate": round(float(df["spg_match_dft"].mean()), 4),
        }

    mic_cfg: Dict[str, Any] = {}
    if args.micro_checkpoint is not None and Path(args.micro_checkpoint).is_file():
        mic_payload = torch.load(args.micro_checkpoint, map_location="cpu", weights_only=False)
        if isinstance(mic_payload, dict):
            mic_cfg = mic_payload.get("config", {})
    elif len(df) > 0:
        mac_s_ser = df["macro_steps"].dropna() if "macro_steps" in df.columns else pd.Series([], dtype=float)
        mic_s_ser = df["micro_steps"].dropna() if "micro_steps" in df.columns else pd.Series([], dtype=float)
        mic_cfg = {
            "macro_steps": int(mac_s_ser.iloc[0]) if len(mac_s_ser) > 0 else 2,
            "micro_steps": int(mic_s_ser.iloc[0]) if len(mic_s_ser) > 0 else 2,
        }
    eff_macro_ckpt, eff_macro_steps, eff_micro_steps = resolve_v30_cascade_metadata(
        mic_cfg=mic_cfg,
        cli_macro_ckpt=args.macro_checkpoint,
        cli_macro_steps=args.macro_steps,
        cli_micro_steps=args.micro_steps,
        warn=bool(getattr(args, "merge_shards", False)),
    )
    total_student_steps = eff_macro_steps + eff_micro_steps
    official_payload: Dict[str, Any] = {
        "track": OFFICIAL_TRACK_NAME,
        "scorer_version": "v3.1.0-mbd-v1.3.1-kemio (janosh/matbench-discovery 2026-11-19 + rmsd_auc verbatim parity)",
        "pure_student_compliance": {
            "is_pure_student": True,
            "macro_checkpoint": str(eff_macro_ckpt),
            "micro_checkpoint": str(args.micro_checkpoint),
            "micro_state_key": str(getattr(args, "micro_state_key", "auto")),
            "macro_steps": eff_macro_steps,
            "micro_steps": eff_micro_steps,
            "total_student_forward_passes": total_student_steps,
            "teacher_fire_steps": 0,
            "teacher_role": "single_point_terminal_energy_readout_only",
        },
        "predictions_source": str(merged_csv.resolve()),
        "steps": total_student_steps,
        "reference_dataset": official_disc["reference_info"],
        "discovery": {
            "uniq_protos": official_disc["uniq_protos"],
            "full_test_set": official_disc["full_test_set"],
            "leaderboard_round3": official_disc["leaderboard_round3"],
        },
        **({"discovery_legacy_2023": legacy_disc} if legacy_disc is not None else {}),
        "diagnostics": diagnostics,
    }
    if merged_geo_jsonl is not None:
        official_payload["geo_opt_structures_jsonl"] = str(merged_geo_jsonl.resolve())
    if official_geo_opt is not None:
        official_payload["geo_opt"] = official_geo_opt

    out_json = out_dir / "official_matbench_leaderboard_metrics.json"
    out_tmp = out_dir / "official_matbench_leaderboard_metrics.json.tmp"
    out_tmp.write_text(json.dumps(official_payload, indent=2) + "\n", encoding="utf-8")
    out_tmp.replace(out_json)
    print(json.dumps(official_payload, indent=2), flush=True)
    return official_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isolated V3.0 Pure-Student Cascade Full-256,963 WBM Evaluator.")
    p.add_argument(
        "--macro-checkpoint",
        "--macro_checkpoint",
        dest="macro_checkpoint",
        type=Path,
        default=None,
        help="Optional override; defaults to micro_checkpoint['config']['macro_checkpoint'].",
    )
    p.add_argument(
        "--micro-checkpoint",
        "--micro_checkpoint",
        dest="micro_checkpoint",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--micro-state-key",
        "--micro_state_key",
        dest="micro_state_key",
        type=str,
        default="auto",
        choices=("auto", "ema_state_dict", "swa_state_dict", "model_state_dict", "ema", "swa", "model"),
        help="State-dict key to load from micro_checkpoint (default: auto -> ema_state_dict).",
    )
    p.add_argument("--prophet-ckpt", type=Path, default=Path(DEFAULT_PROPHET_CKPT))
    p.add_argument("--data-dir", type=Path, default=MATBENCH_DATA_DIR)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--macro-steps", type=int, default=None)
    p.add_argument("--micro-steps", type=int, default=None)
    p.add_argument(
        "--teacher-fire-steps",
        type=int,
        default=0,
        help="Constitutional guard: MUST be 0 (any non-zero value raises ValueError immediately).",
    )
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument(
        "--max-batch-atoms",
        "--max_batch_atoms",
        dest="max_batch_atoms",
        type=int,
        default=2048,
        help="Max cumulative atoms per concatenated graph sub-batch (prevents OOM on large WBM cells).",
    )
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-atoms", type=int, default=500)
    p.add_argument("--include-actinides", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sample-size", "--sample-n", dest="sample_size", type=int, default=None)
    p.add_argument("--sample-seed", dest="sample_seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--compare-dft-relaxed", action="store_true")
    p.add_argument("--export-geo-opt-jsonl", action="store_true")
    p.add_argument("--compute-official-geo-opt", action="store_true")
    p.add_argument("--compute-official-geo-opt-n", type=int, default=0)
    p.add_argument("--geo-opt-workers", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--merge-shards", action="store_true", help="Merge shard JSONLs and run official scoring only")
    p.add_argument("--no-merge-shards", action="store_true", help="Run shard inference only without merging")
    p.add_argument(
        "--allow-partial-merge",
        "--allow_partial_merge",
        dest="allow_partial_merge",
        action="store_true",
        help="Allow merging partial/smoke shards without enforcing full 256,963 WBM row count.",
    )
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if int(args.teacher_fire_steps) != 0:
        raise ValueError(f"PURE-STUDENT VIOLATION: teacher_fire_steps must be 0, got {args.teacher_fire_steps}!")
    if args.merge_shards:
        merge_v30_shards_and_score(args)
        return
    run_v30_shard(args)
    if not args.no_merge_shards and int(args.num_shards) == 1:
        merge_v30_shards_and_score(args)


if __name__ == "__main__":
    main()
