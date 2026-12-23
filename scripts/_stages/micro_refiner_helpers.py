#!/usr/bin/env python3
"""Isolated V3.0 Coarse-to-Fine Pure-Student Micro-Refiner 2-GPU DDP Training CLI.

Trains `V30MicroRefinerModel` (`K_micro = 2`) on top of frozen `Macro-Jump` (`K_macro = 2`,
e.g. `checkpoints/base_trunk_6l.pt`), with:
  - 100% Pure-Student Cascade (`0` teacher FIRE relaxation steps at training or validation);
  - 70% on-policy frozen `Macro-Jump` (`K=2`) residual states + 15% exact fixed-point + 15% near-basin micro-jitter;
  - 100%-batch 2-step micro-rollout closure (`lam=0.5 -> lam=1.0`), ultra-tight Huber (`0.008 A / 0.003`),
    Step-1 & Step-2 6:1 Pauli short-bond wall + 4:1 compressive EOS;
  - Explicit equivariant force (`1o`, eV/A) & virial stress (`Sym(3)`, Voigt GPa) distillation (`L_force_distill`, `L_stress_distill`);
  - Tight dual-deadzone 1st/2nd-order thermodynamic guardrail on the `K_micro = 2` terminal crystal;
  - Deterministic 4,066-crystal validation measuring pure-student `Macro K=2 -> Micro K=2` RMSD & residual force drop.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

try:
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass

from prophet_flow.data import (
    CompositionClusteredBatchSampler,
    MixedRegimeCurriculum,
    TrajectoryLMDBDataset,
    collate_prophet_flow,
)
from prophet_flow.data.v26_heavy_tail_dataset import build_v26_trajectory_dataset
from prophet_flow.losses.thermo_physics import ThermoPhysicsLoss, symmetric_stress_to_voigt_gpa
from prophet_flow.losses.v30_micro_refiner_loss import (
    V30MicroRefinerAuxCriterion,
    V30MicroRefinerLoss,
)
from prophet_flow.manifold import compute_cartesian_chord, right_log_metric_strain
from prophet_flow.models import ProphetFlowModel
from prophet_flow.models.v30_micro_refiner import V30MicroRefinerModel


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed(explicit_device: Optional[str] = None) -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available() and explicit_device != "cpu":
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", init_method="env://")
            device = torch.device(f"cuda:{local_rank}")
        else:
            dist.init_process_group(backend="gloo", init_method="env://")
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    if explicit_device is not None:
        device = torch.device(explicit_device)
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device.index)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def broadcast_module_from_rank0(module: nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    for p in module.parameters():
        dist.broadcast(p.data, src=0)
    for b in module.buffers():
        dist.broadcast(b.data, src=0)


def sync_gradients_all_ranks(params: List[nn.Parameter], world_size: int) -> None:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    grads: List[torch.Tensor] = []
    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        grads.append(p.grad)
    if grads:
        dist.all_reduce_coalesced(grads, op=dist.ReduceOp.SUM)
        inv_ws = 1.0 / float(world_size)
        for g in grads:
            g.mul_(inv_ws)


@torch.no_grad()
def update_ema(ema_model: nn.Module, student_model: nn.Module, decay: float) -> None:
    for p_ema, p_stu in zip(ema_model.parameters(), student_model.parameters()):
        p_ema.data.mul_(decay).add_(p_stu.data, alpha=1.0 - decay)
    for b_ema, b_stu in zip(ema_model.buffers(), student_model.buffers()):
        if b_ema.shape == b_stu.shape:
            b_ema.data.copy_(b_stu.data)


def update_swa(swa_model: nn.Module, source_model: nn.Module, swa_n: int) -> int:
    new_n = int(swa_n) + 1
    alpha = 1.0 / float(new_n)
    for p_swa, p_src in zip(swa_model.parameters(), source_model.parameters()):
        p_swa.data.mul_(1.0 - alpha).add_(p_src.data.detach().to(p_swa.device), alpha=alpha)
    for b_swa, b_src in zip(swa_model.buffers(), source_model.buffers()):
        if b_swa.shape != b_src.shape:
            continue
        if b_swa.dtype.is_floating_point:
            b_swa.data.mul_(1.0 - alpha).add_(b_src.data.detach().to(b_swa.device), alpha=alpha)
        else:
            b_swa.data.copy_(b_src.data.detach().to(b_swa.device))
    return new_n


def move_batch_to_device(batch_dict: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


def load_model_state_compat(model: nn.Module, state_dict: Dict[str, torch.Tensor], use_kernel: bool) -> None:
    cleaned = {}
    for k, v in state_dict.items():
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


def build_frozen_macro_model(
    macro_ckpt_path: str,
    prophet_ckpt_path: str,
    use_kernel: bool,
    device: torch.device,
) -> ProphetFlowModel:
    """Loads frozen Macro-Jump (`ProphetFlowModel`) on either GPU (`use_kernel=True`) or CPU (`e3nn`)."""
    payload = torch.load(macro_ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload.get("config", payload.get("model_config", {})) if isinstance(payload, dict) else {}
    sd = (
        payload.get("ema_state_dict") or payload.get("model_state_dict") or payload
        if isinstance(payload, dict)
        else payload
    )
    n_layers = int(cfg.get("n_layers", 6))
    cond_dim = int(cfg.get("cond_dim", 256))
    mac_edge_spring = bool(cfg.get("enable_edge_spring", False)) or any(
        k.startswith("edge_spring_head.") or k.startswith("module.edge_spring_head.") for k in sd
    )
    mac_es_cutoff = float(cfg.get("edge_spring_cutoff", 4.5))
    mac_es_hdim = int(cfg.get("edge_spring_hidden_dim", 128))
    mac_wyckoff = bool(cfg.get("enable_wyckoff_seed", False))
    mac_wyckoff_amp = float(cfg.get("wyckoff_seed_amp_A", 0.0015))
    mac_wyckoff_shear = float(cfg.get("wyckoff_shear_amp", 5.0e-4))
    mac_fp32_sh = bool(cfg.get("fp32_sh_and_step", False))

    if use_kernel:
        macro = ProphetFlowModel.from_pretrained_prophet(
            ckpt_path=prophet_ckpt_path,
            n_layers=n_layers,
            cond_dim=cond_dim,
            use_kernel=True,
            device=device,
            enable_edge_spring=mac_edge_spring,
            edge_spring_cutoff=mac_es_cutoff,
            edge_spring_hidden_dim=mac_es_hdim,
            enable_wyckoff_seed=mac_wyckoff,
            wyckoff_seed_amp_A=mac_wyckoff_amp,
            wyckoff_shear_amp=mac_wyckoff_shear,
            fp32_sh_and_step=mac_fp32_sh,
        )
    else:
        with open(prophet_ckpt_path, "rb") as pf:
            pcfg = json.loads(pf.readline().decode())
            _ = io.BytesIO(pf.read())
        anums = [int(z) for z in pcfg["atomic_numbers"]]
        aenes = [float(pcfg["atom_energies"][str(z)]) for z in anums]
        macro = ProphetFlowModel(
            n_species=len(anums),
            lmax=int(pcfg["lmax"]),
            hidden_irreps=pcfg["hidden_irreps"],
            n_layers=n_layers,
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
            cond_dim=cond_dim,
            enable_edge_spring=mac_edge_spring,
            edge_spring_cutoff=mac_es_cutoff,
            edge_spring_hidden_dim=mac_es_hdim,
            enable_wyckoff_seed=mac_wyckoff,
            wyckoff_seed_amp_A=mac_wyckoff_amp,
            wyckoff_shear_amp=mac_wyckoff_shear,
            fp32_sh_and_step=mac_fp32_sh,
        ).to(device)

    load_model_state_compat(macro, sd, use_kernel=use_kernel)
    macro.eval()
    macro.requires_grad_(False)
    return macro


def build_optimizer_and_scheduler(
    student: nn.Module,
    aux_criterion: V30MicroRefinerAuxCriterion,
    cfg_optim: Dict[str, Any],
    total_steps: int,
    warmup_steps: int,
    cooldown_start_step: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, List[nn.Parameter]]:
    lr_bb = float(cfg_optim.get("lr_backbone", 5.0e-5))
    lr_head = float(cfg_optim.get("lr_heads_and_aux", 1.5e-4))
    min_lr = float(cfg_optim.get("min_lr", 1.0e-6))
    wd = float(cfg_optim.get("weight_decay", 1.0e-2))
    sched_type = str(cfg_optim.get("scheduler_type", "wsd_cosine_cooldown")).lower()
    cooldown_lr_ratio = float(cfg_optim.get("cooldown_lr_ratio", 0.25))

    head_keywords = (
        "cond_embedder",
        "completion_embedder",
        "init_cond_proj",
        "adaln",
        "ada_proj",
        "vel",
        "velocity",
        "strain",
        "force",
        "stress",
        "micro",
        "trust",
        "edge_spring",
        "sec_",
        "lin_sec_1o",
        "aux_energy_head",
    )
    no_wd_keywords = ("bias", "norm", "adaln", "ada_proj", "atom_energies", "scale", "shift")

    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(kw in name.lower() for kw in head_keywords)
        is_no_wd = p.ndim <= 1 or any(kw in name.lower() for kw in no_wd_keywords)
        if is_head:
            (hd_no_decay if is_no_wd else hd_decay).append(p)
        else:
            (bb_no_decay if is_no_wd else bb_decay).append(p)

    for name, p in aux_criterion.named_parameters():
        if not p.requires_grad:
            continue
        is_no_wd = p.ndim <= 1 or any(kw in name.lower() for kw in no_wd_keywords)
        (hd_no_decay if is_no_wd else hd_decay).append(p)

    param_groups = [
        {"params": bb_decay, "lr": lr_bb, "weight_decay": wd},
        {"params": bb_no_decay, "lr": lr_bb, "weight_decay": 0.0},
        {"params": hd_decay, "lr": lr_head, "weight_decay": wd},
        {"params": hd_no_decay, "lr": lr_head, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    all_trainable = [p for g in param_groups for p in g["params"]]

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    min_ratio = min(min_lr / max(lr_bb, 1e-12), cooldown_lr_ratio)
    cd_start = int(cooldown_start_step)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if sched_type == "wsd_cosine_cooldown":
            if step < cd_start:
                prog1 = min(max(float(step - warmup_steps) / float(max(1, cd_start - warmup_steps)), 0.0), 1.0)
                return cooldown_lr_ratio + 0.5 * (1.0 - cooldown_lr_ratio) * (1.0 + math.cos(math.pi * prog1))
            prog2 = min(max(float(step - cd_start) / float(max(1, total_steps - cd_start)), 0.0), 1.0)
            return min_ratio + 0.5 * (cooldown_lr_ratio - min_ratio) * (1.0 + math.cos(math.pi * prog2))
        prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler, all_trainable


def evaluate_v30_cascade_validation(
    macro_model: Optional[nn.Module],
    micro_eval_model: nn.Module,
    val_loader: Optional[DataLoader],
    device: torch.device,
    macro_steps: int = 2,
    micro_steps: int = 2,
    val_seed: int = 3778,
    max_batches: int = 64,
    thermo_helper: Optional[ThermoPhysicsLoss] = None,
    force_check_batches: int = 8,
) -> Dict[str, float]:
    """Deterministic validation of pure-student `Macro (K=2) -> Micro (K=2)` cascade (`0` teacher FIRE steps!)."""
    if val_loader is None:
        return {}

    cur_pid = os.getpid()
    val_ds_obj = val_loader.dataset
    for idx_d, sub_ds in enumerate(getattr(val_ds_obj, "datasets", [val_ds_obj])):
        sub_ds._rng = np.random.default_rng(int(val_seed) + 1009 * idx_d)
        sub_ds._rng_pid = cur_pid

    was_training = micro_eval_model.training
    micro_eval_model.eval()
    if macro_model is not None:
        macro_model.eval()

    macro_rmsds, v30_s1_rmsds, v30_rmsds, macro_strains, v30_strains = [], [], [], [], []
    macro_fmax_tensors, v30_fmax_tensors, v30_smax_tensors, v30_e_excess_tensors = [], [], [], []
    n_crystals = 0

    for b_idx, raw_batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        B = int(batch["cell_t"].shape[0])
        sp = batch["species"]
        bt = batch["batch"]
        fc = batch["frac_t"]
        cl = batch["cell_t"]

        with torch.no_grad():
            if macro_model is not None:
                k_m = max(1, int(macro_steps))
                for k_i in range(k_m):
                    lam_m = torch.full((B,), 1.0 / float(k_m - k_i), dtype=torch.float32, device=device)
                    m_out = macro_model(species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_m, return_hidden=False)
                    fc = m_out["frac_next"]
                    cl = m_out["cell_next"]

            fc_macro = fc.clone()
            cl_macro = cl.clone()
            res_x_mac = compute_cartesian_chord(fc_macro, batch["frac_1"], cl_macro, batch=bt, num_graphs=B)
            res_l_mac = right_log_metric_strain(cl_macro, batch["cell_1"])

            k_u = max(1, int(micro_steps))
            sec_u: Optional[Dict[str, torch.Tensor]] = None
            fc_step1 = fc.clone()
            cl_step1 = cl.clone()
            for k_j in range(k_u):
                lam_u = torch.full((B,), 1.0 / float(k_u - k_j), dtype=torch.float32, device=device)
                if getattr(micro_eval_model, "enable_secant_memory", False) or hasattr(micro_eval_model, "is_secant_param_key"):
                    u_out = micro_eval_model(
                        species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_u, return_hidden=False, secant_state=sec_u
                    )
                else:
                    u_out = micro_eval_model(
                        species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_u, return_hidden=False
                    )
                fc = u_out["frac_next"]
                cl = u_out["cell_next"]
                sec_u = u_out.get("secant_state", None)
                if k_j == 0:
                    fc_step1 = fc.clone()
                    cl_step1 = cl.clone()

            res_x_s1 = compute_cartesian_chord(fc_step1, batch["frac_1"], cl_step1, batch=bt, num_graphs=B)
            res_x_v30 = compute_cartesian_chord(fc, batch["frac_1"], cl, batch=bt, num_graphs=B)
            res_l_v30 = right_log_metric_strain(cl, batch["cell_1"])

            macro_rmsds.append(float(torch.sqrt((res_x_mac ** 2).sum(dim=-1).mean()).item()))
            v30_s1_rmsds.append(float(torch.sqrt((res_x_s1 ** 2).sum(dim=-1).mean()).item()))
            v30_rmsds.append(float(torch.sqrt((res_x_v30 ** 2).sum(dim=-1).mean()).item()))
            macro_strains.append(float(torch.linalg.norm(res_l_mac.reshape(B, -1), dim=-1).mean().item()))
            v30_strains.append(float(torch.linalg.norm(res_l_v30.reshape(B, -1), dim=-1).mean().item()))

        # Diagnostic single-point teacher residual fmax/smax/energy readout on first `force_check_batches` (0 FIRE!)
        if thermo_helper is not None and b_idx < force_check_batches:
            _, f_mac, _ = thermo_helper._eval_prophet_1st_order_detached(sp, fc_macro, cl_macro, bt)
            e_v30, f_v30, s_v30_sym = thermo_helper._eval_prophet_1st_order_detached(sp, fc, cl, bt)
            fmax_m = torch.zeros((B,), dtype=torch.float32, device=device)
            fmax_v = torch.zeros((B,), dtype=torch.float32, device=device)
            fmax_m.scatter_reduce_(0, bt, torch.linalg.norm(f_mac, dim=-1), reduce="amax", include_self=True)
            fmax_v.scatter_reduce_(0, bt, torch.linalg.norm(f_v30, dim=-1), reduce="amax", include_self=True)
            smax_v = torch.amax(torch.abs(symmetric_stress_to_voigt_gpa(s_v30_sym)), dim=-1)
            macro_fmax_tensors.append(fmax_m.detach().cpu())
            v30_fmax_tensors.append(fmax_v.detach().cpu())
            v30_smax_tensors.append(smax_v.detach().cpu())
            if "e_1" in batch and isinstance(batch["e_1"], torch.Tensor):
                e1_ref = batch["e_1"].to(device=device, dtype=torch.float32)
                valid_e = torch.isfinite(e1_ref) & torch.isfinite(e_v30)
                if valid_e.any():
                    v30_e_excess_tensors.append(((e_v30[valid_e] - e1_ref[valid_e]) * 1000.0).detach().cpu())

        n_crystals += B

    if was_training:
        micro_eval_model.train()
    if n_crystals == 0:
        return {}

    r_mac = float(np.mean(macro_rmsds))
    r_s1 = float(np.mean(v30_s1_rmsds)) if v30_s1_rmsds else r_mac
    r_v30 = float(np.mean(v30_rmsds))
    s_mac = float(np.mean(macro_strains))
    s_v30 = float(np.mean(v30_strains))
    geom_score = r_v30 + s_v30
    out_stats = {
        "val_1step_coord_rmsd_A": r_mac,
        "val_2step_coord_rmsd_A": r_v30,
        "val_macro_k2_rmsd_A": r_mac,
        "val_v30_step1_rmsd_A": r_s1,
        "val_v30_step2_delta_rmsd_A": r_v30 - r_s1,
        "val_v30_cascade_rmsd_A": r_v30,
        "val_delta_rmsd_A": r_v30 - r_mac,
        "val_1step_strain_frob": s_mac,
        "val_2step_strain_frob": s_v30,
        "val_v30_cascade_strain_frob": s_v30,
        "val_geom_score": geom_score,
        "val_composite_score": geom_score,
        "val_1step_chord_cos": 1.0,
        "val_crystals": float(n_crystals),
        "teacher_fire_steps": 0.0,
    }
    if macro_fmax_tensors:
        med_f_mac = float(torch.cat(macro_fmax_tensors, dim=0).median().item())
        med_f_v30 = float(torch.cat(v30_fmax_tensors, dim=0).median().item())
        med_s_v30 = float(torch.cat(v30_smax_tensors, dim=0).median().item())
        out_stats["val_macro_median_fmax_eV_A"] = med_f_mac
        out_stats["val_v30_median_fmax_eV_A"] = med_f_v30
        out_stats["val_v30_median_smax_GPa"] = med_s_v30
        out_stats["val_composite_score"] = geom_score + 0.12 * med_f_v30 + 0.005 * med_s_v30
    if v30_e_excess_tensors:
        out_stats["val_v30_mean_e_excess_meV"] = float(torch.cat(v30_e_excess_tensors, dim=0).mean().item())
    return out_stats


def save_v30_checkpoint(
    path: Path,
    student: nn.Module,
    ema_model: nn.Module,
    aux_criterion: V30MicroRefinerAuxCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_rmsd: float,
    full_cfg: Dict[str, Any],
    swa_model: Optional[nn.Module] = None,
    swa_n_models: int = 0,
    best_swa_rmsd: float = float("inf"),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m_cfg = full_cfg["model"]
    model_cfg = {
        "architecture": "V30MicroRefinerModel",
        "n_layers": int(m_cfg["n_layers"]),
        "cond_dim": int(m_cfg.get("cond_dim", 256)),
        "max_disp_A": float(m_cfg.get("max_disp_A", 0.50)),
        "max_strain": float(m_cfg.get("max_strain", 0.10)),
        "enable_edge_spring": bool(m_cfg.get("enable_edge_spring", False)),
        "edge_spring_cutoff": float(m_cfg.get("edge_spring_cutoff", 4.5)),
        "edge_spring_hidden_dim": int(m_cfg.get("edge_spring_hidden_dim", 128)),
        "enable_secant_memory": bool(m_cfg.get("enable_secant_memory", False)),
        "macro_steps": int(m_cfg.get("macro_steps", 2)),
        "micro_steps": int(m_cfg.get("micro_steps", 2)),
        "macro_checkpoint": str(full_cfg["paths"]["macro_checkpoint"]),
        "prophet_checkpoint": str(full_cfg["paths"]["prophet_checkpoint"]),
        "teacher_fire_steps": 0,
        "trainer_version": "v3.0_pure_student_cascade",
    }
    payload: Dict[str, Any] = {
        "step": int(step),
        "best_val_rmsd": float(best_val_rmsd),
        "swa_n_models": int(swa_n_models),
        "best_swa_rmsd": float(best_swa_rmsd),
        "config": model_cfg,
        "full_config": full_cfg,
        "model_state_dict": student.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
        "aux_criterion_state_dict": aux_criterion.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    if swa_model is not None:
        payload["swa_state_dict"] = swa_model.state_dict()
    tmp_path = path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isolated V3.0 Pure-Student Micro-Refiner Trainer.")
    p.add_argument(
        "--config",
        type=str,
        default="configs/stage_l3_l4_flow.yaml",
    )
    p.add_argument("--macro-checkpoint", "--macro_checkpoint", dest="macro_checkpoint", type=str, default=None)
    p.add_argument("--train-lmdb", "--train_lmdb", dest="train_lmdb", type=str, default=None)
    p.add_argument("--val-lmdb", "--val_lmdb", dest="val_lmdb", type=str, default=None)
    p.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=None)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=None)
    p.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=None)
    p.add_argument("--stage1-steps", "--stage1_steps", dest="stage1_steps", type=int, default=None)
    p.add_argument("--stage2-steps", "--stage2_steps", dest="stage2_steps", type=int, default=None)
    p.add_argument("--stage3-steps", "--stage3_steps", dest="stage3_steps", type=int, default=None)
    p.add_argument("--warmup-steps", "--warmup_steps", dest="warmup_steps", type=int, default=None)
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=None)
    p.add_argument("--log-every", "--log_every", dest="log_every", type=int, default=None)
    p.add_argument("--val-every", "--val_every", dest="val_every", type=int, default=None)
    p.add_argument("--save-every", "--save_every", dest="save_every", type=int, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init-weights", "--init_weights", dest="init_weights", type=str, default=None)
    p.add_argument("--stage-override", "--stage_override", dest="stage_override", type=int, default=None)
    p.add_argument("--no-save", action="store_true", help="Skip writing checkpoints during smoke tests")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def load_and_merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.macro_checkpoint is not None:
        cfg["paths"]["macro_checkpoint"] = args.macro_checkpoint
    if args.train_lmdb is not None:
        cfg["paths"]["train_lmdb_dir"] = args.train_lmdb
        cfg["paths"].pop("train_lmdb_dirs", None)
        cfg.get("data", {}).pop("train_lmdb_dirs", None)
    if args.val_lmdb is not None:
        cfg["paths"]["val_lmdb_dir"] = args.val_lmdb
    if args.output_dir is not None:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.batch_size is not None:
        cfg["data"]["batch_size_per_gpu"] = int(args.batch_size)
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = int(args.num_workers)
    if args.stage1_steps is not None:
        cfg["curriculum"]["stage1_steps"] = int(args.stage1_steps)
    if args.stage2_steps is not None:
        cfg["curriculum"]["stage2_steps"] = int(args.stage2_steps)
    if args.stage3_steps is not None:
        cfg["curriculum"]["stage3_steps"] = int(args.stage3_steps)
    if args.warmup_steps is not None:
        cfg["curriculum"]["warmup_steps"] = int(args.warmup_steps)
    if args.log_every is not None:
        cfg["optim"]["log_every"] = int(args.log_every)
    if args.val_every is not None:
        cfg["optim"]["val_every"] = int(args.val_every)
    if args.save_every is not None:
        cfg["optim"]["save_every"] = int(args.save_every)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.init_weights is not None:
        cfg["paths"]["init_weights"] = args.init_weights
    return cfg


def main() -> None:
    args = parse_args()
    cfg = load_and_merge_config(args)

    rank, world_size, _, device = setup_distributed(args.device)
    is_root = rank == 0
    seed = int(cfg.get("seed", 3001))
    val_seed = seed + 777
    set_all_seeds(seed + rank)

    out_dir = Path(cfg["paths"]["output_dir"])
    if is_root and not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    d_cfg = cfg["data"]
    c_cfg = cfg["curriculum"]
    m_cfg = cfg["model"]
    l_cfg = cfg["losses"]
    o_cfg = cfg["optim"]

    mixed_curric = MixedRegimeCurriculum.from_config(
        d_cfg.get("mixed_curriculum", None),
        stage1_steps=int(c_cfg["stage1_steps"]),
        stage2_steps=int(c_cfg["stage2_steps"]),
        stage3_steps=int(c_cfg["stage3_steps"]),
    )
    train_lmdb_spec = (
        cfg["paths"].get("train_lmdb_dirs")
        or d_cfg.get("train_lmdb_dirs")
        or cfg["paths"]["train_lmdb_dir"]
    )
    train_ds = build_v26_trajectory_dataset(
        db_dirs=train_lmdb_spec,
        fixed_point_prob=float(d_cfg.get("fixed_point_prob_dataset", 0.0)),
        one_step_prob=float(d_cfg.get("one_step_prob", 1.0)),
        ridge_prob=float(d_cfg.get("ridge_prob", 0.04)),
        heavy_tail_shear_prob=float(d_cfg.get("heavy_tail_shear_prob", 0.42)),
        sublattice_shock_prob=float(d_cfg.get("sublattice_shock_prob", 0.60)),
        multi_sublattice_prob=float(d_cfg.get("multi_sublattice_prob", 0.55)),
        static_alpha_core=float(d_cfg.get("static_alpha_core", 0.66)),
        seed=seed + rank,
    )
    batch_size = min(int(d_cfg["batch_size_per_gpu"]), max(2, len(train_ds)))
    train_sampler = CompositionClusteredBatchSampler(
        dataset=train_ds,
        batch_size=batch_size,
        basins_per_comp=int(d_cfg.get("basins_per_comp", 2)),
        views_per_basin=int(d_cfg.get("views_per_basin", 2)),
        polymorph_oversample_prob=float(d_cfg.get("polymorph_oversample_prob", 0.50)),
        ridge_injection_prob=float(d_cfg.get("ridge_injection_prob", 0.08)),
        num_replicas=world_size,
        rank=rank,
        drop_last=len(train_ds) >= batch_size * world_size,
        seed=seed,
        mixed_curriculum=mixed_curric,
    )
    train_ds.close()
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=int(d_cfg.get("num_workers", 2)),
        persistent_workers=False,
        collate_fn=collate_prophet_flow,
        pin_memory=(device.type == "cuda"),
    )

    val_loader: Optional[DataLoader] = None
    val_dir = Path(cfg["paths"].get("val_lmdb_dir", ""))
    if is_root and val_dir.is_dir() and (val_dir / "trajectories.lmdb").exists():
        val_ds = TrajectoryLMDBDataset(
            db_dir=val_dir,
            fixed_point_prob=0.0,
            one_step_prob=1.0,
            ridge_prob=0.0,
            seed=val_seed,
        )
        val_ds.close()
        val_loader = DataLoader(
            val_ds,
            batch_size=min(batch_size, max(1, len(val_ds))),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_prophet_flow,
        )

    prophet_ckpt = str(cfg["paths"]["prophet_checkpoint"])
    macro_ckpt = str(cfg["paths"]["macro_checkpoint"])
    if not Path(macro_ckpt).is_file():
        raise FileNotFoundError(f"Frozen Macro-Jump checkpoint not found: {macro_ckpt}")

    effective_use_kernel = bool(m_cfg.get("use_kernel", True) and device.type == "cuda")
    macro_steps = int(m_cfg.get("macro_steps", 2))
    micro_steps = int(m_cfg.get("micro_steps", 2))

    macro_model = build_frozen_macro_model(
        macro_ckpt_path=macro_ckpt,
        prophet_ckpt_path=prophet_ckpt,
        use_kernel=effective_use_kernel,
        device=device,
    )
    student = V30MicroRefinerModel.from_pretrained_prophet(
        ckpt_path=prophet_ckpt,
        n_layers=int(m_cfg["n_layers"]),
        cond_dim=int(m_cfg.get("cond_dim", 256)),
        max_disp_A=float(m_cfg.get("max_disp_A", 0.50)),
        max_strain=float(m_cfg.get("max_strain", 0.10)),
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", False)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_secant_memory=bool(m_cfg.get("enable_secant_memory", False)),
        use_kernel=effective_use_kernel,
        device=device,
    )
    student.train()

    flow_loss_fn = V30MicroRefinerLoss(
        lambda_coord=float(l_cfg.get("lambda_coord", 1.0)),
        lambda_lattice=float(l_cfg.get("lambda_lattice", 10.0)),
        huber_delta_x=float(l_cfg.get("huber_delta_x", 0.008)),
        huber_delta_l=float(l_cfg.get("huber_delta_l", 0.003)),
        gamma_tail_x=float(l_cfg.get("gamma_tail_x", 3.0)),
        lattice_mse_scale=float(l_cfg.get("lattice_mse_scale", 12.0)),
        step1_weight=float(l_cfg.get("step1_weight", 0.50)),
        step2_weight=float(l_cfg.get("step2_weight", 1.25)),
        asym_bond_weight=float(l_cfg.get("asym_bond_weight", 0.40)),
        asym_eos_weight=float(l_cfg.get("asym_eos_weight", 1.60)),
        asym_comp_ratio=float(l_cfg.get("asym_comp_ratio", 6.0)),
        asym_pauli_quad=float(l_cfg.get("asym_pauli_quad", 30.0)),
        asym_eos_comp_ratio=float(l_cfg.get("asym_eos_comp_ratio", 4.0)),
        bond_cutoff=float(l_cfg.get("bond_cutoff", 3.6)),
        idemp_weight=float(l_cfg.get("idemp_weight", 0.60)),
        macro_onpolicy_prob=float(l_cfg.get("macro_onpolicy_prob", 0.70)),
        fixed_point_prob=float(l_cfg.get("fixed_point_prob", 0.15)),
        near_micro_disp_range=tuple(l_cfg.get("near_micro_disp_range", [0.008, 0.085])),
        near_micro_strain_range=tuple(l_cfg.get("near_micro_strain_range", [0.002, 0.025])),
        hard_element_boost=float(l_cfg.get("hard_element_boost", 0.35)),
        high_strain_boost=float(l_cfg.get("high_strain_boost", 0.25)),
        high_strain_thresh=float(l_cfg.get("high_strain_thresh", 0.015)),
        aux_e_weight=float(l_cfg.get("aux_e_weight", 0.02)),
        dft_chord_deadzone_x=float(l_cfg.get("dft_chord_deadzone_x", 0.0)),
        dft_chord_deadzone_l=float(l_cfg.get("dft_chord_deadzone_l", 0.0)),
        prophet_chord_deadzone_x=float(l_cfg.get("prophet_chord_deadzone_x", 0.0)),
        prophet_chord_deadzone_l=float(l_cfg.get("prophet_chord_deadzone_l", 0.0)),
        prophet_force_tube_gain=float(l_cfg.get("prophet_force_tube_gain", 0.0)),
        idemp_force_sigma_eV_A=float(l_cfg.get("idemp_force_sigma_eV_A", 0.0)),
        idemp_stress_sigma_gpa=float(l_cfg.get("idemp_stress_sigma_gpa", 0.0)),
        idemp_only_prophet=bool(l_cfg.get("idemp_only_prophet", True)),
        enable_step2_repa=bool(l_cfg.get("enable_step2_repa", False)),
        unroll_fmid_prob=float(l_cfg.get("unroll_fmid_prob", 0.0)),
    ).to(device)

    aux_criterion = V30MicroRefinerAuxCriterion(
        ckpt_path=prophet_ckpt,
        use_kernel=effective_use_kernel,
        contrastive_layer=int(c_cfg.get("contrastive_layer", 3)),
        repa_early_pair=tuple(c_cfg.get("repa_early_pair", [2, 4])),
        repa_late_pair=tuple(c_cfg.get("repa_late_pair", [4, 8])),
        force_distill_fraction=float(c_cfg.get("force_distill_fraction", 0.50)),
        thermo_subbatch_fraction=float(c_cfg.get("thermo_subbatch_fraction", 0.50)),
        w_repa=float(l_cfg.get("w_repa", 0.10)),
        w_basin=float(l_cfg.get("w_basin", 0.03)),
        w_disp=float(l_cfg.get("w_disp", 0.0)),
        w_force_distill=float(l_cfg.get("w_force_distill", 0.20)),
        w_stress_distill=float(l_cfg.get("w_stress_distill", 0.05)),
        w_thermo_1st=float(l_cfg.get("w_thermo_1st", 0.06)),
        w_thermo_2nd=float(l_cfg.get("w_thermo_2nd", 0.03)),
        w_force_zero_1st=float(l_cfg.get("w_force_zero_1st", 0.0)),
        focal_beta_f=float(l_cfg.get("focal_beta_f", 3.0)),
        unmask_dft_2nd_order=bool(l_cfg.get("unmask_dft_2nd_order", False)),
        deadzone_f=float(l_cfg.get("deadzone_f", 0.008)),
        deadzone_s_gpa=float(l_cfg.get("deadzone_s_gpa", 0.08)),
        deadzone_f_dft=float(l_cfg.get("deadzone_f_dft", 0.10)),
        deadzone_s_dft_gpa=float(l_cfg.get("deadzone_s_dft_gpa", 1.00)),
        distill_deadzone_f_dft=l_cfg.get("distill_deadzone_f_dft", None),
        distill_deadzone_s_dft_gpa=l_cfg.get("distill_deadzone_s_dft_gpa", None),
        distill_focal_beta_f=float(l_cfg.get("distill_focal_beta_f", 0.0)),
        force_huber_delta=float(l_cfg.get("force_huber_delta", 0.015)),
        force_cos_weight=float(l_cfg.get("force_cos_weight", 0.20)),
        max_force_clip_eV_A=float(l_cfg.get("max_force_clip_eV_A", 5.0)),
        max_stress_clip_gpa=float(l_cfg.get("max_stress_clip_gpa", 20.0)),
        tau_e=float(l_cfg.get("tau_e", 0.02)),
        m0_floor=float(l_cfg.get("m0_floor", 0.002)),
        stage1_steps=int(c_cfg["stage1_steps"]),
        stage2_steps=int(c_cfg["stage2_steps"]),
        stage3_steps=int(c_cfg["stage3_steps"]),
        warmup_steps=int(c_cfg.get("warmup_steps", 1000)),
        enable_repa=bool(l_cfg.get("enable_repa", True)),
        enable_basin=bool(l_cfg.get("enable_basin", True)),
        enable_disp=bool(l_cfg.get("enable_disp", False)),
        enable_force_distill=bool(l_cfg.get("enable_force_distill", True)),
        enable_thermo_1st=bool(l_cfg.get("enable_thermo_1st", True)),
        enable_thermo_2nd=bool(l_cfg.get("enable_thermo_2nd", True)),
        enable_step2_repa=bool(l_cfg.get("enable_step2_repa", False)),
        unroll_fmid_thermo_prob=float(l_cfg.get("unroll_fmid_thermo_prob", 0.0)),
        max_2nd_order_fraction=float(c_cfg.get("max_2nd_order_fraction", 0.25)),
        use_ddp_gather=(world_size > 1),
    ).to(device)

    init_w_path = cfg["paths"].get("init_weights", None)
    has_init_weights = (
        init_w_path is not None
        and str(init_w_path).lower() not in ("", "none", "null")
        and Path(init_w_path).is_file()
    )
    if has_init_weights and args.resume is None:
        ckpt_init = torch.load(init_w_path, map_location="cpu", weights_only=False)
        src_sd = ckpt_init.get("ema_state_dict") or ckpt_init.get("model_state_dict") or ckpt_init
        load_model_state_compat(student, src_sd, use_kernel=effective_use_kernel)
        if isinstance(ckpt_init, dict) and "aux_criterion_state_dict" in ckpt_init:
            aux_sd = {
                k: v
                for k, v in ckpt_init["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
            aux_criterion.load_state_dict(aux_sd, strict=False)
        del ckpt_init

    broadcast_module_from_rank0(student)
    broadcast_module_from_rank0(aux_criterion)

    ema_model = copy.deepcopy(student).to(device)
    ema_model.eval()
    ema_model.requires_grad_(False)
    ema_decay = float(m_cfg.get("ema_decay", 0.9995))

    swa_model = copy.deepcopy(student).to("cpu")
    swa_model.eval()
    swa_model.requires_grad_(False)
    swa_n_models = 0
    best_swa_rmsd = float("inf")

    total_planned_steps = (
        int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"]) + int(c_cfg["stage3_steps"])
    )
    cooldown_start_step = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"])
    max_steps = int(args.max_steps) if args.max_steps is not None else total_planned_steps

    optimizer, scheduler, all_trainable_params = build_optimizer_and_scheduler(
        student=student,
        aux_criterion=aux_criterion,
        cfg_optim=o_cfg,
        total_steps=total_planned_steps,
        warmup_steps=int(c_cfg.get("warmup_steps", 1000)),
        cooldown_start_step=cooldown_start_step,
    )

    start_step = 0
    best_val_rmsd = float("inf")
    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_model_state_compat(student, ckpt["model_state_dict"], use_kernel=effective_use_kernel)
        if "ema_state_dict" in ckpt:
            load_model_state_compat(ema_model, ckpt["ema_state_dict"], use_kernel=effective_use_kernel)
        if "swa_state_dict" in ckpt:
            load_model_state_compat(swa_model, ckpt["swa_state_dict"], use_kernel=effective_use_kernel)
        swa_n_models = int(ckpt.get("swa_n_models", 0))
        best_swa_rmsd = float(ckpt.get("best_swa_rmsd", float("inf")))
        if "aux_criterion_state_dict" in ckpt:
            aux_sd = {
                k: v
                for k, v in ckpt["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
            aux_criterion.load_state_dict(aux_sd, strict=False)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_val_rmsd = float(ckpt.get("best_val_rmsd", float("inf")))
        del ckpt

    if is_root:
        print(
            f"[V3.0 Init] Pure-Student Coarse-to-Fine Cascade: Frozen Macro={macro_ckpt} (K={macro_steps}) -> "
            f"V30MicroRefinerModel (K={micro_steps}, max_disp={m_cfg.get('max_disp_A', 0.50)}A, teacher_fire_steps=0)",
            flush=True,
        )

    thermo_val_helper = (
        ThermoPhysicsLoss(teacher_box=aux_criterion._teacher_box)
        if aux_criterion._teacher_box is not None
        else None
    )
    metrics_jsonl = out_dir / "train_metrics.jsonl"

    # Anchor Step-0 baseline (zero-init MicroRefiner == exact Macro K=2 identity baseline!)
    if args.resume is None and not args.no_save and is_root and val_loader is not None:
        val_init = evaluate_v30_cascade_validation(
            macro_model=macro_model,
            micro_eval_model=ema_model,
            val_loader=val_loader,
            device=device,
            macro_steps=macro_steps,
            micro_steps=micro_steps,
            val_seed=val_seed,
            thermo_helper=thermo_val_helper,
        )
        if val_init:
            best_val_rmsd = float(val_init["val_composite_score"])
            val_init["step"] = 0
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(val_init) + "\n")
            save_v30_checkpoint(
                out_dir / "best.pt",
                student,
                ema_model,
                aux_criterion,
                optimizer,
                scheduler,
                0,
                best_val_rmsd,
                cfg,
                swa_model=swa_model,
                swa_n_models=swa_n_models,
                best_swa_rmsd=best_swa_rmsd,
            )
            print(
                f"  >> [V3.0 Init Baseline @ Step 0] Macro_K2_RMSD={val_init['val_macro_k2_rmsd_A']:.4f} A | "
                f"V30_Cascade_RMSD={val_init['val_v30_cascade_rmsd_A']:.4f} A | CompScore={best_val_rmsd:.4f}",
                flush=True,
            )

    use_bf16 = bool(o_cfg.get("bf16", True) and device.type == "cuda")
    grad_clip = float(o_cfg.get("grad_clip_norm", 1.0))
    log_every = int(o_cfg.get("log_every", 50))
    val_every = int(o_cfg.get("val_every", 1000))
    save_every = int(o_cfg.get("save_every", 2000))
    milestone_steps = {int(s) for s in o_cfg.get("milestone_steps", [])}

    global_step = start_step
    epoch = 0
    t_start = time.perf_counter()

    while global_step < max_steps:
        train_sampler.set_epoch(epoch)
        train_sampler.set_progress(global_step, total_planned_steps)
        for raw_batch in train_loader:
            if global_step >= max_steps:
                break
            t_step0 = time.perf_counter()
            batch_gpu = move_batch_to_device(raw_batch, device)

            cur_w = aux_criterion.get_v30_weights(step=global_step, stage_override=args.stage_override)
            stage = cur_w.stage

            micro_batch = flow_loss_fn.prepare_micro_batch(
                batch_gpu, macro_model=macro_model, macro_steps=macro_steps
            )

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
                if use_bf16
                else torch.amp.autocast("cpu", enabled=False)
            )

            with amp_ctx:
                flow_res = flow_loss_fn(
                    micro_student=student,
                    micro_batch=micro_batch,
                    stage=stage,
                    return_hidden_step1=bool(cur_w.repa > 0.0 or cur_w.basin > 0.0),
                )
                loss_flow = flow_res["loss"]
                out_s1 = flow_res["out_s1"]
                out_s2 = flow_res["out_s2"]
                f_mid = flow_res["f_mid"]
                c_mid = flow_res["c_mid"]
                secant_s1 = flow_res.pop("secant_s1", None)

                # Representation alignment (REPA + Basin) on Step-1 (& optional Step-2) hidden states
                saved_t1, saved_t2 = aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd
                aux_criterion.enable_thermo_1st = False
                aux_criterion.enable_thermo_2nd = False
                loss_rep, aux_metrics = aux_criterion(
                    model_out=out_s1,
                    batch_dict=micro_batch,
                    step=global_step,
                    stage_override=args.stage_override,
                    model_out_step2=out_s2,
                    f_mid=f_mid,
                    c_mid=c_mid,
                )
                aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2

                # Explicit equivariant force & virial stress distillation on Step-1 & Step-2 heads
                loss_fs, fs_metrics = aux_criterion.forward_force_stress_distill(
                    out_s1=out_s1,
                    out_s2=out_s2,
                    micro_batch=micro_batch,
                    f_mid=f_mid,
                    c_mid=c_mid,
                    step=global_step,
                    stage_override=args.stage_override,
                )
                aux_metrics.update(fs_metrics)
                loss_pass1 = loss_flow + loss_rep + loss_fs

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            loss_pass1.backward()
            del out_s1, out_s2
            flow_res.pop("out_s1", None)
            flow_res.pop("out_s2", None)

            loss_thermo_val = 0.0
            if cur_w.thermo_1st > 0.0 or cur_w.thermo_2nd > 0.0 or getattr(cur_w, "force_zero_1st", 0.0) > 0.0:
                with amp_ctx:
                    loss_thermo, t_metrics = aux_criterion.forward_terminal_thermo_subbatch(
                        micro_student=student,
                        micro_batch=micro_batch,
                        f_mid=f_mid,
                        c_mid=c_mid,
                        step=global_step,
                        stage_override=args.stage_override,
                        secant_state=secant_s1,
                    )
                aux_metrics.update(t_metrics)
                if not torch.isfinite(loss_thermo):
                    raise RuntimeError(f"Non-finite loss_thermo={loss_thermo.item()} at step {global_step}")
                if loss_thermo.requires_grad:
                    loss_thermo.backward()
                loss_thermo_val = float(loss_thermo.detach().item())
                del loss_thermo

            total_loss_val = float(loss_pass1.detach().item()) + loss_thermo_val
            sync_gradients_all_ranks(all_trainable_params, world_size=world_size)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, grad_clip).item())
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, student, decay=ema_decay)

            dt_ms = (time.perf_counter() - t_step0) * 1000.0
            global_step += 1

            if is_root and (global_step == 1 or global_step % log_every == 0 or global_step == max_steps):
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                rec = {
                    "step": global_step,
                    "stage": stage,
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                    "loss_total": round(total_loss_val, 5),
                    "loss_flow": round(float(loss_flow.detach().item()), 5),
                    "loss_chord": round(float(flow_res["loss_step2"].item()), 5),
                    "loss_step1": round(float(flow_res["loss_step1"].item()), 5),
                    "loss_rollout_2step": round(float(flow_res["loss_step2"].item()), 5),
                    "loss_shortcut": 0.0,
                    "loss_asym_bond": round(float(flow_res["loss_asym_bond"].item()), 5),
                    "loss_asym_eos": round(float(flow_res["loss_asym_eos"].item()), 5),
                    "loss_idemp": round(float(flow_res["loss_idemp"].item()), 5),
                    "loss_force_distill": round(float(aux_metrics.get("loss_force_distill", 0.0)), 5),
                    "loss_stress_distill": round(float(aux_metrics.get("loss_stress_distill", 0.0)), 5),
                    "force_cos": round(float(aux_metrics.get("force_cos_sim", 0.0)), 4),
                    "init_micro_rmsd_A": round(float(flow_res["init_micro_rmsd_A"].item()), 5),
                    "final_micro_rmsd_A": round(float(flow_res["final_micro_rmsd_A"].item()), 5),
                    "chord_cos": round(float(flow_res["chord_cosine_sim"].item()), 4),
                    "loss_repa": round(float(aux_metrics.get("loss_repa", 0.0)), 5),
                    "loss_basin": round(float(aux_metrics.get("loss_basin", 0.0)), 5),
                    "loss_disp": 0.0,
                    "thermo_1st": round(float(aux_metrics.get("thermo_1st_loss", 0.0)), 5),
                    "thermo_2nd": round(float(aux_metrics.get("thermo_2nd_loss", 0.0)), 5),
                    "force_zero_1st": round(float(aux_metrics.get("force_zero_1st_loss", 0.0)), 5),
                    "eff_rank": round(float(aux_metrics.get("effective_rank_graph", 1.0)), 2),
                    "grad_norm": round(grad_norm, 4),
                    "huber_dx": round(flow_loss_fn.huber_delta_x, 5),
                    "rollout_ratio": 1.0,
                    "rollout_weight": round(flow_loss_fn.step2_weight, 3),
                    "lambda_lattice": round(flow_loss_fn.lambda_lattice, 2),
                    "step_ms": round(dt_ms, 1),
                    "peak_vram_gb": round(peak_gb, 2),
                }
                if not args.no_save:
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                print(
                    f"[V3.0 Step {global_step:6d}/{max_steps} | S{stage}] "
                    f"loss={rec['loss_total']:.4f} (s1={rec['loss_step1']:.4f}, s2={rec['loss_rollout_2step']:.4f}, "
                    f"f_dist={rec['loss_force_distill']:.4f}[cos={rec['force_cos']:.3f}], "
                    f"s_dist={rec['loss_stress_distill']:.4f}, t1={rec['thermo_1st']:.4f}, t2={rec['thermo_2nd']:.4f}, "
                    f"fw={rec['force_zero_1st']:.4f}) | "
                    f"rmsd: {rec['init_micro_rmsd_A']:.4f}->{rec['final_micro_rmsd_A']:.4f}A | "
                    f"grad={rec['grad_norm']:.3f} | {rec['step_ms']:.1f}ms | VRAM={rec['peak_vram_gb']:.2f}GB",
                    flush=True,
                )

            if not args.no_save and is_root and (global_step % val_every == 0 or global_step == max_steps):
                val_stats = evaluate_v30_cascade_validation(
                    macro_model=macro_model,
                    micro_eval_model=ema_model,
                    val_loader=val_loader,
                    device=device,
                    macro_steps=macro_steps,
                    micro_steps=micro_steps,
                    val_seed=val_seed,
                    thermo_helper=thermo_val_helper,
                )
                if val_stats:
                    val_stats["step"] = global_step
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(val_stats) + "\n")
                    fmax_msg = (
                        f" | med_fmax: {val_stats['val_macro_median_fmax_eV_A']:.4f}->{val_stats['val_v30_median_fmax_eV_A']:.4f} eV/A"
                        if "val_v30_median_fmax_eV_A" in val_stats
                        else ""
                    )
                    smax_msg = (
                        f" | med_smax: {val_stats['val_v30_median_smax_GPa']:.4f} GPa"
                        if "val_v30_median_smax_GPa" in val_stats
                        else ""
                    )
                    e_msg = (
                        f" | dE: {val_stats['val_v30_mean_e_excess_meV']:+.2f} meV"
                        if "val_v30_mean_e_excess_meV" in val_stats
                        else ""
                    )
                    print(
                        f"  >> [V3.0 Val @ Step {global_step}] Macro_K2={val_stats['val_macro_k2_rmsd_A']:.4f} A -> "
                        f"V30_Cascade={val_stats['val_v30_cascade_rmsd_A']:.4f} A (Δ={val_stats['val_delta_rmsd_A']:+.5f} A) | "
                        f"CompScore={val_stats['val_composite_score']:.4f}{fmax_msg}{smax_msg}{e_msg}",
                        flush=True,
                    )
                    if val_stats["val_composite_score"] <= best_val_rmsd:
                        best_val_rmsd = val_stats["val_composite_score"]
                        save_v30_checkpoint(
                            out_dir / "best.pt",
                            student,
                            ema_model,
                            aux_criterion,
                            optimizer,
                            scheduler,
                            global_step,
                            best_val_rmsd,
                            cfg,
                            swa_model=swa_model,
                            swa_n_models=swa_n_models,
                            best_swa_rmsd=best_swa_rmsd,
                        )
                    if global_step >= cooldown_start_step and val_stats["val_composite_score"] <= best_val_rmsd * 1.15:
                        swa_n_models = update_swa(swa_model, ema_model, swa_n_models)
                        swa_model.to(device)
                        swa_stats = evaluate_v30_cascade_validation(
                            macro_model=macro_model,
                            micro_eval_model=swa_model,
                            val_loader=val_loader,
                            device=device,
                            macro_steps=macro_steps,
                            micro_steps=micro_steps,
                            val_seed=val_seed,
                            thermo_helper=thermo_val_helper,
                        )
                        swa_model.to("cpu")
                        if swa_stats:
                            print(
                                f"  >> [V3.0 SWA Val @ Step {global_step} | N_swa={swa_n_models}] "
                                f"V30_Cascade={swa_stats['val_v30_cascade_rmsd_A']:.4f} A | "
                                f"CompScore={swa_stats['val_composite_score']:.4f}",
                                flush=True,
                            )
                        if swa_stats and swa_stats["val_composite_score"] <= best_swa_rmsd:
                            best_swa_rmsd = swa_stats["val_composite_score"]
                            save_v30_checkpoint(
                                out_dir / "swa_best.pt",
                                student,
                                swa_model,
                                aux_criterion,
                                optimizer,
                                scheduler,
                                global_step,
                                best_swa_rmsd,
                                cfg,
                                swa_model=swa_model,
                                swa_n_models=swa_n_models,
                                best_swa_rmsd=best_swa_rmsd,
                            )

            if not args.no_save and is_root and (global_step % save_every == 0 or global_step == max_steps):
                save_v30_checkpoint(
                    out_dir / "latest.pt",
                    student,
                    ema_model,
                    aux_criterion,
                    optimizer,
                    scheduler,
                    global_step,
                    best_val_rmsd,
                    cfg,
                    swa_model=swa_model,
                    swa_n_models=swa_n_models,
                    best_swa_rmsd=best_swa_rmsd,
                )
            if not args.no_save and is_root and global_step in milestone_steps:
                save_v30_checkpoint(
                    out_dir / f"step_{global_step:06d}.pt",
                    student,
                    ema_model,
                    aux_criterion,
                    optimizer,
                    scheduler,
                    global_step,
                    best_val_rmsd,
                    cfg,
                    swa_model=swa_model,
                    swa_n_models=swa_n_models,
                    best_swa_rmsd=best_swa_rmsd,
                )

        epoch += 1

    if is_root:
        total_sec = time.perf_counter() - t_start
        print(f"=== V3.0 Micro-Refiner Run Complete ({global_step} steps in {total_sec:.1f}s) ===", flush=True)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
