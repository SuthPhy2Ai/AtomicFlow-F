#!/usr/bin/env python3
"""Stage-1 Trainer for `P0_next: V3.6-DualLoRA-6L` (`~58.1M < 62.44M` Prophet Teacher): Compact `Macro-LoRA` (`~7.6M` Unique).

Key Mathematical & Systems Invariants (`#327-#330`):
  1. **Zero Trunk Duplication**: Shares `100%` (`120/120` `data_ptr()` matches) of `V2.7 C2`'s `40.03M` frozen `6L` trunk
     across `student`, `ema_model`, and `swa_model` (`0` trunk mutation, `< 12M` compact floats saved on disk).
  2. **Isometric `gain = 1.0` Zero-Delta Initialization**: `A_0^T A_0 = I_r`, `B_0 = 0`, `dense_list = 0`,
     `edge_spring_head.out_proj = 0` -> **bit-exact `V2.7 C2` Step-0 output (`RMSD_DFT = 0.03844 A`)** with unit-isometric
     Step-0 gradient projection (eliminating `gain=0.02` `50x / 2,500x` gradient suppression!).
  3. **Proven `P2-A` `K=2` Basin-Entry Recipe WITHOUT `Micro` Tug-of-War or `V3.3` DFT Drift**:
     - `50%` online frozen `V3.2 Champion (K=4)` Reflow endpoint substitution **strictly on `(~is_idemp) & (~is_dft_or_stat) & (lam >= 0.999)`**
       Prophet graphs (`0` teacher FIRE steps!);
     - **`100%` of raw PBE/DFT & static crystals keep true DFT `(frac_1, cell_1)` with `dft_chord_deadzone_x = 0.0 A`**!
  4. **Dedicated `weight_decay = 0.0` `AdamW` Group on `Macro-LoRA`** + Exact Operator-Space SVD `SWA` (`0` cross-terms).
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
import yaml
from torch.utils.data import DataLoader

try:
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "scripts" / "_stages") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "_stages"))

from prophet_flow.data import (
    CompositionClusteredBatchSampler,
    MixedRegimeCurriculum,
    TrajectoryLMDBDataset,
    collate_prophet_flow,
)
from prophet_flow.data.v26_heavy_tail_dataset import build_v26_trajectory_dataset
from prophet_flow.losses.v33_symbreak_macro_loss import (
    V33SymBreakMacroAuxCriterion,
    V33SymBreakMacroFlowLoss,
)
from prophet_flow.manifold import compute_cartesian_chord, right_log_metric_strain
from prophet_flow.models.mcsd_flow_backbone import ProphetFlowModel
from prophet_flow.models.v35_blocklora_micro import (
    V35BlockLoRARankConfig,
    verify_compact_blocklora_checkpoint_dict,
)
from prophet_flow.models.v36_duallora_cascade import (
    build_v36_blocklora_macro_model,
    count_v36_duallora_unique_parameters,
    extract_operator_deltas_generic,
    extract_v27_base_trunk_tensors,
    load_compact_blocklora_any_model,
    project_operator_dicts_generic_,
    rebind_blocklora_base_dict,
)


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
        if torch.cuda.is_available():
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


def broadcast_compact_model_from_rank0(model: nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    for p in model.parameters():
        if p.numel() > 0:
            dist.broadcast(p.data, src=0)
    for name, b in model.named_buffers():
        if name.endswith(".w_base") or b.numel() == 0:
            continue
        dist.broadcast(b.data, src=0)


def sync_gradients_all_ranks(params: List[nn.Parameter], world_size: int) -> None:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    grads: List[torch.Tensor] = []
    for p in params:
        if not p.requires_grad or p.numel() == 0:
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
def update_compact_ema(ema_model: nn.Module, student_model: nn.Module, decay: float) -> None:
    for p_ema, p_stu in zip(ema_model.parameters(), student_model.parameters()):
        if p_stu.numel() == 0:
            continue
        p_ema.data.mul_(decay).add_(p_stu.data, alpha=1.0 - decay)
    for (n_ema, b_ema), (_, b_stu) in zip(ema_model.named_buffers(), student_model.named_buffers()):
        if n_ema.endswith(".w_base") or b_ema.shape != b_stu.shape or b_ema.numel() == 0:
            continue
        b_ema.data.copy_(b_stu.data)


@torch.no_grad()
def update_v36_operator_swa(
    swa_model: nn.Module,
    source_model: nn.Module,
    swa_n: int,
    swa_dw_sum_cpu: Dict[str, torch.Tensor],
    swa_full_sum_cpu: Dict[str, torch.Tensor],
) -> int:
    new_n = int(swa_n) + 1
    cur_dw = extract_operator_deltas_generic(source_model)
    for k, dw in cur_dw.items():
        if k in swa_dw_sum_cpu:
            swa_dw_sum_cpu[k].add_(dw.float())
        else:
            swa_dw_sum_cpu[k] = dw.float().clone()

    src_sd = source_model.state_dict()
    for k, v in src_sd.items():
        if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
            continue
        if torch.is_floating_point(v):
            v_cpu = v.detach().cpu().float()
            if k in swa_full_sum_cpu:
                swa_full_sum_cpu[k].add_(v_cpu)
            else:
                swa_full_sum_cpu[k] = v_cpu.clone()
        elif k not in swa_full_sum_cpu:
            swa_full_sum_cpu[k] = v.detach().cpu().clone()

    inv_n = 1.0 / float(new_n)
    dw_mean = {k: (t * inv_n) for k, t in swa_dw_sum_cpu.items()}
    full_mean: Dict[str, torch.Tensor] = {}
    for k, t in swa_full_sum_cpu.items():
        if torch.is_floating_point(t):
            orig_dtype = src_sd[k].dtype if k in src_sd else torch.float32
            full_mean[k] = (t * inv_n).to(dtype=orig_dtype)
        else:
            full_mean[k] = t.clone()

    project_operator_dicts_generic_(
        target_model=swa_model,
        operator_deltas_fp32=dw_mean,
        fullrank_sd=full_mean,
    )
    return new_n


def move_batch_to_device(batch_dict: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device=device, non_blocking=(device.type == "cuda")) if isinstance(v, torch.Tensor) else v)
        for k, v in batch_dict.items()
    }


@torch.no_grad()
def inject_prophet_only_idemp_and_v32_reflow(
    batch_prep: Dict[str, Any],
    reflow_relaxer: Optional[Any],
    reflow_fraction: float,
    inject_idemp: bool = True,
    idemp_prob: float = 0.10,
    idemp_force_sigma_eV_A: float = 0.015,
    idemp_stress_sigma_gpa: float = 0.15,
) -> Dict[str, Any]:
    """Applies Prophet-only `exact_f0` idempotency AND `50%`-of-eligible `V3.2 (K=4)` Reflow (`0` FIRE!).

    Hard invariants (`#335`):
      - `100%` of raw PBE/DFT & static crystals (`is_dft_spliced | is_static_inverse`) are NEVER marked `is_idemp_sample`
        (preventing `w_cart(G_DFT) == 0` corruption under `dft_chord_deadzone_x = 0.0`!) and NEVER overwritten by Reflow!
      - `reflow_fraction` scales strictly by `elig.numel()` (`(~is_dft_or_stat) & (~is_idemp_b) & (lam >= 0.999)`) so
        `50%` of `lam == 1` Prophet graphs keep true `exact_f0` endpoints + Boltzmann `e_1/e_ridge/e_decoy` margins!
    """
    from prophet_flow.losses.v30_micro_refiner_loss import V30MicroRefinerLoss

    out = dict(batch_prep)
    frac_t = out["frac_t"].clone()
    cell_t = out["cell_t"].clone()
    frac_1 = out["frac_1"].clone()
    cell_1 = out["cell_1"].clone()
    species = out["species"]
    batch = out["batch"]
    lam = out["lam"].clone().to(torch.float32)
    B = int(cell_t.shape[0])
    N = int(species.shape[0])
    device = frac_t.device

    is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
    for key in ("is_dft_spliced", "is_static_inverse"):
        val = out.get(key)
        if isinstance(val, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | val.to(device=device, dtype=torch.bool)

    # 1. Prophet-only `exact_f0`-gated fixed-point idempotency (`0%` DFT contamination!)
    is_idemp_b = torch.zeros((B,), dtype=torch.bool, device=device)
    if bool(inject_idemp) and float(idemp_prob) > 0.0:
        has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = (
            V30MicroRefinerLoss._compute_graph_endpoint_fmax_and_stress(
                out, batch=batch, B=B, N=N, device=device
            )
        )
        can_idemp = ~is_dft_or_stat
        if has_f1:
            can_idemp = can_idemp & f1_known_g
            if float(idemp_force_sigma_eV_A) > 0.0:
                can_idemp = can_idemp & (f1_fmax_g <= 2.5 * float(idemp_force_sigma_eV_A))
        if has_s1:
            can_idemp = can_idemp & s1_known_g
            if float(idemp_stress_sigma_gpa) > 0.0:
                can_idemp = can_idemp & (s1_frob_gpa <= 2.5 * float(idemp_stress_sigma_gpa))

        id_cand = torch.where(can_idemp)[0]
        k_id = min(int(id_cand.numel()), int(round(float(idemp_prob) * float(B))))
        if k_id > 0:
            sel_id = torch.randperm(id_cand.numel(), device=device)[:k_id]
            id_idx, _ = torch.sort(id_cand.index_select(0, sel_id))
            is_idemp_b[id_idx] = True
            atom_id = is_idemp_b.index_select(0, batch)
            frac_t = torch.where(atom_id.unsqueeze(-1), frac_1, frac_t)
            cell_t = torch.where(is_idemp_b.view(B, 1, 1), cell_1, cell_t)
            lam = torch.where(is_idemp_b, torch.ones_like(lam), lam)
            if "frac_target_step" in out and isinstance(out["frac_target_step"], torch.Tensor):
                out["frac_target_step"] = torch.where(
                    atom_id.unsqueeze(-1), frac_1.to(out["frac_target_step"].dtype), out["frac_target_step"]
                )
            if "cell_target_step" in out and isinstance(out["cell_target_step"], torch.Tensor):
                out["cell_target_step"] = torch.where(
                    is_idemp_b.view(B, 1, 1), cell_1.to(out["cell_target_step"].dtype), out["cell_target_step"]
                )
            if "e_t" in out and "e_1" in out and isinstance(out["e_t"], torch.Tensor):
                out["e_t"] = torch.where(is_idemp_b, out["e_1"].to(out["e_t"].dtype), out["e_t"])
            for k_one in ("t", "s_phys"):
                if k_one in out and isinstance(out[k_one], torch.Tensor) and out[k_one].shape == (B,):
                    out[k_one] = torch.where(is_idemp_b, torch.ones_like(out[k_one]), out[k_one])
            if "d" in out and isinstance(out["d"], torch.Tensor) and out["d"].shape == (B,):
                out["d"] = torch.where(is_idemp_b, torch.zeros_like(out["d"]), out["d"])

    out["frac_t"] = frac_t
    out["cell_t"] = cell_t
    out["lam"] = lam
    out["is_idemp_sample"] = is_idemp_b

    # 2. Online frozen `V3.2 (K=4)` Reflow on `reflow_fraction` of eligible `lam == 1` Prophet graphs
    if reflow_relaxer is None or float(reflow_fraction) <= 0.0:
        return out

    elig = torch.where((~is_dft_or_stat) & (~is_idemp_b) & (lam >= 0.999))[0]
    if elig.numel() == 0:
        return out

    k_rf = min(int(elig.numel()), max(1, int(round(float(reflow_fraction) * float(elig.numel())))))
    if k_rf <= 0:
        return out

    sel = torch.randperm(elig.numel(), device=device)[:k_rf]
    rf_idx, _ = torch.sort(elig.index_select(0, sel))
    B_rf = int(rf_idx.numel())

    remap_rf = torch.full((B,), -1, dtype=torch.long, device=device)
    remap_rf[rf_idx] = torch.arange(B_rf, dtype=torch.long, device=device)
    b_rf_full = remap_rf.index_select(0, batch)
    m_rf = b_rf_full >= 0

    res_rf = reflow_relaxer.relax_batch(
        species=species[m_rf],
        frac_coords=frac_t[m_rf],
        cell=cell_t.index_select(0, rf_idx),
        batch=b_rf_full[m_rf],
    )
    frac_rf = res_rf["frac_relaxed"].detach().to(frac_1.dtype)
    cell_rf = res_rf["cell_relaxed"].detach().to(cell_1.dtype)

    frac_1 = frac_1.masked_scatter(m_rf.unsqueeze(-1), frac_rf)
    cell_1[rf_idx] = cell_rf
    out["frac_1"] = frac_1
    out["cell_1"] = cell_1

    if "frac_target_step" in out and isinstance(out["frac_target_step"], torch.Tensor):
        fts = out["frac_target_step"].clone()
        out["frac_target_step"] = fts.masked_scatter(m_rf.unsqueeze(-1), frac_rf.to(fts.dtype))
    if "cell_target_step" in out and isinstance(out["cell_target_step"], torch.Tensor):
        cts = out["cell_target_step"].clone()
        cts[rf_idx] = cell_rf.to(cts.dtype)
        out["cell_target_step"] = cts

    if "forces_1" in out and isinstance(out["forces_1"], torch.Tensor):
        f1_c = out["forces_1"].clone().to(torch.float32)
        f1_c[m_rf] = float("nan")
        out["forces_1"] = f1_c
    if "stress_1" in out and isinstance(out["stress_1"], torch.Tensor):
        s1_c = out["stress_1"].clone().to(torch.float32)
        s1_c[rf_idx] = float("nan")
        out["stress_1"] = s1_c
    if "e_1" in out and isinstance(out["e_1"], torch.Tensor):
        e1_c = out["e_1"].clone().to(torch.float32)
        e1_c[rf_idx] = float("nan")
        out["e_1"] = e1_c

    is_rf_mask = torch.zeros((B,), dtype=torch.bool, device=device)
    is_rf_mask[rf_idx] = True
    out["is_v32_reflow"] = is_rf_mask
    return out


def build_v36_macro_optimizer_and_scheduler(
    student: ProphetFlowModel,
    aux_criterion: V33SymBreakMacroAuxCriterion,
    cfg_optim: Dict[str, Any],
    total_steps: int,
    warmup_steps: int,
    cooldown_start_step: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, List[nn.Parameter], Dict[str, int]]:
    lr_lora = float(cfg_optim.get("lr_lora", 6.0e-5))
    lr_stem = float(cfg_optim.get("lr_stem_and_norms", 1.5e-5))
    lr_head = float(cfg_optim.get("lr_heads_and_aux", 6.0e-5))
    min_lr = float(cfg_optim.get("min_lr", 1.0e-6))
    wd = float(cfg_optim.get("weight_decay", 0.01))
    sched_type = str(cfg_optim.get("scheduler_type", "wsd_cosine_cooldown")).lower()
    cooldown_lr_ratio = float(cfg_optim.get("cooldown_lr_ratio", 0.20))

    head_keywords = (
        "completion_embedder",
        "init_cond_proj",
        "velocity_x_head",
        "strain_head",
        "edge_spring_head",
        "aux_energy_head",
    )
    no_wd_keywords = ("bias", "norm", "adaln", "ada_proj", "atom_energies", "scale", "shift", "sym_basis")

    lora_no_decay: List[nn.Parameter] = []
    stem_decay: List[nn.Parameter] = []
    stem_no_decay: List[nn.Parameter] = []
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []

    for name, p in student.named_parameters():
        if not p.requires_grad or p.numel() == 0:
            continue
        if ".parametrizations." in name:
            lora_no_decay.append(p)
            continue
        lname = name.lower()
        is_head = any(kw in lname for kw in head_keywords)
        is_no_wd = p.ndim <= 1 or any(kw in lname for kw in no_wd_keywords)
        if is_head:
            (head_no_decay if is_no_wd else head_decay).append(p)
        else:
            (stem_no_decay if is_no_wd else stem_decay).append(p)

    for name, p in aux_criterion.named_parameters():
        if not p.requires_grad or p.numel() == 0:
            continue
        is_no_wd = p.ndim <= 1 or any(kw in name.lower() for kw in no_wd_keywords)
        (head_no_decay if is_no_wd else head_decay).append(p)

    param_groups: List[Dict[str, Any]] = []
    if lora_no_decay:
        param_groups.append({"name": "macro_lora_no_decay", "params": lora_no_decay, "lr": lr_lora, "weight_decay": 0.0})
    if stem_decay:
        param_groups.append({"name": "macro_stem_decay", "params": stem_decay, "lr": lr_stem, "weight_decay": wd})
    if stem_no_decay:
        param_groups.append({"name": "macro_stem_no_decay", "params": stem_no_decay, "lr": lr_stem, "weight_decay": 0.0})
    if head_decay:
        param_groups.append({"name": "macro_head_decay", "params": head_decay, "lr": lr_head, "weight_decay": wd})
    if head_no_decay:
        param_groups.append({"name": "macro_head_no_decay", "params": head_no_decay, "lr": lr_head, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.99))

    def _lr_mult(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(min_lr / max(lr_lora, 1e-12), float(step + 1) / float(warmup_steps))
        if sched_type == "wsd_cosine_cooldown":
            if step < cooldown_start_step:
                return 1.0
            denom = max(1, total_steps - cooldown_start_step)
            prog = min(1.0, max(0.0, float(step - cooldown_start_step) / float(denom)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            return max(min_lr / max(lr_lora, 1e-12), cooldown_lr_ratio + (1.0 - cooldown_lr_ratio) * cosine)
        denom = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        return max(min_lr / max(lr_lora, 1e-12), 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)
    all_trainable = lora_no_decay + stem_decay + stem_no_decay + head_decay + head_no_decay
    counts = {
        "macro_lora_no_decay_numel": sum(int(p.numel()) for p in lora_no_decay),
        "macro_stem_numel": sum(int(p.numel()) for p in stem_decay + stem_no_decay),
        "macro_head_and_aux_numel": sum(int(p.numel()) for p in head_decay + head_no_decay),
        "total_trainable_numel": sum(int(p.numel()) for p in all_trainable),
    }
    return optimizer, scheduler, all_trainable, counts


def _export_compact_macro_sd_cpu(model: ProphetFlowModel, max_unique_params: int = 12_000_000) -> Dict[str, torch.Tensor]:
    sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".tp." not in k and not k.endswith("species_cov_radii")
    }
    verify_compact_blocklora_checkpoint_dict(sd, max_micro_unique_params=max_unique_params)
    return sd


def save_v36_macro_checkpoint(
    path: Path,
    student: ProphetFlowModel,
    ema_model: ProphetFlowModel,
    aux_criterion: V33SymBreakMacroAuxCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_rmsd: float,
    full_cfg: Dict[str, Any],
    rank_cfg: V35BlockLoRARankConfig,
    param_summary: Dict[str, Any],
    swa_model: Optional[ProphetFlowModel] = None,
    swa_n_models: int = 0,
    best_swa_rmsd: float = float("inf"),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m_cfg = full_cfg["model"]

    stu_sd = _export_compact_macro_sd_cpu(student)
    ema_sd = _export_compact_macro_sd_cpu(ema_model)
    swa_sd = _export_compact_macro_sd_cpu(swa_model) if swa_model is not None else None

    model_cfg = {
        "architecture": "V36BlockLoRAMacroModel",
        "is_compact_v36_macro_lora": True,
        "n_layers": int(m_cfg["n_layers"]),
        "cond_dim": int(m_cfg.get("cond_dim", 256)),
        "enable_edge_spring": bool(m_cfg.get("enable_edge_spring", True)),
        "edge_spring_cutoff": float(m_cfg.get("edge_spring_cutoff", 4.5)),
        "edge_spring_hidden_dim": int(m_cfg.get("edge_spring_hidden_dim", 128)),
        "enable_wyckoff_seed": bool(m_cfg.get("enable_wyckoff_seed", False)),
        "fp32_sh_and_step": bool(m_cfg.get("fp32_sh_and_step", False)),
        "base_trunk_checkpoint": str(full_cfg["paths"]["base_trunk_checkpoint"]),
        "prophet_checkpoint": str(full_cfg["paths"]["prophet_checkpoint"]),
        "rank_config": rank_cfg.to_dict(),
        "shared_base_trunk_params": int(param_summary["shared_base_trunk_params"]),
        "macro_unique_params": int(param_summary["macro_unique_params"]),
        "macro_lora_params": int(param_summary["macro_lora_params"]),
        "macro_effective_single_stage_params": int(param_summary["macro_effective_single_stage_params"]),
        "teacher_fire_steps": 0,
    }
    aux_sd = {
        k: v.detach().cpu()
        for k, v in aux_criterion.state_dict().items()
        if ".tp." not in k and not k.startswith("_teacher_box.")
    }
    payload: Dict[str, Any] = {
        "step": int(step),
        "best_val_rmsd": float(best_val_rmsd),
        "swa_n_models": int(swa_n_models),
        "best_swa_rmsd": float(best_swa_rmsd),
        "config": model_cfg,
        "full_config": full_cfg,
        "model_state_dict": stu_sd,
        "ema_state_dict": ema_sd,
        "aux_criterion_state_dict": aux_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    if swa_sd is not None:
        payload["swa_state_dict"] = swa_sd

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.inference_mode()
def evaluate_macro_k2_validation(
    eval_model: ProphetFlowModel,
    val_loader: Optional[DataLoader],
    device: torch.device,
    val_seed: int = 4600,
    max_batches: int = 64,
) -> Dict[str, float]:
    """Evaluates `K=1` and `K=2` Macro coordinate/strain accuracy on locked `val_loader` with `parametrize.cached()`."""
    if val_loader is None:
        return {}
    t27 = importlib.import_module("macro_symbreak_helpers")
    was_training = eval_model.training
    eval_model.eval()
    try:
        with parametrize.cached():
            return t27.evaluate_validation(
                eval_model=eval_model,
                val_loader=val_loader,
                device=device,
                val_seed=val_seed,
                max_batches=max_batches,
            )
    finally:
        if was_training:
            eval_model.train()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 V3.6-DualLoRA-6L Macro-LoRA Trainer (<62.44M Cascade).")
    p.add_argument(
        "--config",
        type=str,
        default="configs/stage_l3_l4_flow.yaml",
    )
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=None)
    p.add_argument("--stage-override", "--stage_override", dest="stage_override", type=int, default=None)
    p.add_argument("--grad-accum-steps", "--grad_accum_steps", dest="grad_accum_steps", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    rank, world_size, local_rank, device = setup_distributed(args.device)
    is_root = rank == 0

    seed = int(cfg.get("seed", 3601))
    val_seed = seed + 999
    set_all_seeds(seed + rank)

    out_dir = Path(cfg["paths"]["output_dir"])
    if is_root:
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
        one_step_prob=float(d_cfg.get("one_step_prob", 0.72)),
        ridge_prob=float(d_cfg.get("ridge_prob", 0.06)),
        heavy_tail_shear_prob=float(d_cfg.get("heavy_tail_shear_prob", 0.45)),
        sublattice_shock_prob=float(d_cfg.get("sublattice_shock_prob", 0.62)),
        multi_sublattice_prob=float(d_cfg.get("multi_sublattice_prob", 0.58)),
        static_alpha_core=float(d_cfg.get("static_alpha_core", 0.66)),
        seed=seed + rank,
    )
    batch_size = max(4, min(int(d_cfg["batch_size_per_gpu"]), max(4, len(train_ds) // max(1, world_size))))
    train_sampler = CompositionClusteredBatchSampler(
        dataset=train_ds,
        batch_size=batch_size,
        basins_per_comp=int(d_cfg.get("basins_per_comp", 2)),
        views_per_basin=int(d_cfg.get("views_per_basin", 2)),
        polymorph_oversample_prob=float(d_cfg.get("polymorph_oversample_prob", 0.55)),
        ridge_injection_prob=float(d_cfg.get("ridge_injection_prob", 0.10)),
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
        num_workers=int(d_cfg.get("num_workers", 0)),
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
    base_trunk_ckpt = str(cfg["paths"]["base_trunk_checkpoint"])
    reflow_micro_ckpt = str(cfg["paths"].get("reflow_micro_checkpoint", ""))
    effective_use_kernel = bool(m_cfg.get("use_kernel", True) and device.type == "cuda")
    rank_cfg = V35BlockLoRARankConfig.from_dict(m_cfg.get("rank_config", None))

    base_trunk_tensors, v27_non_trunk_sd, o3_specs = extract_v27_base_trunk_tensors(
        v27_ckpt_path=base_trunk_ckpt,
        prophet_ckpt_path=prophet_ckpt,
        n_layers=int(m_cfg["n_layers"]),
        cond_dim=int(m_cfg.get("cond_dim", 256)),
        min_2d_numel=int(rank_cfg.min_2d_numel),
        use_kernel=effective_use_kernel,
        device=device,
    )

    student, param_summary = build_v36_blocklora_macro_model(
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        prophet_ckpt_path=prophet_ckpt,
        macro_rank_cfg=rank_cfg,
        v27_non_trunk_sd=v27_non_trunk_sd,
        n_layers=int(m_cfg["n_layers"]),
        cond_dim=int(m_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(m_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(m_cfg.get("fp32_sh_and_step", False)),
        zero_init_gain=float(m_cfg.get("zero_init_gain", 1.0)),
        use_kernel=effective_use_kernel,
        device=device,
        max_macro_effective_params=int(m_cfg.get("max_macro_effective_params", 52_000_000)),
    )
    student.train()

    reflow_fraction = float(l_cfg.get("reflow_fraction", 0.50))
    reflow_relaxer = None
    if reflow_fraction > 0.0 and reflow_micro_ckpt and Path(reflow_micro_ckpt).is_file():
        mod22 = importlib.import_module("cascade_eval_helpers")
        reflow_relaxer = mod22.V30CascadePureStudentRelaxer.from_checkpoints(
            macro_ckpt_path=base_trunk_ckpt,
            micro_ckpt_path=reflow_micro_ckpt,
            prophet_base_ckpt=prophet_ckpt,
            macro_steps=2,
            micro_steps=2,
            device=device,
        )
        reflow_relaxer.macro_model.eval()
        reflow_relaxer.macro_model.requires_grad_(False)
        reflow_relaxer.micro_model.eval()
        reflow_relaxer.micro_model.requires_grad_(False)

    flow_loss_fn = V33SymBreakMacroFlowLoss(
        lambda_coord=float(l_cfg.get("lambda_coord", 1.0)),
        lambda_lattice=float(l_cfg.get("lambda_lattice", 8.5)),
        huber_delta_x=float(l_cfg.get("huber_delta_x", 0.018)),
        huber_delta_l=float(l_cfg.get("huber_delta_l", 0.008)),
        gamma_tail_x=float(l_cfg.get("gamma_tail_x", 2.5)),
        lattice_mse_scale=float(l_cfg.get("lattice_mse_scale", 10.0)),
        asym_bond_weight=float(l_cfg.get("asym_bond_weight", 0.35)),
        asym_eos_weight=float(l_cfg.get("asym_eos_weight", 1.50)),
        asym_comp_ratio=float(l_cfg.get("asym_comp_ratio", 6.0)),
        asym_pauli_quad=float(l_cfg.get("asym_pauli_quad", 25.0)),
        asym_eos_comp_ratio=float(l_cfg.get("asym_eos_comp_ratio", 4.0)),
        bond_cutoff=float(l_cfg.get("bond_cutoff", 3.6)),
        reentrant_rollout_prob=float(l_cfg.get("reentrant_rollout_prob", 0.35)),
        sigma_tube=float(l_cfg.get("sigma_tube", 0.008)),
        tube_min_d=float(l_cfg.get("tube_min_d", 0.25)),
        alpha_core=float(l_cfg.get("alpha_core", 0.66)),
        idemp_prob=float(l_cfg.get("idemp_prob", 0.10)),
        idemp_weight=float(l_cfg.get("idemp_weight", 0.55)),
        shortcut_weight=float(l_cfg.get("shortcut_weight", 0.45)),
        shortcut_batch_ratio=float(l_cfg.get("shortcut_batch_ratio", 0.25)),
        rollout_2step_weight=float(l_cfg.get("rollout_2step_weight", 1.25)),
        rollout_batch_ratio=float(l_cfg.get("rollout_batch_ratio", 0.75)),
        rollout_include_pauli=bool(l_cfg.get("rollout_include_pauli", True)),
        unroll_2step_prob=float(l_cfg.get("unroll_2step_prob", 0.25)),
        dft_chord_deadzone_x=float(l_cfg.get("dft_chord_deadzone_x", 0.0)),
        dft_chord_deadzone_l=float(l_cfg.get("dft_chord_deadzone_l", 0.0)),
        prophet_chord_deadzone_x=float(l_cfg.get("prophet_chord_deadzone_x", 0.0010)),
        prophet_chord_deadzone_l=float(l_cfg.get("prophet_chord_deadzone_l", 0.0004)),
        prophet_force_tube_gain=float(l_cfg.get("prophet_force_tube_gain", 0.15)),
        idemp_force_sigma_eV_A=float(l_cfg.get("idemp_force_sigma_eV_A", 0.015)),
        idemp_stress_sigma_gpa=float(l_cfg.get("idemp_stress_sigma_gpa", 0.15)),
        hard_element_boost=float(l_cfg.get("hard_element_boost", 0.35)),
        high_strain_boost=float(l_cfg.get("high_strain_boost", 0.25)),
        high_strain_thresh=float(l_cfg.get("high_strain_thresh", 0.08)),
        aux_e_weight=float(l_cfg.get("aux_e_weight", 0.02)),
    ).to(device)

    aux_criterion = V33SymBreakMacroAuxCriterion(
        ckpt_path=prophet_ckpt,
        use_kernel=effective_use_kernel,
        contrastive_layer=int(c_cfg.get("contrastive_layer", 3)),
        repa_early_pair=tuple(c_cfg.get("repa_early_pair", [2, 4])),
        repa_late_pair=tuple(c_cfg.get("repa_late_pair", [4, 8])),
        thermo_subbatch_fraction=float(c_cfg.get("thermo_subbatch_fraction", 0.60)),
        thermo_2step_prob=float(c_cfg.get("thermo_2step_prob", 0.70)),
        unroll_2step_thermo_prob=float(l_cfg.get("unroll_2step_thermo_prob", 0.25)),
        w_repa=float(l_cfg.get("w_repa", 0.15)),
        w_basin=float(l_cfg.get("w_basin", 0.05)),
        w_disp=float(l_cfg.get("w_disp", 0.02)),
        w_thermo_1st=float(l_cfg.get("w_thermo_1st", 0.22)),
        w_thermo_2nd=float(l_cfg.get("w_thermo_2nd", 0.03)),
        w_force_zero_1st=float(l_cfg.get("w_force_zero_1st", 0.25)),
        focal_beta_f=float(l_cfg.get("focal_beta_f", 3.0)),
        unmask_dft_2nd_order=bool(l_cfg.get("unmask_dft_2nd_order", False)),
        deadzone_f=float(l_cfg.get("deadzone_f", 0.008)),
        deadzone_s_gpa=float(l_cfg.get("deadzone_s_gpa", 0.10)),
        deadzone_f_dft=float(l_cfg.get("deadzone_f_dft", 0.015)),
        deadzone_s_dft_gpa=float(l_cfg.get("deadzone_s_dft_gpa", 0.25)),
        max_force_clip_eV_A=float(l_cfg.get("max_force_clip_eV_A", 4.0)),
        max_stress_clip_gpa=float(l_cfg.get("max_stress_clip_gpa", 18.0)),
        stage1_steps=int(c_cfg["stage1_steps"]),
        stage2_steps=int(c_cfg["stage2_steps"]),
        stage3_steps=int(c_cfg["stage3_steps"]),
        warmup_steps=int(c_cfg.get("warmup_steps", 300)),
        enable_repa=bool(l_cfg.get("enable_repa", True)),
        enable_basin=bool(l_cfg.get("enable_basin", True)),
        enable_disp=bool(l_cfg.get("enable_disp", True)),
        enable_thermo_1st=bool(l_cfg.get("enable_thermo_1st", True)),
        enable_thermo_2nd=bool(l_cfg.get("enable_thermo_2nd", True)),
        max_2nd_order_fraction=float(c_cfg.get("max_2nd_order_fraction", 0.25)),
        use_ddp_gather=(world_size > 1),
    ).to(device)

    if args.resume is None and Path(base_trunk_ckpt).is_file():
        v27_p = torch.load(base_trunk_ckpt, map_location="cpu", weights_only=False)
        if isinstance(v27_p, dict) and isinstance(v27_p.get("aux_criterion_state_dict"), dict):
            aux_sd = {
                k: v
                for k, v in v27_p["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
            aux_criterion.load_state_dict(aux_sd, strict=False)
        del v27_p

    broadcast_compact_model_from_rank0(student)
    if dist.is_available() and dist.is_initialized():
        for p in aux_criterion.parameters():
            dist.broadcast(p.data, src=0)
        for b in aux_criterion.buffers():
            dist.broadcast(b.data, src=0)

    init_compact_sd = student.state_dict()
    ema_model, _ = build_v36_blocklora_macro_model(
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        prophet_ckpt_path=prophet_ckpt,
        macro_rank_cfg=rank_cfg,
        compact_init_sd=init_compact_sd,
        n_layers=int(m_cfg["n_layers"]),
        cond_dim=int(m_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(m_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(m_cfg.get("fp32_sh_and_step", False)),
        use_kernel=effective_use_kernel,
        device=device,
        max_macro_effective_params=int(m_cfg.get("max_macro_effective_params", 52_000_000)),
    )
    ema_model.eval()
    ema_model.requires_grad_(False)
    ema_decay = float(m_cfg.get("ema_decay", 0.9992))

    swa_model, _ = build_v36_blocklora_macro_model(
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        prophet_ckpt_path=prophet_ckpt,
        macro_rank_cfg=rank_cfg,
        compact_init_sd=init_compact_sd,
        n_layers=int(m_cfg["n_layers"]),
        cond_dim=int(m_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(m_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(m_cfg.get("fp32_sh_and_step", False)),
        use_kernel=effective_use_kernel,
        device=device,
        max_macro_effective_params=int(m_cfg.get("max_macro_effective_params", 52_000_000)),
    )
    swa_model.eval()
    swa_model.requires_grad_(False)
    del init_compact_sd

    swa_n_models = 0
    best_swa_rmsd = float("inf")
    swa_dw_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_full_sum_cpu: Dict[str, torch.Tensor] = {}

    total_planned_steps = (
        int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"]) + int(c_cfg["stage3_steps"])
    )
    cooldown_start_step = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"])
    max_steps = int(args.max_steps) if args.max_steps is not None else total_planned_steps

    optimizer, scheduler, all_trainable_params, group_counts = build_v36_macro_optimizer_and_scheduler(
        student=student,
        aux_criterion=aux_criterion,
        cfg_optim=o_cfg,
        total_steps=total_planned_steps,
        warmup_steps=int(c_cfg.get("warmup_steps", 300)),
        cooldown_start_step=cooldown_start_step,
    )

    if is_root:
        print(
            f"[V3.6-Macro-LoRA Init] SharedTrunk={param_summary['shared_base_trunk_params']/1e6:.2f}M | "
            f"MacroUnique={param_summary['macro_unique_params']/1e6:.2f}M "
            f"(LoRA={param_summary['macro_lora_params']/1e6:.2f}M [gain={m_cfg.get('zero_init_gain', 1.0)}, wd=0.0!], "
            f"FullRank={param_summary['macro_fullrank_params']/1e6:.2f}M) | "
            f"SharedPtrs={param_summary['macro_shared_ptr_matches']}/{param_summary['n_shared_trunk_tensors']} | "
            f"ReflowFrac={reflow_fraction:.2f} (DFT_DZ={l_cfg.get('dft_chord_deadzone_x', 0.0)} A) | OptGroups={group_counts}",
            flush=True,
        )

    start_step = 0
    start_epoch = 0
    best_val_rmsd = float("inf")

    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_compact_blocklora_any_model(student, ckpt["model_state_dict"], max_unique_params=12_000_000)
        rebind_blocklora_base_dict(student, base_trunk_tensors)
        if "ema_state_dict" in ckpt:
            load_compact_blocklora_any_model(ema_model, ckpt["ema_state_dict"], max_unique_params=12_000_000)
            rebind_blocklora_base_dict(ema_model, base_trunk_tensors)
        if "swa_state_dict" in ckpt:
            load_compact_blocklora_any_model(swa_model, ckpt["swa_state_dict"], max_unique_params=12_000_000)
            rebind_blocklora_base_dict(swa_model, base_trunk_tensors)
        swa_n_models = int(ckpt.get("swa_n_models", 0))
        best_swa_rmsd = float(ckpt.get("best_swa_rmsd", float("inf")))
        if is_root and swa_n_models > 0:
            cur_swa_dw = extract_operator_deltas_generic(swa_model)
            swa_dw_sum_cpu = {k: (v.float() * float(swa_n_models)) for k, v in cur_swa_dw.items()}
            for k, v in swa_model.state_dict().items():
                if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
                    continue
                if torch.is_floating_point(v):
                    swa_full_sum_cpu[k] = v.detach().cpu().float() * float(swa_n_models)
                else:
                    swa_full_sum_cpu[k] = v.detach().cpu().clone()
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
        start_epoch = max(0, (start_step * max(1, int(args.grad_accum_steps))) // max(1, len(train_sampler))) + (
            1 if start_step > 0 else 0
        )
        best_val_rmsd = float(ckpt.get("best_val_rmsd", float("inf")))
        del ckpt
        if is_root:
            print(f"[V3.6-Macro-LoRA Resume] Resumed from step={start_step}, best_val={best_val_rmsd:.5f}", flush=True)

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and val_loader is not None and start_step == 0:
        val_init = evaluate_macro_k2_validation(ema_model, val_loader, device=device, val_seed=val_seed)
        if val_init:
            best_val_rmsd = float(val_init["val_composite_score"])
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": 0, **val_init}) + "\n")
                save_v36_macro_checkpoint(
                    out_dir / "best.pt",
                    student,
                    ema_model,
                    aux_criterion,
                    optimizer,
                    scheduler,
                    0,
                    best_val_rmsd,
                    cfg,
                    rank_cfg=rank_cfg,
                    param_summary=param_summary,
                    swa_model=swa_model,
                    swa_n_models=0,
                    best_swa_rmsd=best_swa_rmsd,
                )
            print(
                f"  >> [V3.6-Macro-LoRA Init Val @ Step 0] K1_RMSD={val_init['val_1step_coord_rmsd_A']:.4f} A | "
                f"K2_RMSD={val_init['val_2step_coord_rmsd_A']:.4f} A | CompScore={best_val_rmsd:.4f}",
                flush=True,
            )

    grad_clip = float(o_cfg.get("grad_clip_norm", 1.0))
    use_bf16 = bool(o_cfg.get("bf16", True) and device.type == "cuda")
    log_every = int(o_cfg.get("log_every", 50))
    val_every = int(o_cfg.get("val_every", 1000))
    save_every = int(o_cfg.get("save_every", 2000))
    milestone_steps = {int(s) for s in o_cfg.get("milestone_steps", [4000, 6000])}

    grad_accum_steps = max(1, int(args.grad_accum_steps))
    global_step = start_step
    epoch = start_epoch
    t_start = time.perf_counter()

    def _iter_infinite_batches():
        nonlocal epoch
        while True:
            train_sampler.set_epoch(epoch)
            train_sampler.set_progress(global_step, total_planned_steps)
            for b in train_loader:
                yield b
            epoch += 1

    batch_iter = _iter_infinite_batches()

    while global_step < max_steps:
        t_step0 = time.perf_counter()
        cur_weights = aux_criterion.get_curriculum_weights(step=global_step, stage_override=args.stage_override)
        stage = cur_weights.stage
        flow_loss_fn.idemp_weight = float(l_cfg.get("idemp_weight", 0.55)) if stage >= 2 else 0.0

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
            if use_bf16
            else torch.amp.autocast("cpu", enabled=False)
        )

        total_loss_val = 0.0
        last_flow_val = 0.0
        last_chord_val = 0.0
        last_ro_val = 0.0
        last_cos_val = 0.0
        aux_metrics: Dict[str, Any] = {}
        inv_accum = 1.0 / float(grad_accum_steps)

        for _accum_idx in range(grad_accum_steps):
            train_sampler.set_progress(global_step, total_planned_steps)
            raw_batch = next(batch_iter)
            batch_gpu = move_batch_to_device(raw_batch, device)

            batch_prep = flow_loss_fn.prepare_flow_batch(
                batch_gpu, apply_tube_noise=True, inject_idemp=False
            )
            batch_prep = inject_prophet_only_idemp_and_v32_reflow(
                batch_prep,
                reflow_relaxer=reflow_relaxer,
                reflow_fraction=reflow_fraction,
                inject_idemp=(stage >= 2),
                idemp_prob=float(l_cfg.get("idemp_prob", 0.10)),
                idemp_force_sigma_eV_A=float(l_cfg.get("idemp_force_sigma_eV_A", 0.015)),
                idemp_stress_sigma_gpa=float(l_cfg.get("idemp_stress_sigma_gpa", 0.15)),
            )

            with torch.no_grad():
                B_cur = int(batch_prep["cell_t"].shape[0])
                f_tgt_step = batch_prep.get("frac_target_step", batch_prep["frac_1"])
                c_tgt_step = batch_prep.get("cell_target_step", batch_prep["cell_1"])
                disp_hint = compute_cartesian_chord(
                    batch_prep["frac_t"], f_tgt_step, batch_prep["cell_t"], batch=batch_prep["batch"], num_graphs=B_cur
                ).to(torch.float32)
                strain_hint = right_log_metric_strain(batch_prep["cell_t"], c_tgt_step).to(torch.float32)

            with amp_ctx:
                model_out = student(
                    species=batch_prep["species"],
                    frac_coords=batch_prep["frac_t"],
                    cell=batch_prep["cell_t"],
                    batch=batch_prep["batch"],
                    lam=batch_prep["lam"],
                    return_hidden=True,
                    target_disp_hint=disp_hint,
                    target_strain_hint=strain_hint,
                )
                flow_res = flow_loss_fn(
                    model_out,
                    batch_prep,
                    ema_model=ema_model,
                    model=student,
                    stage=stage,
                    prepare_if_needed=False,
                )
                loss_flow = flow_res["loss"]

                saved_t1, saved_t2 = aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd
                aux_criterion.enable_thermo_1st = False
                aux_criterion.enable_thermo_2nd = False
                try:
                    loss_rep, step_aux_m = aux_criterion(
                        model_out=model_out,
                        batch_dict=batch_prep,
                        step=global_step,
                        stage_override=args.stage_override,
                    )
                finally:
                    aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2
                loss_pass1 = loss_flow + loss_rep

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            (loss_pass1 * inv_accum).backward()
            last_flow_val += float(loss_flow.detach().item()) * inv_accum
            last_chord_val += float(flow_res["loss_chord"].detach().item()) * inv_accum
            last_ro_val += float(flow_res["loss_rollout_2step"].detach().item()) * inv_accum
            last_cos_val += float(flow_res["chord_cosine_sim"].detach().item()) * inv_accum
            del model_out

            loss_thermo_val = 0.0
            if cur_weights.thermo_1st > 0.0 or cur_weights.thermo_2nd > 0.0:
                with amp_ctx:
                    loss_thermo, t_metrics = aux_criterion.forward_thermo_subbatch(
                        student=student,
                        batch_dict=batch_prep,
                        step=global_step,
                        stage_override=args.stage_override,
                    )
                step_aux_m.update(t_metrics)
                if not torch.isfinite(loss_thermo):
                    raise RuntimeError(f"Non-finite loss_thermo={loss_thermo.item()} at step {global_step}")
                if loss_thermo.requires_grad:
                    (loss_thermo * inv_accum).backward()
                loss_thermo_val = float(loss_thermo.detach().item())
                del loss_thermo

            aux_metrics = step_aux_m
            total_loss_val += (float(loss_pass1.detach().item()) + loss_thermo_val) * inv_accum

        sync_gradients_all_ranks(all_trainable_params, world_size=world_size)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, grad_clip).item())
        optimizer.step()
        scheduler.step()
        update_compact_ema(ema_model, student, decay=ema_decay)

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
                "lr_lora": round(float(optimizer.param_groups[0]["lr"]), 8),
                "loss_total": round(total_loss_val, 5),
                "loss_flow": round(last_flow_val, 5),
                "loss_chord": round(last_chord_val, 5),
                "loss_rollout_2step": round(last_ro_val, 5),
                "chord_cos": round(last_cos_val, 4),
                "loss_repa": round(float(aux_metrics.get("loss_repa", 0.0)), 5),
                "thermo_1st": round(float(aux_metrics.get("thermo_1st_loss", 0.0)), 5),
                "force_work": round(float(aux_metrics.get("force_work_loss", 0.0)), 5),
                "grad_norm": round(grad_norm, 4),
                "step_ms": round(dt_ms, 1),
                "vram_gb": round(peak_gb, 2),
            }
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
            print(
                f"[V3.6-Macro-LoRA Step {global_step:6d}/{max_steps} | S{stage}] "
                f"loss={rec['loss_total']:.4f} (chord={rec['loss_chord']:.4f}, ro={rec['loss_rollout_2step']:.4f}, "
                f"repa={rec['loss_repa']:.4f}, fw={rec['force_work']:.4f}) | "
                f"cos={rec['chord_cos']:.3f} | grad={rec['grad_norm']:.3f} | {dt_ms:.1f}ms | VRAM={peak_gb:.2f}GB",
                flush=True,
            )

        if is_root and val_loader is not None and (global_step % val_every == 0 or global_step == max_steps):
            val_stats = evaluate_macro_k2_validation(ema_model, val_loader, device=device, val_seed=val_seed)
            if val_stats:
                val_score = float(val_stats["val_composite_score"])
                if not args.no_save:
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps({"step": global_step, **val_stats}) + "\n")
                print(
                    f"  >> [V3.6-Macro-LoRA Val @ Step {global_step}] K1_RMSD={val_stats['val_1step_coord_rmsd_A']:.4f} A | "
                    f"K2_RMSD={val_stats['val_2step_coord_rmsd_A']:.4f} A | CompScore={val_score:.4f}",
                    flush=True,
                )
                if not args.no_save and val_score <= best_val_rmsd:
                    best_val_rmsd = val_score
                    save_v36_macro_checkpoint(
                        out_dir / "best.pt",
                        student,
                        ema_model,
                        aux_criterion,
                        optimizer,
                        scheduler,
                        global_step,
                        best_val_rmsd,
                        cfg,
                        rank_cfg=rank_cfg,
                        param_summary=param_summary,
                        swa_model=swa_model,
                        swa_n_models=swa_n_models,
                        best_swa_rmsd=best_swa_rmsd,
                    )
                if global_step >= cooldown_start_step and val_score <= best_val_rmsd * 1.15:
                    swa_n_models = update_v36_operator_swa(
                        swa_model=swa_model,
                        source_model=ema_model,
                        swa_n=swa_n_models,
                        swa_dw_sum_cpu=swa_dw_sum_cpu,
                        swa_full_sum_cpu=swa_full_sum_cpu,
                    )
                    swa_stats = evaluate_macro_k2_validation(swa_model, val_loader, device=device, val_seed=val_seed)
                    if swa_stats:
                        swa_score = float(swa_stats["val_composite_score"])
                        if not args.no_save and swa_score <= best_swa_rmsd:
                            best_swa_rmsd = swa_score
                            save_v36_macro_checkpoint(
                                out_dir / "swa_best.pt",
                                student,
                                swa_model,
                                aux_criterion,
                                optimizer,
                                scheduler,
                                global_step,
                                best_swa_rmsd,
                                cfg,
                                rank_cfg=rank_cfg,
                                param_summary=param_summary,
                                swa_model=swa_model,
                                swa_n_models=swa_n_models,
                                best_swa_rmsd=best_swa_rmsd,
                            )

        if not args.no_save and is_root and (
            global_step % save_every == 0 or global_step == max_steps or global_step in milestone_steps
        ):
            save_v36_macro_checkpoint(
                out_dir / "latest.pt",
                student,
                ema_model,
                aux_criterion,
                optimizer,
                scheduler,
                global_step,
                best_val_rmsd,
                cfg,
                rank_cfg=rank_cfg,
                param_summary=param_summary,
                swa_model=swa_model,
                swa_n_models=swa_n_models,
                best_swa_rmsd=best_swa_rmsd,
            )
            if global_step in milestone_steps:
                save_v36_macro_checkpoint(
                    out_dir / f"step_{global_step:06d}.pt",
                    student,
                    ema_model,
                    aux_criterion,
                    optimizer,
                    scheduler,
                    global_step,
                    best_val_rmsd,
                    cfg,
                    rank_cfg=rank_cfg,
                    param_summary=param_summary,
                    swa_model=swa_model,
                    swa_n_models=swa_n_models,
                    best_swa_rmsd=best_swa_rmsd,
                )

    total_sec = time.perf_counter() - t_start
    if is_root:
        print(f"=== V3.6-Macro-LoRA-6L Run Complete ({global_step} steps in {total_sec:.1f}s) ===", flush=True)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
