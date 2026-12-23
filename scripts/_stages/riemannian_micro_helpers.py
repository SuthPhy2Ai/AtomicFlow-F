#!/usr/bin/env python3
"""Unified Stage-2 Trainer for `V4.0-RiemannianMicro` (`0` Teacher FIRE Steps).

Supports BOTH parameter-budget tracks with bit-exact Step-0 warm-start parity:
  1. `backbone_mode: "v36_duallora"` (`~57.75M < 62.44M` Prophet Teacher, `240/240` `data_ptr()` matches);
  2. `backbone_mode: "v38_asvd"` (`~31.18M < 31.22M = 0.5x` Prophet Teacher, `162/162` `data_ptr()` matches).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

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
from prophet_flow.losses.v40_stiffness_ellipsoid_loss import (
    V40MicroRefinerAuxCriterion,
    V40StiffnessEllipsoidMicroLoss,
)
from prophet_flow.models.v35_blocklora_micro import (
    V35BlockLoRARankConfig,
    verify_compact_blocklora_checkpoint_dict,
)
from prophet_flow.models.v36_duallora_cascade import (
    build_v36_blocklora_macro_model,
    count_v36_duallora_unique_parameters,
    extract_operator_deltas_generic,
    extract_v27_base_trunk_tensors,
    project_operator_dicts_generic_,
    rebind_blocklora_base_dict,
)
from prophet_flow.models.v38_hybrid_asvd_cascade import (
    V38_MAX_TOTAL_CASCADE_PARAMS,
    V38HybridASVDTrunkRankConfig,
    build_v38_hybrid_asvd_macro_model,
    count_v38_hybrid_asvd_unique_parameters,
    rebind_v38_micro_to_macro_refs,
)
from prophet_flow.models.v40_riemannian_micro import (
    V40RiemannianMicroRefinerModel,
    build_v40_asvd_micro_model,
    build_v40_duallora_micro_model,
    load_v40_compact_blocklora_any_model,
)

_SHARED_BASE_SUFFIXES = (".w_base", ".u_base", ".v_base")


@torch.no_grad()
def broadcast_v40_student_from_rank0(model: nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    for pname, p in model.named_parameters():
        if ".tp." in pname or p.numel() == 0:
            continue
        if not p.data.is_contiguous():
            p.data = p.data.contiguous()
        dist.broadcast(p.data, src=0)
    for bname, b in model.named_buffers():
        if ".tp." in bname or b.numel() == 0 or bname.endswith(_SHARED_BASE_SUFFIXES):
            continue
        if not b.data.is_contiguous():
            b.data = b.data.contiguous()
        dist.broadcast(b.data, src=0)


@torch.no_grad()
def update_v40_ema(ema_model: nn.Module, student_model: nn.Module, decay: float) -> None:
    d = float(decay)
    one_minus = 1.0 - d
    stu_params = dict(student_model.named_parameters())
    for k_e, p_e in ema_model.named_parameters():
        if ".tp." in k_e or p_e.numel() == 0:
            continue
        p_s = stu_params[k_e]
        p_e.data.mul_(d).add_(p_s.data, alpha=one_minus)

    stu_bufs = dict(student_model.named_buffers())
    for k_e, b_e in ema_model.named_buffers():
        if ".tp." in k_e or b_e.numel() == 0 or k_e.endswith(_SHARED_BASE_SUFFIXES):
            continue
        if k_e in stu_bufs and torch.is_floating_point(b_e):
            b_e.data.copy_(stu_bufs[k_e].data)


def build_v40_optimizer_and_scheduler(
    student: nn.Module,
    aux_criterion: nn.Module,
    cfg_optim: Dict[str, Any],
    total_steps: int,
    warmup_steps: int,
    cooldown_start_step: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, List[nn.Parameter], Dict[str, int]]:
    lr_lora = float(cfg_optim.get("lr_lora", 3.0e-5))
    lr_stem = float(cfg_optim.get("lr_stem_and_norms", lr_lora))
    lr_heads = float(cfg_optim.get("lr_heads_and_aux", 5.5e-5))
    wd = float(cfg_optim.get("weight_decay", 0.01))
    min_lr = float(cfg_optim.get("min_lr", 1.0e-6))
    cooldown_ratio = float(cfg_optim.get("cooldown_lr_ratio", 0.20))

    stem_prefixes = (
        "node_z_emb_fn1.",
        "node_z_emb_fn2.",
        "rbf_proj1.",
        "rbf_proj2.",
        "mc_proj.",
        "update_mlp.",
        "edge_radial_fn.",
    )
    no_decay_tokens = (
        "bias",
        "norm",
        "adaln",
        "ada_proj",
        "atom_energies",
        "scale",
        "shift",
        "gamma_",
    )

    lora_params: List[nn.Parameter] = []
    stem_decay: List[nn.Parameter] = []
    stem_no_decay: List[nn.Parameter] = []
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []

    for pname, p in student.named_parameters():
        if not p.requires_grad or ".tp." in pname or p.numel() == 0:
            continue
        if ".parametrizations." in pname:
            lora_params.append(p)
            continue
        lname = pname.lower()
        is_no_decay = (p.ndim <= 1) or any(tok in lname for tok in no_decay_tokens)
        if pname.startswith(stem_prefixes) or (pname.startswith("layers.") and "ada_proj" not in pname):
            (stem_no_decay if is_no_decay else stem_decay).append(p)
        else:
            (head_no_decay if is_no_decay else head_decay).append(p)

    for pname, p in aux_criterion.named_parameters():
        if not p.requires_grad or p.numel() == 0:
            continue
        is_no_decay = (p.ndim <= 1) or any(tok in pname.lower() for tok in no_decay_tokens)
        (head_no_decay if is_no_decay else head_decay).append(p)

    param_groups = [
        {"params": lora_params, "lr": lr_lora, "weight_decay": 0.0, "name": "lora_no_decay"},
        {"params": stem_decay, "lr": lr_stem, "weight_decay": wd, "name": "stem_decay"},
        {"params": stem_no_decay, "lr": lr_stem, "weight_decay": 0.0, "name": "stem_no_decay"},
        {"params": head_decay, "lr": lr_heads, "weight_decay": wd, "name": "heads_decay"},
        {"params": head_no_decay, "lr": lr_heads, "weight_decay": 0.0, "name": "heads_no_decay"},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    min_factor = min_lr / max(lr_lora, 1e-12)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(min_factor, float(step + 1) / float(warmup_steps))
        if step < cooldown_start_step:
            return 1.0
        rem = max(1, total_steps - cooldown_start_step)
        prog = min(1.0, max(0.0, float(step - cooldown_start_step) / float(rem)))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return max(min_factor, cooldown_ratio + (1.0 - cooldown_ratio) * cos_val)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    all_params = [p for g in param_groups for p in g["params"]]
    counts = {
        "lora_numel": sum(p.numel() for p in lora_params),
        "stem_and_norms_numel": sum(p.numel() for p in stem_decay + stem_no_decay),
        "heads_and_aux_numel": sum(p.numel() for p in head_decay + head_no_decay),
        "total_trainable_numel": sum(p.numel() for p in all_params),
    }
    return optimizer, scheduler, all_params, counts


def _export_compact_v40_sd_cpu(model: nn.Module, max_micro_params: int) -> Dict[str, torch.Tensor]:
    sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".tp." not in k and not k.endswith("species_cov_radii")
    }
    if any(k.endswith(_SHARED_BASE_SUFFIXES) for k in sd):
        bad = [k for k in sd if k.endswith(_SHARED_BASE_SUFFIXES)]
        raise RuntimeError(f"Shared trunk base buffers leaked into V4.0 compact state_dict: {bad[:5]}")
    verify_compact_blocklora_checkpoint_dict(sd, max_micro_unique_params=max_micro_params)
    return sd


def save_v40_micro_checkpoint(
    path: Path,
    backbone_mode: str,
    student: V40RiemannianMicroRefinerModel,
    ema_model: V40RiemannianMicroRefinerModel,
    aux_criterion: V40MicroRefinerAuxCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_rmsd: float,
    full_cfg: Dict[str, Any],
    micro_rank_cfg: V35BlockLoRARankConfig,
    macro_rank_cfg: Optional[V35BlockLoRARankConfig],
    param_summary: Dict[str, Any],
    macro_ckpt_path: str,
    swa_model: Optional[V40RiemannianMicroRefinerModel] = None,
    swa_n_models: int = 0,
    best_swa_rmsd: float = float("inf"),
    start_warp_coeff: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m_cfg = full_cfg["model"]
    max_total = int(m_cfg.get("max_total_cascade_params", 62_440_000 if backbone_mode == "v36_duallora" else V38_MAX_TOTAL_CASCADE_PARAMS))
    if int(param_summary["total_unique_cascade_params"]) >= max_total:
        raise RuntimeError(
            f"V4.0 Total Cascade params ({param_summary['total_unique_cascade_params']:,}) >= budget ({max_total:,})!"
        )
    max_mic = 14_000_000 if backbone_mode == "v36_duallora" else 10_000_000

    stu_sd = _export_compact_v40_sd_cpu(student, max_micro_params=max_mic)
    ema_sd = _export_compact_v40_sd_cpu(ema_model, max_micro_params=max_mic)
    swa_sd = (
        _export_compact_v40_sd_cpu(swa_model, max_micro_params=max_mic)
        if (swa_model is not None and int(swa_n_models) > 0)
        else None
    )

    model_cfg: Dict[str, Any] = {
        "architecture": "V40RiemannianMicroRefiner",
        "backbone_mode": str(backbone_mode),
        "is_compact_v36_duallora": (backbone_mode == "v36_duallora"),
        "is_compact_v38_hybrid_asvd": (backbone_mode == "v38_asvd"),
        "n_layers": int(m_cfg.get("n_layers", 6)),
        "cond_dim": int(m_cfg.get("cond_dim", 256)),
        "max_disp_A": float(m_cfg.get("max_disp_A", 0.50)),
        "max_strain": float(m_cfg.get("max_strain", 0.10)),
        "enable_edge_spring": bool(m_cfg.get("enable_edge_spring", True)),
        "edge_spring_cutoff": float(m_cfg.get("edge_spring_cutoff", 4.5)),
        "edge_spring_hidden_dim": int(m_cfg.get("edge_spring_hidden_dim", 128)),
        "enable_secant_memory": bool(m_cfg.get("enable_secant_memory", True)),
        "enable_spd_metric_arch": bool(m_cfg.get("enable_spd_metric_arch", False)),
        "enable_powell_bfgs": bool(m_cfg.get("enable_powell_bfgs", False)),
        "enable_warped_pullback": bool(m_cfg.get("enable_warped_pullback", False)),
        "target_warp_coeff": float(m_cfg.get("target_warp_coeff", 0.50)),
        "riem_hidden_dim": int(m_cfg.get("riem_hidden_dim", 48)),
        "piezo_channels": int(m_cfg.get("piezo_channels", 16)),
        "voigt_hidden_dim": int(m_cfg.get("voigt_hidden_dim", 48)),
        "voigt_c02": int(m_cfg.get("voigt_c02", 24)),
        "voigt_c4": int(m_cfg.get("voigt_c4", 16)),
        "macro_steps": int(m_cfg.get("macro_steps", 2)),
        "micro_steps": int(m_cfg.get("micro_steps", 2)),
        "macro_checkpoint": str(macro_ckpt_path),
        "prophet_checkpoint": str(full_cfg["paths"]["prophet_checkpoint"]),
        "teacher_fire_steps": 0,
        "rank_config": micro_rank_cfg.to_dict(),
        "trainer_version": "v4.0_riemannian_micro_pure_student",
        **param_summary,
    }
    if backbone_mode == "v36_duallora":
        model_cfg["base_trunk_checkpoint"] = str(full_cfg["paths"]["base_trunk_checkpoint"])
        if macro_rank_cfg is not None:
            model_cfg["macro_rank_config"] = macro_rank_cfg.to_dict()

    aux_sd = {
        k: v.detach().cpu().clone()
        for k, v in aux_criterion.state_dict().items()
        if ".tp." not in k and not k.startswith("_teacher_box.")
    }
    payload: Dict[str, Any] = {
        "step": int(step),
        "best_val_rmsd": float(best_val_rmsd),
        "swa_n_models": int(swa_n_models),
        "best_swa_rmsd": float(best_swa_rmsd),
        "start_warp_coeff": float(start_warp_coeff),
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


@torch.no_grad()
def update_v40_operator_swa(
    swa_model: V40RiemannianMicroRefinerModel,
    source_model: V40RiemannianMicroRefinerModel,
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
        if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii") or k.endswith(_SHARED_BASE_SUFFIXES):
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


def compute_warp_schedule(
    step: int,
    warmup_steps: int,
    target_warp: float,
    enable_warp: bool,
    start_warp: float = 0.0,
) -> float:
    if not enable_warp:
        return 0.0
    if warmup_steps <= 0 or step >= warmup_steps:
        return float(target_warp)
    prog = float(step) / float(max(1, warmup_steps))
    s0 = float(start_warp)
    s1 = float(target_warp)
    return s0 + (s1 - s0) * 0.5 * (1.0 - math.cos(math.pi * prog))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage-2 V4.0-RiemannianMicro Trainer (V3.6 DualLoRA & V3.8/V3.9 ASVD)")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--macro-checkpoint", type=str, default=None)
    ap.add_argument("--micro-init-checkpoint", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--stage-override", type=int, default=None)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-val", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t21 = importlib.import_module("micro_refiner_helpers")
    rank, world_size, local_rank, device = t21.setup_distributed(args.device)
    is_root = rank == 0

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    p_cfg = cfg["paths"]
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    c_cfg = cfg["curriculum"]
    l_cfg = cfg["losses"]
    o_cfg = cfg["optim"]

    backbone_mode = str(m_cfg.get("backbone_mode", "v36_duallora")).lower()
    if backbone_mode not in ("v36_duallora", "v38_asvd"):
        raise ValueError(f"Unsupported backbone_mode='{backbone_mode}'")

    if args.output_dir is not None:
        p_cfg["output_dir"] = str(args.output_dir)
    if args.macro_checkpoint is not None:
        if backbone_mode == "v36_duallora":
            p_cfg["macro_lora_checkpoint"] = str(args.macro_checkpoint)
        else:
            p_cfg["asvd_macro_checkpoint"] = str(args.macro_checkpoint)
    if args.micro_init_checkpoint is not None:
        p_cfg["micro_init_checkpoint"] = str(args.micro_init_checkpoint)

    seed = int(cfg.get("seed", 4001))
    val_seed = seed + 999
    t21.set_all_seeds(seed + rank * 101)

    out_dir = Path(p_cfg["output_dir"])
    if is_root and not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as wf:
            yaml.safe_dump(cfg, wf, sort_keys=False)

    mixed_curric = MixedRegimeCurriculum.from_config(
        d_cfg.get("mixed_curriculum", None),
        stage1_steps=int(c_cfg["stage1_steps"]),
        stage2_steps=int(c_cfg["stage2_steps"]),
        stage3_steps=int(c_cfg["stage3_steps"]),
    )
    train_lmdb_spec = p_cfg.get("train_lmdb_dirs") or d_cfg.get("train_lmdb_dirs") or p_cfg["train_lmdb_dir"]
    train_ds = build_v26_trajectory_dataset(
        db_dirs=train_lmdb_spec,
        fixed_point_prob=float(d_cfg.get("fixed_point_prob_dataset", 0.0)),
        one_step_prob=float(d_cfg.get("one_step_prob", 1.0)),
        ridge_prob=float(d_cfg.get("ridge_prob", 0.04)),
        heavy_tail_shear_prob=float(d_cfg.get("heavy_tail_shear_prob", 0.42)),
        sublattice_shock_prob=float(d_cfg.get("sublattice_shock_prob", 0.60)),
        multi_sublattice_prob=float(d_cfg.get("multi_sublattice_prob", 0.55)),
        static_alpha_core=float(d_cfg.get("static_alpha_core", 0.66)),
        seed=seed + rank * 101,
    )
    batch_size = max(4, min(int(d_cfg["batch_size_per_gpu"]), max(4, len(train_ds) // max(1, world_size))))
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
        num_workers=int(d_cfg.get("num_workers", 0)),
        persistent_workers=False,
        collate_fn=collate_prophet_flow,
        pin_memory=(device.type == "cuda"),
    )

    val_loader: Optional[DataLoader] = None
    val_dir = Path(p_cfg.get("val_lmdb_dir", ""))
    if is_root and not args.no_val and val_dir.is_dir() and (val_dir / "trajectories.lmdb").exists():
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

    prophet_ckpt = str(p_cfg["prophet_checkpoint"])
    effective_use_kernel = bool(m_cfg.get("use_kernel", True) and device.type == "cuda")
    macro_steps = int(m_cfg.get("macro_steps", 2))
    micro_steps = int(m_cfg.get("micro_steps", 2))
    micro_rank_cfg = V35BlockLoRARankConfig.from_dict(m_cfg.get("rank_config", None))

    enable_spd_arch = bool(m_cfg.get("enable_spd_metric_arch", False))
    enable_bfgs = bool(m_cfg.get("enable_powell_bfgs", False))
    enable_warp = bool(m_cfg.get("enable_warped_pullback", False))
    target_warp_coeff = float(m_cfg.get("target_warp_coeff", 0.50))
    warmup_steps = int(c_cfg.get("warmup_steps", 200))

    init_aux_sd = None
    compact_init_sd = None
    micro_init_ckpt = str(
        p_cfg.get("micro_init_checkpoint")
        or p_cfg.get("v36_micro_init_checkpoint")
        or p_cfg.get("v35_micro_init_checkpoint")
        or ""
    )
    if args.resume is None and micro_init_ckpt and Path(micro_init_ckpt).is_file():
        init_p = torch.load(micro_init_ckpt, map_location="cpu", weights_only=False)
        compact_init_sd = init_p.get("ema_state_dict") or init_p["model_state_dict"]
        if isinstance(init_p, dict) and isinstance(init_p.get("aux_criterion_state_dict"), dict):
            init_aux_sd = {
                k: v
                for k, v in init_p["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
        del init_p

    base_trunk_tensors = None
    o3_specs = None
    shared_asvd_refs = None
    macro_rank_cfg: Optional[V35BlockLoRARankConfig] = None

    v40_common_kwargs = dict(
        n_layers=int(m_cfg.get("n_layers", 6)),
        cond_dim=int(m_cfg.get("cond_dim", 256)),
        max_disp_A=float(m_cfg.get("max_disp_A", 0.50)),
        max_strain=float(m_cfg.get("max_strain", 0.10)),
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_secant_memory=bool(m_cfg.get("enable_secant_memory", True)),
        enable_spd_metric_arch=enable_spd_arch,
        enable_powell_bfgs=enable_bfgs,
        enable_warped_pullback=enable_warp,
        init_warp_coeff=0.0,
        riem_hidden_dim=int(m_cfg.get("riem_hidden_dim", 48)),
        piezo_channels=int(m_cfg.get("piezo_channels", 16)),
        voigt_hidden_dim=int(m_cfg.get("voigt_hidden_dim", 48)),
        voigt_c02=int(m_cfg.get("voigt_c02", 24)),
        voigt_c4=int(m_cfg.get("voigt_c4", 16)),
        use_kernel=effective_use_kernel,
        device=device,
    )

    if backbone_mode == "v36_duallora":
        max_total_params = int(m_cfg.get("max_total_cascade_params", 62_440_000))
        base_trunk_ckpt = str(p_cfg["base_trunk_checkpoint"])
        macro_ckpt_path = str(p_cfg["macro_lora_checkpoint"])

        base_trunk_tensors, _, o3_specs = extract_v27_base_trunk_tensors(
            v27_ckpt_path=base_trunk_ckpt,
            prophet_ckpt_path=prophet_ckpt,
            n_layers=int(m_cfg.get("n_layers", 6)),
            cond_dim=int(m_cfg.get("cond_dim", 256)),
            min_2d_numel=int(micro_rank_cfg.min_2d_numel),
            use_kernel=effective_use_kernel,
            device=device,
        )
        mac_payload = torch.load(macro_ckpt_path, map_location="cpu", weights_only=False)
        mac_cfg = mac_payload.get("config", {}) if isinstance(mac_payload, dict) else {}
        macro_rank_cfg = V35BlockLoRARankConfig.from_dict(mac_cfg.get("rank_config"))
        mac_sd = mac_payload.get("ema_state_dict") or mac_payload["model_state_dict"]
        macro_model, _ = build_v36_blocklora_macro_model(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            prophet_ckpt_path=prophet_ckpt,
            macro_rank_cfg=macro_rank_cfg,
            compact_init_sd=mac_sd,
            n_layers=int(mac_cfg.get("n_layers", 6)),
            cond_dim=int(mac_cfg.get("cond_dim", 256)),
            enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
            edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
            enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
            fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
            use_kernel=effective_use_kernel,
            device=device,
        )
        macro_model.eval()
        macro_model.requires_grad_(False)
        del mac_payload, mac_sd

        student, param_summary = build_v40_duallora_micro_model(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            macro_model=macro_model,
            prophet_ckpt_path=prophet_ckpt,
            micro_rank_cfg=micro_rank_cfg,
            compact_init_sd=compact_init_sd,
            allow_missing_v40_heads=True,
            max_total_cascade_params=max_total_params,
            **v40_common_kwargs,
        )
    else:
        max_total_params = int(m_cfg.get("max_total_cascade_params", V38_MAX_TOTAL_CASCADE_PARAMS))
        macro_ckpt_path = str(p_cfg["asvd_macro_checkpoint"])
        mac_payload = torch.load(macro_ckpt_path, map_location="cpu", weights_only=False)
        mac_cfg = mac_payload.get("config", {}) if isinstance(mac_payload, dict) else {}
        trunk_rank_cfg = V38HybridASVDTrunkRankConfig.from_dict(
            mac_cfg.get("trunk_rank_config")
            or (mac_payload.get("full_config", {}).get("model", {}).get("trunk_rank_config") if isinstance(mac_payload, dict) else None)
        )
        raw_mac_sd = mac_payload.get("ema_state_dict") or mac_payload.get("model_state_dict") or mac_payload
        macro_model, _ = build_v38_hybrid_asvd_macro_model(
            prophet_ckpt_path=prophet_ckpt,
            trunk_rank_cfg=trunk_rank_cfg,
            v38_macro_init_sd=raw_mac_sd,
            n_layers=int(mac_cfg.get("n_layers", 6)),
            cond_dim=int(mac_cfg.get("cond_dim", 256)),
            enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
            edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
            enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
            fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
            use_kernel=effective_use_kernel,
            device=device,
        )
        macro_model.eval()
        macro_model.requires_grad_(False)
        del mac_payload, raw_mac_sd

        student, shared_asvd_refs, param_summary = build_v40_asvd_micro_model(
            macro_model=macro_model,
            micro_rank_cfg=micro_rank_cfg,
            prophet_ckpt_path=prophet_ckpt,
            compact_init_sd=compact_init_sd,
            allow_missing_v40_heads=True,
            asvd_damp=float(m_cfg.get("asvd_damp", 1e-4)),
            zero_init_gain=float(m_cfg.get("zero_init_gain", 1.0)),
            max_total_cascade_params=max_total_params,
            **v40_common_kwargs,
        )

    del compact_init_sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    student.train()

    enable_ellip_loss = bool(l_cfg.get("enable_ellipsoid_stiffness_loss", False))
    flow_loss_fn = V40StiffnessEllipsoidMicroLoss(
        enable_ellipsoid_stiffness_loss=enable_ellip_loss,
        enable_warped_pullback=enable_warp,
        eta_aniso_s1=float(l_cfg.get("eta_aniso_s1", 0.45)),
        eta_aniso_s2=float(l_cfg.get("eta_aniso_s2", 1.00)),
        eta_aniso_l_s1=float(l_cfg.get("eta_aniso_l_s1", 0.45)),
        eta_aniso_l_s2=float(l_cfg.get("eta_aniso_l_s2", 1.00)),
        sqrt_g_stiff=float(l_cfg.get("sqrt_g_stiff", 2.20)),
        sqrt_g_soft=float(l_cfg.get("sqrt_g_soft", 0.70)),
        sqrt_gl_stiff=float(l_cfg.get("sqrt_gl_stiff", 1.80)),
        sqrt_gl_soft=float(l_cfg.get("sqrt_gl_soft", 0.75)),
        dft_dz_x_stiff=float(l_cfg.get("dft_dz_x_stiff", 0.0045)),
        dft_dz_x_soft=float(l_cfg.get("dft_dz_x_soft", 0.0220)),
        prophet_dz_x_stiff=float(l_cfg.get("prophet_dz_x_stiff", 0.0010)),
        dft_dz_l_stiff=float(l_cfg.get("dft_dz_l_stiff", 0.0045)),
        dft_dz_l_soft=float(l_cfg.get("dft_dz_l_soft", 0.0160)),
        dft_vol_dz_stiff=float(l_cfg.get("dft_vol_dz_stiff", 0.0060)),
        dft_vol_dz_soft=float(l_cfg.get("dft_vol_dz_soft", 0.0180)),
        dft_edge_dz_stiff=float(l_cfg.get("dft_edge_dz_stiff", 0.0050)),
        dft_edge_dz_soft=float(l_cfg.get("dft_edge_dz_soft", 0.0220)),
        stiff_cutoff=float(l_cfg.get("stiff_cutoff", 4.2)),
        lambda_coord=float(l_cfg.get("lambda_coord", 1.0)),
        lambda_lattice=float(l_cfg.get("lambda_lattice", 10.0)),
        huber_delta_x=float(l_cfg.get("huber_delta_x", 0.008)),
        huber_delta_l=float(l_cfg.get("huber_delta_l", 0.003)),
        gamma_tail_x=float(l_cfg.get("gamma_tail_x", 3.0)),
        lattice_mse_scale=float(l_cfg.get("lattice_mse_scale", 12.0)),
        step1_weight=float(l_cfg.get("step1_weight", 0.50)),
        step2_weight=float(l_cfg.get("step2_weight", 1.35)),
        asym_bond_weight=float(l_cfg.get("asym_bond_weight", 0.40)),
        asym_eos_weight=float(l_cfg.get("asym_eos_weight", 1.60)),
        asym_comp_ratio=float(l_cfg.get("asym_comp_ratio", 6.0)),
        asym_pauli_quad=float(l_cfg.get("asym_pauli_quad", 30.0)),
        asym_eos_comp_ratio=float(l_cfg.get("asym_eos_comp_ratio", 4.0)),
        bond_cutoff=float(l_cfg.get("bond_cutoff", 3.6)),
        idemp_weight=float(l_cfg.get("idemp_weight", 0.65)),
        macro_onpolicy_prob=float(l_cfg.get("macro_onpolicy_prob", 0.85)),
        fixed_point_prob=float(l_cfg.get("fixed_point_prob", 0.14)),
        near_micro_disp_range=tuple(l_cfg.get("near_micro_disp_range", [0.005, 0.080])),
        near_micro_strain_range=tuple(l_cfg.get("near_micro_strain_range", [0.0015, 0.022])),
        hard_element_boost=float(l_cfg.get("hard_element_boost", 0.40)),
        high_strain_boost=float(l_cfg.get("high_strain_boost", 0.25)),
        high_strain_thresh=float(l_cfg.get("high_strain_thresh", 0.015)),
        aux_e_weight=float(l_cfg.get("aux_e_weight", 0.02)),
        dft_chord_deadzone_x=float(l_cfg.get("dft_chord_deadzone_x", 0.020)),
        dft_chord_deadzone_l=float(l_cfg.get("dft_chord_deadzone_l", 0.014)),
        prophet_chord_deadzone_x=float(l_cfg.get("prophet_chord_deadzone_x", 0.0015)),
        prophet_chord_deadzone_l=float(l_cfg.get("prophet_chord_deadzone_l", 0.0005)),
        prophet_force_tube_gain=float(l_cfg.get("prophet_force_tube_gain", 0.20)),
        idemp_force_sigma_eV_A=float(l_cfg.get("idemp_force_sigma_eV_A", 0.010)),
        idemp_stress_sigma_gpa=float(l_cfg.get("idemp_stress_sigma_gpa", 0.12)),
        idemp_only_prophet=bool(l_cfg.get("idemp_only_prophet", True)),
        enable_step2_repa=bool(l_cfg.get("enable_step2_repa", True)),
        unroll_fmid_prob=float(l_cfg.get("unroll_fmid_prob", 0.30)),
    ).to(device)

    aux_criterion = V40MicroRefinerAuxCriterion(
        ckpt_path=prophet_ckpt,
        use_kernel=effective_use_kernel,
        enable_warped_pullback=enable_warp,
        init_warp_coeff=0.0,
        fs_step1_weight=float(l_cfg.get("fs_step1_weight", 0.35 if enable_ellip_loss else 0.50)),
        fs_step2_weight=float(l_cfg.get("fs_step2_weight", 0.65 if enable_ellip_loss else 0.50)),
        contrastive_layer=int(c_cfg.get("contrastive_layer", 3)),
        repa_early_pair=tuple(c_cfg.get("repa_early_pair", [2, 4])),
        repa_late_pair=tuple(c_cfg.get("repa_late_pair", [4, 8])),
        force_distill_fraction=float(c_cfg.get("force_distill_fraction", 0.65)),
        thermo_subbatch_fraction=float(c_cfg.get("thermo_subbatch_fraction", 0.85)),
        w_repa=float(l_cfg.get("w_repa", 0.10)),
        w_basin=float(l_cfg.get("w_basin", 0.03)),
        w_disp=float(l_cfg.get("w_disp", 0.0)),
        w_force_distill=float(l_cfg.get("w_force_distill", 0.30)),
        w_stress_distill=float(l_cfg.get("w_stress_distill", 0.06)),
        w_thermo_1st=float(l_cfg.get("w_thermo_1st", 1.25)),
        w_thermo_2nd=float(l_cfg.get("w_thermo_2nd", 0.25)),
        w_force_zero_1st=float(l_cfg.get("w_force_zero_1st", 3.80)),
        focal_beta_f=float(l_cfg.get("focal_beta_f", 3.5)),
        unmask_dft_2nd_order=bool(l_cfg.get("unmask_dft_2nd_order", True)),
        deadzone_f=float(l_cfg.get("deadzone_f", 0.004)),
        deadzone_s_gpa=float(l_cfg.get("deadzone_s_gpa", 0.04)),
        deadzone_f_dft=float(l_cfg.get("deadzone_f_dft", 0.008)),
        deadzone_s_dft_gpa=float(l_cfg.get("deadzone_s_dft_gpa", 0.15)),
        distill_deadzone_f_dft=l_cfg.get("distill_deadzone_f_dft", 0.0),
        distill_deadzone_s_dft_gpa=l_cfg.get("distill_deadzone_s_dft_gpa", 0.0),
        distill_focal_beta_f=float(l_cfg.get("distill_focal_beta_f", 2.0)),
        force_huber_delta=float(l_cfg.get("force_huber_delta", 0.010)),
        force_cos_weight=float(l_cfg.get("force_cos_weight", 0.25)),
        max_force_clip_eV_A=float(l_cfg.get("max_force_clip_eV_A", 2.0)),
        max_stress_clip_gpa=float(l_cfg.get("max_stress_clip_gpa", 15.0)),
        tau_e=float(l_cfg.get("tau_e", 0.010)),
        m0_floor=float(l_cfg.get("m0_floor", 0.0005)),
        stage1_steps=int(c_cfg["stage1_steps"]),
        stage2_steps=int(c_cfg["stage2_steps"]),
        stage3_steps=int(c_cfg["stage3_steps"]),
        warmup_steps=warmup_steps,
        enable_repa=bool(l_cfg.get("enable_repa", True)),
        enable_basin=bool(l_cfg.get("enable_basin", True)),
        enable_disp=bool(l_cfg.get("enable_disp", False)),
        enable_force_distill=bool(l_cfg.get("enable_force_distill", True)),
        enable_thermo_1st=bool(l_cfg.get("enable_thermo_1st", True)),
        enable_thermo_2nd=bool(l_cfg.get("enable_thermo_2nd", True)),
        enable_step2_repa=bool(l_cfg.get("enable_step2_repa", True)),
        unroll_fmid_thermo_prob=float(l_cfg.get("unroll_fmid_thermo_prob", 0.30)),
        max_2nd_order_fraction=float(c_cfg.get("max_2nd_order_fraction", 0.40)),
        use_ddp_gather=(world_size > 1),
    ).to(device)

    if init_aux_sd is not None:
        aux_criterion.load_state_dict(init_aux_sd, strict=False)
        del init_aux_sd

    broadcast_v40_student_from_rank0(student)
    broadcast_v40_student_from_rank0(aux_criterion)

    init_compact_sd = _export_compact_v40_sd_cpu(
        student, max_micro_params=(14_000_000 if backbone_mode == "v36_duallora" else 10_000_000)
    )
    if backbone_mode == "v36_duallora":
        assert base_trunk_tensors is not None and o3_specs is not None
        ema_model, _ = build_v40_duallora_micro_model(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            macro_model=macro_model,
            prophet_ckpt_path=prophet_ckpt,
            micro_rank_cfg=micro_rank_cfg,
            compact_init_sd=init_compact_sd,
            allow_missing_v40_heads=False,
            max_total_cascade_params=max_total_params,
            **v40_common_kwargs,
        )
        swa_model, _ = build_v40_duallora_micro_model(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            macro_model=macro_model,
            prophet_ckpt_path=prophet_ckpt,
            micro_rank_cfg=micro_rank_cfg,
            compact_init_sd=init_compact_sd,
            allow_missing_v40_heads=False,
            max_total_cascade_params=max_total_params,
            **v40_common_kwargs,
        )
    else:
        ema_model, _, _ = build_v40_asvd_micro_model(
            macro_model=macro_model,
            micro_rank_cfg=micro_rank_cfg,
            prophet_ckpt_path=prophet_ckpt,
            compact_init_sd=init_compact_sd,
            allow_missing_v40_heads=False,
            asvd_damp=float(m_cfg.get("asvd_damp", 1e-4)),
            zero_init_gain=float(m_cfg.get("zero_init_gain", 1.0)),
            max_total_cascade_params=max_total_params,
            **v40_common_kwargs,
        )
        swa_model, _, _ = build_v40_asvd_micro_model(
            macro_model=macro_model,
            micro_rank_cfg=micro_rank_cfg,
            prophet_ckpt_path=prophet_ckpt,
            compact_init_sd=init_compact_sd,
            allow_missing_v40_heads=False,
            asvd_damp=float(m_cfg.get("asvd_damp", 1e-4)),
            zero_init_gain=float(m_cfg.get("zero_init_gain", 1.0)),
            max_total_cascade_params=max_total_params,
            **v40_common_kwargs,
        )
    del init_compact_sd
    ema_model.eval()
    ema_model.requires_grad_(False)
    swa_model.eval()
    swa_model.requires_grad_(False)
    ema_decay = float(m_cfg.get("ema_decay", 0.9990))

    total_planned_steps = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"]) + int(c_cfg["stage3_steps"])
    cooldown_start_step = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"])
    max_steps = int(args.max_steps) if args.max_steps is not None else total_planned_steps

    optimizer, scheduler, all_trainable_params, group_counts = build_v40_optimizer_and_scheduler(
        student=student,
        aux_criterion=aux_criterion,
        cfg_optim=o_cfg,
        total_steps=total_planned_steps,
        warmup_steps=warmup_steps,
        cooldown_start_step=cooldown_start_step,
    )

    if is_root:
        print(
            f"[V4.0-Riemannian Init ({backbone_mode})] "
            f"MicroUnique={param_summary['micro_unique_params']/1e6:.3f}M | "
            f"TotalCascade={param_summary['total_unique_cascade_params']/1e6:.3f}M (< {max_total_params/1e6:.2f}M!) | "
            f"Flags=(SPD={enable_spd_arch}, BFGS={enable_bfgs}, Warp={enable_warp}, EllipLoss={enable_ellip_loss}) | "
            f"OptGroups={group_counts}",
            flush=True,
        )

    start_step = 0
    start_epoch = 0
    best_val_rmsd = float("inf")
    swa_n_models = 0
    best_swa_rmsd = float("inf")
    swa_dw_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_full_sum_cpu: Dict[str, torch.Tensor] = {}
    start_warp_coeff = float(student.current_warp_coeff())
    max_mic_cap = 14_000_000 if backbone_mode == "v36_duallora" else 10_000_000

    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_v40_compact_blocklora_any_model(student, ckpt["model_state_dict"], max_unique_params=max_mic_cap, allow_missing_v40_heads=False)
        if backbone_mode == "v36_duallora":
            assert base_trunk_tensors is not None
            rebind_blocklora_base_dict(student, base_trunk_tensors)
        else:
            assert shared_asvd_refs is not None
            rebind_v38_micro_to_macro_refs(student, shared_asvd_refs)

        if "ema_state_dict" in ckpt:
            load_v40_compact_blocklora_any_model(ema_model, ckpt["ema_state_dict"], max_unique_params=max_mic_cap, allow_missing_v40_heads=False)
            if backbone_mode == "v36_duallora":
                rebind_blocklora_base_dict(ema_model, base_trunk_tensors)
            else:
                rebind_v38_micro_to_macro_refs(ema_model, shared_asvd_refs)
        if "swa_state_dict" in ckpt:
            load_v40_compact_blocklora_any_model(swa_model, ckpt["swa_state_dict"], max_unique_params=max_mic_cap, allow_missing_v40_heads=False)
            if backbone_mode == "v36_duallora":
                rebind_blocklora_base_dict(swa_model, base_trunk_tensors)
            else:
                rebind_v38_micro_to_macro_refs(swa_model, shared_asvd_refs)

        swa_n_models = int(ckpt.get("swa_n_models", 0))
        best_swa_rmsd = float(ckpt.get("best_swa_rmsd", float("inf")))
        start_warp_coeff = float(ckpt.get("start_warp_coeff", start_warp_coeff))
        if is_root and swa_n_models > 0:
            cur_swa_dw = extract_operator_deltas_generic(swa_model)
            swa_dw_sum_cpu = {k: (v.float() * float(swa_n_models)) for k, v in cur_swa_dw.items()}
            for k, v in swa_model.state_dict().items():
                if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii") or k.endswith(_SHARED_BASE_SUFFIXES):
                    continue
                if torch.is_floating_point(v):
                    swa_full_sum_cpu[k] = v.detach().cpu().float() * float(swa_n_models)
                else:
                    swa_full_sum_cpu[k] = v.detach().cpu().clone()

        if "aux_criterion_state_dict" in ckpt:
            aux_sd = {k: v for k, v in ckpt["aux_criterion_state_dict"].items() if ".tp." not in k and not k.startswith("_teacher_box.")}
            aux_criterion.load_state_dict(aux_sd, strict=False)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        start_step = int(ckpt.get("step", 0))
        start_epoch = max(0, (start_step * max(1, int(args.grad_accum_steps))) // max(1, len(train_sampler))) + (1 if start_step > 0 else 0)
        best_val_rmsd = float(ckpt.get("best_val_rmsd", float("inf")))
        if backbone_mode == "v36_duallora":
            param_summary = count_v36_duallora_unique_parameters(base_trunk_tensors=base_trunk_tensors, macro_model=macro_model, micro_model=student)
        else:
            param_summary = count_v38_hybrid_asvd_unique_parameters(macro_model=macro_model, micro_model=student)
        del ckpt
        if is_root:
            print(f"[V4.0 Resume] Resumed from step={start_step}, best_val={best_val_rmsd:.5f}", flush=True)

    aux_criterion.set_warp_coeff(student.current_warp_coeff())

    # Save exact V4.0-keyed Step-0 anchor (`step_000000.pt`) for Operator-SVD Soups
    if not args.no_save and is_root and start_step == 0 and not (out_dir / "step_000000.pt").exists():
        save_v40_micro_checkpoint(
            out_dir / "step_000000.pt",
            backbone_mode=backbone_mode,
            student=student,
            ema_model=ema_model,
            aux_criterion=aux_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            step=0,
            best_val_rmsd=best_val_rmsd,
            full_cfg=cfg,
            micro_rank_cfg=micro_rank_cfg,
            macro_rank_cfg=macro_rank_cfg,
            param_summary=param_summary,
            macro_ckpt_path=macro_ckpt_path,
            swa_model=swa_model,
            swa_n_models=0,
            best_swa_rmsd=best_swa_rmsd,
            start_warp_coeff=start_warp_coeff,
        )

    grad_clip = float(o_cfg.get("grad_clip_norm", 1.0))
    use_bf16 = bool(o_cfg.get("bf16", True) and device.type == "cuda")
    log_every = int(o_cfg.get("log_every", 50))
    val_every = int(o_cfg.get("val_every", 1000))
    save_every = int(o_cfg.get("save_every", 2000))
    milestone_steps = {int(s) for s in o_cfg.get("milestone_steps", [4000, 8000])}
    metrics_jsonl = out_dir / "train_metrics.jsonl"

    if is_root and val_loader is not None and start_step == 0:
        with parametrize.cached():
            init_val = t21.evaluate_v30_cascade_validation(
                macro_model=macro_model,
                micro_eval_model=ema_model,
                val_loader=val_loader,
                device=device,
                macro_steps=macro_steps,
                micro_steps=micro_steps,
                val_seed=val_seed,
                thermo_helper=aux_criterion.thermo_loss_fn,
            )
        if init_val:
            init_score = float(init_val.get("val_composite_score", init_val["val_v30_cascade_rmsd_A"]))
            # Log Step-0 diagnostic only (step_000000.pt is already saved; keep best_val_rmsd=inf so best.pt tracks step >= 1!)
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": 0, **init_val}) + "\n")
            print(
                f"  >> [V4.0 Init Val @ Step 0] Macro={init_val['val_macro_k2_rmsd_A']:.4f} A | "
                f"Cascade={init_val['val_v30_cascade_rmsd_A']:.4f} A | "
                f"fmax={init_val.get('val_v30_median_fmax_eV_A', -1):.4f} eV/A | CompScore={init_score:.4f}",
                flush=True,
            )

    grad_accum_steps = max(1, int(args.grad_accum_steps))
    global_step = start_step
    epoch = start_epoch

    def _iter_infinite_batches():
        nonlocal epoch
        while True:
            train_sampler.set_epoch(epoch)
            train_sampler.set_progress(global_step, total_planned_steps)
            for b in train_loader:
                yield b
            epoch += 1

    batch_iter = _iter_infinite_batches()
    swa_every = max(50, int(o_cfg.get("swa_every", 100)))

    while global_step < max_steps:
        t_step0 = time.perf_counter()
        cur_w = aux_criterion.get_v30_weights(step=global_step, stage_override=args.stage_override)
        stage = cur_w.stage

        cur_warp = compute_warp_schedule(
            step=global_step + 1,
            warmup_steps=warmup_steps,
            target_warp=target_warp_coeff,
            enable_warp=enable_warp,
            start_warp=start_warp_coeff,
        )
        student.set_warp_coeff(cur_warp)
        aux_criterion.set_warp_coeff(cur_warp)

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
            if use_bf16
            else torch.amp.autocast("cpu", enabled=False)
        )

        last_flow_val = 0.0
        last_init_rmsd = 0.0
        last_final_rmsd = 0.0
        step_aux_m: Dict[str, Any] = {}
        inv_accum = 1.0 / float(grad_accum_steps)

        for _accum_idx in range(grad_accum_steps):
            train_sampler.set_progress(global_step, total_planned_steps)
            raw_batch = next(batch_iter)
            batch_gpu = t21.move_batch_to_device(raw_batch, device)

            with torch.no_grad(), parametrize.cached():
                micro_batch = flow_loss_fn.prepare_micro_batch(
                    batch_gpu, macro_model=macro_model, macro_steps=macro_steps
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

                saved_t1, saved_t2 = aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd
                aux_criterion.enable_thermo_1st = False
                aux_criterion.enable_thermo_2nd = False
                try:
                    loss_rep, step_aux_m = aux_criterion(
                        model_out=out_s1,
                        batch_dict=micro_batch,
                        step=global_step,
                        stage_override=args.stage_override,
                        skip_thermo=True,
                        model_out_step2=out_s2,
                        f_mid=f_mid,
                        c_mid=c_mid,
                    )
                finally:
                    aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2

                loss_fs, fs_metrics = aux_criterion.forward_force_stress_distill(
                    out_s1=out_s1,
                    out_s2=out_s2,
                    micro_batch=micro_batch,
                    f_mid=f_mid,
                    c_mid=c_mid,
                    step=global_step,
                    stage_override=args.stage_override,
                )
                step_aux_m.update(fs_metrics)
                loss_pass1 = loss_flow + loss_rep + loss_fs

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            (loss_pass1 * inv_accum).backward()
            last_flow_val += float(loss_flow.detach().item()) * inv_accum
            last_init_rmsd += float(flow_res["init_micro_rmsd_A"].item()) * inv_accum
            last_final_rmsd += float(flow_res["final_micro_rmsd_A"].item()) * inv_accum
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
                step_aux_m.update(t_metrics)
                if not torch.isfinite(loss_thermo):
                    raise RuntimeError(f"Non-finite loss_thermo={loss_thermo.item()} at step {global_step}")
                if loss_thermo.requires_grad:
                    (loss_thermo * inv_accum).backward()
                loss_thermo_val = float(loss_thermo.detach().item())

            total_step_loss = float(loss_pass1.detach().item()) + loss_thermo_val

        for _p in all_trainable_params:
            if _p.grad is not None and not _p.grad.is_contiguous():
                _p.grad = _p.grad.contiguous()
        t21.sync_gradients_all_ranks(all_trainable_params, world_size=world_size)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=grad_clip).item())
        optimizer.step()
        scheduler.step()
        global_step += 1

        update_v40_ema(ema_model=ema_model, student_model=student, decay=ema_decay)
        ema_model.set_warp_coeff(cur_warp)

        if is_root and global_step > cooldown_start_step and (
            (global_step - cooldown_start_step) % swa_every == 0 or global_step == total_planned_steps
        ):
            swa_n_models = update_v40_operator_swa(
                swa_model=swa_model,
                source_model=ema_model,
                swa_n=swa_n_models,
                swa_dw_sum_cpu=swa_dw_sum_cpu,
                swa_full_sum_cpu=swa_full_sum_cpu,
            )

        dt_ms = (time.perf_counter() - t_step0) * 1000.0
        if is_root and (global_step % log_every == 0 or global_step == 1):
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            print(
                f"[V4.0-Riemannian Step {global_step:6d}/{max_steps} | S{stage}] "
                f"loss={total_step_loss:.4f} (fl={last_flow_val:.4f}, fd={step_aux_m.get('loss_force_distill', 0.0):.4f}, "
                f"fw={step_aux_m.get('force_zero_1st_loss', 0.0):.4f}) | "
                f"rmsd={last_init_rmsd:.4f}->{last_final_rmsd:.4f} | "
                f"fcos={step_aux_m.get('force_cos_sim', 0.0):.3f} | warp={cur_warp:.3f} | "
                f"grad={grad_norm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and val_loader is not None and (global_step % val_every == 0 or global_step == max_steps):
            with parametrize.cached():
                val_m = t21.evaluate_v30_cascade_validation(
                    macro_model=macro_model,
                    micro_eval_model=ema_model,
                    val_loader=val_loader,
                    device=device,
                    macro_steps=macro_steps,
                    micro_steps=micro_steps,
                    val_seed=val_seed,
                    thermo_helper=aux_criterion.thermo_loss_fn,
                )
            if val_m:
                comp = float(val_m.get("val_composite_score", val_m["val_v30_cascade_rmsd_A"]))
                print(
                    f"  >> [V4.0 Val @ Step {global_step}] Macro={val_m['val_macro_k2_rmsd_A']:.4f} A | "
                    f"Cascade={val_m['val_v30_cascade_rmsd_A']:.4f} A | "
                    f"fmax={val_m.get('val_v30_median_fmax_eV_A', -1):.4f} eV/A | CompScore={comp:.4f}",
                    flush=True,
                )
                if not args.no_save:
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps({"step": global_step, "eval_target": "ema", **val_m}) + "\n")
                    if comp < best_val_rmsd:
                        best_val_rmsd = comp
                        save_v40_micro_checkpoint(
                            out_dir / "best.pt",
                            backbone_mode=backbone_mode,
                            student=student,
                            ema_model=ema_model,
                            aux_criterion=aux_criterion,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=global_step,
                            best_val_rmsd=best_val_rmsd,
                            full_cfg=cfg,
                            micro_rank_cfg=micro_rank_cfg,
                            macro_rank_cfg=macro_rank_cfg,
                            param_summary=param_summary,
                            macro_ckpt_path=macro_ckpt_path,
                            swa_model=swa_model,
                            swa_n_models=swa_n_models,
                            best_swa_rmsd=best_swa_rmsd,
                            start_warp_coeff=start_warp_coeff,
                        )
            if swa_n_models > 0:
                with parametrize.cached():
                    swa_val = t21.evaluate_v30_cascade_validation(
                        macro_model=macro_model,
                        micro_eval_model=swa_model,
                        val_loader=val_loader,
                        device=device,
                        macro_steps=macro_steps,
                        micro_steps=micro_steps,
                        val_seed=val_seed,
                        thermo_helper=aux_criterion.thermo_loss_fn,
                    )
                if swa_val:
                    swa_comp = float(swa_val.get("val_composite_score", swa_val["val_v30_cascade_rmsd_A"]))
                    print(
                        f"  >> [V4.0 SWA(n={swa_n_models}) Val @ Step {global_step}] "
                        f"Cascade={swa_val['val_v30_cascade_rmsd_A']:.4f} A | "
                        f"fmax={swa_val.get('val_v30_median_fmax_eV_A', -1):.4f} eV/A | CompScore={swa_comp:.4f}",
                        flush=True,
                    )
                    if not args.no_save and swa_comp < best_swa_rmsd:
                        best_swa_rmsd = swa_comp
                        save_v40_micro_checkpoint(
                            out_dir / "swa_best.pt",
                            backbone_mode=backbone_mode,
                            student=student,
                            ema_model=swa_model,
                            aux_criterion=aux_criterion,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=global_step,
                            best_val_rmsd=best_val_rmsd,
                            full_cfg=cfg,
                            micro_rank_cfg=micro_rank_cfg,
                            macro_rank_cfg=macro_rank_cfg,
                            param_summary=param_summary,
                            macro_ckpt_path=macro_ckpt_path,
                            swa_model=swa_model,
                            swa_n_models=swa_n_models,
                            best_swa_rmsd=best_swa_rmsd,
                            start_warp_coeff=start_warp_coeff,
                        )

        if is_root and not args.no_save and (
            global_step % save_every == 0 or global_step in milestone_steps or global_step == max_steps
        ):
            save_v40_micro_checkpoint(
                out_dir / "latest.pt",
                backbone_mode=backbone_mode,
                student=student,
                ema_model=ema_model,
                aux_criterion=aux_criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                step=global_step,
                best_val_rmsd=best_val_rmsd,
                full_cfg=cfg,
                micro_rank_cfg=micro_rank_cfg,
                macro_rank_cfg=macro_rank_cfg,
                param_summary=param_summary,
                macro_ckpt_path=macro_ckpt_path,
                swa_model=swa_model,
                swa_n_models=swa_n_models,
                best_swa_rmsd=best_swa_rmsd,
                start_warp_coeff=start_warp_coeff,
            )
            if global_step in milestone_steps:
                save_v40_micro_checkpoint(
                    out_dir / f"step_{global_step:06d}.pt",
                    backbone_mode=backbone_mode,
                    student=student,
                    ema_model=ema_model,
                    aux_criterion=aux_criterion,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=global_step,
                    best_val_rmsd=best_val_rmsd,
                    full_cfg=cfg,
                    micro_rank_cfg=micro_rank_cfg,
                    macro_rank_cfg=macro_rank_cfg,
                    param_summary=param_summary,
                    macro_ckpt_path=macro_ckpt_path,
                    swa_model=swa_model,
                    swa_n_models=swa_n_models,
                    best_swa_rmsd=best_swa_rmsd,
                    start_warp_coeff=start_warp_coeff,
                )

        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
