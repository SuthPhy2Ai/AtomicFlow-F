#!/usr/bin/env python3
"""Isolated P1-B / V3.3 Symmetry-Breaking + Edge-Spring + Exact-F0 6L Macro Trainer.

Warm-starts cleanly from `checkpoints/base_trunk_6l.pt` (`43.6M` 6L Macro) with:
  1. `fp32` Spherical Harmonics & `fp32` Manifold Stepping (`fp32_sh_and_step=True`);
  2. Zero-initialized `MacroPairwiseEdgeSpringHead` (`enable_edge_spring=True`, `< 70K` params, `4.5 A`);
  3. Gated `1.5 mA` Hemisphere-Coset-Aligned Wyckoff Symmetry-Breaking Seed (`enable_wyckoff_seed=True`,
     active ONLY on Schur-locked Wyckoff saddles at `lam < 0.99`, identically `0.0` at `lam = 1.0`);
  4. `V33SymBreakMacroFlowLoss` (`huber_delta_x = 0.018 A`, `dft_chord_deadzone_x = 0.020 A`,
     `80,260` `exact_f0` sidecar targets, `25%` differentiable unwrapped `f_mid_unwrap` 2-step rollout,
     force-gated idempotency);
  5. `V33SymBreakMacroAuxCriterion` (TN-shielded `focal_beta_f = 3.0` Zero-CoM Focal Force-Work +
     Boltzmann basin-entry thermo + `25%` unwrapped 2-step thermo unrolling);
  6. Supports `--max-steps 4000` -> Fast Gate -> `--resume .../latest.pt --max-steps 16000`.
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
for _p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "_stages"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
from prophet_flow.losses.v33_symbreak_macro_loss import (
    V33SymBreakMacroAuxCriterion,
    V33SymBreakMacroFlowLoss,
)
from prophet_flow.manifold import compute_cartesian_chord, right_log_metric_strain
from prophet_flow.models import ProphetFlowModel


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


def build_v33_macro_model(
    ckpt_path: str,
    m_cfg: Dict[str, Any],
    use_kernel: bool,
    device: torch.device,
) -> ProphetFlowModel:
    n_layers = int(m_cfg.get("n_layers", 6))
    cond_dim = int(m_cfg.get("cond_dim", 256))
    en_es = bool(m_cfg.get("enable_edge_spring", True))
    es_cut = float(m_cfg.get("edge_spring_cutoff", 4.5))
    es_hdim = int(m_cfg.get("edge_spring_hidden_dim", 128))
    en_wy = bool(m_cfg.get("enable_wyckoff_seed", True))
    wy_amp = float(m_cfg.get("wyckoff_seed_amp_A", 0.0015))
    wy_shear = float(m_cfg.get("wyckoff_shear_amp", 5.0e-4))
    fp32_sh = bool(m_cfg.get("fp32_sh_and_step", True))

    if use_kernel:
        return ProphetFlowModel.from_pretrained_prophet(
            ckpt_path=ckpt_path,
            n_layers=n_layers,
            cond_dim=cond_dim,
            use_kernel=True,
            device=device,
            enable_edge_spring=en_es,
            edge_spring_cutoff=es_cut,
            edge_spring_hidden_dim=es_hdim,
            enable_wyckoff_seed=en_wy,
            wyckoff_seed_amp_A=wy_amp,
            wyckoff_shear_amp=wy_shear,
            fp32_sh_and_step=fp32_sh,
        )

    with open(ckpt_path, "rb") as pf:
        pcfg = json.loads(pf.readline().decode())
        _ = io.BytesIO(pf.read())
    anums = [int(z) for z in pcfg["atomic_numbers"]]
    aenes = [float(pcfg["atom_energies"][str(z)]) for z in anums]
    model = ProphetFlowModel(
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
        enable_edge_spring=en_es,
        edge_spring_cutoff=es_cut,
        edge_spring_hidden_dim=es_hdim,
        enable_wyckoff_seed=en_wy,
        wyckoff_seed_amp_A=wy_amp,
        wyckoff_shear_amp=wy_shear,
        fp32_sh_and_step=fp32_sh,
    )
    model.load_pretrained_prophet_weights(ckpt_path)
    return model.to(device)


def build_optimizer_and_scheduler(
    student: ProphetFlowModel,
    aux_criterion: V33SymBreakMacroAuxCriterion,
    cfg_optim: Dict[str, Any],
    total_steps: int,
    warmup_steps: int,
    cooldown_start_step: Optional[int] = None,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, List[nn.Parameter]]:
    lr_bb = float(cfg_optim.get("lr_backbone", 3.0e-5))
    lr_head = float(cfg_optim.get("lr_heads_and_aux", 1.2e-4))
    min_lr = float(cfg_optim.get("min_lr", 1.0e-6))
    wd = float(cfg_optim.get("weight_decay", 1.0e-2))
    sched_type = str(cfg_optim.get("scheduler_type", "wsd_cosine_cooldown")).lower()
    cooldown_lr_ratio = float(cfg_optim.get("cooldown_lr_ratio", 0.25))

    head_keywords = (
        "cond_embedder",
        "completion_embedder",
        "init_cond_proj",
        "ada_proj",
        "adaln",
        "vel_x_head",
        "velocity_x_head",
        "strain_head",
        "aux_energy_head",
        "edge_spring_head",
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
    cd_start = int(cooldown_start_step) if cooldown_start_step is not None else int(0.75 * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if sched_type == "wsd_cosine_cooldown":
            if step < cd_start:
                prog1 = float(step - warmup_steps) / float(max(1, cd_start - warmup_steps))
                prog1 = min(max(prog1, 0.0), 1.0)
                return cooldown_lr_ratio + 0.5 * (1.0 - cooldown_lr_ratio) * (1.0 + math.cos(math.pi * prog1))
            prog2 = float(step - cd_start) / float(max(1, total_steps - cd_start))
            prog2 = min(max(prog2, 0.0), 1.0)
            return min_ratio + 0.5 * (cooldown_lr_ratio - min_ratio) * (1.0 + math.cos(math.pi * prog2))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler, all_trainable


@torch.inference_mode()
def evaluate_validation(
    eval_model: ProphetFlowModel,
    val_loader: Optional[DataLoader],
    device: torch.device,
    val_seed: int = 4078,
    max_batches: int = 64,
) -> Dict[str, float]:
    if val_loader is None:
        return {}
    cur_pid = os.getpid()
    val_ds_obj = val_loader.dataset
    for idx_d, sub_ds in enumerate(getattr(val_ds_obj, "datasets", [val_ds_obj])):
        sub_ds._rng = np.random.default_rng(int(val_seed) + 1009 * idx_d)
        sub_ds._rng_pid = cur_pid

    was_training = eval_model.training
    eval_model.eval()

    coord_errs_k1, coord_errs_k2, strain_errs_k1, strain_errs_k2, cos_sims = [], [], [], [], []
    n_crystals = 0

    for b_idx, raw_batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        B = int(batch["cell_t"].shape[0])
        lam_ones = torch.ones((B,), dtype=torch.float32, device=device)
        lam_half = torch.full((B,), 0.5, dtype=torch.float32, device=device)

        out1 = eval_model(
            species=batch["species"],
            frac_coords=batch["frac_t"],
            cell=batch["cell_t"],
            batch=batch["batch"],
            lam=lam_ones,
            return_hidden=False,
        )
        res_cart_k1 = compute_cartesian_chord(
            out1["frac_next"], batch["frac_1"], out1["cell_next"], batch=batch["batch"], num_graphs=B
        )
        res_strain_k1 = right_log_metric_strain(out1["cell_next"], batch["cell_1"])
        tgt_cart = compute_cartesian_chord(
            batch["frac_t"], batch["frac_1"], batch["cell_t"], batch=batch["batch"], num_graphs=B
        )

        out_half = eval_model(
            species=batch["species"],
            frac_coords=batch["frac_t"],
            cell=batch["cell_t"],
            batch=batch["batch"],
            lam=lam_half,
            return_hidden=False,
        )
        out2 = eval_model(
            species=batch["species"],
            frac_coords=out_half["frac_next"],
            cell=out_half["cell_next"],
            batch=batch["batch"],
            lam=lam_ones,
            return_hidden=False,
        )
        res_cart_k2 = compute_cartesian_chord(
            out2["frac_next"], batch["frac_1"], out2["cell_next"], batch=batch["batch"], num_graphs=B
        )
        res_strain_k2 = right_log_metric_strain(out2["cell_next"], batch["cell_1"])

        coord_errs_k1.append(float(torch.sqrt((res_cart_k1 ** 2).sum(dim=-1).mean()).item()))
        coord_errs_k2.append(float(torch.sqrt((res_cart_k2 ** 2).sum(dim=-1).mean()).item()))
        strain_errs_k1.append(float(torch.linalg.norm(res_strain_k1.reshape(B, -1), dim=-1).mean().item()))
        strain_errs_k2.append(float(torch.linalg.norm(res_strain_k2.reshape(B, -1), dim=-1).mean().item()))

        active = tgt_cart.norm(dim=-1) > 1e-3
        if active.any():
            cos_val = float(
                torch.nn.functional.cosine_similarity(out1["w_cart"][active], tgt_cart[active], dim=-1)
                .mean()
                .item()
            )
            cos_sims.append(cos_val)
        n_crystals += B

    if was_training:
        eval_model.train()
    if n_crystals == 0:
        return {}
    r1, r2 = float(np.mean(coord_errs_k1)), float(np.mean(coord_errs_k2))
    s1, s2 = float(np.mean(strain_errs_k1)), float(np.mean(strain_errs_k2))
    return {
        "val_1step_coord_rmsd_A": r1,
        "val_2step_coord_rmsd_A": r2,
        "val_1step_strain_frob": s1,
        "val_2step_strain_frob": s2,
        # Prioritize K=2 basin-entry accuracy (75% K=2 + 25% K=1 + strain)!
        "val_composite_score": 0.25 * r1 + 0.75 * r2 + 1.0 * s2,
        "val_1step_chord_cos": float(np.mean(cos_sims)) if cos_sims else 1.0,
        "val_crystals": float(n_crystals),
    }


def save_checkpoint(
    path: Path,
    student: ProphetFlowModel,
    ema_model: ProphetFlowModel,
    aux_criterion: V33SymBreakMacroAuxCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_rmsd: float,
    full_cfg: Dict[str, Any],
    swa_model: Optional[ProphetFlowModel] = None,
    swa_n_models: int = 0,
    best_swa_rmsd: float = float("inf"),
    epoch: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m_cfg = full_cfg["model"]
    model_cfg = {
        "n_layers": int(m_cfg["n_layers"]),
        "cond_dim": int(m_cfg.get("cond_dim", 256)),
        "enable_edge_spring": bool(m_cfg.get("enable_edge_spring", True)),
        "edge_spring_cutoff": float(m_cfg.get("edge_spring_cutoff", 4.5)),
        "edge_spring_hidden_dim": int(m_cfg.get("edge_spring_hidden_dim", 128)),
        "enable_wyckoff_seed": bool(m_cfg.get("enable_wyckoff_seed", True)),
        "wyckoff_seed_amp_A": float(m_cfg.get("wyckoff_seed_amp_A", 0.0015)),
        "wyckoff_shear_amp": float(m_cfg.get("wyckoff_shear_amp", 5.0e-4)),
        "fp32_sh_and_step": bool(m_cfg.get("fp32_sh_and_step", True)),
        "prophet_checkpoint": str(full_cfg["paths"]["prophet_checkpoint"]),
        "trainer_version": "v3.3_symbreak_macro",
    }
    payload: Dict[str, Any] = {
        "step": int(step),
        "epoch": int(epoch),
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
    p = argparse.ArgumentParser(description="Isolated P1-B / V3.3 Symmetry-Breaking Macro Trainer.")
    p.add_argument(
        "--config",
        type=str,
        default="configs/stage_l3_l4_flow.yaml",
    )
    p.add_argument("--train-lmdb", type=str, default=None)
    p.add_argument("--val-lmdb", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init-weights", type=str, default=None)
    p.add_argument("--stage-override", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def load_and_merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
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
    seed = int(cfg.get("seed", 3301))
    val_seed = seed + 777
    set_all_seeds(seed + rank)

    out_dir = Path(cfg["paths"]["output_dir"])
    if is_root and not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    d_cfg = cfg["data"]
    c_cfg = cfg["curriculum"]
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
        one_step_prob=float(d_cfg.get("one_step_prob", 0.65)),
        ridge_prob=float(d_cfg.get("ridge_prob", 0.06)),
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

    m_cfg = cfg["model"]
    prophet_ckpt = cfg["paths"]["prophet_checkpoint"]
    effective_use_kernel = bool(m_cfg.get("use_kernel", True) and device.type == "cuda")

    student = build_v33_macro_model(
        ckpt_path=prophet_ckpt,
        m_cfg=m_cfg,
        use_kernel=effective_use_kernel,
        device=device,
    )
    init_w_path = args.init_weights if args.init_weights is not None else cfg["paths"].get("init_weights", None)
    has_init_weights = (
        init_w_path is not None
        and str(init_w_path).lower() not in ("", "none", "null")
        and Path(init_w_path).is_file()
    )
    if not has_init_weights and args.resume is None:
        with torch.no_grad():
            nn.init.zeros_(student.velocity_x_head.lin_vec_out.weight)
            nn.init.zeros_(student.strain_head.lin_strain_out.weight)
    student.train()

    l_cfg = cfg["losses"]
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
        idemp_prob=float(l_cfg.get("idemp_prob", 0.12)),
        idemp_weight=float(l_cfg.get("idemp_weight", 0.55)),
        shortcut_weight=float(l_cfg.get("shortcut_weight", 0.50)),
        shortcut_batch_ratio=float(l_cfg.get("shortcut_batch_ratio", 0.25)),
        rollout_2step_weight=float(l_cfg.get("rollout_2step_weight", 1.25)),
        rollout_batch_ratio=float(l_cfg.get("rollout_batch_ratio", 0.75)),
        hard_element_boost=float(l_cfg.get("hard_element_boost", 0.35)),
        high_strain_boost=float(l_cfg.get("high_strain_boost", 0.25)),
        high_strain_thresh=float(l_cfg.get("high_strain_thresh", 0.08)),
        rollout_include_pauli=bool(l_cfg.get("rollout_include_pauli", True)),
        aux_e_weight=float(l_cfg.get("aux_e_weight", 0.02)),
        dft_chord_deadzone_x=float(l_cfg.get("dft_chord_deadzone_x", 0.020)),
        dft_chord_deadzone_l=float(l_cfg.get("dft_chord_deadzone_l", 0.012)),
        prophet_chord_deadzone_x=float(l_cfg.get("prophet_chord_deadzone_x", 0.0015)),
        prophet_chord_deadzone_l=float(l_cfg.get("prophet_chord_deadzone_l", 0.0005)),
        prophet_force_tube_gain=float(l_cfg.get("prophet_force_tube_gain", 0.20)),
        unroll_2step_prob=float(l_cfg.get("unroll_2step_prob", 0.25)),
        idemp_force_sigma_eV_A=float(l_cfg.get("idemp_force_sigma_eV_A", 0.015)),
        idemp_stress_sigma_gpa=float(l_cfg.get("idemp_stress_sigma_gpa", 0.15)),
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
        warmup_steps=int(c_cfg.get("warmup_steps", 600)),
        enable_repa=bool(l_cfg.get("enable_repa", True)),
        enable_basin=bool(l_cfg.get("enable_basin", True)),
        enable_disp=bool(l_cfg.get("enable_disp", True)),
        enable_thermo_1st=bool(l_cfg.get("enable_thermo_1st", True)),
        enable_thermo_2nd=bool(l_cfg.get("enable_thermo_2nd", True)),
        max_2nd_order_fraction=float(c_cfg.get("max_2nd_order_fraction", 0.25)),
        use_ddp_gather=(world_size > 1),
    ).to(device)

    if has_init_weights and args.resume is None:
        ckpt_init = torch.load(init_w_path, map_location="cpu", weights_only=False)
        src_sd = ckpt_init.get("ema_state_dict") or ckpt_init.get("model_state_dict") or ckpt_init
        student.load_state_dict_compat(
            src_sd,
            use_kernel=effective_use_kernel,
            allow_missing_v33_heads=True,
        )
        if isinstance(ckpt_init, dict) and "aux_criterion_state_dict" in ckpt_init:
            aux_criterion.load_state_dict(ckpt_init["aux_criterion_state_dict"], strict=False)
        del ckpt_init
        if device.type == "cuda":
            torch.cuda.empty_cache()

    broadcast_module_from_rank0(student)
    broadcast_module_from_rank0(aux_criterion)

    ema_model = copy.deepcopy(student).to(device)
    ema_model.eval()
    ema_model.requires_grad_(False)
    ema_decay = float(m_cfg.get("ema_decay", 0.9994))

    total_planned_steps = (
        int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"]) + int(c_cfg["stage3_steps"])
    )
    cooldown_start_step = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"])
    max_steps = int(args.max_steps) if args.max_steps is not None else total_planned_steps

    swa_model = copy.deepcopy(student).to("cpu")
    swa_model.eval()
    swa_model.requires_grad_(False)
    swa_n_models = 0
    best_swa_rmsd = float("inf")

    o_cfg = cfg["optim"]
    optimizer, scheduler, all_trainable_params = build_optimizer_and_scheduler(
        student=student,
        aux_criterion=aux_criterion,
        cfg_optim=o_cfg,
        total_steps=total_planned_steps,
        warmup_steps=int(c_cfg.get("warmup_steps", 600)),
        cooldown_start_step=cooldown_start_step,
    )

    start_step = 0
    start_epoch = 0
    best_val_rmsd = float("inf")
    if has_init_weights and args.resume is None and is_root:
        print(
            f"[V3.3 Macro Init] Warm-started from {init_w_path} "
            f"(edge_spring={student.enable_edge_spring}, wyckoff_seed={student.enable_wyckoff_seed}, fp32_sh={student.fp32_sh_and_step})",
            flush=True,
        )

    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        student.load_state_dict_compat(ckpt["model_state_dict"], use_kernel=effective_use_kernel)
        if "ema_state_dict" in ckpt:
            ema_model.load_state_dict_compat(ckpt["ema_state_dict"], use_kernel=effective_use_kernel)
        if "swa_state_dict" in ckpt:
            swa_model.load_state_dict_compat(ckpt["swa_state_dict"], use_kernel=effective_use_kernel)
        swa_n_models = int(ckpt.get("swa_n_models", swa_n_models))
        best_swa_rmsd = float(ckpt.get("best_swa_rmsd", best_swa_rmsd))
        if "aux_criterion_state_dict" in ckpt:
            aux_criterion.load_state_dict(ckpt["aux_criterion_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_rmsd = float(ckpt.get("best_val_rmsd", float("inf")))
        del ckpt

    use_bf16 = bool(o_cfg.get("bf16", True) and device.type == "cuda")
    grad_clip = float(o_cfg.get("grad_clip_norm", 1.0))
    log_every = int(o_cfg.get("log_every", 50))
    val_every = int(o_cfg.get("val_every", 1000))
    save_every = int(o_cfg.get("save_every", 2000))
    milestone_steps = set(int(x) for x in o_cfg.get("milestone_steps", [4000]))

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if has_init_weights and args.resume is None and not args.no_save and is_root and val_loader is not None:
        val_stats_init = evaluate_validation(ema_model, val_loader, device=device, val_seed=val_seed)
        if val_stats_init:
            best_val_rmsd = float(val_stats_init["val_composite_score"])
            val_stats_init["step"] = 0
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(val_stats_init) + "\n")
            save_checkpoint(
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
                f"  >> [V3.3 Macro Init Val @ Step 0] K1_RMSD={val_stats_init['val_1step_coord_rmsd_A']:.4f} A | "
                f"K2_RMSD={val_stats_init['val_2step_coord_rmsd_A']:.4f} A | CompScore={best_val_rmsd:.4f}",
                flush=True,
            )

    global_step = start_step
    epoch = start_epoch
    t_start = time.perf_counter()

    while global_step < max_steps:
        train_sampler.set_epoch(epoch)
        train_sampler.set_progress(global_step, total_planned_steps)
        for raw_batch in train_loader:
            if global_step >= max_steps:
                break
            t_step0 = time.perf_counter()
            batch_gpu = move_batch_to_device(raw_batch, device)

            cur_weights = aux_criterion.get_curriculum_weights(
                step=global_step, stage_override=args.stage_override
            )
            stage = cur_weights.stage
            flow_loss_fn.idemp_weight = float(l_cfg.get("idemp_weight", 0.55)) if stage >= 2 else 0.0

            batch_prep = flow_loss_fn.prepare_flow_batch(
                batch_gpu, apply_tube_noise=True, inject_idemp=(stage >= 2)
            )

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
                if use_bf16
                else torch.amp.autocast("cpu", enabled=False)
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
                loss_rep, aux_metrics = aux_criterion(
                    model_out=model_out,
                    batch_dict=batch_prep,
                    step=global_step,
                    stage_override=args.stage_override,
                )
                aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2
                loss_pass1 = loss_flow + loss_rep

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            loss_pass1.backward()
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
                    "loss_chord": round(float(flow_res["loss_chord"].detach().item()), 5),
                    "loss_asym_bond": round(float(flow_res["loss_asym_bond"].detach().item()), 5),
                    "loss_asym_eos": round(float(flow_res["loss_asym_eos"].detach().item()), 5),
                    "loss_idemp": round(float(flow_res["loss_idemp"].detach().item()), 5),
                    "loss_shortcut": round(float(flow_res["loss_shortcut"].detach().item()), 5),
                    "loss_rollout_2step": round(float(flow_res["loss_rollout_2step"].detach().item()), 5),
                    "chord_cos": round(float(flow_res["chord_cosine_sim"].detach().item()), 4),
                    "loss_repa": round(float(aux_metrics.get("loss_repa", 0.0)), 5),
                    "loss_basin": round(float(aux_metrics.get("loss_basin", 0.0)), 5),
                    "thermo_1st": round(float(aux_metrics.get("thermo_1st_loss", 0.0)), 5),
                    "thermo_2nd": round(float(aux_metrics.get("thermo_2nd_loss", 0.0)), 5),
                    "force_work": round(float(aux_metrics.get("force_work_loss", 0.0)), 5),
                    "grad_norm": round(grad_norm, 4),
                    "step_ms": round(dt_ms, 1),
                    "peak_vram_gb": round(peak_gb, 2),
                }
                if not args.no_save:
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                print(
                    f"[V3.3 Macro Step {global_step:6d}/{max_steps} | S{stage}] "
                    f"loss={rec['loss_total']:.4f} (chord={rec['loss_chord']:.4f}, "
                    f"ro={rec['loss_rollout_2step']:.4f}, repa={rec['loss_repa']:.4f}, "
                    f"t1={rec['thermo_1st']:.4f}, fw={rec['force_work']:.4f}) | "
                    f"cos={rec['chord_cos']:.3f} | grad={rec['grad_norm']:.3f} | "
                    f"{rec['step_ms']:.1f}ms | VRAM={rec['peak_vram_gb']:.2f}GB",
                    flush=True,
                )

            if not args.no_save and is_root and (global_step % val_every == 0 or global_step == max_steps):
                val_stats = evaluate_validation(ema_model, val_loader, device=device, val_seed=val_seed)
                if val_stats:
                    val_stats["step"] = global_step
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(val_stats) + "\n")
                    print(
                        f"  >> [V3.3 Macro Val @ Step {global_step}] K1_RMSD={val_stats['val_1step_coord_rmsd_A']:.4f} A | "
                        f"K2_RMSD={val_stats['val_2step_coord_rmsd_A']:.4f} A | "
                        f"CompScore={val_stats['val_composite_score']:.4f}",
                        flush=True,
                    )
                    if val_stats["val_composite_score"] <= best_val_rmsd:
                        best_val_rmsd = val_stats["val_composite_score"]
                        save_checkpoint(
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
                        swa_stats = evaluate_validation(swa_model, val_loader, device=device, val_seed=val_seed)
                        swa_model.to("cpu")
                        if swa_stats and swa_stats["val_composite_score"] <= best_swa_rmsd:
                            best_swa_rmsd = swa_stats["val_composite_score"]
                            save_checkpoint(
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

            if not args.no_save and is_root and (
                global_step % save_every == 0 or global_step == max_steps or global_step in milestone_steps
            ):
                save_checkpoint(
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
                    epoch=epoch,
                )
                if global_step in milestone_steps:
                    save_checkpoint(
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
                        epoch=epoch,
                    )
        epoch += 1

    total_sec = time.perf_counter() - t_start
    if is_root:
        print(f"=== V3.3 Macro Run Complete ({global_step} steps in {total_sec:.1f}s) ===", flush=True)
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
