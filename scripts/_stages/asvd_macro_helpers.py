#!/usr/bin/env python3
"""Stage-1 Trainer for `P2-E: V3.8-HybridASVD-30M` (`< 31.22M = 0.5x` Teacher at Full `256ch` Width): `22.74M` `ASVD` Macro.

Key Mathematical & Systems Invariants (`#359-#363`):
  1. **Full `256x0e + 96x1o + 64x2e + 32x3o + 32x4e` (`cond_dim = 256`, `6L`) Geometric Fidelity**:
     - Keeps all `54` `e3nn.o3.Linear` (`8.75M`) + all `24` `radial_mlp.layers.{0,1}` (`1.57M`) **100% Lossless Shared Dense**
       and compresses ONLY the `42` pure-$0e$ 2D MLPs (`rad_last`, `ffn0`, `ffn1`, `ada_proj`: `29.71M -> 8.74M`) via
       `16`-batch `lmdb_train_combined` Cholesky Activation-Whitened SVD (`ASVD`, `0%` Val/WBM leakage, `0` dense `w_base`!).
  2. **Strict `wd = 0.0` on All `ASVDTrunk2D` `(u_trunk, v_trunk)` Factors (`#360, #361`)**:
     - Prevents nuclear-norm singular-value shrinkage (`||U||_F^2 + ||V||_F^2 = 2||W||_*`).
  3. **Dual `V3.6 Champion` KD + `100%` `0.0 A` Raw PBE/DFT Anchor + Exact Operator-Space SWA**:
     - `50%` Prophet-only `V3.6 (K=4)` Reflow + boolean-tensor-masked `(~is_dft_or_stat) & (~is_idemp_b)` `V3.6 Macro`
       velocity KD (`0.35 -> 0.10`) + native `256ch` `EquivariantREPA` (`0.15`, pre-warmed from `V3.6` `aux_criterion`!).
     - Operator-space SVD SWA (`u_trunk @ v_trunk -> SVD_R`), explicit `step_000000.pt` anchor save, and `swa_model` passed
       as 3rd arg in `swa_best.pt`.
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
import torch.nn.functional as F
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
from prophet_flow.models.v38_hybrid_asvd_cascade import (
    V38HybridASVDTrunkRankConfig,
    build_v38_hybrid_asvd_macro_model,
    collect_scalar_2d_input_covariances,
    extract_v38_macro_asvd_operators,
    load_v38_macro_state_dict,
    materialize_dense_sd_from_any_model,
    project_v38_macro_operators_,
    verify_v38_macro_checkpoint_dict,
)

t41 = importlib.import_module("macro_lora_helpers")
mod44 = importlib.import_module("duallora_eval_helpers")


def build_v38_macro_optimizer_and_scheduler(
    student: ProphetFlowModel,
    aux_criterion: nn.Module,
    cfg_optim: Dict[str, Any],
    total_steps: int,
    warmup_steps: int,
    cooldown_start_step: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, List[nn.Parameter], Dict[str, int]]:
    lr_asvd = float(cfg_optim.get("lr_asvd_factors", 3.5e-5))
    lr_dense_trunk = float(cfg_optim.get("lr_dense_trunk", 2.0e-5))
    lr_stem = float(cfg_optim.get("lr_stem_and_norms", 1.5e-5))
    lr_heads = float(cfg_optim.get("lr_heads_and_aux", 4.0e-5))
    wd = float(cfg_optim.get("weight_decay", 0.01))
    min_lr = float(cfg_optim.get("min_lr", 1.0e-6))
    cooldown_ratio = float(cfg_optim.get("cooldown_lr_ratio", 0.18))

    stem_prefixes = (
        "node_z_emb_fn1.",
        "node_z_emb_fn2.",
        "rbf_proj1.",
        "rbf_proj2.",
        "mc_proj.",
        "update_mlp.",
        "edge_radial_fn.",
    )
    no_decay_tokens = ("bias", "norm", "adaln", "ada_proj", "atom_energies", "scale", "shift", "sym_basis")

    asvd_no_decay: List[nn.Parameter] = []
    trunk_decay: List[nn.Parameter] = []
    trunk_no_decay: List[nn.Parameter] = []
    stem_decay: List[nn.Parameter] = []
    stem_no_decay: List[nn.Parameter] = []
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []

    for pname, p in student.named_parameters():
        if not p.requires_grad or ".tp." in pname or p.numel() == 0:
            continue
        if ".parametrizations." in pname:
            # Strict `wd = 0.0` on all `ASVDTrunk2D` `(u_trunk, v_trunk)` factors!
            asvd_no_decay.append(p)
            continue
        is_no_decay = (p.ndim <= 1) or any(tok in pname for tok in no_decay_tokens)
        if pname.startswith("layers.") and "ada_proj" not in pname:
            is_o3_1d = (p.ndim == 1) and (p.numel() >= 4096) and ("norm" not in pname) and ("mix_scalars" not in pname)
            if is_o3_1d:
                trunk_no_decay.append(p)
            elif p.ndim <= 1 or "mix_scalars" in pname or "norm" in pname:
                (stem_no_decay if is_no_decay else stem_decay).append(p)
            else:
                (trunk_no_decay if is_no_decay else trunk_decay).append(p)
        elif pname.startswith(stem_prefixes):
            (stem_no_decay if is_no_decay else stem_decay).append(p)
        else:
            (head_no_decay if is_no_decay else head_decay).append(p)

    for pname, p in aux_criterion.named_parameters():
        if not p.requires_grad or p.numel() == 0:
            continue
        is_no_decay = (p.ndim <= 1) or any(tok in pname for tok in no_decay_tokens)
        (head_no_decay if is_no_decay else head_decay).append(p)

    param_groups = [
        {"params": asvd_no_decay, "lr": lr_asvd, "weight_decay": 0.0, "name": "asvd_factors_no_decay"},
        {"params": trunk_decay, "lr": lr_dense_trunk, "weight_decay": wd, "name": "dense_trunk_decay"},
        {"params": trunk_no_decay, "lr": lr_dense_trunk, "weight_decay": 0.0, "name": "dense_trunk_no_decay"},
        {"params": stem_decay, "lr": lr_stem, "weight_decay": wd, "name": "stem_decay"},
        {"params": stem_no_decay, "lr": lr_stem, "weight_decay": 0.0, "name": "stem_no_decay"},
        {"params": head_decay, "lr": lr_heads, "weight_decay": wd, "name": "heads_decay"},
        {"params": head_no_decay, "lr": lr_heads, "weight_decay": 0.0, "name": "heads_no_decay"},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    min_factor = min_lr / max(lr_asvd, 1e-12)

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
        "asvd_factors_numel": sum(p.numel() for p in asvd_no_decay),
        "dense_trunk_numel": sum(p.numel() for p in trunk_decay + trunk_no_decay),
        "stem_numel": sum(p.numel() for p in stem_decay + stem_no_decay),
        "heads_and_aux_numel": sum(p.numel() for p in head_decay + head_no_decay),
        "total_trainable_numel": sum(p.numel() for p in all_params),
    }
    return optimizer, scheduler, all_params, counts


@torch.no_grad()
def update_v38_macro_ema(ema_model: nn.Module, student_model: nn.Module, decay: float) -> None:
    d = float(decay)
    one_minus = 1.0 - d
    for (k_e, p_e), (k_s, p_s) in zip(ema_model.named_parameters(), student_model.named_parameters()):
        if ".tp." in k_e or p_e.numel() == 0:
            continue
        assert k_e == k_s
        p_e.data.mul_(d).add_(p_s.data, alpha=one_minus)


def _export_v38_macro_sd_cpu(model: ProphetFlowModel, max_params: int = 24_500_000) -> Dict[str, torch.Tensor]:
    sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".tp." not in k and not k.endswith("species_cov_radii")
    }
    verify_v38_macro_checkpoint_dict(sd, max_macro_params=max_params)
    return sd


def save_v38_macro_checkpoint(
    path: Path,
    student: ProphetFlowModel,
    ema_model: ProphetFlowModel,
    aux_criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_rmsd: float,
    full_cfg: Dict[str, Any],
    trunk_rank_cfg: V38HybridASVDTrunkRankConfig,
    param_summary: Dict[str, Any],
    swa_model: Optional[ProphetFlowModel] = None,
    swa_n_models: int = 0,
    best_swa_rmsd: float = float("inf"),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m_cfg = full_cfg["model"]
    max_mac = int(m_cfg.get("max_macro_params", 24_500_000))

    stu_sd = _export_v38_macro_sd_cpu(student, max_params=max_mac)
    ema_sd = _export_v38_macro_sd_cpu(ema_model, max_params=max_mac)
    swa_sd = _export_v38_macro_sd_cpu(swa_model, max_params=max_mac) if (swa_model is not None and swa_n_models > 0) else None

    aux_sd = {
        k: v.detach().cpu().clone()
        for k, v in aux_criterion.state_dict().items()
        if ".tp." not in k and not k.startswith("_teacher_box.")
    }
    model_cfg = {
        "architecture": "V38HybridASVDMacroFlowModel",
        "is_v38_hybrid_asvd_macro": True,
        "hidden_irreps": str(m_cfg.get("hidden_irreps", "256x0e + 96x1o + 64x2e + 32x3o + 32x4e")),
        "scalar_dim": int(m_cfg.get("scalar_dim", 256)),
        "cond_dim": int(m_cfg.get("cond_dim", 256)),
        "n_layers": int(m_cfg.get("n_layers", 6)),
        "enable_edge_spring": bool(m_cfg.get("enable_edge_spring", True)),
        "edge_spring_cutoff": float(m_cfg.get("edge_spring_cutoff", 4.5)),
        "edge_spring_hidden_dim": int(m_cfg.get("edge_spring_hidden_dim", 128)),
        "enable_wyckoff_seed": bool(m_cfg.get("enable_wyckoff_seed", False)),
        "fp32_sh_and_step": bool(m_cfg.get("fp32_sh_and_step", False)),
        "trunk_rank_config": trunk_rank_cfg.to_dict(),
        **param_summary,
    }
    payload = {
        "step": int(step),
        "best_val_rmsd": float(best_val_rmsd),
        "best_swa_rmsd": float(best_swa_rmsd),
        "swa_n_models": int(swa_n_models),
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
    tmp_p = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_p)
    tmp_p.replace(path)


def compute_v36_macro_velocity_kd_loss(
    student_out: Dict[str, torch.Tensor],
    batch_prep: Dict[str, Any],
    v36_macro_teacher: ProphetFlowModel,
    huber_delta: float = 0.015,
    strain_scale: float = 10.0,
) -> torch.Tensor:
    """Distills `(w_cart, w_strain)` from frozen `V3.6 Macro Champion` strictly on `(~is_dft_or_stat) & (~is_idemp_b)`."""
    B = int(batch_prep["cell_t"].shape[0])
    device = batch_prep["cell_t"].device
    is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
    for key in ("is_dft_spliced", "is_static_inverse"):
        val = batch_prep.get(key)
        if isinstance(val, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | val.to(device=device, dtype=torch.bool)
    is_idemp_b = torch.zeros((B,), dtype=torch.bool, device=device)
    val_id = batch_prep.get("is_idemp_sample")
    if isinstance(val_id, torch.Tensor):
        is_idemp_b = val_id.to(device=device, dtype=torch.bool)

    kd_graph_mask = (~is_dft_or_stat) & (~is_idemp_b)
    if not bool(kd_graph_mask.any().item()):
        return student_out["w_cart"].sum() * 0.0

    with torch.no_grad(), parametrize.cached():
        t_out = v36_macro_teacher(
            species=batch_prep["species"],
            frac_coords=batch_prep["frac_t"],
            cell=batch_prep["cell_t"],
            batch=batch_prep["batch"],
            lam=batch_prep["lam"],
            return_hidden=False,
        )
        t_w_cart = t_out["w_cart"].detach().to(torch.float32)
        t_w_strain = t_out["w_strain"].detach().to(torch.float32)

    kd_node_mask = kd_graph_mask.index_select(0, batch_prep["batch"])
    loss_cart = F.smooth_l1_loss(
        student_out["w_cart"].to(torch.float32)[kd_node_mask],
        t_w_cart[kd_node_mask],
        beta=float(huber_delta),
        reduction="mean",
    )
    loss_strain = float(strain_scale) * F.mse_loss(
        student_out["w_strain"].to(torch.float32)[kd_graph_mask],
        t_w_strain[kd_graph_mask],
        reduction="mean",
    )
    return loss_cart + loss_strain


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage-1 V3.8 Hybrid-ASVD Macro (22.74M) Trainer")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output-dir", type=str, default=None)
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
    rank, world_size, local_rank, device = t41.setup_distributed(args.device)
    is_root = rank == 0

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 3801))
    t41.set_all_seeds(seed + rank)

    p_cfg = cfg["paths"]
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    c_cfg = cfg["curriculum"]
    l_cfg = cfg["losses"]
    o_cfg = cfg["optim"]

    out_dir = Path(args.output_dir or p_cfg["output_dir"])
    if is_root and not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as wf:
            yaml.safe_dump(cfg, wf, sort_keys=False)

    prophet_ckpt = str(p_cfg["prophet_checkpoint"])
    v27_base_ckpt = str(p_cfg["v27_base_trunk_checkpoint"])
    v36_macro_ckpt = str(p_cfg["v36_macro_lora_checkpoint"])
    v36_micro_ckpt = str(p_cfg["v36_micro_lora_checkpoint"])
    effective_use_kernel = bool(m_cfg.get("use_kernel", True) and device.type == "cuda")

    hidden_irreps = str(m_cfg.get("hidden_irreps", "256x0e + 96x1o + 64x2e + 32x3o + 32x4e"))
    scalar_dim = int(m_cfg.get("scalar_dim", 256))
    cond_dim = int(m_cfg.get("cond_dim", 256))
    n_layers = int(m_cfg.get("n_layers", 6))
    trunk_rank_cfg = V38HybridASVDTrunkRankConfig.from_dict(m_cfg.get("trunk_rank_config"))
    max_macro_params = int(m_cfg.get("max_macro_params", 24_500_000))

    mixed_curriculum = MixedRegimeCurriculum.from_config(
        d_cfg.get("mixed_curriculum", None),
        stage1_steps=int(c_cfg["stage1_steps"]),
        stage2_steps=int(c_cfg["stage2_steps"]),
        stage3_steps=int(c_cfg["stage3_steps"]),
    )
    train_lmdbs = p_cfg.get("train_lmdb_dirs") or d_cfg.get("train_lmdb_dirs") or p_cfg["train_lmdb_dir"]
    train_dataset = build_v26_trajectory_dataset(
        db_dirs=train_lmdbs,
        one_step_prob=float(d_cfg.get("one_step_prob", 0.72)),
        ridge_prob=float(d_cfg.get("ridge_prob", 0.06)),
        fixed_point_prob=float(d_cfg.get("fixed_point_prob_dataset", 0.0)),
        heavy_tail_shear_prob=float(d_cfg.get("heavy_tail_shear_prob", 0.45)),
        sublattice_shock_prob=float(d_cfg.get("sublattice_shock_prob", 0.62)),
        multi_sublattice_prob=float(d_cfg.get("multi_sublattice_prob", 0.58)),
        static_alpha_core=float(d_cfg.get("static_alpha_core", 0.66)),
        seed=seed + rank * 101,
    )
    bs_per_gpu = max(4, min(int(d_cfg.get("batch_size_per_gpu", 40)), max(4, len(train_dataset) // max(1, world_size))))
    train_sampler = CompositionClusteredBatchSampler(
        dataset=train_dataset,
        batch_size=bs_per_gpu,
        basins_per_comp=int(d_cfg.get("basins_per_comp", 2)),
        views_per_basin=int(d_cfg.get("views_per_basin", 2)),
        polymorph_oversample_prob=float(d_cfg.get("polymorph_oversample_prob", 0.55)),
        ridge_injection_prob=float(d_cfg.get("ridge_injection_prob", 0.10)),
        mixed_curriculum=mixed_curriculum,
        num_replicas=world_size,
        rank=rank,
        seed=seed,
        drop_last=len(train_dataset) >= bs_per_gpu * world_size,
    )
    train_dataset.close()
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=int(d_cfg.get("num_workers", 0)),
        collate_fn=collate_prophet_flow,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    val_loader = None
    val_seed = seed + 999
    val_dir = Path(p_cfg.get("val_lmdb_dir", ""))
    if is_root and not args.no_val and val_dir.is_dir() and (val_dir / "trajectories.lmdb").exists():
        val_ds = TrajectoryLMDBDataset(
            db_dir=val_dir,
            one_step_prob=1.0,
            ridge_prob=0.0,
            fixed_point_prob=0.0,
            seed=val_seed,
        )
        val_ds.close()
        val_loader = DataLoader(
            val_ds,
            batch_size=min(bs_per_gpu, max(1, len(val_ds))),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_prophet_flow,
        )

    v36_relaxer = mod44.V36DualLoRACascadeRelaxer.from_checkpoints(
        macro_ckpt_path=v36_macro_ckpt,
        micro_ckpt_path=v36_micro_ckpt,
        prophet_base_ckpt=prophet_ckpt,
        macro_steps=2,
        micro_steps=2,
        device=device,
        base_trunk_ckpt_path=v27_base_ckpt,
    )
    v36_relaxer.macro_model.eval()
    v36_relaxer.macro_model.requires_grad_(False)
    v36_relaxer.micro_model.eval()
    v36_relaxer.micro_model.requires_grad_(False)

    v36_dense_sd: Optional[Dict[str, torch.Tensor]] = None
    xtx_covs: Optional[Dict[str, torch.Tensor]] = None
    if args.resume is None and is_root:
        n_calib = int(m_cfg.get("calib_num_batches", 16))
        calib_batches: List[Dict[str, Any]] = []
        train_sampler.set_epoch(0)
        train_sampler.set_progress(0, 6000)
        for idx_cb, cb in enumerate(train_loader):
            if idx_cb >= n_calib:
                break
            calib_batches.append(t41.move_batch_to_device(cb, device))
        xtx_covs = collect_scalar_2d_input_covariances(
            model=v36_relaxer.macro_model,
            calib_batches=calib_batches,
            trunk_cfg=trunk_rank_cfg,
            lam_values=(0.5, 1.0),
            is_micro=False,
        )
        v36_dense_sd = materialize_dense_sd_from_any_model(v36_relaxer.macro_model)
        del calib_batches
        if device.type == "cuda":
            torch.cuda.empty_cache()

    student, param_summary = build_v38_hybrid_asvd_macro_model(
        prophet_ckpt_path=prophet_ckpt,
        trunk_rank_cfg=trunk_rank_cfg,
        v36_macro_dense_sd=v36_dense_sd,
        xtx_covs=xtx_covs,
        n_layers=n_layers,
        cond_dim=cond_dim,
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(m_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(m_cfg.get("fp32_sh_and_step", False)),
        use_kernel=effective_use_kernel,
        device=device,
        max_macro_params=max_macro_params,
    )
    del v36_dense_sd, xtx_covs
    student.train()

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
        student_irreps=hidden_irreps,
        scalar_dim=scalar_dim,
        contrastive_layer=int(c_cfg.get("contrastive_layer", 3)),
        repa_early_pair=tuple(c_cfg.get("repa_early_pair", [2, 4])),
        repa_late_pair=tuple(c_cfg.get("repa_late_pair", [4, 8])),
        thermo_subbatch_fraction=float(c_cfg.get("thermo_subbatch_fraction", 0.60)),
        thermo_2step_prob=float(c_cfg.get("thermo_2step_prob", 0.70)),
        unroll_2step_thermo_prob=float(l_cfg.get("unroll_2step_thermo_prob", 0.25)),
        w_repa=float(l_cfg.get("w_repa", 0.15)),
        w_basin=float(l_cfg.get("w_basin", 0.04)),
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

    # Pre-warm `256ch` `aux_criterion` projectors from `V3.6 Macro Champion` if present!
    if args.resume is None and is_root and Path(v36_macro_ckpt).is_file():
        v36_mac_payload = torch.load(v36_macro_ckpt, map_location="cpu", weights_only=False)
        if isinstance(v36_mac_payload, dict) and "aux_criterion_state_dict" in v36_mac_payload:
            aux_w = {
                k: v for k, v in v36_mac_payload["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
            aux_criterion.load_state_dict(aux_w, strict=False)
        del v36_mac_payload

    t41.broadcast_compact_model_from_rank0(student)
    if dist.is_available() and dist.is_initialized():
        for p in aux_criterion.parameters():
            if p.numel() > 0:
                dist.broadcast(p.data, src=0)
        for b in aux_criterion.buffers():
            if b.numel() > 0:
                dist.broadcast(b.data, src=0)

    init_sd_cpu = _export_v38_macro_sd_cpu(student, max_params=max_macro_params)
    ema_model, _ = build_v38_hybrid_asvd_macro_model(
        prophet_ckpt_path=prophet_ckpt,
        trunk_rank_cfg=trunk_rank_cfg,
        v38_macro_init_sd=init_sd_cpu,
        n_layers=n_layers,
        cond_dim=cond_dim,
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(m_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(m_cfg.get("fp32_sh_and_step", False)),
        use_kernel=effective_use_kernel,
        device=device,
        max_macro_params=max_macro_params,
    )
    ema_model.eval()
    ema_model.requires_grad_(False)
    ema_decay = float(m_cfg.get("ema_decay", 0.9988))

    swa_model, _ = build_v38_hybrid_asvd_macro_model(
        prophet_ckpt_path=prophet_ckpt,
        trunk_rank_cfg=trunk_rank_cfg,
        v38_macro_init_sd=init_sd_cpu,
        n_layers=n_layers,
        cond_dim=cond_dim,
        enable_edge_spring=bool(m_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(m_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(m_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(m_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(m_cfg.get("fp32_sh_and_step", False)),
        use_kernel=effective_use_kernel,
        device=device,
        max_macro_params=max_macro_params,
    )
    swa_model.eval()
    swa_model.requires_grad_(False)
    del init_sd_cpu

    swa_n_models = 0
    best_swa_rmsd = float("inf")
    swa_ops_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_dense_sum_cpu: Dict[str, torch.Tensor] = {}

    total_planned_steps = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"]) + int(c_cfg["stage3_steps"])
    cooldown_start_step = int(c_cfg["stage1_steps"]) + int(c_cfg["stage2_steps"])
    max_steps = int(args.max_steps) if args.max_steps is not None else total_planned_steps

    optimizer, scheduler, all_trainable_params, group_counts = build_v38_macro_optimizer_and_scheduler(
        student=student,
        aux_criterion=aux_criterion,
        cfg_optim=o_cfg,
        total_steps=total_planned_steps,
        warmup_steps=int(c_cfg.get("warmup_steps", 300)),
        cooldown_start_step=cooldown_start_step,
    )

    reflow_fraction = float(l_cfg.get("reflow_fraction", 0.50))
    w_vel_kd_start = float(l_cfg.get("w_vel_kd_start", 0.35))
    w_vel_kd_end = float(l_cfg.get("w_vel_kd_end", 0.10))
    vel_kd_huber = float(l_cfg.get("vel_kd_huber_delta", 0.015))
    vel_kd_strain_scale = float(l_cfg.get("vel_kd_strain_scale", 10.0))

    if is_root:
        print(
            f"[V3.8-HybridASVD-Macro Init] MacroParams={param_summary['macro_total_params']/1e6:.2f}M "
            f"(DenseO3+RadMid={param_summary['shared_dense_o3_radmid_params']/1e6:.2f}M + ASVD={param_summary['shared_asvd_2d_params']/1e6:.2f}M [wd=0.0!]) | "
            f"V36ReflowFrac={reflow_fraction:.2f} | VelKD={w_vel_kd_start:.2f}->{w_vel_kd_end:.2f} | OptGroups={group_counts}",
            flush=True,
        )

    start_step = 0
    start_epoch = 0
    best_val_rmsd = float("inf")

    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_v38_macro_state_dict(student, ckpt["model_state_dict"], max_macro_params=max_macro_params)
        if "ema_state_dict" in ckpt:
            load_v38_macro_state_dict(ema_model, ckpt["ema_state_dict"], max_macro_params=max_macro_params)
        if "swa_state_dict" in ckpt:
            load_v38_macro_state_dict(swa_model, ckpt["swa_state_dict"], max_macro_params=max_macro_params)
        swa_n_models = int(ckpt.get("swa_n_models", 0))
        best_swa_rmsd = float(ckpt.get("best_swa_rmsd", float("inf")))
        if is_root and swa_n_models > 0:
            cur_ops = extract_v38_macro_asvd_operators(swa_model)
            swa_ops_sum_cpu = {k: (v.float() * float(swa_n_models)) for k, v in cur_ops.items()}
            for k, v in swa_model.state_dict().items():
                if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
                    continue
                if torch.is_floating_point(v) and v.numel() > 0:
                    swa_dense_sum_cpu[k] = v.detach().cpu().float() * float(swa_n_models)
                else:
                    swa_dense_sum_cpu[k] = v.detach().cpu().clone()
        if "aux_criterion_state_dict" in ckpt:
            aux_sd = {
                k: v for k, v in ckpt["aux_criterion_state_dict"].items()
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
            print(f"[V3.8-HybridASVD-Macro Resume] Resumed from step={start_step}, best_val={best_val_rmsd:.5f}", flush=True)

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and start_step == 0:
        if not args.no_save:
            save_v38_macro_checkpoint(
                out_dir / "step_000000.pt", student, ema_model, aux_criterion, optimizer, scheduler,
                0, best_val_rmsd, cfg, trunk_rank_cfg=trunk_rank_cfg, param_summary=param_summary,
                swa_model=swa_model, swa_n_models=0, best_swa_rmsd=best_swa_rmsd,
            )
        if val_loader is not None:
            val_init = t41.evaluate_macro_k2_validation(ema_model, val_loader, device=device, val_seed=val_seed)
            if val_init:
                init_comp = float(val_init["val_composite_score"])
                if not args.no_save:
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps({"step": 0, **val_init}) + "\n")
                print(
                    f"  >> [V3.8-HybridASVD-Macro Init Val @ Step 0] K1_RMSD={val_init['val_1step_coord_rmsd_A']:.4f} A | "
                    f"K2_RMSD={val_init['val_2step_coord_rmsd_A']:.4f} A | CompScore={init_comp:.4f} (step_000000.pt saved; best.pt tracks step>=1)",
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

        prog_kd = min(1.0, max(0.0, float(global_step) / float(max(1, total_planned_steps))))
        w_vel_kd = w_vel_kd_end + (w_vel_kd_start - w_vel_kd_end) * (0.5 * (1.0 + math.cos(math.pi * prog_kd)))

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
            if use_bf16
            else torch.amp.autocast("cpu", enabled=False)
        )

        total_loss_val = 0.0
        last_chord_val = 0.0
        last_ro_val = 0.0
        last_kd_val = 0.0
        last_cos_val = 0.0
        aux_metrics: Dict[str, Any] = {}
        inv_accum = 1.0 / float(grad_accum_steps)

        for _accum_idx in range(grad_accum_steps):
            train_sampler.set_progress(global_step, total_planned_steps)
            raw_batch = next(batch_iter)
            batch_gpu = t41.move_batch_to_device(raw_batch, device)

            batch_prep = flow_loss_fn.prepare_flow_batch(batch_gpu, apply_tube_noise=True, inject_idemp=False)
            batch_prep = t41.inject_prophet_only_idemp_and_v32_reflow(
                batch_prep,
                reflow_relaxer=v36_relaxer,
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

                loss_vel_kd = compute_v36_macro_velocity_kd_loss(
                    student_out=model_out,
                    batch_prep=batch_prep,
                    v36_macro_teacher=v36_relaxer.macro_model,
                    huber_delta=vel_kd_huber,
                    strain_scale=vel_kd_strain_scale,
                )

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

                loss_pass1 = loss_flow + (w_vel_kd * loss_vel_kd) + loss_rep

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            (loss_pass1 * inv_accum).backward()
            last_chord_val += float(flow_res["loss_chord"].item()) * inv_accum
            last_ro_val += float(flow_res["loss_rollout_2step"].item()) * inv_accum
            last_kd_val += float(loss_vel_kd.detach().item()) * inv_accum
            last_cos_val += float(flow_res["chord_cosine_sim"].item()) * inv_accum
            del model_out, flow_res

            loss_thermo_val = 0.0
            if cur_weights.thermo_1st > 0.0 or cur_weights.thermo_2nd > 0.0 or getattr(cur_weights, "force_zero_1st", 0.0) > 0.0:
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

        t41.sync_gradients_all_ranks(all_trainable_params, world_size=world_size)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, grad_clip).item())
        optimizer.step()
        scheduler.step()
        update_v38_macro_ema(ema_model, student, decay=ema_decay)

        dt_ms = (time.perf_counter() - t_step0) * 1000.0
        global_step += 1

        # Exact operator-space SWA (`u_trunk @ v_trunk -> SVD_R`, zero bilinear cross-terms!)
        if is_root and stage == 3 and (global_step % 100 == 0 or global_step == max_steps):
            swa_n_models += 1
            cur_ops = extract_v38_macro_asvd_operators(ema_model)
            for k, op in cur_ops.items():
                swa_ops_sum_cpu[k] = op.clone() if k not in swa_ops_sum_cpu else (swa_ops_sum_cpu[k] + op)
            for k, v in ema_model.state_dict().items():
                if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
                    continue
                if torch.is_floating_point(v) and v.numel() > 0:
                    vc = v.detach().cpu().float()
                    swa_dense_sum_cpu[k] = vc.clone() if k not in swa_dense_sum_cpu else (swa_dense_sum_cpu[k] + vc)
                else:
                    swa_dense_sum_cpu[k] = v.detach().cpu().clone()
            avg_ops = {k: (v / float(swa_n_models)) for k, v in swa_ops_sum_cpu.items()}
            avg_dense = {
                k: ((v / float(swa_n_models)) if (torch.is_floating_point(v) and v.numel() > 0) else v)
                for k, v in swa_dense_sum_cpu.items()
            }
            project_v38_macro_operators_(swa_model, asvd_ops_fp32=avg_ops, dense_sd=avg_dense)

        if is_root and (global_step == 1 or global_step % log_every == 0 or global_step == max_steps):
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            rec = {
                "step": global_step,
                "stage": stage,
                "lr_asvd": round(float(optimizer.param_groups[0]["lr"]), 8),
                "loss_total": round(total_loss_val, 5),
                "loss_chord": round(last_chord_val, 5),
                "loss_rollout": round(last_ro_val, 5),
                "loss_vel_kd": round(last_kd_val, 5),
                "loss_repa": round(float(aux_metrics.get("loss_repa", aux_metrics.get("repa_loss", 0.0))), 5),
                "force_zero_1st": round(float(aux_metrics.get("force_work_loss", aux_metrics.get("force_zero_1st_loss", 0.0))), 5),
                "mean_cos_disp": round(last_cos_val, 4),
                "grad_norm": round(grad_norm, 4),
                "step_ms": round(dt_ms, 1),
                "vram_gb": round(peak_gb, 2),
            }
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
            print(
                f"[V3.8-ASVD-Macro Step {global_step:6d}/{max_steps} | S{stage}] "
                f"loss={rec['loss_total']:.4f} (chord={rec['loss_chord']:.4f}, ro={rec['loss_rollout']:.4f}, "
                f"kd={rec['loss_vel_kd']:.4f}, repa={rec['loss_repa']:.4f}, fw={rec['force_zero_1st']:.4f}) | "
                f"cos={rec['mean_cos_disp']:.3f} | grad={rec['grad_norm']:.3f} | {dt_ms:.1f}ms | VRAM={peak_gb:.2f}GB",
                flush=True,
            )

        if is_root and val_loader is not None and (global_step % val_every == 0 or global_step == max_steps):
            val_stats = t41.evaluate_macro_k2_validation(ema_model, val_loader, device=device, val_seed=val_seed)
            if val_stats:
                cur_comp = float(val_stats["val_composite_score"])
                print(
                    f"  >> [V3.8-ASVD-Macro Val @ Step {global_step}] K1_RMSD={val_stats['val_1step_coord_rmsd_A']:.4f} A | "
                    f"K2_RMSD={val_stats['val_2step_coord_rmsd_A']:.4f} A | CompScore={cur_comp:.4f}",
                    flush=True,
                )
                if cur_comp < best_val_rmsd:
                    best_val_rmsd = cur_comp
                    if not args.no_save:
                        save_v38_macro_checkpoint(
                            out_dir / "best.pt", student, ema_model, aux_criterion, optimizer, scheduler,
                            global_step, best_val_rmsd, cfg, trunk_rank_cfg=trunk_rank_cfg, param_summary=param_summary,
                            swa_model=swa_model, swa_n_models=swa_n_models, best_swa_rmsd=best_swa_rmsd,
                        )
            if swa_n_models > 0:
                swa_stats = t41.evaluate_macro_k2_validation(swa_model, val_loader, device=device, val_seed=val_seed)
                if swa_stats:
                    swa_comp = float(swa_stats["val_composite_score"])
                    if swa_comp < best_swa_rmsd:
                        best_swa_rmsd = swa_comp
                        if not args.no_save:
                            save_v38_macro_checkpoint(
                                out_dir / "swa_best.pt", student, swa_model, aux_criterion, optimizer, scheduler,
                                global_step, best_val_rmsd, cfg, trunk_rank_cfg=trunk_rank_cfg, param_summary=param_summary,
                                swa_model=swa_model, swa_n_models=swa_n_models, best_swa_rmsd=best_swa_rmsd,
                            )
            if not args.no_save and val_stats:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, **val_stats, "swa_n_models": swa_n_models}) + "\n")

        if is_root and not args.no_save and (
            global_step % save_every == 0 or global_step in milestone_steps or global_step == max_steps
        ):
            save_v38_macro_checkpoint(
                out_dir / "latest.pt", student, ema_model, aux_criterion, optimizer, scheduler,
                global_step, best_val_rmsd, cfg, trunk_rank_cfg=trunk_rank_cfg, param_summary=param_summary,
                swa_model=swa_model, swa_n_models=swa_n_models, best_swa_rmsd=best_swa_rmsd,
            )
            if global_step in milestone_steps:
                save_v38_macro_checkpoint(
                    out_dir / f"step_{global_step:06d}.pt", student, ema_model, aux_criterion, optimizer, scheduler,
                    global_step, best_val_rmsd, cfg, trunk_rank_cfg=trunk_rank_cfg, param_summary=param_summary,
                    swa_model=swa_model, swa_n_models=swa_n_models, best_swa_rmsd=best_swa_rmsd,
                )

    if is_root:
        print(f"=== V3.8-ASVD-Macro Run Complete ({global_step - start_step} steps in {time.perf_counter() - t_start:.1f}s) ===", flush=True)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
