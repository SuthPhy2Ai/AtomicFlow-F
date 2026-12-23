#!/usr/bin/env python3
"""Multi-GPU Trainer for `AtomicFlow V5.0` (`V5.0-TriLoRA-ASVD-PES`, `< 62,296,064` Params, `100%` Zero-Teacher Inference).

Enforced Guarantees:
  - Full `V40StiffnessEllipsoidMicroLoss` (`0.020 A` DFT deadzones preserved) + `V40MicroRefinerAuxCriterion` terminal thermo;
  - Self-contained `build_v50_dataloaders` + locked validation sub-dataset RNG (`val_seed + 1009 * idx`);
  - `_MacroStepProxy` & `_MicroBridgeStudentProxy` (`nn.Module` wrappers preserving Step-2 `secant_state`, Powell-BFGS & `warp_coeff`);
  - Zero Double-Macro rollout (`rollout_micro_only_batch` on `G_u0`), live `MacroPESFeedbackBridge` geodesic chord supervision,
    orthogonal True-DFT `dft_residual_mlp` updates (`enable_dft_corrector=False` on Teacher domains, `detach_base_for_dft=True`
    on `MPtrj` True-DFT frames), conservative `-dE/du` inside `D4` `paired_finite_difference_hessian_loss`, and immediate
    per-domain gradient accumulation (`1` graph in VRAM at a time -> `~16 GB` peak VRAM!).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch.utils.data import DataLoader
import yaml

ROOT = Path(os.environ.get("PROPHET_FLOW_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "scripts" / "_stages") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "_stages"))

t21 = importlib.import_module("micro_refiner_helpers")
t57 = importlib.import_module("riemannian_micro_helpers")

from prophet_flow.data.clustered_sampler import CompositionClusteredBatchSampler, MixedRegimeCurriculum
from prophet_flow.data.trajectory_lmdb import TrajectoryLMDBDataset, collate_prophet_flow
from prophet_flow.data.v26_heavy_tail_dataset import build_v26_trajectory_dataset
from prophet_flow.eval.zero_teacher_firewall import V50_EXACT_TEACHER_PARAM_CEILING
from prophet_flow.losses.hard_regime_flow_loss import weighted_dual_slope_coord_loss
from prophet_flow.losses.v40_stiffness_ellipsoid_loss import (
    V40MicroRefinerAuxCriterion,
    V40StiffnessEllipsoidMicroLoss,
)
from prophet_flow.losses.v50_multitask_pes_flow_loss import (
    anchored_symmetric_pcgrad_step,
    assign_flattened_grads_,
    build_paired_phonon_and_voigt_twins,
    cauchy_born_trapezoidal_work_loss,
    evaluate_pes_multitask_frame_loss,
    flatten_param_grads,
    paired_finite_difference_hessian_loss,
    sync_flat_grad_matrix_ddp,
    verify_safe_offline_pes_label_mask,
)
from prophet_flow.manifold.crystal_quotient import compute_cartesian_chord, project_zero_com
from prophet_flow.manifold.log_metric_strain import right_log_metric_strain, symmetrize_3x3
from prophet_flow.models.v36_duallora_cascade import (
    extract_operator_deltas_generic,
    rebind_blocklora_base_dict,
)
from prophet_flow.models.autonomous_pes_cascade import (
    V50AutonomousCascadeModule,
    V50PESLoRARankConfig,
    build_autonomous_pes_cascade_from_v40_anchor,
    export_v50_compact_pes_sd_cpu,
    load_v50_compact_pes_sd,
)

_SHARED_BASE_SUFFIXES = (".w_base", ".u_base", ".v_base")


class _MacroStepProxy(nn.Module):
    """Forwards `prepare_micro_batch` Macro calls through `cascade.step_macro` (`0` Teacher calls)."""

    def __init__(self, cascade: V50AutonomousCascadeModule) -> None:
        super().__init__()
        self.cascade = cascade

    def forward(self, species, frac_coords, cell, batch, lam=1.0, return_hidden=False):
        return self.cascade.step_macro(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            enable_dft_corrector=False,
        )


class _MicroBridgeStudentProxy(nn.Module):
    """`nn.Module` wrapper forwarding `V4.0` attributes so Step-2 `secant_state`, Powell-BFGS & `warp_coeff` stay active!"""

    def __init__(self, cascade: V50AutonomousCascadeModule) -> None:
        super().__init__()
        self.cascade = cascade
        self.enable_secant_memory = bool(cascade.micro_model.enable_secant_memory)
        self.enable_powell_bfgs = bool(cascade.micro_model.enable_powell_bfgs)
        self.species_cov_radii = cascade.micro_model.species_cov_radii

    def current_warp_coeff(self) -> float:
        return float(self.cascade.micro_model.current_warp_coeff())

    def is_secant_param_key(self, key: str) -> bool:
        return bool(self.cascade.micro_model.is_secant_param_key(key))

    def forward(self, species, frac_coords, cell, batch, lam, return_hidden=False, secant_state=None):
        return self.cascade.step_micro(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            secant_state=secant_state,
            return_hidden=return_hidden,
            enable_dft_corrector=False,
        )


def build_v50_dataloaders(
    cfg: Dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int = 5001,
    val_seed: int = 5000,
    val_only: bool = False,
    no_val: bool = False,
) -> Tuple[Optional[DataLoader], Any, Optional[DataLoader]]:
    d_cfg = cfg["data"]
    o_cfg = cfg["optim"]
    c_cfg = cfg.get("curriculum") or {}
    max_s = int(o_cfg.get("max_steps", 8000))
    cd_s = int(o_cfg.get("cooldown_start_step", int(0.65 * max_s)))
    s1 = int(c_cfg.get("stage1_steps", 0))
    s2 = int(c_cfg.get("stage2_steps", cd_s))
    s3 = int(c_cfg.get("stage3_steps", max(1, max_s - cd_s)))

    batch_size = int(d_cfg.get("batch_size_per_gpu", 40))
    train_loader: Optional[DataLoader] = None
    train_sampler: Any = None

    if not val_only:
        mixed_curric = MixedRegimeCurriculum.from_config(
            d_cfg.get("mixed_curriculum", None),
            stage1_steps=s1,
            stage2_steps=s2,
            stage3_steps=s3,
        )
        train_lmdb_spec = (
            cfg["paths"].get("train_lmdb_dirs")
            or d_cfg.get("train_lmdb_dirs")
            or cfg["paths"]["train_lmdb_dir"]
        )
        # Auto-include P3 +40k multi-transmute LMDB when available on disk!
        p3_lmdb = ROOT / "data_store" / "v40_p3_multi_transmute_extra40k" / "lmdb_train_multi_transmute"
        if isinstance(train_lmdb_spec, list) and (p3_lmdb / "trajectories.lmdb").is_file():
            if str(p3_lmdb) not in [str(x) for x in train_lmdb_spec]:
                train_lmdb_spec = list(train_lmdb_spec) + [str(p3_lmdb)]

        train_ds = build_v26_trajectory_dataset(
            db_dirs=train_lmdb_spec,
            fixed_point_prob=float(d_cfg.get("fixed_point_prob_dataset", 0.0)),
            one_step_prob=float(d_cfg.get("one_step_prob", 1.0)),
            ridge_prob=float(d_cfg.get("ridge_prob", 0.04)),
            heavy_tail_shear_prob=float(d_cfg.get("heavy_tail_shear_prob", 0.42)),
            sublattice_shock_prob=float(d_cfg.get("sublattice_shock_prob", 0.60)),
            multi_sublattice_prob=float(d_cfg.get("multi_sublattice_prob", 0.55)),
            static_alpha_core=float(d_cfg.get("static_alpha_core", 0.66)),
            seed=int(seed) + rank,
        )
        eff_bs = min(batch_size, max(2, len(train_ds)))
        train_sampler = CompositionClusteredBatchSampler(
            dataset=train_ds,
            batch_size=eff_bs,
            basins_per_comp=int(d_cfg.get("basins_per_comp", 2)),
            views_per_basin=int(d_cfg.get("views_per_basin", 2)),
            polymorph_oversample_prob=float(d_cfg.get("polymorph_oversample_prob", 0.50)),
            ridge_injection_prob=float(d_cfg.get("ridge_injection_prob", 0.08)),
            num_replicas=world_size,
            rank=rank,
            drop_last=len(train_ds) >= eff_bs * world_size,
            seed=int(seed),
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
    if (rank == 0) and (not no_val) and val_dir.is_dir() and (val_dir / "trajectories.lmdb").exists():
        val_ds = TrajectoryLMDBDataset(
            db_dir=val_dir,
            fixed_point_prob=0.0,
            one_step_prob=1.0,
            ridge_prob=0.0,
            seed=int(val_seed),
        )
        val_ds.close()
        val_loader = DataLoader(
            val_ds,
            batch_size=min(batch_size, max(1, len(val_ds))),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_prophet_flow,
        )

    return train_loader, train_sampler, val_loader


def build_v50_flow_loss(
    l_cfg: Dict[str, Any],
    enable_warped_pullback: bool,
    default_ellipsoid_stiffness: bool = False,
) -> V40StiffnessEllipsoidMicroLoss:
    """Instantiates `V40StiffnessEllipsoidMicroLoss` with full `0.020 A` DFT deadzones & ellipsoid config."""
    return V40StiffnessEllipsoidMicroLoss(
        enable_ellipsoid_stiffness_loss=bool(l_cfg.get("enable_ellipsoid_stiffness_loss", default_ellipsoid_stiffness)),
        enable_warped_pullback=bool(enable_warped_pullback),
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
        aux_e_weight=0.0,
        dft_chord_deadzone_x=float(l_cfg.get("dft_chord_deadzone_x", 0.020)),
        dft_chord_deadzone_l=float(l_cfg.get("dft_chord_deadzone_l", 0.014)),
        prophet_chord_deadzone_x=float(l_cfg.get("prophet_chord_deadzone_x", 0.0015)),
        prophet_chord_deadzone_l=float(l_cfg.get("prophet_chord_deadzone_l", 0.0005)),
        prophet_force_tube_gain=float(l_cfg.get("prophet_force_tube_gain", 0.20)),
        idemp_force_sigma_eV_A=float(l_cfg.get("idemp_force_sigma_eV_A", 0.010)),
        idemp_stress_sigma_gpa=float(l_cfg.get("idemp_stress_sigma_gpa", 0.12)),
        idemp_only_prophet=bool(l_cfg.get("idemp_only_prophet", True)),
        enable_step2_repa=False,
        unroll_fmid_prob=float(l_cfg.get("unroll_fmid_prob", 0.30)),
    )


def compute_macro_bridge_chord_loss(
    student: V50AutonomousCascadeModule,
    raw_bg: Dict[str, Any],
    max_sub_graphs: int = 16,
) -> torch.Tensor:
    """Zero-Macro-VRAM Geodesic Chord Loss training `student.macro_bridge` directly."""
    B_full = int(raw_bg["cell_t"].shape[0])
    device = raw_bg["cell_t"].device
    if B_full == 0 or not student.enable_macro_pes_feedback:
        return raw_bg["cell_t"].sum() * 0.0

    b_sub = min(B_full, max(1, int(max_sub_graphs)))
    perm, _ = torch.sort(torch.randperm(B_full, device=device)[:b_sub])
    remap = torch.full((B_full,), -1, dtype=torch.long, device=device)
    remap[perm] = torch.arange(b_sub, dtype=torch.long, device=device)
    bt_new = remap.index_select(0, raw_bg["batch"])
    n_mask = bt_new >= 0
    if not bool(n_mask.any()):
        return raw_bg["cell_t"].sum() * 0.0

    sp = raw_bg["species"][n_mask]
    f_in = raw_bg["frac_t"][n_mask]
    c_in = raw_bg["cell_t"].index_select(0, perm)
    f_1 = raw_bg["frac_1"][n_mask]
    c_1 = raw_bg["cell_1"].index_select(0, perm)
    bt = bt_new[n_mask]

    is_noisy_dft = torch.zeros((b_sub,), dtype=torch.bool, device=device)
    for k_flag in ("is_dft_spliced", "is_static_inverse"):
        if k_flag in raw_bg and torch.is_tensor(raw_bg[k_flag]) and raw_bg[k_flag].shape[0] == B_full:
            is_noisy_dft = is_noisy_dft | raw_bg[k_flag].to(device=device, dtype=torch.bool).index_select(0, perm)
    dz_x_node = torch.where(is_noisy_dft[bt], 0.020, 0.0).to(torch.float32)
    dz_l_graph = torch.where(is_noisy_dft, 0.014, 0.0).to(torch.float32)

    with torch.no_grad(), parametrize.cached():
        step1_m = student.step_macro(species=sp, frac_coords=f_in, cell=c_in, batch=bt, lam=0.5, enable_dft_corrector=False)
        f_m1 = step1_m["frac_next"].detach()
        c_m1 = step1_m["cell_next"].detach()
        out_m2 = student.macro_model(species=sp, frac_coords=f_m1, cell=c_m1, batch=bt, lam=1.0, return_hidden=False)
        dr_tgt = compute_cartesian_chord(f_m1, f_1, c_m1, batch=bt, num_graphs=b_sub)
        sig_tgt = symmetrize_3x3(right_log_metric_strain(c_m1, c_1))

    pes_m2 = student.pes_model.forward_energy_and_direct(
        species=sp, frac_coords=f_m1, cell=c_m1, batch=bt, enable_dft_corrector=False
    )
    w_cart_adj, w_strain_adj = student.macro_bridge(
        w_cart_mac=out_m2["w_cart"].detach(),
        w_strain_mac=out_m2["w_strain"].detach(),
        s_l9_pes=pes_m2["s_l9"],
        f_pes=pes_m2["pred_forces_dir"],
        sigma_pes_eva3=pes_m2["pred_stress_dir"],
        lam=1.0,
        batch=bt,
        num_graphs=b_sub,
    )
    err_x = F.relu(torch.linalg.norm(w_cart_adj.float() - dr_tgt.float(), dim=-1) - dz_x_node)
    err_l = F.relu(torch.linalg.norm((w_strain_adj.float() - sig_tgt.float()).reshape(b_sub, 9), dim=-1) - dz_l_graph)
    loss_x = F.smooth_l1_loss(err_x, torch.zeros_like(err_x), beta=0.015) + 2.0 * F.relu(err_x - 0.05).square().mean()
    loss_l = F.smooth_l1_loss(err_l, torch.zeros_like(err_l), beta=0.005)
    return loss_x + 8.0 * loss_l


@torch.no_grad()
def broadcast_v50_module_from_rank0(mod: nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    for pname, p in mod.named_parameters():
        if ".tp." in pname or p.numel() == 0:
            continue
        if not p.data.is_contiguous():
            p.data = p.data.contiguous()
        dist.broadcast(p.data, src=0)
    for bname, b in mod.named_buffers():
        if ".tp." in bname or b.numel() == 0 or bname.endswith(_SHARED_BASE_SUFFIXES):
            continue
        if not b.data.is_contiguous():
            b.data = b.data.contiguous()
        dist.broadcast(b.data, src=0)


@torch.no_grad()
def update_v50_ema_module(ema_mod: nn.Module, src_mod: nn.Module, decay: float) -> None:
    d = float(decay)
    one_minus = 1.0 - d
    src_p = dict(src_mod.named_parameters())
    for k, pe in ema_mod.named_parameters():
        if ".tp." in k or pe.numel() == 0 or k not in src_p:
            continue
        pe.data.mul_(d).add_(src_p[k].data, alpha=one_minus)
    src_b = dict(src_mod.named_buffers())
    for k, be in ema_mod.named_buffers():
        if ".tp." in k or be.numel() == 0 or k.endswith(_SHARED_BASE_SUFFIXES):
            continue
        if k in src_b and torch.is_floating_point(be):
            be.data.copy_(src_b[k].data)


@torch.no_grad()
def eval_teacher_mp_gauge_batch(
    thermo_helper: Any,
    delta_mu_89_gpu: torch.Tensor,
    species: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluates frozen Teacher `(E_MP_gauge_pa [B, fp64], F [N,3], sigma [B,3,3])` at exact `(frac_coords, cell)`."""
    B = int(cell.shape[0])
    e_pa_raw, forces_t, stress_t = thermo_helper._eval_prophet_1st_order_detached(
        species=species,
        frac_pred=frac_coords,
        cell_pred=cell,
        batch=batch,
    )
    counts = torch.bincount(batch.long(), minlength=B).clamp_min(1).to(torch.float64)
    dmu_sum = torch.zeros((B,), dtype=torch.float64, device=cell.device)
    if species.numel() > 0:
        dmu_sum.index_add_(0, batch.long(), delta_mu_89_gpu.index_select(0, species.long()))
    e_pa_gauge = e_pa_raw.to(torch.float64) + (dmu_sum / counts)
    f_zero = project_zero_com(forces_t.to(torch.float32), batch=batch, num_graphs=B)
    return e_pa_gauge, f_zero, stress_t.to(torch.float32)


def sample_mptrj_dft_subbatch(
    mptrj_frames: Sequence[Dict[str, Any]],
    rng: random.Random,
    batch_size: int,
    device: torch.device,
) -> Optional[Dict[str, torch.Tensor]]:
    if not mptrj_frames or batch_size <= 0:
        return None
    chosen = [mptrj_frames[rng.randrange(len(mptrj_frames))] for _ in range(batch_size)]
    sp_l, fc_l, cl_l, bt_l, e_l, f_l, s_l, cid_l, eh_l, eq_l = [], [], [], [], [], [], [], [], [], []
    for bi, fr in enumerate(chosen):
        n = int(len(fr["species"]))
        sp_l.append(torch.from_numpy(np.asarray(fr["species"], dtype=np.int64)))
        fc_l.append(torch.from_numpy(np.asarray(fr["frac_coords"], dtype=np.float32)))
        cl_l.append(torch.from_numpy(np.asarray(fr["cell"], dtype=np.float32)))
        bt_l.append(torch.full((n,), bi, dtype=torch.long))
        e_l.append(float(fr["raw_vasp_e_pa"]))
        f_l.append(torch.from_numpy(np.asarray(fr["forces_vasp"], dtype=np.float32)))
        s_l.append(torch.from_numpy(np.asarray(fr["stress_tensile_eva3"], dtype=np.float32)))
        cid_l.append(int(fr["composition_id"]))
        eh_l.append(float(fr.get("e_hull_mp_train", fr.get("e_hull_proxy", float("nan")))))
        eq_l.append(bool(float(fr.get("fmax_vasp", 1.0)) <= 0.05))

    return {
        "species": torch.cat(sp_l, dim=0).to(device),
        "frac_coords": torch.cat(fc_l, dim=0).to(device),
        "cell": torch.stack(cl_l, dim=0).to(device),
        "batch": torch.cat(bt_l, dim=0).to(device),
        "e_target_pa_64": torch.tensor(e_l, dtype=torch.float64, device=device),
        "f_target": torch.cat(f_l, dim=0).to(device),
        "s_target_eva3": torch.stack(s_l, dim=0).to(device),
        "composition_id": torch.tensor(cid_l, dtype=torch.long, device=device),
        "e_hull_ref": torch.tensor(eh_l, dtype=torch.float64, device=device),
        "is_true_dft": torch.ones((len(chosen),), dtype=torch.bool, device=device),
        "is_near_equilibrium": torch.tensor(eq_l, dtype=torch.bool, device=device),
    }


@torch.no_grad()
def evaluate_v50_dual_validation(
    ema_cascade: V50AutonomousCascadeModule,
    val_loader: Any,
    thermo_helper: Any,
    delta_mu_89_gpu: torch.Tensor,
    val_sidecar: Optional[Dict[str, Any]],
    device: torch.device,
    val_seed: int = 5000,
) -> Dict[str, float]:
    """Dual-Track `Static Val 2,000` Validation (`Track G` Geometry + `Track P` Teacher Surrogate & True-DFT Corrector)."""
    ds = getattr(val_loader, "dataset", None)
    for idx_d, sub in enumerate([ds] + list(getattr(ds, "datasets", []))):
        if sub is not None and hasattr(sub, "_rng"):
            sub._rng = np.random.default_rng(int(val_seed) + 1009 * idx_d)
            sub._rng_pid = os.getpid()

    ema_cascade.eval()
    rmsd_dft_list: List[float] = []
    overshoot_flags: List[float] = []
    e_err_vs_teach_mev: List[float] = []
    f_terminal_max: List[float] = []

    with parametrize.cached():
        for raw_b in val_loader:
            bg = t21.move_batch_to_device(raw_b, device)
            sp = bg["species"]
            f0 = bg["frac_0"] if "frac_0" in bg else bg["frac_t"]
            c0 = bg["cell_0"] if "cell_0" in bg else bg["cell_t"]
            f1 = bg["frac_1"]
            c1 = bg["cell_1"]
            bt = bg["batch"]
            B = int(c0.shape[0])

            # Score base surrogate (`enable_dft_corrector=False`) against Teacher MP-gauge (`0` anti-DFT penalty!)
            rel = ema_cascade.relax_and_readout_batch(sp, f0, c0, bt, enable_dft_corrector=False)
            e_teach_pa, _, _ = eval_teacher_mp_gauge_batch(
                thermo_helper, delta_mu_89_gpu, sp, rel["frac_relaxed"], rel["cell_relaxed"], bt
            )
            diff_mev = (rel["energy_per_atom"] - e_teach_pa).detach().cpu().numpy() * 1000.0
            e_err_vs_teach_mev.extend(float(x) for x in diff_mev)

            counts = torch.bincount(bt.long(), minlength=B).clamp_min(1).to(torch.float32)
            chord_k2 = compute_cartesian_chord(rel["frac_relaxed"], f1, c1, batch=bt, num_graphs=B)
            sq_k2 = torch.zeros((B,), dtype=torch.float32, device=device)
            sq_k2.index_add_(0, bt.long(), torch.sum(chord_k2.float() ** 2, dim=-1))
            rmsd_k2 = torch.sqrt(sq_k2 / counts).cpu().numpy()
            rmsd_dft_list.extend(float(x) for x in rmsd_k2)

            chord_k1 = compute_cartesian_chord(rel["frac_mid"], f1, c1, batch=bt, num_graphs=B)
            sq_k1 = torch.zeros((B,), dtype=torch.float32, device=device)
            sq_k1.index_add_(0, bt.long(), torch.sum(chord_k1.float() ** 2, dim=-1))
            rmsd_k1 = torch.sqrt(sq_k1 / counts).cpu().numpy()
            overshoot_flags.extend(float(rk2 > rk1 + 1e-4) for rk1, rk2 in zip(rmsd_k1, rmsd_k2))

            f_mag = torch.linalg.norm(rel["pred_forces_terminal"].float(), dim=-1)
            fm_b = torch.zeros((B,), dtype=torch.float32, device=device)
            fm_b.scatter_reduce_(0, bt.long(), f_mag, reduce="amax", include_self=True)
            f_terminal_max.extend(float(x) for x in fm_b.cpu().numpy())

    # Score True-DFT Corrector (`enable_dft_corrector=True` vs `False`) on held-out True-DFT equilibria (`0%` WBM!)
    e_mae_dft_on = 0.0
    e_mae_dft_off = 0.0
    e_bias_dft_on = 0.0
    e_bias_dft_off = 0.0
    f1_dft_on = 1.0
    f1_dft_off = 1.0
    val_self_f1 = 1.0
    val_teach_f1 = 1.0
    if val_sidecar is not None and val_sidecar.get("val_true_dft_equilibria"):
        dft_eqs = val_sidecar["val_true_dft_equilibria"]
        err_on_l, err_off_l, eh_true_l, eh_stu_on_l, eh_stu_off_l, eh_tea_l = [], [], [], [], [], []
        for s0 in range(0, len(dft_eqs), 48):
            sub = dft_eqs[s0 : s0 + 48]
            sp_l, fc_l, cl_l, bt_l, ev_l, et_l, eh_l = [], [], [], [], [], [], []
            for bi, fr in enumerate(sub):
                n = len(fr["species"])
                sp_l.append(torch.from_numpy(fr["species"].astype(np.int64)).to(device))
                fc_l.append(torch.from_numpy(fr["frac_coords"]).to(device))
                cl_l.append(torch.from_numpy(fr["cell"]).to(device))
                bt_l.append(torch.full((n,), bi, dtype=torch.long, device=device))
                ev_l.append(float(fr["raw_vasp_e_pa"]))
                et_l.append(float(fr.get("teacher_mp_gauge_e_pa", fr["raw_vasp_e_pa"])))
                eh_l.append(float(fr.get("e_hull_mp_train", float("nan"))))
            sp_t = torch.cat(sp_l)
            fc_t = torch.cat(fc_l)
            cl_t = torch.stack(cl_l)
            bt_t = torch.cat(bt_l)
            out_on = ema_cascade.pes_model.forward_energy_and_direct(sp_t, fc_t, cl_t, bt_t, enable_dft_corrector=True)
            out_off = ema_cascade.pes_model.forward_energy_and_direct(sp_t, fc_t, cl_t, bt_t, enable_dft_corrector=False)
            ev_np = np.asarray(ev_l, dtype=np.float64)
            et_np = np.asarray(et_l, dtype=np.float64)
            pon_np = out_on["energy_per_atom"].cpu().numpy()
            poff_np = out_off["energy_per_atom"].cpu().numpy()
            err_on_l.extend(float(x) for x in (pon_np - ev_np) * 1000.0)
            err_off_l.extend(float(x) for x in (poff_np - ev_np) * 1000.0)
            for idx_i, eh_v in enumerate(eh_l):
                if np.isfinite(eh_v):
                    eh_true_l.append(eh_v)
                    eh_stu_on_l.append(eh_v + float(pon_np[idx_i] - ev_np[idx_i]))
                    eh_stu_off_l.append(eh_v + float(poff_np[idx_i] - ev_np[idx_i]))
                    eh_tea_l.append(eh_v + float(et_np[idx_i] - ev_np[idx_i]))

        e_mae_dft_on = float(np.mean(np.abs(err_on_l))) if err_on_l else 0.0
        e_mae_dft_off = float(np.mean(np.abs(err_off_l))) if err_off_l else 0.0
        e_bias_dft_on = float(np.mean(err_on_l)) if err_on_l else 0.0
        e_bias_dft_off = float(np.mean(err_off_l)) if err_off_l else 0.0
        if len(eh_true_l) >= 16:
            yt = np.asarray(eh_true_l) <= 0.0005
            ys_on = np.asarray(eh_stu_on_l) <= 0.0005
            ys_off = np.asarray(eh_stu_off_l) <= 0.0005
            yte = np.asarray(eh_tea_l) <= 0.0005
            tp_on = float(np.sum(yt & ys_on))
            den_on = float(2 * tp_on + np.sum((~yt) & ys_on) + np.sum(yt & (~ys_on)))
            f1_dft_on = (2.0 * tp_on / den_on) if den_on > 0 else 1.0
            tp_off = float(np.sum(yt & ys_off))
            den_off = float(2 * tp_off + np.sum((~yt) & ys_off) + np.sum(yt & (~ys_off)))
            f1_dft_off = (2.0 * tp_off / den_off) if den_off > 0 else 1.0
            tp_t = float(np.sum(yt & yte))
            den_t = float(2 * tp_t + np.sum((~yt) & yte) + np.sum(yt & (~yte)))
            val_teach_f1 = (2.0 * tp_t / den_t) if den_t > 0 else 1.0

    f_ph_mae_mev = 0.0
    f_ph_cos = 1.0
    k_ph_srme = 0.0
    if val_sidecar is not None and val_sidecar.get("phonon_twins_256"):
        twins = val_sidecar["phonon_twins_256"]
        mae_l, cos_l, srme_l = [], [], []
        for s0 in range(0, len(twins), 32):
            sub = twins[s0 : s0 + 32]
            sp_l, f0_l, c0_l, fd_l, cd_l, fr0_l, frd_l, bt_l = [], [], [], [], [], [], [], []
            for bi, tw in enumerate(sub):
                z_t = torch.from_numpy(tw["atomic_numbers"].astype(np.int64)).to(device)
                n = int(z_t.numel())
                sp_l.append(ema_cascade.pes_model.map_atomic_numbers(z_t))
                f0_l.append(torch.from_numpy(tw["frac_0"]).to(device))
                c0_l.append(torch.from_numpy(tw["cell_0"]).to(device))
                fd_l.append(torch.from_numpy(tw["frac_delta"]).to(device))
                cd_l.append(torch.from_numpy(tw["cell_delta"]).to(device))
                fr0_l.append(torch.from_numpy(tw["f_ref_0"]).to(device))
                frd_l.append(torch.from_numpy(tw["f_ref_delta"]).to(device))
                bt_l.append(torch.full((n,), bi, dtype=torch.long, device=device))

            sp_t = torch.cat(sp_l)
            bt_t = torch.cat(bt_l)
            out0 = ema_cascade.pes_model.forward_conservative(
                sp_t, torch.cat(f0_l), torch.stack(c0_l), bt_t, enable_dft_corrector=False, create_graph=False
            )
            outd = ema_cascade.pes_model.forward_conservative(
                sp_t, torch.cat(fd_l), torch.stack(cd_l), bt_t, enable_dft_corrector=False, create_graph=False
            )
            fp0, fpd = out0["forces_cons"], outd["forces_cons"]
            fr0, frd = torch.cat(fr0_l), torch.cat(frd_l)
            mae_l.append(float(torch.mean(torch.linalg.norm(fpd - frd, dim=-1)).item() * 1000.0))
            act = torch.linalg.norm(frd, dim=-1) >= 0.02
            if bool(act.any()):
                cos_l.append(float(F.cosine_similarity(fpd[act], frd[act], dim=-1).mean().item()))
            df_p = fpd - fp0
            df_r = frd - fr0
            num = torch.linalg.norm(df_p - df_r, dim=-1)
            den = 0.5 * (torch.linalg.norm(df_p, dim=-1) + torch.linalg.norm(df_r, dim=-1)) + 0.005
            srme_l.append(float(torch.mean(num / den).item()))
        f_ph_mae_mev = float(np.mean(mae_l))
        f_ph_cos = float(np.mean(cos_l)) if cos_l else 1.0
        k_ph_srme = float(np.mean(srme_l))

    e_arr = np.asarray(e_err_vs_teach_mev, dtype=np.float64)
    rmsd_mean = float(np.mean(rmsd_dft_list)) if rmsd_dft_list else 999.0
    overshoot_rate = float(np.mean(overshoot_flags)) if overshoot_flags else 0.0
    e_mae_teach = float(np.mean(np.abs(e_arr))) if e_arr.size > 0 else 999.0
    e_bias_teach = float(np.mean(e_arr)) if e_arr.size > 0 else 0.0

    use_dft_corr = bool(
        e_mae_dft_on > 0
        and ((f1_dft_on > f1_dft_off) or (f1_dft_on == f1_dft_off and e_mae_dft_on <= e_mae_dft_off))
        and abs(e_bias_dft_on) <= max(3.5, abs(e_bias_dft_off))
    )
    val_self_f1 = f1_dft_on if use_dft_corr else f1_dft_off
    eff_dft_mae = (e_mae_dft_on if use_dft_corr else e_mae_dft_off) if e_mae_dft_on > 0 else e_mae_teach
    eff_dft_bias = e_bias_dft_on if use_dft_corr else e_bias_dft_off
    ema_cascade.pes_model.arch_metadata["use_dft_corrector_at_inference"] = use_dft_corr

    # CPS-aligned Dual Selection Score (`Sel_v50_dual`, higher = better)
    score_hull = val_self_f1 - 0.0020 * eff_dft_mae - 0.0015 * e_mae_teach - 0.0020 * abs(e_bias_teach)
    score_geo = -3.0 * rmsd_mean - 0.05 * overshoot_rate
    score_ph = (1.0 - 0.5 * k_ph_srme) - 0.0020 * f_ph_mae_mev + 0.10 * f_ph_cos
    sel_dual = 0.50 * score_hull + 0.20 * score_geo + 0.30 * score_ph

    return {
        "val_rmsd_dft_mean_A": round(rmsd_mean, 6),
        "val_overshoot_rate_rmsd_k1_to_k2": round(overshoot_rate, 5),
        "val_e_mae_vs_teacher_meV": round(e_mae_teach, 4),
        "val_e_bias_vs_teacher_meV": round(e_bias_teach, 4),
        "val_e_mae_vs_dft_on_meV": round(e_mae_dft_on, 4),
        "val_e_mae_vs_dft_off_meV": round(e_mae_dft_off, 4),
        "val_e_bias_vs_dft_meV": round(eff_dft_bias, 4),
        "val_self_readout_F1": round(val_self_f1, 5),
        "val_teacher_readout_F1": round(val_teach_f1, 5),
        "val_use_dft_corrector": bool(use_dft_corr),
        "val_student_median_fmax_eV_A": round(float(np.median(f_terminal_max)) if f_terminal_max else 0.0, 5),
        "val_f_mae_phonon_meV_A": round(f_ph_mae_mev, 4),
        "val_f_cos_phonon": round(f_ph_cos, 5),
        "val_k_phonon_srme_proxy": round(k_ph_srme, 5),
        "val_sel_v50_dual": round(float(sel_dual), 6),
    }


def save_v50_checkpoint(
    path: Path,
    student: V50AutonomousCascadeModule,
    ema_cascade: V50AutonomousCascadeModule,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    pcgrad_ema_norms: torch.Tensor,
    step: int,
    best_sel_dual: float,
    cfg: Dict[str, Any],
    swa_micro_model: Optional[nn.Module] = None,
    swa_n_models: int = 0,
    export_full_bundle: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    student.audit_parameter_budget()
    ema_cascade.audit_parameter_budget()

    def _compact_flow_sd(m: nn.Module) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in m.state_dict().items()
            if ".tp." not in k and not k.endswith(("species_cov_radii", ".w_base"))
        }

    payload: Dict[str, Any] = {
        "format_version": "v5.0_compact_train_ckpt",
        "step": int(step),
        "best_sel_dual": float(best_sel_dual),
        "swa_n_models": int(swa_n_models),
        "pcgrad_ema_norms": pcgrad_ema_norms.detach().cpu().clone(),
        "full_config": cfg,
        "param_summary": dict(ema_cascade.param_summary),
        "arch_metadata": dict(ema_cascade.pes_model.arch_metadata),
        "pes_rank_config": ema_cascade.pes_model.pes_rank_cfg.to_dict(),
        "student_pes_sd": export_v50_compact_pes_sd_cpu(student.pes_model),
        "ema_pes_sd": export_v50_compact_pes_sd_cpu(ema_cascade.pes_model),
        "student_micro_sd": _compact_flow_sd(student.micro_model),
        "ema_micro_sd": _compact_flow_sd(ema_cascade.micro_model),
        "student_macro_sd": _compact_flow_sd(student.macro_model),
        "ema_macro_sd": _compact_flow_sd(ema_cascade.macro_model),
        "student_macro_bridge_sd": {k: v.detach().cpu().clone() for k, v in student.macro_bridge.state_dict().items()},
        "ema_macro_bridge_sd": {k: v.detach().cpu().clone() for k, v in ema_cascade.macro_bridge.state_dict().items()},
        "student_micro_bridge_sd": {k: v.detach().cpu().clone() for k, v in student.micro_bridge.state_dict().items()},
        "ema_micro_bridge_sd": {k: v.detach().cpu().clone() for k, v in ema_cascade.micro_bridge.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    if swa_micro_model is not None and int(swa_n_models) > 0:
        payload["swa_micro_sd"] = _compact_flow_sd(swa_micro_model)

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)

    if export_full_bundle:
        bundle_path = path.parent / f"autonomous_bundle_{path.stem}.pt"
        b_tmp = bundle_path.with_suffix(".pt.tmp")
        torch.save(ema_cascade.export_self_contained_autonomous_bundle_cpu({"step": int(step)}), b_tmp)
        b_tmp.replace(bundle_path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--stage-mode", choices=["pes_pretrain", "joint_mtl"], default=None)
    ap.add_argument("--macro-lora-checkpoint", type=str, default=None)
    ap.add_argument("--micro-v40-checkpoint", type=str, default=None)
    ap.add_argument("--pes-init-checkpoint", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-val", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    cpu_pg = None
    if local_rank >= 0:
        torch.cuda.set_device(local_rank)
        ddp_timeout = datetime.timedelta(minutes=90)
        dist.init_process_group(backend="nccl", timeout=ddp_timeout)
        if dist.is_gloo_available():
            cpu_pg = dist.new_group(backend="gloo", timeout=ddp_timeout)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if device.type == "cuda" and torch.cuda.is_available():
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(device)
    is_root = rank == 0

    seed = int(cfg.get("seed", 5001)) + rank * 1009
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng_py = random.Random(seed)

    p_cfg = cfg["paths"]
    m_cfg = cfg["model"]
    o_cfg = cfg["optim"]
    l_cfg = cfg["losses"]
    out_dir = Path(args.output_dir or p_cfg["output_dir"])
    if is_root:
        out_dir.mkdir(parents=True, exist_ok=True)

    stage_mode = str(args.stage_mode or m_cfg.get("stage_mode", "pes_pretrain")).lower()
    micro_v40_ckpt = str(args.micro_v40_checkpoint or p_cfg["micro_v40_checkpoint"])
    p_cfg["micro_v40_checkpoint"] = micro_v40_ckpt
    if args.macro_lora_checkpoint:
        p_cfg["macro_lora_checkpoint"] = str(args.macro_lora_checkpoint)
    else:
        mic_hdr = torch.load(micro_v40_ckpt, map_location="cpu", weights_only=False)
        resolved_mac = (mic_hdr.get("config") or {}).get("macro_checkpoint") if isinstance(mic_hdr, dict) else None
        if resolved_mac and Path(resolved_mac).is_file():
            p_cfg["macro_lora_checkpoint"] = str(resolved_mac)
        del mic_hdr

    calib_dir = Path(p_cfg.get("calib_dir", str(ROOT / "data_store" / "v50_autonomous_calib")))
    delta_mu_89: Optional[List[float]] = None
    dmu_file = calib_dir / "delta_mu_89.json"
    if dmu_file.is_file():
        delta_mu_89 = [float(x) for x in json.loads(dmu_file.read_text(encoding="utf-8"))["delta_mu_89_eV"]]

    pes_init_sd: Optional[Dict[str, torch.Tensor]] = None
    pes_init_path = args.pes_init_checkpoint or p_cfg.get("pes_init_checkpoint")
    if pes_init_path:
        if not Path(pes_init_path).is_file():
            raise FileNotFoundError(f"Configured pes_init_checkpoint does not exist: {pes_init_path}")
        ck_p = torch.load(pes_init_path, map_location="cpu", weights_only=False)
        pes_init_sd = ck_p.get("ema_pes_sd") or ck_p.get("pes_state_dict") or ck_p

    pes_rank_cfg = V50PESLoRARankConfig.from_dict(m_cfg.get("pes_rank_config"))
    enable_mac_fb = bool(m_cfg.get("enable_macro_pes_feedback", stage_mode == "joint_mtl"))
    enable_mic_fb = bool(m_cfg.get("enable_micro_pes_feedback", stage_mode == "joint_mtl"))

    student = build_autonomous_pes_cascade_from_v40_anchor(
        base_trunk_ckpt_path=p_cfg["base_trunk_checkpoint"],
        macro_lora_ckpt_path=p_cfg["macro_lora_checkpoint"],
        micro_v40_ckpt_path=micro_v40_ckpt,
        prophet_ckpt_path=p_cfg["prophet_checkpoint"],
        pes_rank_cfg=pes_rank_cfg,
        delta_mu_89=delta_mu_89,
        compact_pes_init_sd=pes_init_sd,
        enable_macro_pes_feedback=enable_mac_fb,
        enable_micro_pes_feedback=enable_mic_fb,
        use_kernel=bool(m_cfg.get("use_kernel", True)),
        device=device,
        max_total_params=V50_EXACT_TEACHER_PARAM_CEILING,
    )
    ema_cascade = build_autonomous_pes_cascade_from_v40_anchor(
        base_trunk_ckpt_path=p_cfg["base_trunk_checkpoint"],
        macro_lora_ckpt_path=p_cfg["macro_lora_checkpoint"],
        micro_v40_ckpt_path=micro_v40_ckpt,
        prophet_ckpt_path=p_cfg["prophet_checkpoint"],
        pes_rank_cfg=pes_rank_cfg,
        delta_mu_89=delta_mu_89,
        compact_pes_init_sd=export_v50_compact_pes_sd_cpu(student.pes_model),
        enable_macro_pes_feedback=enable_mac_fb,
        enable_micro_pes_feedback=enable_mic_fb,
        use_kernel=bool(m_cfg.get("use_kernel", True)),
        device=device,
        max_total_params=V50_EXACT_TEACHER_PARAM_CEILING,
    )
    ema_cascade.eval()
    ema_cascade.requires_grad_(False)

    swa_micro_model = copy.deepcopy(ema_cascade.micro_model) if stage_mode == "joint_mtl" else None
    swa_dw_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_full_sum_cpu: Dict[str, torch.Tensor] = {}
    if swa_micro_model is not None:
        rebind_blocklora_base_dict(swa_micro_model, ema_cascade.base_trunk_tensors)
        V50AutonomousCascadeModule._relocate_oeq_buffers_to_device(swa_micro_model, device)
        swa_micro_model.eval()
        swa_micro_model.requires_grad_(False)

    student.macro_model.eval()
    student.macro_model.requires_grad_(False)
    unfreeze_micro = bool(m_cfg.get("unfreeze_micro_in_joint", True)) and (stage_mode == "joint_mtl")
    if stage_mode == "pes_pretrain":
        student.micro_model.eval()
        student.micro_model.requires_grad_(False)
        student.macro_bridge.requires_grad_(False)
        student.micro_bridge.requires_grad_(False)
        student.pes_model.train()
        student.pes_model.requires_grad_(True)
    else:
        student.pes_model.train()
        student.pes_model.requires_grad_(True)
        student.macro_bridge.train(enable_mac_fb)
        student.macro_bridge.requires_grad_(enable_mac_fb)
        student.micro_bridge.train(enable_mic_fb)
        student.micro_bridge.requires_grad_(enable_mic_fb)
        student.micro_model.train(unfreeze_micro)
        student.micro_model.requires_grad_(unfreeze_micro)

    student.pes_model.energy_head.atom_energies.requires_grad_(False)
    student.pes_model.energy_head.delta_mu_89.requires_grad_(False)

    # Separate True-DFT residual corrector params from shared PES trunk/head params for orthogonal updates!
    dft_corr_ids = {
        id(p)
        for mod_d in (student.pes_model.energy_head.species_dft_emb, student.pes_model.energy_head.dft_residual_mlp)
        for p in mod_d.parameters()
    }
    pes_shared_params = [
        p for p in student.pes_model.parameters() if p.requires_grad and p.numel() > 0 and id(p) not in dft_corr_ids
    ]
    dft_corr_params = [
        p for p in student.pes_model.parameters() if p.requires_grad and p.numel() > 0 and id(p) in dft_corr_ids
    ]
    bridge_and_flow_params = [
        p
        for mod in (student.macro_bridge, student.micro_bridge, student.micro_model)
        for p in mod.parameters()
        if p.requires_grad and p.numel() > 0
    ]

    opt_groups: List[Dict[str, Any]] = []
    if pes_shared_params:
        opt_groups.append(
            {
                "params": pes_shared_params,
                "lr": float(o_cfg.get("lr_pes", 2.0e-4 if stage_mode == "pes_pretrain" else 6.0e-5)),
                "weight_decay": float(o_cfg.get("wd_pes", 1.0e-5)),
            }
        )
    if dft_corr_params:
        opt_groups.append(
            {
                "params": dft_corr_params,
                "lr": float(o_cfg.get("lr_dft_corr", 1.5e-4)),
                "weight_decay": 1.0e-4,
            }
        )
    if bridge_and_flow_params:
        opt_groups.append(
            {
                "params": bridge_and_flow_params,
                "lr": float(o_cfg.get("lr_flow_and_bridges", 3.5e-5)),
                "weight_decay": 0.0,
            }
        )

    all_trainable_params = pes_shared_params + dft_corr_params + bridge_and_flow_params
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8)

    total_planned_steps = int(o_cfg.get("max_steps", 8000))
    max_steps = int(args.max_steps if args.max_steps is not None else total_planned_steps)
    warmup_steps = int(o_cfg.get("warmup_steps", 250))
    cooldown_start = int(o_cfg.get("cooldown_start_step", max(1, int(0.65 * total_planned_steps))))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(1, warmup_steps))
        if step_idx < cooldown_start:
            return 1.0
        prog = float(step_idx - cooldown_start) / float(max(1, total_planned_steps - cooldown_start))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    pcgrad_ema_norms = torch.ones((3,), dtype=torch.float32, device=device)

    flow_loss_fn = build_v50_flow_loss(
        l_cfg=l_cfg,
        enable_warped_pullback=bool(student.micro_model.enable_warped_pullback),
        default_ellipsoid_stiffness=bool(student.micro_model.enable_spd_metric_arch),
    ).to(device)
    aux_criterion = V40MicroRefinerAuxCriterion(
        ckpt_path=p_cfg["prophet_checkpoint"],
        use_kernel=bool(m_cfg.get("use_kernel", True) and device.type == "cuda"),
        enable_warped_pullback=bool(student.micro_model.enable_warped_pullback),
        init_warp_coeff=float(student.micro_model.current_warp_coeff()),
        stage1_steps=0,
        stage2_steps=cooldown_start,
        stage3_steps=max(1, total_planned_steps - cooldown_start),
        warmup_steps=warmup_steps,
        enable_repa=False,
        enable_basin=False,
        enable_disp=False,
        enable_force_distill=False,
        enable_thermo_1st=True,
        enable_thermo_2nd=False,
        use_ddp_gather=(world_size > 1),
    ).to(device)
    V50AutonomousCascadeModule._relocate_oeq_buffers_to_device(aux_criterion, device)
    aux_criterion.requires_grad_(False)
    thermo_helper = aux_criterion.thermo_loss_fn
    delta_mu_gpu = student.pes_model.energy_head.delta_mu_89.detach().to(device=device, dtype=torch.float64)

    train_loader, train_sampler, val_loader = build_v50_dataloaders(
        cfg=cfg, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
    )
    mptrj_dft_frames: List[Dict[str, Any]] = []
    mptrj_pt = calib_dir / "v50_mptrj_dft_frames.pt"
    if mptrj_pt.is_file():
        mptrj_dft_frames = torch.load(mptrj_pt, map_location="cpu", weights_only=False)
    val_sidecar = (
        torch.load(calib_dir / "val_2000_pes_phonon_ref.pt", map_location="cpu", weights_only=False)
        if (calib_dir / "val_2000_pes_phonon_ref.pt").is_file()
        else None
    )

    start_step = 0
    best_sel_dual = float("-inf")
    swa_n_models = 0

    if args.resume and Path(args.resume).is_file():
        r_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(r_ck.get("step", 0))
        best_sel_dual = float(r_ck.get("best_sel_dual", float("-inf")))
        swa_n_models = int(r_ck.get("swa_n_models", 0))
        if "pcgrad_ema_norms" in r_ck:
            pcgrad_ema_norms.copy_(r_ck["pcgrad_ema_norms"].to(device))
        load_v50_compact_pes_sd(student.pes_model, r_ck["student_pes_sd"], student.base_trunk_tensors, student.macro_model)
        load_v50_compact_pes_sd(ema_cascade.pes_model, r_ck["ema_pes_sd"], ema_cascade.base_trunk_tensors, ema_cascade.macro_model)
        if "arch_metadata" in r_ck and "use_dft_corrector_at_inference" in r_ck["arch_metadata"]:
            ema_cascade.pes_model.arch_metadata["use_dft_corrector_at_inference"] = bool(
                r_ck["arch_metadata"]["use_dft_corrector_at_inference"]
            )
        student.micro_model.load_state_dict(r_ck["student_micro_sd"], strict=False)
        ema_cascade.micro_model.load_state_dict(r_ck["ema_micro_sd"], strict=False)
        rebind_blocklora_base_dict(student.micro_model, student.base_trunk_tensors)
        rebind_blocklora_base_dict(ema_cascade.micro_model, ema_cascade.base_trunk_tensors)
        student.macro_bridge.load_state_dict(r_ck["student_macro_bridge_sd"], strict=True)
        ema_cascade.macro_bridge.load_state_dict(r_ck["ema_macro_bridge_sd"], strict=True)
        student.micro_bridge.load_state_dict(r_ck["student_micro_bridge_sd"], strict=True)
        ema_cascade.micro_bridge.load_state_dict(r_ck["ema_micro_bridge_sd"], strict=True)
        if swa_micro_model is not None and "swa_micro_sd" in r_ck and swa_n_models > 0:
            swa_micro_model.load_state_dict(r_ck["swa_micro_sd"], strict=False)
            rebind_blocklora_base_dict(swa_micro_model, ema_cascade.base_trunk_tensors)
            dw_cur = extract_operator_deltas_generic(swa_micro_model)
            swa_dw_sum_cpu = {k: v.detach().cpu() * float(swa_n_models) for k, v in dw_cur.items()}
            swa_full_sum_cpu = {
                k: v.detach().cpu().float() * float(swa_n_models)
                for k, v in swa_micro_model.state_dict().items()
                if ".tp." not in k and ".parametrizations." not in k and not k.endswith("species_cov_radii") and torch.is_floating_point(v)
            }
        optimizer.load_state_dict(r_ck["optimizer_state_dict"])
        scheduler.load_state_dict(r_ck["scheduler_state_dict"])

    broadcast_v50_module_from_rank0(student)
    broadcast_v50_module_from_rank0(ema_cascade)

    if start_step == 0 and is_root and not args.no_save:
        save_v50_checkpoint(
            out_dir / "step_000000.pt",
            student=student,
            ema_cascade=ema_cascade,
            optimizer=optimizer,
            scheduler=scheduler,
            pcgrad_ema_norms=pcgrad_ema_norms,
            step=0,
            best_sel_dual=best_sel_dual,
            cfg=cfg,
        )

    if is_root:
        ps = student.param_summary
        print(
            f"[V5.0-Autonomous Init ({stage_mode})] TotalUnique={ps['total_unique_cascade_params']:,} "
            f"(< {V50_EXACT_TEACHER_PARAM_CEILING:,}, margin={ps['margin_below_teacher']:,}) | "
            f"SharedPtrs={ps['total_shared_trunk_ptr_matches']} | MPtrjDFT={len(mptrj_dft_frames):,}",
            flush=True,
        )

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and (not args.no_val) and val_loader is not None and start_step == 0:
        init_v = evaluate_v50_dual_validation(
            ema_cascade=ema_cascade,
            val_loader=val_loader,
            thermo_helper=thermo_helper,
            delta_mu_89_gpu=delta_mu_gpu,
            val_sidecar=val_sidecar,
            device=device,
        )
        if not args.no_save:
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": 0, "phase": "init_val", **init_v}) + "\n")
        print(
            f"  >> [V5.0 Init Val @ Step 0] RMSD={init_v['val_rmsd_dft_mean_A']:.5f} A | "
            f"E_MAE={init_v['val_e_mae_vs_teacher_meV']:.2f} meV | "
            f"F_ph={init_v['val_f_mae_phonon_meV_A']:.2f} meV/A | SelDual={init_v['val_sel_v50_dual']:.5f}",
            flush=True,
        )
    if start_step == 0 and (not args.no_val) and dist.is_available() and dist.is_initialized():
        if cpu_pg is not None:
            dist.barrier(group=cpu_pg)
        else:
            dist.barrier()

    macro_proxy = _MacroStepProxy(student)
    micro_proxy = _MicroBridgeStudentProxy(student)

    ema_decay_pes = float(m_cfg.get("ema_decay_pes", 0.9995))
    ema_decay_flow = float(m_cfg.get("ema_decay_flow", 0.9990))
    cons_frac = float(l_cfg.get("cons_subbatch_fraction", 0.35))
    grad_clip = float(o_cfg.get("grad_clip_norm", 1.0))
    log_every = int(o_cfg.get("log_every", 50))
    val_every = int(o_cfg.get("val_every", 1000))
    save_every = int(o_cfg.get("save_every", 2000))
    latest_every = max(1, min(save_every, int(o_cfg.get("latest_every", 250))))
    milestone_steps = {int(s) for s in o_cfg.get("milestone_steps", [4000, 8000])}
    grad_accum = max(1, int(args.grad_accum_steps))
    inv_accum = 1.0 / float(grad_accum)

    epoch = (
        (start_step * grad_accum) // max(1, len(train_loader)) + 1
        if (start_step > 0 and train_loader is not None)
        else 0
    )
    if start_step > 0:
        r_seed = seed + start_step * 997
        random.seed(r_seed)
        np.random.seed(r_seed % (2**32 - 1))
        torch.manual_seed(r_seed)
        rng_py.seed(r_seed)
    global_step = start_step

    def _infinite_batches():
        nonlocal epoch
        assert train_loader is not None
        while True:
            train_sampler.set_epoch(epoch)
            train_sampler.set_progress(global_step, total_planned_steps)
            for b in train_loader:
                yield b
            epoch += 1

    batch_iter = _infinite_batches()

    def _accum_pes_grads_immediately(loss_e_part: torch.Tensor, loss_fs_part: torch.Tensor, g2_buf: Optional[torch.Tensor], g3_buf: Optional[torch.Tensor]) -> None:
        """Extracts gradients immediately & frees computation graph so peak VRAM stays at `~16 GB`."""
        if stage_mode == "pes_pretrain":
            tot = (loss_e_part + loss_fs_part) * inv_accum
            if tot.requires_grad:
                tot.backward()
        else:
            assert g2_buf is not None and g3_buf is not None
            has_e = loss_e_part.requires_grad
            has_fs = loss_fs_part.requires_grad
            if has_e:
                ge = torch.autograd.grad(loss_e_part * inv_accum, pes_shared_params, retain_graph=has_fs, allow_unused=True)
                g2_buf.add_(flatten_param_grads(pes_shared_params, ge))
            if has_fs:
                gfs = torch.autograd.grad(loss_fs_part * inv_accum, pes_shared_params, retain_graph=False, allow_unused=True)
                g3_buf.add_(flatten_param_grads(pes_shared_params, gfs))

    def _accum_flow_and_bridge_grads_immediately(loss_term: torch.Tensor, g1_buf: Optional[torch.Tensor]) -> None:
        """Extracts `(g1_flow, bridge_and_flow)` grads immediately & frees graph (`-26 GiB` peak VRAM, exact sum!)."""
        if not loss_term.requires_grad:
            return
        targets = pes_shared_params + bridge_and_flow_params
        if not targets:
            return
        grads_all = torch.autograd.grad(
            loss_term * inv_accum, targets, retain_graph=False, allow_unused=True
        )
        n_pes = len(pes_shared_params)
        if g1_buf is not None and n_pes > 0:
            g1_buf.add_(flatten_param_grads(pes_shared_params, grads_all[:n_pes]))
        for p_b, g_b in zip(bridge_and_flow_params, grads_all[n_pes:]):
            if g_b is not None:
                if p_b.grad is None:
                    p_b.grad = g_b.detach().clone()
                else:
                    p_b.grad.add_(g_b.detach())

    while global_step < max_steps:
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        g1_acc = (
            torch.zeros((sum(p.numel() for p in pes_shared_params),), dtype=torch.float32, device=device)
            if stage_mode == "joint_mtl" and pes_shared_params
            else None
        )
        g2_acc = torch.zeros_like(g1_acc) if g1_acc is not None else None
        g3_acc = torch.zeros_like(g1_acc) if g1_acc is not None else None

        step_log: Dict[str, float] = {}

        for _ac in range(grad_accum):
            raw_b = next(batch_iter)
            bg = t21.move_batch_to_device(raw_b, device)

            # 1. Detached on-policy rollout (`Macro K=2` in `prepare_micro_batch`, then `Micro K=2` ONLY in `rollout_micro_only_batch`!)
            with torch.no_grad(), parametrize.cached():
                micro_b = flow_loss_fn.prepare_micro_batch(
                    bg, macro_model=macro_proxy, macro_steps=student.macro_steps
                )
                rel_u = student.rollout_micro_only_batch(
                    micro_b["species"], micro_b["frac_t"], micro_b["cell_t"], micro_b["batch"], enable_dft_corrector=False
                )

            B_cur = int(micro_b["cell_t"].shape[0])

            # --- DOMAIN D2 + D3 (Randomly mixed `{G_raw, G_u0, G_mid, G_relaxed}`, Teacher MP-gauge, `enable_dft_corrector=False`!) ---
            mode_sel = torch.randint(0, 4, (B_cur,), device=device)
            mode_n = mode_sel.index_select(0, micro_b["batch"]).unsqueeze(-1)
            mode_c = mode_sel.view(B_cur, 1, 1)
            f_raw_src = bg["frac_t"]
            c_raw_src = bg["cell_t"]
            f_mix = torch.where(
                mode_n == 0,
                f_raw_src.detach(),
                torch.where(
                    mode_n == 1,
                    micro_b["frac_t"].detach(),
                    torch.where(mode_n == 2, rel_u["frac_mid"].detach(), rel_u["frac_relaxed"].detach()),
                ),
            )
            c_mix = torch.where(
                mode_c == 0,
                c_raw_src.detach(),
                torch.where(
                    mode_c == 1,
                    micro_b["cell_t"].detach(),
                    torch.where(mode_c == 2, rel_u["cell_mid"].detach(), rel_u["cell_relaxed"].detach()),
                ),
            )

            # Reuse exact `k=0` offline labels (`D1b`) when `mode_sel == 0` & `verify_safe_offline_pes_label_mask` passes!
            valid_off_e, valid_off_fs = verify_safe_offline_pes_label_mask(bg, B_cur, device)
            can_use_off = (mode_sel == 0) & valid_off_e & valid_off_fs & ("forces_t" in bg) & ("stress_t" in bg)
            e_t_pa, f_t_ref, s_t_ref = eval_teacher_mp_gauge_batch(
                thermo_helper, delta_mu_gpu, micro_b["species"], f_mix, c_mix, micro_b["batch"]
            )
            if bool(can_use_off.any()):
                off_n = can_use_off.index_select(0, micro_b["batch"]).unsqueeze(-1)
                dmu_b = torch.zeros((B_cur,), dtype=torch.float64, device=device)
                dmu_b.index_add_(0, micro_b["batch"].long(), delta_mu_gpu.index_select(0, micro_b["species"].long()))
                cnt_b = torch.bincount(micro_b["batch"].long(), minlength=B_cur).clamp_min(1).to(torch.float64)
                e_off_gauge = bg["e_t"].to(torch.float64) + (dmu_b / cnt_b)
                e_t_pa = torch.where(can_use_off, e_off_gauge, e_t_pa)
                f_t_ref = torch.where(off_n, project_zero_com(bg["forces_t"].float(), batch=micro_b["batch"], num_graphs=B_cur), f_t_ref)
                s_t_ref = torch.where(can_use_off.view(B_cur, 1, 1), bg["stress_t"].float(), s_t_ref)

            pes_res = evaluate_pes_multitask_frame_loss(
                pes_model=student.pes_model,
                species=micro_b["species"],
                frac_coords=f_mix,
                cell=c_mix,
                batch=micro_b["batch"],
                e_target_pa_64=e_t_pa,
                f_target=f_t_ref,
                s_target_eva3=s_t_ref,
                composition_id=micro_b.get("composition_id"),
                cons_subbatch_fraction=cons_frac,
                enable_dft_corrector=False,
            )
            step_log.update(pes_res["metrics"])
            _accum_pes_grads_immediately(pes_res["loss_e"], pes_res["loss_fs"], g2_acc, g3_acc)
            del pes_res

            # --- DOMAIN D1 (Orthogonal True-DFT `MPtrj` Residual Corrector Update: `detach_base_for_dft=True`!) ---
            d1_b = sample_mptrj_dft_subbatch(
                mptrj_dft_frames, rng=rng_py, batch_size=max(4, B_cur // 2), device=device
            )
            if d1_b is not None:
                d1_res = evaluate_pes_multitask_frame_loss(
                    pes_model=student.pes_model,
                    species=d1_b["species"],
                    frac_coords=d1_b["frac_coords"],
                    cell=d1_b["cell"],
                    batch=d1_b["batch"],
                    e_target_pa_64=d1_b["e_target_pa_64"],
                    f_target=d1_b["f_target"],
                    s_target_eva3=d1_b["s_target_eva3"],
                    composition_id=d1_b["composition_id"],
                    e_hull_ref=d1_b["e_hull_ref"],
                    is_true_dft=d1_b["is_true_dft"],
                    is_near_equilibrium=d1_b["is_near_equilibrium"],
                    enable_dft_corrector=True,
                    detach_base_for_dft=True,
                )
                (d1_res["loss_e"] * inv_accum).backward()
                step_log["dft_e_mae_meV"] = d1_res["metrics"]["e_mae_meV"]
                del d1_res

            # --- DOMAIN D4 (Paired `0.01-0.03 A` Phonon & Voigt Twins on Conservative `-dE/du` + Cauchy-Born Work!) ---
            n_d4 = max(1, B_cur // 4)
            p_d4, _ = torch.sort(torch.randperm(B_cur, device=device)[:n_d4])
            remap_d4 = torch.full((B_cur,), -1, dtype=torch.long, device=device)
            remap_d4[p_d4] = torch.arange(n_d4, dtype=torch.long, device=device)
            b_d4_raw = remap_d4.index_select(0, micro_b["batch"])
            m_d4 = b_d4_raw >= 0
            if bool(m_d4.any()):
                sp_4 = micro_b["species"][m_d4]
                f0_4 = rel_u["frac_relaxed"].detach()[m_d4]
                c0_4 = rel_u["cell_relaxed"].detach().index_select(0, p_d4)
                b_4 = b_d4_raw[m_d4]
                tw_4 = build_paired_phonon_and_voigt_twins(sp_4, f0_4, c0_4, b_4)
                _, f4_0, s4_0 = eval_teacher_mp_gauge_batch(thermo_helper, delta_mu_gpu, sp_4, f0_4, c0_4, b_4)
                _, f4_d, s4_d = eval_teacher_mp_gauge_batch(
                    thermo_helper, delta_mu_gpu, sp_4, tw_4["frac_delta"], tw_4["cell_delta"], b_4
                )
                out4_0 = student.pes_model.forward_conservative(
                    sp_4, f0_4, c0_4, b_4, enable_dft_corrector=False, create_graph=True
                )
                out4_d = student.pes_model.forward_conservative(
                    sp_4, tw_4["frac_delta"], tw_4["cell_delta"], b_4, enable_dft_corrector=False, create_graph=True
                )
                l_fd_hess, fd_m = paired_finite_difference_hessian_loss(
                    out4_0["forces_cons"],
                    out4_d["forces_cons"],
                    f4_0,
                    f4_d,
                    out4_0["stress_cons"],
                    out4_d["stress_cons"],
                    s4_0,
                    s4_d,
                    tw_4["du_rms_b"],
                    tw_4["deps_frob_b"],
                    b_4,
                )
                l_work = cauchy_born_trapezoidal_work_loss(
                    out4_0["energy_per_atom"],
                    out4_d["energy_per_atom"],
                    out4_0["forces_cons"],
                    out4_d["forces_cons"],
                    out4_0["stress_cons"],
                    out4_d["stress_cons"],
                    f0_4,
                    tw_4["frac_delta"],
                    c0_4,
                    tw_4["cell_delta"],
                    b_4,
                )
                step_log["k_srme_p"] = fd_m["k_phonon_srme_proxy"]
                _accum_pes_grads_immediately(
                    float(l_cfg.get("w_work_consistency", 0.25)) * l_work,
                    float(l_cfg.get("w_fd_hess", 0.35)) * l_fd_hess,
                    g2_acc,
                    g3_acc,
                )
                del out4_0, out4_d, l_fd_hess, l_work

            # --- FLOW + BRIDGES GRAPH (Stage P2 `joint_mtl` only, sequentialized per-term so only 1 graph lives in VRAM!) ---
            if stage_mode == "joint_mtl":
                flow_res = flow_loss_fn(
                    micro_student=micro_proxy,
                    micro_batch=micro_b,
                    stage=2,
                    return_hidden_step1=False,
                )
                f_mid_det = flow_res["f_mid"].detach()
                c_mid_det = flow_res["c_mid"].detach()
                raw_sec_s1 = flow_res.get("secant_s1")
                sec_s1_det = (
                    {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in raw_sec_s1.items()}
                    if isinstance(raw_sec_s1, dict)
                    else None
                )
                total_flow_scalar = float(flow_res["loss"].detach().item())
                rmsd_k2_scalar = float(flow_res["final_micro_rmsd_A"].item())
                _accum_flow_and_bridge_grads_immediately(flow_res["loss"], g1_acc)
                del flow_res

                if enable_mac_fb:
                    l_mac_br = float(l_cfg.get("w_macro_bridge_flow", 0.35)) * compute_macro_bridge_chord_loss(
                        student=student, raw_bg=bg, max_sub_graphs=max(4, B_cur // 2)
                    )
                    total_flow_scalar += float(l_mac_br.detach().item())
                    _accum_flow_and_bridge_grads_immediately(l_mac_br, g1_acc)
                    del l_mac_br

                if unfreeze_micro:
                    l_thermo, _ = aux_criterion.forward_terminal_thermo_subbatch(
                        micro_student=micro_proxy,
                        micro_batch=micro_b,
                        f_mid=f_mid_det,
                        c_mid=c_mid_det,
                        step=global_step,
                        secant_state=sec_s1_det,
                    )
                    total_flow_scalar += float(l_thermo.detach().item())
                    _accum_flow_and_bridge_grads_immediately(l_thermo, g1_acc)
                    del l_thermo

                del f_mid_det, c_mid_det, sec_s1_det
                step_log["loss_flow"] = total_flow_scalar
                step_log["rmsd_k2"] = rmsd_k2_scalar

        if stage_mode == "joint_mtl" and g1_acc is not None and g2_acc is not None and g3_acc is not None:
            g_mat = sync_flat_grad_matrix_ddp(torch.stack([g1_acc, g2_acc, g3_acc], dim=0), world_size=world_size)
            g_pes_final, pc_m = anchored_symmetric_pcgrad_step(
                g1_flow=g_mat[0],
                g2_ene=g_mat[1],
                g3_fstr=g_mat[2],
                ema_norms=pcgrad_ema_norms,
                w_ene=float(l_cfg.get("pcgrad_w_ene", 0.35)),
                w_fstr=float(l_cfg.get("pcgrad_w_fstr", 0.50)),
            )
            assign_flattened_grads_(pes_shared_params, g_pes_final)
            other_params = dft_corr_params + bridge_and_flow_params
            for _p in other_params:
                if _p.grad is not None and not _p.grad.is_contiguous():
                    _p.grad = _p.grad.contiguous()
            t21.sync_gradients_all_ranks(other_params, world_size=world_size)
            step_log.update(pc_m)
        else:
            for _p in all_trainable_params:
                if _p.grad is not None and not _p.grad.is_contiguous():
                    _p.grad = _p.grad.contiguous()
            t21.sync_gradients_all_ranks(all_trainable_params, world_size=world_size)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=grad_clip).item())
        optimizer.step()
        scheduler.step()
        global_step += 1

        update_v50_ema_module(ema_cascade.pes_model, student.pes_model, decay=ema_decay_pes)
        if stage_mode == "joint_mtl":
            update_v50_ema_module(ema_cascade.micro_model, student.micro_model, decay=ema_decay_flow)
            update_v50_ema_module(ema_cascade.macro_bridge, student.macro_bridge, decay=ema_decay_flow)
            update_v50_ema_module(ema_cascade.micro_bridge, student.micro_bridge, decay=ema_decay_flow)

            if is_root and swa_micro_model is not None and global_step > cooldown_start and (
                (global_step - cooldown_start) % 100 == 0 or global_step == total_planned_steps
            ):
                swa_n_models = t57.update_v40_operator_swa(
                    swa_model=swa_micro_model,
                    source_model=ema_cascade.micro_model,
                    swa_n=swa_n_models,
                    swa_dw_sum_cpu=swa_dw_sum_cpu,
                    swa_full_sum_cpu=swa_full_sum_cpu,
                )

        if is_root and (global_step == 1 or global_step % log_every == 0):
            dt_ms = (time.perf_counter() - t_s0) * 1000.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            print(
                f"[V5.0 ({stage_mode}) Step {global_step:5d}/{max_steps}] "
                f"E_MAE={step_log.get('e_mae_meV', 0.0):.2f}meV | "
                f"F_dir={step_log.get('f_dir_mae_meV_A', 0.0):.1f}meV/A (cos={step_log.get('f_dir_cos', 0.0):.3f}) | "
                f"fl={step_log.get('loss_flow', 0.0):.4f} | grad={grad_norm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        need_periodic_save = (
            global_step % latest_every == 0
            or global_step % save_every == 0
            or global_step in milestone_steps
            or global_step == max_steps
        )
        # Save `latest.pt` BEFORE `evaluate_v50_dual_validation` so progress is atomically persisted immediately!
        if is_root and (not args.no_save) and need_periodic_save:
            save_v50_checkpoint(
                out_dir / "latest.pt",
                student=student,
                ema_cascade=ema_cascade,
                optimizer=optimizer,
                scheduler=scheduler,
                pcgrad_ema_norms=pcgrad_ema_norms,
                step=global_step,
                best_sel_dual=best_sel_dual,
                cfg=cfg,
                swa_micro_model=swa_micro_model,
                swa_n_models=swa_n_models,
                export_full_bundle=False,
            )

        ran_val = False
        if is_root and (not args.no_val) and val_loader is not None and (
            global_step % val_every == 0 or global_step in milestone_steps or global_step == max_steps
        ):
            ran_val = True
            v_m = evaluate_v50_dual_validation(
                ema_cascade=ema_cascade,
                val_loader=val_loader,
                thermo_helper=thermo_helper,
                delta_mu_89_gpu=delta_mu_gpu,
                val_sidecar=val_sidecar,
                device=device,
            )
            cur_sel = float(v_m["val_sel_v50_dual"])
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, **v_m}) + "\n")
                if cur_sel > best_sel_dual:
                    best_sel_dual = cur_sel
                    save_v50_checkpoint(
                        out_dir / "best.pt",
                        student=student,
                        ema_cascade=ema_cascade,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        pcgrad_ema_norms=pcgrad_ema_norms,
                        step=global_step,
                        best_sel_dual=best_sel_dual,
                        cfg=cfg,
                        swa_micro_model=swa_micro_model,
                        swa_n_models=swa_n_models,
                        export_full_bundle=True,
                    )
            print(
                f"  >> [V5.0 Dual-Val @ Step {global_step}] RMSD={v_m['val_rmsd_dft_mean_A']:.5f} A | "
                f"E_Teach={v_m['val_e_mae_vs_teacher_meV']:.2f} meV | E_DFT={v_m['val_e_mae_vs_dft_on_meV']:.2f} meV | "
                f"F_ph={v_m['val_f_mae_phonon_meV_A']:.2f} meV/A | SelDual={cur_sel:.5f} (best={best_sel_dual:.5f})",
                flush=True,
            )

        if is_root and (not args.no_save) and need_periodic_save:
            if ran_val or global_step == max_steps:
                save_v50_checkpoint(
                    out_dir / "latest.pt",
                    student=student,
                    ema_cascade=ema_cascade,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    pcgrad_ema_norms=pcgrad_ema_norms,
                    step=global_step,
                    best_sel_dual=best_sel_dual,
                    cfg=cfg,
                    swa_micro_model=swa_micro_model,
                    swa_n_models=swa_n_models,
                    export_full_bundle=(global_step == max_steps),
                )
            if global_step in milestone_steps:
                save_v50_checkpoint(
                    out_dir / f"step_{global_step:06d}.pt",
                    student=student,
                    ema_cascade=ema_cascade,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    pcgrad_ema_norms=pcgrad_ema_norms,
                    step=global_step,
                    best_sel_dual=best_sel_dual,
                    cfg=cfg,
                    swa_micro_model=swa_micro_model,
                    swa_n_models=swa_n_models,
                    export_full_bundle=True,
                )

        if dist.is_available() and dist.is_initialized():
            if cpu_pg is not None:
                dist.barrier(group=cpu_pg)
            else:
                dist.barrier()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
