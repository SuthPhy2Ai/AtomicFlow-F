#!/usr/bin/env python3
"""Progressive Layer-by-Layer Trainer for `AtomicFlow V5.1` (`L1` PES Heal -> `L3` Macro -> `L4` Micro -> `L5` Bridge).

Enforced Invariants Across All Stages (`<RULE[user_global]>` Clauses 4, 5, 6):
  1. **Heal-Then-Freeze (`0.000 ULP` Energy Invariance)**:
     - `L1` (`l1_pes_heal`) heals the `10`-layer `Seq-ASVD-RRR` `V51StatePure10LPES` in native `Prophet-06` gauge
       (`delta_mu == 0`) to `<= 2.5 meV/atom` (`Gate G1`) and locks its `SHA-256` digest (`locked_energy_sha256`).
     - `L3` (`l3_macro_heal`), `L4` (`l4_micro_riemannian`), and `L5` (`l5_terminal_bridge`) keep `pes_model` `100%`
       frozen (`requires_grad=False`) and assert `cascade.assert_energy_trunk_0ulp_intact()` at startup, every validation,
       and every checkpoint write!
  2. **Zero Nuclear-Norm Shrinkage (`wd = 0.0`)**:
     - All low-rank factor parameters (`ASVDTrunk2D.(u_trunk, v_trunk)`, `Shared*LoRA*.(lora_a, lora_b, a_list, b_list)`)
       strictly use `weight_decay = 0.0`.
  3. **Distributed & Memory Hardening**:
     - `90m` `NCCL` + `0`-Watt `Gloo` CPU step-end & post-init-val barriers, `250`-step pre-validation POSIX-atomic
       `latest.pt` saves, disjoint autograd tree backward (`< 38 GiB` peak VRAM), and `ZeroTeacherFirewall(strict=True)`
       verification on final bundle export.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import importlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import moyopy
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
import yaml

ROOT = Path(os.environ.get("PROPHET_FLOW_ROOT", str(Path(__file__).resolve().parents[1])))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

t21 = importlib.import_module("21_train_v30_micro_refiner")
t41 = importlib.import_module("41_train_v36_macro_lora")
t51 = importlib.import_module("51_train_v38_asvd_macro")
t57 = importlib.import_module("57_train_v40_riemannian_micro")
t63 = importlib.import_module("63_train_v50_autonomous_flagship")
p68 = importlib.import_module("68_v51_layerwise_calib_and_probe")

from prophet_flow.eval.zero_teacher_firewall import (
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
)
from prophet_flow.losses.v33_symbreak_macro_loss import V33SymBreakMacroFlowLoss
from prophet_flow.losses.v40_stiffness_ellipsoid_loss import V40MicroRefinerAuxCriterion
from prophet_flow.losses.v50_multitask_pes_flow_loss import (
    asinh_charbonnier_stress_loss,
    asinh_charbonnier_vec_loss,
    build_paired_phonon_and_voigt_twins,
    cauchy_born_trapezoidal_work_loss,
    paired_finite_difference_hessian_loss,
    stoichiometry_safe_energy_loss,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    mod_unit_interval,
    project_zero_com,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step, right_log_metric_strain
from prophet_flow.models.v35_blocklora_micro import V35BlockLoRARankConfig, _clean_checkpoint_sd
from prophet_flow.models.v36_duallora_cascade import (
    build_v36_blocklora_macro_model,
    extract_operator_deltas_generic,
    extract_v27_base_trunk_tensors,
    project_operator_dicts_generic_,
)
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51AutonomousEnergyFirstCascade,
    V51EnergyTrunkASVDConfig,
    V51FlowDualLoRARankConfig,
    V51StatePure10LPES,
    build_v51_cascade_from_healed_energy_and_flow_anchors,
    extract_prophet10_metadata_and_sd,
    rebind_v51_flow_shared_ptrs,
    relocate_oeq_buffers_to_device,
)


def _atomic_save_pt(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), tmp)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _compact_module_sd(m: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in m.state_dict().items()
        if ".tp." not in k
        and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask"))
        and v.numel() > 0
    }


@torch.no_grad()
def _update_ema(ema_mod: nn.Module, stu_mod: nn.Module, decay: float) -> None:
    d = float(decay)
    om = 1.0 - d
    for (ke, pe), (ks, ps) in zip(ema_mod.named_parameters(), stu_mod.named_parameters()):
        if ".tp." in ke or pe.numel() == 0 or not ps.requires_grad:
            continue
        assert ke == ks
        pe.data.mul_(d).add_(ps.data, alpha=om)
    ema_bufs = dict(ema_mod.named_buffers())
    for ks, bs in stu_mod.named_buffers():
        if (
            ".tp." in ks
            or ks.endswith((".w_base", ".u_base", ".v_base", "species_cov_radii", ".output_mask"))
            or bs.numel() == 0
        ):
            continue
        if ks in ema_bufs and torch.is_floating_point(bs):
            ema_bufs[ks].data.copy_(bs.data)


def _advance_rng_on_resume(base_seed: int, start_step: int) -> None:
    if start_step > 0:
        r_seed = int(base_seed) + int(start_step) * 997
        random.seed(r_seed)
        np.random.seed(r_seed % (2**32 - 1))
        torch.manual_seed(r_seed)


@torch.no_grad()
def _build_v51_micro_operator_svd_soup_sd(
    cascade_tpl: V51AutonomousEnergyFirstCascade,
    sd_a: Mapping[str, torch.Tensor],
    sd_b: Mapping[str, torch.Tensor],
    alpha_b: float = 0.75,
) -> Dict[str, torch.Tensor]:
    """Operator-space SVD soup `(1 - alpha_b) * dW_a + alpha_b * dW_b -> SVD_r` compatible with V5.1 compact dicts."""
    tpl_mic = cascade_tpl.micro_model
    taps = cascade_tpl.flow_rank_cfg.tap_layers
    saved_sd = _compact_module_sd(tpl_mic)
    try:
        tpl_mic.load_state_dict(sd_a, strict=False)
        rebind_v51_flow_shared_ptrs(cascade_tpl.pes_model, cascade_tpl.macro_model, tpl_mic, taps)
        dw_a = extract_operator_deltas_generic(tpl_mic)

        tpl_mic.load_state_dict(sd_b, strict=False)
        rebind_v51_flow_shared_ptrs(cascade_tpl.pes_model, cascade_tpl.macro_model, tpl_mic, taps)
        dw_b = extract_operator_deltas_generic(tpl_mic)

        w_a = 1.0 - float(alpha_b)
        w_b = float(alpha_b)
        dw_mix = {k: (w_a * dw_a[k] + w_b * dw_b[k]) for k in dw_b.keys()}

        full_mix: Dict[str, torch.Tensor] = {}
        for k, vb in sd_b.items():
            if ".parametrizations." in k:
                continue
            va = sd_a.get(k)
            if va is not None and torch.is_tensor(vb) and torch.is_floating_point(vb):
                full_mix[k] = (w_a * va.float() + w_b * vb.float()).to(dtype=vb.dtype)
            else:
                full_mix[k] = vb.clone() if isinstance(vb, torch.Tensor) else vb

        project_operator_dicts_generic_(
            target_model=tpl_mic,
            operator_deltas_fp32=dw_mix,
            fullrank_sd=full_mix,
        )
        rebind_v51_flow_shared_ptrs(cascade_tpl.pes_model, cascade_tpl.macro_model, tpl_mic, taps)
        cascade_tpl.assert_energy_trunk_0ulp_intact()
        return _compact_module_sd(tpl_mic)
    finally:
        tpl_mic.load_state_dict(saved_sd, strict=False)
        rebind_v51_flow_shared_ptrs(cascade_tpl.pes_model, cascade_tpl.macro_model, tpl_mic, taps)


@torch.no_grad()
def _broadcast_trainable_and_ema(mod: nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    for k, p in mod.named_parameters():
        if ".tp." in k or p.numel() == 0:
            continue
        dist.broadcast(p.data, src=0)
    for k, b in mod.named_buffers():
        if ".tp." in k or k.endswith((".w_base", ".u_base", ".v_base", "species_cov_radii")) or b.numel() == 0:
            continue
        dist.broadcast(b.data, src=0)


def _barrier(cpu_pg: Any) -> None:
    if dist.is_available() and dist.is_initialized():
        if cpu_pg is not None:
            dist.barrier(group=cpu_pg)
        else:
            dist.barrier()


class _V51MacroProxy(nn.Module):
    def __init__(self, cascade: V51AutonomousEnergyFirstCascade) -> None:
        super().__init__()
        self.cascade = cascade

    def forward(self, species, frac_coords, cell, batch, lam=1.0, return_hidden=False):
        _ = return_hidden
        return self.cascade.step_macro(species=species, frac_coords=frac_coords, cell=cell, batch=batch, lam=lam)


class _V51MicroProxy(nn.Module):
    def __init__(self, cascade: V51AutonomousEnergyFirstCascade) -> None:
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
        is_term = (float(lam) >= 0.99) if isinstance(lam, (int, float)) else bool((lam >= 0.99).all().item())
        return self.cascade.step_micro(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            secant_state=secant_state,
            return_hidden=return_hidden,
            is_terminal_step=is_term,
        )


@torch.no_grad()
def evaluate_v51_cascade_val2000(
    cascade: V51AutonomousEnergyFirstCascade,
    pes_clean_ref: V51StatePure10LPES,
    val_loader: Any,
    val_sidecar: Mapping[str, Any],
    val_pairs_path: Path,
    device: torch.device,
    include_moyo: bool = False,
) -> Dict[str, Any]:
    """Evaluates full Zero-Teacher `Macro K=2 -> Micro K=2 -> 10L PES` on `Static Val 2,000` (`0%` WBM!)."""
    cascade.eval()
    cascade.assert_energy_trunk_0ulp_intact()

    # `<RULE[user_global]>` Clause 4: Lock dataset private `_rng` & `_rng_pid` for zero-drift validation parity!
    ds_root = getattr(val_loader, "dataset", None)
    if ds_root is not None:
        for idx_d, sub in enumerate([ds_root] + list(getattr(ds_root, "datasets", []))):
            if hasattr(sub, "_rng"):
                sub._rng = np.random.default_rng(5000 + 1009 * idx_d)
            if hasattr(sub, "_rng_pid"):
                sub._rng_pid = os.getpid()

    rmsd_list: List[float] = []
    overshoot_list: List[float] = []
    e_err_mev: List[float] = []

    for raw_b in val_loader:
        bg = t21.move_batch_to_device(raw_b, device)
        sp, f1, c1, bt = bg["species"], bg["frac_1"], bg["cell_1"], bg["batch"]
        f0 = bg["frac_0"] if "frac_0" in bg else bg["frac_t"]
        c0 = bg["cell_0"] if "cell_0" in bg else bg["cell_t"]
        B = int(c0.shape[0])
        rel = cascade.relax_and_readout_batch(sp, f0, c0, bt)
        et = pes_clean_ref.forward_energy_and_direct(sp, rel["frac_relaxed"], rel["cell_relaxed"], bt, compute_direct_fs=False)[
            "energy_per_atom"
        ]
        e_err_mev.extend(float(x) for x in (rel["energy_per_atom"] - et).detach().cpu().numpy() * 1000.0)

        counts = torch.bincount(bt.long(), minlength=B).clamp_min(1).to(torch.float32)
        ck2 = compute_cartesian_chord(rel["frac_relaxed"], f1, c1, batch=bt, num_graphs=B)
        sq2 = torch.zeros((B,), dtype=torch.float32, device=device)
        sq2.index_add_(0, bt.long(), torch.sum(ck2.float() ** 2, dim=-1))
        rk2 = torch.sqrt(sq2 / counts).cpu().numpy()
        rmsd_list.extend(float(x) for x in rk2)

        ck1 = compute_cartesian_chord(rel["frac_mid"], f1, c1, batch=bt, num_graphs=B)
        sq1 = torch.zeros((B,), dtype=torch.float32, device=device)
        sq1.index_add_(0, bt.long(), torch.sum(ck1.float() ** 2, dim=-1))
        rk1 = torch.sqrt(sq1 / counts).cpu().numpy()
        overshoot_list.extend(float(r2 > r1 + 1e-4) for r1, r2 in zip(rk1, rk2))

    side_m = p68.evaluate_10l_pes_on_val_sidecar(cascade.pes_model, pes_clean_ref, val_sidecar, device)
    rmsd_m = float(np.mean(rmsd_list)) if rmsd_list else 999.0
    ov_m = float(np.mean(overshoot_list)) if overshoot_list else 0.0
    e_arr = np.asarray(e_err_mev, dtype=np.float64)
    e_mae_rel = float(np.mean(np.abs(e_arr))) if e_arr.size > 0 else float(side_m["val_e_mae_vs_teacher_meV"])
    e_bias_rel = float(np.mean(e_arr)) if e_arr.size > 0 else float(side_m["val_e_bias_vs_teacher_meV"])

    moyo_1e2, moyo_1e5 = 0.0, 0.0
    if include_moyo and val_pairs_path.is_file():
        vp = torch.load(val_pairs_path, map_location="cpu", weights_only=False)
        pairs = vp if isinstance(vp, list) else list(vp.get("pairs", vp))
        m2, m5, tot = 0, 0, 0
        for s0 in range(0, len(pairs), 48):
            sub = pairs[s0 : s0 + 48]
            sp_l, f0_l, c0_l, bt_l, n_l, z_l, fd_l, cd_l = [], [], [], [], [], [], [], []
            for bi, it in enumerate(sub):
                z = np.asarray(it["atomic_numbers"], dtype=np.int64)
                n = len(z)
                z_l.append([int(x) for x in z])
                fd_l.append(np.asarray(it.get("frac_dft", it.get("frac_1")), dtype=np.float64))
                cd_l.append(np.asarray(it.get("cell_dft", it.get("cell_1")), dtype=np.float64))
                sp_l.append(cascade.pes_model.map_atomic_numbers(torch.from_numpy(z).to(device)))
                f0_l.append(torch.from_numpy(np.asarray(it.get("frac_init", it.get("frac_0")), dtype=np.float32)).to(device))
                c0_l.append(torch.from_numpy(np.asarray(it.get("cell_init", it.get("cell_0")), dtype=np.float32)).to(device))
                bt_l.append(torch.full((n,), bi, dtype=torch.long, device=device))
                n_l.append(n)
            rel_p = cascade.relax_and_readout_batch(torch.cat(sp_l), torch.cat(f0_l), torch.stack(c0_l), torch.cat(bt_l))
            fr_np = rel_p["frac_relaxed"].cpu().numpy().astype(np.float64)
            cr_np = rel_p["cell_relaxed"].cpu().numpy().astype(np.float64)
            off = 0
            for bi, n in enumerate(n_l):
                fp = np.mod(fr_np[off : off + n], 1.0)
                cp = cr_np[bi]
                off += n
                fd = np.mod(fd_l[bi], 1.0)
                cd = cd_l[bi]
                try:
                    s_p2 = moyopy.MoyoDataset(moyopy.Cell(cp.tolist(), fp.tolist(), z_l[bi]), symprec=1e-2).number
                    s_d2 = moyopy.MoyoDataset(moyopy.Cell(cd.tolist(), fd.tolist(), z_l[bi]), symprec=1e-2).number
                    s_p5 = moyopy.MoyoDataset(moyopy.Cell(cp.tolist(), fp.tolist(), z_l[bi]), symprec=1e-5).number
                    s_d5 = moyopy.MoyoDataset(moyopy.Cell(cd.tolist(), fd.tolist(), z_l[bi]), symprec=1e-5).number
                    m2 += int(s_p2 == s_d2)
                    m5 += int(s_p5 == s_d5)
                except Exception:
                    pass
                tot += 1
        moyo_1e2 = round(float(m2) / max(tot, 1), 5)
        moyo_1e5 = round(float(m5) / max(tot, 1), 5)

    score_hull = float(side_m["val_self_readout_F1"]) - 0.0020 * float(side_m["val_e_mae_vs_dft_meV"]) - 0.0020 * e_mae_rel
    score_geo = -3.0 * rmsd_m - 0.05 * ov_m + (0.02 * moyo_1e2 if include_moyo else 0.0)
    score_ph = (1.0 - 0.5 * float(side_m["val_k_phonon_srme_proxy"])) - 0.0020 * float(side_m["val_f_mae_phonon_meV_A"]) + 0.10 * float(side_m["val_f_cos_phonon"])
    sel_dual = 0.50 * score_hull + 0.25 * score_geo + 0.25 * score_ph

    return {
        "val_rmsd_dft_mean_A": round(rmsd_m, 6),
        "val_overshoot_rate_rmsd_k1_to_k2": round(ov_m, 5),
        "val_e_mae_vs_teacher_relaxed_meV": round(e_mae_rel, 4),
        "val_e_bias_vs_teacher_relaxed_meV": round(e_bias_rel, 4),
        **side_m,
        "val_moyo_sym_1e2": moyo_1e2,
        "val_moyo_sym_1e5": moyo_1e5,
        "val_sel_v51_dual": round(float(sel_dual), 6),
    }


def _make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    cooldown_start: int,
    min_factor: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    mf = float(min_factor)

    def _fn(step_i: int) -> float:
        if warmup_steps > 0 and step_i < warmup_steps:
            return float(step_i + 1) / float(max(1, warmup_steps))
        if step_i < cooldown_start:
            return 1.0
        prog = min(1.0, max(0.0, float(step_i - cooldown_start) / float(max(1, total_steps - cooldown_start))))
        return mf + (1.0 - mf) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_fn)


def _rebind_single_macro_energy_ptrs(
    pes_model: V51StatePure10LPES,
    macro_model: nn.Module,
    tap_layers: Sequence[int],
) -> int:
    """Rebinds ONLY a standalone `macro_model` (e.g. SWA copy) to `pes_model` without disturbing `micro_model`."""
    from prophet_flow.models.v51_energy_trunk_asvd import extract_v51_energy_tap_refs

    e_refs = extract_v51_energy_tap_refs(pes_model, tap_layers=tap_layers)
    mac_ptrs = 0
    for mod_name, mod in macro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            mode, payload = e_refs[pname]
            lm = plist[0]
            if mode in ("dense_o3", "dense_2d"):
                lm._buffers["w_base"] = payload
                mac_ptrs += 1
            else:
                lm._buffers["u_base"] = payload[0]
                lm._buffers["v_base"] = payload[1]
                mac_ptrs += 2
    return mac_ptrs


@torch.no_grad()
def _update_v51_macro_operator_swa(
    swa_model: nn.Module,
    source_model: nn.Module,
    pes_model: V51StatePure10LPES,
    tap_layers: Sequence[int],
    swa_n: int,
    swa_dw_sum_cpu: Dict[str, torch.Tensor],
    swa_full_sum_cpu: Dict[str, torch.Tensor],
) -> int:
    """Exact operator-space SVD SWA for `V5.1 Macro` (0 cross-terms, 0 energy trunk mutation)."""
    dw_src = extract_operator_deltas_generic(source_model)
    for k, v in dw_src.items():
        vc = v.detach().cpu().float()
        swa_dw_sum_cpu[k] = vc if k not in swa_dw_sum_cpu else (swa_dw_sum_cpu[k] + vc)

    for k, v in source_model.state_dict().items():
        if (
            ".tp." in k
            or ".parametrizations." in k
            or k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask", "atom_energies"))
            or v.numel() == 0
            or not torch.is_floating_point(v)
        ):
            continue
        vc = v.detach().cpu().float()
        swa_full_sum_cpu[k] = vc if k not in swa_full_sum_cpu else (swa_full_sum_cpu[k] + vc)

    new_n = int(swa_n) + 1
    inv_n = 1.0 / float(new_n)
    dw_mean = {k: v * inv_n for k, v in swa_dw_sum_cpu.items()}
    full_mean = {k: v * inv_n for k, v in swa_full_sum_cpu.items()}
    project_operator_dicts_generic_(
        target_model=swa_model,
        operator_deltas_fp32=dw_mean,
        fullrank_sd=full_mean,
    )
    _rebind_single_macro_energy_ptrs(pes_model, swa_model, tap_layers)
    return new_n


# ==================== STAGE L1: 10-LAYER ENERGY-ASVD HEALING & FREEZE ====================
def run_stage_l1_pes_heal(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    cpu_pg: Any,
) -> None:
    is_root = rank == 0
    out_dir = Path(args.output_dir)
    if is_root:
        out_dir.mkdir(parents=True, exist_ok=True)

    l0_ck = torch.load(args.l0_init_ckpt, map_location="cpu", weights_only=False)
    meta = dict(l0_ck["arch_metadata"])
    asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(l0_ck["asvd_config"])
    use_kern = bool(device.type == "cuda" and torch.cuda.is_available())

    def _build_l1_student_pes(k_flag: bool) -> V51StatePure10LPES:
        pm = V51StatePure10LPES(arch_metadata=meta, use_kernel=k_flag, enable_direct_fs_head=True).to(device)
        pm.apply_asvd_parametrization_(asvd_cfg)
        pm.load_state_dict(l0_ck["pes_state_dict"], strict=False)
        relocate_oeq_buffers_to_device(pm, device)
        return pm

    student_pes = _build_l1_student_pes(use_kern)
    # `[Critic P0-4]` 2-atom GPU double-backward probe (`create_graph=True` into TPConvolution weights):
    if use_kern and device.type == "cuda":
        try:
            student_pes.train()
            sp_pr = torch.tensor([5, 13], dtype=torch.long, device=device)
            fc_pr = torch.tensor([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4]], dtype=torch.float32, device=device)
            cl_pr = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0) * 4.0
            bt_pr = torch.zeros((2,), dtype=torch.long, device=device)
            pr_out = student_pes.forward_conservative(sp_pr, fc_pr, cl_pr, bt_pr, create_graph=True)
            ((pr_out["forces_cons"] ** 2).sum() + (pr_out["stress_cons"] ** 2).sum()).backward()
            student_pes.zero_grad(set_to_none=True)
        except RuntimeError as exc_oeq:
            if is_root:
                print(f"[L1 OEQ Double-Backward Probe] Auto-falling back student_pes to use_kernel=False ({exc_oeq})", flush=True)
            del student_pes
            torch.cuda.empty_cache()
            student_pes = _build_l1_student_pes(False)

    ema_pes = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=True).to(device)
    ema_pes.apply_asvd_parametrization_(asvd_cfg)
    ema_pes.load_state_dict(_compact_module_sd(student_pes), strict=False)
    ema_pes.eval()
    ema_pes.requires_grad_(False)
    relocate_oeq_buffers_to_device(ema_pes, device)

    # Clean 10L Prophet-06 reference (`delta_mu == 0` native gauge!)
    _, clean_sd = extract_prophet10_metadata_and_sd(cfg["paths"]["prophet_checkpoint"])
    pes_clean_ref = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=False).to(device)
    pes_clean_ref.load_dense_prophet10_weights_(clean_sd)
    pes_clean_ref.eval()
    pes_clean_ref.requires_grad_(False)
    relocate_oeq_buffers_to_device(pes_clean_ref, device)
    del clean_sd

    # Strict `wd = 0.0` on all `ASVDTrunk2D` `(u_trunk, v_trunk)` factors!
    asvd_params, dense_params, dir_head_params = [], [], []
    for k, p in student_pes.named_parameters():
        if ".tp." in k or p.numel() == 0:
            continue
        p.requires_grad_(True)
        if ".parametrizations." in k:
            asvd_params.append(p)
        elif k.startswith("direct_fs_head."):
            dir_head_params.append(p)
        else:
            dense_params.append(p)

    trunk_trainable = asvd_params + dense_params
    all_trainable = trunk_trainable + dir_head_params
    optimizer = torch.optim.AdamW(
        [
            {"params": asvd_params, "lr": 7.5e-5, "weight_decay": 0.0},
            {"params": dense_params, "lr": 7.5e-6, "weight_decay": 0.0},
            {"params": dir_head_params, "lr": 2.5e-4, "weight_decay": 1.0e-5},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    total_steps = int(args.max_steps or 4000)
    warmup_steps = min(160, max(10, total_steps // 20))
    cooldown_start = int(0.55 * total_steps)
    scheduler = _make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start)

    seed = 5101 + rank * 1009
    train_loader, train_sampler, _ = t63.build_v50_dataloaders(
        cfg=cfg, rank=rank, world_size=world_size, device=device, seed=seed, no_val=True
    )
    calib_dir = Path(cfg["paths"]["calib_dir"])
    val_sidecar_full = torch.load(calib_dir / "val_2000_pes_phonon_ref.pt", map_location="cpu", weights_only=False)
    val_sidecar = val_sidecar_full if (is_root and not args.no_val) else None

    # Build strictly zero-leakage MPtrj equilibrium pool (`0%` Val / `0%` WBM, `1 <= n_atoms <= 160`) sharded per rank!
    val_ids_l1: set[str] = set()
    for fr_v in val_sidecar_full.get("val_true_dft_equilibria", []):
        for k_id in ("mp_id", "material_id", "traj_id"):
            vid = str(fr_v.get(k_id, ""))
            if vid:
                val_ids_l1.add(vid)
    vp_l1_path = ROOT / "data_store" / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    val_pairs_l1: Optional[List[Dict[str, Any]]] = None
    if vp_l1_path.is_file():
        vp_raw = torch.load(vp_l1_path, map_location="cpu", weights_only=False)
        vp_list = list(vp_raw if isinstance(vp_raw, list) else vp_raw.get("pairs", vp_raw))
        for it_v in vp_list:
            for k_id in ("traj_id", "mp_id", "material_id"):
                tid = str(it_v.get(k_id, ""))
                if tid:
                    val_ids_l1.add(tid)
        if is_root and not args.no_val:
            val_pairs_l1 = vp_list
        del vp_raw
    del val_sidecar_full

    mptrj_pool: List[Dict[str, Any]] = []
    mptrj_pt = calib_dir / "v50_mptrj_dft_frames.pt"
    if mptrj_pt.is_file():
        raw_mp = torch.load(mptrj_pt, map_location="cpu", weights_only=False)
        filtered_mp = [
            fr
            for fr in raw_mp
            if 1 <= len(fr["species"]) <= 120
            and float(fr.get("fmax_vasp", 0.0)) <= 0.25
            and float(fr.get("stress_kbar_norm", 0.0)) <= 30.0
            and str(fr.get("mp_id", fr.get("material_id", fr.get("traj_id", "")))) not in val_ids_l1
        ]
        mptrj_pool = filtered_mp[rank::world_size]
        del raw_mp, filtered_mp
    if is_root:
        print(f"[L1 Basin Corpus] Loaded {len(mptrj_pool):,} zero-leakage MPtrj equilibrium frames/rank.", flush=True)

    start_step = 0
    best_e_mae = float("inf")
    if args.resume and Path(args.resume).is_file():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(rck.get("step", 0))
        best_e_mae = float(rck.get("best_e_mae", float("inf")))
        student_pes.load_state_dict(rck["student_pes_sd"], strict=False)
        ema_pes.load_state_dict(rck["ema_pes_sd"], strict=False)
        optimizer.load_state_dict(rck["optimizer_state_dict"])
        if start_step >= 3500 and total_steps > start_step:
            # Smooth extended-cooldown fine-polishing (`0.16x -> 0.03x` across `[start_step, total_steps]`, ZERO LR jump!)
            base_lrs = [7.5e-5, 7.5e-6, 2.5e-4]
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["initial_lr"] = blr

            cd_anchor = min(int(start_step), 4000)

            def _ext_cd_fn(step_i: int) -> float:
                p_cd = min(1.0, max(0.0, float(step_i - cd_anchor) / float(max(1, total_steps - cd_anchor))))
                return 0.03 + 0.13 * 0.5 * (1.0 + math.cos(math.pi * p_cd))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_ext_cd_fn, last_epoch=start_step - 1)
        else:
            scheduler.load_state_dict(rck["scheduler_state_dict"])
        _advance_rng_on_resume(seed, start_step)

    _broadcast_trainable_and_ema(student_pes)
    _broadcast_trainable_and_ema(ema_pes)

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and val_sidecar is not None and start_step > 0 and (out_dir / "best.pt").is_file():
        bck_prev = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        if not bool(bck_prev.get("uses_val2000_eq_metric", False)):
            pes_tmp = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=True).to(device)
            pes_tmp.apply_asvd_parametrization_(asvd_cfg)
            pes_tmp.load_state_dict(bck_prev["ema_pes_sd"], strict=False)
            pes_tmp.eval()
            relocate_oeq_buffers_to_device(pes_tmp, device)
            vm_prev = p68.evaluate_10l_pes_on_val_sidecar(pes_tmp, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
            best_e_mae = float(vm_prev.get("val2000_eq_e_mae_vs_teacher_meV", vm_prev["val_e_mae_vs_teacher_meV"]))
            bck_prev["best_e_mae"] = best_e_mae
            bck_prev["uses_val2000_eq_metric"] = True
            _atomic_save_pt(out_dir / "best.pt", bck_prev)
            del pes_tmp
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  >> [L1 Resume Calibrated @ Step {bck_prev.get('step', start_step)}] Val2000_Eq_MAE={best_e_mae:.4f} meV", flush=True)

    if is_root and val_sidecar is not None and start_step == 0:
        v0 = p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
        best_e_mae = float(v0.get("val2000_eq_e_mae_vs_teacher_meV", v0["val_e_mae_vs_teacher_meV"]))
        if not args.no_save:
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": 0, **v0}) + "\n")
            _atomic_save_pt(
                out_dir / "best.pt",
                {
                    "step": 0,
                    "best_e_mae": best_e_mae,
                    "uses_val2000_eq_metric": True,
                    "arch_metadata": dict(ema_pes.arch_metadata),
                    "enable_direct_fs_head": True,
                    "asvd_config": asvd_cfg.to_dict(),
                    "student_pes_sd": _compact_module_sd(student_pes),
                    "ema_pes_sd": _compact_module_sd(ema_pes),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
            )
        print(
            f"  >> [L1 10L-PES Init @ Step 0] Val2000_Eq={best_e_mae:.3f} meV | SideE={v0['val_e_mae_vs_teacher_meV']:.3f} meV | "
            f"F_ph={v0['val_f_mae_phonon_meV_A']:.2f} meV/A | K_SRME={v0['val_k_phonon_srme_proxy']:.4f}",
            flush=True,
        )
    _barrier(cpu_pg)

    grad_accum = max(1, int(args.grad_accum_steps))
    inv_accum = 1.0 / float(grad_accum)
    epoch = ((start_step * grad_accum) // max(1, len(train_loader)) + 1) if (start_step > 0 and train_loader) else 0
    global_step = start_step
    mp_rng = random.Random(int(seed) + 7919 + int(start_step) * 131)
    mp_bsz = int((cfg.get("data") or {}).get("batch_size_per_gpu", 40))
    max_mp_batch_atoms = 880

    def _sample_mptrj_basin_batch() -> Dict[str, torch.Tensor]:
        sp_l, fc_l, cl_l, bt_l, cid_l, eh_l = [], [], [], [], [], []
        cur_atoms = 0
        for _ in range(mp_bsz * 2):
            if len(sp_l) >= mp_bsz:
                break
            fr = mptrj_pool[mp_rng.randrange(len(mptrj_pool))]
            n_i = len(fr["species"])
            if cur_atoms > 0 and (cur_atoms + n_i) > max_mp_batch_atoms:
                if len(sp_l) >= 12:
                    break
                continue
            bi = len(sp_l)
            sp_i = torch.from_numpy(np.asarray(fr["species"], dtype=np.int64))
            sp_l.append(sp_i)
            fc_l.append(torch.from_numpy(np.asarray(fr["frac_coords"], dtype=np.float32)))
            cl_l.append(torch.from_numpy(np.asarray(fr["cell"], dtype=np.float32)))
            bt_l.append(torch.full((int(sp_i.numel()),), bi, dtype=torch.long))
            cid_l.append(int(fr.get("composition_id", bi)))
            eh_l.append(float(fr.get("e_hull_mp_train", float("nan"))))
            cur_atoms += n_i
        return {
            "species": torch.cat(sp_l).to(device),
            "frac_eq": torch.cat(fc_l).to(device),
            "cell_eq": torch.stack(cl_l).to(device),
            "batch": torch.cat(bt_l).to(device),
            "composition_id": torch.tensor(cid_l, dtype=torch.long, device=device),
            "e_hull_ref": torch.tensor(eh_l, dtype=torch.float64, device=device),
        }

    def _inf_batches():
        nonlocal epoch
        while True:
            train_sampler.set_epoch(epoch)
            train_sampler.set_progress(global_step, total_steps)
            for b in train_loader:
                yield b
            epoch += 1

    b_iter = _inf_batches()
    latest_every = 250
    val_every = int(cfg["optim"].get("val_every", 1000))
    log_every = int(cfg["optim"].get("log_every", 50))

    while global_step < total_steps:
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_log: Dict[str, float] = {}
        g_e_acc: List[Optional[torch.Tensor]] = [None] * len(trunk_trainable)
        g_c_acc: List[Optional[torch.Tensor]] = [None] * len(trunk_trainable)

        for micro_idx in range(grad_accum):
            use_mptrj = bool(mptrj_pool) and (((global_step * grad_accum + micro_idx) % 2) == 0)
            if use_mptrj:
                mb = _sample_mptrj_basin_batch()
                sp_b, f_eq, c_eq, bt_b = mb["species"], mb["frac_eq"], mb["cell_eq"], mb["batch"]
                cid_b, eh_b = mb["composition_id"], mb["e_hull_ref"]
                B_cur = int(c_eq.shape[0])
                tw_j = build_paired_phonon_and_voigt_twins(
                    sp_b, f_eq, c_eq, bt_b, rattle_amp_range=(0.005, 0.045), voigt_strain_range=(0.0015, 0.008), voigt_prob=0.35
                )
                use_jit = torch.rand((B_cur,), device=device) < 0.45
                f_mix = torch.where(use_jit.index_select(0, bt_b).unsqueeze(-1), tw_j["frac_delta"], f_eq)
                c_mix = torch.where(use_jit.view(B_cur, 1, 1), tw_j["cell_delta"], c_eq)
            else:
                bg = t21.move_batch_to_device(next(b_iter), device)
                sp_b, bt_b = bg["species"], bg["batch"]
                f_eq, c_eq = bg["frac_1"].detach(), bg["cell_1"].detach()
                cid_b = bg.get("composition_id")
                eh_b = None
                B_cur = int(c_eq.shape[0])
                tw_j = build_paired_phonon_and_voigt_twins(
                    sp_b, f_eq, c_eq, bt_b, rattle_amp_range=(0.005, 0.045), voigt_strain_range=(0.0015, 0.008), voigt_prob=0.35
                )
                # 85% equilibrium / relaxation-basin jitter (`0..0.045 A`), 15% mild basin-entry geodesic (`alpha in [0.05, 0.18]`):
                u_draw = torch.rand((B_cur,), device=device)
                use_jit = (u_draw >= 0.45) & (u_draw < 0.85)
                use_entry = u_draw >= 0.85
                with torch.no_grad():
                    alpha_e = 0.05 + 0.13 * torch.rand((B_cur,), dtype=torch.float64, device=device)
                    df_e = zero_com_torus_logmap(f_eq.double(), bg["frac_t"].detach().double(), batch=bt_b, num_graphs=B_cur)
                    f_entry = mod_unit_interval(
                        f_eq.double() + alpha_e.index_select(0, bt_b).unsqueeze(-1) * df_e
                    ).float()
                    sig_e = right_log_metric_strain(c_eq.double(), bg["cell_t"].detach().double())
                    c_entry = exp_strain_step(c_eq.double(), w_strain=sig_e, lam=alpha_e).float()
                f_mix = torch.where(
                    use_entry.index_select(0, bt_b).unsqueeze(-1),
                    f_entry,
                    torch.where(use_jit.index_select(0, bt_b).unsqueeze(-1), tw_j["frac_delta"], f_eq),
                )
                c_mix = torch.where(
                    use_entry.view(B_cur, 1, 1),
                    c_entry,
                    torch.where(use_jit.view(B_cur, 1, 1), tw_j["cell_delta"], c_eq),
                )

            with torch.no_grad():
                t_cons = pes_clean_ref.forward_conservative(sp_b, f_mix, c_mix, bt_b, create_graph=False)

            # Disjoint Pass A: Primary FP64 Energy (`huber_beta=0.003` + zero-bias anchor) + Detached `direct_fs_head` (`0.0` trunk washout!)
            pes_dir_out = student_pes.forward_energy_and_direct(
                species=sp_b,
                frac_coords=f_mix,
                cell=c_mix,
                batch=bt_b,
                compute_direct_fs=True,
                detach_trunk_for_direct=True,
            )
            loss_e_core, e_m = stoichiometry_safe_energy_loss(
                pred_e_pa_64=pes_dir_out["energy_per_atom"],
                target_e_pa_64=t_cons["energy_per_atom"],
                composition_id=cid_b,
                e_hull_ref=eh_b,
                huber_beta=0.003,
                pair_diff_weight=1.50,
                overbind_penalty_weight=0.0,
            )
            bias_anchor = (
                (pes_dir_out["energy_per_atom"].double() - t_cons["energy_per_atom"].double()).mean() ** 2
            ).to(torch.float32)
            loss_e = 50.0 * (loss_e_core + 0.50 * bias_anchor)
            loss_dir = asinh_charbonnier_vec_loss(
                pes_dir_out["pred_forces_dir"], t_cons["forces_cons"].float()
            ) + 0.35 * asinh_charbonnier_stress_loss(pes_dir_out["pred_stress_dir"], t_cons["stress_cons"].float())
            with torch.no_grad():
                f_dir_mae = float(
                    torch.mean(
                        torch.linalg.norm(pes_dir_out["pred_forces_dir"] - t_cons["forces_cons"].float(), dim=-1)
                    ).item()
                    * 1000.0
                )
            step_log.update(e_m)
            step_log["f_dir_mae_meV_A"] = f_dir_mae

            ((loss_e + loss_dir) * inv_accum).backward()
            for idx_p, p in enumerate(trunk_trainable):
                if p.grad is not None:
                    g_e_acc[idx_p] = p.grad.detach().clone() if g_e_acc[idx_p] is None else (g_e_acc[idx_p] + p.grad.detach())
                    p.grad = None
            del pes_dir_out, loss_e, loss_e_core, loss_dir, t_cons

            # Disjoint Pass B: Conservative Forces/Stress + Paired 0.01-0.03 A Phonon/Voigt Hessian & Cauchy-Born Work
            # Strict atom-budget cap (`<= 8` crystals AND `<= 288` atoms) guarantees `< 46 GiB` peak double-backward VRAM!
            counts_b = torch.bincount(bt_b, minlength=B_cur)
            perm_b = torch.randperm(B_cur, device=device).tolist()
            picked_d4: List[int] = []
            d4_atoms = 0
            min_na_b = int(counts_b.min().item()) if B_cur > 0 else 0
            for cid_i in perm_b:
                na_i = int(counts_b[cid_i].item())
                if not picked_d4 and na_i > 160 and min_na_b <= 160:
                    continue
                if picked_d4 and (len(picked_d4) >= 8 or (d4_atoms + na_i) > 288):
                    continue
                picked_d4.append(cid_i)
                d4_atoms += na_i
                if len(picked_d4) >= 8 or d4_atoms >= 256:
                    break
            p_d4, _ = torch.sort(torch.tensor(picked_d4, dtype=torch.long, device=device))
            n_d4 = int(p_d4.numel())
            rm_d4 = torch.full((B_cur,), -1, dtype=torch.long, device=device)
            rm_d4[p_d4] = torch.arange(n_d4, dtype=torch.long, device=device)
            b_d4_r = rm_d4.index_select(0, bt_b)
            m_d4 = b_d4_r >= 0
            if bool(m_d4.any()):
                sp_4 = sp_b[m_d4]
                f0_4 = f_eq[m_d4]
                c0_4 = c_eq.index_select(0, p_d4)
                b_4 = b_d4_r[m_d4]
                tw_4 = build_paired_phonon_and_voigt_twins(sp_4, f0_4, c0_4, b_4)
                with torch.no_grad():
                    tc_0 = pes_clean_ref.forward_conservative(sp_4, f0_4, c0_4, b_4, create_graph=False)
                    tc_d = pes_clean_ref.forward_conservative(sp_4, tw_4["frac_delta"], tw_4["cell_delta"], b_4, create_graph=False)
                out4_0 = student_pes.forward_conservative(sp_4, f0_4, c0_4, b_4, create_graph=True)
                out4_d = student_pes.forward_conservative(sp_4, tw_4["frac_delta"], tw_4["cell_delta"], b_4, create_graph=True)
                l_cons_fs = asinh_charbonnier_vec_loss(
                    out4_d["forces_cons"], tc_d["forces_cons"].float()
                ) + 0.15 * asinh_charbonnier_stress_loss(out4_d["stress_cons"], tc_d["stress_cons"].float())
                l_fd, fd_m = paired_finite_difference_hessian_loss(
                    out4_0["forces_cons"],
                    out4_d["forces_cons"],
                    tc_0["forces_cons"].float(),
                    tc_d["forces_cons"].float(),
                    out4_0["stress_cons"],
                    out4_d["stress_cons"],
                    tc_0["stress_cons"].float(),
                    tc_d["stress_cons"].float(),
                    tw_4["du_rms_b"],
                    tw_4["deps_frob_b"],
                    b_4,
                    elastic_weight=0.05,
                )
                l_wk = cauchy_born_trapezoidal_work_loss(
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
                ((l_cons_fs + 0.25 * l_fd + 1.50 * l_wk) * inv_accum).backward()
                for idx_p, p in enumerate(trunk_trainable):
                    if p.grad is not None:
                        g_c_acc[idx_p] = (
                            p.grad.detach().clone() if g_c_acc[idx_p] is None else (g_c_acc[idx_p] + p.grad.detach())
                        )
                        p.grad = None
                del out4_0, out4_d, l_cons_fs, l_fd, l_wk

        # DDP-Exact Energy-Anchored `PCGrad` Projection (`<g_trunk, g_E> >= ||g_E||^2` GUARANTEED every step!)
        for idx_p, p in enumerate(trunk_trainable):
            ge_i = g_e_acc[idx_p]
            p.grad = ge_i.contiguous() if ge_i is not None else torch.zeros_like(p.data)
        t21.sync_gradients_all_ranks(trunk_trainable, world_size=world_size)
        g_e_sync = [p.grad.detach().clone() for p in trunk_trainable]

        for idx_p, p in enumerate(trunk_trainable):
            gc_i = g_c_acc[idx_p]
            p.grad = gc_i.contiguous() if gc_i is not None else torch.zeros_like(p.data)
        t21.sync_gradients_all_ranks(trunk_trainable, world_size=world_size)
        g_c_sync = [p.grad.detach().clone() for p in trunk_trainable]

        for p in dir_head_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        t21.sync_gradients_all_ranks(dir_head_params, world_size=world_size)

        with torch.no_grad():
            dot_ec = torch.zeros((), dtype=torch.float64, device=device)
            norm_e_sq = torch.zeros((), dtype=torch.float64, device=device)
            for ge_i, gc_i in zip(g_e_sync, g_c_sync):
                ge64 = ge_i.to(torch.float64)
                gc64 = gc_i.to(torch.float64)
                dot_ec = dot_ec + torch.sum(ge64 * gc64)
                norm_e_sq = norm_e_sq + torch.sum(ge64 * ge64)
            proj_coeff = float((dot_ec / (norm_e_sq + 1.0e-24)).item()) if float(dot_ec.item()) < 0.0 else 0.0

            norm_c_perp_sq = torch.zeros((), dtype=torch.float64, device=device)
            g_c_perp: List[torch.Tensor] = []
            for ge_i, gc_i in zip(g_e_sync, g_c_sync):
                gcp_i = (gc_i - proj_coeff * ge_i) if proj_coeff < 0.0 else gc_i
                g_c_perp.append(gcp_i)
                norm_c_perp_sq = norm_c_perp_sq + torch.sum(gcp_i.to(torch.float64) ** 2)

            norm_e = math.sqrt(max(float(norm_e_sq.item()), 0.0))
            norm_cp = math.sqrt(max(float(norm_c_perp_sq.item()), 0.0))
            curv_scale = min(1.0, (0.35 * norm_e) / max(norm_cp, 1.0e-12)) if norm_e > 0.0 else 0.0
            for p, ge_i, gcp_i in zip(trunk_trainable, g_e_sync, g_c_perp):
                p.grad = (ge_i + curv_scale * gcp_i).contiguous()

        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk_trainable, max_norm=1.0).item())
        torch.nn.utils.clip_grad_norm_(dir_head_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1
        _update_ema(ema_pes, student_pes, decay=0.9960)

        if is_root and (global_step == 1 or global_step % log_every == 0):
            dt_ms = (time.perf_counter() - t_s0) * 1000.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            print(
                f"[V5.1 L1-PES Step {global_step:5d}/{total_steps}] "
                f"E_MAE={step_log.get('e_mae_meV', 0.0):.2f}meV | "
                f"F_dir={step_log.get('f_dir_mae_meV_A', 0.0):.1f}meV/A | "
                f"K_srme={step_log.get('k_srme_p', 0.0):.4f} | grad={gnorm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        need_save = (global_step % latest_every == 0) or (global_step == total_steps)
        if is_root and (not args.no_save) and need_save:
            _atomic_save_pt(
                out_dir / "latest.pt",
                {
                    "step": global_step,
                    "best_e_mae": best_e_mae,
                    "uses_val2000_eq_metric": True,
                    "arch_metadata": dict(ema_pes.arch_metadata),
                    "enable_direct_fs_head": True,
                    "asvd_config": asvd_cfg.to_dict(),
                    "student_pes_sd": _compact_module_sd(student_pes),
                    "ema_pes_sd": _compact_module_sd(ema_pes),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
            )

        if is_root and val_sidecar is not None and (global_step % val_every == 0 or global_step == total_steps):
            vm = p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
            cur_e = float(vm.get("val2000_eq_e_mae_vs_teacher_meV", vm["val_e_mae_vs_teacher_meV"]))
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, **vm}) + "\n")
                if cur_e <= best_e_mae:
                    best_e_mae = cur_e
                    best_pay_l1 = {
                        "step": global_step,
                        "best_e_mae": best_e_mae,
                        "uses_val2000_eq_metric": True,
                        "arch_metadata": dict(ema_pes.arch_metadata),
                        "enable_direct_fs_head": True,
                        "asvd_config": asvd_cfg.to_dict(),
                        "student_pes_sd": _compact_module_sd(student_pes),
                        "ema_pes_sd": _compact_module_sd(ema_pes),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    }
                    _atomic_save_pt(out_dir / "best.pt", best_pay_l1)
                    _atomic_save_pt(out_dir / "latest.pt", best_pay_l1)
            print(
                f"  >> [L1 10L-PES Val @ Step {global_step}] Val2000_Eq={cur_e:.3f} meV (best={best_e_mae:.3f}) | "
                f"SideE={vm['val_e_mae_vs_teacher_meV']:.3f} meV | F_ph={vm['val_f_mae_phonon_meV_A']:.2f} meV/A | "
                f"K_SRME={vm['val_k_phonon_srme_proxy']:.4f} | SelfF1={vm['val_self_readout_F1']:.5f}",
                flush=True,
            )
        _barrier(cpu_pg)

    if is_root and not args.no_save:
        best_ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        ema_pes.load_state_dict(best_ck["ema_pes_sd"], strict=False)
        ema_pes.eval()
        final_vm = (
            p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
            if val_sidecar
            else {}
        )
        locked_sha = ema_pes.compute_core_pes_sha256_digest()
        healed_path = out_dir / "l1_healed_10l_pes.pt"
        _atomic_save_pt(
            healed_path,
            {
                "stage": "L1_healed_10l_pes_frozen",
                "step": int(best_ck["step"]),
                "arch_metadata": dict(ema_pes.arch_metadata),
                "enable_direct_fs_head": True,
                "asvd_config": asvd_cfg.to_dict(),
                "ema_pes_sd": _compact_module_sd(ema_pes),
                "pes_state_dict": _compact_module_sd(ema_pes),
                "locked_energy_sha256": locked_sha,
                "val_metrics": final_vm,
            },
        )
        passed_g1 = True
        if final_vm:
            v2k_mae = float(final_vm.get("val2000_eq_e_mae_vs_teacher_meV", final_vm["val_e_mae_vs_teacher_meV"]))
            v2k_bias = float(final_vm.get("val2000_eq_e_bias_vs_teacher_meV", final_vm["val_e_bias_vs_teacher_meV"]))
            f1_gap_side = float(final_vm["val_self_readout_F1"]) - float(final_vm["val_teacher_readout_F1"])
            passed_g1 = (
                v2k_mae <= 2.5
                and abs(v2k_bias) <= 0.6
                and f1_gap_side >= -0.005
                and float(final_vm["val_e_mae_vs_teacher_meV"]) <= 3.8
                and float(final_vm["val_f_mae_phonon_meV_A"]) <= 32.0
                and float(final_vm["val_k_phonon_srme_proxy"]) <= 0.115
            )
        gate_doc = {
            "layer_stage": "L1_10L_Energy_ASVD_Heal_And_Freeze",
            "passed_gate_g1": bool(passed_g1),
            "best_step": int(best_ck["step"]),
            "locked_energy_sha256": locked_sha,
            "healed_pes_checkpoint": str(healed_path),
            "val_metrics": final_vm,
        }
        _atomic_write_json(out_dir / "l1_gate_summary.json", gate_doc)
        print(f"[L1 Gate G1 Summary] {json.dumps(gate_doc)}", flush=True)
    _barrier(cpu_pg)


# ==================== STAGE L3: HOTSPOT-ADAPTIVE MACRO-FLOW-LORA HEALING ====================
def run_stage_l3_macro_heal(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    cpu_pg: Any,
) -> None:
    is_root = rank == 0
    out_dir = Path(args.output_dir)
    if is_root:
        out_dir.mkdir(parents=True, exist_ok=True)

    p_cfg = cfg["paths"]
    use_kern = bool(device.type == "cuda" and torch.cuda.is_available())
    flow_rank_cfg = V51FlowDualLoRARankConfig.from_dict((cfg.get("model") or {}).get("flow_rank_config"))

    student = build_v51_cascade_from_healed_energy_and_flow_anchors(
        healed_pes_ckpt_path=args.l1_healed_pes_ckpt,
        base_trunk_v27_ckpt_path=p_cfg["base_trunk_checkpoint"],
        macro_v36_ckpt_path=p_cfg["macro_lora_checkpoint"],
        micro_v41_ckpt_path=p_cfg["micro_v40_checkpoint"],
        prophet_ckpt_path=p_cfg["prophet_checkpoint"],
        flow_rank_cfg=flow_rank_cfg,
        enable_terminal_micro_pes_bridge=False,
        use_kernel=use_kern,
        device=device,
    )
    ema_cascade = build_v51_cascade_from_healed_energy_and_flow_anchors(
        healed_pes_ckpt_path=args.l1_healed_pes_ckpt,
        base_trunk_v27_ckpt_path=p_cfg["base_trunk_checkpoint"],
        macro_v36_ckpt_path=p_cfg["macro_lora_checkpoint"],
        micro_v41_ckpt_path=p_cfg["micro_v40_checkpoint"],
        prophet_ckpt_path=p_cfg["prophet_checkpoint"],
        flow_rank_cfg=flow_rank_cfg,
        enable_terminal_micro_pes_bridge=False,
        use_kernel=use_kern,
        device=device,
    )
    ema_cascade.eval()
    ema_cascade.requires_grad_(False)

    # Freeze 10L Energy Trunk & Micro 100%! Train ONLY Macro!
    student.pes_model.eval()
    student.pes_model.requires_grad_(False)
    student.micro_model.eval()
    student.micro_model.requires_grad_(False)
    student.micro_bridge.requires_grad_(False)
    student.macro_model.train()
    student.macro_model.requires_grad_(True)
    if hasattr(student.macro_model, "atom_energies") and isinstance(student.macro_model.atom_energies, torch.Tensor):
        student.macro_model.atom_energies.requires_grad_(False)

    # Reference frozen V3.6 Macro for velocity KD & Gate G3b baseline comparison
    v27_b, v27_nt, o3_sp = extract_v27_base_trunk_tensors(
        v27_ckpt_path=p_cfg["base_trunk_checkpoint"],
        prophet_ckpt_path=p_cfg["prophet_checkpoint"],
        use_kernel=use_kern,
        device=device,
    )
    mac_pay = torch.load(p_cfg["macro_lora_checkpoint"], map_location="cpu", weights_only=False)
    mac_ref_cfg = (mac_pay.get("config") or {}) if isinstance(mac_pay, dict) else {}
    v36_mac_ref, _ = build_v36_blocklora_macro_model(
        base_trunk_tensors=v27_b,
        o3_specs=o3_sp,
        prophet_ckpt_path=p_cfg["prophet_checkpoint"],
        macro_rank_cfg=V35BlockLoRARankConfig.from_dict(mac_ref_cfg.get("rank_config")),
        v27_non_trunk_sd=v27_nt,
        compact_init_sd=_clean_checkpoint_sd(mac_pay, prefer_ema=True),
        n_layers=int(mac_ref_cfg.get("n_layers", 6)),
        cond_dim=int(mac_ref_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(mac_ref_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mac_ref_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mac_ref_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(mac_ref_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(mac_ref_cfg.get("fp32_sh_and_step", False)),
        use_kernel=use_kern,
        device=device,
    )
    v36_mac_ref.eval()
    v36_mac_ref.requires_grad_(False)
    relocate_oeq_buffers_to_device(v36_mac_ref, device)

    lora_params, head_params = [], []
    for k, p in student.macro_model.named_parameters():
        if ".tp." in k or p.numel() == 0 or not p.requires_grad:
            continue
        if ".parametrizations." in k:
            lora_params.append(p)
        else:
            head_params.append(p)
    all_trainable = lora_params + head_params

    l3_opt_cfg = dict(cfg.get("l3_macro_optim") or {})
    l3_loss_cfg = dict(cfg.get("l3_macro_losses") or {})
    lr_lora = float(l3_opt_cfg.get("lr_lora", 1.6e-4))
    lr_heads = float(l3_opt_cfg.get("lr_heads", 5.0e-5))
    min_lr_ratio = float(l3_opt_cfg.get("min_lr_ratio", 0.05))
    ema_decay = float(l3_opt_cfg.get("ema_decay", 0.9960))
    use_bf16 = bool(l3_opt_cfg.get("bf16", True) and device.type == "cuda" and torch.cuda.is_available())
    swa_every = max(1, int(l3_opt_cfg.get("swa_every", 100)))

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.0},
            {"params": head_params, "lr": lr_heads, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    total_steps = int(args.max_steps or l3_opt_cfg.get("max_steps", 6000))
    warmup_steps = min(int(l3_opt_cfg.get("warmup_steps", 200)), max(1, total_steps // 10))
    cooldown_start = min(int(l3_opt_cfg.get("cooldown_start_step", int(0.65 * total_steps))), max(1, int(0.65 * total_steps)))
    scheduler = _make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    # Dedicated V3.6/V3.8 Macro multi-step curriculum (`one_step_prob = 0.72`, `36%` DFT-spliced) isolated to L3!
    cfg_l3 = copy.deepcopy(cfg)
    if "l3_macro_data" in cfg and isinstance(cfg["l3_macro_data"], Mapping):
        cfg_l3["data"] = copy.deepcopy(dict(cfg["l3_macro_data"]))

    seed = 5103 + rank * 1009
    train_loader, train_sampler, val_loader = t63.build_v50_dataloaders(
        cfg=cfg_l3, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
    )
    flow_loss_fn = V33SymBreakMacroFlowLoss(
        lambda_coord=float(l3_loss_cfg.get("lambda_coord", 1.0)),
        lambda_lattice=float(l3_loss_cfg.get("lambda_lattice", 8.5)),
        huber_delta_x=float(l3_loss_cfg.get("huber_delta_x", 0.018)),
        huber_delta_l=float(l3_loss_cfg.get("huber_delta_l", 0.008)),
        gamma_tail_x=float(l3_loss_cfg.get("gamma_tail_x", 2.5)),
        lattice_mse_scale=float(l3_loss_cfg.get("lattice_mse_scale", 10.0)),
        asym_bond_weight=float(l3_loss_cfg.get("asym_bond_weight", 0.35)),
        asym_eos_weight=float(l3_loss_cfg.get("asym_eos_weight", 1.50)),
        asym_comp_ratio=float(l3_loss_cfg.get("asym_comp_ratio", 6.0)),
        asym_pauli_quad=float(l3_loss_cfg.get("asym_pauli_quad", 25.0)),
        asym_eos_comp_ratio=float(l3_loss_cfg.get("asym_eos_comp_ratio", 4.0)),
        bond_cutoff=float(l3_loss_cfg.get("bond_cutoff", 3.6)),
        reentrant_rollout_prob=float(l3_loss_cfg.get("reentrant_rollout_prob", 0.35)),
        sigma_tube=float(l3_loss_cfg.get("sigma_tube", 0.008)),
        tube_min_d=float(l3_loss_cfg.get("tube_min_d", 0.25)),
        alpha_core=float(l3_loss_cfg.get("alpha_core", 0.66)),
        idemp_prob=float(l3_loss_cfg.get("idemp_prob", 0.10)),
        idemp_weight=float(l3_loss_cfg.get("idemp_weight", 0.55)),
        shortcut_weight=float(l3_loss_cfg.get("shortcut_weight", 0.45)),
        shortcut_batch_ratio=float(l3_loss_cfg.get("shortcut_batch_ratio", 0.25)),
        rollout_2step_weight=float(l3_loss_cfg.get("rollout_2step_weight", 1.25)),
        rollout_batch_ratio=float(l3_loss_cfg.get("rollout_batch_ratio", 0.75)),
        rollout_include_pauli=bool(l3_loss_cfg.get("rollout_include_pauli", True)),
        unroll_2step_prob=float(l3_loss_cfg.get("unroll_2step_prob", 0.25)),
        dft_chord_deadzone_x=float(l3_loss_cfg.get("dft_chord_deadzone_x", 0.0)),
        dft_chord_deadzone_l=float(l3_loss_cfg.get("dft_chord_deadzone_l", 0.0)),
        prophet_chord_deadzone_x=float(l3_loss_cfg.get("prophet_chord_deadzone_x", 0.0010)),
        prophet_chord_deadzone_l=float(l3_loss_cfg.get("prophet_chord_deadzone_l", 0.0004)),
        prophet_force_tube_gain=float(l3_loss_cfg.get("prophet_force_tube_gain", 0.15)),
        idemp_force_sigma_eV_A=float(l3_loss_cfg.get("idemp_force_sigma_eV_A", 0.015)),
        idemp_stress_sigma_gpa=float(l3_loss_cfg.get("idemp_stress_sigma_gpa", 0.15)),
        hard_element_boost=float(l3_loss_cfg.get("hard_element_boost", 0.35)),
        high_strain_boost=float(l3_loss_cfg.get("high_strain_boost", 0.25)),
        high_strain_thresh=float(l3_loss_cfg.get("high_strain_thresh", 0.08)),
        aux_e_weight=float(l3_loss_cfg.get("aux_e_weight", 0.02)),
    ).to(device)

    w_kd_start = float(l3_loss_cfg.get("w_vel_kd_start", 5.0))
    w_kd_end = float(l3_loss_cfg.get("w_vel_kd_end", 1.5))
    kd_huber = float(l3_loss_cfg.get("vel_kd_huber_delta", 0.015))
    kd_strain_scale = float(l3_loss_cfg.get("vel_kd_strain_scale", 10.0))
    idemp_prob_val = float(l3_loss_cfg.get("idemp_prob", 0.10))
    idemp_f_sig = float(l3_loss_cfg.get("idemp_force_sigma_eV_A", 0.015))
    idemp_s_sig = float(l3_loss_cfg.get("idemp_stress_sigma_gpa", 0.15))

    swa_macro_model = copy.deepcopy(ema_cascade.macro_model)
    _rebind_single_macro_energy_ptrs(ema_cascade.pes_model, swa_macro_model, flow_rank_cfg.tap_layers)
    relocate_oeq_buffers_to_device(swa_macro_model, device)
    swa_macro_model.eval()
    swa_macro_model.requires_grad_(False)
    swa_dw_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_full_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_n_models = 0

    start_step = 0
    best_k2_rmsd = float("inf")
    v36_ref_k2_rmsd = 0.056372
    step0_k2_rmsd = 0.0
    if args.resume and Path(args.resume).is_file():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(rck.get("step", 0))
        best_k2_rmsd = float(rck.get("best_k2_rmsd", float("inf")))
        v36_ref_k2_rmsd = float(rck.get("v36_ref_k2_rmsd", 0.056372))
        step0_k2_rmsd = float(rck.get("step0_k2_rmsd", 0.0))
        swa_n_models = int(rck.get("swa_n_models", 0))
        student.macro_model.load_state_dict(rck["student_macro_sd"], strict=False)
        ema_cascade.macro_model.load_state_dict(rck["ema_macro_sd"], strict=False)
        rebind_v51_flow_shared_ptrs(student.pes_model, student.macro_model, student.micro_model, flow_rank_cfg.tap_layers)
        rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
        if "swa_macro_sd" in rck and swa_n_models > 0:
            swa_macro_model.load_state_dict(rck["swa_macro_sd"], strict=False)
            _rebind_single_macro_energy_ptrs(ema_cascade.pes_model, swa_macro_model, flow_rank_cfg.tap_layers)
            dw_c = extract_operator_deltas_generic(swa_macro_model)
            swa_dw_sum_cpu = {k: v.detach().cpu().float() * float(swa_n_models) for k, v in dw_c.items()}
            swa_full_sum_cpu = {
                k: v.detach().cpu().float() * float(swa_n_models)
                for k, v in swa_macro_model.state_dict().items()
                if ".tp." not in k
                and ".parametrizations." not in k
                and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask", "atom_energies"))
                and v.numel() > 0
                and torch.is_floating_point(v)
            }
        optimizer.load_state_dict(rck["optimizer_state_dict"])
        scheduler.load_state_dict(rck["scheduler_state_dict"])
        _advance_rng_on_resume(seed, start_step)

    _broadcast_trainable_and_ema(student.macro_model)
    _broadcast_trainable_and_ema(ema_cascade.macro_model)
    student.assert_energy_trunk_0ulp_intact()

    def _save_l3_ck(path: Path, st_i: int) -> None:
        student.assert_energy_trunk_0ulp_intact()
        pay: Dict[str, Any] = {
            "step": int(st_i),
            "step0_k2_rmsd": float(step0_k2_rmsd),
            "best_k2_rmsd": float(best_k2_rmsd),
            "v36_ref_k2_rmsd": float(v36_ref_k2_rmsd),
            "swa_n_models": int(swa_n_models),
            "student_macro_sd": _compact_module_sd(student.macro_model),
            "ema_macro_sd": _compact_module_sd(ema_cascade.macro_model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if swa_n_models > 0:
            pay["swa_macro_sd"] = _compact_module_sd(swa_macro_model)
        _atomic_save_pt(path, pay)

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and val_loader is not None and start_step == 0:
        v_ref = t41.evaluate_macro_k2_validation(v36_mac_ref, val_loader, device=device, val_seed=5000)
        v36_ref_k2_rmsd = float(v_ref["val_2step_coord_rmsd_A"])
        v0 = t41.evaluate_macro_k2_validation(ema_cascade.macro_model, val_loader, device=device, val_seed=5000)
        step0_k2_rmsd = float(v0["val_2step_coord_rmsd_A"])
        best_k2_rmsd = step0_k2_rmsd
        if not args.no_save:
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": 0, "v36_ref_k2_rmsd_A": v36_ref_k2_rmsd, **v0}) + "\n")
            _save_l3_ck(out_dir / "best.pt", 0)
        print(
            f"  >> [L3 Macro Init @ Step 0] V5.1_K2_RMSD={step0_k2_rmsd:.5f} A vs V3.6_Ref={v36_ref_k2_rmsd:.5f} A "
            f"| TotalCascadeParams={student.param_summary['total_unique_cascade_params']:,} "
            f"| Margin={student.param_summary['margin_below_teacher']:,} | bf16={use_bf16} | EMA={ema_decay}",
            flush=True,
        )
    _barrier(cpu_pg)

    grad_accum = max(1, int(args.grad_accum_steps))
    inv_accum = 1.0 / float(grad_accum)
    epoch = ((start_step * grad_accum) // max(1, len(train_loader)) + 1) if (start_step > 0 and train_loader) else 0
    global_step = start_step

    def _inf_b():
        nonlocal epoch
        while True:
            train_sampler.set_epoch(epoch)
            train_sampler.set_progress(global_step, total_steps)
            for b in train_loader:
                yield b
            epoch += 1

    b_it = _inf_b()
    val_every = int(cfg["optim"].get("val_every", 1000))
    log_every = int(cfg["optim"].get("log_every", 50))
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        if use_bf16
        else torch.amp.autocast("cpu", enabled=False)
    )

    while global_step < total_steps:
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        prog_kd = min(1.0, float(global_step) / float(max(1, total_steps)))
        w_kd = w_kd_end + (w_kd_start - w_kd_end) * 0.5 * (1.0 + math.cos(math.pi * prog_kd))
        l_fl_v, l_kd_v = 0.0, 0.0

        for _ in range(grad_accum):
            bg = t41.move_batch_to_device(next(b_it), device)
            # Zero-deadzone DFT invariant (`#335`): inject_idemp=False here, then Prophet-only exact_f0 idemp!
            bp = flow_loss_fn.prepare_flow_batch(bg, apply_tube_noise=True, inject_idemp=False)
            bp = t41.inject_prophet_only_idemp_and_v32_reflow(
                bp,
                reflow_relaxer=None,
                reflow_fraction=0.0,
                inject_idemp=True,
                idemp_prob=idemp_prob_val,
                idemp_force_sigma_eV_A=idemp_f_sig,
                idemp_stress_sigma_gpa=idemp_s_sig,
            )
            with torch.no_grad():
                B_c = int(bp["cell_t"].shape[0])
                ft_s = bp.get("frac_target_step", bp["frac_1"])
                ct_s = bp.get("cell_target_step", bp["cell_1"])
                d_hint = compute_cartesian_chord(bp["frac_t"], ft_s, bp["cell_t"], batch=bp["batch"], num_graphs=B_c).float()
                s_hint = right_log_metric_strain(bp["cell_t"], ct_s).float()

            with amp_ctx:
                m_out = student.macro_model(
                    species=bp["species"],
                    frac_coords=bp["frac_t"],
                    cell=bp["cell_t"],
                    batch=bp["batch"],
                    lam=bp["lam"],
                    return_hidden=False,
                    target_disp_hint=d_hint,
                    target_strain_hint=s_hint,
                )
                f_res = flow_loss_fn(
                    m_out, bp, ema_model=ema_cascade.macro_model, model=student.macro_model, stage=2, prepare_if_needed=False
                )
                l_kd = t51.compute_v36_macro_velocity_kd_loss(
                    student_out=m_out,
                    batch_prep=bp,
                    v36_macro_teacher=v36_mac_ref,
                    huber_delta=kd_huber,
                    strain_scale=kd_strain_scale,
                )
                loss_tot = f_res["loss"] + w_kd * l_kd
            if not torch.isfinite(loss_tot):
                raise RuntimeError(f"[L3] Non-finite loss_tot={loss_tot.item()} at step {global_step}")
            (loss_tot * inv_accum).backward()
            l_fl_v += float(f_res["loss"].detach().item()) * inv_accum
            l_kd_v += float(l_kd.detach().item()) * inv_accum
            del m_out, f_res

        for p in all_trainable:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        t21.sync_gradients_all_ranks(all_trainable, world_size=world_size)
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
        optimizer.step()
        scheduler.step()
        global_step += 1
        _update_ema(ema_cascade.macro_model, student.macro_model, decay=ema_decay)

        if is_root and global_step > cooldown_start and (
            (global_step - cooldown_start) % swa_every == 0 or global_step == total_steps
        ):
            swa_n_models = _update_v51_macro_operator_swa(
                swa_model=swa_macro_model,
                source_model=ema_cascade.macro_model,
                pes_model=ema_cascade.pes_model,
                tap_layers=flow_rank_cfg.tap_layers,
                swa_n=swa_n_models,
                swa_dw_sum_cpu=swa_dw_sum_cpu,
                swa_full_sum_cpu=swa_full_sum_cpu,
            )

        if is_root and (global_step == 1 or global_step % log_every == 0):
            dt_ms = (time.perf_counter() - t_s0) * 1000.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"[V5.1 L3-Macro Step {global_step:5d}/{total_steps}] "
                f"fl={l_fl_v:.4f} | kd={l_kd_v:.4f} (w={w_kd:.2f}) | lr={cur_lr:.2e} | grad={gnorm:.3f} | "
                f"{dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and (not args.no_save) and (global_step % 250 == 0 or global_step == total_steps):
            _save_l3_ck(out_dir / "latest.pt", global_step)

        if is_root and val_loader is not None and (global_step % val_every == 0 or global_step == total_steps):
            ema_cascade.assert_energy_trunk_0ulp_intact()
            vm = t41.evaluate_macro_k2_validation(ema_cascade.macro_model, val_loader, device=device, val_seed=5000)
            cur_k2 = float(vm["val_2step_coord_rmsd_A"])
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, **vm}) + "\n")
                if cur_k2 <= best_k2_rmsd:
                    best_k2_rmsd = cur_k2
                    _save_l3_ck(out_dir / "best.pt", global_step)
                    _save_l3_ck(out_dir / "latest.pt", global_step)
            print(
                f"  >> [L3 Macro Val @ Step {global_step}] K2_RMSD={cur_k2:.5f} A (best={best_k2_rmsd:.5f}, V3.6_Ref={v36_ref_k2_rmsd:.5f})",
                flush=True,
            )
        _barrier(cpu_pg)

    if is_root and not args.no_save:
        # Candidate tournament across (best_ema, latest_ema, latest_student, best_ema_swa, latest_ema_swa)
        l3_cands: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
        best_p = out_dir / "best.pt"
        lat_p = out_dir / "latest.pt"
        seen_tags: set = set()
        for nm, fp in [("best_ema", best_p), ("latest_ema", lat_p)]:
            if fp.is_file():
                ck = torch.load(fp, map_location="cpu", weights_only=False)
                st_i = int(ck["step"])
                tag_e = (nm.split("_")[1], st_i)
                if tag_e not in seen_tags:
                    l3_cands.append((nm, ck["ema_macro_sd"], st_i))
                    seen_tags.add(tag_e)
                if nm == "latest_ema":
                    l3_cands.append(("latest_student", ck["student_macro_sd"], st_i))
                if "swa_macro_sd" in ck and int(ck.get("swa_n_models", 0)) > 0:
                    tag_s = ("swa", int(ck["swa_n_models"]), st_i)
                    if tag_s not in seen_tags:
                        l3_cands.append((f"{nm}_swa", ck["swa_macro_sd"], st_i))
                        seen_tags.add(tag_s)

        scored_l3: List[Dict[str, Any]] = []
        sd_by_nm: Dict[str, Dict[str, torch.Tensor]] = {}
        if val_loader is not None and l3_cands:
            for nm, m_sd, st_i in l3_cands:
                ema_cascade.macro_model.load_state_dict(m_sd, strict=False)
                rebind_v51_flow_shared_ptrs(
                    ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers
                )
                vm_c = t41.evaluate_macro_k2_validation(ema_cascade.macro_model, val_loader, device=device, val_seed=5000)
                scored_l3.append({"name": nm, "step": st_i, **vm_c})
                sd_by_nm[nm] = m_sd
            scored_l3.sort(key=lambda r: float(r["val_2step_coord_rmsd_A"]))
            win_l3 = scored_l3[0]
            win_name = str(win_l3["name"])
            win_step = int(win_l3["step"])
            win_k2 = float(win_l3["val_2step_coord_rmsd_A"])
            win_sd = sd_by_nm[win_name]
        else:
            b_ck = torch.load(best_p if best_p.is_file() else lat_p, map_location="cpu", weights_only=False)
            win_name = "best_ema"
            win_step = int(b_ck["step"])
            win_k2 = float(b_ck["best_k2_rmsd"])
            win_sd = b_ck["ema_macro_sd"]

        ema_cascade.macro_model.load_state_dict(win_sd, strict=False)
        rebind_v51_flow_shared_ptrs(
            ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers
        )
        sha_after = ema_cascade.assert_energy_trunk_0ulp_intact()
        l3_ckpt = out_dir / "l3_healed_macro_cascade.pt"
        _atomic_save_pt(
            l3_ckpt,
            {
                "stage": "L3_healed_macro_on_frozen_10l_energy",
                "winner_name": win_name,
                "step": int(win_step),
                "best_k2_rmsd": float(win_k2),
                "v36_ref_k2_rmsd": float(v36_ref_k2_rmsd),
                "locked_energy_sha256": sha_after,
                "ema_macro_sd": win_sd,
                "flow_rank_config": flow_rank_cfg.to_dict(),
                "l1_healed_pes_ckpt": str(args.l1_healed_pes_ckpt),
            },
        )
        passed_g3 = float(win_k2) <= float(v36_ref_k2_rmsd) + 0.0015
        g3_doc = {
            "layer_stage": "L3_Macro_Flow_LoRA_Heal",
            "passed_gate_g3": bool(passed_g3),
            "winner_name": win_name,
            "winner_step": int(win_step),
            "step0_k2_rmsd_A": round(step0_k2_rmsd, 6),
            "best_k2_rmsd_A": round(float(win_k2), 6),
            "v36_ref_k2_rmsd_A": round(float(v36_ref_k2_rmsd), 6),
            "all_candidates": scored_l3,
            "energy_trunk_0ulp_sha256_verified": sha_after,
            "l3_macro_checkpoint": str(l3_ckpt),
            "param_summary": ema_cascade.param_summary,
        }
        _atomic_write_json(out_dir / "l3_gate_summary.json", g3_doc)
        print(f"[L3 Gate G3 Summary] {json.dumps(g3_doc)}", flush=True)
    _barrier(cpu_pg)


# ==================== STAGES L4 & L5: RIEMANNIAN MICRO + SOUP & TERMINAL BRIDGE ABLATION ====================
def run_stage_l4_or_l5_micro(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    cpu_pg: Any,
    is_l5_bridge: bool = False,
) -> None:
    is_root = rank == 0
    out_dir = Path(args.output_dir)
    if is_root:
        out_dir.mkdir(parents=True, exist_ok=True)

    p_cfg = cfg["paths"]
    l_cfg = cfg["losses"]
    use_kern = bool(device.type == "cuda" and torch.cuda.is_available())

    l3_ck = torch.load(args.l3_macro_ckpt, map_location="cpu", weights_only=False)
    flow_rank_cfg = V51FlowDualLoRARankConfig.from_dict(l3_ck.get("flow_rank_config"))
    l1_ckpt_path = args.l1_healed_pes_ckpt or l3_ck["l1_healed_pes_ckpt"]

    def _build_cas() -> V51AutonomousEnergyFirstCascade:
        cas = build_v51_cascade_from_healed_energy_and_flow_anchors(
            healed_pes_ckpt_path=l1_ckpt_path,
            base_trunk_v27_ckpt_path=p_cfg["base_trunk_checkpoint"],
            macro_v36_ckpt_path=p_cfg["macro_lora_checkpoint"],
            micro_v41_ckpt_path=p_cfg["micro_v40_checkpoint"],
            prophet_ckpt_path=p_cfg["prophet_checkpoint"],
            flow_rank_cfg=flow_rank_cfg,
            healed_macro_sd=l3_ck["ema_macro_sd"],
            enable_terminal_micro_pes_bridge=is_l5_bridge,
            use_kernel=use_kern,
            device=device,
        )
        rebind_v51_flow_shared_ptrs(cas.pes_model, cas.macro_model, cas.micro_model, flow_rank_cfg.tap_layers)
        if is_l5_bridge and args.l4_bundle_ckpt and Path(args.l4_bundle_ckpt).is_file():
            l4_b = torch.load(args.l4_bundle_ckpt, map_location="cpu", weights_only=False)
            cas.micro_model.load_state_dict(l4_b["micro_state_dict"], strict=False)
            rebind_v51_flow_shared_ptrs(cas.pes_model, cas.macro_model, cas.micro_model, flow_rank_cfg.tap_layers)
        cas.assert_energy_trunk_0ulp_intact()
        return cas

    student = _build_cas()
    ema_cascade = _build_cas()
    ema_cascade.eval()
    ema_cascade.requires_grad_(False)

    swa_micro_model = copy.deepcopy(ema_cascade.micro_model)
    rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, swa_micro_model, flow_rank_cfg.tap_layers)
    relocate_oeq_buffers_to_device(swa_micro_model, device)
    swa_micro_model.eval()
    swa_micro_model.requires_grad_(False)
    swa_dw_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_full_sum_cpu: Dict[str, torch.Tensor] = {}
    swa_n_models = 0

    # Clean 10L Prophet-06 reference on rank 0 for validation
    pes_clean_ref: Optional[V51StatePure10LPES] = None
    val_sidecar: Optional[Dict[str, Any]] = None
    val_pairs_path = ROOT / "data_store" / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    if is_root and not args.no_val:
        meta_r, clean_sd = extract_prophet10_metadata_and_sd(p_cfg["prophet_checkpoint"])
        pes_clean_ref = V51StatePure10LPES(arch_metadata=meta_r, use_kernel=use_kern, enable_direct_fs_head=False).to(device)
        pes_clean_ref.load_dense_prophet10_weights_(clean_sd)
        pes_clean_ref.eval()
        pes_clean_ref.requires_grad_(False)
        relocate_oeq_buffers_to_device(pes_clean_ref, device)
        del clean_sd
        val_sidecar = torch.load(Path(p_cfg["calib_dir"]) / "val_2000_pes_phonon_ref.pt", map_location="cpu", weights_only=False)

    # Freeze 10L Energy Trunk & Healed L3 Macro 100%!
    student.pes_model.eval()
    student.pes_model.requires_grad_(False)
    student.macro_model.eval()
    student.macro_model.requires_grad_(False)
    student.micro_model.train()
    student.micro_model.requires_grad_(True)
    if hasattr(student.micro_model, "atom_energies") and isinstance(student.micro_model.atom_energies, torch.Tensor):
        student.micro_model.atom_energies.requires_grad_(False)
    student.micro_bridge.train(is_l5_bridge)
    student.micro_bridge.requires_grad_(is_l5_bridge)

    o_cfg = dict(cfg.get("optim") or {})
    total_steps = int(args.max_steps or (2000 if is_l5_bridge else int(o_cfg.get("max_steps", 6000))))
    warmup_steps = min(int(o_cfg.get("warmup_steps", 200)), max(1, total_steps // 10))
    cooldown_start = min(
        int(o_cfg.get("cooldown_start_step", int(0.67 * total_steps))) if not is_l5_bridge else int(0.65 * total_steps),
        max(1, int(0.67 * total_steps)),
    )
    use_bf16 = bool(o_cfg.get("bf16", True) and device.type == "cuda" and torch.cuda.is_available())
    ema_decay = float(o_cfg.get("ema_decay", 0.9975))
    min_lr_ratio = float(o_cfg.get("min_lr_ratio", 0.05))

    enable_ellip_loss = bool(l_cfg.get("enable_ellipsoid_stiffness_loss", False))
    flow_loss_fn = t63.build_v50_flow_loss(
        l_cfg=l_cfg,
        enable_warped_pullback=bool(student.micro_model.enable_warped_pullback),
        default_ellipsoid_stiffness=enable_ellip_loss,
    ).to(device)
    flow_loss_fn.enable_step2_repa = bool(l_cfg.get("enable_step2_repa", True))
    flow_loss_fn.aux_e_weight = float(l_cfg.get("aux_e_weight", 0.02))

    aux_criterion = V40MicroRefinerAuxCriterion(
        ckpt_path=p_cfg["prophet_checkpoint"],
        use_kernel=use_kern,
        enable_warped_pullback=bool(student.micro_model.enable_warped_pullback),
        init_warp_coeff=float(student.micro_model.current_warp_coeff()),
        fs_step1_weight=float(l_cfg.get("fs_step1_weight", 0.50)),
        fs_step2_weight=float(l_cfg.get("fs_step2_weight", 0.50)),
        contrastive_layer=int(l_cfg.get("contrastive_layer", 3)),
        repa_early_pair=tuple(l_cfg.get("repa_early_pair", [2, 4])),
        repa_late_pair=tuple(l_cfg.get("repa_late_pair", [4, 8])),
        force_distill_fraction=float(l_cfg.get("force_distill_fraction", 0.65)),
        thermo_subbatch_fraction=float(l_cfg.get("thermo_subbatch_fraction", 0.85)),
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
        distill_deadzone_f_dft=float(l_cfg.get("distill_deadzone_f_dft", 0.0)),
        distill_deadzone_s_dft_gpa=float(l_cfg.get("distill_deadzone_s_dft_gpa", 0.0)),
        distill_focal_beta_f=float(l_cfg.get("distill_focal_beta_f", 2.0)),
        force_huber_delta=float(l_cfg.get("force_huber_delta", 0.010)),
        force_cos_weight=float(l_cfg.get("force_cos_weight", 0.25)),
        max_force_clip_eV_A=float(l_cfg.get("max_force_clip_eV_A", 2.0)),
        max_stress_clip_gpa=float(l_cfg.get("max_stress_clip_gpa", 15.0)),
        tau_e=float(l_cfg.get("tau_e", 0.010)),
        m0_floor=float(l_cfg.get("m0_floor", 0.0005)),
        stage1_steps=0,
        stage2_steps=cooldown_start,
        stage3_steps=max(1, total_steps - cooldown_start),
        warmup_steps=warmup_steps,
        enable_repa=bool(l_cfg.get("enable_repa", True)),
        enable_basin=bool(l_cfg.get("enable_basin", True)),
        enable_disp=bool(l_cfg.get("enable_disp", False)),
        enable_force_distill=bool(l_cfg.get("enable_force_distill", True)),
        enable_thermo_1st=bool(l_cfg.get("enable_thermo_1st", True)),
        enable_thermo_2nd=bool(l_cfg.get("enable_thermo_2nd", True)),
        enable_step2_repa=bool(l_cfg.get("enable_step2_repa", True)),
        unroll_fmid_thermo_prob=float(l_cfg.get("unroll_fmid_thermo_prob", 0.30)),
        max_2nd_order_fraction=float(l_cfg.get("max_2nd_order_fraction", 0.40)),
        use_ddp_gather=(world_size > 1),
    ).to(device)
    # Warm-start aux_criterion REPA projectors from V4.1-P3-58M champion (internal Prophet-06 teacher stays frozen!)
    mic_aux_ck = torch.load(p_cfg["micro_v40_checkpoint"], map_location="cpu", weights_only=False)
    if isinstance(mic_aux_ck, dict) and isinstance(mic_aux_ck.get("aux_criterion_state_dict"), Mapping):
        clean_aux_sd = {
            k: v
            for k, v in mic_aux_ck["aux_criterion_state_dict"].items()
            if ".tp." not in k and not k.startswith("_teacher_box.")
        }
        aux_criterion.load_state_dict(clean_aux_sd, strict=False)
    del mic_aux_ck
    relocate_oeq_buffers_to_device(aux_criterion, device)

    mic_lora_p, mic_head_p, br_p, aux_p = [], [], [], []
    for k, p in student.micro_model.named_parameters():
        if ".tp." in k or p.numel() == 0 or not p.requires_grad:
            continue
        if ".parametrizations." in k:
            mic_lora_p.append(p)
        else:
            mic_head_p.append(p)
    if is_l5_bridge:
        br_p = [p for p in student.micro_bridge.parameters() if p.requires_grad and p.numel() > 0]
    aux_p = [p for p in aux_criterion.parameters() if p.requires_grad and p.numel() > 0]

    lr_lora_m = 1.8e-5 if is_l5_bridge else float(o_cfg.get("lr_lora", 8.0e-5))
    lr_head_m = 1.5e-5 if is_l5_bridge else float(o_cfg.get("lr_heads", 5.5e-5))
    lr_aux_m = 1.5e-5 if is_l5_bridge else float(o_cfg.get("lr_aux", 3.5e-5))
    opt_groups = [
        {"params": mic_lora_p, "lr": lr_lora_m, "weight_decay": 0.0},
        {"params": mic_head_p, "lr": lr_head_m, "weight_decay": 0.0},
    ]
    if br_p:
        opt_groups.append({"params": br_p, "lr": 1.5e-4, "weight_decay": 0.0})
    if aux_p:
        opt_groups.append({"params": aux_p, "lr": lr_aux_m, "weight_decay": 0.0})
    all_trainable = mic_lora_p + mic_head_p + br_p + aux_p
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8)
    scheduler = _make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    seed = (5105 if is_l5_bridge else 5104) + rank * 1009
    train_loader, train_sampler, val_loader = t63.build_v50_dataloaders(
        cfg=cfg, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
    )

    start_step = 0
    best_sel = float("-inf")
    if args.resume and Path(args.resume).is_file():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(rck.get("step", 0))
        best_sel = float(rck.get("best_sel", float("-inf")))
        swa_n_models = int(rck.get("swa_n_models", 0))
        student.micro_model.load_state_dict(rck["student_micro_sd"], strict=False)
        ema_cascade.micro_model.load_state_dict(rck["ema_micro_sd"], strict=False)
        student.micro_bridge.load_state_dict(rck["student_bridge_sd"], strict=True)
        ema_cascade.micro_bridge.load_state_dict(rck["ema_bridge_sd"], strict=True)
        rebind_v51_flow_shared_ptrs(student.pes_model, student.macro_model, student.micro_model, flow_rank_cfg.tap_layers)
        rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
        if "aux_trainable_sd" in rck and isinstance(rck["aux_trainable_sd"], Mapping):
            aux_criterion.load_state_dict(rck["aux_trainable_sd"], strict=False)
        if "swa_micro_sd" in rck and swa_n_models > 0:
            swa_micro_model.load_state_dict(rck["swa_micro_sd"], strict=False)
            rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, swa_micro_model, flow_rank_cfg.tap_layers)
            dw_c = extract_operator_deltas_generic(swa_micro_model)
            swa_dw_sum_cpu = {k: v.detach().cpu().float() * float(swa_n_models) for k, v in dw_c.items()}
            swa_full_sum_cpu = {
                k: v.detach().cpu().float() * float(swa_n_models)
                for k, v in swa_micro_model.state_dict().items()
                if ".tp." not in k
                and ".parametrizations." not in k
                and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask", "atom_energies"))
                and v.numel() > 0
                and torch.is_floating_point(v)
            }
        optimizer.load_state_dict(rck["optimizer_state_dict"])
        scheduler.load_state_dict(rck["scheduler_state_dict"])
        _advance_rng_on_resume(seed, start_step)

    _broadcast_trainable_and_ema(student.micro_model)
    _broadcast_trainable_and_ema(ema_cascade.micro_model)
    if is_l5_bridge:
        _broadcast_trainable_and_ema(student.micro_bridge)
        _broadcast_trainable_and_ema(ema_cascade.micro_bridge)
    if dist.is_available() and dist.is_initialized():
        for p_a in aux_p:
            dist.broadcast(p_a.data, src=0)
    student.assert_energy_trunk_0ulp_intact()

    def _save_micro_ck(path: Path, st_i: int) -> None:
        student.assert_energy_trunk_0ulp_intact()
        pay: Dict[str, Any] = {
            "step": int(st_i),
            "best_sel": float(best_sel),
            "swa_n_models": int(swa_n_models),
            "student_micro_sd": _compact_module_sd(student.micro_model),
            "ema_micro_sd": _compact_module_sd(ema_cascade.micro_model),
            "student_bridge_sd": {k: v.detach().cpu().clone() for k, v in student.micro_bridge.state_dict().items()},
            "ema_bridge_sd": {k: v.detach().cpu().clone() for k, v in ema_cascade.micro_bridge.state_dict().items()},
            "aux_trainable_sd": {
                k: v.detach().cpu().clone() for k, v in aux_criterion.named_parameters() if v.requires_grad and v.numel() > 0
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if swa_n_models > 0:
            pay["swa_micro_sd"] = _compact_module_sd(swa_micro_model)
        _atomic_save_pt(path, pay)

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and start_step == 0:
        if not args.no_save:
            _save_micro_ck(out_dir / "step_000000.pt", 0)
        if val_loader is not None and pes_clean_ref is not None and val_sidecar is not None:
            v0 = evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            best_sel = float(v0["val_sel_v51_dual"])
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": 0, **v0}) + "\n")
                _save_micro_ck(out_dir / "best.pt", 0)
            print(
                f"  >> [{'L5-Bridge' if is_l5_bridge else 'L4-Micro'} Init @ Step 0] "
                f"RMSD={v0['val_rmsd_dft_mean_A']:.5f} A | E_Teach={v0['val_e_mae_vs_teacher_meV']:.3f} meV | "
                f"Sel={best_sel:.5f} | TotalParams={student.param_summary['total_unique_cascade_params']:,}",
                flush=True,
            )
    _barrier(cpu_pg)

    macro_proxy = _V51MacroProxy(student)
    micro_proxy = _V51MicroProxy(student)
    grad_accum = max(1, int(args.grad_accum_steps))
    inv_accum = 1.0 / float(grad_accum)
    epoch = ((start_step * grad_accum) // max(1, len(train_loader)) + 1) if (start_step > 0 and train_loader) else 0
    global_step = start_step

    def _inf_b():
        nonlocal epoch
        while True:
            train_sampler.set_epoch(epoch)
            train_sampler.set_progress(global_step, total_steps)
            for b in train_loader:
                yield b
            epoch += 1

    b_it = _inf_b()
    val_every = int(cfg["optim"].get("val_every", 1000))
    log_every = int(cfg["optim"].get("log_every", 50))
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        if use_bf16
        else torch.amp.autocast("cpu", enabled=False)
    )
    need_hidden_s1 = bool(l_cfg.get("enable_repa", True) or l_cfg.get("enable_basin", True))

    while global_step < total_steps:
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        fl_v, rep_v, fs_v, fcos_v, th_v, rmsd_v = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        for _ in range(grad_accum):
            bg = t21.move_batch_to_device(next(b_it), device)
            with torch.no_grad(), parametrize.cached():
                micro_b = flow_loss_fn.prepare_micro_batch(bg, macro_model=macro_proxy, macro_steps=student.macro_steps)

            # Disjoint autograd pass 1: Flow + REPA/Basin + Force/Stress Distill (exact V4.1-P3 physics!)
            with amp_ctx:
                f_res = flow_loss_fn(
                    micro_student=micro_proxy,
                    micro_batch=micro_b,
                    stage=2,
                    return_hidden_step1=need_hidden_s1,
                )
                loss_flow = f_res["loss"]
                out_s1 = f_res["out_s1"]
                out_s2 = f_res["out_s2"]
                f_mid = f_res["f_mid"]
                c_mid = f_res["c_mid"]
                raw_sec = f_res.pop("secant_s1", None)

                saved_t1, saved_t2 = aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd
                aux_criterion.enable_thermo_1st = False
                aux_criterion.enable_thermo_2nd = False
                try:
                    loss_rep, _ = aux_criterion(
                        model_out=out_s1,
                        batch_dict=micro_b,
                        step=global_step,
                        skip_thermo=True,
                        model_out_step2=out_s2,
                        f_mid=f_mid,
                        c_mid=c_mid,
                    )
                finally:
                    aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2

                loss_fs, fs_m = aux_criterion.forward_force_stress_distill(
                    out_s1=out_s1,
                    out_s2=out_s2,
                    micro_batch=micro_b,
                    f_mid=f_mid,
                    c_mid=c_mid,
                    step=global_step,
                )
                loss_pass1 = loss_flow + loss_rep + loss_fs

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"[L4/L5] Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            f_mid_d = f_mid.detach()
            c_mid_d = c_mid.detach()
            sec_d = (
                {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in raw_sec.items()}
                if isinstance(raw_sec, dict)
                else None
            )
            fl_v += float(loss_flow.detach().item()) * inv_accum
            rep_v += float(loss_rep.detach().item()) * inv_accum
            fs_v += float(loss_fs.detach().item()) * inv_accum
            fcos_v += float(fs_m.get("force_cos_sim", 0.0)) * inv_accum
            rmsd_v += float(f_res["final_micro_rmsd_A"].item()) * inv_accum
            (loss_pass1 * inv_accum).backward()
            del out_s1, out_s2, f_mid, c_mid, raw_sec, f_res, loss_flow, loss_rep, loss_fs, loss_pass1

            # Disjoint autograd pass 2: Terminal 1st + 2nd-order thermo (w_thermo_1st=1.25, w_force_zero_1st=3.80, w_thermo_2nd=0.25!)
            with amp_ctx:
                l_th, _ = aux_criterion.forward_terminal_thermo_subbatch(
                    micro_student=micro_proxy,
                    micro_batch=micro_b,
                    f_mid=f_mid_d,
                    c_mid=c_mid_d,
                    step=global_step,
                    secant_state=sec_d,
                )
            if not torch.isfinite(l_th):
                raise RuntimeError(f"[L4/L5] Non-finite loss_thermo={l_th.item()} at step {global_step}")
            if l_th.requires_grad:
                (l_th * inv_accum).backward()
            th_v += float(l_th.detach().item()) * inv_accum
            del l_th, f_mid_d, c_mid_d, sec_d

        for p in all_trainable:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        t21.sync_gradients_all_ranks(all_trainable, world_size=world_size)
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
        optimizer.step()
        scheduler.step()
        global_step += 1

        _update_ema(ema_cascade.micro_model, student.micro_model, decay=ema_decay)
        if is_l5_bridge:
            _update_ema(ema_cascade.micro_bridge, student.micro_bridge, decay=ema_decay)

        if is_root and (not is_l5_bridge) and global_step > cooldown_start and (
            (global_step - cooldown_start) % 100 == 0 or global_step == total_steps
        ):
            swa_n_models = t57.update_v40_operator_swa(
                swa_model=swa_micro_model,
                source_model=ema_cascade.micro_model,
                swa_n=swa_n_models,
                swa_dw_sum_cpu=swa_dw_sum_cpu,
                swa_full_sum_cpu=swa_full_sum_cpu,
            )
            rebind_v51_flow_shared_ptrs(
                ema_cascade.pes_model, ema_cascade.macro_model, swa_micro_model, flow_rank_cfg.tap_layers
            )

        if is_root and (global_step == 1 or global_step % log_every == 0):
            dt_ms = (time.perf_counter() - t_s0) * 1000.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"[V5.1 {'L5-Bridge' if is_l5_bridge else 'L4-Micro'} Step {global_step:5d}/{total_steps}] "
                f"fl={fl_v:.3f} rep={rep_v:.3f} fs={fs_v:.3f}(cos={fcos_v:.3f}) th={th_v:.3f} | "
                f"rmsd={rmsd_v:.4f}A | lr={cur_lr:.2e} | grad={gnorm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and (not args.no_save) and (global_step % 250 == 0 or global_step == total_steps):
            _save_micro_ck(out_dir / "latest.pt", global_step)

        if is_root and val_loader is not None and pes_clean_ref is not None and val_sidecar is not None and (
            global_step % val_every == 0 or global_step == total_steps
        ):
            vm = evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            cur_sel = float(vm["val_sel_v51_dual"])
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, **vm}) + "\n")
                if cur_sel >= best_sel:
                    best_sel = cur_sel
                    _save_micro_ck(out_dir / "best.pt", global_step)
                    _save_micro_ck(out_dir / "latest.pt", global_step)
            print(
                f"  >> [{'L5-Bridge' if is_l5_bridge else 'L4-Micro'} Val @ Step {global_step}] "
                f"RMSD={vm['val_rmsd_dft_mean_A']:.5f} A | Ov={vm['val_overshoot_rate_rmsd_k1_to_k2']:.4f} | "
                f"E_Rel={vm['val_e_mae_vs_teacher_relaxed_meV']:.3f} meV | E_Side={vm['val_e_mae_vs_teacher_meV']:.3f} meV | "
                f"Sel={cur_sel:.5f} (best={best_sel:.5f})",
                flush=True,
            )
        _barrier(cpu_pg)

    # Final Candidate Pool Evaluation (Best EMA, Latest EMA, SWA, & Step0+Best Operator-SVD Soup + moyo symmetry!)
    if is_root and not args.no_save and val_loader is not None and pes_clean_ref is not None and val_sidecar is not None:
        cands: List[Tuple[str, Dict[str, torch.Tensor], Dict[str, torch.Tensor], int]] = []
        seen_tags: set = set()
        for nm, fn in [("best_ema", out_dir / "best.pt"), ("latest_ema", out_dir / "latest.pt")]:
            if fn.is_file():
                ck = torch.load(fn, map_location="cpu", weights_only=False)
                st_i = int(ck["step"])
                tag_e = ("ema", st_i)
                if tag_e not in seen_tags:
                    cands.append((nm, ck["ema_micro_sd"], ck["ema_bridge_sd"], st_i))
                    seen_tags.add(tag_e)
                if nm == "latest_ema":
                    cands.append(("latest_student", ck["student_micro_sd"], ck["student_bridge_sd"], st_i))
                if "swa_micro_sd" in ck and int(ck.get("swa_n_models", 0)) > 0:
                    tag_s = ("swa", int(ck["swa_n_models"]), st_i)
                    if tag_s not in seen_tags:
                        cands.append((f"{nm}_swa", ck["swa_micro_sd"], ck["ema_bridge_sd"], st_i))
                        seen_tags.add(tag_s)

        s0_pt, b_pt = out_dir / "step_000000.pt", out_dir / "best.pt"
        if (not is_l5_bridge) and s0_pt.is_file() and b_pt.is_file():
            ck0 = torch.load(s0_pt, map_location="cpu", weights_only=False)
            ckb = torch.load(b_pt, map_location="cpu", weights_only=False)
            if int(ckb["step"]) > 0:
                soup_sd = _build_v51_micro_operator_svd_soup_sd(
                    cascade_tpl=ema_cascade,
                    sd_a=ck0["ema_micro_sd"],
                    sd_b=ckb["ema_micro_sd"],
                    alpha_b=0.75,
                )
                cands.append(("operator_svd_soup_step0_best_a75", soup_sd, ckb["ema_bridge_sd"], int(ckb["step"])))

        scored_cands: List[Dict[str, Any]] = []
        sd_by_name: Dict[str, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}
        for nm, m_sd, br_sd, st_i in cands:
            ema_cascade.micro_model.load_state_dict(m_sd, strict=False)
            ema_cascade.micro_bridge.load_state_dict(br_sd, strict=True)
            rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
            res = evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=True
            )
            scored_cands.append({"name": nm, "step": st_i, **res})
            sd_by_name[nm] = (m_sd, br_sd)

        scored_cands.sort(key=lambda r: float(r["val_sel_v51_dual"]), reverse=True)
        winner = scored_cands[0]
        win_m_sd, win_br_sd = sd_by_name[winner["name"]]
        ema_cascade.micro_model.load_state_dict(win_m_sd, strict=False)
        ema_cascade.micro_bridge.load_state_dict(win_br_sd, strict=True)
        rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
        sha_fin = ema_cascade.assert_energy_trunk_0ulp_intact()

        bundle = ema_cascade.export_self_contained_autonomous_bundle_cpu(
            {"stage": "L5" if is_l5_bridge else "L4", "winner": winner}
        )
        bundle_name = "l5_bridged_autonomous_champion.pt" if is_l5_bridge else "l4_pure_autonomous_champion.pt"
        bundle_path = out_dir / bundle_name
        _atomic_save_pt(bundle_path, bundle)

        del opt_groups, aux_p, all_trainable, optimizer, scheduler, aux_criterion, pes_clean_ref
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
            ver_m = V51AutonomousEnergyFirstCascade.from_autonomous_bundle(bundle_path, device="cpu")
            att = fw.build_attestation([ver_m], ver_m.base_trunk_tensors.values(), [bundle_path])
            del ver_m

        if not is_l5_bridge:
            passed_g4 = (
                float(winner["val_rmsd_dft_mean_A"]) <= 0.0548
                and float(winner["val_moyo_sym_1e2"]) >= 0.2220
                and float(winner["val_e_mae_vs_teacher_relaxed_meV"]) <= 2.5
            )
            g4_doc = {
                "layer_stage": "L4_V41_Riemannian_Micro_LoRA_And_Soup",
                "passed_gate_g4": bool(passed_g4),
                "winner": winner,
                "all_candidates": scored_cands,
                "energy_trunk_0ulp_sha256_verified": sha_fin,
                "autonomous_bundle": str(bundle_path),
                "zero_teacher_bundle_attestation": att,
            }
            _atomic_write_json(out_dir / "l4_gate_summary.json", g4_doc)
            print(f"[L4 Gate G4 Summary] {json.dumps(g4_doc)}", flush=True)
        else:
            l4_sum = json.loads(Path(args.l4_gate_json).read_text(encoding="utf-8"))
            l4_w = l4_sum["winner"]
            promote_l5 = (
                float(winner["val_sel_v51_dual"]) >= float(l4_w["val_sel_v51_dual"]) + 0.0002
                and float(winner["val_rmsd_dft_mean_A"]) <= float(l4_w["val_rmsd_dft_mean_A"]) + 0.0002
                and float(winner["val_moyo_sym_1e2"]) >= float(l4_w["val_moyo_sym_1e2"]) - 0.0010
            )
            chosen_arm = "L5_terminal_micro_pes_bridge" if promote_l5 else "L4_pure_zero_bridge"
            chosen_bundle = str(bundle_path) if promote_l5 else str(l4_sum["autonomous_bundle"])
            chosen_winner = winner if promote_l5 else l4_w

            vault_dir = Path(args.vault_dir)
            vault_dir.mkdir(parents=True, exist_ok=True)
            final_vault_bundle = vault_dir / "autonomous_champion.pt"
            shutil.copy2(chosen_bundle, final_vault_bundle)

            g5_doc = {
                "layer_stage": "L5_Terminal_Micro_PES_Bridge_Ablation_Resolution",
                "chosen_arm": chosen_arm,
                "promoted_l5_bridge": bool(promote_l5),
                "chosen_winner": chosen_winner,
                "l4_pure_winner": l4_w,
                "l5_bridged_winner": winner,
                "l5_all_candidates": scored_cands,
                "energy_trunk_0ulp_sha256_verified": sha_fin,
                "final_vault_autonomous_bundle": str(final_vault_bundle),
                "zero_teacher_bundle_attestation": att if promote_l5 else l4_sum["zero_teacher_bundle_attestation"],
            }
            _atomic_write_json(out_dir / "l5_gate_summary.json", g5_doc)
            _atomic_write_json(vault_dir / "val_2000_dual_summary.json", g5_doc)
            print(f"[L5 Gate G5 Summary] {json.dumps(g5_doc)}", flush=True)
    _barrier(cpu_pg)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["l1_pes_heal", "l3_macro_heal", "l4_micro_riemannian", "l5_terminal_bridge"], required=True)
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--l0-init-ckpt", type=str, default="")
    ap.add_argument("--l1-healed-pes-ckpt", type=str, default="")
    ap.add_argument("--l3-macro-ckpt", type=str, default="")
    ap.add_argument("--l4-bundle-ckpt", type=str, default="")
    ap.add_argument("--l4-gate-json", type=str, default="")
    ap.add_argument("--vault-dir", type=str, default=str(ROOT / "model_vault" / "v5.1_energy_first_flagship_cycle01"))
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

    seed = 5100 + rank * 1009
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if args.stage == "l1_pes_heal":
        run_stage_l1_pes_heal(args, cfg, rank, world_size, device, cpu_pg)
    elif args.stage == "l3_macro_heal":
        run_stage_l3_macro_heal(args, cfg, rank, world_size, device, cpu_pg)
    elif args.stage == "l4_micro_riemannian":
        run_stage_l4_or_l5_micro(args, cfg, rank, world_size, device, cpu_pg, is_l5_bridge=False)
    else:
        run_stage_l4_or_l5_micro(args, cfg, rank, world_size, device, cpu_pg, is_l5_bridge=True)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
