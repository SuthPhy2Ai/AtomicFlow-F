#!/usr/bin/env python3
"""Progressive Layer-by-Layer Trainer for `AtomicFlow V5.3` (`L1-v5.3` -> `L3-v5.3` -> `L4-v5.3`).

Physics-Driven Upgrades Over `V5.2` (`CPS = 0.91361 / 0.90297 #11 -> Target Global Top 10 / #9 >= 0.918`,
Strictly `< 62,296,064` unique params, `100%` Zero-Teacher, `0` FIRE steps, `100%` Triple Zero-Leakage):
  1. **Stage `L1-v5.3` (`l1_v53_5pt_anharmonic_pes`, `10,000` steps)**:
     - Warm-starts from `V5.2 L1`'s `1.3913 meV` `10L` `ASVDTrunk2D` trunk (`adb3b746...`).
     - Enforces **100% Triple Zero-Leakage** across ALL 7 `train_lmdb_dirs` + `mptrj_pool` (`>= 103` `PhononDB-103`
       IDs + `Val 2000` strictly excluded, `0%` WBM).
     - **Fixes `Diag A` `-0.500 / -0.844 meV` OOD Overbinding Drift**: Enables `overbind_penalty_weight = 0.45` on
       near-hull metastable `MPtrj` crystals PLUS an explicit off-equilibrium / multi-transmute OOD anti-overbinding
       term (`relu(E_tea - E_stu)`) alongside DDP global zero-bias `FP64` anchor (`bias_anchor = 2.50`, `huber_beta = 0.0012`).
     - **Fixes `Diag B` `37%–96%` Rocksalt Halide `FC3` Error & `0.17–0.45 GPa` Soft-Salt Stress Offset**:
       Uses **5-Point Localized Symmetry-Breaking `(0, ±δ, ±2δ)` Richardson `FC2 + Dual-Amplitude FC3`** distillation
       (`55%` localized 1–2 atom kicks breaking cubic inversion symmetry just like `phono3py`, `<= 4` cryst / `<= 112`
       atoms -> `<= 560` double-backward atoms `< 45 GiB` VRAM, hard `2 <= na_i <= 112` OOM/DDP guard) + adjacent
       4-interval Cauchy-Born trapezoidal work consistency `(0→±δ→±2δ)` + **`3×` stronger conservative stress &
       equilibrium `σ(0)` (`s0_gpa = 0.10 GPa`) supervision** on soft polar halides/hydrides/chalcogenides & III-V
       antimonides (`Ga/Al/In + Sb/As/P`). Permanently locks `0.000 ULP SHA-256`.
  2. **Stage `L3-v5.3` (`l3_v53_macro_heal`, `6,000` steps)**:
     - Warm-starts from `V5.2`'s `0.05747 Å` Macro champion onto locked `L1-v5.3` under **`boost_v53`** ranks
       (`62,252,572 < 62,296,064`, `+43,492` safety margin, `312` shared ptrs!) with full `V33SymBreakMacroAuxCriterion`,
       `V3.6` velocity KD, `bf16`, and `Operator-SVD SWA` -> **`Gate G3-v53` (`<= 0.0568 Å`)**.
  3. **Stage `L4-v5.3` (`l4_v53_micro_k3_riemannian`, `10,000` steps)**:
     - Warm-starts from `V5.2`'s `0.05467 Å` Micro champion projected into wider `boost_v53` Micro ranks
       (`micro_r_ffn_hot=72, micro_r_ada=40, micro_r_mix_scalars=40`, strictly `< 62,296,064`).
     - Full `V4.1-P3` Riemannian physics (`forward_force_stress_distill`, `REPA/Step2-REPA`, `Basin`, `Thermo 1st/2nd`)
       PLUS a **disjoint 3-Step Unrolled Terminal Polish Pass (`K_micro = 3`: `lam = 1/3 -> 1/2 -> 1.0`, `0` FIRE!)**
       with tight zero-deadzone lattice-strain (`lambda_lattice = 14.0`) and Step-3 `forward_terminal_thermo_subbatch`
       (`F -> 0, σ -> 0`) supervision to crush soft-salt `+0.4% to +1.7%` residual volume/stress errors!
     - **Controlled `Gate G4-v53` `K=2` vs `K=3` Tournament on `Static Val 2,000`**: Evaluates every candidate at BOTH
       `micro_steps = 2` and `micro_steps = 3` (RMSD, `moyo 1e-2 / 1e-5`, `E_Rel`, residual `fmax/smax`) and exports the
       winning pure-student bundle (`ZeroTeacherFirewall(strict=True)`) directly to `model_vault/v5.3_top10_flagship_cycle01/autonomous_champion.pt`!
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

import numpy as np
import torch
import torch.distributed as dist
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
p69 = importlib.import_module("69_train_v51_energy_first_cascade")
p71 = importlib.import_module("71_train_v52_anharmonic_cascade")

from prophet_flow.eval.zero_teacher_firewall import (
    EV_PER_A3_TO_GPA,
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
)
from prophet_flow.losses.v33_symbreak_macro_loss import (
    V33SymBreakMacroAuxCriterion,
    V33SymBreakMacroFlowLoss,
)
from prophet_flow.losses.v40_stiffness_ellipsoid_loss import V40MicroRefinerAuxCriterion
from prophet_flow.losses.v50_multitask_pes_flow_loss import (
    asinh_charbonnier_stress_loss,
    asinh_charbonnier_vec_loss,
    build_paired_phonon_and_voigt_twins,
    cauchy_born_trapezoidal_work_loss,
    stoichiometry_safe_energy_loss,
)
from prophet_flow.losses.v53_anharmonic_5pt_loss import (
    build_v53_5pt_anharmonic_quintets,
    build_v53_priority_species_index_sets,
    compute_v53_priority_graph_mask,
    is_v53_soft_anharmonic_species_list,
    supercell_tile_factors_for_atom_count,
    symmetric_5pt_fc2_fc3_stress_loss,
    tile_small_crystals_to_supercell_for_5pt,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    mod_unit_interval,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    right_log_metric_strain,
)
from prophet_flow.models.v35_blocklora_micro import V35BlockLoRARankConfig, _clean_checkpoint_sd
from prophet_flow.models.v36_duallora_cascade import (
    build_v36_blocklora_macro_model,
    extract_operator_deltas_generic,
    extract_v27_base_trunk_tensors,
)
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51AutonomousEnergyFirstCascade,
    V51EnergyTrunkASVDConfig,
    V51FlowDualLoRARankConfig,
    V51StatePure10LPES,
    extract_prophet10_metadata_and_sd,
    rebind_v51_flow_shared_ptrs,
    relocate_oeq_buffers_to_device,
)


def _score_l1_v53(vm: Mapping[str, Any]) -> float:
    v2k_mae = float(vm.get("val2000_eq_e_mae_vs_teacher_meV", vm["val_e_mae_vs_teacher_meV"]))
    v2k_bias = abs(float(vm.get("val2000_eq_e_bias_vs_teacher_meV", vm["val_e_bias_vs_teacher_meV"])))
    side_e = float(vm["val_e_mae_vs_teacher_meV"])
    side_bias = abs(float(vm.get("val_e_bias_vs_teacher_meV", 0.0)))
    f_ph = float(vm["val_f_mae_phonon_meV_A"])
    k_srme = float(vm["val_k_phonon_srme_proxy"])
    return round(
        -1.0 * v2k_mae - 0.50 * v2k_bias - 0.25 * side_e - 0.35 * side_bias - 0.08 * f_ph - 15.0 * k_srme,
        6,
    )


def _score_k_comparable(res: Mapping[str, Any]) -> float:
    """Cross-K-comparable selection score removing the `ov_m` step-position artifact (`k_u==0`: `1/2` for K=2 vs `1/3` for K=3)."""
    return round(
        float(res["val_sel_v51_dual"]) + 0.0125 * float(res.get("val_overshoot_rate_rmsd_k1_to_k2", 0.0)),
        6,
    )


def _zero_com_vec(v: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    bt_l = batch.long()
    cnt = torch.bincount(bt_l, minlength=num_graphs).clamp_min(1).to(v.dtype)
    sm = torch.zeros((num_graphs, v.shape[-1]), dtype=v.dtype, device=v.device)
    sm.index_add_(0, bt_l, v)
    return v - (sm / cnt.unsqueeze(-1)).index_select(0, bt_l)


def _radial_deadzone_vec(err: torch.Tensor, dz_node: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.norm(err, dim=-1).clamp_min(1e-12)
    return err * (F.relu(norm - dz_node) / norm).unsqueeze(-1)


def _radial_deadzone_mat(err: torch.Tensor, dz_graph: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.norm(err.reshape(err.shape[0], 9), dim=-1).clamp_min(1e-12)
    return err * (F.relu(norm - dz_graph) / norm).view(-1, 1, 1)


_NODE_KEYS = frozenset({
    "species", "atomic_numbers", "frac_t", "frac_1", "frac_0", "frac_target_step",
    "forces_t", "forces_1", "forces_target", "batch",
})


def _slice_micro_subbatch(
    micro_b: Mapping[str, Any],
    sub_frac: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Slices a clean random subbatch of graphs from `micro_b` (handling `N == B` cleanly via explicit node keys!)."""
    bt = micro_b["batch"].long()
    B = int(micro_b["cell_t"].shape[0])
    n_sub = max(2, min(B, int(round(B * float(sub_frac)))))
    if n_sub >= B:
        return dict(micro_b)

    sel_g, _ = torch.sort(torch.randperm(B, device=device)[:n_sub])
    rm = torch.full((B,), -1, dtype=torch.long, device=device)
    rm[sel_g] = torch.arange(n_sub, dtype=torch.long, device=device)
    b_sub = rm.index_select(0, bt)
    m_node = b_sub >= 0

    out: Dict[str, Any] = {}
    for k, v in micro_b.items():
        if k == "batch":
            out[k] = b_sub[m_node]
        elif k == "num_graphs":
            out[k] = int(n_sub)
        elif isinstance(v, torch.Tensor):
            if k in _NODE_KEYS and v.ndim >= 1 and int(v.shape[0]) == int(bt.shape[0]):
                out[k] = v[m_node]
            elif v.ndim >= 1 and int(v.shape[0]) == B:
                out[k] = v.index_select(0, sel_g)
            else:
                out[k] = v
        else:
            out[k] = v
    return out


# ==================== STAGE L1-v5.3: ZERO-BIAS OVERBINDING + 5-PT LOCALIZED FC2+FC3 10L PES ====================
def run_stage_l1_v53_5pt_anharmonic(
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
    l1_cfg = dict(cfg.get("l1_v53") or {})
    use_kern = bool(device.type == "cuda" and torch.cuda.is_available())

    meta_ref, clean_sd = extract_prophet10_metadata_and_sd(p_cfg["prophet_checkpoint"])
    pes_clean_ref = V51StatePure10LPES(
        arch_metadata=meta_ref, use_kernel=use_kern, enable_direct_fs_head=False
    ).to(device)
    pes_clean_ref.load_dense_prophet10_weights_(clean_sd)
    pes_clean_ref.eval()
    pes_clean_ref.requires_grad_(False)
    relocate_oeq_buffers_to_device(pes_clean_ref, device)
    del clean_sd

    warm_path = Path(args.l1_warmstart_ckpt or p_cfg["v52_l1_healed_pes_ckpt"])
    warm_ck = torch.load(warm_path, map_location="cpu", weights_only=False)
    meta = dict(warm_ck["arch_metadata"])
    asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(warm_ck["asvd_config"])
    warm_sd = warm_ck.get("ema_pes_sd") or warm_ck["pes_state_dict"]

    def _build_student_pes(k_flag: bool) -> V51StatePure10LPES:
        m = V51StatePure10LPES(
            arch_metadata=meta, use_kernel=k_flag, enable_direct_fs_head=True
        ).to(device)
        m.apply_asvd_parametrization_(asvd_cfg)
        m.load_state_dict(warm_sd, strict=False)
        relocate_oeq_buffers_to_device(m, device)
        return m

    student_pes = _build_student_pes(use_kern)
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
                print(f"[L1-v5.3 OEQ Double-Backward Probe] Falling back to use_kernel=False ({exc_oeq})", flush=True)
            del student_pes
            torch.cuda.empty_cache()
            student_pes = _build_student_pes(False)

    ema_pes = _build_student_pes(use_kern)
    ema_pes.eval()
    ema_pes.requires_grad_(False)
    del warm_ck, warm_sd

    student_pes.train()
    student_pes.requires_grad_(True)
    if hasattr(student_pes, "atom_energies") and isinstance(student_pes.atom_energies, torch.Tensor):
        student_pes.atom_energies.requires_grad_(False)

    asvd_p, dense_p, dir_p = [], [], []
    for k, p in student_pes.named_parameters():
        if ".tp." in k or p.numel() == 0 or not p.requires_grad:
            continue
        if k.startswith("direct_fs_head."):
            dir_p.append(p)
        elif ".parametrizations." in k:
            asvd_p.append(p)
        else:
            dense_p.append(p)

    trunk_trainable = asvd_p + dense_p
    all_trainable = trunk_trainable + dir_p
    optimizer = torch.optim.AdamW(
        [
            {"params": asvd_p, "lr": float(l1_cfg.get("lr_asvd", 3.5e-5)), "weight_decay": 0.0},
            {"params": dense_p, "lr": float(l1_cfg.get("lr_dense", 3.5e-6)), "weight_decay": 0.0},
            {"params": dir_p, "lr": float(l1_cfg.get("lr_dir_head", 1.2e-4)), "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    total_steps = int(args.max_steps or l1_cfg.get("max_steps", 10000))
    warmup_steps = min(int(l1_cfg.get("warmup_steps", 250)), max(1, total_steps // 10))
    cooldown_start = min(int(l1_cfg.get("cooldown_start_step", int(0.60 * total_steps))), max(1, int(0.65 * total_steps)))
    min_lr_ratio = float(l1_cfg.get("min_lr_ratio", 0.05))
    ema_decay = float(l1_cfg.get("ema_decay", 0.9965))
    scheduler = p69._make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    seed = int(l1_cfg.get("seed", 5301)) + rank * 1009  # L1b: configurable so continue-training does not replay V5.3-L1 data order
    calib_dir = Path(p_cfg["calib_dir"])
    val_sidecar_full = torch.load(calib_dir / "val_2000_pes_phonon_ref.pt", map_location="cpu", weights_only=False)
    val_sidecar = val_sidecar_full if (is_root and not args.no_val) else None

    # 100% Provable Triple Zero-Leakage (`Val 2000` + `103/103 PhononDB-103` + `0% WBM`) across ALL LMDBs & MPtrj!
    excl_ids = p71._collect_val_exclude_ids(calib_dir)
    phonondb_ids = p71._load_phonondb103_exclude_ids(str(p_cfg.get("phonondb103_exclude_json", "")))
    excl_ids |= phonondb_ids

    vp_l1_path = ROOT / "data_store" / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    val_pairs_l1: Optional[List[Dict[str, Any]]] = None
    if is_root and (not args.no_val) and vp_l1_path.is_file():
        vp_raw = torch.load(vp_l1_path, map_location="cpu", weights_only=False)
        val_pairs_l1 = list(vp_raw if isinstance(vp_raw, list) else vp_raw.get("pairs", vp_raw))
        del vp_raw
    del val_sidecar_full

    train_loader, train_sampler, _, lmdb_excl_rows = p71._build_v52_zero_leakage_dataloaders(
        cfg=cfg, exclude_ids=excl_ids, rank=rank, world_size=world_size, device=device, seed=seed, no_val=True
    )

    prio_sets = build_v53_priority_species_index_sets(meta["atomic_numbers"])
    max_fmax_mp = float(l1_cfg.get("mptrj_max_fmax", 0.40))
    max_s_kbar = float(l1_cfg.get("mptrj_max_stress_kbar", 35.0))

    mptrj_pool: List[Dict[str, Any]] = []
    n_phonondb_excluded = 0
    mptrj_pt = calib_dir / "v50_mptrj_dft_frames.pt"
    if mptrj_pt.is_file():
        raw_mp = torch.load(mptrj_pt, map_location="cpu", weights_only=False)
        filtered_mp = []
        for fr in raw_mp:
            mid = str(fr.get("mp_id", fr.get("material_id", fr.get("traj_id", "")))).strip()
            toks_mid = p71._extract_mp_tokens(mid)
            if toks_mid & phonondb_ids:
                n_phonondb_excluded += 1
                continue
            if toks_mid & excl_ids:
                continue
            if (
                1 <= len(fr["species"]) <= 120
                and float(fr.get("fmax_vasp", 0.0)) <= max_fmax_mp
                and float(fr.get("stress_kbar_norm", 0.0)) <= max_s_kbar
            ):
                filtered_mp.append(fr)
        mptrj_pool = filtered_mp[rank::world_size]
        del raw_mp, filtered_mp
    n_prio_mp = sum(1 for fr in mptrj_pool if is_v53_soft_anharmonic_species_list(fr["species"], *prio_sets))
    if is_root:
        print(
            f"[L1-v5.3 Triple Zero-Leakage Corpus] Loaded {len(mptrj_pool):,} MPtrj frames/rank "
            f"(priority_soft_ionic_pnictide={n_prio_mp:,}, MPtrj PhononDB-103 excluded={n_phonondb_excluded:,}, "
            f"LMDB excluded={lmdb_excl_rows:,} from {len(phonondb_ids)} PhononDB-103 IDs, 0% WBM).",
            flush=True,
        )

    start_step = 0
    best_sel = float("-inf")
    if args.resume and Path(args.resume).is_file():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(rck.get("step", 0))
        best_sel = float(rck.get("best_sel", float("-inf")))
        student_pes.load_state_dict(rck["student_pes_sd"], strict=False)
        ema_pes.load_state_dict(rck["ema_pes_sd"], strict=False)
        optimizer.load_state_dict(rck["optimizer_state_dict"])
        scheduler.load_state_dict(rck["scheduler_state_dict"])
        p69._advance_rng_on_resume(seed, start_step)

    p69._broadcast_trainable_and_ema(student_pes)
    p69._broadcast_trainable_and_ema(ema_pes)

    def _save_l1_ck(path: Path, st_i: int) -> None:
        p69._atomic_save_pt(
            path,
            {
                "step": int(st_i),
                "best_sel": float(best_sel),
                "arch_metadata": dict(ema_pes.arch_metadata),
                "enable_direct_fs_head": True,
                "asvd_config": asvd_cfg.to_dict(),
                "student_pes_sd": p69._compact_module_sd(student_pes),
                "ema_pes_sd": p69._compact_module_sd(ema_pes),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
        )

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and val_sidecar is not None and start_step == 0:
        v0 = p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
        best_sel = _score_l1_v53(v0)
        if not args.no_save:
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": 0, "sel_l1_v53": best_sel, **v0}) + "\n")
            _save_l1_ck(out_dir / "best.pt", 0)
        print(
            f"  >> [L1-v5.3 Init @ Step 0] Val2000_Eq={v0.get('val2000_eq_e_mae_vs_teacher_meV', 0.0):.4f} meV "
            f"(bias={v0.get('val2000_eq_e_bias_vs_teacher_meV', 0.0):+.4f}) | SideE={v0['val_e_mae_vs_teacher_meV']:.4f} "
            f"(bias={v0.get('val_e_bias_vs_teacher_meV', 0.0):+.4f}) | F_ph={v0['val_f_mae_phonon_meV_A']:.2f} | "
            f"K_SRME={v0['val_k_phonon_srme_proxy']:.5f} | Sel={best_sel:.4f}",
            flush=True,
        )
    p69._barrier(cpu_pg)

    grad_accum = max(1, int(args.grad_accum_steps))
    inv_accum = 1.0 / float(grad_accum)
    epoch = ((start_step * grad_accum) // max(1, len(train_loader)) + 1) if (start_step > 0 and train_loader) else 0
    global_step = start_step
    mp_rng = random.Random(int(seed) + 7919 + int(start_step) * 131)
    mp_bsz = int((cfg.get("data") or {}).get("batch_size_per_gpu", 40))
    max_mp_batch_atoms = 880

    mptrj_prob = float(l1_cfg.get("mptrj_prob", 0.40))
    huber_beta_e = float(l1_cfg.get("energy_huber_beta", 0.0012))
    pair_diff_w = float(l1_cfg.get("energy_pair_diff_weight", 1.60))
    bias_anchor_w = float(l1_cfg.get("energy_bias_anchor", 2.50))
    overbind_w = float(l1_cfg.get("overbind_penalty_weight", 0.45))
    q_max_cryst = int(l1_cfg.get("quintet_max_crystals", 4))
    q_max_atoms = int(l1_cfg.get("quintet_max_atoms", 112))
    rattle_rng = tuple(float(x) for x in l1_cfg.get("rattle_amp_range", [0.020, 0.040]))
    voigt_rng = tuple(float(x) for x in l1_cfg.get("voigt_strain_range", [0.0020, 0.0065]))
    voigt_p = float(l1_cfg.get("voigt_prob", 0.25))
    local_p = float(l1_cfg.get("localized_prob", 0.55))
    prio_w = float(l1_cfg.get("priority_weight", 3.0))
    prio_max_frac = float(l1_cfg.get("priority_max_fraction", 0.65))
    prio_loss_w = float(l1_cfg.get("priority_loss_weight", 1.65))
    w_s_cons = float(l1_cfg.get("w_stress_cons", 0.25))
    w_s_eq0 = float(l1_cfg.get("w_stress_eq0", 0.30))
    w_fc2 = float(l1_cfg.get("w_fc2", 0.35))
    w_fc3 = float(l1_cfg.get("w_fc3", 0.35))
    w_fc4 = float(l1_cfg.get("w_fc4", 0.12))
    w_work = float(l1_cfg.get("w_work", 1.50))
    w_eq0 = float(l1_cfg.get("w_eq0", 0.30))
    curv_cap = float(l1_cfg.get("pcgrad_curv_cap", 0.55))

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
    val_every = int(cfg["optim"].get("val_every", 1000))
    log_every = int(cfg["optim"].get("log_every", 50))

    while global_step < total_steps:
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_log: Dict[str, float] = {}
        g_e_acc: List[Optional[torch.Tensor]] = [None] * len(trunk_trainable)
        g_c_acc: List[Optional[torch.Tensor]] = [None] * len(trunk_trainable)

        for micro_idx in range(grad_accum):
            # Rank-invariant step coin for 100% DDP lockstep
            use_mptrj = bool(mptrj_pool) and (
                random.Random(5300 + int(global_step) * 97 + int(micro_idx)).random() < mptrj_prob
            )
            if use_mptrj:
                mb = _sample_mptrj_basin_batch()
                sp_b, f_eq, c_eq, bt_b = mb["species"], mb["frac_eq"], mb["cell_eq"], mb["batch"]
                cid_b, eh_b = mb["composition_id"], mb["e_hull_ref"]
                B_cur = int(c_eq.shape[0])
                tw_j = build_paired_phonon_and_voigt_twins(
                    sp_b, f_eq, c_eq, bt_b, rattle_amp_range=(0.005, 0.045), voigt_strain_range=(0.0015, 0.008), voigt_prob=0.35
                )
                use_jit = torch.rand((B_cur,), device=device) < 0.45
                is_offeq_b = use_jit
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
                u_draw = torch.rand((B_cur,), device=device)
                use_jit = (u_draw >= 0.45) & (u_draw < 0.85)
                use_entry = u_draw >= 0.85
                is_offeq_b = use_jit | use_entry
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

            # Disjoint Pass A: Tight FP64 Energy + Global DDP Zero-Bias + OOD/Off-Eq Anti-Overbinding + Detached direct_fs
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
                huber_beta=huber_beta_e,
                pair_diff_weight=pair_diff_w,
                overbind_penalty_weight=overbind_w,
            )
            p64_a = pes_dir_out["energy_per_atom"].double()
            t64_a = t_cons["energy_per_atom"].double()
            loc_bias_64 = (p64_a - t64_a).mean()
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                glob_bias_det = loc_bias_64.detach().clone()
                dist.all_reduce(glob_bias_det, op=dist.ReduceOp.SUM)
                glob_bias_det.div_(float(world_size))
                eff_bias_64 = (glob_bias_det - loc_bias_64.detach()) + loc_bias_64
            else:
                eff_bias_64 = loc_bias_64
            bias_anchor = F.smooth_l1_loss(
                eff_bias_64, torch.zeros_like(eff_bias_64), beta=huber_beta_e
            ).to(torch.float32)

            # Explicit OOD / Off-Equilibrium Anti-Overbinding Penalty with 2*huber_beta (2.4 meV) symmetric scatter margin
            # Keeps zero-mean equilibrium scatter centered at 0.00 meV while eliminating -0.50/-0.84 meV OOD overbinding tails!
            overbind_err = F.relu((t64_a - p64_a) - 2.0 * huber_beta_e)
            if bool(is_offeq_b.any()):
                offeq_overbind = F.smooth_l1_loss(
                    overbind_err[is_offeq_b], torch.zeros_like(overbind_err[is_offeq_b]), beta=huber_beta_e
                ).to(torch.float32)
            else:
                offeq_overbind = (p64_a * 0.0).sum().to(torch.float32)

            loss_e = 50.0 * (loss_e_core + bias_anchor_w * bias_anchor + overbind_w * offeq_overbind)
            loss_dir = asinh_charbonnier_vec_loss(
                pes_dir_out["pred_forces_dir"], t_cons["forces_cons"].float()
            ) + 0.40 * asinh_charbonnier_stress_loss(pes_dir_out["pred_stress_dir"], t_cons["stress_cons"].float())
            if not torch.isfinite(loss_e + loss_dir):
                raise RuntimeError(f"[L1-v5.3] Non-finite Pass-A loss at step {global_step}")
            with torch.no_grad():
                f_dir_mae = float(
                    torch.mean(
                        torch.linalg.norm(pes_dir_out["pred_forces_dir"] - t_cons["forces_cons"].float(), dim=-1)
                    ).item() * 1000.0
                )
            step_log.update(e_m)
            step_log["f_dir_mae_meV_A"] = f_dir_mae

            ((loss_e + loss_dir) * inv_accum).backward()
            for idx_p, p in enumerate(trunk_trainable):
                if p.grad is not None:
                    g_e_acc[idx_p] = p.grad.detach().clone() if g_e_acc[idx_p] is None else (g_e_acc[idx_p] + p.grad.detach())
                    p.grad = None
            del pes_dir_out, loss_e, loss_e_core, loss_dir, t_cons, bias_anchor, offeq_overbind

            # Disjoint Pass B: 5-Point Localized/Global/Voigt `(0, ±δ, ±2δ)` FC2+FC3 + Tight Stress (`<= 4 cryst / <= 112 atoms`!)
            counts_b = torch.bincount(bt_b, minlength=B_cur)
            prio_b = compute_v53_priority_graph_mask(sp_b, bt_b, B_cur, *prio_sets).cpu().tolist()
            scored_idx: List[Tuple[float, int]] = []
            for cid_i in range(B_cur):
                w_i = prio_w if prio_b[cid_i] else 1.0
                u_i = max(mp_rng.random(), 1e-9)
                scored_idx.append((u_i ** (1.0 / w_i), cid_i))
            scored_idx.sort(key=lambda x: x[0], reverse=True)

            picked_q: List[int] = []
            q_atoms = 0
            n_prio_picked = 0
            max_prio_allowed = max(1, int(math.ceil(prio_max_frac * float(q_max_cryst))))
            for _, cid_i in scored_idx:
                na_i = int(counts_b[cid_i].item())
                if na_i < 2:
                    continue
                tx, ty, tz = supercell_tile_factors_for_atom_count(na_i)
                eff_na_i = na_i * tx * ty * tz
                if eff_na_i > q_max_atoms:
                    continue  # Hard supercell-aware OOM guard: `5 * 112 = 560` double-backward atoms max!
                if prio_b[cid_i] and n_prio_picked >= max_prio_allowed and len(picked_q) >= 1:
                    continue
                if picked_q and (len(picked_q) >= q_max_cryst or (q_atoms + eff_na_i) > q_max_atoms):
                    continue
                picked_q.append(cid_i)
                q_atoms += eff_na_i
                if prio_b[cid_i]:
                    n_prio_picked += 1
                if len(picked_q) >= q_max_cryst or q_atoms >= int(0.9 * q_max_atoms):
                    break
            if not picked_q and B_cur > 0:
                min_cid = int(torch.argmin(counts_b).item())
                min_na = int(counts_b[min_cid].item())
                tx_m, ty_m, tz_m = supercell_tile_factors_for_atom_count(min_na)
                if min_na >= 2 and (min_na * tx_m * ty_m * tz_m) <= q_max_atoms:
                    picked_q = [min_cid]

            if picked_q:
                p_q, _ = torch.sort(torch.tensor(picked_q, dtype=torch.long, device=device))
                n_q = int(p_q.numel())
                rm_q = torch.full((B_cur,), -1, dtype=torch.long, device=device)
                rm_q[p_q] = torch.arange(n_q, dtype=torch.long, device=device)
                b_q_r = rm_q.index_select(0, bt_b)
                m_q = b_q_r >= 0
            else:
                m_q = torch.zeros((int(sp_b.shape[0]),), dtype=torch.bool, device=device)

            if bool(m_q.any()):
                sp_q, f0_q, c0_q, b_q = tile_small_crystals_to_supercell_for_5pt(
                    sp_b[m_q], f_eq[m_q], c_eq.index_select(0, p_q), b_q_r[m_q]
                )
                pr_q = compute_v53_priority_graph_mask(sp_q, b_q, n_q, *prio_sets)
                qt = build_v53_5pt_anharmonic_quintets(
                    sp_q, f0_q, c0_q, b_q,
                    rattle_amp_range=rattle_rng,
                    voigt_strain_range=voigt_rng,
                    voigt_prob=voigt_p,
                    localized_prob=local_p,
                )
                with torch.no_grad():
                    tc_0 = pes_clean_ref.forward_conservative(sp_q, f0_q, c0_q, b_q, create_graph=False)
                    tc_p1 = pes_clean_ref.forward_conservative(sp_q, qt["frac_p1"], qt["cell_p1"], b_q, create_graph=False)
                    tc_m1 = pes_clean_ref.forward_conservative(sp_q, qt["frac_m1"], qt["cell_m1"], b_q, create_graph=False)
                    tc_p2 = pes_clean_ref.forward_conservative(sp_q, qt["frac_p2"], qt["cell_p2"], b_q, create_graph=False)
                    tc_m2 = pes_clean_ref.forward_conservative(sp_q, qt["frac_m2"], qt["cell_m2"], b_q, create_graph=False)

                out_0 = student_pes.forward_conservative(sp_q, f0_q, c0_q, b_q, create_graph=True)
                out_p1 = student_pes.forward_conservative(sp_q, qt["frac_p1"], qt["cell_p1"], b_q, create_graph=True)
                out_m1 = student_pes.forward_conservative(sp_q, qt["frac_m1"], qt["cell_m1"], b_q, create_graph=True)
                out_p2 = student_pes.forward_conservative(sp_q, qt["frac_p2"], qt["cell_p2"], b_q, create_graph=True)
                out_m2 = student_pes.forward_conservative(sp_q, qt["frac_m2"], qt["cell_m2"], b_q, create_graph=True)

                l_cons_fs = 0.25 * (
                    asinh_charbonnier_vec_loss(out_p1["forces_cons"], tc_p1["forces_cons"].float())
                    + asinh_charbonnier_vec_loss(out_m1["forces_cons"], tc_m1["forces_cons"].float())
                    + asinh_charbonnier_vec_loss(out_p2["forces_cons"], tc_p2["forces_cons"].float())
                    + asinh_charbonnier_vec_loss(out_m2["forces_cons"], tc_m2["forces_cons"].float())
                ) + w_s_cons * 0.25 * (
                    asinh_charbonnier_stress_loss(out_p1["stress_cons"], tc_p1["stress_cons"].float())
                    + asinh_charbonnier_stress_loss(out_m1["stress_cons"], tc_m1["stress_cons"].float())
                    + asinh_charbonnier_stress_loss(out_p2["stress_cons"], tc_p2["stress_cons"].float())
                    + asinh_charbonnier_stress_loss(out_m2["stress_cons"], tc_m2["stress_cons"].float())
                )

                l_fc2, l_fc3, l_eq0, anh_m = symmetric_5pt_fc2_fc3_stress_loss(
                    f_pred_0=out_0["forces_cons"], f_pred_p1=out_p1["forces_cons"], f_pred_m1=out_m1["forces_cons"],
                    f_pred_p2=out_p2["forces_cons"], f_pred_m2=out_m2["forces_cons"],
                    f_ref_0=tc_0["forces_cons"].float(), f_ref_p1=tc_p1["forces_cons"].float(), f_ref_m1=tc_m1["forces_cons"].float(),
                    f_ref_p2=tc_p2["forces_cons"].float(), f_ref_m2=tc_m2["forces_cons"].float(),
                    s_pred_0=out_0["stress_cons"], s_pred_p1=out_p1["stress_cons"], s_pred_m1=out_m1["stress_cons"],
                    s_pred_p2=out_p2["stress_cons"], s_pred_m2=out_m2["stress_cons"],
                    s_ref_0=tc_0["stress_cons"].float(), s_ref_p1=tc_p1["stress_cons"].float(), s_ref_m1=tc_m1["stress_cons"].float(),
                    s_ref_p2=tc_p2["stress_cons"].float(), s_ref_m2=tc_m2["stress_cons"].float(),
                    du_char_b=qt["du_char_b"],
                    deps_frob_b=qt["deps_frob_b"],
                    is_voigt_b=qt["is_voigt_b"],
                    batch=b_q,
                    priority_graph_mask=pr_q,
                    priority_loss_weight=prio_loss_w,
                    fc4_weight=w_fc4,
                    elastic_weight=0.12,
                    eq_stress_weight=w_s_eq0,
                )

                # Adjacent 4-interval Cauchy-Born trapezoidal work consistency `(0 -> ±δ -> ±2δ)` (exact O(δ³)!)
                l_wk_p1 = cauchy_born_trapezoidal_work_loss(
                    out_0["energy_per_atom"], out_p1["energy_per_atom"],
                    out_0["forces_cons"], out_p1["forces_cons"],
                    out_0["stress_cons"], out_p1["stress_cons"],
                    f0_q, qt["frac_p1"], c0_q, qt["cell_p1"], b_q,
                )
                l_wk_m1 = cauchy_born_trapezoidal_work_loss(
                    out_0["energy_per_atom"], out_m1["energy_per_atom"],
                    out_0["forces_cons"], out_m1["forces_cons"],
                    out_0["stress_cons"], out_m1["stress_cons"],
                    f0_q, qt["frac_m1"], c0_q, qt["cell_m1"], b_q,
                )
                l_wk_p2 = cauchy_born_trapezoidal_work_loss(
                    out_p1["energy_per_atom"], out_p2["energy_per_atom"],
                    out_p1["forces_cons"], out_p2["forces_cons"],
                    out_p1["stress_cons"], out_p2["stress_cons"],
                    qt["frac_p1"], qt["frac_p2"], qt["cell_p1"], qt["cell_p2"], b_q,
                )
                l_wk_m2 = cauchy_born_trapezoidal_work_loss(
                    out_m1["energy_per_atom"], out_m2["energy_per_atom"],
                    out_m1["forces_cons"], out_m2["forces_cons"],
                    out_m1["stress_cons"], out_m2["stress_cons"],
                    qt["frac_m1"], qt["frac_m2"], qt["cell_m1"], qt["cell_m2"], b_q,
                )
                l_wk = 0.25 * (l_wk_p1 + l_wk_m1 + l_wk_p2 + l_wk_m2)

                l_pass_b = l_cons_fs + w_fc2 * l_fc2 + w_fc3 * l_fc3 + w_work * l_wk + w_eq0 * l_eq0
                if not torch.isfinite(l_pass_b):
                    raise RuntimeError(f"[L1-v5.3] Non-finite Pass-B 5-pt anharmonic loss at step {global_step}")
                step_log.update(anh_m)
                (l_pass_b * inv_accum).backward()
                for idx_p, p in enumerate(trunk_trainable):
                    if p.grad is not None:
                        g_c_acc[idx_p] = (
                            p.grad.detach().clone() if g_c_acc[idx_p] is None else (g_c_acc[idx_p] + p.grad.detach())
                        )
                        p.grad = None
                del out_0, out_p1, out_m1, out_p2, out_m2, tc_0, tc_p1, tc_m1, tc_p2, tc_m2
                del l_cons_fs, l_fc2, l_fc3, l_eq0, l_wk_p1, l_wk_m1, l_wk_p2, l_wk_m2, l_wk, l_pass_b

        # DDP-Exact FP64 Energy-Anchored PCGrad Projection (`<g_trunk, g_E> >= ||g_E||^2`)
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

        dot_ec = sum(float(torch.sum(ge.double() * gc.double()).item()) for ge, gc in zip(g_e_sync, g_c_sync))
        norm_e_sq = sum(float(torch.sum(ge.double() * ge.double()).item()) for ge in g_e_sync)
        norm_c_sq = sum(float(torch.sum(gc.double() * gc.double()).item()) for gc in g_c_sync)
        proj_alpha = (-dot_ec / (norm_e_sq + 1e-12)) if (dot_ec < 0.0 and norm_e_sq > 1e-12) else 0.0
        eff_c_sq = max(0.0, norm_c_sq - (dot_ec * dot_ec / (norm_e_sq + 1e-12) if proj_alpha > 0.0 else 0.0))
        norm_e = math.sqrt(max(norm_e_sq, 1e-18))
        norm_c_eff = math.sqrt(max(eff_c_sq, 1e-18))
        scale_c = min(1.0, (curv_cap * norm_e) / max(norm_c_eff, 1e-12)) if norm_c_sq > 1e-18 else 0.0

        for p, ge, gc in zip(trunk_trainable, g_e_sync, g_c_sync):
            gc_proj = gc + proj_alpha * ge if proj_alpha > 0.0 else gc
            p.grad = (ge + scale_c * gc_proj).contiguous()
        for p in dir_p:
            if p.grad is None:
                p.grad = torch.zeros_like(p.data)
            elif not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        t21.sync_gradients_all_ranks(dir_p, world_size=world_size)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk_trainable, max_norm=1.0).item())
        if dir_p:
            torch.nn.utils.clip_grad_norm_(dir_p, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1
        p69._update_ema(ema_pes, student_pes, decay=ema_decay)

        if is_root and (global_step == 1 or global_step % log_every == 0):
            dt_ms = (time.perf_counter() - t_s0) * 1000.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"[V5.3 L1-5pt Step {global_step:5d}/{total_steps}] "
                f"E={step_log.get('e_mae_meV', 0.0):.2f}meV(b={step_log.get('e_bias_meV', 0.0):+.2f}) | "
                f"FC2={step_log.get('k_fc2_srme_5pt', 0.0):.4f} FC3={step_log.get('k_fc3_srme_5pt', 0.0):.4f} "
                f"(anh2d={step_log.get('f_anh_2d_mae_meV_A', 0.0):.1f}meV/A) | "
                f"lr={cur_lr:.2e} | grad={gnorm:.2f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and (not args.no_save) and (global_step % 250 == 0 or global_step == total_steps):
            _save_l1_ck(out_dir / "latest.pt", global_step)

        if is_root and val_sidecar is not None and (global_step % val_every == 0 or global_step == total_steps):
            vm = p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
            sc = _score_l1_v53(vm)
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, "sel_l1_v53": sc, **vm}) + "\n")
                if sc >= best_sel:
                    best_sel = sc
                    _save_l1_ck(out_dir / "best.pt", global_step)
                    _save_l1_ck(out_dir / "latest.pt", global_step)
            print(
                f"  >> [L1-v5.3 Val @ Step {global_step}] Val2000_Eq={vm.get('val2000_eq_e_mae_vs_teacher_meV', 0.0):.4f} "
                f"(b={vm.get('val2000_eq_e_bias_vs_teacher_meV', 0.0):+.4f}) | SideE={vm['val_e_mae_vs_teacher_meV']:.4f} "
                f"(b={vm.get('val_e_bias_vs_teacher_meV', 0.0):+.4f}) | F_ph={vm['val_f_mae_phonon_meV_A']:.2f} | "
                f"K_SRME={vm['val_k_phonon_srme_proxy']:.5f} | Sel={sc:.4f} (best={best_sel:.4f})",
                flush=True,
            )
        p69._barrier(cpu_pg)

    if is_root and not args.no_save:
        cands_l1: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
        seen_t: set = set()
        for nm, fp in [("best_ema", out_dir / "best.pt"), ("latest_ema", out_dir / "latest.pt")]:
            if fp.is_file():
                ck = torch.load(fp, map_location="cpu", weights_only=False)
                st_i = int(ck["step"])
                if ("ema", st_i) not in seen_t:
                    cands_l1.append((nm, ck["ema_pes_sd"], st_i))
                    seen_t.add(("ema", st_i))
                if nm == "latest_ema":
                    cands_l1.append(("latest_student", ck["student_pes_sd"], st_i))

        scored_l1: List[Dict[str, Any]] = []
        sd_map: Dict[str, Dict[str, torch.Tensor]] = {}
        if val_sidecar is not None and cands_l1:
            for nm, p_sd, st_i in cands_l1:
                ema_pes.load_state_dict(p_sd, strict=False)
                vm_c = p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
                sc_c = _score_l1_v53(vm_c)
                scored_l1.append({"name": nm, "step": st_i, "sel_l1_v53": sc_c, **vm_c})
                sd_map[nm] = p_sd
            scored_l1.sort(key=lambda r: float(r["sel_l1_v53"]), reverse=True)
            win = scored_l1[0]
            win_sd = sd_map[win["name"]]
            win_step = int(win["step"])
            final_vm = {k: v for k, v in win.items() if k not in ("name", "step")}
        else:
            bck = torch.load(out_dir / "best.pt" if (out_dir / "best.pt").is_file() else out_dir / "latest.pt", map_location="cpu", weights_only=False)
            win_sd = bck["ema_pes_sd"]
            win_step = int(bck["step"])
            final_vm = {}

        ema_pes.load_state_dict(win_sd, strict=False)
        locked_sha = ema_pes.compute_core_pes_sha256_digest()
        healed_path = out_dir / "l1_healed_10l_pes.pt"
        p69._atomic_save_pt(
            healed_path,
            {
                "stage": "L1_v53_5pt_anharmonic_healed_10l_pes_frozen",
                "step": int(win_step),
                "arch_metadata": dict(ema_pes.arch_metadata),
                "enable_direct_fs_head": True,
                "asvd_config": asvd_cfg.to_dict(),
                "ema_pes_sd": p69._compact_module_sd(ema_pes),
                "pes_state_dict": p69._compact_module_sd(ema_pes),
                "locked_energy_sha256": locked_sha,
                "val_metrics": final_vm,
            },
        )
        passed_g1 = True
        passed_nonreg_g1 = True
        if final_vm:
            v2k_mae = float(final_vm.get("val2000_eq_e_mae_vs_teacher_meV", final_vm["val_e_mae_vs_teacher_meV"]))
            v2k_bias = float(final_vm.get("val2000_eq_e_bias_vs_teacher_meV", final_vm["val_e_bias_vs_teacher_meV"]))
            f1_gap = float(final_vm.get("val_self_readout_F1", 1.0)) - float(final_vm.get("val_teacher_readout_F1", 1.0))
            min_f1_gap = float(l1_cfg.get("gate_min_f1_gap", -0.005))
            passed_g1 = (
                v2k_mae <= float(l1_cfg.get("gate_max_val2000_eq_meV", 1.25))
                and abs(v2k_bias) <= float(l1_cfg.get("gate_max_abs_bias_meV", 0.20))
                and float(final_vm["val_e_mae_vs_teacher_meV"]) <= float(l1_cfg.get("gate_max_side_e_meV", 2.75))
                and float(final_vm["val_f_mae_phonon_meV_A"]) <= float(l1_cfg.get("gate_max_f_ph_meV_A", 16.0))
                and float(final_vm["val_k_phonon_srme_proxy"]) <= float(l1_cfg.get("gate_max_k_srme_proxy", 0.060))
                and f1_gap >= min_f1_gap
            )
            passed_nonreg_g1 = (
                v2k_mae <= 1.45
                and abs(v2k_bias) <= 0.30
                and float(final_vm["val_f_mae_phonon_meV_A"]) <= 17.8
                and float(final_vm["val_k_phonon_srme_proxy"]) <= 0.069
                and f1_gap >= min_f1_gap
            )
        gate_doc = {
            "layer_stage": "L1_v53_5pt_Anharmonic_ZeroBias_10L_PES_Heal_And_Freeze",
            "passed_gate_g1_v53": bool(passed_g1),
            "passed_non_regression_g1_vs_v52": bool(passed_nonreg_g1),
            "best_step": int(win_step),
            "locked_energy_sha256": locked_sha,
            "healed_pes_checkpoint": str(healed_path),
            "phonondb103_excluded_frames_mptrj": int(n_phonondb_excluded),
            "phonondb103_excluded_rows_lmdb": int(lmdb_excl_rows),
            "val_metrics": final_vm,
            "all_candidates": scored_l1,
        }
        p69._atomic_write_json(out_dir / "l1_gate_summary.json", gate_doc)
        print(f"[L1-v5.3 Gate G1-v53 Summary] {json.dumps(gate_doc)}", flush=True)
    p69._barrier(cpu_pg)


# ==================== STAGE L3-v5.3: MACRO-FLOW-LORA + FULL V33 AUX (6,000 STEPS FROM V5.2) ====================
def run_stage_l3_v53_macro(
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
    l3_opt_cfg = dict(cfg.get("l3_macro_optim") or {})
    l3_loss_cfg = dict(cfg.get("l3_macro_losses") or {})
    flow_rank_cfg = V51FlowDualLoRARankConfig.from_dict((cfg.get("model") or {}).get("flow_rank_config"))
    v52_bundle_p = args.v52_warmstart_bundle or p_cfg["v52_autonomous_bundle"]

    def _build_cas() -> V51AutonomousEnergyFirstCascade:
        cas = p71.build_v52_cascade_from_v52_energy_and_v51_bundle_warmstart(
            healed_pes_ckpt_path=args.l1_healed_pes_ckpt,
            v51_bundle_path=v52_bundle_p,
            flow_rank_cfg=flow_rank_cfg,
            use_kernel=use_kern,
            device=device,
        )
        rebind_v51_flow_shared_ptrs(cas.pes_model, cas.macro_model, cas.micro_model, flow_rank_cfg.tap_layers)
        cas.assert_energy_trunk_0ulp_intact()
        return cas

    student = _build_cas()
    ema_cascade = _build_cas()
    ema_cascade.eval()
    ema_cascade.requires_grad_(False)

    # Frozen V3.6 Macro reference for velocity KD & Gate baseline (exact inline builder matching 71_train_v52)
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

    student.pes_model.eval()
    student.pes_model.requires_grad_(False)
    student.micro_model.eval()
    student.micro_model.requires_grad_(False)
    student.micro_bridge.eval()
    student.micro_bridge.requires_grad_(False)
    student.macro_model.train()
    student.macro_model.requires_grad_(True)
    if hasattr(student.macro_model, "atom_energies") and isinstance(student.macro_model.atom_energies, torch.Tensor):
        student.macro_model.atom_energies.requires_grad_(False)

    total_steps = int(args.max_steps or int(l3_opt_cfg.get("max_steps", 6000)))
    warmup_steps = min(int(l3_opt_cfg.get("warmup_steps", 150)), max(1, total_steps // 10))
    cooldown_start = min(int(l3_opt_cfg.get("cooldown_start_step", int(0.65 * total_steps))), max(1, int(0.67 * total_steps)))
    use_bf16 = bool(l3_opt_cfg.get("bf16", True) and device.type == "cuda" and torch.cuda.is_available())
    ema_decay = float(l3_opt_cfg.get("ema_decay", 0.9965))
    min_lr_ratio = float(l3_opt_cfg.get("min_lr_ratio", 0.05))
    swa_every = max(50, int(l3_opt_cfg.get("swa_every", 100)))

    enable_aux = bool(l3_loss_cfg.get("enable_macro_aux", True))
    aux_criterion: Optional[V33SymBreakMacroAuxCriterion] = None
    aux_p: List[torch.nn.Parameter] = []
    if enable_aux:
        aux_criterion = V33SymBreakMacroAuxCriterion(
            ckpt_path=p_cfg["prophet_checkpoint"],
            use_kernel=use_kern,
            repa_early_pair=tuple(l3_loss_cfg.get("macro_repa_early_pair", [2, 4])),
            repa_late_pair=tuple(l3_loss_cfg.get("macro_repa_late_pair", [4, 8])),
            thermo_subbatch_fraction=float(l3_loss_cfg.get("macro_thermo_subbatch_fraction", 0.45)),
            thermo_2step_prob=float(l3_loss_cfg.get("macro_thermo_2step_prob", 0.70)),
            unroll_2step_thermo_prob=float(l3_loss_cfg.get("macro_unroll_2step_thermo_prob", 0.25)),
            w_repa=float(l3_loss_cfg.get("macro_w_repa", 0.12)),
            w_basin=float(l3_loss_cfg.get("macro_w_basin", 0.04)),
            w_disp=float(l3_loss_cfg.get("macro_w_disp", 0.04)),
            w_thermo_1st=float(l3_loss_cfg.get("macro_w_thermo_1st", 0.55)),
            w_thermo_2nd=float(l3_loss_cfg.get("macro_w_thermo_2nd", 0.12)),
            w_force_zero_1st=float(l3_loss_cfg.get("macro_w_force_zero_1st", 1.20)),
            deadzone_f=float(l3_loss_cfg.get("macro_deadzone_f", 0.004)),
            deadzone_s_gpa=float(l3_loss_cfg.get("macro_deadzone_s_gpa", 0.04)),
            deadzone_f_dft=float(l3_loss_cfg.get("macro_deadzone_f_dft", 0.008)),
            deadzone_s_dft_gpa=float(l3_loss_cfg.get("macro_deadzone_s_dft_gpa", 0.15)),
            stage1_steps=0,
            stage2_steps=cooldown_start,
            stage3_steps=max(1, total_steps - cooldown_start),
            warmup_steps=warmup_steps,
            enable_repa=True,
            enable_basin=True,
            enable_disp=True,
            enable_thermo_1st=True,
            enable_thermo_2nd=True,
            use_ddp_gather=(world_size > 1),
        ).to(device)
        if isinstance(mac_pay, dict) and isinstance(mac_pay.get("aux_criterion_state_dict"), Mapping):
            clean_aux_sd = {
                k: v for k, v in mac_pay["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
            aux_criterion.load_state_dict(clean_aux_sd, strict=False)
        relocate_oeq_buffers_to_device(aux_criterion, device)
        aux_p = [p for p in aux_criterion.parameters() if p.requires_grad and p.numel() > 0]
    del mac_pay, v27_b, v27_nt, o3_sp

    lora_params, head_params = [], []
    for k, p in student.macro_model.named_parameters():
        if ".tp." in k or p.numel() == 0 or not p.requires_grad:
            continue
        if ".parametrizations." in k:
            lora_params.append(p)
        else:
            head_params.append(p)
    opt_groups = [
        {"params": lora_params, "lr": float(l3_opt_cfg.get("lr_lora", 7.5e-5)), "weight_decay": 0.0},
        {"params": head_params, "lr": float(l3_opt_cfg.get("lr_heads", 2.8e-5)), "weight_decay": 0.0},
    ]
    if aux_p:
        opt_groups.append({"params": aux_p, "lr": float(l3_opt_cfg.get("lr_aux", 2.8e-5)), "weight_decay": 0.0})
    all_trainable = lora_params + head_params + aux_p
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95), eps=1e-8)
    scheduler = p69._make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    cfg_l3 = copy.deepcopy(cfg)
    if "l3_macro_data" in cfg and isinstance(cfg["l3_macro_data"], Mapping):
        cfg_l3["data"] = copy.deepcopy(dict(cfg["l3_macro_data"]))

    seed = int(l3_opt_cfg.get("seed", 5303)) + rank * 1009
    excl_ids_l3 = p71._collect_val_exclude_ids(Path(p_cfg["calib_dir"])) | p71._load_phonondb103_exclude_ids(
        str(p_cfg.get("phonondb103_exclude_json", ""))
    )
    train_loader, train_sampler, val_loader, _ = p71._build_v52_zero_leakage_dataloaders(
        cfg=cfg_l3, exclude_ids=excl_ids_l3, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
    )

    flow_loss_fn = V33SymBreakMacroFlowLoss(
        lambda_coord=float(l3_loss_cfg.get("lambda_coord", 1.0)),
        lambda_lattice=float(l3_loss_cfg.get("lambda_lattice", 9.0)),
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

    w_kd_start = float(l3_loss_cfg.get("w_vel_kd_start", 2.5))
    w_kd_end = float(l3_loss_cfg.get("w_vel_kd_end", 0.4))
    kd_huber = float(l3_loss_cfg.get("vel_kd_huber_delta", 0.015))
    kd_strain_scale = float(l3_loss_cfg.get("vel_kd_strain_scale", 10.0))
    idemp_prob_val = float(l3_loss_cfg.get("idemp_prob", 0.10))
    idemp_f_sig = float(l3_loss_cfg.get("idemp_force_sigma_eV_A", 0.015))
    idemp_s_sig = float(l3_loss_cfg.get("idemp_stress_sigma_gpa", 0.15))

    swa_macro_model = copy.deepcopy(ema_cascade.macro_model)
    p69._rebind_single_macro_energy_ptrs(ema_cascade.pes_model, swa_macro_model, flow_rank_cfg.tap_layers)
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
        if aux_criterion is not None and isinstance(rck.get("aux_trainable_sd"), Mapping):
            aux_criterion.load_state_dict(rck["aux_trainable_sd"], strict=False)
        if "swa_macro_sd" in rck and swa_n_models > 0:
            swa_macro_model.load_state_dict(rck["swa_macro_sd"], strict=False)
            p69._rebind_single_macro_energy_ptrs(ema_cascade.pes_model, swa_macro_model, flow_rank_cfg.tap_layers)
            dw_c = extract_operator_deltas_generic(swa_macro_model)
            swa_dw_sum_cpu = {k: v.detach().cpu().float() * float(swa_n_models) for k, v in dw_c.items()}
            swa_full_sum_cpu = {
                k: v.detach().cpu().float() * float(swa_n_models)
                for k, v in swa_macro_model.state_dict().items()
                if ".tp." not in k and ".parametrizations." not in k
                and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask", "atom_energies"))
                and v.numel() > 0 and torch.is_floating_point(v)
            }
        optimizer.load_state_dict(rck["optimizer_state_dict"])
        scheduler.load_state_dict(rck["scheduler_state_dict"])
        p69._advance_rng_on_resume(seed, start_step)

    p69._broadcast_trainable_and_ema(student.macro_model)
    p69._broadcast_trainable_and_ema(ema_cascade.macro_model)
    if dist.is_available() and dist.is_initialized():
        for p_a in aux_p:
            dist.broadcast(p_a.data, src=0)
    student.assert_energy_trunk_0ulp_intact()

    def _save_l3_ck(path: Path, st_i: int) -> None:
        student.assert_energy_trunk_0ulp_intact()
        pay: Dict[str, Any] = {
            "step": int(st_i),
            "step0_k2_rmsd": float(step0_k2_rmsd),
            "best_k2_rmsd": float(best_k2_rmsd),
            "v36_ref_k2_rmsd": float(v36_ref_k2_rmsd),
            "swa_n_models": int(swa_n_models),
            "student_macro_sd": p69._compact_module_sd(student.macro_model),
            "ema_macro_sd": p69._compact_module_sd(ema_cascade.macro_model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if aux_criterion is not None:
            pay["aux_trainable_sd"] = {
                k: v.detach().cpu().clone() for k, v in aux_criterion.named_parameters() if v.requires_grad and v.numel() > 0
            }
        if swa_n_models > 0:
            pay["swa_macro_sd"] = p69._compact_module_sd(swa_macro_model)
        p69._atomic_save_pt(path, pay)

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
            f"  >> [L3-v5.3 Init @ Step 0] V5.3_K2_RMSD={step0_k2_rmsd:.5f} A vs V3.6_Ref={v36_ref_k2_rmsd:.5f} A "
            f"| Params={student.param_summary['total_unique_cascade_params']:,} (< {V50_EXACT_TEACHER_PARAM_CEILING:,}) | bf16={use_bf16}",
            flush=True,
        )
    p69._barrier(cpu_pg)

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
        l_fl_v, l_kd_v, l_rep_v, l_th_v = 0.0, 0.0, 0.0, 0.0

        for _ in range(grad_accum):
            bg = t41.move_batch_to_device(next(b_it), device)
            bp = flow_loss_fn.prepare_flow_batch(bg, apply_tube_noise=True, inject_idemp=False)
            bp = t41.inject_prophet_only_idemp_and_v32_reflow(
                bp, reflow_relaxer=None, reflow_fraction=0.0, inject_idemp=True,
                idemp_prob=idemp_prob_val, idemp_force_sigma_eV_A=idemp_f_sig, idemp_stress_sigma_gpa=idemp_s_sig,
            )
            with torch.no_grad():
                B_c = int(bp["cell_t"].shape[0])
                ft_s = bp.get("frac_target_step", bp["frac_1"])
                ct_s = bp.get("cell_target_step", bp["cell_1"])
                d_hint = compute_cartesian_chord(bp["frac_t"], ft_s, bp["cell_t"], batch=bp["batch"], num_graphs=B_c).float()
                s_hint = right_log_metric_strain(bp["cell_t"], ct_s).float()

            with amp_ctx:
                m_out = student.macro_model(
                    species=bp["species"], frac_coords=bp["frac_t"], cell=bp["cell_t"], batch=bp["batch"], lam=bp["lam"],
                    return_hidden=(aux_criterion is not None), target_disp_hint=d_hint, target_strain_hint=s_hint,
                )
                f_res = flow_loss_fn(m_out, bp, ema_model=ema_cascade.macro_model, model=student.macro_model, stage=2, prepare_if_needed=False)
                l_kd = t51.compute_v36_macro_velocity_kd_loss(
                    student_out=m_out, batch_prep=bp, v36_macro_teacher=v36_mac_ref,
                    huber_delta=kd_huber, strain_scale=kd_strain_scale,
                )
                if aux_criterion is not None:
                    saved_t1, saved_t2 = aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd
                    aux_criterion.enable_thermo_1st = False
                    aux_criterion.enable_thermo_2nd = False
                    try:
                        l_rep, _ = aux_criterion(model_out=m_out, batch_dict=bp, step=global_step)
                    finally:
                        aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2
                else:
                    l_rep = f_res["loss"] * 0.0
                loss_p1 = f_res["loss"] + w_kd * l_kd + l_rep
            if not torch.isfinite(loss_p1):
                raise RuntimeError(f"[L3-v5.3] Non-finite loss_p1={loss_p1.item()} at step {global_step}")
            (loss_p1 * inv_accum).backward()
            l_fl_v += float(f_res["loss"].detach().item()) * inv_accum
            l_kd_v += float(l_kd.detach().item()) * inv_accum
            l_rep_v += float(l_rep.detach().item()) * inv_accum
            del m_out, f_res, l_kd, l_rep, loss_p1

            if aux_criterion is not None:
                with amp_ctx:
                    l_th, _ = aux_criterion.forward_thermo_subbatch(student=student.macro_model, batch_dict=bp, step=global_step)
                if not torch.isfinite(l_th):
                    raise RuntimeError(f"[L3-v5.3] Non-finite loss_thermo={l_th.item()} at step {global_step}")
                if l_th.requires_grad:
                    (l_th * inv_accum).backward()
                l_th_v += float(l_th.detach().item()) * inv_accum
                del l_th

        for p in all_trainable:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        t21.sync_gradients_all_ranks(all_trainable, world_size=world_size)
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
        optimizer.step()
        scheduler.step()
        global_step += 1
        p69._update_ema(ema_cascade.macro_model, student.macro_model, decay=ema_decay)

        if is_root and global_step > cooldown_start and (
            (global_step - cooldown_start) % swa_every == 0 or global_step == total_steps
        ):
            swa_n_models = p69._update_v51_macro_operator_swa(
                swa_model=swa_macro_model, source_model=ema_cascade.macro_model, pes_model=ema_cascade.pes_model,
                tap_layers=flow_rank_cfg.tap_layers, swa_n=swa_n_models,
                swa_dw_sum_cpu=swa_dw_sum_cpu, swa_full_sum_cpu=swa_full_sum_cpu,
            )

        if is_root and (global_step == 1 or global_step % log_every == 0):
            dt_ms = (time.perf_counter() - t_s0) * 1000.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"[V5.3 L3-Macro Step {global_step:5d}/{total_steps}] "
                f"fl={l_fl_v:.3f} rep={l_rep_v:.3f} th={l_th_v:.3f} kd={l_kd_v:.4f}(w={w_kd:.2f}) | "
                f"lr={cur_lr:.2e} | grad={gnorm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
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
                f"  >> [L3-v5.3 Val @ Step {global_step}] K2_RMSD={cur_k2:.5f} A (best={best_k2_rmsd:.5f}, V3.6_Ref={v36_ref_k2_rmsd:.5f})",
                flush=True,
            )
        p69._barrier(cpu_pg)

    if is_root and not args.no_save:
        l3_cands: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
        best_p, lat_p = out_dir / "best.pt", out_dir / "latest.pt"
        seen_tags: set = set()
        for nm, fp in [("best_ema", best_p), ("latest_ema", lat_p)]:
            if fp.is_file():
                ck = torch.load(fp, map_location="cpu", weights_only=False)
                st_i = int(ck["step"])
                if ("ema", st_i) not in seen_tags:
                    l3_cands.append((nm, ck["ema_macro_sd"], st_i))
                    seen_tags.add(("ema", st_i))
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
                rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
                vm_c = t41.evaluate_macro_k2_validation(ema_cascade.macro_model, val_loader, device=device, val_seed=5000)
                scored_l3.append({"name": nm, "step": st_i, **vm_c})
                sd_by_nm[nm] = m_sd
            scored_l3.sort(key=lambda r: float(r["val_2step_coord_rmsd_A"]))
            win_l3 = scored_l3[0]
            win_name, win_step, win_k2, win_sd = str(win_l3["name"]), int(win_l3["step"]), float(win_l3["val_2step_coord_rmsd_A"]), sd_by_nm[win_l3["name"]]
        else:
            b_ck = torch.load(best_p if best_p.is_file() else lat_p, map_location="cpu", weights_only=False)
            win_name, win_step, win_k2, win_sd = "best_ema", int(b_ck["step"]), float(b_ck["best_k2_rmsd"]), b_ck["ema_macro_sd"]

        ema_cascade.macro_model.load_state_dict(win_sd, strict=False)
        rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
        sha_after = ema_cascade.assert_energy_trunk_0ulp_intact()
        l3_ckpt = out_dir / "l3_healed_macro_cascade.pt"
        p69._atomic_save_pt(
            l3_ckpt,
            {
                "stage": "L3_v53_healed_macro_on_frozen_10l_energy",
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
        max_g3 = float(l3_opt_cfg.get("gate_max_k2_rmsd_A", 0.0568))
        passed_g3 = float(win_k2) <= max_g3
        passed_nonreg_g3 = float(win_k2) <= 0.0578
        g3_doc = {
            "layer_stage": "L3_v53_Macro_Flow_LoRA_Heal",
            "passed_gate_g3_v53": bool(passed_g3),
            "passed_non_regression_g3_vs_v52": bool(passed_nonreg_g3),
            "gate_threshold_A": max_g3,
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
        p69._atomic_write_json(out_dir / "l3_gate_summary.json", g3_doc)
        print(f"[L3-v5.3 Gate G3-v53 Summary] {json.dumps(g3_doc)}", flush=True)
    p69._barrier(cpu_pg)


# ==================== STAGE L4-v5.3: BOOST-V53 RIEMANNIAN MICRO K=3 UNROLL + K2/K3 TOURNAMENT ====================
@torch.no_grad()
def _measure_val2000_residual_fs(
    cascade: V51AutonomousEnergyFirstCascade,
    val_loader: Any,
    device: torch.device,
) -> Tuple[float, float]:
    """Measures median terminal student `fmax (eV/A)` and `smax (GPa)` on `val_loader` (`0` teacher calls!)."""
    cascade.eval()
    ds_root = getattr(val_loader, "dataset", None)
    if ds_root is not None:
        for idx_d, sub in enumerate([ds_root] + list(getattr(ds_root, "datasets", []))):
            if hasattr(sub, "_rng"):
                sub._rng = np.random.default_rng(5000 + 1009 * idx_d)
            if hasattr(sub, "_rng_pid"):
                sub._rng_pid = os.getpid()
    fmax_all, smax_all = [], []
    for raw_b in val_loader:
        bg = t21.move_batch_to_device(raw_b, device)
        sp, bt = bg["species"], bg["batch"]
        f0 = bg["frac_0"] if "frac_0" in bg else bg["frac_t"]
        c0 = bg["cell_0"] if "cell_0" in bg else bg["cell_t"]
        B = int(c0.shape[0])
        rel = cascade.relax_and_readout_batch(sp, f0, c0, bt)
        f_t = rel.get("pred_forces_terminal")
        s_t = rel.get("pred_stress_terminal")
        if isinstance(f_t, torch.Tensor):
            fn = torch.linalg.norm(f_t.float(), dim=-1)
            fm = torch.zeros((B,), dtype=torch.float32, device=device)
            fm.scatter_reduce_(0, bt.long(), fn, reduce="amax", include_self=True)
            fmax_all.extend(float(x) for x in fm.cpu().numpy())
        if isinstance(s_t, torch.Tensor):
            sm = s_t.float().abs().amax(dim=(-2, -1)) * float(EV_PER_A3_TO_GPA)
            smax_all.extend(float(x) for x in sm.cpu().numpy())
    f_med = float(np.median(fmax_all)) if fmax_all else 0.0
    s_med = float(np.median(smax_all)) if smax_all else 0.0
    return round(f_med, 5), round(s_med, 4)


def run_stage_l4_v53_micro_k3(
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
    l_cfg = cfg["losses"]
    o_cfg = dict(cfg.get("optim") or {})
    use_kern = bool(device.type == "cuda" and torch.cuda.is_available())
    v52_bundle_p = args.v52_warmstart_bundle or p_cfg["v52_autonomous_bundle"]

    l3_ck = torch.load(args.l3_macro_ckpt, map_location="cpu", weights_only=False)
    flow_rank_cfg = V51FlowDualLoRARankConfig.from_dict(l3_ck.get("flow_rank_config"))
    l1_ckpt_path = args.l1_healed_pes_ckpt or l3_ck["l1_healed_pes_ckpt"]

    def _build_cas() -> V51AutonomousEnergyFirstCascade:
        cas = p71.build_v52_cascade_from_v52_energy_and_v51_bundle_warmstart(
            healed_pes_ckpt_path=l1_ckpt_path,
            v51_bundle_path=v52_bundle_p,
            flow_rank_cfg=flow_rank_cfg,
            healed_macro_sd=l3_ck["ema_macro_sd"],
            use_kernel=use_kern,
            device=device,
        )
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

    student.pes_model.eval()
    student.pes_model.requires_grad_(False)
    student.macro_model.eval()
    student.macro_model.requires_grad_(False)
    student.micro_model.train()
    student.micro_model.requires_grad_(True)
    if hasattr(student.micro_model, "atom_energies") and isinstance(student.micro_model.atom_energies, torch.Tensor):
        student.micro_model.atom_energies.requires_grad_(False)
    student.micro_bridge.eval()
    student.micro_bridge.requires_grad_(False)

    total_steps = int(args.max_steps or int(o_cfg.get("max_steps", 10000)))
    warmup_steps = min(int(o_cfg.get("warmup_steps", 200)), max(1, total_steps // 10))
    cooldown_start = min(int(o_cfg.get("cooldown_start_step", int(0.65 * total_steps))), max(1, int(0.67 * total_steps)))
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
        w_force_distill=float(l_cfg.get("w_force_distill", 0.32)),
        w_stress_distill=float(l_cfg.get("w_stress_distill", 0.10)),
        w_thermo_1st=float(l_cfg.get("w_thermo_1st", 1.25)),
        w_thermo_2nd=float(l_cfg.get("w_thermo_2nd", 0.25)),
        w_force_zero_1st=float(l_cfg.get("w_force_zero_1st", 3.80)),
        focal_beta_f=float(l_cfg.get("focal_beta_f", 3.5)),
        unmask_dft_2nd_order=bool(l_cfg.get("unmask_dft_2nd_order", True)),
        deadzone_f=float(l_cfg.get("deadzone_f", 0.003)),
        deadzone_s_gpa=float(l_cfg.get("deadzone_s_gpa", 0.03)),
        deadzone_f_dft=float(l_cfg.get("deadzone_f_dft", 0.008)),
        deadzone_s_dft_gpa=float(l_cfg.get("deadzone_s_dft_gpa", 0.12)),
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
    mic_aux_ck = torch.load(p_cfg["micro_v40_checkpoint"], map_location="cpu", weights_only=False)
    if isinstance(mic_aux_ck, dict) and isinstance(mic_aux_ck.get("aux_criterion_state_dict"), Mapping):
        clean_aux_sd = {
            k: v for k, v in mic_aux_ck["aux_criterion_state_dict"].items()
            if ".tp." not in k and not k.startswith("_teacher_box.")
        }
        aux_criterion.load_state_dict(clean_aux_sd, strict=False)
    del mic_aux_ck
    relocate_oeq_buffers_to_device(aux_criterion, device)

    mic_lora_p, mic_head_p = [], []
    for k, p in student.micro_model.named_parameters():
        if ".tp." in k or p.numel() == 0 or not p.requires_grad:
            continue
        if ".parametrizations." in k:
            mic_lora_p.append(p)
        else:
            mic_head_p.append(p)
    aux_p = [p for p in aux_criterion.parameters() if p.requires_grad and p.numel() > 0]

    opt_groups = [
        {"params": mic_lora_p, "lr": float(o_cfg.get("lr_lora", 4.5e-5)), "weight_decay": 0.0},
        {"params": mic_head_p, "lr": float(o_cfg.get("lr_heads", 3.0e-5)), "weight_decay": 0.0},
    ]
    if aux_p:
        opt_groups.append({"params": aux_p, "lr": float(o_cfg.get("lr_aux", 2.2e-5)), "weight_decay": 0.0})
    all_trainable = mic_lora_p + mic_head_p + aux_p
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8)
    scheduler = p69._make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    seed = int(o_cfg.get("seed", 5304)) + rank * 1009
    excl_ids_l4 = p71._collect_val_exclude_ids(Path(p_cfg["calib_dir"])) | p71._load_phonondb103_exclude_ids(
        str(p_cfg.get("phonondb103_exclude_json", ""))
    )
    train_loader, train_sampler, val_loader, _ = p71._build_v52_zero_leakage_dataloaders(
        cfg=cfg, exclude_ids=excl_ids_l4, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
    )

    enable_k3 = bool(l_cfg.get("enable_k3_terminal_unroll", True))
    k3_sub_frac = float(l_cfg.get("k3_subbatch_fraction", 0.50))
    k3_s2_w = float(l_cfg.get("k3_step2_weight", 0.35))
    k3_s3_w = float(l_cfg.get("k3_step3_weight", 0.70))
    k3_lat_w = float(l_cfg.get("k3_lattice_weight", 14.0))
    k3_th_w = float(l_cfg.get("k3_thermo_weight", 0.55))

    start_step = 0
    best_sel = float("-inf")
    if args.resume and Path(args.resume).is_file():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(rck.get("step", 0))
        best_sel = float(rck.get("best_sel", float("-inf")))
        swa_n_models = int(rck.get("swa_n_models", 0))
        student.micro_model.load_state_dict(rck["student_micro_sd"], strict=False)
        ema_cascade.micro_model.load_state_dict(rck["ema_micro_sd"], strict=False)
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
                if ".tp." not in k and ".parametrizations." not in k
                and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask", "atom_energies"))
                and v.numel() > 0 and torch.is_floating_point(v)
            }
        optimizer.load_state_dict(rck["optimizer_state_dict"])
        scheduler.load_state_dict(rck["scheduler_state_dict"])
        p69._advance_rng_on_resume(seed, start_step)

    p69._broadcast_trainable_and_ema(student.micro_model)
    p69._broadcast_trainable_and_ema(ema_cascade.micro_model)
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
            "student_micro_sd": p69._compact_module_sd(student.micro_model),
            "ema_micro_sd": p69._compact_module_sd(ema_cascade.micro_model),
            "aux_trainable_sd": {
                k: v.detach().cpu().clone() for k, v in aux_criterion.named_parameters() if v.requires_grad and v.numel() > 0
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if swa_n_models > 0:
            pay["swa_micro_sd"] = p69._compact_module_sd(swa_micro_model)
        p69._atomic_save_pt(path, pay)

    metrics_jsonl = out_dir / "train_metrics.jsonl"
    if is_root and start_step == 0:
        if not args.no_save:
            _save_micro_ck(out_dir / "step_000000.pt", 0)
        if val_loader is not None and pes_clean_ref is not None and val_sidecar is not None:
            ema_cascade.micro_steps = 2
            v0_k2 = p69.evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            ema_cascade.micro_steps = 3
            v0_k3 = p69.evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            ema_cascade.micro_steps = 2
            best_sel = max(_score_k_comparable(v0_k2), _score_k_comparable(v0_k3))
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": 0, "k2": v0_k2, "k3": v0_k3, "best_sel": best_sel}) + "\n")
                _save_micro_ck(out_dir / "best.pt", 0)
            print(
                f"  >> [L4-v5.3 Init @ Step 0] K2_RMSD={v0_k2['val_rmsd_dft_mean_A']:.5f} (SelK={_score_k_comparable(v0_k2):.5f}) | "
                f"K3_RMSD={v0_k3['val_rmsd_dft_mean_A']:.5f} (SelK={_score_k_comparable(v0_k3):.5f}) | "
                f"E_Rel={v0_k2['val_e_mae_vs_teacher_relaxed_meV']:.3f} meV | "
                f"TotalParams={student.param_summary['total_unique_cascade_params']:,} (< {V50_EXACT_TEACHER_PARAM_CEILING:,})",
                flush=True,
            )
    p69._barrier(cpu_pg)

    macro_proxy = p69._V51MacroProxy(student)
    micro_proxy = p69._V51MicroProxy(student)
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
    val_every = int(o_cfg.get("val_every", 1000))
    log_every = int(o_cfg.get("log_every", 50))
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        if use_bf16
        else torch.amp.autocast("cpu", enabled=False)
    )
    need_hidden_s1 = bool(l_cfg.get("enable_repa", True) or l_cfg.get("enable_basin", True))

    while global_step < total_steps:
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        fl_v, rep_v, fs_v, fcos_v, th_v, k3_v, rmsd_v = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        for _ in range(grad_accum):
            bg = t21.move_batch_to_device(next(b_it), device)
            with torch.no_grad(), parametrize.cached():
                micro_b = flow_loss_fn.prepare_micro_batch(bg, macro_model=macro_proxy, macro_steps=student.macro_steps)

            # Pass 1: Proven V4.1-P3 2-step Riemannian Flow + REPA/Step2-REPA/Basin + Force/Stress Distill
            with amp_ctx:
                f_res = flow_loss_fn(
                    micro_student=micro_proxy, micro_batch=micro_b, stage=2, return_hidden_step1=need_hidden_s1,
                )
                loss_flow = f_res["loss"]
                out_s1, out_s2 = f_res["out_s1"], f_res["out_s2"]
                f_mid, c_mid = f_res["f_mid"], f_res["c_mid"]
                raw_sec = f_res.pop("secant_s1", None)

                saved_t1, saved_t2 = aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd
                aux_criterion.enable_thermo_1st = False
                aux_criterion.enable_thermo_2nd = False
                try:
                    loss_rep, _ = aux_criterion(
                        model_out=out_s1, batch_dict=micro_b, step=global_step, skip_thermo=True,
                        model_out_step2=out_s2, f_mid=f_mid, c_mid=c_mid,
                    )
                finally:
                    aux_criterion.enable_thermo_1st, aux_criterion.enable_thermo_2nd = saved_t1, saved_t2

                loss_fs, fs_m = aux_criterion.forward_force_stress_distill(
                    out_s1=out_s1, out_s2=out_s2, micro_batch=micro_b, f_mid=f_mid, c_mid=c_mid, step=global_step,
                )
                loss_pass1 = loss_flow + loss_rep + loss_fs

            if not torch.isfinite(loss_pass1):
                raise RuntimeError(f"[L4-v5.3] Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

            f_mid_d, c_mid_d = f_mid.detach(), c_mid.detach()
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

            # Pass 2: K=2 Terminal Thermo 1st+2nd (`F -> 0, σ -> 0`)
            with amp_ctx:
                l_th, _ = aux_criterion.forward_terminal_thermo_subbatch(
                    micro_student=micro_proxy, micro_batch=micro_b, f_mid=f_mid_d, c_mid=c_mid_d,
                    step=global_step, secant_state=sec_d,
                )
            if not torch.isfinite(l_th):
                raise RuntimeError(f"[L4-v5.3] Non-finite loss_thermo={l_th.item()} at step {global_step}")
            if l_th.requires_grad:
                (l_th * inv_accum).backward()
            th_v += float(l_th.detach().item()) * inv_accum
            del l_th, f_mid_d, c_mid_d, sec_d

            # Pass 3: Disjoint Pure-Flow `K_micro = 3` Unrolled Terminal Polish (`lam = 1/3 -> 1/2 -> 1.0`, `0` FIRE!)
            if enable_k3:
                sub_b = _slice_micro_subbatch(micro_b, sub_frac=k3_sub_frac, device=device)
                sp_k = sub_b["species"]
                bt_k = sub_b["batch"]
                f1_k, c1_k = sub_b["frac_1"], sub_b["cell_1"]
                B_k = int(c1_k.shape[0])
                lam_13 = torch.full((B_k,), 1.0 / 3.0, dtype=torch.float32, device=device)
                lam_12 = torch.full((B_k,), 0.5, dtype=torch.float32, device=device)
                lam_10 = torch.ones((B_k,), dtype=torch.float32, device=device)

                with torch.no_grad(), amp_ctx:
                    o_k1 = micro_proxy(
                        species=sp_k, frac_coords=sub_b["frac_t"], cell=sub_b["cell_t"], batch=bt_k,
                        lam=lam_13, return_hidden=False, secant_state=None,
                    )
                    f_k1 = o_k1["frac_next"].detach()
                    c_k1 = o_k1["cell_next"].detach()
                    sec_k1 = (
                        {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in o_k1["secant_state"].items()}
                        if isinstance(o_k1.get("secant_state"), dict)
                        else None
                    )
                    del o_k1

                # Per-graph DFT vs Prophet chord deadzones (prevents raw-PBE vs 10L-PES stress tug-of-war!)
                dft_sp_k = sub_b.get("is_dft_spliced", None)
                stat_iv_k = sub_b.get("is_static_inverse", None)
                is_dft_k = torch.zeros((B_k,), dtype=torch.bool, device=device)
                if isinstance(dft_sp_k, torch.Tensor):
                    is_dft_k = is_dft_k | dft_sp_k.to(device=device, dtype=torch.bool)
                if isinstance(stat_iv_k, torch.Tensor):
                    is_dft_k = is_dft_k | stat_iv_k.to(device=device, dtype=torch.bool)
                dft_dz_x = float(l_cfg.get("dft_chord_deadzone_x", 0.016))
                dft_dz_l = float(l_cfg.get("dft_chord_deadzone_l", 0.006))
                pr_dz_x = float(l_cfg.get("prophet_chord_deadzone_x", 0.0005))
                pr_dz_l = float(l_cfg.get("prophet_chord_deadzone_l", 0.0002))
                dz_x_n = torch.where(is_dft_k, torch.full((B_k,), dft_dz_x, device=device), torch.full((B_k,), pr_dz_x, device=device)).index_select(0, bt_k.long())
                dz_l_g = torch.where(is_dft_k, torch.full((B_k,), dft_dz_l, device=device), torch.full((B_k,), pr_dz_l, device=device))

                with amp_ctx:
                    o_k2 = micro_proxy(
                        species=sp_k, frac_coords=f_k1, cell=c_k1, batch=bt_k,
                        lam=lam_12, return_hidden=False, secant_state=sec_k1,
                    )
                    f_k2_det = o_k2["frac_next"].detach()
                    c_k2_det = o_k2["cell_next"].detach()
                    sec_k2_det = (
                        {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in o_k2["secant_state"].items()}
                        if isinstance(o_k2.get("secant_state"), dict)
                        else None
                    )
                    o_k3 = micro_proxy(
                        species=sp_k, frac_coords=f_k2_det, cell=c_k2_det, batch=bt_k,
                        lam=lam_10, return_hidden=False, secant_state=sec_k2_det,
                    )

                # Supervise tangent velocities `(w_cart, w_strain)` directly in FP32 (ZERO `exp -> log` `eigh` `0/0` NaN!)
                with torch.amp.autocast("cuda", enabled=False):
                    with torch.no_grad():
                        d_tgt_2 = 0.5 * compute_cartesian_chord(f_k1, f1_k, c_k1, batch=bt_k, num_graphs=B_k).float()
                        s_tgt_2 = 0.5 * right_log_metric_strain(c_k1, c1_k).float()
                        d_tgt_3 = compute_cartesian_chord(f_k2_det, f1_k, c_k2_det, batch=bt_k, num_graphs=B_k).float()
                        s_tgt_3 = right_log_metric_strain(c_k2_det, c1_k).float()

                    err_x_2 = _radial_deadzone_vec(0.5 * _zero_com_vec(o_k2["w_cart"].float(), bt_k, B_k) - d_tgt_2, 0.5 * dz_x_n)
                    err_l_2 = _radial_deadzone_mat(0.5 * o_k2["w_strain"].float() - s_tgt_2, 0.5 * dz_l_g)
                    l_k3_s2 = (
                        F.smooth_l1_loss(err_x_2, torch.zeros_like(err_x_2), beta=0.010)
                        + k3_lat_w * F.smooth_l1_loss(err_l_2, torch.zeros_like(err_l_2), beta=0.004)
                    )

                    err_x_3 = _radial_deadzone_vec(_zero_com_vec(o_k3["w_cart"].float(), bt_k, B_k) - d_tgt_3, dz_x_n)
                    err_l_3 = _radial_deadzone_mat(o_k3["w_strain"].float() - s_tgt_3, dz_l_g)
                    l_k3_s3 = (
                        F.smooth_l1_loss(err_x_3, torch.zeros_like(err_x_3), beta=0.008)
                        + k3_lat_w * F.smooth_l1_loss(err_l_3, torch.zeros_like(err_l_3), beta=0.003)
                    )
                    loss_k3_geom = k3_s2_w * l_k3_s2 + k3_s3_w * l_k3_s3

                if not torch.isfinite(loss_k3_geom):
                    raise RuntimeError(f"[L4-v5.3] Non-finite loss_k3_geom={loss_k3_geom.item()} at step {global_step}")
                (loss_k3_geom * inv_accum).backward()
                k3_v += float(loss_k3_geom.detach().item()) * inv_accum
                del o_k2, o_k3, loss_k3_geom, l_k3_s2, l_k3_s3, d_tgt_2, s_tgt_2, err_x_2, err_l_2, d_tgt_3, s_tgt_3, err_x_3, err_l_3

                # Step 3 (`lam=1.0`) Terminal Thermo (`F -> 0, σ -> 0`) strictly on true `(f_k2_det, c_k2_det, sec_k2_det)`!
                if k3_th_w > 0.0:
                    saved_ufp = aux_criterion.unroll_fmid_thermo_prob
                    aux_criterion.unroll_fmid_thermo_prob = 0.0
                    try:
                        with amp_ctx:
                            l_k3_th, _ = aux_criterion.forward_terminal_thermo_subbatch(
                                micro_student=micro_proxy, micro_batch=sub_b, f_mid=f_k2_det, c_mid=c_k2_det,
                                step=global_step, secant_state=sec_k2_det,
                            )
                    finally:
                        aux_criterion.unroll_fmid_thermo_prob = saved_ufp
                    if not torch.isfinite(l_k3_th):
                        raise RuntimeError(f"[L4-v5.3] Non-finite loss_k3_th={l_k3_th.item()} at step {global_step}")
                    if l_k3_th.requires_grad:
                        (k3_th_w * l_k3_th * inv_accum).backward()
                    k3_v += float((k3_th_w * l_k3_th).detach().item()) * inv_accum
                    del l_k3_th
                del f_k1, c_k1, sec_k1, f_k2_det, c_k2_det, sec_k2_det, sub_b

        for p in all_trainable:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        t21.sync_gradients_all_ranks(all_trainable, world_size=world_size)
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
        optimizer.step()
        scheduler.step()
        global_step += 1

        p69._update_ema(ema_cascade.micro_model, student.micro_model, decay=ema_decay)

        if is_root and global_step > cooldown_start and (
            (global_step - cooldown_start) % 100 == 0 or global_step == total_steps
        ):
            swa_n_models = t57.update_v40_operator_swa(
                swa_model=swa_micro_model, source_model=ema_cascade.micro_model,
                swa_n=swa_n_models, swa_dw_sum_cpu=swa_dw_sum_cpu, swa_full_sum_cpu=swa_full_sum_cpu,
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
                f"[V5.3 L4-MicroK3 Step {global_step:5d}/{total_steps}] "
                f"fl={fl_v:.3f} rep={rep_v:.3f} fs={fs_v:.3f}(cos={fcos_v:.3f}) th={th_v:.3f} k3={k3_v:.3f} | "
                f"rmsd={rmsd_v:.4f}A | lr={cur_lr:.2e} | grad={gnorm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and (not args.no_save) and (global_step % 250 == 0 or global_step == total_steps):
            _save_micro_ck(out_dir / "latest.pt", global_step)

        if is_root and val_loader is not None and pes_clean_ref is not None and val_sidecar is not None and (
            global_step % val_every == 0 or global_step == total_steps
        ):
            ema_cascade.micro_steps = 2
            vm2 = p69.evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            ema_cascade.micro_steps = 3
            vm3 = p69.evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            ema_cascade.micro_steps = 2
            cur_sel = max(_score_k_comparable(vm2), _score_k_comparable(vm3))
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, "k2": vm2, "k3": vm3, "best_sel": max(best_sel, cur_sel)}) + "\n")
                if cur_sel >= best_sel:
                    best_sel = cur_sel
                    _save_micro_ck(out_dir / "best.pt", global_step)
                    _save_micro_ck(out_dir / "latest.pt", global_step)
            print(
                f"  >> [L4-v5.3 Val @ Step {global_step}] "
                f"K2: RMSD={vm2['val_rmsd_dft_mean_A']:.5f} E_Rel={vm2['val_e_mae_vs_teacher_relaxed_meV']:.3f} SelK={_score_k_comparable(vm2):.5f} | "
                f"K3: RMSD={vm3['val_rmsd_dft_mean_A']:.5f} E_Rel={vm3['val_e_mae_vs_teacher_relaxed_meV']:.3f} SelK={_score_k_comparable(vm3):.5f} (best={best_sel:.5f})",
                flush=True,
            )
        p69._barrier(cpu_pg)

    # Controlled Gate G4-v53 Tournament: Evaluate ALL weight candidates at BOTH `micro_steps = 2` AND `micro_steps = 3`!
    if is_root and not args.no_save and val_loader is not None and pes_clean_ref is not None and val_sidecar is not None:
        cands: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
        seen_tags: set = set()
        for nm, fn in [("best_ema", out_dir / "best.pt"), ("latest_ema", out_dir / "latest.pt")]:
            if fn.is_file():
                ck = torch.load(fn, map_location="cpu", weights_only=False)
                st_i = int(ck["step"])
                if ("ema", st_i) not in seen_tags:
                    cands.append((nm, ck["ema_micro_sd"], st_i))
                    seen_tags.add(("ema", st_i))
                if nm == "latest_ema":
                    cands.append(("latest_student", ck["student_micro_sd"], st_i))
                if "swa_micro_sd" in ck and int(ck.get("swa_n_models", 0)) > 0:
                    tag_s = ("swa", int(ck["swa_n_models"]), st_i)
                    if tag_s not in seen_tags:
                        cands.append((f"{nm}_swa", ck["swa_micro_sd"], st_i))
                        seen_tags.add(tag_s)

        s0_pt, b_pt = out_dir / "step_000000.pt", out_dir / "best.pt"
        if s0_pt.is_file() and b_pt.is_file():
            ck0 = torch.load(s0_pt, map_location="cpu", weights_only=False)
            ckb = torch.load(b_pt, map_location="cpu", weights_only=False)
            if int(ckb["step"]) > 0:
                soup_sd = p69._build_v51_micro_operator_svd_soup_sd(
                    cascade_tpl=ema_cascade, sd_a=ck0["ema_micro_sd"], sd_b=ckb["ema_micro_sd"], alpha_b=0.75,
                )
                cands.append(("operator_svd_soup_step0_best_a75", soup_sd, int(ckb["step"])))

        scored_cands: List[Dict[str, Any]] = []
        sd_by_key: Dict[str, Dict[str, torch.Tensor]] = {}
        for nm, m_sd, st_i in cands:
            ema_cascade.micro_model.load_state_dict(m_sd, strict=False)
            rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
            for k_ms in (2, 3):
                ema_cascade.micro_steps = k_ms
                res = p69.evaluate_v51_cascade_val2000(
                    ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=True
                )
                f_med, s_med = _measure_val2000_residual_fs(ema_cascade, val_loader, device)
                cand_key = f"{nm}__K{k_ms}"
                scored_cands.append({
                    "name": cand_key,
                    "base_candidate": nm,
                    "micro_steps": int(k_ms),
                    "step": int(st_i),
                    "residual_fmax_median_eV_A": f_med,
                    "residual_smax_median_GPa": s_med,
                    "val_sel_v53_k_comp": _score_k_comparable(res),
                    **res,
                })
                sd_by_key[cand_key] = m_sd

        scored_cands.sort(key=lambda r: float(r["val_sel_v53_k_comp"]), reverse=True)
        winner = scored_cands[0]
        win_k_ms = int(winner["micro_steps"])
        ema_cascade.micro_model.load_state_dict(sd_by_key[winner["name"]], strict=False)
        rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
        ema_cascade.micro_steps = win_k_ms
        sha_fin = ema_cascade.assert_energy_trunk_0ulp_intact()

        bundle = ema_cascade.export_self_contained_autonomous_bundle_cpu(
            {"stage": "L4_v53", "winner": winner, "winner_micro_steps": win_k_ms}
        )
        bundle_path = out_dir / "l4_v53_autonomous_champion.pt"
        p69._atomic_save_pt(bundle_path, bundle)

        del opt_groups, aux_p, all_trainable, optimizer, scheduler, aux_criterion, pes_clean_ref
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
            ver_m = V51AutonomousEnergyFirstCascade.from_autonomous_bundle(bundle_path, device="cpu")
            assert int(ver_m.micro_steps) == win_k_ms, f"Reloaded micro_steps {ver_m.micro_steps} != {win_k_ms}"
            att = fw.build_attestation([ver_m], ver_m.base_trunk_tensors.values(), [bundle_path])
            del ver_m

        passed_g4 = (
            float(winner["val_rmsd_dft_mean_A"]) <= float(o_cfg.get("gate_max_rmsd_A", 0.0538))
            and float(winner["val_e_mae_vs_teacher_relaxed_meV"]) <= float(o_cfg.get("gate_max_e_rel_meV", 1.55))
            and float(winner["val_moyo_sym_1e2"]) >= float(o_cfg.get("gate_min_moyo_1e2", 0.1800))
        )
        passed_nonreg_g4 = (
            float(winner["val_rmsd_dft_mean_A"]) <= 0.0549
            and float(winner["val_e_mae_vs_teacher_relaxed_meV"]) <= 1.75
            and float(winner["val_moyo_sym_1e2"]) >= 0.1750
        )
        promote_vault = bool(passed_g4 or passed_nonreg_g4)
        vault_dir = Path(args.vault_dir)
        vault_dir.mkdir(parents=True, exist_ok=True)
        final_vault_bundle = vault_dir / "autonomous_champion.pt"
        if promote_vault:
            shutil.copy2(bundle_path, final_vault_bundle)

        g4_doc = {
            "layer_stage": "L4_v53_BoostV53_Riemannian_Micro_K2K3_Tournament_And_Vault_Export",
            "passed_gate_g4_v53": bool(passed_g4),
            "passed_non_regression_g4_vs_v52": bool(passed_nonreg_g4),
            "promoted_to_vault": bool(promote_vault),
            "winner_micro_steps": int(win_k_ms),
            "winner": winner,
            "all_candidates": scored_cands,
            "energy_trunk_0ulp_sha256_verified": sha_fin,
            "autonomous_bundle": str(bundle_path),
            "final_vault_autonomous_bundle": str(final_vault_bundle) if promote_vault else "",
            "zero_teacher_bundle_attestation": att,
        }
        p69._atomic_write_json(out_dir / "l4_gate_summary.json", g4_doc)
        if promote_vault:
            p69._atomic_write_json(vault_dir / "val_2000_dual_summary.json", g4_doc)
        print(f"[L4-v5.3 Gate G4-v53 Summary] {json.dumps(g4_doc)}", flush=True)
    p69._barrier(cpu_pg)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["l1_v53_5pt_anharmonic_pes", "l3_v53_macro_heal", "l4_v53_micro_k3_riemannian"],
        required=True,
    )
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--l1-warmstart-ckpt", type=str, default="")
    ap.add_argument("--l1-healed-pes-ckpt", type=str, default="")
    ap.add_argument("--l3-macro-ckpt", type=str, default="")
    ap.add_argument("--v52-warmstart-bundle", type=str, default="")
    ap.add_argument("--vault-dir", type=str, default=str(ROOT / "model_vault" / "v5.3c_top10_flagship_cycle01"))
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-val", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if "v5.3_top10_flagship_cycle01" in str(Path(args.vault_dir).resolve()): raise RuntimeError(f"Refusing to write into protected V5.3 vault: {args.vault_dir}")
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

    seed = int(cfg.get("seed", 5300)) + rank * 1009
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if args.stage == "l1_v53_5pt_anharmonic_pes":
        run_stage_l1_v53_5pt_anharmonic(args, cfg, rank, world_size, device, cpu_pg)
    elif args.stage == "l3_v53_macro_heal":
        run_stage_l3_v53_macro(args, cfg, rank, world_size, device, cpu_pg)
    else:
        run_stage_l4_v53_micro_k3(args, cfg, rank, world_size, device, cpu_pg)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
