#!/usr/bin/env python3
"""Progressive Layer-by-Layer Trainer for `AtomicFlow V5.2` (`L1-v5.2` Anharmonic FC2+FC3 PES -> `L3-v5.2` Macro -> `L4-v5.2` Micro).

Key Upgrades Over `V5.1` (`CPS = 0.9104 -> Target >= 0.918`, Strictly `< 62,296,064`, `100%` Zero-Teacher):
  1. **Stage `L1-v5.2` (`l1_v52_anharmonic_pes`, `8,000` steps)**:
     - Warm-starts from `V5.1 L1`'s `1.4577 meV` `10L` `ASVDTrunk2D` trunk (`58` scalar matrices, native `delta_mu == 0`).
     - Enforces **Triple Zero-Leakage** (`0%` Val 2000, `0%` WBM, `0%` `PhononDB-103` — explicitly excluding all `103` `mp_id`s!).
     - Adds exact symmetric `(0, +δ, -δ)` 3-point **`FC2` + `FC3` (`d³E/du³`)** anharmonic phonon curvature distillation on
       polar-priority (`<= 6` crystals, `<= 192` atoms) training crystals + DDP global zero-bias `FP64` OOD energy anchor
       (`huber_beta = 0.0015`, `bias_anchor = 2.0`) under DDP-exact `FP64` Energy-Anchored `PCGrad` (`curv_cap = 0.55`).
     - Permanently locks `0.000 ULP` `SHA-256` upon passing **`Gate G1-v52`**.
  2. **Stage `L3-v5.2` (`l3_v52_macro_heal`, `10,000` steps)**:
     - Warm-starts Macro-Flow-LoRA (`boost_1`: `62,007,836 < 62,296,064`, `312` shared ptrs) directly from `V5.1`'s learned
       `L3` effective dense weights projected onto `L1-v5.2` (`~0.059 Å` Step-0 start instead of `0.083 Å`!).
     - Restores full `V33SymBreakMacroAuxCriterion` (pre-warmed `REPA + Basin + Disp` + disjoint `Thermo 1st/2nd + Force-Zero`)
       alongside zero-deadzone `V33SymBreakMacroFlowLoss` (`#335` Prophet-only idemp), `V3.6` velocity KD (`3.0 -> 0.5`),
       `bf16`, and `Operator-SVD SWA` -> **`Gate G3-v52` (`< 0.0575 Å`)**.
  3. **Stage `L4-v5.2` (`l4_v52_micro_riemannian`, `10,000` steps)**:
     - Warm-starts Micro-LoRA directly from `V5.1 L4`'s learned effective dense weights onto locked `L1-v5.2` + `L3-v5.2`
       (`healed_macro_sd` injected prior to `extract_v51_macro_flow_mod_refs` for `0.0` Step-0 drift!).
     - Full `V4.1-P3` Riemannian physics (`forward_force_stress_distill`, `REPA/Step2-REPA`, `Basin`, `Thermo 1st/2nd`, `bf16`,
       `Operator-SVD SWA`, `step0+best` `SVD-Soup`) -> **`Gate G4-v52` (`RMSD < 0.0548 Å`, `E_Rel < 1.60 meV`)** +
       `ZeroTeacherFirewall(strict=True)` Vault export!
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import gzip
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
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
t41 = importlib.import_module("macro_lora_helpers")
t51 = importlib.import_module("asvd_macro_helpers")
t57 = importlib.import_module("riemannian_micro_helpers")
t63 = importlib.import_module("autonomous_pes_helpers")
p68 = importlib.import_module("calibrate_asvd_trunk")
p69 = importlib.import_module("energy_first_stage_helpers")

from prophet_flow.data.clustered_sampler import (
    CompositionClusteredBatchSampler,
    MixedRegimeCurriculum,
)
from prophet_flow.data.trajectory_lmdb import (
    MultiLMDBTrajectoryDataset,
    TrajectoryLMDBDataset,
    collate_prophet_flow,
)
from prophet_flow.data.v26_heavy_tail_dataset import V26HeavyTailTrajectoryDataset
from prophet_flow.eval.zero_teacher_firewall import (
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
from prophet_flow.losses.v52_anharmonic_phonon_loss import (
    build_polar_species_index_sets,
    build_symmetric_anharmonic_triplets,
    compute_polar_anharmonic_graph_mask,
    is_polar_anharmonic_species_list,
    symmetric_fc2_fc3_anharmonic_loss,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    mod_unit_interval,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step, right_log_metric_strain
from prophet_flow.models.mcsd_flow_backbone import ProphetFlowModel
from prophet_flow.models.v35_blocklora_micro import V35BlockLoRARankConfig, _clean_checkpoint_sd
from prophet_flow.models.v36_duallora_cascade import (
    build_v36_blocklora_macro_model,
    extract_operator_deltas_generic,
    extract_v27_base_trunk_tensors,
)
from prophet_flow.models.v40_riemannian_micro import V40RiemannianMicroRefinerModel
from prophet_flow.models.autonomous_pes_cascade import MicroPESFeedbackBridge
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51AutonomousEnergyFirstCascade,
    V51EnergyTrunkASVDConfig,
    V51FlowDualLoRARankConfig,
    V51StatePure10LPES,
    extract_prophet10_metadata_and_sd,
    extract_v51_energy_tap_refs,
    extract_v51_macro_flow_mod_refs,
    parameterize_flow_stage_on_v51_energy_trunk,
    rebind_v51_flow_shared_ptrs,
    relocate_oeq_buffers_to_device,
)


@torch.no_grad()
def _extract_effective_dense_and_nonparam_cpu(m: nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    eff_layers: Dict[str, torch.Tensor] = {}
    non_param_sd: Dict[str, torch.Tensor] = {}
    for mod_name, sm in m.named_modules():
        if parametrize.is_parametrized(sm):
            for attr in sm.parametrizations.keys():
                eff_layers[f"{mod_name}.{attr}"] = getattr(sm, attr).detach().cpu().clone()
    for k, v in m.state_dict().items():
        if ".tp." in k or ".parametrizations." in k or k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask")):
            continue
        if k not in eff_layers:
            non_param_sd[k] = v.detach().cpu().clone()
    return eff_layers, non_param_sd


@torch.no_grad()
def build_v52_cascade_from_v52_energy_and_v51_bundle_warmstart(
    healed_pes_ckpt_path: str | Path,
    v51_bundle_path: str | Path,
    flow_rank_cfg: V51FlowDualLoRARankConfig,
    healed_macro_sd: Optional[Mapping[str, torch.Tensor]] = None,
    use_kernel: bool = True,
    device: Optional[str | torch.device] = None,
    max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
) -> V51AutonomousEnergyFirstCascade:
    """Builds a `V5.2` cascade on locked `L1-v5.2` PES trunk, warm-starting Macro & Micro from `V5.1` effective weights!"""
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev_obj.type == "cuda" and torch.cuda.is_available():
        if dev_obj.index is None:
            dev_obj = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev_obj)
    eff_kernel = bool(use_kernel and dev_obj.type == "cuda" and torch.cuda.is_available())

    pes_ck = torch.load(healed_pes_ckpt_path, map_location="cpu", weights_only=False)
    meta = dict(pes_ck["arch_metadata"])
    asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(pes_ck["asvd_config"])
    pes_sd = pes_ck.get("ema_pes_sd") or pes_ck["pes_state_dict"]
    locked_sha = pes_ck.get("locked_energy_sha256")

    pes_model = V51StatePure10LPES(
        arch_metadata=meta,
        use_kernel=eff_kernel,
        enable_direct_fs_head=bool(pes_ck.get("enable_direct_fs_head", True)),
    ).to(dev_obj)
    pes_model.apply_asvd_parametrization_(asvd_cfg)
    pes_model.load_state_dict(pes_sd, strict=False)
    pes_model.eval()
    pes_model.requires_grad_(False)
    relocate_oeq_buffers_to_device(pes_model, dev_obj)
    if locked_sha is None:
        locked_sha = pes_model.compute_core_pes_sha256_digest()
    elif pes_model.compute_core_pes_sha256_digest() != locked_sha:
        raise RuntimeError("Healed L1-v5.2 PES checkpoint failed its own locked SHA-256 verification!")

    # Load V5.1 autonomous bundle on CPU (~2s!) to extract exact effective dense Macro & Micro weights + arch flags!
    v51_pay = torch.load(v51_bundle_path, map_location="cpu", weights_only=False)
    v51_cas = V51AutonomousEnergyFirstCascade.from_autonomous_bundle(v51_pay, device="cpu", use_kernel=False)
    v51_cas.eval()
    o3_specs = dict(v51_cas.o3_specs)
    mac_flags = dict(v51_pay["macro_arch_flags"])
    mic_flags = dict(v51_pay["micro_arch_flags"])
    mac_dense_w, mac_non_param = _extract_effective_dense_and_nonparam_cpu(v51_cas.macro_model)
    mic_dense_w, mic_non_param = _extract_effective_dense_and_nonparam_cpu(v51_cas.micro_model)
    init_warp = float(v51_cas.micro_model.current_warp_coeff()) if bool(mic_flags.get("enable_warped_pullback", True)) else 0.0
    del v51_cas, v51_pay

    macro_model = ProphetFlowModel(
        n_species=len(meta["atomic_numbers"]),
        lmax=int(meta["lmax"]),
        hidden_irreps=str(meta["hidden_irreps"]),
        n_layers=len(flow_rank_cfg.tap_layers),
        cutoffs=list(meta["cutoffs"]),
        radial_basis_size=int(meta["radial_basis_size"]),
        radial_mlp_size=int(meta["radial_mlp_size"]),
        radial_mlp_layers=int(meta["radial_mlp_layers"]),
        radial_polynomial_p=float(meta["radial_polynomial_p"]),
        mlp_init_scale=float(meta["mlp_init_scale"]),
        index_weights=bool(meta["index_weights"]),
        layer_norm=bool(meta["layer_norm"]),
        shift=float(meta["shift"]),
        scale=float(meta["scale"]),
        avg_n_neighbors=float(meta["avg_n_neighbors"]),
        atom_energies=list(meta["atom_energies"]),
        atomic_numbers=list(meta["atomic_numbers"]),
        use_kernel=eff_kernel,
        model_name=str(meta.get("model_name", "prophet-06")),
        cond_dim=int(mac_flags["cond_dim"]),
        enable_edge_spring=bool(mac_flags["enable_edge_spring"]),
        edge_spring_cutoff=float(mac_flags["edge_spring_cutoff"]),
        edge_spring_hidden_dim=int(mac_flags["edge_spring_hidden_dim"]),
        enable_wyckoff_seed=bool(mac_flags["enable_wyckoff_seed"]),
        fp32_sh_and_step=bool(mac_flags["fp32_sh_and_step"]),
    ).to(dev_obj)
    macro_model.load_state_dict(mac_non_param, strict=False)

    e_refs = extract_v51_energy_tap_refs(pes_model, tap_layers=flow_rank_cfg.tap_layers)
    parameterize_flow_stage_on_v51_energy_trunk(
        flow_model=macro_model,
        energy_tap_refs=e_refs,
        o3_specs=o3_specs,
        flow_rank_cfg=flow_rank_cfg,
        is_micro=False,
        target_dense_weights=mac_dense_w,
        asvd_damp=float(asvd_cfg.asvd_damp),
    )
    if healed_macro_sd is not None:
        macro_model.load_state_dict(healed_macro_sd, strict=False)

    micro_model = V40RiemannianMicroRefinerModel(
        n_species=len(meta["atomic_numbers"]),
        lmax=int(meta["lmax"]),
        hidden_irreps=str(meta["hidden_irreps"]),
        n_layers=len(flow_rank_cfg.tap_layers),
        cutoffs=list(meta["cutoffs"]),
        radial_basis_size=int(meta["radial_basis_size"]),
        radial_mlp_size=int(meta["radial_mlp_size"]),
        radial_mlp_layers=int(meta["radial_mlp_layers"]),
        radial_polynomial_p=float(meta["radial_polynomial_p"]),
        mlp_init_scale=float(meta["mlp_init_scale"]),
        index_weights=bool(meta["index_weights"]),
        layer_norm=bool(meta["layer_norm"]),
        shift=float(meta["shift"]),
        scale=float(meta["scale"]),
        avg_n_neighbors=float(meta["avg_n_neighbors"]),
        atom_energies=list(meta["atom_energies"]),
        atomic_numbers=list(meta["atomic_numbers"]),
        use_kernel=eff_kernel,
        model_name=str(meta.get("model_name", "prophet-06")),
        cond_dim=int(mic_flags["cond_dim"]),
        max_disp_A=float(mic_flags["max_disp_A"]),
        max_strain=float(mic_flags["max_strain"]),
        enable_edge_spring=bool(mic_flags["enable_edge_spring"]),
        edge_spring_cutoff=float(mic_flags["edge_spring_cutoff"]),
        edge_spring_hidden_dim=int(mic_flags["edge_spring_hidden_dim"]),
        enable_secant_memory=bool(mic_flags["enable_secant_memory"]),
        enable_spd_metric_arch=bool(mic_flags["enable_spd_metric_arch"]),
        enable_powell_bfgs=bool(mic_flags["enable_powell_bfgs"]),
        enable_warped_pullback=bool(mic_flags["enable_warped_pullback"]),
        riem_hidden_dim=int(mic_flags.get("riem_hidden_dim", 48)),
        piezo_channels=int(mic_flags.get("piezo_channels", 16)),
        voigt_hidden_dim=int(mic_flags.get("voigt_hidden_dim", 48)),
        voigt_c02=int(mic_flags.get("voigt_c02", 24)),
        voigt_c4=int(mic_flags.get("voigt_c4", 16)),
    ).to(dev_obj)
    micro_model.load_state_dict(mic_non_param, strict=False)
    if bool(mic_flags.get("enable_warped_pullback", True)):
        micro_model.set_warp_coeff(init_warp)

    f_refs = extract_v51_macro_flow_mod_refs(macro_model, n_taps=len(flow_rank_cfg.tap_layers))
    parameterize_flow_stage_on_v51_energy_trunk(
        flow_model=micro_model,
        energy_tap_refs=e_refs,
        o3_specs=o3_specs,
        flow_rank_cfg=flow_rank_cfg,
        is_micro=True,
        macro_flow_mod_refs=f_refs,
        target_dense_weights=mic_dense_w,
        asvd_damp=float(asvd_cfg.asvd_damp),
    )

    mic_bridge = MicroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim).to(dev_obj)
    cascade = V51AutonomousEnergyFirstCascade(
        pes_model=pes_model,
        macro_model=macro_model,
        micro_model=micro_model,
        o3_specs=o3_specs,
        asvd_cfg=asvd_cfg,
        flow_rank_cfg=flow_rank_cfg,
        micro_bridge=mic_bridge,
        macro_steps=2,
        micro_steps=2,
        enable_terminal_micro_pes_bridge=False,
        locked_energy_sha256=locked_sha,
        max_total_params=int(max_total_params),
    )
    cascade.assert_energy_trunk_0ulp_intact()
    relocate_oeq_buffers_to_device(cascade, dev_obj)
    return cascade


_MP_ID_RE = re.compile(r"(?:mp|mvc)-\d+")


def _extract_mp_tokens(raw: Any) -> Set[str]:
    s = str(raw or "").strip()
    if not s:
        return set()
    toks = set(_MP_ID_RE.findall(s))
    toks.add(s)
    return toks


def _load_phonondb103_exclude_ids(json_path_str: str) -> Set[str]:
    out: Set[str] = set()
    cand_paths: List[Path] = []
    if json_path_str:
        cand_paths.append(Path(json_path_str))
    cand_paths.extend(
        [
            ROOT / "data" / "phonons" / "2024-11-09-kappas-phononDB-PBE-noNAC.json.gz",
            Path("data/phonons/2024-11-09-kappas-phononDB-PBE-noNAC.json.gz"),
        ]
    )
    for p in cand_paths:
        if not p.is_file():
            continue
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                doc = json.load(fh)
        else:
            doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, Mapping) and isinstance(doc.get("per_material"), list):
            for item in doc["per_material"]:
                for tok in _extract_mp_tokens(item.get("material_id", "")):
                    if _MP_ID_RE.fullmatch(tok):
                        out.add(tok)
        elif isinstance(doc, Mapping):
            for k_raw, v_raw in doc.items():
                for tok in _extract_mp_tokens(k_raw):
                    if _MP_ID_RE.fullmatch(tok):
                        out.add(tok)
                if isinstance(v_raw, Mapping):
                    for k_id in ("material_id", "mp_id"):
                        for tok in _extract_mp_tokens(v_raw.get(k_id, "")):
                            if _MP_ID_RE.fullmatch(tok):
                                out.add(tok)
        elif isinstance(doc, list):
            for item in doc:
                if isinstance(item, Mapping):
                    for k_id in ("material_id", "mp_id"):
                        for tok in _extract_mp_tokens(item.get(k_id, "")):
                            if _MP_ID_RE.fullmatch(tok):
                                out.add(tok)
        if len(out) >= 103:
            break
    if len(out) < 103:
        raise RuntimeError(
            f"[V5.2 Triple Zero-Leakage Firewall] Expected >= 103 PhononDB-103 mp_ids, got {len(out)} "
            f"(checked {[str(c) for c in cand_paths]})."
        )
    return out


def _collect_val_exclude_ids(calib_dir: Path) -> Set[str]:
    excl: Set[str] = set()
    side_p = calib_dir / "val_2000_pes_phonon_ref.pt"
    if side_p.is_file():
        vs = torch.load(side_p, map_location="cpu", weights_only=False)
        for fr_v in vs.get("val_true_dft_equilibria", []):
            for k_id in ("mp_id", "material_id", "traj_id"):
                excl |= _extract_mp_tokens(fr_v.get(k_id, ""))
        del vs
    vp_p = ROOT / "data_store" / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    if vp_p.is_file():
        vp_raw = torch.load(vp_p, map_location="cpu", weights_only=False)
        vp_list = list(vp_raw if isinstance(vp_raw, list) else vp_raw.get("pairs", vp_raw))
        for it_v in vp_list:
            for k_id in ("traj_id", "mp_id", "material_id"):
                excl |= _extract_mp_tokens(it_v.get(k_id, ""))
        del vp_raw
    return excl


def _build_v52_zero_leakage_dataloaders(
    cfg: Dict[str, Any],
    exclude_ids: Set[str],
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int = 5201,
    val_seed: int = 5000,
    no_val: bool = False,
) -> Tuple[Optional[DataLoader], Any, Optional[DataLoader], int]:
    """Mirrors `t63.build_v50_dataloaders` while strictly pre-filtering `exclude_ids` (PhononDB-103 + Val 2000)
    out of EVERY training LMDB shard via native `V26HeavyTailTrajectoryDataset(indices=keep_idx)`!"""
    d_cfg = cfg["data"]
    o_cfg = cfg["optim"]
    c_cfg = cfg.get("curriculum") or {}
    max_s = int(o_cfg.get("max_steps", 8000))
    cd_s = int(o_cfg.get("cooldown_start_step", int(0.65 * max_s)))
    s1 = int(c_cfg.get("stage1_steps", 0))
    s2 = int(c_cfg.get("stage2_steps", cd_s))
    s3 = int(c_cfg.get("stage3_steps", max(1, max_s - cd_s)))
    batch_size = int(d_cfg.get("batch_size_per_gpu", 40))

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
    p3_lmdb = ROOT / "data_store" / "v40_p3_multi_transmute_extra40k" / "lmdb_train_multi_transmute"
    if isinstance(train_lmdb_spec, list) and (p3_lmdb / "trajectories.lmdb").is_file():
        if str(p3_lmdb) not in [str(x) for x in train_lmdb_spec]:
            train_lmdb_spec = list(train_lmdb_spec) + [str(p3_lmdb)]

    if isinstance(train_lmdb_spec, (str, Path)):
        paths = [Path(p.strip()) for p in str(train_lmdb_spec).split(",") if p.strip()]
    else:
        paths = [Path(p) for p in train_lmdb_spec]

    children: List[V26HeavyTailTrajectoryDataset] = []
    total_excluded_rows = 0
    total_kept_rows = 0
    for i, p in enumerate(paths):
        keep_idx: Optional[np.ndarray] = None
        meta_p = p / "meta_index.parquet"
        if exclude_ids and meta_p.is_file():
            schema_cols = set(pq.ParquetFile(meta_p).schema.names)
            id_cols = [c for c in ("traj_id", "mp_id", "material_id") if c in schema_cols]
            if id_cols:
                tbl = pq.read_table(meta_p, columns=id_cols)
                n_rows = int(tbl.num_rows)
                col_lists = [tbl[c].to_pylist() for c in id_cols]
                keep_list: List[int] = []
                for row_i in range(n_rows):
                    hit = False
                    for cl in col_lists:
                        val = cl[row_i]
                        if val is not None:
                            s_val = str(val).strip()
                            if s_val in exclude_ids or any(m in exclude_ids for m in _MP_ID_RE.findall(s_val)):
                                hit = True
                                break
                    if not hit:
                        keep_list.append(row_i)
                total_excluded_rows += n_rows - len(keep_list)
                total_kept_rows += len(keep_list)
                if len(keep_list) < n_rows:
                    keep_idx = np.asarray(keep_list, dtype=np.int64)
        ds_i = V26HeavyTailTrajectoryDataset(
            db_dir=p,
            indices=keep_idx,
            fixed_point_prob=float(d_cfg.get("fixed_point_prob_dataset", 0.0)),
            one_step_prob=float(d_cfg.get("one_step_prob", 1.0)),
            ridge_prob=float(d_cfg.get("ridge_prob", 0.04)),
            heavy_tail_shear_prob=float(d_cfg.get("heavy_tail_shear_prob", 0.42)),
            sublattice_shock_prob=float(d_cfg.get("sublattice_shock_prob", 0.60)),
            multi_sublattice_prob=float(d_cfg.get("multi_sublattice_prob", 0.55)),
            static_alpha_core=float(d_cfg.get("static_alpha_core", 0.66)),
            seed=int(seed) + rank + i * 101,
        )
        children.append(ds_i)

    train_ds = children[0] if len(children) == 1 else MultiLMDBTrajectoryDataset(children)
    if rank == 0:
        print(
            f"[V5.2 Triple Zero-Leakage LMDB Filter] Filtered {len(paths)} training LMDBs against "
            f"{len(exclude_ids):,} forbidden IDs -> excluded {total_excluded_rows:,} rows, kept {len(train_ds):,} rows.",
            flush=True,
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
    return train_loader, train_sampler, val_loader, int(total_excluded_rows)


def _score_l1_v52(vm: Mapping[str, Any]) -> float:
    v2k_mae = float(vm.get("val2000_eq_e_mae_vs_teacher_meV", vm["val_e_mae_vs_teacher_meV"]))
    v2k_bias = abs(float(vm.get("val2000_eq_e_bias_vs_teacher_meV", vm["val_e_bias_vs_teacher_meV"])))
    side_e = float(vm["val_e_mae_vs_teacher_meV"])
    f_ph = float(vm["val_f_mae_phonon_meV_A"])
    k_srme = float(vm["val_k_phonon_srme_proxy"])
    return round(-1.0 * v2k_mae - 0.50 * v2k_bias - 0.15 * side_e - 0.08 * f_ph - 12.0 * k_srme, 6)


# ==================== STAGE L1-v5.2: ANHARMONIC FC2+FC3 + ZERO-BIAS OOD 10L PES HEAL ====================
def run_stage_l1_v52_anharmonic(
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
    l1_cfg = dict(cfg.get("l1_v52") or {})
    init_ckpt_path = args.l1_warmstart_ckpt or p_cfg["v51_l1_healed_pes_ckpt"]
    init_ck = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
    meta = dict(init_ck["arch_metadata"])
    asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(init_ck["asvd_config"])
    init_sd = init_ck.get("ema_pes_sd") or init_ck["pes_state_dict"]
    use_kern = bool(device.type == "cuda" and torch.cuda.is_available())

    def _build_pes(k_flag: bool) -> V51StatePure10LPES:
        pm = V51StatePure10LPES(arch_metadata=meta, use_kernel=k_flag, enable_direct_fs_head=True).to(device)
        pm.apply_asvd_parametrization_(asvd_cfg)
        pm.load_state_dict(init_sd, strict=False)
        relocate_oeq_buffers_to_device(pm, device)
        return pm

    student_pes = _build_pes(use_kern)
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
                print(f"[L1-v5.2 OEQ Double-Backward Probe] Falling back to use_kernel=False ({exc_oeq})", flush=True)
            del student_pes
            torch.cuda.empty_cache()
            student_pes = _build_pes(False)

    ema_pes = _build_pes(use_kern)
    ema_pes.eval()
    ema_pes.requires_grad_(False)

    _, clean_sd = extract_prophet10_metadata_and_sd(p_cfg["prophet_checkpoint"])
    pes_clean_ref = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=False).to(device)
    pes_clean_ref.load_dense_prophet10_weights_(clean_sd)
    pes_clean_ref.eval()
    pes_clean_ref.requires_grad_(False)
    relocate_oeq_buffers_to_device(pes_clean_ref, device)
    del clean_sd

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
    optimizer = torch.optim.AdamW(
        [
            {"params": asvd_params, "lr": float(l1_cfg.get("lr_asvd", 4.0e-5)), "weight_decay": 0.0},
            {"params": dense_params, "lr": float(l1_cfg.get("lr_dense", 4.0e-6)), "weight_decay": 0.0},
            {"params": dir_head_params, "lr": float(l1_cfg.get("lr_dir_head", 1.5e-4)), "weight_decay": 1.0e-5},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    total_steps = int(args.max_steps or l1_cfg.get("max_steps", 8000))
    warmup_steps = min(int(l1_cfg.get("warmup_steps", 200)), max(1, total_steps // 10))
    cooldown_start = min(int(l1_cfg.get("cooldown_start_step", int(0.60 * total_steps))), max(1, int(0.65 * total_steps)))
    min_lr_ratio = float(l1_cfg.get("min_lr_ratio", 0.05))
    ema_decay = float(l1_cfg.get("ema_decay", 0.9960))
    scheduler = p69._make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    seed = 5201 + rank * 1009
    calib_dir = Path(p_cfg["calib_dir"])
    val_sidecar_full = torch.load(calib_dir / "val_2000_pes_phonon_ref.pt", map_location="cpu", weights_only=False)
    val_sidecar = val_sidecar_full if (is_root and not args.no_val) else None

    # Triple Zero-Leakage ID Exclusion (`Val 2000` + `PhononDB-103` [103/103] + `0% WBM`) across BOTH LMDBs & MPtrj!
    excl_ids: Set[str] = set()
    for fr_v in val_sidecar_full.get("val_true_dft_equilibria", []):
        for k_id in ("mp_id", "material_id", "traj_id"):
            excl_ids |= _extract_mp_tokens(fr_v.get(k_id, ""))
    vp_l1_path = ROOT / "data_store" / "exp_dft_tail_splicing" / "val_2000_pairs.pt"
    val_pairs_l1: Optional[List[Dict[str, Any]]] = None
    if vp_l1_path.is_file():
        vp_raw = torch.load(vp_l1_path, map_location="cpu", weights_only=False)
        vp_list = list(vp_raw if isinstance(vp_raw, list) else vp_raw.get("pairs", vp_raw))
        for it_v in vp_list:
            for k_id in ("traj_id", "mp_id", "material_id"):
                excl_ids |= _extract_mp_tokens(it_v.get(k_id, ""))
        if is_root and not args.no_val:
            val_pairs_l1 = vp_list
        del vp_raw
    del val_sidecar_full

    phonondb_ids = _load_phonondb103_exclude_ids(str(p_cfg.get("phonondb103_exclude_json", "")))
    excl_ids |= phonondb_ids

    train_loader, train_sampler, _, lmdb_excl_rows = _build_v52_zero_leakage_dataloaders(
        cfg=cfg, exclude_ids=excl_ids, rank=rank, world_size=world_size, device=device, seed=seed, no_val=True
    )

    hh_idx, ch_idx, cat_idx = build_polar_species_index_sets(meta["atomic_numbers"])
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
            toks_mid = _extract_mp_tokens(mid)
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
    n_polar_mp = sum(1 for fr in mptrj_pool if is_polar_anharmonic_species_list(fr["species"], hh_idx, ch_idx, cat_idx))
    if is_root:
        print(
            f"[L1-v5.2 Triple Zero-Leakage Corpus] Loaded {len(mptrj_pool):,} MPtrj frames/rank "
            f"(polar={n_polar_mp:,}, MPtrj PhononDB-103 excluded={n_phonondb_excluded:,}, "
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
        best_sel = _score_l1_v52(v0)
        if not args.no_save:
            with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": 0, "sel_l1_v52": best_sel, **v0}) + "\n")
            _save_l1_ck(out_dir / "best.pt", 0)
        print(
            f"  >> [L1-v5.2 Init @ Step 0] Val2000_Eq={v0.get('val2000_eq_e_mae_vs_teacher_meV', 0.0):.4f} meV "
            f"(bias={v0.get('val2000_eq_e_bias_vs_teacher_meV', 0.0):+.4f}) | SideE={v0['val_e_mae_vs_teacher_meV']:.4f} meV | "
            f"F_ph={v0['val_f_mae_phonon_meV_A']:.2f} meV/A | K_SRME={v0['val_k_phonon_srme_proxy']:.5f} | Sel={best_sel:.4f}",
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

    mptrj_prob = float(l1_cfg.get("mptrj_prob", 0.45))
    huber_beta_e = float(l1_cfg.get("energy_huber_beta", 0.0015))
    pair_diff_w = float(l1_cfg.get("energy_pair_diff_weight", 1.50))
    bias_anchor_w = float(l1_cfg.get("energy_bias_anchor", 2.00))
    tri_max_cryst = int(l1_cfg.get("triplet_max_crystals", 6))
    tri_max_atoms = int(l1_cfg.get("triplet_max_atoms", 192))
    rattle_rng = tuple(float(x) for x in l1_cfg.get("rattle_amp_range", [0.015, 0.045]))
    voigt_rng = tuple(float(x) for x in l1_cfg.get("voigt_strain_range", [0.002, 0.008]))
    voigt_p = float(l1_cfg.get("voigt_prob", 0.25))
    polar_prio_w = float(l1_cfg.get("polar_priority_weight", 2.5))
    polar_max_frac = float(l1_cfg.get("polar_max_fraction", 0.60))
    polar_loss_w = float(l1_cfg.get("polar_loss_weight", 1.50))
    w_fc2 = float(l1_cfg.get("w_fc2", 0.35))
    w_fc3 = float(l1_cfg.get("w_fc3", 0.25))
    w_work = float(l1_cfg.get("w_work", 1.50))
    w_eq0 = float(l1_cfg.get("w_eq0", 0.25))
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
            # Rank-invariant coin flip so DDP ranks advance `train_loader` in lockstep & compute homogeneous `bias_anchor`
            use_mptrj = bool(mptrj_pool) and (
                random.Random(5200 + int(global_step) * 97 + int(micro_idx)).random() < mptrj_prob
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

            # Disjoint Pass A: Tight FP64 Energy + Global DDP Zero-Bias Anchor + Detached direct_fs_head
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
                overbind_penalty_weight=0.0,
            )
            loc_bias_64 = (pes_dir_out["energy_per_atom"].double() - t_cons["energy_per_atom"].double()).mean()
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                glob_bias_det = loc_bias_64.detach().clone()
                dist.all_reduce(glob_bias_det, op=dist.ReduceOp.SUM)
                glob_bias_det.div_(float(world_size))
                eff_bias_64 = (glob_bias_det - loc_bias_64.detach()) + loc_bias_64
            else:
                eff_bias_64 = loc_bias_64
            bias_anchor = (eff_bias_64 ** 2).to(torch.float32)

            loss_e = 50.0 * (loss_e_core + bias_anchor_w * bias_anchor)
            loss_dir = asinh_charbonnier_vec_loss(
                pes_dir_out["pred_forces_dir"], t_cons["forces_cons"].float()
            ) + 0.35 * asinh_charbonnier_stress_loss(pes_dir_out["pred_stress_dir"], t_cons["stress_cons"].float())
            if not torch.isfinite(loss_e + loss_dir):
                raise RuntimeError(f"[L1-v5.2] Non-finite Pass-A loss at step {global_step}")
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

            # Disjoint Pass B: Symmetric 3-Point (0, +δ, -δ) FC2 + FC3 Anharmonic Curvature (Polar-Prioritized, <= 6 cryst / <= 192 atoms!)
            counts_b = torch.bincount(bt_b, minlength=B_cur)
            polar_b = compute_polar_anharmonic_graph_mask(sp_b, bt_b, B_cur, hh_idx, ch_idx, cat_idx).cpu().tolist()
            # Weighted random ordering (polar crystals get `polar_prio_w` priority, capped at `polar_max_frac`)
            scored_idx: List[Tuple[float, int]] = []
            for cid_i in range(B_cur):
                w_i = polar_prio_w if polar_b[cid_i] else 1.0
                u_i = max(mp_rng.random(), 1e-9)
                scored_idx.append((u_i ** (1.0 / w_i), cid_i))
            scored_idx.sort(key=lambda x: x[0], reverse=True)

            picked_d4: List[int] = []
            d4_atoms = 0
            n_pol_picked = 0
            max_pol_allowed = max(1, int(math.ceil(polar_max_frac * float(tri_max_cryst))))
            min_na_b = int(counts_b.min().item()) if B_cur > 0 else 0
            for _, cid_i in scored_idx:
                na_i = int(counts_b[cid_i].item())
                if na_i < 2 or na_i > tri_max_atoms:
                    continue  # 1-atom cells have 0 optical modes; >tri_max_atoms hard-capped against 3-pt OOM
                if not picked_d4 and na_i > 120 and min_na_b <= 120:
                    continue
                if polar_b[cid_i] and n_pol_picked >= max_pol_allowed and len(picked_d4) >= 2:
                    continue
                if picked_d4 and (len(picked_d4) >= tri_max_cryst or (d4_atoms + na_i) > tri_max_atoms):
                    continue
                picked_d4.append(cid_i)
                d4_atoms += na_i
                if polar_b[cid_i]:
                    n_pol_picked += 1
                if len(picked_d4) >= tri_max_cryst or d4_atoms >= int(0.9 * tri_max_atoms):
                    break
            if not picked_d4 and B_cur > 0:
                min_cid = int(torch.argmin(counts_b).item())
                min_na_val = int(counts_b[min_cid].item())
                if 2 <= min_na_val <= tri_max_atoms:
                    picked_d4 = [min_cid]

            if picked_d4:
                p_d4, _ = torch.sort(torch.tensor(picked_d4, dtype=torch.long, device=device))
                n_d4 = int(p_d4.numel())
                rm_d4 = torch.full((B_cur,), -1, dtype=torch.long, device=device)
                rm_d4[p_d4] = torch.arange(n_d4, dtype=torch.long, device=device)
                b_d4_r = rm_d4.index_select(0, bt_b)
                m_d4 = b_d4_r >= 0
            else:
                m_d4 = torch.zeros((int(sp_b.shape[0]),), dtype=torch.bool, device=device)
            if bool(m_d4.any()):
                sp_4 = sp_b[m_d4]
                f0_4 = f_eq[m_d4]
                c0_4 = c_eq.index_select(0, p_d4)
                b_4 = b_d4_r[m_d4]
                pol_4 = compute_polar_anharmonic_graph_mask(sp_4, b_4, n_d4, hh_idx, ch_idx, cat_idx)
                tri = build_symmetric_anharmonic_triplets(
                    sp_4, f0_4, c0_4, b_4, rattle_amp_range=rattle_rng, voigt_strain_range=voigt_rng, voigt_prob=voigt_p
                )
                with torch.no_grad():
                    tc_0 = pes_clean_ref.forward_conservative(sp_4, f0_4, c0_4, b_4, create_graph=False)
                    tc_p = pes_clean_ref.forward_conservative(sp_4, tri["frac_plus"], tri["cell_plus"], b_4, create_graph=False)
                    tc_m = pes_clean_ref.forward_conservative(sp_4, tri["frac_minus"], tri["cell_minus"], b_4, create_graph=False)

                out_0 = student_pes.forward_conservative(sp_4, f0_4, c0_4, b_4, create_graph=True)
                out_p = student_pes.forward_conservative(sp_4, tri["frac_plus"], tri["cell_plus"], b_4, create_graph=True)
                out_m = student_pes.forward_conservative(sp_4, tri["frac_minus"], tri["cell_minus"], b_4, create_graph=True)

                l_cons_fs = 0.5 * (
                    asinh_charbonnier_vec_loss(out_p["forces_cons"], tc_p["forces_cons"].float())
                    + asinh_charbonnier_vec_loss(out_m["forces_cons"], tc_m["forces_cons"].float())
                ) + 0.075 * (
                    asinh_charbonnier_stress_loss(out_p["stress_cons"], tc_p["stress_cons"].float())
                    + asinh_charbonnier_stress_loss(out_m["stress_cons"], tc_m["stress_cons"].float())
                )
                l_fc2, l_fc3, l_eq0, anh_m = symmetric_fc2_fc3_anharmonic_loss(
                    f_pred_0=out_0["forces_cons"], f_pred_p=out_p["forces_cons"], f_pred_m=out_m["forces_cons"],
                    f_ref_0=tc_0["forces_cons"].float(), f_ref_p=tc_p["forces_cons"].float(), f_ref_m=tc_m["forces_cons"].float(),
                    s_pred_0=out_0["stress_cons"], s_pred_p=out_p["stress_cons"], s_pred_m=out_m["stress_cons"],
                    s_ref_0=tc_0["stress_cons"].float(), s_ref_p=tc_p["stress_cons"].float(), s_ref_m=tc_m["stress_cons"].float(),
                    du_rms_b=tri["du_rms_b"],
                    deps_frob_b=tri["deps_frob_b"],
                    is_voigt_b=tri["is_voigt_b"],
                    batch=b_4,
                    polar_graph_mask=pol_4,
                    polar_loss_weight=polar_loss_w,
                    elastic_weight=0.08,
                )
                l_wk_p = cauchy_born_trapezoidal_work_loss(
                    out_0["energy_per_atom"], out_p["energy_per_atom"],
                    out_0["forces_cons"], out_p["forces_cons"],
                    out_0["stress_cons"], out_p["stress_cons"],
                    f0_4, tri["frac_plus"], c0_4, tri["cell_plus"], b_4,
                )
                l_wk_m = cauchy_born_trapezoidal_work_loss(
                    out_0["energy_per_atom"], out_m["energy_per_atom"],
                    out_0["forces_cons"], out_m["forces_cons"],
                    out_0["stress_cons"], out_m["stress_cons"],
                    f0_4, tri["frac_minus"], c0_4, tri["cell_minus"], b_4,
                )
                l_pass_b = l_cons_fs + w_fc2 * l_fc2 + w_fc3 * l_fc3 + w_work * 0.5 * (l_wk_p + l_wk_m) + w_eq0 * l_eq0
                if not torch.isfinite(l_pass_b):
                    raise RuntimeError(f"[L1-v5.2] Non-finite Pass-B anharmonic loss at step {global_step}")
                step_log.update(anh_m)
                (l_pass_b * inv_accum).backward()
                for idx_p, p in enumerate(trunk_trainable):
                    if p.grad is not None:
                        g_c_acc[idx_p] = (
                            p.grad.detach().clone() if g_c_acc[idx_p] is None else (g_c_acc[idx_p] + p.grad.detach())
                        )
                        p.grad = None
                del out_0, out_p, out_m, tc_0, tc_p, tc_m, l_cons_fs, l_fc2, l_fc3, l_eq0, l_wk_p, l_wk_m, l_pass_b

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
            curv_scale = min(1.0, (curv_cap * norm_e) / max(norm_cp, 1.0e-12)) if norm_e > 0.0 else 0.0
            for p, ge_i, gcp_i in zip(trunk_trainable, g_e_sync, g_c_perp):
                p.grad = (ge_i + curv_scale * gcp_i).contiguous()

        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk_trainable, max_norm=1.0).item())
        torch.nn.utils.clip_grad_norm_(dir_head_params, max_norm=1.0)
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
                f"[V5.2 L1-Anharm Step {global_step:5d}/{total_steps}] "
                f"E_MAE={step_log.get('e_mae_meV', 0.0):.2f}meV | F_dir={step_log.get('f_dir_mae_meV_A', 0.0):.1f} | "
                f"FC2={step_log.get('k_fc2_srme_p', 0.0):.4f} FC3={step_log.get('k_fc3_srme_p', 0.0):.4f} "
                f"(anh={step_log.get('f_anh_mae_meV_A', 0.0):.1f}meV/A) | lr={cur_lr:.2e} | grad={gnorm:.3f} | "
                f"{dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and (not args.no_save) and (global_step % 250 == 0 or global_step == total_steps):
            _save_l1_ck(out_dir / "latest.pt", global_step)

        if is_root and val_sidecar is not None and (global_step % val_every == 0 or global_step == total_steps):
            vm = p68.evaluate_10l_pes_on_val_sidecar(ema_pes, pes_clean_ref, val_sidecar, device, val_pairs=val_pairs_l1)
            cur_sel = _score_l1_v52(vm)
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": global_step, "sel_l1_v52": cur_sel, **vm}) + "\n")
                if cur_sel >= best_sel:
                    best_sel = cur_sel
                    _save_l1_ck(out_dir / "best.pt", global_step)
                    _save_l1_ck(out_dir / "latest.pt", global_step)
            print(
                f"  >> [L1-v5.2 Val @ Step {global_step}] Val2000_Eq={vm.get('val2000_eq_e_mae_vs_teacher_meV', 0.0):.4f} meV "
                f"(bias={vm.get('val2000_eq_e_bias_vs_teacher_meV', 0.0):+.4f}) | SideE={vm['val_e_mae_vs_teacher_meV']:.4f} | "
                f"F_ph={vm['val_f_mae_phonon_meV_A']:.2f} meV/A | K_SRME={vm['val_k_phonon_srme_proxy']:.5f} | "
                f"Sel={cur_sel:.4f} (best={best_sel:.4f})",
                flush=True,
            )
        p69._barrier(cpu_pg)

    if is_root and not args.no_save:
        # Candidate tournament: best_ema vs latest_ema vs latest_student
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
                sc_c = _score_l1_v52(vm_c)
                scored_l1.append({"name": nm, "step": st_i, "sel_l1_v52": sc_c, **vm_c})
                sd_map[nm] = p_sd
            scored_l1.sort(key=lambda r: float(r["sel_l1_v52"]), reverse=True)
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
                "stage": "L1_v52_anharmonic_healed_10l_pes_frozen",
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
                v2k_mae <= float(l1_cfg.get("gate_max_val2000_eq_meV", 1.35))
                and abs(v2k_bias) <= float(l1_cfg.get("gate_max_abs_bias_meV", 0.30))
                and float(final_vm["val_e_mae_vs_teacher_meV"]) <= float(l1_cfg.get("gate_max_side_e_meV", 3.10))
                and float(final_vm["val_f_mae_phonon_meV_A"]) <= float(l1_cfg.get("gate_max_f_ph_meV_A", 15.5))
                and float(final_vm["val_k_phonon_srme_proxy"]) <= float(l1_cfg.get("gate_max_k_srme_proxy", 0.062))
                and f1_gap >= min_f1_gap
            )
            passed_nonreg_g1 = (
                v2k_mae <= 1.50
                and abs(v2k_bias) <= 0.35
                and float(final_vm["val_f_mae_phonon_meV_A"]) <= 18.0
                and float(final_vm["val_k_phonon_srme_proxy"]) <= 0.072
                and f1_gap >= min_f1_gap
            )
        gate_doc = {
            "layer_stage": "L1_v52_Anharmonic_FC2FC3_10L_PES_Heal_And_Freeze",
            "passed_gate_g1_v52": bool(passed_g1),
            "passed_non_regression_g1_vs_v51": bool(passed_nonreg_g1),
            "best_step": int(win_step),
            "locked_energy_sha256": locked_sha,
            "healed_pes_checkpoint": str(healed_path),
            "phonondb103_excluded_frames_mptrj": int(n_phonondb_excluded),
            "phonondb103_excluded_rows_lmdb": int(lmdb_excl_rows),
            "val_metrics": final_vm,
            "all_candidates": scored_l1,
        }
        p69._atomic_write_json(out_dir / "l1_gate_summary.json", gate_doc)
        print(f"[L1-v5.2 Gate G1-v52 Summary] {json.dumps(gate_doc)}", flush=True)
    p69._barrier(cpu_pg)


# ==================== STAGE L3-v5.2: MACRO-FLOW-LORA + FULL V33 AUX CRITERION (10,000 STEPS) ====================
def run_stage_l3_v52_macro(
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
    v51_bundle_p = args.v51_warmstart_bundle or p_cfg["v51_autonomous_bundle"]

    student = build_v52_cascade_from_v52_energy_and_v51_bundle_warmstart(
        healed_pes_ckpt_path=args.l1_healed_pes_ckpt,
        v51_bundle_path=v51_bundle_p,
        flow_rank_cfg=flow_rank_cfg,
        use_kernel=use_kern,
        device=device,
    )
    ema_cascade = build_v52_cascade_from_v52_energy_and_v51_bundle_warmstart(
        healed_pes_ckpt_path=args.l1_healed_pes_ckpt,
        v51_bundle_path=v51_bundle_p,
        flow_rank_cfg=flow_rank_cfg,
        use_kernel=use_kern,
        device=device,
    )
    ema_cascade.eval()
    ema_cascade.requires_grad_(False)

    student.pes_model.eval()
    student.pes_model.requires_grad_(False)
    student.micro_model.eval()
    student.micro_model.requires_grad_(False)
    student.micro_bridge.requires_grad_(False)
    student.macro_model.train()
    student.macro_model.requires_grad_(True)
    if hasattr(student.macro_model, "atom_energies") and isinstance(student.macro_model.atom_energies, torch.Tensor):
        student.macro_model.atom_energies.requires_grad_(False)

    # Frozen V3.6 Macro reference for velocity KD & Gate baseline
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

    l3_opt_cfg = dict(cfg.get("l3_macro_optim") or {})
    l3_loss_cfg = dict(cfg.get("l3_macro_losses") or {})
    total_steps = int(args.max_steps or l3_opt_cfg.get("max_steps", 10000))
    warmup_steps = min(int(l3_opt_cfg.get("warmup_steps", 200)), max(1, total_steps // 10))
    cooldown_start = min(int(l3_opt_cfg.get("cooldown_start_step", int(0.65 * total_steps))), max(1, int(0.65 * total_steps)))
    min_lr_ratio = float(l3_opt_cfg.get("min_lr_ratio", 0.05))
    ema_decay = float(l3_opt_cfg.get("ema_decay", 0.9965))
    use_bf16 = bool(l3_opt_cfg.get("bf16", True) and device.type == "cuda" and torch.cuda.is_available())
    swa_every = max(1, int(l3_opt_cfg.get("swa_every", 100)))

    # Full V33SymBreakMacroAuxCriterion (REPA + Basin + Disp + Thermo 1st/2nd + Force-Zero, pre-warmed from V3.6!)
    enable_aux = bool(l3_loss_cfg.get("enable_aux_criterion", True))
    aux_criterion: Optional[V33SymBreakMacroAuxCriterion] = None
    aux_p: List[nn.Parameter] = []
    if enable_aux:
        aux_criterion = V33SymBreakMacroAuxCriterion(
            ckpt_path=p_cfg["prophet_checkpoint"],
            use_kernel=use_kern,
            student_irreps=str(student.pes_model.arch_metadata["hidden_irreps"]),
            scalar_dim=int(student.pes_model.scalar_dim),
            contrastive_layer=int(l3_loss_cfg.get("contrastive_layer", 3)),
            repa_early_pair=tuple(l3_loss_cfg.get("repa_early_pair", [2, 4])),
            repa_late_pair=tuple(l3_loss_cfg.get("repa_late_pair", [4, 8])),
            thermo_subbatch_fraction=float(l3_loss_cfg.get("thermo_subbatch_fraction", 0.50)),
            thermo_2step_prob=float(l3_loss_cfg.get("thermo_2step_prob", 0.70)),
            unroll_2step_thermo_prob=float(l3_loss_cfg.get("unroll_2step_thermo_prob", 0.25)),
            w_repa=float(l3_loss_cfg.get("w_repa", 0.15)),
            w_basin=float(l3_loss_cfg.get("w_basin", 0.04)),
            w_disp=float(l3_loss_cfg.get("w_disp", 0.02)),
            w_thermo_1st=float(l3_loss_cfg.get("w_thermo_1st", 0.22)),
            w_thermo_2nd=float(l3_loss_cfg.get("w_thermo_2nd", 0.03)),
            w_force_zero_1st=float(l3_loss_cfg.get("w_force_zero_1st", 0.25)),
            focal_beta_f=float(l3_loss_cfg.get("focal_beta_f", 3.0)),
            unmask_dft_2nd_order=False,
            deadzone_f=float(l3_loss_cfg.get("deadzone_f", 0.008)),
            deadzone_s_gpa=float(l3_loss_cfg.get("deadzone_s_gpa", 0.10)),
            deadzone_f_dft=float(l3_loss_cfg.get("deadzone_f_dft", 0.015)),
            deadzone_s_dft_gpa=float(l3_loss_cfg.get("deadzone_s_dft_gpa", 0.25)),
            max_force_clip_eV_A=float(l3_loss_cfg.get("max_force_clip_eV_A", 4.0)),
            max_stress_clip_gpa=float(l3_loss_cfg.get("max_stress_clip_gpa", 18.0)),
            stage1_steps=0,
            stage2_steps=cooldown_start,
            stage3_steps=max(1, total_steps - cooldown_start),
            warmup_steps=warmup_steps,
            enable_repa=True,
            enable_basin=True,
            enable_disp=True,
            enable_thermo_1st=True,
            enable_thermo_2nd=True,
            max_2nd_order_fraction=float(l3_loss_cfg.get("max_2nd_order_fraction", 0.25)),
            use_ddp_gather=(world_size > 1),
        ).to(device)
        if isinstance(mac_pay, dict) and isinstance(mac_pay.get("aux_criterion_state_dict"), Mapping):
            clean_aux_w = {
                k: v for k, v in mac_pay["aux_criterion_state_dict"].items()
                if ".tp." not in k and not k.startswith("_teacher_box.")
            }
            aux_criterion.load_state_dict(clean_aux_w, strict=False)
        relocate_oeq_buffers_to_device(aux_criterion, device)
        aux_p = [p for p in aux_criterion.parameters() if p.requires_grad and p.numel() > 0]
    del mac_pay

    lora_params, head_params = [], []
    for k, p in student.macro_model.named_parameters():
        if ".tp." in k or p.numel() == 0 or not p.requires_grad:
            continue
        if ".parametrizations." in k:
            lora_params.append(p)
        else:
            head_params.append(p)
    opt_groups = [
        {"params": lora_params, "lr": float(l3_opt_cfg.get("lr_lora", 1.0e-4)), "weight_decay": 0.0},
        {"params": head_params, "lr": float(l3_opt_cfg.get("lr_heads", 3.5e-5)), "weight_decay": 0.0},
    ]
    if aux_p:
        opt_groups.append({"params": aux_p, "lr": float(l3_opt_cfg.get("lr_aux", 3.5e-5)), "weight_decay": 0.0})
    all_trainable = lora_params + head_params + aux_p
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95), eps=1e-8)
    scheduler = p69._make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    cfg_l3 = copy.deepcopy(cfg)
    if "l3_macro_data" in cfg and isinstance(cfg["l3_macro_data"], Mapping):
        cfg_l3["data"] = copy.deepcopy(dict(cfg["l3_macro_data"]))

    seed = 5203 + rank * 1009
    excl_ids_l3 = _collect_val_exclude_ids(Path(p_cfg["calib_dir"])) | _load_phonondb103_exclude_ids(
        str(p_cfg.get("phonondb103_exclude_json", ""))
    )
    train_loader, train_sampler, val_loader, _ = _build_v52_zero_leakage_dataloaders(
        cfg=cfg_l3, exclude_ids=excl_ids_l3, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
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

    w_kd_start = float(l3_loss_cfg.get("w_vel_kd_start", 3.0))
    w_kd_end = float(l3_loss_cfg.get("w_vel_kd_end", 0.5))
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
                if ".tp." not in k
                and ".parametrizations." not in k
                and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask", "atom_energies"))
                and v.numel() > 0
                and torch.is_floating_point(v)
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
            f"  >> [L3-v5.2 Init @ Step 0] V5.2_K2_RMSD={step0_k2_rmsd:.5f} A vs V3.6_Ref={v36_ref_k2_rmsd:.5f} A "
            f"| Params={student.param_summary['total_unique_cascade_params']:,} | Aux={enable_aux} | bf16={use_bf16}",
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

            # Disjoint Pass 1: Flow + V3.6 Velocity KD + REPA/Basin/Disp
            with amp_ctx:
                m_out = student.macro_model(
                    species=bp["species"],
                    frac_coords=bp["frac_t"],
                    cell=bp["cell_t"],
                    batch=bp["batch"],
                    lam=bp["lam"],
                    return_hidden=(aux_criterion is not None),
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
                raise RuntimeError(f"[L3-v5.2] Non-finite loss_p1={loss_p1.item()} at step {global_step}")
            (loss_p1 * inv_accum).backward()
            l_fl_v += float(f_res["loss"].detach().item()) * inv_accum
            l_kd_v += float(l_kd.detach().item()) * inv_accum
            l_rep_v += float(l_rep.detach().item()) * inv_accum
            del m_out, f_res, l_kd, l_rep, loss_p1

            # Disjoint Pass 2: Macro Thermo 1st+2nd + Force-Zero
            if aux_criterion is not None:
                with amp_ctx:
                    l_th, _ = aux_criterion.forward_thermo_subbatch(
                        student=student.macro_model, batch_dict=bp, step=global_step
                    )
                if not torch.isfinite(l_th):
                    raise RuntimeError(f"[L3-v5.2] Non-finite loss_thermo={l_th.item()} at step {global_step}")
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
                f"[V5.2 L3-Macro Step {global_step:5d}/{total_steps}] "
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
                f"  >> [L3-v5.2 Val @ Step {global_step}] K2_RMSD={cur_k2:.5f} A (best={best_k2_rmsd:.5f}, V3.6_Ref={v36_ref_k2_rmsd:.5f})",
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
                rebind_v51_flow_shared_ptrs(
                    ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers
                )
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
        rebind_v51_flow_shared_ptrs(
            ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers
        )
        sha_after = ema_cascade.assert_energy_trunk_0ulp_intact()
        l3_ckpt = out_dir / "l3_healed_macro_cascade.pt"
        p69._atomic_save_pt(
            l3_ckpt,
            {
                "stage": "L3_v52_healed_macro_on_frozen_10l_energy",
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
        max_g3 = float(l3_opt_cfg.get("gate_max_k2_rmsd_A", 0.0575))
        passed_g3 = float(win_k2) < max_g3
        passed_nonreg_g3 = float(win_k2) <= 0.0590
        g3_doc = {
            "layer_stage": "L3_v52_Macro_Flow_LoRA_Heal",
            "passed_gate_g3_v52": bool(passed_g3),
            "passed_non_regression_g3_vs_v51": bool(passed_nonreg_g3),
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
        print(f"[L3-v5.2 Gate G3-v52 Summary] {json.dumps(g3_doc)}", flush=True)
    p69._barrier(cpu_pg)


# ==================== STAGE L4-v5.2: RIEMANNIAN MICRO + VAULT EXPORT (10,000 STEPS) ====================
def run_stage_l4_v52_micro(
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
    v51_bundle_p = args.v51_warmstart_bundle or p_cfg["v51_autonomous_bundle"]

    l3_ck = torch.load(args.l3_macro_ckpt, map_location="cpu", weights_only=False)
    flow_rank_cfg = V51FlowDualLoRARankConfig.from_dict(l3_ck.get("flow_rank_config"))
    l1_ckpt_path = args.l1_healed_pes_ckpt or l3_ck["l1_healed_pes_ckpt"]

    def _build_cas() -> V51AutonomousEnergyFirstCascade:
        cas = build_v52_cascade_from_v52_energy_and_v51_bundle_warmstart(
            healed_pes_ckpt_path=l1_ckpt_path,
            v51_bundle_path=v51_bundle_p,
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
        {"params": mic_lora_p, "lr": float(o_cfg.get("lr_lora", 5.0e-5)), "weight_decay": 0.0},
        {"params": mic_head_p, "lr": float(o_cfg.get("lr_heads", 3.5e-5)), "weight_decay": 0.0},
    ]
    if aux_p:
        opt_groups.append({"params": aux_p, "lr": float(o_cfg.get("lr_aux", 2.5e-5)), "weight_decay": 0.0})
    all_trainable = mic_lora_p + mic_head_p + aux_p
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8)
    scheduler = p69._make_lr_scheduler(optimizer, total_steps, warmup_steps, cooldown_start, min_factor=min_lr_ratio)

    seed = 5204 + rank * 1009
    excl_ids_l4 = _collect_val_exclude_ids(Path(p_cfg["calib_dir"])) | _load_phonondb103_exclude_ids(
        str(p_cfg.get("phonondb103_exclude_json", ""))
    )
    train_loader, train_sampler, val_loader, _ = _build_v52_zero_leakage_dataloaders(
        cfg=cfg, exclude_ids=excl_ids_l4, rank=rank, world_size=world_size, device=device, seed=seed, no_val=args.no_val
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
            v0 = p69.evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=False
            )
            best_sel = float(v0["val_sel_v51_dual"])
            if not args.no_save:
                with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": 0, **v0}) + "\n")
                _save_micro_ck(out_dir / "best.pt", 0)
            print(
                f"  >> [L4-v5.2 Init @ Step 0] RMSD={v0['val_rmsd_dft_mean_A']:.5f} A | "
                f"E_Rel={v0['val_e_mae_vs_teacher_relaxed_meV']:.3f} meV | Sel={best_sel:.5f} | "
                f"TotalParams={student.param_summary['total_unique_cascade_params']:,}",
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
        fl_v, rep_v, fs_v, fcos_v, th_v, rmsd_v = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        for _ in range(grad_accum):
            bg = t21.move_batch_to_device(next(b_it), device)
            with torch.no_grad(), parametrize.cached():
                micro_b = flow_loss_fn.prepare_micro_batch(bg, macro_model=macro_proxy, macro_steps=student.macro_steps)

            with amp_ctx:
                f_res = flow_loss_fn(
                    micro_student=micro_proxy,
                    micro_batch=micro_b,
                    stage=2,
                    return_hidden_step1=need_hidden_s1,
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
                raise RuntimeError(f"[L4-v5.2] Non-finite loss_pass1={loss_pass1.item()} at step {global_step}")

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
                raise RuntimeError(f"[L4-v5.2] Non-finite loss_thermo={l_th.item()} at step {global_step}")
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

        p69._update_ema(ema_cascade.micro_model, student.micro_model, decay=ema_decay)

        if is_root and global_step > cooldown_start and (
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
                f"[V5.2 L4-Micro Step {global_step:5d}/{total_steps}] "
                f"fl={fl_v:.3f} rep={rep_v:.3f} fs={fs_v:.3f}(cos={fcos_v:.3f}) th={th_v:.3f} | "
                f"rmsd={rmsd_v:.4f}A | lr={cur_lr:.2e} | grad={gnorm:.3f} | {dt_ms:.1f}ms | VRAM={vram_gb:.2f}GB",
                flush=True,
            )

        if is_root and (not args.no_save) and (global_step % 250 == 0 or global_step == total_steps):
            _save_micro_ck(out_dir / "latest.pt", global_step)

        if is_root and val_loader is not None and pes_clean_ref is not None and val_sidecar is not None and (
            global_step % val_every == 0 or global_step == total_steps
        ):
            vm = p69.evaluate_v51_cascade_val2000(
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
                f"  >> [L4-v5.2 Val @ Step {global_step}] RMSD={vm['val_rmsd_dft_mean_A']:.5f} A | "
                f"Ov={vm['val_overshoot_rate_rmsd_k1_to_k2']:.4f} | E_Rel={vm['val_e_mae_vs_teacher_relaxed_meV']:.3f} meV | "
                f"E_Side={vm['val_e_mae_vs_teacher_meV']:.3f} meV | Sel={cur_sel:.5f} (best={best_sel:.5f})",
                flush=True,
            )
        p69._barrier(cpu_pg)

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
                    cascade_tpl=ema_cascade,
                    sd_a=ck0["ema_micro_sd"],
                    sd_b=ckb["ema_micro_sd"],
                    alpha_b=0.75,
                )
                cands.append(("operator_svd_soup_step0_best_a75", soup_sd, int(ckb["step"])))

        scored_cands: List[Dict[str, Any]] = []
        sd_by_name: Dict[str, Dict[str, torch.Tensor]] = {}
        for nm, m_sd, st_i in cands:
            ema_cascade.micro_model.load_state_dict(m_sd, strict=False)
            rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
            res = p69.evaluate_v51_cascade_val2000(
                ema_cascade, pes_clean_ref, val_loader, val_sidecar, val_pairs_path, device, include_moyo=True
            )
            scored_cands.append({"name": nm, "step": st_i, **res})
            sd_by_name[nm] = m_sd

        scored_cands.sort(key=lambda r: float(r["val_sel_v51_dual"]), reverse=True)
        winner = scored_cands[0]
        ema_cascade.micro_model.load_state_dict(sd_by_name[winner["name"]], strict=False)
        rebind_v51_flow_shared_ptrs(ema_cascade.pes_model, ema_cascade.macro_model, ema_cascade.micro_model, flow_rank_cfg.tap_layers)
        sha_fin = ema_cascade.assert_energy_trunk_0ulp_intact()

        bundle = ema_cascade.export_self_contained_autonomous_bundle_cpu({"stage": "L4_v52", "winner": winner})
        bundle_path = out_dir / "l4_v52_autonomous_champion.pt"
        p69._atomic_save_pt(bundle_path, bundle)

        del opt_groups, aux_p, all_trainable, optimizer, scheduler, aux_criterion, pes_clean_ref
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
            ver_m = V51AutonomousEnergyFirstCascade.from_autonomous_bundle(bundle_path, device="cpu")
            att = fw.build_attestation([ver_m], ver_m.base_trunk_tensors.values(), [bundle_path])
            del ver_m

        passed_g4 = (
            float(winner["val_rmsd_dft_mean_A"]) < float(o_cfg.get("gate_max_rmsd_A", 0.0548))
            and float(winner["val_e_mae_vs_teacher_relaxed_meV"]) < float(o_cfg.get("gate_max_e_rel_meV", 1.60))
            and float(winner["val_moyo_sym_1e2"]) >= float(o_cfg.get("gate_min_moyo_1e2", 0.1550))
        )
        passed_nonreg_g4 = (
            float(winner["val_rmsd_dft_mean_A"]) <= 0.0561
            and float(winner["val_e_mae_vs_teacher_relaxed_meV"]) <= 1.90
            and float(winner["val_moyo_sym_1e2"]) >= 0.1480
        )
        promote_vault = bool(passed_g4 or passed_nonreg_g4)
        vault_dir = Path(args.vault_dir)
        vault_dir.mkdir(parents=True, exist_ok=True)
        final_vault_bundle = vault_dir / "autonomous_champion.pt"
        if promote_vault:
            shutil.copy2(bundle_path, final_vault_bundle)

        g4_doc = {
            "layer_stage": "L4_v52_Riemannian_Micro_And_Vault_Export",
            "passed_gate_g4_v52": bool(passed_g4),
            "passed_non_regression_g4_vs_v51": bool(passed_nonreg_g4),
            "promoted_to_vault": bool(promote_vault),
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
        print(f"[L4-v5.2 Gate G4-v52 Summary] {json.dumps(g4_doc)}", flush=True)
    p69._barrier(cpu_pg)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["l1_v52_anharmonic_pes", "l3_v52_macro_heal", "l4_v52_micro_riemannian"],
        required=True,
    )
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--l1-warmstart-ckpt", type=str, default="")
    ap.add_argument("--l1-healed-pes-ckpt", type=str, default="")
    ap.add_argument("--l3-macro-ckpt", type=str, default="")
    ap.add_argument("--v51-warmstart-bundle", type=str, default="")
    ap.add_argument("--vault-dir", type=str, default=str(ROOT / "checkpoints" / "v52_anharmonic_vault"))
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

    seed = 5200 + rank * 1009
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if args.stage == "l1_v52_anharmonic_pes":
        run_stage_l1_v52_anharmonic(args, cfg, rank, world_size, device, cpu_pg)
    elif args.stage == "l3_v52_macro_heal":
        run_stage_l3_v52_macro(args, cfg, rank, world_size, device, cpu_pg)
    else:
        run_stage_l4_v52_micro(args, cfg, rank, world_size, device, cpu_pg)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
