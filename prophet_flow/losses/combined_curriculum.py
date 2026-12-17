"""Three-Stage Curriculum Orchestrator for Prophet-Flow Auxiliary & Physics Losses.

Unifies the 4 orthogonal auxiliary/physics modules around the main flow/shortcut loss:
  1. EquivariantREPALoss  (layers[2] -> T[4](G_t), layers[4] -> T[8](G_1_tilde*(G_t)))
  2. BasinSupConLoss      (layers[3] projected z_G with intrinsic s_phys temperature)
  3. DispersiveFlowLoss   (layers[3] unprojected h_G & u_node with basin/Wyckoff masks)
  4. ThermoPhysicsLoss    (Stage 2/3 1st-order Boltzmann + Stage 3 2nd-order gated polish)
Plus zero-overhead diagnostic monitoring (effective_rank, vf_cosine_violation_rate).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn

from .basin_supcon import BasinSupConLoss
from .dispersive_reg import DispersiveFlowLoss
from .equivariant_repa import DEFAULT_PROPHET_CKPT, EquivariantREPALoss, FrozenTeacherBox
from .invariant_pooling import CrystalInvariantPooler
from .thermo_physics import ThermoPhysicsLoss


@dataclass
class CurriculumWeights:
    repa: float
    basin: float
    disp: float
    thermo_1st: float
    thermo_2nd: float
    stage: int


@torch.no_grad()
def compute_vf_cosine_violation_rate(
    w_cart: torch.Tensor,
    forces_t: Optional[torch.Tensor],
    batch: torch.Tensor,
    num_graphs: int,
    force_rms_threshold: float = 0.03,
) -> float:
    """Zero-overhead validation diagnostic: P(<w_cart, F(x_t)> < 0 | ||F(x_t)||_RMS > th)."""
    if forces_t is None or w_cart.numel() == 0:
        return 0.0
    w = w_cart.detach().to(torch.float32)
    f = forces_t.detach().to(torch.float32)
    counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)

    f_sq = torch.zeros((num_graphs,), dtype=torch.float32, device=w.device)
    f_sq.scatter_add_(0, batch, torch.sum(f * f, dim=-1))
    f_rms = torch.sqrt(f_sq / (3.0 * counts))

    dot_g = torch.zeros((num_graphs,), dtype=torch.float32, device=w.device)
    dot_g.scatter_add_(0, batch, torch.sum(w * f, dim=-1))

    active = f_rms > force_rms_threshold
    if not active.any():
        return 0.0
    violated = (dot_g[active] < 0.0).to(torch.float32).mean()
    return float(violated.item())


class ProphetFlowAuxCriterion(nn.Module):
    """Plug-and-play auxiliary & thermodynamic loss suite with 3-stage curriculum."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        student_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        contrastive_layer: int = 3,
        repa_early_pair: Tuple[int, int] = (2, 4),
        repa_late_pair: Tuple[int, int] = (4, 8),
        stage1_steps: int = 90_000,
        stage2_steps: int = 80_000,
        stage3_steps: int = 30_000,
        warmup_steps: int = 5_000,
        enable_repa: bool = True,
        enable_basin: bool = True,
        enable_disp: bool = True,
        enable_thermo_1st: bool = True,
        enable_thermo_2nd: bool = True,
        max_2nd_order_fraction: float = 0.25,
        use_ddp_gather: bool = True,
    ) -> None:
        super().__init__()
        self.contrastive_layer = int(contrastive_layer)
        self.stage1_steps = max(1, int(stage1_steps))
        self.stage2_steps = max(1, int(stage2_steps))
        self.stage3_steps = max(1, int(stage3_steps))
        self.warmup_steps = max(1, int(warmup_steps))

        self.enable_repa = bool(enable_repa)
        self.enable_basin = bool(enable_basin)
        self.enable_disp = bool(enable_disp)
        self.enable_thermo_1st = bool(enable_thermo_1st)
        self.enable_thermo_2nd = bool(enable_thermo_2nd)

        # Share ONE frozen Prophet teacher instance across REPA and ThermoPhysics!
        self._teacher_box: Optional[FrozenTeacherBox] = None
        if self.enable_repa or self.enable_thermo_1st or self.enable_thermo_2nd:
            self._teacher_box = FrozenTeacherBox(ckpt_path=ckpt_path, use_kernel=use_kernel)

        self.pooler = CrystalInvariantPooler(irreps=student_irreps, scalar_dim=scalar_dim)
        self.basin_loss_fn = BasinSupConLoss(
            in_dim=self.pooler.graph_out_dim, use_ddp_gather=use_ddp_gather
        )
        self.disp_loss_fn = DispersiveFlowLoss(use_ddp_gather=use_ddp_gather)

        self.repa_loss_fn = (
            EquivariantREPALoss(
                teacher_box=self._teacher_box,
                student_irreps=student_irreps,
                early_pair=repa_early_pair,
                late_pair=repa_late_pair,
            )
            if self.enable_repa
            else None
        )
        self.thermo_loss_fn = (
            ThermoPhysicsLoss(
                teacher_box=self._teacher_box,
                max_2nd_order_fraction=max_2nd_order_fraction,
            )
            if (self.enable_thermo_1st or self.enable_thermo_2nd)
            else None
        )

    @staticmethod
    def _cosine_decay(progress: float, start_val: float, end_val: float) -> float:
        p = min(max(progress, 0.0), 1.0)
        return end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * p))

    def get_curriculum_weights(self, step: int, stage_override: Optional[int] = None) -> CurriculumWeights:
        """Implements Master Blueprint Section 4.1 3-Stage Curriculum Schedule."""
        s1_end = self.stage1_steps
        s2_end = s1_end + self.stage2_steps
        s3_end = s2_end + self.stage3_steps

        if stage_override is not None:
            stage = int(stage_override)
            if stage == 1:
                step_eff = min(step, s1_end - 1)
            elif stage == 2:
                step_eff = s1_end + min(step, self.stage2_steps - 1)
            else:
                step_eff = s2_end + min(step, self.stage3_steps - 1)
        else:
            step_eff = max(0, int(step))
            if step_eff < s1_end:
                stage = 1
            elif step_eff < s2_end:
                stage = 2
            else:
                stage = 3

        if stage == 1:
            w_prog = min(1.0, float(step_eff + 1) / float(min(self.warmup_steps, s1_end)))
            if step_eff < self.warmup_steps:
                w_repa = 0.50 * w_prog
            else:
                rem = max(1, s1_end - self.warmup_steps)
                w_repa = self._cosine_decay((step_eff - self.warmup_steps) / rem, 0.50, 0.20)
            w_basin = 0.15 * w_prog
            w_disp = 0.05
            w_t1 = 0.0
            w_t2 = 0.0
        elif stage == 2:
            p2 = (step_eff - s1_end) / float(self.stage2_steps)
            p2 = min(max(p2, 0.0), 1.0)
            w_repa = self._cosine_decay(p2, 0.20, 0.05)
            w_basin = 0.15 + (0.10 - 0.15) * p2
            w_disp = 0.10
            w_t1 = 0.20 * min(1.0, p2 / 0.25)
            w_t2 = 0.0
        else:
            p3 = (step_eff - s2_end) / float(max(1, s3_end - s2_end))
            p3 = min(max(p3, 0.0), 1.0)
            w_repa = 0.02 * (1.0 - p3)
            w_basin = 0.05
            w_disp = 0.05
            w_t1 = 0.20
            w_t2 = 0.15

        return CurriculumWeights(
            repa=w_repa if self.enable_repa else 0.0,
            basin=w_basin if self.enable_basin else 0.0,
            disp=w_disp if self.enable_disp else 0.0,
            thermo_1st=w_t1 if self.enable_thermo_1st else 0.0,
            thermo_2nd=w_t2 if self.enable_thermo_2nd else 0.0,
            stage=stage,
        )

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        """Returns only trainable projection/pooling parameters (excludes frozen teacher)."""
        return (p for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        model_out: Dict[str, Any],
        batch_dict: Dict[str, Any],
        step: int = 0,
        stage_override: Optional[int] = None,
        model_out_1step: Optional[Dict[str, Any]] = None,
        skip_thermo: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes weighted auxiliary + thermodynamic loss and diagnostic metrics dict."""
        weights = self.get_curriculum_weights(step=step, stage_override=stage_override)
        hidden: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = model_out["hidden"]
        species = batch_dict["species"]
        frac_t = batch_dict["frac_t"]
        cell_t = batch_dict["cell_t"]
        batch = batch_dict["batch"]
        num_graphs = int(cell_t.shape[0])

        zero = model_out["w_cart"].sum() * 0.0
        total_aux_loss = zero
        metrics: Dict[str, float] = {
            "curriculum_stage": float(weights.stage),
            "w_repa": weights.repa,
            "w_basin": weights.basin,
            "w_disp": weights.disp,
            "w_thermo_1st": weights.thermo_1st,
            "w_thermo_2nd": weights.thermo_2nd,
        }

        # 1. Shared invariant pooling at contrastive_layer for L_Basin and L_Disp
        if weights.basin > 0.0 or weights.disp > 0.0:
            avail_h = sorted(hidden.keys())
            if avail_h[-1] >= 8 and self.contrastive_layer == 3 and (avail_h[-1] // 2 + 1) in hidden:
                c_idx = avail_h[-1] // 2 + 1
            elif self.contrastive_layer in hidden:
                c_idx = self.contrastive_layer
            else:
                c_idx = avail_h[len(avail_h) // 2]
            s_mid, f_mid = hidden[c_idx]
            h_graph, u_node = self.pooler(
                node_scalars=s_mid,
                node_irreps=f_mid,
                batch=batch,
                cell=cell_t,
                num_graphs=num_graphs,
                return_node_invariants=True,
            )

            if weights.basin > 0.0 and "basin_id" in batch_dict:
                s_phys = batch_dict.get("s_phys")
                if s_phys is None and "e_t" in batch_dict and "e_1" in batch_dict:
                    s_phys = 1.0 - torch.clamp((batch_dict["e_t"] - batch_dict["e_1"]) / 0.25, 0.0, 1.0)
                l_basin, b_stats = self.basin_loss_fn(
                    h_graph=h_graph,
                    basin_id=batch_dict["basin_id"],
                    composition_id=batch_dict.get("composition_id"),
                    s_phys=s_phys,
                    is_saddle_or_ridge=batch_dict.get("is_saddle_or_ridge"),
                    return_stats=True,
                )
                total_aux_loss = total_aux_loss + weights.basin * l_basin
                metrics["loss_basin"] = float(l_basin.detach().item())
                metrics.update(b_stats)
            else:
                metrics["loss_basin"] = 0.0

            if weights.disp > 0.0:
                l_disp, d_stats = self.disp_loss_fn(
                    h_graph=h_graph,
                    u_node=u_node,
                    basin_id=batch_dict.get("basin_id"),
                    species=species,
                    return_stats=True,
                )
                total_aux_loss = total_aux_loss + weights.disp * l_disp
                metrics["loss_disp"] = float(l_disp.detach().item())
                metrics.update(d_stats)
            else:
                metrics["loss_disp"] = 0.0

        # 2. Equivariant REPA alignment
        if weights.repa > 0.0 and self.repa_loss_fn is not None:
            l_repa, r_stats = self.repa_loss_fn(
                hidden_dict=hidden,
                species=species,
                frac_t=frac_t,
                cell_t=cell_t,
                frac_1=batch_dict["frac_1"],
                cell_1=batch_dict["cell_1"],
                batch=batch,
                return_stats=True,
            )
            total_aux_loss = total_aux_loss + weights.repa * l_repa
            metrics["loss_repa"] = float(l_repa.detach().item())
            metrics.update(r_stats)
        else:
            metrics["loss_repa"] = 0.0

        # 3. Unified Thermodynamic Guidance (Stage 2 & 3 on 1-step predictions)
        if (not skip_thermo) and (weights.thermo_1st > 0.0 or weights.thermo_2nd > 0.0) and self.thermo_loss_fn is not None:
            src_out = model_out_1step if model_out_1step is not None else model_out
            lam_1step = (
                torch.ones((num_graphs,), dtype=torch.float32, device=cell_t.device)
                if model_out_1step is not None
                else batch_dict.get("lam")
            )
            l_t1, l_t2, t_stats = self.thermo_loss_fn(
                species=species,
                frac_t=frac_t,
                cell_t=cell_t,
                w_cart=src_out["w_cart"],
                w_strain=src_out["w_strain"],
                batch=batch,
                e_1=batch_dict["e_1"],
                e_t=batch_dict.get("e_t"),
                e_ridge=batch_dict.get("e_ridge"),
                has_ridge=batch_dict.get("has_ridge"),
                e_decoy=batch_dict.get("e_decoy"),
                has_decoy=batch_dict.get("has_decoy"),
                lam=lam_1step,
                is_dft_spliced=batch_dict.get("is_dft_spliced"),
                is_static_inverse=batch_dict.get("is_static_inverse"),
                enable_1st_order=(weights.thermo_1st > 0.0),
                enable_2nd_order=(weights.thermo_2nd > 0.0),
                return_stats=True,
            )
            total_aux_loss = total_aux_loss + weights.thermo_1st * l_t1 + weights.thermo_2nd * l_t2
            metrics.update(t_stats)
        else:
            metrics["thermo_1st_loss"] = 0.0
            metrics["thermo_2nd_loss"] = 0.0

        # 4. Zero-cost validation diagnostic: VF Cosine Violation Rate
        metrics["vf_cosine_violation_rate"] = compute_vf_cosine_violation_rate(
            w_cart=model_out["w_cart"],
            forces_t=batch_dict.get("forces_t"),
            batch=batch,
            num_graphs=num_graphs,
        )
        metrics["loss_aux_total"] = float(total_aux_loss.detach().item())
        return total_aux_loss, metrics

    def forward_thermo_subbatch(
        self,
        student: nn.Module,
        batch_dict: Dict[str, Any],
        step: int,
        stage_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """VRAM-optimal Stage 2/3 Thermodynamic Guidance on eligible (non-static, non-spliced) graphs."""
        weights = self.get_curriculum_weights(step=step, stage_override=stage_override)
        metrics: Dict[str, float] = {"thermo_1st_loss": 0.0, "thermo_2nd_loss": 0.0}
        cell_t = batch_dict["cell_t"]
        device = cell_t.device
        B_full = int(cell_t.shape[0])
        zero = torch.zeros((), dtype=torch.float32, device=device)

        if (weights.thermo_1st <= 0.0 and weights.thermo_2nd <= 0.0) or self.thermo_loss_fn is None:
            return zero, metrics

        is_stat = batch_dict.get("is_static_inverse", None)
        is_spl = batch_dict.get("is_dft_spliced", None)
        elig = torch.ones((B_full,), dtype=torch.bool, device=device)
        if is_stat is not None:
            elig = elig & (~is_stat.to(device=device, dtype=torch.bool))
        if is_spl is not None:
            elig = elig & (~is_spl.to(device=device, dtype=torch.bool))

        elig_idx = torch.where(elig)[0]
        if elig_idx.numel() == 0:
            return zero, metrics

        B_el = int(elig_idx.numel())
        batch = batch_dict["batch"]
        remap = torch.full((B_full,), -1, dtype=torch.long, device=device)
        remap[elig_idx] = torch.arange(B_el, dtype=torch.long, device=device)
        b_new = remap.index_select(0, batch)
        node_mask = b_new >= 0

        sp_el = batch_dict["species"][node_mask]
        ft_el = batch_dict["frac_t"][node_mask]
        ct_el = cell_t.index_select(0, elig_idx)
        b_el = b_new[node_mask]
        lam_1step = torch.ones((B_el,), dtype=torch.float32, device=device)

        out_1step = student(
            species=sp_el,
            frac_coords=ft_el,
            cell=ct_el,
            batch=b_el,
            lam=lam_1step,
            return_hidden=False,
        )

        def _sub_g(key: str) -> Optional[torch.Tensor]:
            v = batch_dict.get(key, None)
            return v.index_select(0, elig_idx) if isinstance(v, torch.Tensor) else None

        l_t1, l_t2, t_stats = self.thermo_loss_fn(
            species=sp_el,
            frac_t=ft_el,
            cell_t=ct_el,
            w_cart=out_1step["w_cart"],
            w_strain=out_1step["w_strain"],
            batch=b_el,
            e_1=_sub_g("e_1"),
            e_t=_sub_g("e_t"),
            e_ridge=_sub_g("e_ridge"),
            has_ridge=_sub_g("has_ridge"),
            e_decoy=_sub_g("e_decoy"),
            has_decoy=_sub_g("has_decoy"),
            lam=lam_1step,
            is_dft_spliced=_sub_g("is_dft_spliced"),
            is_static_inverse=_sub_g("is_static_inverse"),
            enable_1st_order=(weights.thermo_1st > 0.0),
            enable_2nd_order=(weights.thermo_2nd > 0.0),
            return_stats=True,
        )
        scale_1st = float(B_el) / float(max(1, B_full))
        l_t1_scaled = l_t1 * scale_1st
        loss_thermo = weights.thermo_1st * l_t1_scaled + weights.thermo_2nd * l_t2
        t_stats["thermo_1st_loss"] = float(l_t1_scaled.detach().item())
        metrics.update(t_stats)
        return loss_thermo, metrics
