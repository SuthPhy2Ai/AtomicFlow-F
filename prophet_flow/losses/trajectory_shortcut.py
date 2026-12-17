"""Trajectory-Chord & Autonomous Semigroup Shortcut Distillation Loss (L_Flow).

Implements:
  1. Core-safe micro-tube smoothing perturbation for d >= 0.25 with mandatory
     post-perturbation chord recomputation (contractive tube stability, zero Bug #3);
  2. Displacement-balanced Riemannian chord loss L_chord (Smooth-L1 on 1o Cartesian
     chord + Frobenius MSE on 0e+2e right log-metric strain chord);
  3. 10% equilibrium fixed-point idempotence loss L_idemp (w_theta(G_1^*, lam=1) = 0);
  4. Autonomous completion semigroup EMA self-consistency loss L_shortcut
     (lam_{1 oplus 2} = lam_1 + lam_2 - lam_1 * lam_2, rebuilding 7A PBC graph);
  5. Auxiliary per-atom scalar energy anchor 0.02 * L_aux_E.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from ase.data import covalent_radii

from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    project_zero_com,
    step_fractional_coords,
)
from prophet_flow.manifold.log_metric_strain import right_log_metric_strain
from prophet_flow.models.completion_embedder import (
    compose_semigroup_completion,
    compute_autonomous_completion,
)
from prophet_flow.models.mcsd_flow_backbone import build_pbc_radius_graph


def _build_covalent_radii_tensor() -> torch.Tensor:
    rad = torch.tensor(covalent_radii, dtype=torch.float32)
    # Fallback minimal radius 0.3 A for Z=0 or missing entries
    rad = torch.where(rad > 0.05, rad, torch.full_like(rad, 0.5))
    return rad


class TrajectoryChordShortcutLoss(nn.Module):
    """Unified Trajectory-Chord + Semigroup Shortcut + Idempotence + Aux-Energy Criterion."""

    def __init__(
        self,
        lambda_coord: float = 1.0,
        lambda_lattice: float = 6.0,
        huber_delta_x: float = 0.05,
        huber_delta_l: float = 0.02,
        min_disp_weight: float = 1.0 / 16.0,
        sigma_tube: float = 0.015,
        tube_min_d: float = 0.25,
        alpha_core: float = 0.72,
        idemp_prob: float = 0.10,
        idemp_weight: float = 0.5,
        shortcut_weight: float = 0.5,
        shortcut_batch_ratio: float = 0.25,
        rollout_2step_weight: float = 0.5,
        rollout_batch_ratio: float = 0.25,
        aux_e_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.lambda_coord = float(lambda_coord)
        self.lambda_lattice = float(lambda_lattice)
        self.huber_delta_x = float(huber_delta_x)
        self.huber_delta_l = float(huber_delta_l)
        self.min_disp_weight = float(min_disp_weight)
        self.sigma_tube = float(sigma_tube)
        self.tube_min_d = float(tube_min_d)
        self.alpha_core = float(alpha_core)
        self.idemp_prob = float(idemp_prob)
        self.idemp_weight = float(idemp_weight)
        self.shortcut_weight = float(shortcut_weight)
        self.shortcut_batch_ratio = float(shortcut_batch_ratio)
        self.rollout_2step_weight = float(rollout_2step_weight)
        self.rollout_batch_ratio = float(rollout_batch_ratio)
        self.aux_e_weight = float(aux_e_weight)

        self.register_buffer("cov_radii", _build_covalent_radii_tensor(), persistent=False)

    @torch.no_grad()
    def prepare_flow_batch(
        self,
        batch_dict: Dict[str, Any],
        apply_tube_noise: bool = True,
        inject_idemp: bool = True,
    ) -> Dict[str, Any]:
        """Prepare batch_dict BEFORE model forward pass (10% fixed-point + d>=0.25 tube noise).

        Returns a shallow-copied dict with updated frac_t, cell_t, lam, t, d,
        and boolean is_idemp_sample: (B,) so the student forward pass runs ONCE per step
        and all downstream losses see consistent perturbed states.
        """
        out = dict(batch_dict)
        frac_t = out["frac_t"].clone()
        cell_t = out["cell_t"].clone()
        batch = out["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        t = out.get("t", torch.zeros(B, dtype=torch.float32, device=device)).clone().to(torch.float32)
        if "lam" in out:
            lam = out["lam"].clone().to(torch.float32)
            d = out.get("d", lam * (1.0 - t).clamp_min(0.0)).clone().to(torch.float32)
        else:
            d = out.get("d", torch.ones(B, dtype=torch.float32, device=device)).clone().to(torch.float32)
            lam = compute_autonomous_completion(t, d)

        frac_step = out.get("frac_target_step", out["frac_1"]).clone()
        cell_step = out.get("cell_target_step", out["cell_1"]).clone()

        # 1. Inject 10% equilibrium fixed-point samples (G_0 = G_1^*, target chord = 0, lam = 1)
        is_idemp = out.get("is_idemp_sample", None)
        if is_idemp is None:
            if inject_idemp and self.idemp_prob > 0.0 and "frac_1" in out and "cell_1" in out:
                is_idemp = torch.rand(B, device=device) < self.idemp_prob
                if is_idemp.any():
                    atom_mask = is_idemp.index_select(0, batch)
                    frac_t = torch.where(atom_mask.unsqueeze(-1), out["frac_1"], frac_t)
                    frac_step = torch.where(atom_mask.unsqueeze(-1), out["frac_1"], frac_step)
                    cell_t = torch.where(is_idemp.view(B, 1, 1), out["cell_1"], cell_t)
                    cell_step = torch.where(is_idemp.view(B, 1, 1), out["cell_1"], cell_step)
                    lam = torch.where(is_idemp, torch.ones_like(lam), lam)
                    t = torch.where(is_idemp, torch.ones_like(t), t)
                    d = torch.where(is_idemp, torch.zeros_like(d), d)
                    if "e_t" in out and "e_1" in out:
                        out["e_t"] = torch.where(is_idemp, out["e_1"], out["e_t"])
                    if "s_phys" in out:
                        out["s_phys"] = torch.where(is_idemp, torch.ones_like(out["s_phys"]), out["s_phys"])
            else:
                is_idemp = torch.zeros(B, dtype=torch.bool, device=device)

        # 2. Core-safe micro-tube smoothing ONLY for d >= 0.25 and non-idempotent graphs
        if apply_tube_noise and self.sigma_tube > 0.0:
            tube_active = (~is_idemp) & (d >= self.tube_min_d) & ((1.0 - t) > 1e-4)
            if tube_active.any():
                sigma_eff_b = torch.where(
                    tube_active,
                    self.sigma_tube * torch.sqrt((d * (1.0 - t).clamp_min(0.0)).clamp_min(0.0)),
                    torch.zeros_like(d),
                )
                sigma_atom = sigma_eff_b.index_select(0, batch).unsqueeze(-1)  # (N, 1)
                raw_noise = torch.randn_like(frac_t, dtype=torch.float32) * sigma_atom
                delta_r = project_zero_com(raw_noise, batch=batch, num_graphs=B).to(frac_t.dtype)
                cand_frac = step_fractional_coords(
                    frac_coords=frac_t,
                    w_cart=delta_r,
                    cell=cell_t,
                    lam=1.0,
                    batch=batch,
                    num_graphs=B,
                    wrap=True,
                )

                # Verify repulsive core guard d_ij >= alpha_core * (r_i + r_j) within 3.6 A
                if "atomic_numbers" in out:
                    z_nums = out["atomic_numbers"].long().clamp(0, len(self.cov_radii) - 1)
                else:
                    z_nums = torch.ones_like(batch) * 14
                radii = self.cov_radii.to(device)[z_nums]

                e_idx, _, disp = build_pbc_radius_graph(
                    frac_coords=cand_frac, cell=cell_t, batch=batch, cutoff=3.6, num_graphs=B
                )
                if e_idx.shape[1] > 0:
                    d_ij = torch.linalg.norm(disp.to(torch.float32), dim=-1)
                    d_min_req = self.alpha_core * (radii[e_idx[0]] + radii[e_idx[1]])
                    violated_edges = d_ij < d_min_req
                    if violated_edges.any():
                        bad_graphs = torch.zeros(B, dtype=torch.bool, device=device)
                        bad_graphs.index_fill_(0, batch.index_select(0, e_idx[1][violated_edges]), True)
                        keep_cand = tube_active & (~bad_graphs)
                    else:
                        keep_cand = tube_active
                else:
                    keep_cand = tube_active

                atom_keep = keep_cand.index_select(0, batch).unsqueeze(-1)
                frac_t = torch.where(atom_keep, cand_frac, frac_t)

        out["frac_t"] = frac_t
        out["cell_t"] = cell_t
        out["frac_target_step"] = frac_step
        out["cell_target_step"] = cell_step
        out["lam"] = lam
        out["t"] = t
        out["d"] = d
        out["is_idemp_sample"] = is_idemp
        return out

    @staticmethod
    def _subset_batch(
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        graph_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract a contiguous sub-batch of graphs indexed by graph_indices."""
        B_orig = cell.shape[0]
        remap = torch.full((B_orig,), -1, dtype=torch.long, device=batch.device)
        remap[graph_indices] = torch.arange(graph_indices.numel(), device=batch.device)
        new_batch_full = remap.index_select(0, batch)
        node_mask = new_batch_full >= 0
        return (
            species[node_mask],
            frac_coords[node_mask],
            cell.index_select(0, graph_indices),
            new_batch_full[node_mask],
        )

    def _compute_shortcut_loss(
        self,
        model: nn.Module,
        ema_model: nn.Module,
        batch_dict: Dict[str, Any],
    ) -> torch.Tensor:
        """Compute autonomous semigroup consistency loss: Phi_theta(G_t, lam_{1+2}) == Phi_ema(Phi_ema(G_t, lam_1), lam_2)."""
        frac_t = batch_dict["frac_t"]
        cell_t = batch_dict["cell_t"]
        species = batch_dict["species"]
        batch = batch_dict["batch"]
        B = cell_t.shape[0]
        device = frac_t.device

        B_sc = max(1, int(round(B * self.shortcut_batch_ratio)))
        perm = torch.randperm(B, device=device)[:B_sc]
        sp_sub, ft_sub, ct_sub, b_sub = self._subset_batch(species, frac_t, cell_t, batch, perm)

        # Sample semigroup pairs (lam_1, lam_2): 50% full 2->1 compression (0.5, 1.0 -> 1.0), 50% intermediate
        dyadic_choices = torch.tensor(
            [[0.5, 1.0], [0.5, 1.0], [0.25, 0.5], [1.0 / 3.0, 0.5], [0.5, 0.5]],
            dtype=torch.float32,
            device=device,
        )
        choice_idx = torch.randint(0, dyadic_choices.shape[0], (B_sc,), device=device)
        lam_1 = dyadic_choices[choice_idx, 0]
        lam_2 = dyadic_choices[choice_idx, 1]
        lam_12 = compose_semigroup_completion(lam_1, lam_2)  # (B_sc,)

        with torch.no_grad():
            was_training = ema_model.training
            ema_model.eval()
            out_step1 = ema_model(
                species=sp_sub,
                frac_coords=ft_sub,
                cell=ct_sub,
                batch=b_sub,
                lam=lam_1,
                return_hidden=False,
            )
            # Step 2 automatically rebuilds 7.0 A PBC neighbor graph at intermediate geometry!
            out_step2 = ema_model(
                species=sp_sub,
                frac_coords=out_step1["frac_next"],
                cell=out_step1["cell_next"],
                batch=b_sub,
                lam=lam_2,
                return_hidden=False,
            )
            if was_training:
                ema_model.train()

            target_disp_cart = compute_cartesian_chord(
                ft_sub, out_step2["frac_next"], ct_sub, batch=b_sub, num_graphs=B_sc
            ).to(torch.float32)
            target_strain = right_log_metric_strain(ct_sub, out_step2["cell_next"]).to(torch.float32)

        pred_sc = model(
            species=sp_sub,
            frac_coords=ft_sub,
            cell=ct_sub,
            batch=b_sub,
            lam=lam_12,
            return_hidden=False,
        )
        lam_12_atom = lam_12.index_select(0, b_sub).unsqueeze(-1)
        pred_disp_cart = lam_12_atom * pred_sc["w_cart"].to(torch.float32)
        pred_strain = lam_12.view(B_sc, 1, 1) * pred_sc["w_strain"].to(torch.float32)

        loss_sc_x = F.smooth_l1_loss(pred_disp_cart, target_disp_cart, beta=self.huber_delta_x)
        sc_err_l = pred_strain - target_strain
        sc_err_l_frob = torch.linalg.norm(sc_err_l.reshape(B_sc, -1), dim=-1)
        loss_sc_l = F.mse_loss(pred_strain, target_strain) + F.smooth_l1_loss(
            sc_err_l_frob, torch.zeros_like(sc_err_l_frob), beta=self.huber_delta_l
        )
        return self.lambda_coord * loss_sc_x + self.lambda_lattice * loss_sc_l

    def _compute_2step_rollout_loss(
        self,
        model: nn.Module,
        batch_dict: Dict[str, Any],
    ) -> torch.Tensor:
        """2-Step Semigroup Rollout Distillation: x_hat_0.5 = f_theta(x_t, 0.5) -> x_hat_1 = f_theta(x_hat_0.5, 1.0)
        supervised directly against the true ground-truth endpoint (frac_1, cell_1).
        """
        frac_t = batch_dict["frac_t"]
        cell_t = batch_dict["cell_t"]
        frac_1 = batch_dict["frac_1"]
        cell_1 = batch_dict["cell_1"]
        species = batch_dict["species"]
        batch = batch_dict["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        is_idemp = batch_dict.get("is_idemp_sample", None)
        if is_idemp is not None and (~is_idemp).any():
            cand_idx = torch.where(~is_idemp)[0]
        else:
            cand_idx = torch.arange(B, device=device)

        B_ro = max(1, min(cand_idx.numel(), int(round(B * self.rollout_batch_ratio))))
        perm = cand_idx[torch.randperm(cand_idx.numel(), device=device)[:B_ro]]

        remap = torch.full((B,), -1, dtype=torch.long, device=device)
        remap[perm] = torch.arange(B_ro, device=device)
        new_batch_full = remap.index_select(0, batch)
        node_mask = new_batch_full >= 0

        sp_sub = species[node_mask]
        ft_sub = frac_t[node_mask]
        f1_sub = frac_1[node_mask]
        ct_sub = cell_t.index_select(0, perm)
        c1_sub = cell_1.index_select(0, perm)
        b_sub = new_batch_full[node_mask]

        lam_half = torch.full((B_ro,), 0.5, dtype=torch.float32, device=device)
        with torch.no_grad():
            out_half = model(
                species=sp_sub,
                frac_coords=ft_sub,
                cell=ct_sub,
                batch=b_sub,
                lam=lam_half,
                return_hidden=False,
            )
            f_half = out_half["frac_next"].detach()
            c_half = out_half["cell_next"].detach()
            target_disp_2 = compute_cartesian_chord(
                f_half, f1_sub, c_half, batch=b_sub, num_graphs=B_ro
            ).to(torch.float32)
            target_strain_2 = right_log_metric_strain(c_half, c1_sub).to(torch.float32)

        lam_one = torch.ones((B_ro,), dtype=torch.float32, device=device)
        out_final = model(
            species=sp_sub,
            frac_coords=f_half,
            cell=c_half,
            batch=b_sub,
            lam=lam_one,
            return_hidden=False,
        )
        w_cart_2 = out_final["w_cart"].to(torch.float32)
        w_strain_2 = out_final["w_strain"].to(torch.float32)

        loss_ro_x = F.smooth_l1_loss(w_cart_2, target_disp_2, beta=self.huber_delta_x)
        ro_err_l = w_strain_2 - target_strain_2
        ro_err_l_frob = torch.linalg.norm(ro_err_l.reshape(B_ro, -1), dim=-1)
        loss_ro_l = F.mse_loss(w_strain_2, target_strain_2) + F.smooth_l1_loss(
            ro_err_l_frob, torch.zeros_like(ro_err_l_frob), beta=self.huber_delta_l
        )
        return self.lambda_coord * loss_ro_x + self.lambda_lattice * loss_ro_l

    def forward(
        self,
        model_or_out: Any,
        batch_dict: Dict[str, Any],
        ema_model: Optional[nn.Module] = None,
        model: Optional[nn.Module] = None,
        stage: int = 1,
        shortcut_weight: Optional[float] = None,
        prepare_if_needed: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Compute L_Flow = L_chord + w_idemp * L_idemp + w_sc * L_shortcut + 0.02 * L_aux_E.

        Supports BOTH calling patterns:
          1. loss_fn(model_out_dict, prepared_batch_dict, ema_model=ema, model=student, stage=2)
             (single student forward pass shared with contrastive/thermo losses!)
          2. loss_fn(student_model, raw_batch_dict, ema_model=ema, stage=2)
             (standalone call that prepares batch and runs student forward automatically).
        """
        if isinstance(model_or_out, dict):
            model_out = model_or_out
            student_model = model
            work_batch = batch_dict
        else:
            student_model = model_or_out
            work_batch = (
                self.prepare_flow_batch(batch_dict)
                if prepare_if_needed and "is_idemp_sample" not in batch_dict
                else batch_dict
            )
            model_out = student_model(
                species=work_batch["species"],
                frac_coords=work_batch["frac_t"],
                cell=work_batch["cell_t"],
                batch=work_batch["batch"],
                lam=work_batch["lam"],
                return_hidden=False,
            )

        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        lam = work_batch["lam"].to(torch.float32)  # (B,)
        lam_safe = lam.clamp_min(1e-4)
        w_eff = lam.clamp_min(self.min_disp_weight)  # displacement-balanced weight >= 1/16

        frac_step = work_batch.get("frac_target_step", work_batch["frac_1"])
        cell_step = work_batch.get("cell_target_step", work_batch["cell_1"])

        # Recompute exact Riemannian chord targets from (possibly tube-perturbed) (frac_t, cell_t)
        with torch.no_grad():
            delta_r_target = compute_cartesian_chord(
                frac_t, frac_step, cell_t, batch=batch, num_graphs=B
            ).to(torch.float32)
            sigma_target = right_log_metric_strain(cell_t, cell_step).to(torch.float32)

        w_cart_pred = model_out["w_cart"].to(torch.float32)  # (N, 3)
        w_strain_pred = model_out["w_strain"].to(torch.float32)  # (B, 3, 3)

        # Displacement-balanced residual: w_eff * (w_pred - target_chord / lam)
        lam_atom_safe = lam_safe.index_select(0, batch).unsqueeze(-1)
        w_eff_atom = w_eff.index_select(0, batch).unsqueeze(-1)
        err_x = w_eff_atom * (w_cart_pred - delta_r_target / lam_atom_safe)

        w_eff_cell = w_eff.view(B, 1, 1)
        lam_cell_safe = lam_safe.view(B, 1, 1)
        err_l = w_eff_cell * (w_strain_pred - sigma_target / lam_cell_safe)

        loss_chord_x = F.smooth_l1_loss(err_x, torch.zeros_like(err_x), beta=self.huber_delta_x)
        err_l_frob = torch.linalg.norm(err_l.reshape(B, -1), dim=-1)
        loss_chord_l = (err_l * err_l).mean() + F.smooth_l1_loss(
            err_l_frob, torch.zeros_like(err_l_frob), beta=self.huber_delta_l
        )
        loss_chord = self.lambda_coord * loss_chord_x + self.lambda_lattice * loss_chord_l

        # Fixed-point idempotence metric/loss on equilibrium samples
        is_idemp = work_batch.get("is_idemp_sample", None)
        if is_idemp is not None and is_idemp.any():
            atom_idemp = is_idemp.index_select(0, batch)
            loss_idemp_x = (w_cart_pred[atom_idemp] ** 2).mean()
            idemp_strain = w_strain_pred[is_idemp]
            idemp_strain_frob = torch.linalg.norm(idemp_strain.reshape(idemp_strain.shape[0], -1), dim=-1)
            loss_idemp_l = (idemp_strain ** 2).mean() + F.smooth_l1_loss(
                idemp_strain_frob, torch.zeros_like(idemp_strain_frob), beta=self.huber_delta_l
            )
            loss_idemp = self.lambda_coord * loss_idemp_x + self.lambda_lattice * loss_idemp_l
        else:
            loss_idemp = torch.zeros((), dtype=torch.float32, device=device)

        # Auxiliary scalar energy loss (0.02 * L_aux_E; skip static-inverse samples with e_t = NaN)
        if "e_t" in work_batch and "aux_energy_per_atom" in model_out:
            e_pred = model_out["aux_energy_per_atom"].to(torch.float32)
            e_tgt = work_batch["e_t"].to(torch.float32)
            valid_e = torch.isfinite(e_tgt)
            if valid_e.any():
                loss_aux_e = F.smooth_l1_loss(e_pred[valid_e], e_tgt[valid_e], beta=0.05)
            else:
                loss_aux_e = e_pred.sum() * 0.0
        else:
            loss_aux_e = torch.zeros((), dtype=torch.float32, device=device)

        # Semigroup EMA Shortcut loss (active when stage >= 2 or explicitly weighted)
        eff_sc_w = (
            float(shortcut_weight)
            if shortcut_weight is not None
            else (self.shortcut_weight if stage >= 2 else 0.0)
        )
        if eff_sc_w > 0.0 and ema_model is not None and student_model is not None:
            loss_shortcut = self._compute_shortcut_loss(student_model, ema_model, work_batch)
        else:
            loss_shortcut = torch.zeros((), dtype=torch.float32, device=device)

        # 2-Step Semigroup Rollout Distillation loss (active in Stage 2/3)
        eff_ro_w = self.rollout_2step_weight if stage >= 2 else 0.0
        if eff_ro_w > 0.0 and student_model is not None:
            loss_rollout_2step = self._compute_2step_rollout_loss(student_model, work_batch)
        else:
            loss_rollout_2step = torch.zeros((), dtype=torch.float32, device=device)

        total_loss = (
            loss_chord
            + self.idemp_weight * loss_idemp
            + eff_sc_w * loss_shortcut
            + eff_ro_w * loss_rollout_2step
            + self.aux_e_weight * loss_aux_e
        )

        # Useful cosine directional alignment diagnostic
        with torch.no_grad():
            pred_disp = lam_atom_safe * w_cart_pred
            active_atoms = delta_r_target.norm(dim=-1) > 1e-3
            if active_atoms.any():
                cos_x = F.cosine_similarity(
                    pred_disp[active_atoms], delta_r_target[active_atoms], dim=-1
                ).mean()
            else:
                cos_x = torch.tensor(1.0, device=device)

        return {
            "loss": total_loss,
            "loss_flow_total": total_loss,
            "loss_chord": loss_chord,
            "loss_chord_x": loss_chord_x.detach(),
            "loss_chord_l": loss_chord_l.detach(),
            "loss_idemp": loss_idemp,
            "loss_shortcut": loss_shortcut,
            "loss_rollout_2step": loss_rollout_2step,
            "loss_aux_e": loss_aux_e,
            "chord_cosine_sim": cos_x,
        }
