"""Isolated P2-A / V3.4 Joint `K=2` Worldline-Reflow & `K=4` Fine-Secant Loss Module.

Trains ONE `46.59M` `V34UnifiedFlowSecantModel` simultaneously as:
  1. `Pass 0` (`pass_id = 0`, `V3.4a K = 2`: `lam = 0.5 [sec=None] -> 1.0 [sec=s1]`):
     - Deterministic `reflow_fraction = 0.50` of Pass-0 graphs supervised directly against
       online frozen `V3.2 Champion (K=4)` Reflow endpoints `(f_4^{V3.2}, c_4^{V3.2})`
       with `0.0 A` deadzone (pure `K=4 -> K=2` operator compression!);
     - Remaining `50%` of Pass-0 graphs supervised against ground-truth `(frac_1, cell_1)`
       (`exact_f0` + raw DFT) with **`0.0 A` coarse DFT deadzone** (preserving `V2.7 C2`'s
       `0.03576 A` PBE/DFT anchor and blocking `V3.3`'s `+0.58 mA` DFT drift!);
     - Deterministic `25%` straight-through wrapped `f_mid_unwrap` Step-1 -> Step-2 backprop
       (`zero_com_torus_logmap` + detached `c_mid` ruler + `+I` live Pauli/EOS Jacobian)
       + `50/50` Step-1/Step-2 `EquivariantREPA` + `Force/Stress Distill`.
  2. `Pass 1` (`pass_id = 1`, `V3.4b K = 4` Steps 3–4: `lam = 0.5 [sec=None reset!] -> 1.0 [sec=s3]`):
     - Deterministic `75%` on-policy starting from detached current student `Pass-0 (K=2)`
       terminal geometry `student.rollout_steps(..., total_steps=2)` (`0` Macro->Micro mismatch!),
       `13%` exact_f0 Prophet fixed-point idempotency, `12%` near-basin micro-jitter;
     - Supervised via `V30MicroRefinerLoss` + `V30MicroRefinerAuxCriterion` (`0.022 A` fine DFT
       chord/bond tube, `30%` unwrapped `f_mid` unroll, `50/50` Step-1/Step-2 `REPA`,
       `Force/Stress Distill`, and `focal_beta_f = 3.5` Node-Level Supercell-Invariant Zero-CoM
       Focal Force-Work `w_force_zero_1st = 3.60` + Variational Boltzmann `thermo_1st/2nd`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow.losses.v27_hard_slowcook_loss import weighted_dual_slope_coord_loss
from prophet_flow.losses.v30_micro_refiner_loss import (
    V30MicroRefinerAuxCriterion,
    V30MicroRefinerLoss,
    _slice_secant_state,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    mod_unit_interval,
    project_zero_com,
    step_fractional_coords,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    right_log_metric_strain,
)


class PassBoundStudentView(nn.Module):
    """Zero-parameter view binding `V34UnifiedFlowSecantModel` to a fixed `pass_id` (`0` or `1`)."""

    def __init__(self, base_model: nn.Module, pass_id: int) -> None:
        super().__init__()
        # Store in a 1-element list so PyTorch does not register duplicate parameter submodules
        self._base_ref = [base_model]
        self.pass_id = int(pass_id)
        self.enable_secant_memory = bool(getattr(base_model, "enable_secant_memory", True))

    @property
    def training(self) -> bool:  # type: ignore[override]
        base_list = self.__dict__.get("_base_ref", None)
        if base_list:
            return bool(base_list[0].training)
        return bool(self.__dict__.get("_init_training", True))

    @training.setter
    def training(self, mode: bool) -> None:
        self.__dict__["_init_training"] = bool(mode)

    def train(self, mode: bool = True) -> "PassBoundStudentView":
        super().train(mode)
        base_list = self.__dict__.get("_base_ref", None)
        if base_list:
            base_list[0].train(mode)
        return self

    @property
    def base_model(self) -> nn.Module:
        return self._base_ref[0]

    def forward(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam: Any = 1.0,
        return_hidden: bool = False,
        edge_index: Optional[torch.Tensor] = None,
        edge_shifts: Optional[torch.Tensor] = None,
        secant_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        return self._base_ref[0](
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            pass_id=self.pass_id,
            return_hidden=return_hidden,
            edge_index=edge_index,
            edge_shifts=edge_shifts,
            secant_state=secant_state,
        )


def slice_flow_batch_graphs(
    batch_dict: Dict[str, Any],
    graph_idx: torch.Tensor,
) -> Dict[str, Any]:
    """Slices an arbitrary collated crystal batch along sorted `graph_idx: (B_sub,)`."""
    B_full = int(batch_dict["cell_t"].shape[0])
    N_full = int(batch_dict["species"].shape[0])
    B_sub = int(graph_idx.numel())
    device = batch_dict["cell_t"].device

    remap = torch.full((B_full,), -1, dtype=torch.long, device=device)
    remap[graph_idx] = torch.arange(B_sub, dtype=torch.long, device=device)
    b_new = remap.index_select(0, batch_dict["batch"])
    node_mask = b_new >= 0

    out: Dict[str, Any] = {}
    for k, v in batch_dict.items():
        if k == "batch":
            out["batch"] = b_new[node_mask]
        elif k == "num_graphs":
            out["num_graphs"] = B_sub
        elif isinstance(v, torch.Tensor):
            if v.shape[0] == N_full and N_full != B_full:
                out[k] = v[node_mask]
            elif v.shape[0] == B_full and k not in ("species", "atomic_numbers", "frac_t", "frac_1", "frac_0", "frac_target_step", "forces_1", "forces_t"):
                out[k] = v.index_select(0, graph_idx)
            elif k in ("species", "atomic_numbers", "frac_t", "frac_1", "frac_0", "frac_target_step", "forces_1", "forces_t") and v.shape[0] == N_full:
                out[k] = v[node_mask]
            elif v.shape[0] == B_full:
                out[k] = v.index_select(0, graph_idx)
            else:
                out[k] = v
        elif isinstance(v, list) and len(v) == B_full:
            idx_list = graph_idx.detach().cpu().tolist()
            out[k] = [v[i] for i in idx_list]
        else:
            out[k] = v
    return out


class V34Pass0CoarseReflowLoss(V30MicroRefinerLoss):
    """Pass-0 (`K=2`, `pass_id=0`) Coarse + Secant Worldline-Reflow Loss with:
      - `0.0 A` DFT deadzone (locks `RMSD_DFT <= 0.0358 A`!);
      - Straight-through `[0, 1)` wrapped `f_mid_st` on Step-2 unrolled subgraphs so large
        Pass-0 jumps across unit-cell boundaries keep exact PBC neighbor & secant alignment;
      - Deterministic `50%` online frozen `V3.2 Champion (K=4)` Reflow endpoint substitution.
    """

    def __init__(
        self,
        *args: Any,
        reflow_fraction: float = 0.50,
        huber_delta_x: float = 0.022,
        huber_delta_l: float = 0.008,
        gamma_tail_x: float = 2.5,
        lattice_mse_scale: float = 10.0,
        step1_weight: float = 0.65,
        step2_weight: float = 1.25,
        dft_chord_deadzone_x: float = 0.0,
        dft_chord_deadzone_l: float = 0.0,
        prophet_chord_deadzone_x: float = 0.0,
        prophet_chord_deadzone_l: float = 0.0,
        prophet_force_tube_gain: float = 0.0,
        idemp_force_sigma_eV_A: float = 0.012,
        idemp_stress_sigma_gpa: float = 0.12,
        unroll_fmid_prob: float = 0.25,
        idemp_prob_p0: float = 0.08,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            huber_delta_x=huber_delta_x,
            huber_delta_l=huber_delta_l,
            gamma_tail_x=gamma_tail_x,
            lattice_mse_scale=lattice_mse_scale,
            step1_weight=step1_weight,
            step2_weight=step2_weight,
            dft_chord_deadzone_x=dft_chord_deadzone_x,
            dft_chord_deadzone_l=dft_chord_deadzone_l,
            prophet_chord_deadzone_x=prophet_chord_deadzone_x,
            prophet_chord_deadzone_l=prophet_chord_deadzone_l,
            prophet_force_tube_gain=prophet_force_tube_gain,
            idemp_force_sigma_eV_A=idemp_force_sigma_eV_A,
            idemp_stress_sigma_gpa=idemp_stress_sigma_gpa,
            unroll_fmid_prob=unroll_fmid_prob,
            **kwargs,
        )
        self.reflow_fraction = float(reflow_fraction)
        self.idemp_prob_p0 = float(idemp_prob_p0)

    @torch.no_grad()
    def prepare_pass0_batch(
        self,
        raw_subbatch: Dict[str, Any],
        v32_reflow_relaxer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Builds Pass-0 (`K=2`) training batch:
        - Deterministic `idemp_prob_p0` Prophet fixed-point graphs (`G_0 = G_1^*`);
        - Deterministic `reflow_fraction` of remaining non-idemp graphs get `(frac_1, cell_1)` replaced
          by online frozen `V3.2 Champion (K=4)` Reflow endpoints `(f_4^{V3.2}, c_4^{V3.2})`!"""
        out = dict(raw_subbatch)
        frac_t = out["frac_t"].clone()
        cell_t = out["cell_t"].clone()
        frac_1 = out["frac_1"].clone()
        cell_1 = out["cell_1"].clone()
        species = out["species"]
        batch = out["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        dft_sp = out.get("is_dft_spliced", None)
        stat_iv = out.get("is_static_inverse", None)
        is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
        if isinstance(dft_sp, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | dft_sp.to(device=device, dtype=torch.bool)
        if isinstance(stat_iv, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | stat_iv.to(device=device, dtype=torch.bool)

        # 1. Deterministic Prophet-only `exact_f0`-gated fixed-point idempotency on Pass 0
        N = int(species.shape[0])
        has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = (
            V30MicroRefinerLoss._compute_graph_endpoint_fmax_and_stress(
                out, batch=batch, B=B, N=N, device=device
            )
        )
        can_be_idemp = ~is_dft_or_stat
        if has_f1:
            can_be_idemp = can_be_idemp & f1_known_g
            if self.idemp_force_sigma_eV_A > 0.0:
                can_be_idemp = can_be_idemp & (f1_fmax_g <= 2.5 * self.idemp_force_sigma_eV_A)
        if has_s1:
            can_be_idemp = can_be_idemp & s1_known_g
            if self.idemp_stress_sigma_gpa > 0.0:
                can_be_idemp = can_be_idemp & (s1_frob_gpa <= 2.5 * self.idemp_stress_sigma_gpa)

        idemp_cand_idx = torch.where(can_be_idemp)[0]
        k_idemp = min(int(idemp_cand_idx.numel()), int(round(self.idemp_prob_p0 * B))) if self.idemp_prob_p0 > 0.0 else 0
        is_idemp = torch.zeros((B,), dtype=torch.bool, device=device)
        if k_idemp > 0:
            sel_id = torch.randperm(idemp_cand_idx.numel(), device=device)[:k_idemp]
            id_idx, _ = torch.sort(idemp_cand_idx.index_select(0, sel_id))
            is_idemp[id_idx] = True
            atom_id = is_idemp.index_select(0, batch)
            frac_t = torch.where(atom_id.unsqueeze(-1), frac_1, frac_t)
            cell_t = torch.where(is_idemp.view(B, 1, 1), cell_1, cell_t)
            if "e_t" in out and "e_1" in out and isinstance(out["e_t"], torch.Tensor):
                out["e_t"] = torch.where(is_idemp, out["e_1"].to(out["e_t"].dtype), out["e_t"])

        # 2. Deterministic `reflow_fraction` online V3.2 (K=4) Worldline Reflow strictly on Prophet graphs (`0` teacher FIRE!).
        #    100% of raw PBE/DFT anchor graphs (`is_dft_or_stat`, ~42% of batch) retain true DFT `(frac_1, cell_1)` with `0.0 A` deadzone!
        reflow_elig = torch.where((~is_idemp) & (~is_dft_or_stat))[0]
        k_rf = (
            min(int(reflow_elig.numel()), max(1, int(round(self.reflow_fraction * float(B)))))
            if (v32_reflow_relaxer is not None and self.reflow_fraction > 0.0 and reflow_elig.numel() > 0)
            else 0
        )
        is_reflow = torch.zeros((B,), dtype=torch.bool, device=device)
        if k_rf > 0 and v32_reflow_relaxer is not None:
            sel_rf = torch.randperm(reflow_elig.numel(), device=device)[:k_rf]
            rf_idx, _ = torch.sort(reflow_elig.index_select(0, sel_rf))
            is_reflow[rf_idx] = True

            B_rf = int(rf_idx.numel())
            remap_rf = torch.full((B,), -1, dtype=torch.long, device=device)
            remap_rf[rf_idx] = torch.arange(B_rf, dtype=torch.long, device=device)
            b_rf_full = remap_rf.index_select(0, batch)
            m_rf = b_rf_full >= 0

            res_v32 = v32_reflow_relaxer.relax_batch(
                species=species[m_rf],
                frac_coords=frac_t[m_rf],
                cell=cell_t.index_select(0, rf_idx),
                batch=b_rf_full[m_rf],
            )
            frac_1 = frac_1.masked_scatter(m_rf.unsqueeze(-1), res_v32["frac_relaxed"].detach().to(frac_1.dtype))
            cell_1[rf_idx] = res_v32["cell_relaxed"].detach().to(cell_1.dtype)
            # Sanitize stale pre-reflow endpoint forces/stress/energies on reflowed graphs
            if "forces_1" in out and isinstance(out["forces_1"], torch.Tensor):
                f1_clean = out["forces_1"].clone().to(torch.float32)
                f1_clean[m_rf] = float("nan")
                out["forces_1"] = f1_clean
            if "stress_1" in out and isinstance(out["stress_1"], torch.Tensor):
                s1_clean = out["stress_1"].clone().to(torch.float32)
                s1_clean[rf_idx] = float("nan")
                out["stress_1"] = s1_clean
            if "e_1" in out and isinstance(out["e_1"], torch.Tensor):
                e1_clean = out["e_1"].clone().to(torch.float32)
                e1_clean[rf_idx] = float("nan")
                out["e_1"] = e1_clean

        out["frac_t"] = frac_t
        out["cell_t"] = cell_t
        out["frac_1"] = frac_1
        out["cell_1"] = cell_1
        out["frac_target_step"] = frac_1
        out["cell_target_step"] = cell_1
        out["is_idemp_sample"] = is_idemp
        out["is_v32_reflow"] = is_reflow
        out["lam"] = torch.full((B,), 0.5, dtype=torch.float32, device=device)
        return out

    def forward(
        self,
        pass0_student: PassBoundStudentView,
        pass0_batch: Dict[str, Any],
        stage: int = 2,
        return_hidden_step1: bool = True,
    ) -> Dict[str, Any]:
        """Executes 100%-batch Pass-0 `K=2` (`0.5 -> 1.0`) with straight-through `[0, 1)` wrapped `f_mid_st` unroll."""
        species = pass0_batch["species"]
        frac_m0 = pass0_batch["frac_t"]
        cell_m0 = pass0_batch["cell_t"]
        frac_1 = pass0_batch["frac_1"]
        cell_1 = pass0_batch["cell_1"]
        batch = pass0_batch["batch"]
        z_full = pass0_batch.get("atomic_numbers", None)
        is_idemp = pass0_batch.get("is_idemp_sample", None)

        B = int(cell_m0.shape[0])
        N = int(species.shape[0])
        device = frac_m0.device

        lam_half = torch.full((B,), 0.5, dtype=torch.float32, device=device)
        lam_one = torch.ones((B,), dtype=torch.float32, device=device)

        out_s1 = pass0_student(
            species=species,
            frac_coords=frac_m0,
            cell=cell_m0,
            batch=batch,
            lam=lam_half,
            return_hidden=return_hidden_step1,
            secant_state=None,
        )

        f_mid = out_s1["frac_next"].detach()
        c_mid = out_s1["cell_next"].detach()
        sec_s1 = out_s1.get("secant_state", None)

        out_s2 = pass0_student(
            species=species,
            frac_coords=f_mid,
            cell=c_mid,
            batch=batch,
            lam=lam_one,
            return_hidden=bool(return_hidden_step1 and self.enable_step2_repa),
            secant_state=sec_s1,
        )

        is_unroll = torch.zeros((B,), dtype=torch.bool, device=device)
        unroll_idx: Optional[torch.Tensor] = None
        atom_unroll: Optional[torch.Tensor] = None
        out_s2_un: Optional[Dict[str, Any]] = None
        f_mid_unwrap_live = out_s1.get("frac_next_unwrap", out_s1["frac_next"])
        c_mid_live = out_s1["cell_next"]

        if self.unroll_fmid_prob > 0.0 and B > 0:
            non_idemp = (
                (~is_idemp.to(device=device, dtype=torch.bool))
                if is_idemp is not None
                else torch.ones((B,), dtype=torch.bool, device=device)
            )
            non_idemp_idx = torch.where(non_idemp)[0]
            if non_idemp_idx.numel() > 0:
                k_unroll = max(1, min(int(non_idemp_idx.numel()), int(round(self.unroll_fmid_prob * float(non_idemp_idx.numel())))))
                perm_u = torch.randperm(non_idemp_idx.numel(), device=device)[:k_unroll]
                unroll_idx, _ = torch.sort(non_idemp_idx[perm_u])
                is_unroll[unroll_idx] = True

        if unroll_idx is not None and bool(is_unroll.any()):
            B_u = int(unroll_idx.numel())
            remap_u = torch.full((B,), -1, dtype=torch.long, device=device)
            remap_u[unroll_idx] = torch.arange(B_u, dtype=torch.long, device=device)
            b_u_full = remap_u.index_select(0, batch)
            atom_unroll = b_u_full >= 0

            f_u_raw = f_mid_unwrap_live[atom_unroll]
            sec_u = _slice_secant_state(secant_state=sec_s1, graph_idx=unroll_idx, node_mask=atom_unroll)

            out_s2_un = pass0_student(
                species=species[atom_unroll],
                frac_coords=f_u_raw,
                cell=c_mid_live.index_select(0, unroll_idx),
                batch=b_u_full[atom_unroll],
                lam=torch.ones((B_u,), dtype=torch.float32, device=device),
                return_hidden=False,
                secant_state=sec_u,
            )
            f_mid_step2 = torch.where(atom_unroll.unsqueeze(-1), f_mid_unwrap_live, f_mid_unwrap_live.detach())
            c_mid_step2 = torch.where(is_unroll.view(B, 1, 1), c_mid_live, c_mid_live.detach())
        else:
            f_mid_step2 = f_mid
            c_mid_step2 = c_mid

        with torch.amp.autocast("cuda", enabled=False):
            w_cart_1 = out_s1["w_cart"].to(torch.float32)
            w_strain_1 = out_s1["w_strain"].to(torch.float32)
            w_cart_2 = out_s2["w_cart"].to(torch.float32)
            w_strain_2 = out_s2["w_strain"].to(torch.float32)

            with torch.no_grad():
                delta_r_01 = compute_cartesian_chord(
                    frac_m0, frac_1, cell_m0, batch=batch, num_graphs=B
                ).to(torch.float32)
                sigma_01 = right_log_metric_strain(cell_m0, cell_1).to(torch.float32)
                df_01 = zero_com_torus_logmap(
                    frac_m0.to(torch.float32), frac_1.to(torch.float32), batch=batch, num_graphs=B
                )
                frac_mid_star = torch.remainder(frac_m0.to(torch.float32) + 0.5 * df_01, 1.0)
                cell_mid_star = exp_strain_step(cell=cell_m0.to(torch.float32), w_strain=sigma_01, lam=lam_half)
                w_g, w_a = self._compute_hard_tail_weights(
                    atomic_numbers=z_full, sigma_full=sigma_01, batch=batch, num_graphs=B, is_idemp=is_idemp
                )
                delta_r_2 = compute_cartesian_chord(
                    f_mid, frac_1, c_mid, batch=batch, num_graphs=B
                ).to(torch.float32)
                sigma_2 = right_log_metric_strain(c_mid, cell_1).to(torch.float32)

                has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = self._compute_graph_endpoint_fmax_and_stress(
                    pass0_batch, batch=batch, B=B, N=N, device=device
                )
                f1_fmax_atom = f1_fmax_g.index_select(0, batch) if (has_f1 and N > 0) else torch.zeros((N,), dtype=torch.float32, device=device)
                atom_idemp_gate = (
                    torch.where(
                        f1_known_g.index_select(0, batch),
                        torch.exp(-((f1_fmax_atom / max(self.idemp_force_sigma_eV_A, 1e-4)) ** 2)),
                        torch.zeros_like(f1_fmax_atom),
                    )
                    if (self.idemp_force_sigma_eV_A > 0.0 and has_f1 and N > 0)
                    else None
                )
                graph_idemp_gate = (
                    torch.where(
                        s1_known_g,
                        torch.exp(-((s1_frob_gpa / max(self.idemp_stress_sigma_gpa, 1e-4)) ** 2)),
                        torch.zeros_like(s1_frob_gpa),
                    )
                    if (self.idemp_stress_sigma_gpa > 0.0 and has_s1)
                    else None
                )

            # `0.0 A` deadzone on Pass 0 locks `V2.7 C2`'s `0.03576 A` DFT anchor & exact 4->2 Reflow!
            err_x_1 = 0.5 * (w_cart_1 - delta_r_01)
            err_l_1 = 0.5 * (w_strain_1 - sigma_01)
            loss_s1_x = weighted_dual_slope_coord_loss(
                err_x_1, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
            )
            loss_s1_l = self._compute_lattice_loss(err_l_1, B=B, w_g=w_g)
            loss_s1_bond, loss_s1_eos = self._compute_asymmetric_bond_and_eos_loss(
                frac_t=frac_m0.to(torch.float32),
                cell_t=cell_m0.to(torch.float32),
                frac_step=frac_mid_star,
                cell_step=cell_mid_star,
                w_cart_pred=w_cart_1,
                w_strain_pred=w_strain_1,
                err_l=err_l_1,
                lam_safe=lam_half,
                batch=batch,
                atomic_numbers=z_full,
                dz_atom_bond=None,
            )
            loss_step1 = (
                self.lambda_coord * loss_s1_x
                + self.lambda_lattice * loss_s1_l
                + self.asym_bond_weight * loss_s1_bond
                + self.asym_eos_weight * loss_s1_eos
            )

            if atom_unroll is not None and unroll_idx is not None and out_s2_un is not None:
                B_u = int(unroll_idx.numel())
                b_u_sub = remap_u.index_select(0, batch)[atom_unroll]
                wc2_u = out_s2_un["w_cart"].to(torch.float32)
                ws2_u = out_s2_un["w_strain"].to(torch.float32)
                w_cart_2_step2 = w_cart_2.clone().index_put((atom_unroll,), wc2_u)
                w_strain_2_step2 = w_strain_2.clone().index_put((unroll_idx,), ws2_u)

                # Straight-through `zero_com_torus_logmap` wrt `f_mid_unwrap_live[atom_unroll]` + detached `c_mid`!
                f_u_unwrap_f32 = f_mid_unwrap_live[atom_unroll].to(torch.float32)
                df_rem_u = zero_com_torus_logmap(
                    f_u_unwrap_f32,
                    frac_1[atom_unroll].to(torch.float32),
                    batch=b_u_sub,
                    num_graphs=B_u,
                )
                c_mid_u_det = c_mid.index_select(0, unroll_idx).to(torch.float32)
                tgt_disp_2_u = project_zero_com(
                    torch.bmm(df_rem_u.unsqueeze(1), c_mid_u_det.index_select(0, b_u_sub)).squeeze(1),
                    batch=b_u_sub,
                    num_graphs=B_u,
                )
                err_x_2_u = wc2_u - tgt_disp_2_u

                tgt_strain_2_u = right_log_metric_strain(
                    c_mid_live.index_select(0, unroll_idx).to(torch.float32),
                    cell_1.index_select(0, unroll_idx).to(torch.float32),
                ).to(torch.float32)
                err_l_2_u = ws2_u - tgt_strain_2_u

                err_x_2 = (w_cart_2 - delta_r_2).clone().index_put((atom_unroll,), err_x_2_u)
                err_l_2 = (w_strain_2 - sigma_2).clone().index_put((unroll_idx,), err_l_2_u)
            else:
                w_cart_2_step2 = w_cart_2
                w_strain_2_step2 = w_strain_2
                err_x_2 = w_cart_2 - delta_r_2
                err_l_2 = w_strain_2 - sigma_2

            loss_s2_x = weighted_dual_slope_coord_loss(
                err_x_2, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
            )
            loss_s2_l = self._compute_lattice_loss(err_l_2, B=B, w_g=w_g)
            loss_s2_bond, loss_s2_eos = self._compute_asymmetric_bond_and_eos_loss(
                frac_t=f_mid_step2.to(torch.float32),
                cell_t=c_mid_step2.to(torch.float32),
                frac_step=frac_1.to(torch.float32),
                cell_step=cell_1.to(torch.float32),
                w_cart_pred=w_cart_2_step2,
                w_strain_pred=w_strain_2_step2,
                err_l=err_l_2,
                lam_safe=lam_one,
                batch=batch,
                atomic_numbers=z_full,
                dz_atom_bond=None,
            )
            loss_step2 = (
                self.lambda_coord * loss_s2_x
                + self.lambda_lattice * loss_s2_l
                + self.asym_bond_weight * loss_s2_bond
                + self.asym_eos_weight * loss_s2_eos
            )

            loss_idemp = 0.5 * (
                self._compute_idemp_term(
                    w_cart_1, w_strain_1, is_idemp, batch, atom_idemp_gate=atom_idemp_gate, graph_idemp_gate=graph_idemp_gate
                )
                + self._compute_idemp_term(
                    w_cart_2, w_strain_2, is_idemp, batch, atom_idemp_gate=atom_idemp_gate, graph_idemp_gate=graph_idemp_gate
                )
            )

            if "e_t" in pass0_batch and "aux_energy_per_atom" in out_s1:
                dft_sp_p0 = pass0_batch.get("is_dft_spliced", None)
                stat_iv_p0 = pass0_batch.get("is_static_inverse", None)
                is_dft_or_stat_p0 = torch.zeros((B,), dtype=torch.bool, device=device)
                if isinstance(dft_sp_p0, torch.Tensor):
                    is_dft_or_stat_p0 = is_dft_or_stat_p0 | dft_sp_p0.to(device=device, dtype=torch.bool)
                if isinstance(stat_iv_p0, torch.Tensor):
                    is_dft_or_stat_p0 = is_dft_or_stat_p0 | stat_iv_p0.to(device=device, dtype=torch.bool)
                e_pred = out_s1["aux_energy_per_atom"].to(torch.float32)
                e_tgt = pass0_batch["e_t"].to(torch.float32)
                valid_e = torch.isfinite(e_tgt) & (~is_dft_or_stat_p0)
                loss_aux_e = F.smooth_l1_loss(e_pred[valid_e], e_tgt[valid_e], beta=0.05) if valid_e.any() else e_pred.sum() * 0.0
            else:
                loss_aux_e = w_cart_1.sum() * 0.0

            total_loss = (
                self.step1_weight * loss_step1
                + self.step2_weight * loss_step2
                + self.idemp_weight * loss_idemp
                + self.aux_e_weight * loss_aux_e
            )

            with torch.no_grad():
                active = delta_r_01.norm(dim=-1) > 1e-3
                cos_s1 = (
                    F.cosine_similarity(w_cart_1[active], delta_r_01[active], dim=-1).mean()
                    if active.any()
                    else torch.tensor(1.0, dtype=torch.float32, device=device)
                )

        return {
            "loss": total_loss,
            "out_s1": out_s1,
            "out_s2": out_s2,
            "f_mid": f_mid,
            "c_mid": c_mid,
            "loss_step1": loss_step1.detach(),
            "loss_step2": loss_step2.detach(),
            "loss_idemp": loss_idemp.detach(),
            "step1_chord_cos": cos_s1.detach(),
        }


@torch.no_grad()
def prepare_onpolicy_pass1_batch(
    raw_subbatch: Dict[str, Any],
    unified_student: nn.Module,
    pass0_onpolicy_prob: float = 0.75,
    fixed_point_prob: float = 0.13,
    near_disp_range: Tuple[float, float] = (0.005, 0.080),
    near_strain_range: Tuple[float, float] = (0.0015, 0.022),
    idemp_force_sigma_eV_A: float = 0.010,
    idemp_stress_sigma_gpa: float = 0.12,
) -> Dict[str, Any]:
    """Generates Pass-1 (`K=4` Steps 3–4, `pass_id=1`) starting states with deterministic counts across DDP ranks:
      - `pass0_onpolicy_prob` (`75%`): detached current student `Pass-0 (K=2)` output `rollout_steps(..., total_steps=2)`;
      - `fixed_point_prob` (`13%`, Prophet-only `exact_f0`-gated): exact basin fixed-point `G_1^*` (`is_idemp_sample = True`);
      - Remainder (`12%`): near-basin micro-jitter around `G_1^*`."""
    out = dict(raw_subbatch)
    species = out["species"]
    frac_init = out["frac_t"]
    cell_init = out["cell_t"]
    frac_1 = out["frac_1"]
    cell_1 = out["cell_1"]
    batch = out["batch"]
    B = int(cell_1.shape[0])
    N = int(species.shape[0])
    device = frac_1.device

    dft_sp = out.get("is_dft_spliced", None)
    stat_iv = out.get("is_static_inverse", None)
    is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
    if isinstance(dft_sp, torch.Tensor):
        is_dft_or_stat = is_dft_or_stat | dft_sp.to(device=device, dtype=torch.bool)
    if isinstance(stat_iv, torch.Tensor):
        is_dft_or_stat = is_dft_or_stat | stat_iv.to(device=device, dtype=torch.bool)

    # 1. Deterministic Prophet-only `exact_f0`-gated idempotency slice
    has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = (
        V30MicroRefinerLoss._compute_graph_endpoint_fmax_and_stress(
            out, batch=batch, B=B, N=N, device=device
        )
    )
    can_be_idemp = ~is_dft_or_stat
    if has_f1:
        can_be_idemp = can_be_idemp & f1_known_g
        if idemp_force_sigma_eV_A > 0.0:
            can_be_idemp = can_be_idemp & (f1_fmax_g <= 2.5 * float(idemp_force_sigma_eV_A))
    if has_s1:
        can_be_idemp = can_be_idemp & s1_known_g
        if idemp_stress_sigma_gpa > 0.0:
            can_be_idemp = can_be_idemp & (s1_frob_gpa <= 2.5 * float(idemp_stress_sigma_gpa))

    idemp_cand_idx = torch.where(can_be_idemp)[0]
    k_idemp = min(int(idemp_cand_idx.numel()), int(round(fixed_point_prob * B))) if fixed_point_prob > 0.0 else 0
    is_idemp = torch.zeros((B,), dtype=torch.bool, device=device)
    if k_idemp > 0:
        sel_id = torch.randperm(idemp_cand_idx.numel(), device=device)[:k_idemp]
        id_idx, _ = torch.sort(idemp_cand_idx.index_select(0, sel_id))
        is_idemp[id_idx] = True

    rem_idx = torch.where(~is_idemp)[0]
    B_rem = int(rem_idx.numel())
    target_onp = min(B_rem, max(1, int(round((pass0_onpolicy_prob / max(1.0 - fixed_point_prob, 1e-4)) * B_rem)))) if B_rem > 0 else 0
    perm_rem = torch.randperm(B_rem, device=device)
    idx_onp, _ = torch.sort(rem_idx.index_select(0, perm_rem[:target_onp]))
    idx_near, _ = torch.sort(rem_idx.index_select(0, perm_rem[target_onp:]))

    is_onp = torch.zeros((B,), dtype=torch.bool, device=device)
    is_near = torch.zeros((B,), dtype=torch.bool, device=device)
    is_onp[idx_onp] = True
    is_near[idx_near] = True

    frac_m0 = frac_1.clone()
    cell_m0 = cell_1.clone()

    # 2. On-Policy Student Pass-0 (`K=2`: `0.5 [sec=None] -> 1.0 [sec=s1]`)
    if idx_onp.numel() > 0:
        B_o = int(idx_onp.numel())
        remap_o = torch.full((B,), -1, dtype=torch.long, device=device)
        remap_o[idx_onp] = torch.arange(B_o, dtype=torch.long, device=device)
        b_o_full = remap_o.index_select(0, batch)
        m_o = b_o_full >= 0

        was_train = unified_student.training
        unified_student.eval()
        out_p0 = unified_student.rollout_steps(
            species=species[m_o],
            frac_coords=frac_init[m_o],
            cell=cell_init.index_select(0, idx_onp),
            batch=b_o_full[m_o],
            total_steps=2,
        )
        if was_train:
            unified_student.train()

        frac_m0[m_o] = out_p0["frac_next"].detach().to(frac_m0.dtype)
        cell_m0[idx_onp] = out_p0["cell_next"].detach().to(cell_m0.dtype)

    # 3. Near-Basin Micro-Jitter around `G_1^*`
    if idx_near.numel() > 0:
        B_n = int(idx_near.numel())
        remap_n = torch.full((B,), -1, dtype=torch.long, device=device)
        remap_n[idx_near] = torch.arange(B_n, dtype=torch.long, device=device)
        b_n_full = remap_n.index_select(0, batch)
        m_n = b_n_full >= 0
        b_n = b_n_full[m_n]
        N_n = int(b_n.numel())

        raw_s = torch.randn((B_n, 3, 3), dtype=torch.float32, device=device)
        sym_s = 0.5 * (raw_s + raw_s.transpose(-1, -2))
        s_frob = torch.sqrt(torch.sum(sym_s.reshape(B_n, -1) ** 2, dim=-1, keepdim=True) + 1e-12)
        tgt_s = torch.empty((B_n, 1), dtype=torch.float32, device=device).uniform_(
            float(near_strain_range[0]), float(near_strain_range[1])
        )
        sym_s = sym_s * (tgt_s / s_frob).unsqueeze(-1)
        c1_n = cell_1.index_select(0, idx_near).to(torch.float32)
        c0_n = torch.bmm(c1_n, torch.linalg.matrix_exp(sym_s))
        cell_m0[idx_near] = c0_n.to(cell_m0.dtype)

        if N_n > 0:
            u_cart = project_zero_com(torch.randn((N_n, 3), dtype=torch.float32, device=device), batch=b_n, num_graphs=B_n)
            counts_n = torch.bincount(b_n, minlength=B_n).clamp(min=1).to(torch.float32)
            sq_g = torch.zeros((B_n,), dtype=torch.float32, device=device)
            sq_g.index_add_(0, b_n, (u_cart * u_cart).sum(dim=-1))
            rms_g = torch.sqrt((sq_g / counts_n).clamp(min=1e-12))
            tgt_d = torch.empty((B_n,), dtype=torch.float32, device=device).uniform_(
                float(near_disp_range[0]), float(near_disp_range[1])
            )
            scale_d = torch.where(counts_n > 1.5, tgt_d / rms_g, torch.zeros_like(tgt_d))
            u_cart = u_cart * scale_d.index_select(0, b_n).unsqueeze(-1)

            c0_n_inv = torch.linalg.inv(c0_n)
            df_n = torch.bmm(u_cart.unsqueeze(1), c0_n_inv.index_select(0, b_n)).squeeze(1)
            frac_m0[m_n] = torch.remainder(frac_1[m_n].to(torch.float32) + df_n, 1.0).to(frac_m0.dtype)

    out["frac_t"] = frac_m0
    out["cell_t"] = cell_m0
    out["frac_target_step"] = frac_1
    out["cell_target_step"] = cell_1
    out["lam"] = torch.full((B,), 0.5, dtype=torch.float32, device=device)
    out["is_idemp_sample"] = is_idemp
    out["is_macro_onpolicy"] = is_onp
    out["is_micro_near"] = is_near
    if "e_t" in out and isinstance(out["e_t"], torch.Tensor):
        et_clean = out["e_t"].clone().to(torch.float32)
        et_clean[~is_idemp] = float("nan")
        if "e_1" in out and isinstance(out["e_1"], torch.Tensor):
            et_clean = torch.where(is_idemp, out["e_1"].to(torch.float32), et_clean)
        out["e_t"] = et_clean
    return out
