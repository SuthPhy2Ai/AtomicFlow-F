r"""AtomicFlow Autonomous PES & Quotient-Flow Cascade (`V5.0-TriLoRA-ASVD-PES`, `< 62,296,064` Exact `1.0x` Teacher Ceiling).

`100%` Teacher-Free Autonomous Crystal Relaxation + Arbitrary-Frame `(E, F, sigma)` Multi-Task Architecture:
  1. **Three-Way Zero-Copy Shared `6L` Trunk (`40,027,648` floats)**:
     - `Macro-LoRA (K=2)` (`120/120` `data_ptr()` matches) + `MacroPESFeedbackBridge` (zero-init -> `0.0 ULP` Step-0);
     - `V4.0 Riemannian Micro-LoRA (K=2)` (`120/120` `data_ptr()` matches) + `MicroPESFeedbackBridge` (zero-init -> `0.0 ULP` Step-0);
     - `V50StatePurePES` (`114/114` non-`ada` `data_ptr()` matches + pointer-shared Stem/Mix LoRAs, SVD-warm-started
       from `W_Prophet[0,2,4,6,7,8] - W_V27`, `0` `CompletionEmbedder` / `0` `ada_proj` -> exact `d/d(lam) == 0`!).
  2. **`StatePureLayer9ContractionBlock` (`NeckBlock-2`, Exact `Prophet.layers[9]` Steerable Contraction)**:
     - Contracts `256x0e + 96x1o + 64x2e + 32x3o + 32x4e` (`1,824` non-scalar components) with neighbor `Y_l(r_hat)`
       across `480` `(l,p) x Y_l -> 0e` TP paths (`100%` dense `TPConvolution` + SVD rank-`96` `EQFFN`).
  3. **Strict Local-Additivity `MultiScaleInvariantEnergyHead` (`Zero Graph Pooling Inside E_i` + `FP64` Extensive Sum)**:
     - Combines `Prophet` linear readout, $C^\infty$ multipole norms `q_{1o,2e,3o,4e}`, multi-depth scalar tap `[s_L3, s_L4, s_L5, s_L9]`,
       locally force-gated True-DFT PBE+U residual corrector, exact $C^5$ positive screened ZBL short-range core barrier
       (`== 0.0` for `rho >= 0.72`), and frozen `FP64` `atom_energies[89] + delta_mu_89[89]`.
  4. **Dual Force/Stress Modes (`0` Teacher Calls in Both)**:
     - `forward_energy_and_direct` (`0` autograd): WBM `256,963` terminal energy readout + fast direct `(F_dir, sigma_dir)` flow feedback;
     - `forward_conservative` (`autograd.grad` on virtual tangent probe `(u_probe, eps_probe)`): exact curl-free
       `F_cons = -dE/du` & Born-Huang `sigma_cons = (1/V) sym(dE/deps)` for `PhononDB-103` FC2/FC3 Wigner-RTA & training self-consistency.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from ase.data import covalent_radii as _ASE_COVALENT_RADII
from e3nn import o3
from e3nn.io import CartesianTensor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize

from prophet_flow._vendor.prophet.layer_norm import RMSLayerNorm
from prophet_flow._vendor.prophet.model import (
    EQFFN,
    GaussianSmearing,
    ScalarMLP,
    TPConvolution,
    bessel_basis,
    polynomial_cutoff,
    resolve_use_kernel,
    scatter,
)
from prophet_flow.eval.zero_teacher_firewall import (
    EV_PER_A3_TO_GPA,
    V50_EXACT_TEACHER_PARAM_CEILING,
    verify_v50_parameter_cap_and_ptrs,
)
from prophet_flow.manifold.crystal_quotient import (
    mod_unit_interval,
    project_zero_com,
    step_fractional_coords,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step
from prophet_flow.models.mcsd_flow_backbone import (
    DEFAULT_PROPHET_CKPT,
    ProphetFlowModel,
    build_pbc_radius_graph,
)
from prophet_flow.models.v35_blocklora_micro import (
    V35BlockLoRARankConfig,
    _clean_checkpoint_sd,
    balanced_svd_factors,
    extract_e3nn_o3_block_specs,
    select_2d_lora_rank,
)
from prophet_flow.models.v36_duallora_cascade import (
    SharedBlock1DLoRAIso,
    SharedMatrixLoRAIso,
    build_v36_blocklora_macro_model,
    extract_v27_base_trunk_tensors,
    rebind_blocklora_base_dict,
)
from prophet_flow.models.v40_riemannian_micro import (
    V40ForceConditionedTrustRegionXHead,
    V40RiemannianMicroRefinerModel,
    V40StressConditionedTrustRegionStrainHead,
    _cached_orthonormal_elast_bases,
    build_v40_duallora_micro_model,
    step_fractional_coords_warped,
)


@dataclass(frozen=True)
class V50PESLoRARankConfig:
    """Rank allocation for the 6-layer `lambda`-free `PES-BlockLoRA` + `Layer9` `EQFFN` factorization."""

    r_rad_last: int = 12
    r_rad_mid: int = 10
    r_ffn1: int = 8
    r_ffn0: int = 6
    r_o3: int = 6
    r_stem: int = 16
    r_mix_scalars: int = 16
    r_l9_ffn: int = 36
    min_2d_numel: int = 16384

    def to_rank_cfg_v35(self) -> V35BlockLoRARankConfig:
        return V35BlockLoRARankConfig(
            r_rad_last=int(self.r_rad_last),
            r_rad_mid=int(self.r_rad_mid),
            r_ffn1=int(self.r_ffn1),
            r_ffn0=int(self.r_ffn0),
            r_o3=int(self.r_o3),
            r_ada=4,
            min_2d_numel=int(self.min_2d_numel),
        )

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "V50PESLoRARankConfig":
        if not d:
            return cls()
        return cls(
            r_rad_last=int(d.get("r_rad_last", 12)),
            r_rad_mid=int(d.get("r_rad_mid", 10)),
            r_ffn1=int(d.get("r_ffn1", 8)),
            r_ffn0=int(d.get("r_ffn0", 6)),
            r_o3=int(d.get("r_o3", 6)),
            r_stem=int(d.get("r_stem", 16)),
            r_mix_scalars=int(d.get("r_mix_scalars", 16)),
            r_l9_ffn=int(d.get("r_l9_ffn", 36)),
            min_2d_numel=int(d.get("min_2d_numel", 16384)),
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "r_rad_last": int(self.r_rad_last),
            "r_rad_mid": int(self.r_rad_mid),
            "r_ffn1": int(self.r_ffn1),
            "r_ffn0": int(self.r_ffn0),
            "r_o3": int(self.r_o3),
            "r_stem": int(self.r_stem),
            "r_mix_scalars": int(self.r_mix_scalars),
            "r_l9_ffn": int(self.r_l9_ffn),
            "min_2d_numel": int(self.min_2d_numel),
        }


def default_v50_arch_metadata() -> Dict[str, Any]:
    """Self-contained architecture metadata matching `Prophet-06` so inference never touches teacher files."""
    atomic_numbers = list(range(1, 84)) + [89, 90, 91, 92, 93, 94]
    return {
        "model_name": "prophet-06",
        "atomic_numbers": atomic_numbers,
        "hidden_irreps": "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        "lmax": 4,
        "cutoffs": [3.0, 7.0],
        "n_layers": 6,
        "radial_basis_size": 64,
        "radial_mlp_size": 64,
        "radial_mlp_layers": 2,
        "radial_polynomial_p": 6.0,
        "mlp_init_scale": 4.0,
        "index_weights": False,
        "layer_norm": True,
        "shift": -4.3250839528546265,
        "scale": 0.8080419656942678,
        "avg_n_neighbors": 39.200198903821516,
        "atom_energies": [0.0 for _ in atomic_numbers],
        "delta_mu_89": [0.0 for _ in atomic_numbers],
    }


def extract_prophet_arch_metadata_and_sd(
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Training-time helper: reads `Prophet-06` header & weights once on CPU for SVD warm-start."""
    with open(prophet_ckpt_path, "rb") as f:
        cfg = json.loads(f.readline().decode("utf-8"))
        raw_sd = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)
    clean_sd = {k: v.detach().cpu() for k, v in raw_sd.items() if ".tp." not in k}
    anums = [int(z) for z in cfg["atomic_numbers"]]
    aenes = [float(cfg["atom_energies"][str(z)]) for z in anums]
    meta = {
        "model_name": str(cfg.get("model_name", "prophet-06")),
        "atomic_numbers": anums,
        "hidden_irreps": str(cfg["hidden_irreps"]),
        "lmax": int(cfg["lmax"]),
        "cutoffs": [float(c) for c in cfg["cutoffs"]],
        "n_layers": 6,
        "radial_basis_size": int(cfg["radial_basis_size"]),
        "radial_mlp_size": int(cfg["radial_mlp_size"]),
        "radial_mlp_layers": int(cfg["radial_mlp_layers"]),
        "radial_polynomial_p": float(cfg["radial_polynomial_p"]),
        "mlp_init_scale": float(cfg["mlp_init_scale"]),
        "index_weights": bool(cfg["index_weights"]),
        "layer_norm": bool(cfg["layer_norm"]),
        "shift": float(cfg["shift"]),
        "scale": float(cfg["scale"]),
        "avg_n_neighbors": float(cfg["avg_n_neighbors"]),
        "atom_energies": aenes,
        "delta_mu_89": [0.0 for _ in anums],
    }
    return meta, clean_sd


class FactoredLinear2D(nn.Module):
    """Rank-`r` SVD-factored replacement for `nn.Linear(in_features, out_features)` (`x @ B^T @ A^T + b`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = True,
        w_init: Optional[torch.Tensor] = None,
        b_init: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        r = min(int(rank), int(in_features), int(out_features))
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(r)

        self.u_proj = nn.Linear(self.in_features, self.rank, bias=False)
        self.v_proj = nn.Linear(self.rank, self.out_features, bias=bool(bias))

        with torch.no_grad():
            if w_init is not None:
                a0, b0 = balanced_svd_factors(
                    w_init.detach(), rank=self.rank, out_dtype=self.u_proj.weight.dtype, out_device=self.u_proj.weight.device
                )
                self.u_proj.weight.copy_(b0)  # (r, in_features)
                self.v_proj.weight.copy_(a0)  # (out_features, r)
            else:
                nn.init.orthogonal_(self.u_proj.weight, gain=1.0)
                nn.init.orthogonal_(self.v_proj.weight, gain=0.1)
            if bias and self.v_proj.bias is not None:
                if b_init is not None:
                    self.v_proj.bias.copy_(b_init.detach().to(self.v_proj.bias.dtype))
                else:
                    self.v_proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_proj(self.u_proj(x))


class StatePureMCSDBlock(nn.Module):
    """Exact `lambda`-free `ProphetBlock` (`0` `ada_proj` parameters -> exact `d/d(lam) == 0` by topology!)."""

    def __init__(
        self,
        input_irreps: Union[str, o3.Irreps],
        hidden_irreps: Union[str, o3.Irreps],
        output_irreps: Union[str, o3.Irreps],
        sh_irreps: Union[str, o3.Irreps],
        n_species: int,
        radial_basis_size: int,
        radial_mlp_size: int,
        radial_mlp_layers: int,
        mlp_init_scale: float,
        avg_n_neighbors: float,
        index_weights: bool = False,
        layer_norm: bool = True,
        kernel: bool = False,
        cutoffs: Sequence[float] = (3.0, 7.0),
    ) -> None:
        super().__init__()
        self.input_irreps = o3.Irreps(input_irreps)
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.output_irreps = o3.Irreps(output_irreps)
        self.cutoffs = [float(c) for c in cutoffs]
        # Layer 0 has scalar-only `input_irreps` (`lmax == 0`); Layer 9 has full `lmax == 4` `input_irreps`!
        self.is_first_block = self.input_irreps.lmax == 0

        scalar_dim = self.output_irreps.filter(keep=["0e"]).num_irreps
        self.scalar_dim = int(scalar_dim)

        self.tpconv = nn.ModuleList(
            [
                TPConvolution(
                    input_irreps=self.input_irreps,
                    output_irreps=self.output_irreps,
                    sh_irreps=o3.Irreps(sh_irreps),
                    n_species=int(n_species),
                    radial_basis_size=int(radial_basis_size),
                    radial_mlp_size=int(radial_mlp_size),
                    radial_mlp_layers=int(radial_mlp_layers),
                    mlp_init_scale=float(mlp_init_scale),
                    avg_n_neighbors=float(avg_n_neighbors),
                    index_weights=bool(index_weights),
                    layer_norm=bool(layer_norm),
                    kernel=bool(kernel),
                    scalar_dim=self.scalar_dim,
                )
                for _ in self.cutoffs
            ]
        )
        self.norm = nn.ModuleList(
            [
                RMSLayerNorm(
                    irreps=self.output_irreps,
                    centering=False,
                    std_balance_degrees=True,
                )
                for _ in self.cutoffs
            ]
        )
        self.eq_ffn = nn.ModuleList([EQFFN(self.output_irreps) for _ in self.cutoffs])
        self.mix_irreps = o3.Linear(self.output_irreps * len(self.cutoffs), self.output_irreps)
        self.mix_scalars = nn.Linear(self.scalar_dim * len(self.cutoffs), self.scalar_dim)

    def factorize_eq_ffn_mlps_(
        self,
        rank: int,
        init_layer_sd: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> None:
        """Replaces `eq_ffn.{0,1}.mlp.{0,2}` (`nn.Linear`) with SVD-factored `FactoredLinear2D(rank)`."""
        for i, ffn in enumerate(self.eq_ffn):
            for m_idx in (0, 2):
                old_lin = ffn.mlp[m_idx]
                if not isinstance(old_lin, nn.Linear):
                    continue
                w_key = f"eq_ffn.{i}.mlp.{m_idx}.weight"
                b_key = f"eq_ffn.{i}.mlp.{m_idx}.bias"
                w_src = init_layer_sd[w_key] if (init_layer_sd is not None and w_key in init_layer_sd) else old_lin.weight.data
                b_src = init_layer_sd[b_key] if (init_layer_sd is not None and b_key in init_layer_sd) else (old_lin.bias.data if old_lin.bias is not None else None)
                ffn.mlp[m_idx] = FactoredLinear2D(
                    in_features=old_lin.in_features,
                    out_features=old_lin.out_features,
                    rank=int(rank),
                    bias=(old_lin.bias is not None),
                    w_init=w_src,
                    b_init=b_src,
                ).to(device=old_lin.weight.device, dtype=old_lin.weight.dtype)

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: Optional[torch.Tensor],
        species: torch.Tensor,
        sh: torch.Tensor,
        multi_edge_scalars: List[torch.Tensor],
        senders: torch.Tensor,
        receivers: torch.Tensor,
        medge_masks: List[torch.Tensor],
        medge_envelopes: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        irr_in = node_scalars if (node_irreps is None or self.is_first_block) else node_irreps
        multi_node_irreps: List[torch.Tensor] = []
        for i in range(len(self.cutoffs)):
            edge_mask = medge_masks[i]
            new_irr = self.tpconv[i](
                irr_in,
                species,
                sh[edge_mask],
                multi_edge_scalars[i],
                senders[edge_mask],
                receivers[edge_mask],
                medge_envelopes[i],
            )
            multi_node_irreps.append(self.norm[i](new_irr))

        multi_irreps: List[torch.Tensor] = []
        multi_scalars: List[torch.Tensor] = []
        for i in range(len(self.cutoffs)):
            mscalars = multi_node_irreps[i].narrow(-1, 0, self.scalar_dim)
            ns, ni = self.eq_ffn[i](mscalars, multi_node_irreps[i])
            multi_scalars.append(ns)
            multi_irreps.append(ni)

        delta_irr = self.mix_irreps(torch.cat(multi_irreps, dim=-1))
        if node_irreps is not None and node_irreps.shape == delta_irr.shape:
            out_irreps = node_irreps + delta_irr
        else:
            out_irreps = delta_irr
        out_scalars = node_scalars + self.mix_scalars(torch.cat(multi_scalars, dim=-1))
        return out_scalars, out_irreps


class C5ShortRangeZBLPairBarrier(nn.Module):
    """Parameter-free $C^5$-smooth positive short-range Pauli/ZBL core barrier (`== 0.0` for `rho >= 0.72`).

    Prevents downward neural energy hallucination on pathological steric-clash WBM substitutions while
    leaving equilibrium crystals and `0.01-0.03 A` phonon supercells 100.000% untouched (`0.0` value & derivatives).
    """

    def __init__(
        self,
        rho_onset: float = 0.72,
        coulomb_eVA: float = 14.399645,
        screening_scale: float = 0.88534 * 0.529177,
    ) -> None:
        super().__init__()
        self.rho_onset = float(rho_onset)
        self.coulomb_eVA = float(coulomb_eVA)
        self.screening_scale = float(screening_scale)

    def forward(
        self,
        edge_dist: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        atomic_numbers_node: torch.Tensor,
        atom_cov_radii: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Returns local per-atom repulsive energy `e_zbl_i >= 0` of shape `(N,)` in `float64`."""
        device = edge_dist.device
        out = torch.zeros((num_nodes,), dtype=torch.float64, device=device)
        if num_nodes == 0 or senders.numel() == 0:
            return out

        d64 = edge_dist.to(torch.float64)
        valid = d64 > 1e-9
        if not bool(valid.any()):
            return out

        cov_s = atom_cov_radii.to(torch.float64).index_select(0, senders)
        cov_r = atom_cov_radii.to(torch.float64).index_select(0, receivers)
        cov_sum = (cov_s + cov_r).clamp_min(0.50)
        rho = d64 / cov_sum

        active = valid & (rho < self.rho_onset)
        if not bool(active.any()):
            return out

        s_act = senders[active]
        r_act = receivers[active]
        d_act = d64[active].clamp_min(0.15)
        rho_act = rho[active]

        # Exact C^5 quintic-step turn-on u in (0, 1): s_5(u) = u^6 * (35 - 84 u + 70 u^2 - 20 u^3)
        # Derivatives up to order 5 vanish identically at rho == rho_onset (u == 0)!
        u = ((self.rho_onset - rho_act) / self.rho_onset).clamp(min=0.0, max=1.0)
        u2 = u * u
        u6 = u2 * u2 * u2
        s5_env = u6 * (35.0 - 84.0 * u + 70.0 * u2 - 20.0 * u2 * u)

        z_s = atomic_numbers_node.to(torch.float64).index_select(0, s_act).clamp_min(1.0)
        z_r = atomic_numbers_node.to(torch.float64).index_select(0, r_act).clamp_min(1.0)
        a_screen = self.screening_scale / (z_s.pow(0.23) + z_r.pow(0.23)).clamp_min(0.5)
        x_zbl = d_act / a_screen
        phi_zbl = (
            0.18175 * torch.exp(-3.19980 * x_zbl)
            + 0.50986 * torch.exp(-0.94229 * x_zbl)
            + 0.28022 * torch.exp(-0.40290 * x_zbl)
            + 0.02817 * torch.exp(-0.20162 * x_zbl)
        )
        v_pair = s5_env * ((self.coulomb_eVA * z_s * z_r / d_act) * phi_zbl + 2.0 * u2 * u2)
        out.index_add_(0, r_act, 0.5 * v_pair)
        return out


class MultiScaleInvariantEnergyHead(nn.Module):
    r"""Strictly Local-Additive Dual-Fidelity $C^\infty$ Energy Head (`Zero Graph Pooling Inside E_i` + `FP64` Sum).

    Decomposes per-atom energy into:
      `E_i = (atom_energies[s_i] + delta_mu_89[s_i]) + e_prophet_lin_i + e_multiscale_res_i + g_loc_i * de_dft_i + e_zbl_i`
    Guarantees:
      1. Exact `2x2x2` supercell extensivity (`E_tot(2x2x2) == 8 * E_tot(1x1x1)` to `FP64` precision);
      2. Exact `O(3)` invariance (`det Q = +/-1`) & $C^\infty$ smoothness (`0/0`-free multipole norms at `x=0`);
      3. Zero `bf16` stair-step cancellation (`FP64` reference & crystal summation).
    """

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        n_species: int = 89,
        shift: float = -4.3250839528546265,
        scale: float = 0.8080419656942678,
        atom_energies: Optional[Sequence[float]] = None,
        delta_mu_89: Optional[Sequence[float]] = None,
        mlp_hidden_dim: int = 96,
        dft_hidden_dim: int = 64,
        dft_max_corr_eV: float = 0.12,
        dft_force_gate_sigma: float = 0.80,
        multipole_eps: float = 1.0e-4,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.scalar_dim = int(scalar_dim)
        self.n_species = int(n_species)
        self.dft_max_corr_eV = float(dft_max_corr_eV)
        self.dft_force_gate_sigma = float(dft_force_gate_sigma)
        self.multipole_eps = float(multipole_eps)

        self.register_buffer("shift_buf", torch.tensor(float(shift), dtype=torch.float64), persistent=True)
        self.register_buffer("scale_buf", torch.tensor(float(scale), dtype=torch.float64), persistent=True)

        ae_init = (
            torch.tensor([float(x) for x in atom_energies], dtype=torch.float64)
            if atom_energies is not None
            else torch.zeros((self.n_species,), dtype=torch.float64)
        )
        dmu_init = (
            torch.tensor([float(x) for x in delta_mu_89], dtype=torch.float64)
            if delta_mu_89 is not None
            else torch.zeros((self.n_species,), dtype=torch.float64)
        )
        self.register_buffer("atom_energies", ae_init, persistent=True)
        self.register_buffer("delta_mu_89", dmu_init, persistent=True)

        # Precompute slice metadata for l >= 1 steerable blocks (1o, 2e, 3o, 4e)
        self._steerable_blocks: List[Tuple[int, int, int, int]] = []
        n_multipole_ch = 0
        for sl, (mul, ir) in zip(self.hidden_irreps.slices(), self.hidden_irreps):
            if ir.l >= 1:
                self._steerable_blocks.append((int(sl.start), int(sl.stop), int(mul), int(ir.dim)))
                n_multipole_ch += int(mul)
        self.n_multipole_ch = int(n_multipole_ch)

        # 1. Exact Prophet linear scalar readout on L9 output
        self.readout = o3.Linear(o3.Irreps(f"{self.scalar_dim}x0e"), o3.Irreps("1x0e"))

        # 2. Zero-init Multi-Scale Scalar + Multipole-Norm Residual MLP ([s_L3, s_L4, s_L5, s_L9, q_1o..4e])
        in_feat_dim = 4 * self.scalar_dim + self.n_multipole_ch
        self.multiscale_mlp = nn.Sequential(
            nn.LayerNorm(in_feat_dim),
            nn.Linear(in_feat_dim, int(mlp_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(mlp_hidden_dim), int(mlp_hidden_dim) // 2),
            nn.SiLU(),
            nn.Linear(int(mlp_hidden_dim) // 2, 1),
        )
        with torch.no_grad():
            self.multiscale_mlp[-1].weight.zero_()
            self.multiscale_mlp[-1].bias.zero_()

        # 3. Zero-init Locally-Gated True-DFT PBE+U Residual Corrector
        self.species_dft_emb = nn.Embedding(self.n_species, 16)
        dft_in_dim = 16 + 2 * self.scalar_dim + self.n_multipole_ch
        self.dft_residual_mlp = nn.Sequential(
            nn.LayerNorm(dft_in_dim),
            nn.Linear(dft_in_dim, int(dft_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(dft_hidden_dim), 1),
        )
        with torch.no_grad():
            self.dft_residual_mlp[-1].weight.zero_()
            self.dft_residual_mlp[-1].bias.zero_()

        # 4. Exact C^5 Short-Range ZBL Core Barrier
        self.zbl_barrier = C5ShortRangeZBLPairBarrier()

    def compute_smooth_multipole_norms(self, node_irreps_l8: torch.Tensor) -> torch.Tensor:
        r"""$C^\infty$ `0/0`-free channelwise norms `sqrt(mean_m x_{l,c,m}^2 + eps^2) - eps` (`O(3)`-exact)."""
        eps = self.multipole_eps
        eps_sq = eps * eps
        parts: List[torch.Tensor] = []
        for s_idx, e_idx, mul, dim_ir in self._steerable_blocks:
            blk = node_irreps_l8.narrow(-1, s_idx, e_idx - s_idx).view(-1, mul, dim_ir)
            mean_sq = torch.mean(blk * blk, dim=-1)
            parts.append(torch.sqrt(mean_sq + eps_sq) - eps)
        if not parts:
            return node_irreps_l8.new_zeros((node_irreps_l8.shape[0], 0))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        s_l3: torch.Tensor,
        s_l4: torch.Tensor,
        s_l5: torch.Tensor,
        irr_l5: torch.Tensor,
        s_l9: torch.Tensor,
        raw_local_f_1o: torch.Tensor,
        species: torch.Tensor,
        atomic_numbers_node: torch.Tensor,
        atom_cov_radii: torch.Tensor,
        edge_dist: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        s_l9_readout: Optional[torch.Tensor] = None,
        enable_dft_corrector: bool = True,
        detach_base_for_dft: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(raw_energy_eV [B, fp64], energy_per_atom [B, fp64], node_energy_eV [N, fp64])`."""
        N = int(species.shape[0])
        device = s_l9.device
        if num_graphs == 0 or N == 0:
            z_b = torch.zeros((num_graphs,), dtype=torch.float64, device=device)
            z_n = torch.zeros((N,), dtype=torch.float64, device=device)
            return z_b, z_b.clone(), z_n

        p_dtype = self.readout.weight.dtype
        work_dt = torch.float64 if s_l9.dtype == torch.float64 else torch.float32

        with torch.amp.autocast("cuda", enabled=False):
            q_mult = self.compute_smooth_multipole_norms(irr_l5.to(work_dt))
            s9_w = s_l9.to(work_dt)
            s9_lin = (s_l9_readout if s_l9_readout is not None else s_l9).to(work_dt)
            e_lin = self.readout(s9_lin.to(p_dtype)).squeeze(-1).to(work_dt)
            e_base = e_lin * self.scale_buf.to(work_dt) + self.shift_buf.to(work_dt)

            ms_in = torch.cat(
                [s_l3.to(work_dt), s_l4.to(work_dt), s_l5.to(work_dt), s9_w, q_mult], dim=-1
            )
            e_ms_res = self.multiscale_mlp(ms_in.to(p_dtype)).squeeze(-1).to(work_dt)
            if detach_base_for_dft:
                e_base = e_base.detach()
                e_ms_res = e_ms_res.detach()

            if enable_dft_corrector:
                sp_emb = self.species_dft_emb(species.long()).to(work_dt)
                s5_dft = s_l5.detach().to(work_dt) if detach_base_for_dft else s_l5.to(work_dt)
                s9_dft = s9_w.detach() if detach_base_for_dft else s9_w
                qm_dft = q_mult.detach() if detach_base_for_dft else q_mult
                floc_dft = raw_local_f_1o.detach().to(work_dt) if detach_base_for_dft else raw_local_f_1o.to(work_dt)
                dft_in = torch.cat([sp_emb, s5_dft, s9_dft, qm_dft], dim=-1)
                raw_dft = self.dft_residual_mlp(dft_in.to(p_dtype)).squeeze(-1).to(work_dt)
                de_dft = self.dft_max_corr_eV * torch.tanh(raw_dft / max(self.dft_max_corr_eV, 1e-6))
                # Strictly local per-node 1o norm BEFORE any graph-level zero-CoM -> 100% supercell invariant!
                f_loc_sq = torch.sum(floc_dft ** 2, dim=-1)
                g_loc = torch.exp(-f_loc_sq / (self.dft_force_gate_sigma ** 2))
                e_dft_corr = g_loc * de_dft
            else:
                e_dft_corr = torch.zeros_like(e_base)

            e_zbl_64 = self.zbl_barrier(
                edge_dist=edge_dist,
                senders=senders,
                receivers=receivers,
                atomic_numbers_node=atomic_numbers_node,
                atom_cov_radii=atom_cov_radii,
                num_nodes=N,
            )

            ref_64 = self.atom_energies.index_select(0, species.long()) + self.delta_mu_89.index_select(0, species.long())
            node_e_64 = ref_64 + e_base.to(torch.float64) + e_ms_res.to(torch.float64) + e_dft_corr.to(torch.float64) + e_zbl_64

            raw_e_tot_64 = torch.zeros((num_graphs,), dtype=torch.float64, device=device)
            raw_e_tot_64.index_add_(0, batch.long(), node_e_64)
            counts_64 = torch.bincount(batch.long(), minlength=num_graphs).clamp_min(1).to(torch.float64)
            e_pa_64 = raw_e_tot_64 / counts_64
            return raw_e_tot_64, e_pa_64, node_e_64


class StatePureDirectForceStressHead(nn.Module):
    """`lambda`-free (`cond_dim == 0`) Direct Equivariant Force (`1o`) & Irving-Kirkwood Virial Stress (`Sym(3)`)."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        vec_channels: int = 96,
        strain_channels: int = 64,
        pair_hidden_dim: int = 64,
        pair_cutoff: float = 5.0,
        polynomial_p: float = 6.0,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.scalar_dim = int(scalar_dim)
        self.vec_channels = int(vec_channels)
        self.strain_channels = int(strain_channels)
        self.pair_cutoff = float(pair_cutoff)
        self.polynomial_p = float(polynomial_p)

        self.norm_irr_f = RMSLayerNorm(irreps=self.hidden_irreps, centering=False, std_balance_degrees=True)
        vec_irreps = o3.Irreps(f"{self.vec_channels}x1o")
        self.lin_vec_in = o3.Linear(self.hidden_irreps, vec_irreps)
        self.force_gate_mlp = nn.Sequential(
            nn.LayerNorm(2 * self.scalar_dim),
            nn.Linear(2 * self.scalar_dim, 160),
            nn.SiLU(),
            nn.Linear(160, self.vec_channels),
        )
        self.lin_force_out = o3.Linear(vec_irreps, o3.Irreps("1x1o"))

        # Antisymmetric Newton-3rd-law pair force & Irving-Kirkwood pair virial MLP
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(self.scalar_dim + 2),
            nn.Linear(self.scalar_dim + 2, int(pair_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(pair_hidden_dim), 2),  # [psi_force, psi_virial]
        )
        with torch.no_grad():
            self.lin_force_out.weight.mul_(0.05)
            self.pair_mlp[-1].weight.zero_()
            self.pair_mlp[-1].bias.zero_()

        # Node 0e + 2e symmetric stress contribution (cond_dim == 0!)
        self.norm_irr_s = RMSLayerNorm(irreps=self.hidden_irreps, centering=False, std_balance_degrees=True)
        mid_irreps = o3.Irreps(f"{self.strain_channels}x0e + {self.strain_channels}x2e")
        self.lin_stress_in = o3.Linear(self.hidden_irreps, mid_irreps)
        self.stress_ctx_mlp = nn.Sequential(
            nn.LayerNorm(2 * self.scalar_dim),
            nn.Linear(2 * self.scalar_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 3 * self.strain_channels),
        )
        self.stress_attn_mlp = nn.Sequential(
            nn.Linear(2 * self.scalar_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        ct_sym = CartesianTensor("ij=ji")
        self.lin_stress_out = o3.Linear(mid_irreps, o3.Irreps(str(ct_sym)))
        _, b6, _, _ = _cached_orthonormal_elast_bases()
        self.register_buffer("sym_basis_64", b6.contiguous(), persistent=False)
        with torch.no_grad():
            self.lin_stress_out.weight.mul_(0.008)

    def forward(
        self,
        s_l5: torch.Tensor,
        irr_l5: torch.Tensor,
        s_l9: torch.Tensor,
        displacements: torch.Tensor,
        edge_dist: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        atom_cov_radii: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(pred_forces_dir [N,3], pred_stress_dir [B,3,3] in eV/A^3, raw_local_f_1o [N,3])`."""
        N = int(s_l9.shape[0])
        device = s_l9.device
        work_dt = torch.float64 if displacements.dtype == torch.float64 else torch.float32
        if num_graphs == 0 or N == 0:
            return (
                torch.zeros((N, 3), dtype=work_dt, device=device),
                torch.zeros((num_graphs, 3, 3), dtype=work_dt, device=device),
                torch.zeros((N, 3), dtype=work_dt, device=device),
            )

        p_dtype = self.force_gate_mlp[1].weight.dtype
        with torch.amp.autocast("cuda", enabled=False):
            s_cat = torch.cat([s_l5.to(p_dtype), s_l9.to(p_dtype)], dim=-1)
            vec_feat = self.lin_vec_in(self.norm_irr_f(irr_l5.to(p_dtype))).view(N, self.vec_channels, 3)
            f_gates = self.force_gate_mlp(s_cat).unsqueeze(-1)
            raw_local_f = self.lin_force_out((vec_feat * f_gates).reshape(N, self.vec_channels * 3)).to(work_dt)

            f_pair = torch.zeros((N, 3), dtype=work_dt, device=device)
            vir_pair_64 = torch.zeros((num_graphs, 3, 3), dtype=torch.float64, device=device)
            d_w = edge_dist.to(work_dt)
            m_pair = (d_w > 1e-8) & (d_w < self.pair_cutoff)
            if bool(m_pair.any()):
                s_e = senders[m_pair]
                r_e = receivers[m_pair]
                disp_e = displacements[m_pair].to(work_dt)
                d_e = d_w[m_pair].clamp_min(1e-6)
                r_hat = disp_e / d_e.unsqueeze(-1)
                env_e = polynomial_cutoff(d_e, self.pair_cutoff, p=self.polynomial_p)

                z_deg = torch.ones((N,), dtype=work_dt, device=device)
                z_deg.index_add_(0, r_e, env_e)
                coord_norm = torch.rsqrt(z_deg.index_select(0, s_e) * z_deg.index_select(0, r_e))

                cov_sum = (
                    atom_cov_radii.to(work_dt).index_select(0, s_e)
                    + atom_cov_radii.to(work_dt).index_select(0, r_e)
                ).clamp_min(0.50)
                rho_e = d_e / cov_sum
                sym_s = 0.5 * (s_l9.to(p_dtype).index_select(0, s_e) + s_l9.to(p_dtype).index_select(0, r_e))
                pair_in = torch.cat(
                    [sym_s, (d_e / self.pair_cutoff).to(p_dtype).unsqueeze(-1), rho_e.to(p_dtype).unsqueeze(-1)],
                    dim=-1,
                )
                psi = self.pair_mlp(pair_in).to(work_dt)
                psi_f = psi[:, 0] * env_e * coord_norm
                psi_v = psi[:, 1] * env_e * coord_norm
                f_pair.index_add_(0, r_e, psi_f.unsqueeze(-1) * r_hat)

                # Irving-Kirkwood symmetric pair virial: (1 / 2V) sum_e psi_v * (r_e x r_hat_e)
                dyad_64 = disp_e.to(torch.float64).unsqueeze(-1) * r_hat.to(torch.float64).unsqueeze(-2)
                edge_b = batch.index_select(0, r_e)
                vir_pair_64.index_add_(0, edge_b, (0.5 * psi_v.to(torch.float64)).view(-1, 1, 1) * dyad_64)

            pred_forces = project_zero_com(raw_local_f + f_pair, batch=batch, num_graphs=num_graphs)

            # Node 0e+2e attention-pooled stress (exact 2x2x2 supercell invariance)
            mid = self.lin_stress_in(self.norm_irr_s(irr_l5.to(p_dtype)))
            C = self.strain_channels
            mid_0e = mid[:, :C]
            mid_2e = mid[:, C:].view(N, C, 5)
            ctx = self.stress_ctx_mlp(s_cat)
            g_0e, b_0e, g_2e = ctx[:, :C], ctx[:, C : 2 * C], ctx[:, 2 * C :]
            node_feat = torch.cat(
                [mid_0e * (1.0 + g_0e) + b_0e, (mid_2e * (1.0 + g_2e).unsqueeze(-1)).reshape(N, C * 5)],
                dim=-1,
            )
            logits = self.stress_attn_mlp(s_cat)
            max_l = torch.full((num_graphs, 1), -1e30, dtype=torch.float64, device=device)
            max_l.scatter_reduce_(0, batch.unsqueeze(-1), logits.to(torch.float64), reduce="amax", include_self=True)
            exp_w = torch.exp(logits.to(torch.float64) - max_l.index_select(0, batch))
            denom = torch.zeros((num_graphs, 1), dtype=torch.float64, device=device)
            denom.index_add_(0, batch, exp_w)
            attn_w = exp_w / denom.index_select(0, batch).clamp_min(1e-30)

            pooled_64 = torch.zeros((num_graphs, 6 * C), dtype=torch.float64, device=device)
            pooled_64.index_add_(0, batch, attn_w * node_feat.to(torch.float64))
            coeff_6 = self.lin_stress_out(pooled_64.to(p_dtype)).to(torch.float64)
            s_node_64 = torch.einsum("bc,cij->bij", coeff_6, self.sym_basis_64)

            vol_64 = torch.abs(torch.linalg.det(cell.to(torch.float64))).clamp_min(1e-6).view(num_graphs, 1, 1)
            s_tot_64 = s_node_64 + (vir_pair_64 / vol_64)
            s_tot_64 = 0.5 * (s_tot_64 + s_tot_64.transpose(-1, -2))
            return pred_forces.to(work_dt), s_tot_64.to(work_dt), raw_local_f.to(work_dt)


class V50StatePurePES(nn.Module):
    """Standalone `lambda`-Free `6L + Layer9` State-Pure Potential Energy, Force & Stress Network.

    Shares `114/114` non-`ada` `base_trunk_tensors` via `data_ptr()` + pointer-shared Stem/Mix LoRAs (`0` trunk
    duplication, `0` `CompletionEmbedder` / `ada_proj` parameters -> exact `d/d(lam) === 0`!).
    """

    def __init__(
        self,
        arch_metadata: Mapping[str, Any],
        pes_rank_cfg: V50PESLoRARankConfig = V50PESLoRARankConfig(),
        use_kernel: Optional[bool] = None,
    ) -> None:
        super().__init__()
        meta = dict(default_v50_arch_metadata())
        meta.update(dict(arch_metadata))
        self.arch_metadata = meta
        self.pes_rank_cfg = pes_rank_cfg

        self.use_kernel = resolve_use_kernel(use_kernel)

        self.atomic_numbers = [int(z) for z in meta["atomic_numbers"]]
        self.n_species = len(self.atomic_numbers)
        self.lmax = int(meta["lmax"])
        self.n_layers = int(meta.get("n_layers", 6))
        self.cutoffs = [float(c) for c in meta["cutoffs"]]
        self.max_cutoff = max(self.cutoffs)
        self.radial_basis_size = int(meta["radial_basis_size"])
        self.radial_polynomial_p = float(meta["radial_polynomial_p"])
        self.model_name = str(meta.get("model_name", "prophet-06"))

        self.hidden_irreps = o3.Irreps(str(meta["hidden_irreps"]))
        self.sh_irreps = o3.Irreps.spherical_harmonics(self.lmax)
        self.scalar_dim = self.hidden_irreps.filter(keep=["0e"]).num_irreps
        input_irreps = o3.Irreps(f"{self.scalar_dim}x0e")

        zmap = torch.full((119,), -1, dtype=torch.long)
        sp2z = torch.zeros((self.n_species,), dtype=torch.long)
        for idx, z in enumerate(self.atomic_numbers):
            zmap[z] = idx
            sp2z[idx] = int(z)
        self.register_buffer("z2species", zmap, persistent=True)
        self.register_buffer("species2z", sp2z, persistent=True)

        cov_list = [
            float(_ASE_COVALENT_RADII[z]) if (0 <= z < len(_ASE_COVALENT_RADII) and _ASE_COVALENT_RADII[z] > 0.1) else 1.20
            for z in self.atomic_numbers
        ]
        self.register_buffer("species_cov_radii", torch.tensor(cov_list, dtype=torch.float32), persistent=False)

        # Prophet stem (pointer-shared to Macro stem via SharedMatrixLoRAIso when bound)
        self.node_z_emb_fn1 = nn.Embedding(self.n_species, self.scalar_dim)
        self.node_z_emb_fn2 = nn.Embedding(self.n_species, self.scalar_dim)
        self.rbf_proj1 = nn.ModuleList([nn.Linear(self.radial_basis_size, self.scalar_dim) for _ in self.cutoffs])
        self.rbf_proj2 = nn.ModuleList([nn.Linear(self.radial_basis_size, self.scalar_dim) for _ in self.cutoffs])
        self.mc_proj = ScalarMLP(self.scalar_dim * len(self.cutoffs), self.scalar_dim, self.scalar_dim)
        self.update_mlp = ScalarMLP(self.scalar_dim * 2, self.scalar_dim, self.scalar_dim)
        if self.model_name == "prophet-06":
            self.edge_radial_fn = nn.ModuleList(
                [GaussianSmearing(0.0, c, self.radial_basis_size, 2.0) for c in self.cutoffs]
            )

        # 6 State-Pure blocks (matching layers.0..5 names of base_trunk_tensors, ZERO ada_proj!)
        self.layers = nn.ModuleList(
            [
                StatePureMCSDBlock(
                    input_irreps=input_irreps if i == 0 else self.hidden_irreps,
                    hidden_irreps=self.hidden_irreps,
                    output_irreps=self.hidden_irreps,
                    sh_irreps=self.sh_irreps,
                    n_species=self.n_species,
                    radial_basis_size=self.radial_basis_size,
                    radial_mlp_size=int(meta["radial_mlp_size"]),
                    radial_mlp_layers=int(meta["radial_mlp_layers"]),
                    mlp_init_scale=float(meta["mlp_init_scale"]),
                    avg_n_neighbors=float(meta["avg_n_neighbors"]),
                    index_weights=bool(meta["index_weights"]),
                    layer_norm=bool(meta["layer_norm"]),
                    kernel=self.use_kernel,
                    cutoffs=self.cutoffs,
                )
                for i in range(self.n_layers)
            ]
        )

        # NeckBlock-2: Exact Prophet.layers[9] steerable contraction (hidden_irreps -> 256x0e)
        self.layer9_contraction = StatePureMCSDBlock(
            input_irreps=self.hidden_irreps,
            hidden_irreps=self.hidden_irreps,
            output_irreps=o3.Irreps(f"{self.scalar_dim}x0e"),
            sh_irreps=self.sh_irreps,
            n_species=self.n_species,
            radial_basis_size=self.radial_basis_size,
            radial_mlp_size=int(meta["radial_mlp_size"]),
            radial_mlp_layers=int(meta["radial_mlp_layers"]),
            mlp_init_scale=float(meta["mlp_init_scale"]),
            avg_n_neighbors=float(meta["avg_n_neighbors"]),
            index_weights=bool(meta["index_weights"]),
            layer_norm=bool(meta["layer_norm"]),
            kernel=self.use_kernel,
            cutoffs=self.cutoffs,
        )
        self.layer9_contraction.factorize_eq_ffn_mlps_(rank=int(pes_rank_cfg.r_l9_ffn))

        vec_ch = self.hidden_irreps.count("1o") or 96
        strain_ch = self.hidden_irreps.count("2e") or 64
        self.direct_fs_head = StatePureDirectForceStressHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            vec_channels=vec_ch,
            strain_channels=strain_ch,
            polynomial_p=self.radial_polynomial_p,
        )
        self.energy_head = MultiScaleInvariantEnergyHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            n_species=self.n_species,
            shift=float(meta["shift"]),
            scale=float(meta["scale"]),
            atom_energies=meta.get("atom_energies"),
            delta_mu_89=meta.get("delta_mu_89"),
        )

    def map_atomic_numbers(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        mapped = self.z2species[atomic_numbers.long()]
        if bool((mapped < 0).any()):
            bad = torch.unique(atomic_numbers[mapped < 0]).tolist()
            raise ValueError(f"Unsupported atomic numbers in V50StatePurePES: {bad}")
        return mapped

    @torch.no_grad()
    def set_delta_mu_89(self, delta_mu: Sequence[float]) -> None:
        if len(delta_mu) != self.n_species:
            raise ValueError(f"Expected {self.n_species} delta_mu entries, got {len(delta_mu)}")
        t = torch.tensor([float(x) for x in delta_mu], dtype=torch.float64, device=self.energy_head.delta_mu_89.device)
        self.energy_head.delta_mu_89.copy_(t)
        self.arch_metadata["delta_mu_89"] = [float(x) for x in delta_mu]

    def _build_displacements_with_probes(
        self,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        edge_index: Optional[torch.Tensor] = None,
        edge_shifts: Optional[torch.Tensor] = None,
        u_probe: Optional[torch.Tensor] = None,
        eps_probe: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        work_dt = (
            torch.float64
            if (
                frac_coords.dtype == torch.float64
                or cell.dtype == torch.float64
                or (u_probe is not None and u_probe.dtype == torch.float64)
            )
            else torch.float32
        )
        if edge_index is None or edge_shifts is None:
            with torch.no_grad():
                edge_index, edge_shifts, _ = build_pbc_radius_graph(
                    frac_coords=frac_coords.detach(),
                    cell=cell.detach(),
                    batch=batch,
                    cutoff=self.max_cutoff,
                    num_graphs=num_graphs,
                )
        senders, receivers = edge_index[0], edge_index[1]
        if senders.numel() == 0:
            return edge_index, edge_shifts, torch.zeros((0, 3), dtype=work_dt, device=frac_coords.device)

        df_e = (
            frac_coords.to(work_dt).index_select(0, senders)
            - frac_coords.to(work_dt).index_select(0, receivers)
            + edge_shifts.to(work_dt)
        )
        edge_b = batch.index_select(0, receivers)

        if eps_probe is not None:
            eps_sym = 0.5 * (eps_probe.to(work_dt) + eps_probe.to(work_dt).transpose(-1, -2))
            eye3 = torch.eye(3, dtype=work_dt, device=cell.device).unsqueeze(0)
            cell_def = torch.bmm(cell.to(work_dt), eye3 + eps_sym)
        else:
            cell_def = cell.to(work_dt)
            eps_sym = None

        r_base = torch.bmm(df_e.unsqueeze(-2), cell_def.index_select(0, edge_b)).squeeze(-2)
        if u_probe is not None:
            du_e = u_probe.to(work_dt).index_select(0, senders) - u_probe.to(work_dt).index_select(0, receivers)
            if eps_sym is not None:
                # Exact match to Prophet `positions_strain = positions + positions @ eps_sym` (`thermo_physics.py:179`)!
                def_e = (eye3 + eps_sym).index_select(0, edge_b)
                r_disp = r_base + torch.bmm(du_e.unsqueeze(-2), def_e).squeeze(-2)
            else:
                r_disp = r_base + du_e
        else:
            r_disp = r_base
        return edge_index, edge_shifts, r_disp

    def _run_state_pure_trunk_and_layer9(
        self,
        species: torch.Tensor,
        displacements: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
    ) -> Dict[str, Any]:
        N = int(species.shape[0])
        p_dtype = self.energy_head.readout.weight.dtype
        work_dt = torch.float64 if displacements.dtype == torch.float64 else p_dtype

        disp_w = displacements.to(work_dt)
        # Smooth norm: edge_index from build_pbc_radius_graph never includes zero-distance (i==j, S==0) edges,
        # and adding 1e-24 inside sqrt prevents any 0/0 backward singularity without altering distances > 0.1 A!
        edge_dist_w = torch.sqrt(torch.sum(disp_w * disp_w, dim=-1) + 1e-24)
        edge_dist_p = edge_dist_w.to(p_dtype)
        medge_masks = [edge_dist_w < c for c in self.cutoffs]

        node_z1 = self.node_z_emb_fn1(species)
        node_z2 = self.node_z_emb_fn2(species)

        multi_scalars: List[torch.Tensor] = []
        for i, c in enumerate(self.cutoffs):
            m = medge_masks[i]
            s_m, r_m = senders[m], receivers[m]
            ed = edge_dist_p[m]
            if self.model_name == "prophet-06":
                edge_radial = self.edge_radial_fn[i](ed)
            else:
                edge_radial = bessel_basis(ed, self.radial_basis_size, c)
            edge_radial = self.rbf_proj1[i](edge_radial)
            edge_env = polynomial_cutoff(ed, c, p=self.radial_polynomial_p).unsqueeze(-1)
            msg = node_z1[s_m] * edge_radial * edge_env
            msg_aggr = scatter(msg, r_m, dim=0, dim_size=N).to(node_z1.dtype)
            multi_scalars.append(msg_aggr)

        node_scalars = self.mc_proj(torch.cat(multi_scalars, dim=-1))
        node_scalars = self.update_mlp(torch.cat([node_z2, node_scalars], dim=-1))

        multi_edge_scalars: List[torch.Tensor] = []
        medge_envelopes: List[torch.Tensor] = []
        for i, c in enumerate(self.cutoffs):
            m = medge_masks[i]
            s_m, r_m = senders[m], receivers[m]
            ed = edge_dist_p[m]
            if self.model_name == "prophet-06":
                edge_radial = self.edge_radial_fn[i](ed)
            else:
                edge_radial = bessel_basis(ed, self.radial_basis_size, c)
            edge_radial = self.rbf_proj2[i](edge_radial)
            edge_env = polynomial_cutoff(ed, c, p=self.radial_polynomial_p).unsqueeze(-1)
            es = (node_scalars[s_m] + node_scalars[r_m]) * edge_radial * edge_env
            multi_edge_scalars.append(es)
            medge_envelopes.append(edge_env)

        with torch.amp.autocast("cuda", enabled=False):
            sh = o3.spherical_harmonics(
                self.sh_irreps,
                disp_w.to(torch.float64 if displacements.dtype == torch.float64 else torch.float32),
                normalize=True,
                normalization="component",
            ).to(p_dtype)

        s_taps: Dict[int, torch.Tensor] = {}
        node_irreps: Optional[torch.Tensor] = None
        for l_idx, blk in enumerate(self.layers):
            node_scalars, node_irreps = blk(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                species=species,
                sh=sh,
                multi_edge_scalars=multi_edge_scalars,
                senders=senders,
                receivers=receivers,
                medge_masks=medge_masks,
                medge_envelopes=medge_envelopes,
            )
            s_taps[l_idx] = node_scalars

        assert node_irreps is not None
        irr_l5 = node_irreps
        s_l5 = node_scalars
        s_l3 = s_taps.get(min(3, self.n_layers - 1), s_l5)
        s_l4 = s_taps.get(min(4, self.n_layers - 1), s_l5)

        s_l9_raw, irr_l9 = self.layer9_contraction(
            node_scalars=s_l5,
            node_irreps=irr_l5,
            species=species,
            sh=sh,
            multi_edge_scalars=multi_edge_scalars,
            senders=senders,
            receivers=receivers,
            medge_masks=medge_masks,
            medge_envelopes=medge_envelopes,
        )
        # Fuse both `s_l9_raw` and `irr_l9` ("256x0e") so 100% of `layer9_contraction` (`mix_irreps` + `eq_ffn.o3`)
        # receives live gradients (`0` dead params!) while `readout` keeps exact `Prophet-06` `s_l9_raw` warm-start!
        s_l9_fused = 0.5 * (s_l9_raw + irr_l9)
        return {
            "s_l3": s_l3,
            "s_l4": s_l4,
            "s_l5": s_l5,
            "irr_l5": irr_l5,
            "s_l9_raw": s_l9_raw,
            "s_l9": s_l9_fused,
            "edge_dist": edge_dist_w,
        }

    def forward_energy_and_direct(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_shifts: Optional[torch.Tensor] = None,
        enable_dft_corrector: Optional[bool] = None,
        detach_base_for_dft: bool = False,
        u_probe: Optional[torch.Tensor] = None,
        eps_probe: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Autograd-free capable PES readout (`raw_energy_eV` in FP64 + direct `pred_forces`, `pred_stress`)."""
        if species.is_cuda and torch.cuda.current_device() != species.device.index:
            torch.cuda.set_device(species.device)
        eff_dft_corr = bool(self.arch_metadata.get("use_dft_corrector_at_inference", True)) if enable_dft_corrector is None else bool(enable_dft_corrector)
        B = int(cell.shape[0])
        N = int(species.shape[0])
        edge_index, edge_shifts, displacements = self._build_displacements_with_probes(
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            num_graphs=B,
            edge_index=edge_index,
            edge_shifts=edge_shifts,
            u_probe=u_probe,
            eps_probe=eps_probe,
        )
        senders, receivers = edge_index[0], edge_index[1]
        z_node = self.species2z.index_select(0, species.long()) if N > 0 else species.long()
        atom_cov = self.species_cov_radii.index_select(0, species.long()) if N > 0 else frac_coords.new_zeros((0,))

        feats = self._run_state_pure_trunk_and_layer9(
            species=species,
            displacements=displacements,
            senders=senders,
            receivers=receivers,
        )
        pred_f_dir, pred_s_dir, raw_local_f = self.direct_fs_head(
            s_l5=feats["s_l5"],
            irr_l5=feats["irr_l5"],
            s_l9=feats["s_l9"],
            displacements=displacements,
            edge_dist=feats["edge_dist"],
            senders=senders,
            receivers=receivers,
            atom_cov_radii=atom_cov,
            cell=cell,
            batch=batch,
            num_graphs=B,
        )
        raw_e_tot_64, e_pa_64, node_e_64 = self.energy_head(
            s_l3=feats["s_l3"],
            s_l4=feats["s_l4"],
            s_l5=feats["s_l5"],
            irr_l5=feats["irr_l5"],
            s_l9=feats["s_l9"],
            raw_local_f_1o=raw_local_f,
            species=species,
            atomic_numbers_node=z_node,
            atom_cov_radii=atom_cov,
            edge_dist=feats["edge_dist"],
            senders=senders,
            receivers=receivers,
            batch=batch,
            num_graphs=B,
            s_l9_readout=feats["s_l9_raw"],
            enable_dft_corrector=eff_dft_corr,
            detach_base_for_dft=detach_base_for_dft,
        )
        return {
            "raw_energy_eV": raw_e_tot_64,
            "energy_per_atom": e_pa_64,
            "node_energy_eV": node_e_64,
            "pred_forces_dir": pred_f_dir,
            "pred_stress_dir": pred_s_dir,
            "s_l9": feats["s_l9"],
            "s_l5": feats["s_l5"],
            "irr_l5": feats["irr_l5"],
            "edge_index": edge_index,
            "edge_shifts": edge_shifts,
        }

    def forward_conservative(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_shifts: Optional[torch.Tensor] = None,
        enable_dft_corrector: bool = False,
        create_graph: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Exact conservative `(E, F_cons = -dE/du, sigma_cons = (1/V) sym(dE/deps))` with `0` Teacher calls!

        Defaults `enable_dft_corrector=False` because `dft_residual_mlp` is supervised
        strictly on scalar equilibrium energies (`D1`), whereas smooth `D2/D3/D4`
        forces/stresses/Hessians supervise the base potential (`enable_dft_corrector=False`).
        """
        B = int(cell.shape[0])
        N = int(species.shape[0])
        device = frac_coords.device
        work_dt = torch.float64 if frac_coords.dtype == torch.float64 else torch.float32
        cg = bool(self.training) if create_graph is None else bool(create_graph)

        if B == 0 or N == 0:
            z_b = torch.zeros((B,), dtype=torch.float64, device=device)
            return {
                "raw_energy_eV": z_b,
                "energy_per_atom": z_b.clone(),
                "forces_cons": torch.zeros((N, 3), dtype=work_dt, device=device),
                "stress_cons": torch.zeros((B, 3, 3), dtype=work_dt, device=device),
                "pred_forces_dir": torch.zeros((N, 3), dtype=work_dt, device=device),
                "pred_stress_dir": torch.zeros((B, 3, 3), dtype=work_dt, device=device),
            }

        with torch.inference_mode(False), torch.enable_grad():
            sp_c = species.detach().clone()
            fc_c = frac_coords.detach().clone()
            cl_c = cell.detach().clone()
            bt_c = batch.detach().clone()
            ei_c = edge_index.detach().clone() if edge_index is not None else None
            es_c = edge_shifts.detach().clone() if edge_shifts is not None else None

            u_probe = torch.zeros((N, 3), dtype=work_dt, device=device, requires_grad=True)
            eps_probe = torch.zeros((B, 3, 3), dtype=work_dt, device=device, requires_grad=True)
            out = self.forward_energy_and_direct(
                species=sp_c,
                frac_coords=fc_c,
                cell=cl_c,
                batch=bt_c,
                edge_index=ei_c,
                edge_shifts=es_c,
                enable_dft_corrector=enable_dft_corrector,
                detach_base_for_dft=False,
                u_probe=u_probe,
                eps_probe=eps_probe,
            )
            e_sum = out["raw_energy_eV"].sum()
            if not e_sum.requires_grad:
                grad_u = torch.zeros_like(u_probe)
                grad_eps = torch.zeros_like(eps_probe)
            else:
                grad_u, grad_eps = torch.autograd.grad(
                    outputs=e_sum,
                    inputs=[u_probe, eps_probe],
                    create_graph=cg,
                    retain_graph=cg,
                    allow_unused=True,
                )
                if grad_u is None:
                    grad_u = torch.zeros_like(u_probe)
                if grad_eps is None:
                    grad_eps = torch.zeros_like(eps_probe)
            f_cons = project_zero_com(-grad_u.to(work_dt), batch=bt_c, num_graphs=B)
            vol = torch.abs(torch.linalg.det(cl_c.to(torch.float64))).clamp_min(1e-6).view(B, 1, 1)
            grad_eps_64 = grad_eps.to(torch.float64)
            sigma_cons = (0.5 * (grad_eps_64 + grad_eps_64.transpose(-1, -2)) / vol).to(work_dt)

        out["forces_cons"] = f_cons
        out["stress_cons"] = sigma_cons
        return out


class MacroPESFeedbackBridge(nn.Module):
    """Zero-Initialized `PES -> Macro (K=2)` Physics Preconditioner (`gamma=0` -> `0.0 ULP` Step-0 Parity!)."""

    def __init__(self, scalar_dim: int = 256, hidden_dim: int = 64) -> None:
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(scalar_dim + 2),
            nn.Linear(scalar_dim + 2, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 1),
        )
        with torch.no_grad():
            nn.init.orthogonal_(self.gate_mlp[1].weight, gain=1.0)
            nn.init.uniform_(self.gate_mlp[-1].weight, -0.05, 0.05)
            self.gate_mlp[-1].bias.fill_(0.10)

        self.alpha_bulk = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))
        self.alpha_shear = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))
        # Exact zero Step-0 gates (inner projections are non-zero so dL/d(gamma) != 0 at Step 0!)
        self.gamma_mac_x = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.gamma_mac_eps = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def is_identically_zero(self) -> bool:
        return bool(
            not self.training
            and float(self.gamma_mac_x.detach().abs().item()) == 0.0
            and float(self.gamma_mac_eps.detach().abs().item()) == 0.0
        )

    def forward(
        self,
        w_cart_mac: torch.Tensor,
        w_strain_mac: torch.Tensor,
        s_l9_pes: torch.Tensor,
        f_pes: torch.Tensor,
        sigma_pes_eva3: torch.Tensor,
        lam: Union[float, torch.Tensor],
        batch: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N = int(w_cart_mac.shape[0])
        if num_graphs == 0 or N == 0:
            return w_cart_mac, w_strain_mac

        orig_dt = w_cart_mac.dtype
        work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
        p_dtype = self.gate_mlp[1].weight.dtype

        with torch.amp.autocast("cuda", enabled=False):
            f_w = f_pes.to(work_dt)
            f_norm = torch.sqrt(torch.sum(f_w * f_w, dim=-1, keepdim=True) + 1e-12)
            if isinstance(lam, torch.Tensor):
                lam_b = lam.to(work_dt).view(-1)
            else:
                lam_b = torch.full((num_graphs,), float(lam), dtype=work_dt, device=w_cart_mac.device)
            lam_n = lam_b.index_select(0, batch).unsqueeze(-1)

            g_in = torch.cat([s_l9_pes.to(p_dtype), torch.asinh(f_norm).to(p_dtype), lam_n.to(p_dtype)], dim=-1)
            g_x = F.softplus(self.gate_mlp(g_in)).to(work_dt)
            dw_x = project_zero_com(
                g_x * (f_w / torch.sqrt(f_norm * f_norm + 1.0)),
                batch=batch,
                num_graphs=num_graphs,
            )

            s_gpa = 0.5 * (sigma_pes_eva3.to(work_dt) + sigma_pes_eva3.to(work_dt).transpose(-1, -2)) * EV_PER_A3_TO_GPA
            s_frob = torch.sqrt(torch.sum(s_gpa.reshape(num_graphs, 9) ** 2, dim=-1) + 25.0).view(num_graphs, 1, 1)
            s_tilde = s_gpa / s_frob
            eye3 = torch.eye(3, dtype=work_dt, device=w_cart_mac.device).unsqueeze(0)
            tr_s = torch.diagonal(s_tilde, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / 3.0
            s_dev = s_tilde - tr_s * eye3
            dw_eps = -(
                F.softplus(self.alpha_bulk).to(work_dt) * tr_s * eye3
                + F.softplus(self.alpha_shear).to(work_dt) * s_dev
            )

            gx = self.gamma_mac_x.to(work_dt)
            ge = self.gamma_mac_eps.to(work_dt)
            w_cart_out = (w_cart_mac.to(work_dt) + gx * dw_x).to(orig_dt)
            w_strain_out = (w_strain_mac.to(work_dt) + ge * dw_eps).to(orig_dt)
            return w_cart_out, w_strain_out


class MicroPESFeedbackBridge(nn.Module):
    """Zero-Initialized `PES -> Micro (K=2)` Force/Stress/Scalar Bridge (`beta=0` -> `0.0 ULP` Step-0 Parity!).

    Upgrades `Micro`'s force/stress inputs toward `8L` `lambda`-free `PES` predictions, eliminating the
    `lam: 0.5 -> 1.0` conditioning artifact in Step-2 secants `(y_u, y_eps)` while preserving exact `V4.0` Step 0!
    """

    def __init__(self, scalar_dim: int = 256) -> None:
        super().__init__()
        self.s_proj = nn.Linear(int(scalar_dim), int(scalar_dim), bias=False)
        self.s_norm = nn.LayerNorm(int(scalar_dim))
        with torch.no_grad():
            nn.init.orthogonal_(self.s_proj.weight, gain=1.0)
        self.beta_f = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.beta_s = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.beta_scalar = nn.Parameter(torch.zeros((), dtype=torch.float32))

        ct_sym = CartesianTensor("ij=ji")
        inv_b6 = ct_sym.to_cartesian(torch.eye(6, dtype=torch.float64))
        self.register_buffer("sym_basis_64", inv_b6.contiguous(), persistent=False)

    def is_identically_zero(self) -> bool:
        return bool(
            not self.training
            and float(self.beta_f.detach().abs().item()) == 0.0
            and float(self.beta_s.detach().abs().item()) == 0.0
            and float(self.beta_scalar.detach().abs().item()) == 0.0
        )

    def blend(
        self,
        pred_forces_mic: torch.Tensor,
        pred_stress_mic: torch.Tensor,
        stress_coeff_6_mic: torch.Tensor,
        s_ffn_mic: torch.Tensor,
        f_pes: torch.Tensor,
        sigma_pes: torch.Tensor,
        s_l9_pes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        work_dt = pred_forces_mic.dtype
        p_dtype = self.s_proj.weight.dtype
        wf = torch.tanh(self.beta_f.to(work_dt))
        ws = torch.tanh(self.beta_s.to(work_dt))
        wsc = self.beta_scalar.to(s_ffn_mic.dtype)

        f_eff = pred_forces_mic + wf * (f_pes.to(work_dt) - pred_forces_mic)
        s_eff = pred_stress_mic + ws * (sigma_pes.to(pred_stress_mic.dtype) - pred_stress_mic)
        # Orthonormal Sym(3) projection: coeff_c = <S_eff, B_c>_F
        c6_pes = torch.einsum("bij,cij->bc", sigma_pes.to(torch.float64), self.sym_basis_64).to(stress_coeff_6_mic.dtype)
        c6_eff = stress_coeff_6_mic + ws.to(stress_coeff_6_mic.dtype) * (c6_pes - stress_coeff_6_mic)
        s_bridged = self.s_norm(self.s_proj(s_l9_pes.to(p_dtype))).to(s_ffn_mic.dtype)
        s_ffn_eff = s_ffn_mic + wsc * s_bridged
        return f_eff, s_eff, c6_eff, s_ffn_eff


def inject_pes_feedback_into_v40_micro(
    micro_model: V40RiemannianMicroRefinerModel,
    species: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    lam: Union[float, torch.Tensor],
    pes_out: Optional[Mapping[str, torch.Tensor]] = None,
    micro_bridge: Optional[MicroPESFeedbackBridge] = None,
    return_hidden: bool = False,
    secant_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Runs `V40RiemannianMicroRefinerModel` with lossless zero-init `MicroPESFeedbackBridge` injection.

    When `pes_out is None` or `micro_bridge.is_identically_zero()`, calls `micro_model(...)` directly so Step-0
    is `0.0 ULP` bit-for-bit identical to `V4.0`!
    """
    if pes_out is None or micro_bridge is None or micro_bridge.is_identically_zero():
        return micro_model(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            edge_index=pes_out.get("edge_index") if pes_out is not None else None,
            edge_shifts=pes_out.get("edge_shifts") if pes_out is not None else None,
            return_hidden=return_hidden,
            secant_state=secant_state,
        )

    # Temporarily patch `force_distill_head` & `stress_distill_head` outputs inside a clean context-safe call
    orig_f_fwd = micro_model.force_distill_head.forward
    orig_s_fwd = micro_model.stress_distill_head.forward
    holder: Dict[str, torch.Tensor] = {}

    def _patched_f_fwd(node_scalars, node_irreps, cond_node, batch, num_graphs):
        pf, fg1o, s_ffn = orig_f_fwd(node_scalars, node_irreps, cond_node, batch, num_graphs)
        holder["pf"] = pf
        holder["s_ffn"] = s_ffn
        f_eff, _, _, s_ffn_eff = micro_bridge.blend(
            pred_forces_mic=pf,
            pred_stress_mic=pes_out["pred_stress_dir"],
            stress_coeff_6_mic=pes_out["pred_stress_dir"].new_zeros((num_graphs, 6)),
            s_ffn_mic=s_ffn,
            f_pes=pes_out["pred_forces_dir"],
            sigma_pes=pes_out["pred_stress_dir"],
            s_l9_pes=pes_out["s_l9"],
        )
        return f_eff, fg1o, s_ffn_eff

    def _patched_s_fwd(node_scalars, node_irreps, cond_node, batch, num_graphs):
        ps, c6, p02, ps_s = orig_s_fwd(node_scalars, node_irreps, cond_node, batch, num_graphs)
        _, s_eff, c6_eff, _ = micro_bridge.blend(
            pred_forces_mic=holder.get("pf", pes_out["pred_forces_dir"]),
            pred_stress_mic=ps,
            stress_coeff_6_mic=c6,
            s_ffn_mic=holder.get("s_ffn", pes_out["s_l9"]),
            f_pes=pes_out["pred_forces_dir"],
            sigma_pes=pes_out["pred_stress_dir"],
            s_l9_pes=pes_out["s_l9"],
        )
        return s_eff, c6_eff, p02, ps_s

    micro_model.force_distill_head.forward = _patched_f_fwd  # type: ignore[method-assign]
    micro_model.stress_distill_head.forward = _patched_s_fwd  # type: ignore[method-assign]
    try:
        return micro_model(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            edge_index=pes_out.get("edge_index"),
            edge_shifts=pes_out.get("edge_shifts"),
            return_hidden=return_hidden,
            secant_state=secant_state,
        )
    finally:
        micro_model.force_distill_head.forward = orig_f_fwd  # type: ignore[method-assign]
        micro_model.stress_distill_head.forward = orig_s_fwd  # type: ignore[method-assign]


@torch.no_grad()
def bind_v50_pes_to_shared_trunk_and_macro_stem(
    pes_model: V50StatePurePES,
    base_trunk_tensors: Mapping[str, torch.Tensor],
    macro_model: ProphetFlowModel,
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    pes_rank_cfg: V50PESLoRARankConfig = V50PESLoRARankConfig(),
    prophet_raw_sd: Optional[Mapping[str, torch.Tensor]] = None,
    compact_pes_sd: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, int]:
    """Binds `114` non-`ada` `base_trunk_tensors` + `Macro` stem/mix_scalars `w_base` pointers into `V50StatePurePES`."""
    v35_cfg = pes_rank_cfg.to_rank_cfg_v35()
    src_layer_map = ProphetFlowModel.select_teacher_layer_indices(pes_model.n_layers, 9)

    # 1. Initialize 1D norms/biases, Layer9, and readout from Prophet if provided (before compact_pes_sd override)
    if prophet_raw_sd is not None:
        init_1d: Dict[str, torch.Tensor] = {}
        if "readout.weight" in prophet_raw_sd:
            init_1d["energy_head.readout.weight"] = prophet_raw_sd["readout.weight"]
        if "atom_energies" in prophet_raw_sd:
            init_1d["energy_head.atom_energies"] = prophet_raw_sd["atom_energies"].to(torch.float64)

        for dst_i, src_i in enumerate(src_layer_map):
            s_pref = f"layers.{src_i}."
            d_pref = f"layers.{dst_i}."
            for k, v in prophet_raw_sd.items():
                if k.startswith(s_pref):
                    tk = d_pref + k[len(s_pref) :]
                    if tk not in base_trunk_tensors and not tk.endswith("mix_scalars.weight"):
                        init_1d[tk] = v

        l9_sub_sd: Dict[str, torch.Tensor] = {}
        for k, v in prophet_raw_sd.items():
            if k.startswith("layers.9."):
                sub_k = k[len("layers.9.") :]
                l9_sub_sd[sub_k] = v
                if not sub_k.startswith(("eq_ffn.0.mlp.0.", "eq_ffn.0.mlp.2.", "eq_ffn.1.mlp.0.", "eq_ffn.1.mlp.2.")):
                    init_1d[f"layer9_contraction.{sub_k}"] = v
        pes_model.load_state_dict(init_1d, strict=False)
        pes_model.layer9_contraction.factorize_eq_ffn_mlps_(
            rank=int(pes_rank_cfg.r_l9_ffn), init_layer_sd=l9_sub_sd
        )
    else:
        # Copy 1D trunk norms/biases from Macro as sensible fallback when building without Prophet file
        mac_sd = macro_model.state_dict()
        fallback_1d = {
            k: v.detach().clone()
            for k, v in mac_sd.items()
            if k.startswith("layers.")
            and ".tp." not in k
            and ".parametrizations." not in k
            and "ada_proj" not in k
            and k not in base_trunk_tensors
            and not k.endswith("mix_scalars.weight")
        }
        pes_model.load_state_dict(fallback_1d, strict=False)

    # 2. Wrap all 114 non-ada 6L trunk weights sharing `base_trunk_tensors` storage (`0` trunk copy!)
    n_trunk_2d = 0
    n_trunk_o3 = 0
    for pname, p_cur in list(pes_model.named_parameters()):
        if ".tp." in pname or not pname.startswith("layers.") or pname not in base_trunk_tensors:
            continue
        w_base = base_trunk_tensors[pname].detach()
        if tuple(w_base.shape) != tuple(p_cur.shape):
            continue
        mod_path, attr = pname.rsplit(".", 1)
        mod = pes_model.get_submodule(mod_path)

        dw_init: Optional[torch.Tensor] = None
        if prophet_raw_sd is not None and compact_pes_sd is None:
            dst_i = int(pname.split(".")[1])
            src_key = f"layers.{src_layer_map[dst_i]}." + pname.split(".", 2)[2]
            if src_key in prophet_raw_sd:
                dw_init = prophet_raw_sd[src_key].to(device=w_base.device, dtype=torch.float32) - w_base.float()

        if pname in o3_specs:
            lora_mod: nn.Module = SharedBlock1DLoRAIso(
                w_base_flat=w_base,
                blocks=o3_specs[pname],
                rank=int(v35_cfg.r_o3),
                dw_init_flat=dw_init,
                zero_init_gain=1.0,
            )
            n_trunk_o3 += 1
        else:
            r_2d = select_2d_lora_rank(pname, tuple(w_base.shape), v35_cfg)
            if r_2d is None:
                continue
            lora_mod = SharedMatrixLoRAIso(
                w_base_tensor=w_base,
                rank=int(r_2d),
                dw_init=dw_init,
                zero_init_gain=1.0,
            )
            n_trunk_2d += 1

        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_base.dtype, device=w_base.device), requires_grad=False
        )
        parametrize.register_parametrization(mod, attr, lora_mod, unsafe=True)

    # 3. Pointer-share Macro's 2D Stem & `mix_scalars.weight` tensors via `SharedMatrixLoRAIso` (saves ~1.2M floats!)
    mac_params = dict(macro_model.named_parameters())
    shared_stem_keys: Set[str] = set()
    n_stem_mix_shared = 0
    for pname, p_cur in list(pes_model.named_parameters()):
        if ".tp." in pname or ".parametrizations." in pname or p_cur.ndim != 2 or pname not in mac_params:
            continue
        is_stem_2d = pname.startswith(("node_z_emb_fn", "rbf_proj", "mc_proj.", "update_mlp."))
        is_mix_s = pname.startswith("layers.") and pname.endswith("mix_scalars.weight")
        if not (is_stem_2d or is_mix_s):
            continue
        w_mac = mac_params[pname].detach()
        r_target = int(pes_rank_cfg.r_stem if is_stem_2d else pes_rank_cfg.r_mix_scalars)
        if r_target * (w_mac.shape[0] + w_mac.shape[1]) >= w_mac.numel():
            continue

        dw_sm: Optional[torch.Tensor] = None
        if prophet_raw_sd is not None and compact_pes_sd is None:
            if is_stem_2d and pname in prophet_raw_sd:
                dw_sm = prophet_raw_sd[pname].to(device=w_mac.device, dtype=torch.float32) - w_mac.float()
            elif is_mix_s:
                dst_i = int(pname.split(".")[1])
                s_key = f"layers.{src_layer_map[dst_i]}.mix_scalars.weight"
                if s_key in prophet_raw_sd:
                    dw_sm = prophet_raw_sd[s_key].to(device=w_mac.device, dtype=torch.float32) - w_mac.float()

        mod_path, attr = pname.rsplit(".", 1)
        mod = pes_model.get_submodule(mod_path)
        lora_sm = SharedMatrixLoRAIso(
            w_base_tensor=w_mac,
            rank=r_target,
            dw_init=dw_sm,
            zero_init_gain=1.0,
        )
        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_mac.dtype, device=w_mac.device), requires_grad=False
        )
        parametrize.register_parametrization(mod, attr, lora_sm, unsafe=True)
        shared_stem_keys.add(pname)
        n_stem_mix_shared += 1

    # Copy all non-parametrized stem keys (including 1D LayerNorm weights, biases & GaussianSmearing buffers)
    stem_src_sd = prophet_raw_sd if prophet_raw_sd is not None else macro_model.state_dict()
    non_shared_stem = {
        k: v.detach().clone()
        for k, v in stem_src_sd.items()
        if k.startswith(("node_z_emb_fn", "rbf_proj", "mc_proj.", "update_mlp.", "edge_radial_fn."))
        and ".parametrizations." not in k
        and k not in shared_stem_keys
    }
    pes_model.load_state_dict(non_shared_stem, strict=False)

    if compact_pes_sd is not None:
        load_v50_compact_pes_sd(pes_model, compact_pes_sd, base_trunk_tensors=base_trunk_tensors, macro_model=macro_model)

    return {
        "n_trunk_2d_shared": n_trunk_2d,
        "n_trunk_o3_shared": n_trunk_o3,
        "n_trunk_total_shared": n_trunk_2d + n_trunk_o3,
        "n_stem_and_mix_shared": n_stem_mix_shared,
    }


def rebind_v50_pes_shared_ptrs(
    pes_model: V50StatePurePES,
    base_trunk_tensors: Mapping[str, torch.Tensor],
    macro_model: ProphetFlowModel,
) -> Tuple[int, int]:
    """Rebinds all `PES` `.w_base` buffers directly to `base_trunk_tensors` & `macro_model` storage after `load_state_dict`."""
    mac_params = dict(macro_model.named_parameters())
    n_trunk = 0
    n_mac = 0
    for mod_name, mod in pes_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            lora_mod = plist[0]
            if pname in base_trunk_tensors:
                lora_mod._buffers["w_base"] = base_trunk_tensors[pname].detach()
                n_trunk += 1
            elif pname in mac_params:
                lora_mod._buffers["w_base"] = mac_params[pname].detach()
                n_mac += 1
            else:
                raise KeyError(f"Unbound V50StatePurePES parametrization '{pname}'")
    return n_trunk, n_mac


def export_v50_compact_pes_sd_cpu(pes_model: V50StatePurePES) -> Dict[str, torch.Tensor]:
    """Exports compact `PES` state_dict (`~4.1M` floats) with zero duplicated `.w_base` trunk/stem tensors."""
    sd = {
        k: v.detach().cpu().clone()
        for k, v in pes_model.state_dict().items()
        if ".tp." not in k and not k.endswith("species_cov_radii") and not k.endswith(".w_base")
    }
    return sd


def load_v50_compact_pes_sd(
    pes_model: V50StatePurePES,
    state_dict: Mapping[str, Any],
    base_trunk_tensors: Mapping[str, torch.Tensor],
    macro_model: ProphetFlowModel,
) -> Tuple[int, int]:
    cleaned = {
        k: v
        for k, v in state_dict.items()
        if ".tp." not in k and not k.endswith("species_cov_radii") and not k.endswith(".w_base")
    }
    missing, unexpected = pes_model.load_state_dict(cleaned, strict=False)
    bad_missing = [
        k
        for k in missing
        if ".tp." not in k
        and not k.endswith(("species_cov_radii", ".w_base"))
    ]
    if bad_missing or unexpected:
        raise RuntimeError(f"V50StatePurePES load mismatch: missing={bad_missing[:8]}, unexpected={unexpected[:8]}")
    return rebind_v50_pes_shared_ptrs(pes_model, base_trunk_tensors=base_trunk_tensors, macro_model=macro_model)


class V50AutonomousCascadeModule(nn.Module):
    """Complete `< 62,296,064` `100%` Teacher-Free Autonomous Flagship (`Macro + Micro + PES + Bridges`)."""

    teacher_fire_steps: int = 0

    def __init__(
        self,
        base_trunk_tensors: Mapping[str, torch.Tensor],
        o3_specs: Mapping[str, Any],
        macro_model: ProphetFlowModel,
        micro_model: V40RiemannianMicroRefinerModel,
        pes_model: V50StatePurePES,
        macro_bridge: Optional[MacroPESFeedbackBridge] = None,
        micro_bridge: Optional[MicroPESFeedbackBridge] = None,
        macro_steps: int = 2,
        micro_steps: int = 2,
        enable_macro_pes_feedback: bool = True,
        enable_micro_pes_feedback: bool = True,
        max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
    ) -> None:
        super().__init__()
        self.base_trunk_tensors = {k: t.detach() for k, t in base_trunk_tensors.items()}
        for t in self.base_trunk_tensors.values():
            t.requires_grad_(False)
        self.o3_specs = dict(o3_specs)

        self.macro_model = macro_model
        self.micro_model = micro_model
        self.pes_model = pes_model
        self.macro_bridge = macro_bridge if macro_bridge is not None else MacroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim)
        self.micro_bridge = micro_bridge if micro_bridge is not None else MicroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim)

        self.macro_steps = int(macro_steps)
        self.micro_steps = int(micro_steps)
        self.enable_macro_pes_feedback = bool(enable_macro_pes_feedback)
        self.enable_micro_pes_feedback = bool(enable_micro_pes_feedback)
        self.max_total_params = int(max_total_params)

        rebind_blocklora_base_dict(self.macro_model, self.base_trunk_tensors)
        rebind_blocklora_base_dict(self.micro_model, self.base_trunk_tensors)
        rebind_v50_pes_shared_ptrs(self.pes_model, self.base_trunk_tensors, self.macro_model)
        p_ref = next(self.pes_model.parameters(), None)
        if p_ref is not None and p_ref.is_cuda:
            self._relocate_oeq_buffers_to_device(self, p_ref.device)
        self.param_summary = self.audit_parameter_budget()

    def audit_parameter_budget(self) -> Dict[str, Any]:
        n_mac_ptr = sum(
            1
            for m_name, m in self.macro_model.named_modules()
            if parametrize.is_parametrized(m)
            for attr, pl in m.parametrizations.items()
            if f"{m_name}.{attr}" in self.base_trunk_tensors
            and pl[0].w_base.data_ptr() == self.base_trunk_tensors[f"{m_name}.{attr}"].data_ptr()
        )
        n_mic_ptr = sum(
            1
            for m_name, m in self.micro_model.named_modules()
            if parametrize.is_parametrized(m)
            for attr, pl in m.parametrizations.items()
            if f"{m_name}.{attr}" in self.base_trunk_tensors
            and pl[0].w_base.data_ptr() == self.base_trunk_tensors[f"{m_name}.{attr}"].data_ptr()
        )
        n_pes_trunk_ptr, n_pes_mac_ptr = rebind_v50_pes_shared_ptrs(
            self.pes_model, self.base_trunk_tensors, self.macro_model
        )
        audit = verify_v50_parameter_cap_and_ptrs(
            modules=[self.macro_model, self.micro_model, self.pes_model, self.macro_bridge, self.micro_bridge],
            extra_shared_tensors=self.base_trunk_tensors.values(),
            max_params=self.max_total_params,
        )
        audit.update(
            {
                "shared_base_trunk_params": sum(int(t.numel()) for t in self.base_trunk_tensors.values()),
                "macro_trunk_ptr_matches": n_mac_ptr,
                "micro_trunk_ptr_matches": n_mic_ptr,
                "pes_trunk_ptr_matches": n_pes_trunk_ptr,
                "pes_macro_stem_mix_ptr_matches": n_pes_mac_ptr,
                "total_shared_trunk_ptr_matches": n_mac_ptr + n_mic_ptr + n_pes_trunk_ptr,
                "total_unique_cascade_params": int(audit["total_inference_loaded_params"]),
                "physical_dedup_float_params": int(audit["total_inference_loaded_params"]),
            }
        )
        return audit

    def step_macro(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam: Union[float, torch.Tensor],
        enable_dft_corrector: bool = True,
    ) -> Dict[str, Any]:
        """Executes 1 Macro jump step; short-circuits PES when `macro_bridge` is identically zero at eval."""
        if species.is_cuda and torch.cuda.current_device() != species.device.index:
            torch.cuda.set_device(species.device)
        B = int(cell.shape[0])
        in_dtype = frac_coords.dtype
        step_dt = torch.float64 if in_dtype == torch.float64 else torch.float32

        use_bridge = self.enable_macro_pes_feedback and (not self.macro_bridge.is_identically_zero())
        pes_out: Optional[Dict[str, Any]] = None
        if use_bridge:
            pes_out = self.pes_model.forward_energy_and_direct(
                species=species,
                frac_coords=frac_coords,
                cell=cell,
                batch=batch,
                enable_dft_corrector=enable_dft_corrector,
            )

        out_m = self.macro_model(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            return_hidden=False,
            edge_index=pes_out["edge_index"] if pes_out is not None else None,
            edge_shifts=pes_out["edge_shifts"] if pes_out is not None else None,
        )
        if not use_bridge or pes_out is None:
            return out_m

        w_cart_adj, w_strain_adj = self.macro_bridge(
            w_cart_mac=out_m["w_cart"],
            w_strain_mac=out_m["w_strain"],
            s_l9_pes=pes_out["s_l9"],
            f_pes=pes_out["pred_forces_dir"],
            sigma_pes_eva3=pes_out["pred_stress_dir"],
            lam=lam,
            batch=batch,
            num_graphs=B,
        )
        frac_next = step_fractional_coords(
            frac_coords=frac_coords.to(step_dt),
            w_cart=w_cart_adj.to(step_dt),
            cell=cell.to(step_dt),
            lam=lam,
            batch=batch,
            num_graphs=B,
            wrap=True,
        ).to(in_dtype)
        cell_next = exp_strain_step(
            cell=cell.to(step_dt),
            w_strain=w_strain_adj.to(step_dt),
            lam=lam,
        ).to(in_dtype)

        res = dict(out_m)
        res["w_cart"] = w_cart_adj
        res["w_strain"] = w_strain_adj
        res["frac_next"] = frac_next
        res["cell_next"] = cell_next
        res["pes_out"] = pes_out
        return res

    def step_micro(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam: Union[float, torch.Tensor],
        secant_state: Optional[Dict[str, torch.Tensor]] = None,
        return_hidden: bool = False,
        enable_dft_corrector: bool = True,
    ) -> Dict[str, Any]:
        """Executes 1 Micro polish step with optional zero-init `MicroPESFeedbackBridge`."""
        if species.is_cuda and torch.cuda.current_device() != species.device.index:
            torch.cuda.set_device(species.device)
        use_bridge = self.enable_micro_pes_feedback and (not self.micro_bridge.is_identically_zero())
        pes_out: Optional[Dict[str, Any]] = None
        if use_bridge:
            pes_out = self.pes_model.forward_energy_and_direct(
                species=species,
                frac_coords=frac_coords,
                cell=cell,
                batch=batch,
                enable_dft_corrector=enable_dft_corrector,
            )
        out_u = inject_pes_feedback_into_v40_micro(
            micro_model=self.micro_model,
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            pes_out=pes_out,
            micro_bridge=self.micro_bridge if use_bridge else None,
            return_hidden=return_hidden,
            secant_state=secant_state,
        )
        if pes_out is not None:
            out_u["pes_out"] = pes_out
        return out_u

    @torch.no_grad()
    def rollout_micro_only_batch(
        self,
        species: torch.Tensor,
        frac_u0: torch.Tensor,
        cell_u0: torch.Tensor,
        batch: torch.Tensor,
        enable_dft_corrector: Optional[bool] = False,
    ) -> Dict[str, torch.Tensor]:
        """Runs ONLY `Micro (K=2)` starting from post-Macro `G_u0` (prevents Double-Macro rollout in training!)."""
        fc = frac_u0
        cl = cell_u0
        fc_mid = fc
        cl_mid = cl
        sec_u: Optional[Dict[str, torch.Tensor]] = None
        for k_u in range(self.micro_steps):
            lam_u = 1.0 / float(self.micro_steps - k_u)
            out_u = self.step_micro(
                species=species,
                frac_coords=fc,
                cell=cl,
                batch=batch,
                lam=lam_u,
                secant_state=sec_u,
                return_hidden=False,
                enable_dft_corrector=bool(enable_dft_corrector) if enable_dft_corrector is not None else True,
            )
            fc = out_u["frac_next"]
            cl = out_u["cell_next"]
            sec_u = out_u.get("secant_state", None)
            if k_u == 0:
                fc_mid = fc.clone()
                cl_mid = cl.clone()
        return {
            "frac_mid": fc_mid,
            "cell_mid": cl_mid,
            "frac_relaxed": fc,
            "cell_relaxed": cl,
        }

    @torch.no_grad()
    def relax_and_readout_batch(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        enable_dft_corrector: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """100% Teacher-Free Relaxation (`Macro K=2 -> Micro K=2`) + Terminal `G_relaxed` PES Readout (`0` Autograd!)."""
        eff_dft = bool(self.pes_model.arch_metadata.get("use_dft_corrector_at_inference", True)) if enable_dft_corrector is None else bool(enable_dft_corrector)
        fc = frac_coords
        cl = cell
        B = int(cl.shape[0])
        fc_m1 = fc
        cl_m1 = cl

        for k_m in range(self.macro_steps):
            lam_m = 1.0 / float(self.macro_steps - k_m)
            out_m = self.step_macro(
                species=species,
                frac_coords=fc,
                cell=cl,
                batch=batch,
                lam=lam_m,
                enable_dft_corrector=eff_dft,
            )
            fc = out_m["frac_next"]
            cl = out_m["cell_next"]
            if k_m == 0:
                fc_m1 = fc.clone()
                cl_m1 = cl.clone()

        fc_macro = fc.clone()
        cl_macro = cl.clone()

        fc_mid = fc
        cl_mid = cl
        sec_u: Optional[Dict[str, torch.Tensor]] = None
        for k_u in range(self.micro_steps):
            lam_u = 1.0 / float(self.micro_steps - k_u)
            out_u = self.step_micro(
                species=species,
                frac_coords=fc,
                cell=cl,
                batch=batch,
                lam=lam_u,
                secant_state=sec_u,
                return_hidden=False,
                enable_dft_corrector=eff_dft,
            )
            fc = out_u["frac_next"]
            cl = out_u["cell_next"]
            sec_u = out_u.get("secant_state", None)
            if k_u == 0:
                fc_mid = fc.clone()
                cl_mid = cl.clone()

        # CRITICAL G2.1 FIX: Evaluate autonomous PES strictly ON the final relaxed structure `(fc, cl)`!
        pes_terminal = self.pes_model.forward_energy_and_direct(
            species=species,
            frac_coords=fc,
            cell=cl,
            batch=batch,
            enable_dft_corrector=eff_dft,
        )
        return {
            "frac_m1": fc_m1,
            "cell_m1": cl_m1,
            "frac_macro": fc_macro,
            "cell_macro": cl_macro,
            "frac_mid": fc_mid,
            "cell_mid": cl_mid,
            "frac_relaxed": fc,
            "cell_relaxed": cl,
            "raw_energy_eV": pes_terminal["raw_energy_eV"],
            "energy_per_atom": pes_terminal["energy_per_atom"],
            "pred_forces_terminal": pes_terminal["pred_forces_dir"],
            "pred_stress_terminal": pes_terminal["pred_stress_dir"],
            "teacher_fire_steps": 0,
            "teacher_calls": 0,
            "num_graphs": B,
        }

    def export_self_contained_autonomous_bundle_cpu(self, extra_info: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Exports a single-file self-contained `<62.30M` checkpoint requiring ZERO external teacher/trunk files."""
        self.audit_parameter_budget()
        mac_sd = {
            k: v.detach().cpu().clone()
            for k, v in self.macro_model.state_dict().items()
            if ".tp." not in k and not k.endswith(("species_cov_radii", ".w_base"))
        }
        mic_sd = {
            k: v.detach().cpu().clone()
            for k, v in self.micro_model.state_dict().items()
            if ".tp." not in k and not k.endswith(("species_cov_radii", ".w_base"))
        }
        pes_sd = export_v50_compact_pes_sd_cpu(self.pes_model)
        base_cpu = {k: t.detach().cpu().clone() for k, t in self.base_trunk_tensors.items()}

        return {
            "format_version": "v5.0_self_contained_autonomous_flagship",
            "architecture": "V50AutonomousFlagship",
            "teacher_fire_steps": 0,
            "teacher_calls": 0,
            "arch_metadata": dict(self.pes_model.arch_metadata),
            "pes_rank_config": self.pes_model.pes_rank_cfg.to_dict(),
            "macro_steps": int(self.macro_steps),
            "micro_steps": int(self.micro_steps),
            "enable_macro_pes_feedback": bool(self.enable_macro_pes_feedback),
            "enable_micro_pes_feedback": bool(self.enable_micro_pes_feedback),
            "macro_arch_flags": {
                "n_layers": int(self.macro_model.n_layers),
                "cond_dim": int(self.macro_model.cond_dim),
                "enable_edge_spring": bool(self.macro_model.enable_edge_spring),
                "edge_spring_cutoff": float(self.macro_model.edge_spring_cutoff),
                "edge_spring_hidden_dim": int(self.macro_model.edge_spring_hidden_dim),
                "enable_wyckoff_seed": bool(self.macro_model.enable_wyckoff_seed),
                "fp32_sh_and_step": bool(self.macro_model.fp32_sh_and_step),
            },
            "micro_arch_flags": {
                "n_layers": int(self.micro_model.n_layers),
                "cond_dim": int(self.micro_model.cond_dim),
                "max_disp_A": float(self.micro_model.max_disp_A),
                "max_strain": float(self.micro_model.max_strain),
                "enable_edge_spring": bool(self.micro_model.enable_edge_spring),
                "edge_spring_cutoff": float(self.micro_model.edge_spring_cutoff),
                "edge_spring_hidden_dim": int(self.micro_model.edge_spring_hidden_dim),
                "enable_secant_memory": bool(self.micro_model.enable_secant_memory),
                "enable_spd_metric_arch": bool(self.micro_model.enable_spd_metric_arch),
                "enable_powell_bfgs": bool(self.micro_model.enable_powell_bfgs),
                "enable_warped_pullback": bool(self.micro_model.enable_warped_pullback),
                "riem_hidden_dim": int(getattr(self.micro_model, "riem_hidden_dim", getattr(self.micro_model.micro_x_head, "riem_hidden_dim", 48))),
                "piezo_channels": int(getattr(self.micro_model, "piezo_channels", getattr(self.micro_model.micro_x_head, "piezo_ch", 16))),
                "voigt_hidden_dim": int(getattr(self.micro_model, "voigt_hidden_dim", getattr(self.micro_model.micro_strain_head, "voigt_hidden_dim", 48))),
                "voigt_c02": int(getattr(self.micro_model, "voigt_c02", getattr(self.micro_model.micro_strain_head, "voigt_c02", 24))),
                "voigt_c4": int(getattr(self.micro_model, "voigt_c4", getattr(self.micro_model.micro_strain_head, "voigt_c4", 16))),
            },
            "macro_rank_config": getattr(self, "macro_rank_cfg_dict", {}),
            "micro_rank_config": getattr(self, "micro_rank_cfg_dict", {}),
            "o3_specs": {
                k: [(int(s), int(e), (int(sh[0]), int(sh[1]))) for s, e, sh in v]
                for k, v in self.o3_specs.items()
            },
            "shared_base_trunk_tensors": base_cpu,
            "macro_state_dict": mac_sd,
            "micro_state_dict": mic_sd,
            "pes_state_dict": pes_sd,
            "macro_bridge_state_dict": {k: v.detach().cpu().clone() for k, v in self.macro_bridge.state_dict().items()},
            "micro_bridge_state_dict": {k: v.detach().cpu().clone() for k, v in self.micro_bridge.state_dict().items()},
            "param_summary": dict(self.param_summary),
            "extra_info": dict(extra_info or {}),
        }

    @staticmethod
    def _relocate_oeq_buffers_to_device(root_mod: nn.Module, dev_obj: torch.device) -> None:
        if dev_obj.type != "cuda" or not torch.cuda.is_available():
            return
        if dev_obj.index is None:
            dev_obj = torch.device("cuda", torch.cuda.current_device())
        for mod in root_mod.modules():
            if hasattr(mod, "workspace_buffer") and isinstance(mod.workspace_buffer, torch.Tensor):
                if mod.workspace_buffer.device != dev_obj:
                    mod.workspace_buffer = mod.workspace_buffer.to(dev_obj)
                if hasattr(mod, "workspace_ptr"):
                    mod.workspace_ptr = mod.workspace_buffer.data_ptr()
            if hasattr(mod, "dummy_transpose_perm") and isinstance(mod.dummy_transpose_perm, torch.Tensor):
                if mod.dummy_transpose_perm.device != dev_obj:
                    mod.dummy_transpose_perm = mod.dummy_transpose_perm.to(dev_obj)
            if hasattr(mod, "kernel") and isinstance(mod.kernel, torch.Tensor):
                if mod.kernel.is_cuda and mod.kernel.device != dev_obj:
                    mod.kernel = mod.kernel.to(dev_obj)

    @classmethod
    def from_autonomous_bundle(
        cls,
        bundle_or_path: Union[str, Path, Mapping[str, Any]],
        device: Optional[Union[str, torch.device]] = None,
        use_kernel: Optional[bool] = None,
        max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
        weights_only: bool = True,
    ) -> "V50AutonomousCascadeModule":
        """Instantiates `V50AutonomousCascadeModule` from a self-contained bundle WITHOUT opening ANY teacher file!"""
        dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
        if dev_obj.type == "cuda" and torch.cuda.is_available():
            if dev_obj.index is None:
                dev_obj = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(dev_obj)
        eff_kernel = resolve_use_kernel(use_kernel, device=dev_obj)

        payload = (
            torch.load(bundle_or_path, map_location="cpu", weights_only=bool(weights_only))
            if isinstance(bundle_or_path, (str, Path))
            else bundle_or_path
        )
        meta = dict(payload["arch_metadata"])
        pes_rank_cfg = V50PESLoRARankConfig.from_dict(payload.get("pes_rank_config"))
        mac_rank_cfg = V35BlockLoRARankConfig.from_dict(payload.get("macro_rank_config") or {"r_rad_last": 32, "r_rad_mid": 20, "r_ffn1": 16, "r_ffn0": 12, "r_o3": 16, "r_ada": 16, "min_2d_numel": 16384})
        mic_rank_cfg = V35BlockLoRARankConfig.from_dict(payload.get("micro_rank_config"))
        mic_flags = dict(payload["micro_arch_flags"])
        mac_flags = dict(payload.get("macro_arch_flags") or {})

        base_trunk_tensors = {
            k: t.detach().to(device=dev_obj).contiguous() for k, t in payload["shared_base_trunk_tensors"].items()
        }
        for t in base_trunk_tensors.values():
            t.requires_grad_(False)

        o3_specs = {
            k: [(int(s), int(e), (int(sh[0]), int(sh[1]))) for s, e, sh in v]
            for k, v in payload["o3_specs"].items()
        }

        # Instantiate Macro & Micro directly from embedded `arch_metadata` (ZERO teacher file open!)
        macro_model = ProphetFlowModel(
            n_species=len(meta["atomic_numbers"]),
            lmax=int(meta["lmax"]),
            hidden_irreps=str(meta["hidden_irreps"]),
            n_layers=int(mac_flags.get("n_layers", meta["n_layers"])),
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
            cond_dim=int(mac_flags.get("cond_dim", mic_flags.get("cond_dim", 256))),
            enable_edge_spring=bool(mac_flags.get("enable_edge_spring", True)),
            edge_spring_cutoff=float(mac_flags.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(mac_flags.get("edge_spring_hidden_dim", 128)),
            enable_wyckoff_seed=bool(mac_flags.get("enable_wyckoff_seed", False)),
            fp32_sh_and_step=bool(mac_flags.get("fp32_sh_and_step", False)),
        ).to(dev_obj)

        from prophet_flow.models.v36_duallora_cascade import parameterize_model_with_shared_trunk

        parameterize_model_with_shared_trunk(
            target_model=macro_model,
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            rank_cfg=mac_rank_cfg,
            dense_init_sd=None,
            compute_svd_delta_from_dense=False,
        )
        macro_model.load_state_dict(payload["macro_state_dict"], strict=False)
        rebind_blocklora_base_dict(macro_model, base_trunk_tensors)

        micro_model = V40RiemannianMicroRefinerModel(
            n_species=len(meta["atomic_numbers"]),
            lmax=int(meta["lmax"]),
            hidden_irreps=str(meta["hidden_irreps"]),
            n_layers=int(mic_flags["n_layers"]),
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
        parameterize_model_with_shared_trunk(
            target_model=micro_model,
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            rank_cfg=mic_rank_cfg,
            dense_init_sd=None,
            compute_svd_delta_from_dense=False,
        )
        micro_model.load_state_dict(payload["micro_state_dict"], strict=False)
        rebind_blocklora_base_dict(micro_model, base_trunk_tensors)

        pes_model = V50StatePurePES(
            arch_metadata=meta,
            pes_rank_cfg=pes_rank_cfg,
            use_kernel=eff_kernel,
        ).to(dev_obj)
        bind_v50_pes_to_shared_trunk_and_macro_stem(
            pes_model=pes_model,
            base_trunk_tensors=base_trunk_tensors,
            macro_model=macro_model,
            o3_specs=o3_specs,
            pes_rank_cfg=pes_rank_cfg,
            prophet_raw_sd=None,
            compact_pes_sd=payload["pes_state_dict"],
        )

        mac_bridge_hdim = int(payload["macro_bridge_state_dict"]["gate_mlp.1.weight"].shape[0])
        mac_bridge = MacroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim, hidden_dim=mac_bridge_hdim).to(dev_obj)
        mic_bridge = MicroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim).to(dev_obj)
        mac_bridge.load_state_dict(payload["macro_bridge_state_dict"], strict=True)
        mic_bridge.load_state_dict(payload["micro_bridge_state_dict"], strict=True)

        inst = cls(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            macro_model=macro_model,
            micro_model=micro_model,
            pes_model=pes_model,
            macro_bridge=mac_bridge,
            micro_bridge=mic_bridge,
            macro_steps=int(payload.get("macro_steps", 2)),
            micro_steps=int(payload.get("micro_steps", 2)),
            enable_macro_pes_feedback=bool(payload.get("enable_macro_pes_feedback", True)),
            enable_micro_pes_feedback=bool(payload.get("enable_micro_pes_feedback", True)),
            max_total_params=int(max_total_params),
        )
        inst.macro_rank_cfg_dict = mac_rank_cfg.to_dict()
        inst.micro_rank_cfg_dict = mic_rank_cfg.to_dict()
        cls._relocate_oeq_buffers_to_device(inst, dev_obj)
        return inst


def build_autonomous_pes_cascade_from_v40_anchor(
    base_trunk_ckpt_path: Union[str, Path],
    macro_lora_ckpt_path: Union[str, Path],
    micro_v40_ckpt_path: Union[str, Path],
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    pes_rank_cfg: V50PESLoRARankConfig = V50PESLoRARankConfig(),
    delta_mu_89: Optional[Sequence[float]] = None,
    compact_pes_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    enable_macro_pes_feedback: bool = True,
    enable_micro_pes_feedback: bool = True,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
) -> V50AutonomousCascadeModule:
    """Training-time builder: warm-starts the autonomous PES cascade from a V4.0 micro anchor (`0.0 ULP` Step-0 parity)."""
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev_obj.type == "cuda" and torch.cuda.is_available():
        if dev_obj.index is None:
            dev_obj = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev_obj)
    eff_kernel = resolve_use_kernel(use_kernel, device=dev_obj)

    meta, prophet_raw_sd = extract_prophet_arch_metadata_and_sd(prophet_ckpt_path)
    if delta_mu_89 is not None:
        meta["delta_mu_89"] = [float(x) for x in delta_mu_89]

    base_trunk_tensors, v27_non_trunk_sd, o3_specs = extract_v27_base_trunk_tensors(
        v27_ckpt_path=base_trunk_ckpt_path,
        prophet_ckpt_path=prophet_ckpt_path,
        use_kernel=eff_kernel,
        device=dev_obj,
    )

    mac_payload = torch.load(macro_lora_ckpt_path, map_location="cpu", weights_only=False)
    mac_cfg = mac_payload.get("config", {}) if isinstance(mac_payload, dict) else {}
    mac_rank_cfg = V35BlockLoRARankConfig.from_dict(mac_cfg.get("rank_config") or {"r_rad_last": 32, "r_rad_mid": 20, "r_ffn1": 16, "r_ffn0": 12, "r_o3": 16, "r_ada": 16, "min_2d_numel": 16384})
    mac_sd = _clean_checkpoint_sd(mac_payload, prefer_ema=True)
    macro_model, _ = build_v36_blocklora_macro_model(
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        prophet_ckpt_path=prophet_ckpt_path,
        macro_rank_cfg=mac_rank_cfg,
        v27_non_trunk_sd=v27_non_trunk_sd,
        compact_init_sd=mac_sd,
        n_layers=int(mac_cfg.get("n_layers", 6)),
        cond_dim=int(mac_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
        use_kernel=eff_kernel,
        device=dev_obj,
    )

    mic_payload = torch.load(micro_v40_ckpt_path, map_location="cpu", weights_only=False)
    mic_cfg = mic_payload.get("config", {}) if isinstance(mic_payload, dict) else {}
    mic_rank_cfg = V35BlockLoRARankConfig.from_dict(mic_cfg.get("rank_config"))
    mic_sd = _clean_checkpoint_sd(mic_payload, prefer_ema=True)

    # Auto-detect V3.6 vs V4.0 Riemannian heads & exact saved `warp_coeff_buf` (Step-0 `0.0 ULP` guard)
    has_spd = any(k.startswith(("micro_x_head.riem_x_mlp.", "micro_strain_head.lin_compliance_voigt.")) for k in mic_sd)
    has_bfgs = any(k.endswith("_bfgs") for k in mic_sd)
    has_warp = "warp_coeff_buf" in mic_sd
    en_spd = bool(mic_cfg.get("enable_spd_metric_arch", has_spd))
    en_bfgs = bool(mic_cfg.get("enable_powell_bfgs", has_bfgs))
    en_warp = bool(mic_cfg.get("enable_warped_pullback", has_warp))
    init_warp = (
        float(mic_sd["warp_coeff_buf"].reshape(-1)[0].item())
        if has_warp
        else float(mic_cfg.get("target_warp_coeff", 0.0) if en_warp else 0.0)
    )

    micro_model, _ = build_v40_duallora_micro_model(
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        macro_model=macro_model,
        prophet_ckpt_path=prophet_ckpt_path,
        micro_rank_cfg=mic_rank_cfg,
        compact_init_sd=mic_sd,
        allow_missing_v40_heads=True,
        n_layers=int(mic_cfg.get("n_layers", 6)),
        cond_dim=int(mic_cfg.get("cond_dim", 256)),
        max_disp_A=float(mic_cfg.get("max_disp_A", 0.50)),
        max_strain=float(mic_cfg.get("max_strain", 0.10)),
        enable_edge_spring=bool(mic_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mic_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mic_cfg.get("edge_spring_hidden_dim", 128)),
        enable_secant_memory=bool(mic_cfg.get("enable_secant_memory", True)),
        enable_spd_metric_arch=en_spd,
        enable_powell_bfgs=en_bfgs,
        enable_warped_pullback=en_warp,
        init_warp_coeff=init_warp,
        riem_hidden_dim=int(mic_cfg.get("riem_hidden_dim", 48)),
        piezo_channels=int(mic_cfg.get("piezo_channels", 16)),
        voigt_hidden_dim=int(mic_cfg.get("voigt_hidden_dim", 48)),
        voigt_c02=int(mic_cfg.get("voigt_c02", 24)),
        voigt_c4=int(mic_cfg.get("voigt_c4", 16)),
        use_kernel=eff_kernel,
        device=dev_obj,
        max_total_cascade_params=max_total_params,
    )

    def _build_pes_with_kernel_flag(k_flag: bool) -> V50StatePurePES:
        pm = V50StatePurePES(
            arch_metadata=meta,
            pes_rank_cfg=pes_rank_cfg,
            use_kernel=k_flag,
        ).to(dev_obj)
        bind_v50_pes_to_shared_trunk_and_macro_stem(
            pes_model=pm,
            base_trunk_tensors=base_trunk_tensors,
            macro_model=macro_model,
            o3_specs=o3_specs,
            pes_rank_cfg=pes_rank_cfg,
            prophet_raw_sd=prophet_raw_sd,
            compact_pes_sd=compact_pes_init_sd,
        )
        V50AutonomousCascadeModule._relocate_oeq_buffers_to_device(pm, dev_obj)
        return pm

    pes_model = _build_pes_with_kernel_flag(eff_kernel)
    # Probe GPU double-backward (`create_graph=True` w.r.t. trainable TPConvolution weights);
    # auto-fallback to `use_kernel=False` (`100%` weight-identical!) if OEQ lacks 2nd-order weight backward!
    if eff_kernel and dev_obj.type == "cuda":
        try:
            pes_model.train()
            sp_pr = torch.tensor([5, 13], dtype=torch.long, device=dev_obj)
            fc_pr = torch.tensor([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4]], dtype=torch.float32, device=dev_obj)
            cl_pr = torch.eye(3, dtype=torch.float32, device=dev_obj).unsqueeze(0) * 4.0
            bt_pr = torch.zeros((2,), dtype=torch.long, device=dev_obj)
            pr_out = pes_model.forward_conservative(sp_pr, fc_pr, cl_pr, bt_pr, enable_dft_corrector=False, create_graph=True)
            ((pr_out["forces_cons"] ** 2).sum() + (pr_out["stress_cons"] ** 2).sum()).backward()
            pes_model.zero_grad(set_to_none=True)
        except RuntimeError:
            del pes_model
            torch.cuda.empty_cache()
            pes_model = _build_pes_with_kernel_flag(False)

    mac_bridge = MacroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim).to(dev_obj)
    mic_bridge = MicroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim).to(dev_obj)

    cascade = V50AutonomousCascadeModule(
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        macro_model=macro_model,
        micro_model=micro_model,
        pes_model=pes_model,
        macro_bridge=mac_bridge,
        micro_bridge=mic_bridge,
        macro_steps=int(mic_cfg.get("macro_steps", 2)),
        micro_steps=int(mic_cfg.get("micro_steps", 2)),
        enable_macro_pes_feedback=enable_macro_pes_feedback,
        enable_micro_pes_feedback=enable_micro_pes_feedback,
        max_total_params=int(max_total_params),
    )
    cascade.macro_rank_cfg_dict = mac_rank_cfg.to_dict()
    cascade.micro_rank_cfg_dict = mic_rank_cfg.to_dict()
    V50AutonomousCascadeModule._relocate_oeq_buffers_to_device(cascade, dev_obj)
    return cascade
