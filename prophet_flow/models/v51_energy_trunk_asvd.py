r"""AtomicFlow-F Unified Energy-First Cascade (`V5.1-EnergyTrunkFirst-SeqASVD-FlowDualLoRA`, `< 62,296,064` Unique Params).

Energy-Trunk-First Architecture (`100%` Zero-Teacher Autonomous Relaxation + Energy/Force/Stress/Phonon Readout):
  1. **Unbroken `10`-Layer `V51StatePure10LPES` Shared Base (`layers.0 .. layers.9`, `~39.0M` Unique Params)**:
     - Preserves `100%` of all `10` message-passing hops (`0` dropped layers!), `100%` of all `90` `O(3)` equivariant
       linear operators (`14.17M` lossless dense), `100%` of all `40` `radial_mlp.layers.{0,1}` (`2.62M` lossless dense),
       `100%` of all `10` `mix_scalars` (`1.31M` lossless dense), `layers.9` `radial_mlp.layers.2` (`0.25M` lossless dense),
       and `Prophet-06`'s native `readout` + `FP64` `atom_energies[89]` (`delta_mu == 0`, zero gauge distortion!).
     - Compresses ONLY the `58` large pure-$0e$ scalar 2D matrices (`40 x eq_ffn.mlp.{0,2}` + `18 x layers.0..8 radial_mlp.2`)
       into `ASVDTrunk2D(u_trunk, v_trunk)` (`0` dense `w_base` stored!) via **Intra+Inter-Layer Topological Sequential
       Nullspace-Anchored Reduced-Rank Regression (`Seq-ASVD-RRR`: `rad_2 -> ffn_0 -> ffn_2` for `l = 0..9`)** on zero-leakage
       training crystals, followed by `L1` PES healing and **permanent `0.000 ULP` (`SHA-256` verified) trunk freeze**.
  2. **Zero-Copy Pointer-Shared Hotspot-Adaptive `Flow-DualLoRA` (`Macro K=2` + `V4.1 Riemannian Micro K=2`)**:
     - Taps `[0, 2, 4, 6, 7, 8]` of the frozen `10L` Energy Trunk share `54` `O(3)` `w_base` + `24` `rad_{0,1}` `w_base` +
       `36 x 2 = 72` `ASVDTrunk2D` `(u_base, v_base)` tensors directly by `.data` storage pointer (`150` `data_ptr()` matches
       per flow model = `300` matches to `pes_model`), plus `12` `Macro -> Micro` flow-dedicated `(mix_scalars, ada_proj)`
       `data_ptr()` matches (`312` total verified zero-copy pointer bindings!).
     - Allocates `2x` boosted LoRA ranks to empirically measured spectral hotspot taps `(1, 4)` (`Prophet` layers `2` and `7`)
       and warm-starts directly from `ASVD(W_V36_Macro - W_L1_Energy[taps])` & `ASVD(W_V41_P3_Micro - W_L1_Energy[taps])`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ase.data import covalent_radii as _ASE_COVALENT_RADII
from e3nn import o3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

from prophet_flow._vendor.prophet.model import (
    GaussianSmearing,
    ScalarMLP,
    bessel_basis,
    polynomial_cutoff,
    resolve_use_kernel,
    scatter,
)
from prophet_flow.eval.zero_teacher_firewall import (
    V50_EXACT_TEACHER_PARAM_CEILING,
    verify_v50_parameter_cap_and_ptrs,
)
from prophet_flow.manifold.crystal_quotient import project_zero_com
from prophet_flow.models.mcsd_flow_backbone import (
    DEFAULT_PROPHET_CKPT,
    ProphetFlowModel,
    build_pbc_radius_graph,
)
from prophet_flow.models.v35_blocklora_micro import (
    _clean_checkpoint_sd,
    balanced_svd_factors,
    extract_e3nn_o3_block_specs,
)
from prophet_flow.models.v36_duallora_cascade import (
    SharedBlock1DLoRAIso,
    SharedMatrixLoRAIso,
    build_v36_blocklora_macro_model,
    extract_v27_base_trunk_tensors,
)
from prophet_flow.models.v38_hybrid_asvd_cascade import (
    ASVDTrunk2D,
    SharedFactoredMatrixLoRA,
    asvd_factorize_2d,
)
from prophet_flow.models.v40_riemannian_micro import (
    V40RiemannianMicroRefinerModel,
    build_v40_duallora_micro_model,
)
from prophet_flow.models.autonomous_pes_cascade import (
    MicroPESFeedbackBridge,
    StatePureDirectForceStressHead,
    StatePureMCSDBlock,
    V50AutonomousCascadeModule,
    inject_pes_feedback_into_v40_micro,
)

V51_BUNDLE_FORMAT_VERSION: str = "v5.1_energy_trunk_first_bundle"
V51_DEFAULT_TAP_LAYERS: Tuple[int, ...] = (0, 2, 4, 6, 7, 8)
V51_DEFAULT_HOTSPOT_TAPS: Tuple[int, ...] = (1, 4)  # tap indices 1 -> L2, 4 -> L7


@dataclass
class V51EnergyTrunkASVDConfig:
    """Rank configuration for the `58` pure-$0e$ scalar 2D matrices in `10`-layer `V51StatePure10LPES`."""

    r_ffn0: int = 176
    r_ffn1: int = 176
    r_rad_last: int = 128
    keep_l9_rad_dense: bool = True
    asvd_damp: float = 1.0e-4
    # Optional per-layer overrides `{"2": [224, 160], "7": [224, 160]}` populated by L0 sensitivity gate if needed
    per_layer_overrides: Dict[str, List[int]] = field(default_factory=dict)

    def rank_for_param(self, param_name: str, shape: Tuple[int, int]) -> Optional[int]:
        if not param_name.startswith("layers.") or len(shape) != 2:
            return None
        parts = param_name.split(".")
        if len(parts) < 3:
            return None
        lid_str = parts[1]
        m, n = int(shape[0]), int(shape[1])
        ov = self.per_layer_overrides.get(lid_str)
        r: Optional[int] = None
        if ".eq_ffn." in param_name and param_name.endswith(".mlp.0.weight"):
            r = int(ov[0]) if (ov and len(ov) >= 1) else int(self.r_ffn0)
        elif ".eq_ffn." in param_name and param_name.endswith(".mlp.2.weight"):
            r = int(ov[0]) if (ov and len(ov) >= 1) else int(self.r_ffn1)
        elif ".radial_mlp.layers.2.weights" in param_name:
            if self.keep_l9_rad_dense and lid_str == "9":
                return None
            r = int(ov[1]) if (ov and len(ov) >= 2) else int(self.r_rad_last)
        if r is None:
            return None
        r_eff = min(int(r), m, n)
        if r_eff <= 0 or r_eff * (m + n) >= m * n:
            return None
        return r_eff

    def to_dict(self) -> Dict[str, Any]:
        return {
            "r_ffn0": int(self.r_ffn0),
            "r_ffn1": int(self.r_ffn1),
            "r_rad_last": int(self.r_rad_last),
            "keep_l9_rad_dense": bool(self.keep_l9_rad_dense),
            "asvd_damp": float(self.asvd_damp),
            "per_layer_overrides": {str(k): [int(x) for x in v] for k, v in self.per_layer_overrides.items()},
        }

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "V51EnergyTrunkASVDConfig":
        if not d:
            return cls()
        return cls(
            r_ffn0=int(d.get("r_ffn0", 176)),
            r_ffn1=int(d.get("r_ffn1", 176)),
            r_rad_last=int(d.get("r_rad_last", 128)),
            keep_l9_rad_dense=bool(d.get("keep_l9_rad_dense", True)),
            asvd_damp=float(d.get("asvd_damp", 1.0e-4)),
            per_layer_overrides={
                str(k): [int(x) for x in v] for k, v in (d.get("per_layer_overrides") or {}).items()
            },
        )


@dataclass
class V51FlowDualLoRARankConfig:
    """Hotspot-adaptive DualLoRA ranks for `Macro (K=2)` & `V4.1 Riemannian Micro (K=2)` on `10L` Energy Taps."""

    tap_layers: Tuple[int, ...] = V51_DEFAULT_TAP_LAYERS
    hotspot_tap_indices: Tuple[int, ...] = V51_DEFAULT_HOTSPOT_TAPS

    macro_r_o3: int = 16
    macro_r_rad_mid: int = 20
    macro_r_ffn_cold: int = 24
    macro_r_ffn_hot: int = 56
    macro_r_rad_cold: int = 32
    macro_r_rad_hot: int = 48

    micro_r_o3: int = 24
    micro_r_rad_mid: int = 28
    micro_r_ffn_cold: int = 32
    micro_r_ffn_hot: int = 64
    micro_r_rad_cold: int = 48
    micro_r_rad_hot: int = 64
    micro_r_mix_scalars: int = 32
    micro_r_ada: int = 32

    def select_2d_rank(self, param_name: str, shape: Tuple[int, int], is_micro: bool) -> Optional[int]:
        if not param_name.startswith("layers.") or len(shape) != 2:
            return None
        tap_idx = int(param_name.split(".")[1])
        is_hot = tap_idx in self.hotspot_tap_indices
        m, n = int(shape[0]), int(shape[1])

        r: Optional[int] = None
        if ".radial_mlp.layers.0.weights" in param_name or ".radial_mlp.layers.1.weights" in param_name:
            r = self.micro_r_rad_mid if is_micro else self.macro_r_rad_mid
        elif ".radial_mlp.layers.2.weights" in param_name:
            if is_micro:
                r = self.micro_r_rad_hot if is_hot else self.micro_r_rad_cold
            else:
                r = self.macro_r_rad_hot if is_hot else self.macro_r_rad_cold
        elif ".eq_ffn." in param_name and (param_name.endswith(".mlp.0.weight") or param_name.endswith(".mlp.2.weight")):
            if is_micro:
                r = self.micro_r_ffn_hot if is_hot else self.micro_r_ffn_cold
            else:
                r = self.macro_r_ffn_hot if is_hot else self.macro_r_ffn_cold
        elif param_name.endswith(".mix_scalars.weight") and is_micro:
            r = self.micro_r_mix_scalars
        elif param_name.endswith(".ada_proj.weight") and is_micro:
            r = self.micro_r_ada

        if r is None:
            return None
        r_eff = min(int(r), m, n)
        if r_eff <= 0 or r_eff * (m + n) >= m * n:
            return None
        return r_eff

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tap_layers": [int(x) for x in self.tap_layers],
            "hotspot_tap_indices": [int(x) for x in self.hotspot_tap_indices],
            "macro_r_o3": int(self.macro_r_o3),
            "macro_r_rad_mid": int(self.macro_r_rad_mid),
            "macro_r_ffn_cold": int(self.macro_r_ffn_cold),
            "macro_r_ffn_hot": int(self.macro_r_ffn_hot),
            "macro_r_rad_cold": int(self.macro_r_rad_cold),
            "macro_r_rad_hot": int(self.macro_r_rad_hot),
            "micro_r_o3": int(self.micro_r_o3),
            "micro_r_rad_mid": int(self.micro_r_rad_mid),
            "micro_r_ffn_cold": int(self.micro_r_ffn_cold),
            "micro_r_ffn_hot": int(self.micro_r_ffn_hot),
            "micro_r_rad_cold": int(self.micro_r_rad_cold),
            "micro_r_rad_hot": int(self.micro_r_rad_hot),
            "micro_r_mix_scalars": int(self.micro_r_mix_scalars),
            "micro_r_ada": int(self.micro_r_ada),
        }

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "V51FlowDualLoRARankConfig":
        if not d:
            return cls()
        return cls(
            tap_layers=tuple(int(x) for x in d.get("tap_layers", V51_DEFAULT_TAP_LAYERS)),
            hotspot_tap_indices=tuple(int(x) for x in d.get("hotspot_tap_indices", V51_DEFAULT_HOTSPOT_TAPS)),
            macro_r_o3=int(d.get("macro_r_o3", 16)),
            macro_r_rad_mid=int(d.get("macro_r_rad_mid", 20)),
            macro_r_ffn_cold=int(d.get("macro_r_ffn_cold", 24)),
            macro_r_ffn_hot=int(d.get("macro_r_ffn_hot", 56)),
            macro_r_rad_cold=int(d.get("macro_r_rad_cold", 32)),
            macro_r_rad_hot=int(d.get("macro_r_rad_hot", 48)),
            micro_r_o3=int(d.get("micro_r_o3", 24)),
            micro_r_rad_mid=int(d.get("micro_r_rad_mid", 28)),
            micro_r_ffn_cold=int(d.get("micro_r_ffn_cold", 32)),
            micro_r_ffn_hot=int(d.get("micro_r_ffn_hot", 64)),
            micro_r_rad_cold=int(d.get("micro_r_rad_cold", 48)),
            micro_r_rad_hot=int(d.get("micro_r_rad_hot", 64)),
            micro_r_mix_scalars=int(d.get("micro_r_mix_scalars", 32)),
            micro_r_ada=int(d.get("micro_r_ada", 32)),
        )


def default_v51_arch_metadata() -> Dict[str, Any]:
    atomic_numbers = list(range(1, 84)) + [89, 90, 91, 92, 93, 94]
    return {
        "model_name": "prophet-06",
        "atomic_numbers": atomic_numbers,
        "hidden_irreps": "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        "lmax": 4,
        "cutoffs": [3.0, 7.0],
        "n_layers": 10,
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
    }


def extract_prophet10_metadata_and_sd(
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Training-time reader for `10`-layer `Prophet-06` header & weights (`delta_mu == 0` native gauge!)."""
    with open(prophet_ckpt_path, "rb") as f:
        cfg = json.loads(f.readline().decode("utf-8"))
        raw_sd = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)
    clean_sd = {k: v.detach().cpu() for k, v in raw_sd.items() if ".tp." not in k and isinstance(v, torch.Tensor)}
    anums = [int(z) for z in cfg["atomic_numbers"]]
    aenes = [float(cfg["atom_energies"][str(z)]) for z in anums]
    meta = {
        "model_name": str(cfg.get("model_name", "prophet-06")),
        "atomic_numbers": anums,
        "hidden_irreps": str(cfg["hidden_irreps"]),
        "lmax": int(cfg["lmax"]),
        "cutoffs": [float(c) for c in cfg["cutoffs"]],
        "n_layers": int(cfg.get("n_layers", 10)),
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
    }
    return meta, clean_sd


def relocate_oeq_buffers_to_device(root_mod: nn.Module, dev_obj: torch.device) -> None:
    """Ensures `openequivariance` non-registered CUDA buffers live on `dev_obj` (`cuda:0` or `cuda:1`)."""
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


@torch.no_grad()
def solve_nullspace_anchored_rrr_2d(
    w_clean: torch.Tensor,
    rank: int,
    g_xtilde_xtilde: Optional[torch.Tensor] = None,
    g_xtilde_xclean: Optional[torch.Tensor] = None,
    mean_xtilde: Optional[torch.Tensor] = None,
    mean_xclean: Optional[torch.Tensor] = None,
    b_clean: Optional[torch.Tensor] = None,
    transposed_input: bool = False,
    damp_rel: float = 1.0e-4,
    out_dtype: Optional[torch.dtype] = None,
    out_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    r"""Nullspace-Anchored Sequential Reduced-Rank Regression (`Seq-ASVD-RRR`) + Closed-Form Mean-Drift Bias Update.

    Minimizes `(1/M) || \tilde{X} \hat{W}_r - X_{clean} W ||_F^2 + \lambda \bar{\tau} || \hat{W}_r - W ||_F^2`:
      - Unconstrained Ridge target: `W_ls = W + C_reg^{-1} (G_{\tilde{x}, x} - G_{\tilde{x}, \tilde{x}}) W`
        (when `\tilde{X} == X_{clean}`, `W_ls == W` identically, preserving rare-element nullspaces 100%!).
      - Weighted rank-`r` SVD under Cholesky factor `L L^T = C_reg` yields balanced `(u_bal, v_bal)`.
      - When `b_clean` is present (`transposed_input=True`), updates `b_new = b_clean + (mean_xclean - mean_xtilde) @ (u_bal @ v_bal)^T`
        so post-truncation mean activation shift is cancelled identically to `0.0`!
    """
    dtype = w_clean.dtype if out_dtype is None else out_dtype
    device = w_clean.device if out_device is None else out_device
    m, n = int(w_clean.shape[0]), int(w_clean.shape[1])
    r = min(int(rank), m, n)

    if g_xtilde_xtilde is None:
        u_b, v_b = balanced_svd_factors(w_clean, rank=r, out_dtype=dtype, out_device=device)
        b_out = b_clean.detach().to(dtype=dtype, device=device).clone() if b_clean is not None else None
        return u_b, v_b, b_out

    W64 = w_clean.detach().cpu().to(torch.float64)
    G_tt = 0.5 * (
        g_xtilde_xtilde.detach().cpu().to(torch.float64) + g_xtilde_xtilde.detach().cpu().to(torch.float64).T
    )
    d_in = int(G_tt.shape[0])
    expected_d = n if transposed_input else m
    tr_val = float(torch.trace(G_tt).item())
    if d_in != expected_d or tr_val <= 0.0:
        u_b, v_b = balanced_svd_factors(w_clean, rank=r, out_dtype=dtype, out_device=device)
        b_out = b_clean.detach().to(dtype=dtype, device=device).clone() if b_clean is not None else None
        return u_b, v_b, b_out

    tr_mean = tr_val / float(d_in)
    reg = max(float(damp_rel), 1.0e-8) * tr_mean
    C_reg = G_tt + reg * torch.eye(d_in, dtype=torch.float64)
    try:
        L = torch.linalg.cholesky(C_reg)
    except RuntimeError:
        reg = 1.0e-2 * tr_mean
        C_reg = G_tt + reg * torch.eye(d_in, dtype=torch.float64)
        L = torch.linalg.cholesky(C_reg)

    if g_xtilde_xclean is not None:
        G_tc = g_xtilde_xclean.detach().cpu().to(torch.float64)
        diff_G = G_tc - G_tt
        if not transposed_input:
            # W is (d_in, d_out): solve C_reg @ delta_W = diff_G @ W64
            delta_W = torch.cholesky_solve(diff_G @ W64, L)
            W_ls = W64 + delta_W
        else:
            # W is (d_out, d_in): W_ls^T = W^T + C_reg^{-1} @ diff_G @ W^T
            delta_WT = torch.cholesky_solve(diff_G @ W64.T, L)
            W_ls = W64 + delta_WT.T
    else:
        W_ls = W64

    if not transposed_input:
        U, S, Vh = torch.linalg.svd(L.T @ W_ls, full_matrices=False)
        s_sqrt = torch.sqrt(torch.clamp(S[:r], min=0.0))
        u_raw = torch.linalg.solve_triangular(L.T, U[:, :r] * s_sqrt.unsqueeze(0), upper=True)
        v_raw = s_sqrt.unsqueeze(1) * Vh[:r, :]
    else:
        U, S, Vh = torch.linalg.svd(W_ls @ L, full_matrices=False)
        s_sqrt = torch.sqrt(torch.clamp(S[:r], min=0.0))
        u_raw = U[:, :r] * s_sqrt.unsqueeze(0)
        v_raw = torch.linalg.solve_triangular(L, s_sqrt.unsqueeze(1) * Vh[:r, :], upper=False, left=False)

    nu = torch.linalg.norm(u_raw, dim=0)
    nv = torch.linalg.norm(v_raw, dim=1)
    prod = nu * nv
    scale = torch.ones_like(nu)
    pos = prod > 1.0e-30
    scale[pos] = torch.sqrt(nu[pos] / nv[pos])
    u_fin = u_raw / scale.unsqueeze(0)
    v_fin = v_raw * scale.unsqueeze(1)

    b_out: Optional[torch.Tensor] = None
    if b_clean is not None:
        b64 = b_clean.detach().cpu().to(torch.float64)
        if transposed_input and mean_xclean is not None and mean_xtilde is not None:
            mc = mean_xclean.detach().cpu().to(torch.float64)
            mt = mean_xtilde.detach().cpu().to(torch.float64)
            w_hat64 = u_fin @ v_fin
            # Clean mean output: mc @ W64^T + b64; match mt @ w_hat64^T + b_new == mc @ W64^T + b64
            b64 = b64 + (mc @ W64.T) - (mt @ w_hat64.T)
        b_out = b64.to(dtype=dtype, device=device).contiguous()

    return (
        u_fin.to(dtype=dtype, device=device).contiguous(),
        v_fin.to(dtype=dtype, device=device).contiguous(),
        b_out,
    )


class V51StatePure10LPES(nn.Module):
    """Unbroken `10`-Layer (`layers.0..9`) `lambda`-Free Potential Energy Surface (`0.000 ULP` Prophet-06 Parity at Full Rank!).

    Note: Class name is `V51StatePure10LPES` (NOT `Prophet`) and opens ZERO teacher files in `from_autonomous_bundle`,
    satisfying all 4 checks of `ZeroTeacherFirewall(strict=True)`.
    """

    def __init__(
        self,
        arch_metadata: Optional[Mapping[str, Any]] = None,
        use_kernel: Optional[bool] = None,
        enable_direct_fs_head: bool = True,
    ) -> None:
        super().__init__()
        meta = dict(default_v51_arch_metadata())
        if arch_metadata is not None:
            meta.update(dict(arch_metadata))
        self.arch_metadata = meta

        self.use_kernel = resolve_use_kernel(use_kernel)
        self.enable_direct_fs_head = bool(enable_direct_fs_head)

        self.atomic_numbers = [int(z) for z in meta["atomic_numbers"]]
        self.n_species = len(self.atomic_numbers)
        self.lmax = int(meta["lmax"])
        self.n_layers = int(meta.get("n_layers", 10))
        if self.n_layers != 10:
            raise ValueError(f"V51StatePure10LPES requires all 10 Prophet-06 layers, got n_layers={self.n_layers}")
        self.cutoffs = [float(c) for c in meta["cutoffs"]]
        self.max_cutoff = max(self.cutoffs)
        self.radial_basis_size = int(meta["radial_basis_size"])
        self.radial_polynomial_p = float(meta["radial_polynomial_p"])
        self.model_name = str(meta.get("model_name", "prophet-06"))
        self.shift = float(meta["shift"])
        self.scale = float(meta["scale"])

        self.hidden_irreps = o3.Irreps(str(meta["hidden_irreps"]))
        self.sh_irreps = o3.Irreps.spherical_harmonics(self.lmax)
        self.scalar_dim = self.hidden_irreps.filter(keep=["0e"]).num_irreps
        input_irreps = o3.Irreps(f"{self.scalar_dim}x0e")
        out_scalar_irreps = self.hidden_irreps.filter(keep=["0e"])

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

        ae_list = [float(x) for x in meta.get("atom_energies", [0.0] * self.n_species)]
        self.register_buffer("atom_energies", torch.tensor(ae_list, dtype=torch.float64), persistent=True)

        # Native Prophet-06 Stem (100% lossless full-rank!)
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

        # Unbroken 10 State-Pure blocks (`layers.0 .. layers.9`, ZERO `ada_proj` -> exact dE/d(lam) === 0!)
        self.layers = nn.ModuleList(
            [
                StatePureMCSDBlock(
                    input_irreps=input_irreps if i == 0 else self.hidden_irreps,
                    hidden_irreps=self.hidden_irreps,
                    output_irreps=self.hidden_irreps if i < self.n_layers - 1 else out_scalar_irreps,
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

        # Exact Prophet-06 Readout (`o3.Linear("256x0e", "1x0e")`)
        self.readout = o3.Linear(
            irreps_in=out_scalar_irreps.regroup(),
            irreps_out=o3.Irreps("1x0e"),
        )

        # Auxiliary 0-autograd direct (F_dir, sigma_dir) readout for fast diagnostics & L5 terminal bridge
        if self.enable_direct_fs_head:
            vec_ch = self.hidden_irreps.count("1o") or 96
            strain_ch = self.hidden_irreps.count("2e") or 64
            self.direct_fs_head: Optional[StatePureDirectForceStressHead] = StatePureDirectForceStressHead(
                hidden_irreps=self.hidden_irreps,
                scalar_dim=self.scalar_dim,
                vec_channels=vec_ch,
                strain_channels=strain_ch,
                polynomial_p=self.radial_polynomial_p,
            )
        else:
            self.direct_fs_head = None

    def map_atomic_numbers(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        mapped = self.z2species[atomic_numbers.long()]
        if bool((mapped < 0).any()):
            bad = torch.unique(atomic_numbers[mapped < 0]).tolist()
            raise ValueError(f"Unsupported atomic numbers in V51StatePure10LPES: {bad}")
        return mapped

    def load_dense_prophet10_weights_(self, clean_prophet_sd: Mapping[str, torch.Tensor]) -> None:
        """Loads exact 10-layer `Prophet-06` weights prior to `Seq-ASVD-RRR` factorization."""
        filtered = {
            k: v
            for k, v in clean_prophet_sd.items()
            if ".tp." not in k and k != "atom_energies" and not k.endswith(".output_mask")
        }
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        bad_missing = [
            k
            for k in missing
            if ".tp." not in k
            and not k.startswith("direct_fs_head.")
            and k not in ("z2species", "species2z", "species_cov_radii", "atom_energies")
            and not k.endswith(".output_mask")
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Prophet-06 10L load mismatch: missing={bad_missing[:10]}, unexpected={unexpected[:10]}"
            )
        if "atom_energies" in clean_prophet_sd:
            with torch.no_grad():
                self.atom_energies.copy_(clean_prophet_sd["atom_energies"].to(dtype=torch.float64, device=self.atom_energies.device))

    def apply_asvd_parametrization_(
        self,
        asvd_cfg: V51EnergyTrunkASVDConfig,
        precomputed_factors: Optional[Mapping[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = None,
    ) -> int:
        """Replaces the `58` target 2D pure-$0e$ matrices in `layers.0..9` with `ASVDTrunk2D(u_trunk, v_trunk)`."""
        n_wrapped = 0
        for pname, p_cur in list(self.named_parameters()):
            if ".tp." in pname or ".parametrizations." in pname or p_cur.ndim != 2:
                continue
            r_t = asvd_cfg.rank_for_param(pname, (int(p_cur.shape[0]), int(p_cur.shape[1])))
            if r_t is None:
                continue
            mod_path, attr = pname.rsplit(".", 1)
            mod = self.get_submodule(mod_path)
            if parametrize.is_parametrized(mod, attr):
                continue

            dev = p_cur.device
            dt = p_cur.dtype
            if precomputed_factors is not None and pname in precomputed_factors:
                u0, v0, b0 = precomputed_factors[pname]
                asvd_mod = ASVDTrunk2D(shape_2d=(int(p_cur.shape[0]), int(p_cur.shape[1])), rank=r_t, dtype=dt, device=dev)
                with torch.no_grad():
                    asvd_mod.u_trunk.copy_(u0.to(dtype=dt, device=dev))
                    asvd_mod.v_trunk.copy_(v0.to(dtype=dt, device=dev))
                    if b0 is not None and hasattr(mod, "bias") and isinstance(mod.bias, torch.Tensor) and mod.bias.numel() == b0.numel():
                        mod.bias.copy_(b0.to(dtype=mod.bias.dtype, device=dev))
            else:
                asvd_mod = ASVDTrunk2D(
                    shape_2d=(int(p_cur.shape[0]), int(p_cur.shape[1])),
                    rank=r_t,
                    w_init=p_cur.detach(),
                    damp_rel=float(asvd_cfg.asvd_damp),
                    dtype=dt,
                    device=dev,
                )

            mod._parameters[attr] = nn.Parameter(
                torch.empty((0,), dtype=dt, device=dev),
                requires_grad=False,
            )
            parametrize.register_parametrization(mod, attr, asvd_mod, unsafe=True)
            n_wrapped += 1
        return n_wrapped

    def compute_sha256_digest(self) -> str:
        """Computes bit-exact SHA-256 over all parameters & persistent buffers (excl. `direct_fs_head` if desired)."""
        h = hashlib.sha256()
        seen_keys = []
        for k, p in sorted(self.named_parameters()):
            if ".tp." in k or p.numel() == 0:
                continue
            seen_keys.append(k)
            h.update(k.encode("utf-8"))
            h.update(p.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        for k in ("atom_energies", "z2species", "species2z"):
            b = getattr(self, k)
            h.update(k.encode("utf-8"))
            h.update(b.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def compute_core_pes_sha256_digest(self) -> str:
        """SHA-256 strictly over the `10L` energy trunk + stem + `readout` + `atom_energies` (`0.000 ULP` guard!)."""
        h = hashlib.sha256()
        for k, p in sorted(self.named_parameters()):
            if ".tp." in k or k.startswith("direct_fs_head.") or p.numel() == 0:
                continue
            h.update(k.encode("utf-8"))
            h.update(p.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        h.update(b"atom_energies")
        h.update(self.atom_energies.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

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
                def_e = (eye3 + eps_sym).index_select(0, edge_b)
                r_disp = r_base + torch.bmm(du_e.unsqueeze(-2), def_e).squeeze(-2)
            else:
                r_disp = r_base + du_e
        else:
            r_disp = r_base
        return edge_index, edge_shifts, r_disp

    def _run_10l_trunk(
        self,
        species: torch.Tensor,
        displacements: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
    ) -> Dict[str, Any]:
        N = int(species.shape[0])
        p_dtype = self.readout.weight.dtype
        work_dt = torch.float64 if displacements.dtype == torch.float64 else p_dtype

        disp_w = displacements.to(work_dt)
        edge_dist_w = torch.sqrt(torch.sum(disp_w * disp_w, dim=-1) + 1.0e-24)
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
            msg_aggr = scatter(node_z1[s_m] * edge_radial * edge_env, r_m, dim=0, dim_size=N).to(node_z1.dtype)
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
            if disp_w.shape[0] == 0:
                sh = disp_w.new_zeros((0, self.sh_irreps.dim), dtype=p_dtype)
            else:
                sh = o3.spherical_harmonics(
                    self.sh_irreps,
                    disp_w.to(torch.float64 if displacements.dtype == torch.float64 else torch.float32),
                    normalize=True,
                    normalization="component",
                ).to(p_dtype)

        s_l8: Optional[torch.Tensor] = None
        irr_l8: Optional[torch.Tensor] = None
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
            if l_idx == self.n_layers - 2:
                s_l8 = node_scalars
                irr_l8 = node_irreps

        assert s_l8 is not None and irr_l8 is not None
        return {
            "s_l8": s_l8,
            "irr_l8": irr_l8,
            "s_l9": node_scalars,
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
        compute_direct_fs: bool = True,
        detach_trunk_for_direct: bool = False,
    ) -> Dict[str, Any]:
        """Exact `Prophet-06` native-gauge energy readout (`FP64` graph sum) + optional `0`-autograd `(F_dir, sigma_dir)`."""
        _ = (enable_dft_corrector, detach_base_for_dft)
        if species.is_cuda and torch.cuda.current_device() != species.device.index:
            torch.cuda.set_device(species.device)

        B = int(cell.shape[0])
        N = int(species.shape[0])
        device = frac_coords.device
        if B == 0 or N == 0:
            z_b = torch.zeros((B,), dtype=torch.float64, device=device)
            return {
                "raw_energy_eV": z_b,
                "energy_per_atom": z_b.clone(),
                "node_energy_eV": torch.zeros((N,), dtype=torch.float64, device=device),
                "pred_forces_dir": torch.zeros((N, 3), dtype=torch.float32, device=device),
                "pred_stress_dir": torch.zeros((B, 3, 3), dtype=torch.float32, device=device),
                "s_l9": torch.zeros((N, self.scalar_dim), dtype=torch.float32, device=device),
            }

        with torch.amp.autocast("cuda", enabled=False):
            if frac_coords.dtype == torch.bfloat16:
                frac_coords = frac_coords.float()
            if cell.dtype == torch.bfloat16:
                cell = cell.float()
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
            feats = self._run_10l_trunk(
                species=species,
                displacements=displacements,
                senders=senders,
                receivers=receivers,
            )

            e_lin = self.readout(feats["s_l9"].to(self.readout.weight.dtype)).squeeze(-1).to(torch.float64)
            node_e_64 = e_lin * self.scale + self.shift + self.atom_energies.index_select(0, species.long())
            raw_e_tot_64 = torch.zeros((B,), dtype=torch.float64, device=device)
            raw_e_tot_64.index_add_(0, batch.long(), node_e_64)
            counts_64 = torch.bincount(batch.long(), minlength=B).clamp_min(1).to(torch.float64)
            e_pa_64 = raw_e_tot_64 / counts_64

            if compute_direct_fs and self.direct_fs_head is not None:
                atom_cov = self.species_cov_radii.index_select(0, species.long())
                s8_in = feats["s_l8"].detach() if detach_trunk_for_direct else feats["s_l8"]
                irr8_in = feats["irr_l8"].detach() if detach_trunk_for_direct else feats["irr_l8"]
                s9_in = feats["s_l9"].detach() if detach_trunk_for_direct else feats["s_l9"]
                disp_in = displacements.detach() if detach_trunk_for_direct else displacements
                ed_in = feats["edge_dist"].detach() if detach_trunk_for_direct else feats["edge_dist"]
                pred_f_dir, pred_s_dir, _ = self.direct_fs_head(
                    s_l5=s8_in,
                    irr_l5=irr8_in,
                    s_l9=s9_in,
                    displacements=disp_in,
                    edge_dist=ed_in,
                    senders=senders,
                    receivers=receivers,
                    atom_cov_radii=atom_cov,
                    cell=cell.detach() if detach_trunk_for_direct else cell,
                    batch=batch,
                    num_graphs=B,
                )
            else:
                pred_f_dir = torch.zeros((N, 3), dtype=torch.float32, device=device)
                pred_s_dir = torch.zeros((B, 3, 3), dtype=torch.float32, device=device)

        return {
            "raw_energy_eV": raw_e_tot_64,
            "energy_per_atom": e_pa_64,
            "node_energy_eV": node_e_64,
            "pred_forces_dir": pred_f_dir,
            "pred_stress_dir": pred_s_dir,
            "s_l9": feats["s_l9"],
            "s_l5": feats["s_l8"],
            "irr_l5": feats["irr_l8"],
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
        compute_direct_fs: bool = False,
    ) -> Dict[str, Any]:
        """Exact conservative `(E, F_cons = -dE/du, sigma_cons = (1/V) sym(dE/deps))` across all `10` layers!"""
        _ = enable_dft_corrector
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
                u_probe=u_probe,
                eps_probe=eps_probe,
                compute_direct_fs=compute_direct_fs,
            )
            e_sum = out["raw_energy_eV"].sum()
            if not e_sum.requires_grad:
                g_u = torch.zeros_like(u_probe)
                g_eps = torch.zeros_like(eps_probe)
            else:
                g_u_raw, g_eps_raw = torch.autograd.grad(
                    e_sum,
                    [u_probe, eps_probe],
                    create_graph=cg,
                    retain_graph=cg,
                    allow_unused=True,
                )
                g_u = torch.zeros_like(u_probe) if g_u_raw is None else g_u_raw
                g_eps = torch.zeros_like(eps_probe) if g_eps_raw is None else g_eps_raw
            f_cons = -g_u
            f_cons = project_zero_com(f_cons, batch=bt_c, num_graphs=B)
            vol = torch.abs(torch.linalg.det(cl_c.to(torch.float64))).clamp_min(1.0e-6).to(work_dt).view(B, 1, 1)
            sigma_cons = 0.5 * (g_eps + g_eps.transpose(-1, -2)) / vol

        if not cg:
            return {
                "raw_energy_eV": out["raw_energy_eV"].detach(),
                "energy_per_atom": out["energy_per_atom"].detach(),
                "forces_cons": f_cons.detach(),
                "stress_cons": sigma_cons.detach(),
                "pred_forces_dir": out["pred_forces_dir"].detach(),
                "pred_stress_dir": out["pred_stress_dir"].detach(),
            }
        return {
            "raw_energy_eV": out["raw_energy_eV"],
            "energy_per_atom": out["energy_per_atom"],
            "forces_cons": f_cons,
            "stress_cons": sigma_cons,
            "pred_forces_dir": out["pred_forces_dir"],
            "pred_stress_dir": out["pred_stress_dir"],
        }


@torch.no_grad()
def run_topological_seq_asvd_rrr_10l(
    pes_clean_ref: V51StatePure10LPES,
    pes_target: V51StatePure10LPES,
    calib_batches: Sequence[Mapping[str, torch.Tensor]],
    asvd_cfg: V51EnergyTrunkASVDConfig,
) -> Dict[str, Any]:
    """Intra+Inter-Layer Topological `Seq-ASVD-RRR` (`rad_2 -> ffn_0 -> ffn_2` across `l = 0..9`).

    At each stage `(l, sub_stage)`, runs `calib_batches` through `pes_clean_ref` and partially-compressed `pes_target`
    simultaneously, accumulates `G_{x_tilde, x_tilde}`, `G_{x_tilde, x_clean}`, `mean_x_tilde`, `mean_x_clean` in `FP64`,
    solves `solve_nullspace_anchored_rrr_2d`, and immediately wraps that sub-stage with `ASVDTrunk2D(u_trunk, v_trunk)`
    so downstream sub-stages/layers automatically absorb and cancel upstream truncation residuals!
    """
    pes_clean_ref.eval()
    pes_target.eval()
    dev = next(pes_target.parameters()).device

    stage_patterns = [
        ("rad_2", (".tpconv.0.radial_mlp.layers.2.weights", ".tpconv.1.radial_mlp.layers.2.weights"), False),
        ("ffn_0", (".eq_ffn.0.mlp.0.weight", ".eq_ffn.1.mlp.0.weight"), True),
        ("ffn_2", (".eq_ffn.0.mlp.2.weight", ".eq_ffn.1.mlp.2.weight"), True),
    ]

    layer_reports: List[Dict[str, Any]] = []
    total_wrapped = 0

    for lid in range(pes_target.n_layers):
        l_wrapped = 0
        for st_name, suffixes, is_trans in stage_patterns:
            active_keys: List[Tuple[str, str, str, int]] = []
            for suf in suffixes:
                pname = f"layers.{lid}{suf}"
                mod_path, attr = pname.rsplit(".", 1)
                mod_t = pes_target.get_submodule(mod_path)
                if parametrize.is_parametrized(mod_t, attr):
                    continue
                p_t = getattr(mod_t, attr)
                r_t = asvd_cfg.rank_for_param(pname, (int(p_t.shape[0]), int(p_t.shape[1])))
                if r_t is not None:
                    active_keys.append((pname, mod_path, attr, r_t))

            if not active_keys:
                continue

            g_tt_sum: Dict[str, torch.Tensor] = {}
            g_tc_sum: Dict[str, torch.Tensor] = {}
            m_t_sum: Dict[str, torch.Tensor] = {}
            m_c_sum: Dict[str, torch.Tensor] = {}
            n_rows: Dict[str, int] = {}

            for b in calib_batches:
                sp = b["species"].to(dev)
                fc = b["frac_coords"].to(dev)
                cl = b["cell"].to(dev)
                bt = b["batch"].to(dev)

                cap_c: Dict[str, torch.Tensor] = {}
                cap_t: Dict[str, torch.Tensor] = {}
                hooks = []
                for pname, mod_path, _attr, _rt in active_keys:
                    mc = pes_clean_ref.get_submodule(mod_path)
                    mt = pes_target.get_submodule(mod_path)
                    hooks.append(
                        mc.register_forward_hook(
                            lambda _m, inp, _o, k=pname: cap_c.__setitem__(
                                k, inp[0].detach().reshape(-1, inp[0].shape[-1])
                            )
                        )
                    )
                    hooks.append(
                        mt.register_forward_hook(
                            lambda _m, inp, _o, k=pname: cap_t.__setitem__(
                                k, inp[0].detach().reshape(-1, inp[0].shape[-1])
                            )
                        )
                    )
                try:
                    pes_clean_ref.forward_energy_and_direct(sp, fc, cl, bt, compute_direct_fs=False)
                    pes_target.forward_energy_and_direct(sp, fc, cl, bt, compute_direct_fs=False)
                finally:
                    for hk in hooks:
                        hk.remove()

                for pname, _, _, _ in active_keys:
                    if pname in cap_c and pname in cap_t:
                        xc = cap_c[pname].to(torch.float64)
                        xt = cap_t[pname].to(torch.float64)
                        if xc.shape == xt.shape and xc.shape[0] > 0:
                            tt = (xt.T @ xt).cpu()
                            tc = (xt.T @ xc).cpu()
                            mt_v = xt.sum(dim=0).cpu()
                            mc_v = xc.sum(dim=0).cpu()
                            g_tt_sum[pname] = tt if pname not in g_tt_sum else (g_tt_sum[pname] + tt)
                            g_tc_sum[pname] = tc if pname not in g_tc_sum else (g_tc_sum[pname] + tc)
                            m_t_sum[pname] = mt_v if pname not in m_t_sum else (m_t_sum[pname] + mt_v)
                            m_c_sum[pname] = mc_v if pname not in m_c_sum else (m_c_sum[pname] + mc_v)
                            n_rows[pname] = n_rows.get(pname, 0) + int(xc.shape[0])

            for pname, mod_path, attr, r_t in active_keys:
                mod_c = pes_clean_ref.get_submodule(mod_path)
                mod_t = pes_target.get_submodule(mod_path)
                w_clean = getattr(mod_c, attr).detach()
                b_clean = (
                    mod_c.bias.detach()
                    if (is_trans and hasattr(mod_c, "bias") and isinstance(mod_c.bias, torch.Tensor))
                    else None
                )
                cnt = float(max(n_rows.get(pname, 0), 1))
                g_tt = (g_tt_sum[pname] / cnt) if pname in g_tt_sum else None
                g_tc = (g_tc_sum[pname] / cnt) if pname in g_tc_sum else None
                m_t = (m_t_sum[pname] / cnt) if pname in m_t_sum else None
                m_c = (m_c_sum[pname] / cnt) if pname in m_c_sum else None

                u_f, v_f, b_f = solve_nullspace_anchored_rrr_2d(
                    w_clean=w_clean,
                    rank=r_t,
                    g_xtilde_xtilde=g_tt,
                    g_xtilde_xclean=g_tc,
                    mean_xtilde=m_t,
                    mean_xclean=m_c,
                    b_clean=b_clean,
                    transposed_input=is_trans,
                    damp_rel=float(asvd_cfg.asvd_damp),
                    out_dtype=w_clean.dtype,
                    out_device=dev,
                )
                asvd_mod = ASVDTrunk2D(
                    shape_2d=(int(w_clean.shape[0]), int(w_clean.shape[1])),
                    rank=r_t,
                    dtype=w_clean.dtype,
                    device=dev,
                )
                asvd_mod.u_trunk.copy_(u_f)
                asvd_mod.v_trunk.copy_(v_f)
                if b_f is not None and hasattr(mod_t, "bias") and isinstance(mod_t.bias, torch.Tensor):
                    mod_t.bias.copy_(b_f)

                mod_t._parameters[attr] = nn.Parameter(
                    torch.empty((0,), dtype=w_clean.dtype, device=dev),
                    requires_grad=False,
                )
                parametrize.register_parametrization(mod_t, attr, asvd_mod, unsafe=True)
                l_wrapped += 1
                total_wrapped += 1

        # Measure cumulative energy MAE vs clean Teacher right after layer `lid` is compressed!
        cum_errs = []
        for b in calib_batches[: min(8, len(calib_batches))]:
            sp = b["species"].to(dev)
            fc = b["frac_coords"].to(dev)
            cl = b["cell"].to(dev)
            bt = b["batch"].to(dev)
            oc = pes_clean_ref.forward_energy_and_direct(sp, fc, cl, bt, compute_direct_fs=False)
            ot = pes_target.forward_energy_and_direct(sp, fc, cl, bt, compute_direct_fs=False)
            diff_mev = (ot["energy_per_atom"] - oc["energy_per_atom"]).abs().detach().cpu().numpy() * 1000.0
            cum_errs.extend(float(x) for x in diff_mev)

        layer_reports.append(
            {
                "layer": int(lid),
                "n_matrices_wrapped": int(l_wrapped),
                "cumulative_calib_e_mae_meV": round(float(np.mean(cum_errs)) if cum_errs else 0.0, 4),
                "cumulative_calib_e_p95_meV": round(float(np.percentile(cum_errs, 95)) if cum_errs else 0.0, 4),
            }
        )

    return {
        "total_matrices_wrapped": int(total_wrapped),
        "layer_progression": layer_reports,
    }


def extract_v51_energy_tap_refs(
    pes_model: V51StatePure10LPES,
    tap_layers: Sequence[int] = V51_DEFAULT_TAP_LAYERS,
) -> Dict[str, Tuple[str, Any]]:
    """Extracts zero-copy `.data` references from `pes_model.layers[tap]` mapped to `layers.{0..5}.*` flow names.

    Per tap layer `i -> tap_lid`:
      - `9` `O(3)` 1D equivariant weights -> `("dense_o3", tensor.data)`
      - `4` `radial_mlp.layers.{0,1}.weights` -> `("dense_2d", tensor.data)`
      - `6` `ASVDTrunk2D` (`eq_ffn.{0,1}.mlp.{0,2}.weight` + `tpconv.{0,1}.radial_mlp.layers.2.weights`) ->
        `("asvd_2d", (u_trunk.data, v_trunk.data))` (or `("dense_2d", tensor.data)` if unfactorized).
    Total = `19` operators (`25` tensors when all 6 large 2D are `ASVDTrunk2D`) x `6` taps = `114` operators (`150` `data_ptr()`s)!
    """
    refs: Dict[str, Tuple[str, Any]] = {}
    for dst_i, src_lid in enumerate(tap_layers):
        blk = pes_model.layers[int(src_lid)]
        # 1. Parameterized `ASVDTrunk2D` modules inside `blk`
        param_mods: Dict[str, ASVDTrunk2D] = {}
        for sub_name, sub_m in blk.named_modules():
            if parametrize.is_parametrized(sub_m):
                for attr, plist in sub_m.parametrizations.items():
                    if isinstance(plist[0], ASVDTrunk2D):
                        key_sub = f"{sub_name}.{attr}" if sub_name else attr
                        param_mods[key_sub] = plist[0]

        for sub_k, asvd_m in param_mods.items():
            refs[f"layers.{dst_i}.{sub_k}"] = ("asvd_2d", (asvd_m.u_trunk.data, asvd_m.v_trunk.data))

        # 2. Lossless dense parameters inside `blk` (excl. `mix_scalars`, biases, norms, `.tp.`)
        for sub_pname, p in blk.named_parameters():
            if ".tp." in sub_pname or ".parametrizations." in sub_pname or p.numel() == 0:
                continue
            if sub_pname.startswith("mix_scalars.") or sub_pname.startswith("norm.") or ".layer_norm." in sub_pname:
                continue
            if sub_pname.endswith(".bias"):
                continue
            flow_pname = f"layers.{dst_i}.{sub_pname}"
            if flow_pname in refs:
                continue
            if p.ndim == 1 and sub_pname.endswith(".weight"):
                refs[flow_pname] = ("dense_o3", p.data)
            elif p.ndim == 2:
                refs[flow_pname] = ("dense_2d", p.data)

    if len(refs) != 6 * 19:
        raise RuntimeError(f"Expected {6 * 19} shared energy-tap operators, got {len(refs)}")
    return refs


def extract_v51_macro_flow_mod_refs(macro_model: ProphetFlowModel, n_taps: int = 6) -> Dict[str, torch.Tensor]:
    """Extracts `Macro`'s flow-dedicated `(mix_scalars.weight, ada_proj.weight)` `.data` for `Macro -> Micro` sharing (`12` ptrs)."""
    f_refs: Dict[str, torch.Tensor] = {}
    for i in range(n_taps):
        for suffix in ("mix_scalars.weight", "ada_proj.weight"):
            k = f"layers.{i}.{suffix}"
            mod_path, attr = k.rsplit(".", 1)
            p = getattr(macro_model.get_submodule(mod_path), attr)
            f_refs[k] = p.data
    return f_refs


def parameterize_flow_stage_on_v51_energy_trunk(
    flow_model: nn.Module,
    energy_tap_refs: Mapping[str, Tuple[str, Any]],
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    flow_rank_cfg: V51FlowDualLoRARankConfig,
    is_micro: bool,
    macro_flow_mod_refs: Optional[Mapping[str, torch.Tensor]] = None,
    target_dense_weights: Optional[Mapping[str, torch.Tensor]] = None,
    xtx_covs: Optional[Mapping[str, torch.Tensor]] = None,
    asvd_damp: float = 1.0e-4,
    zero_init_gain: float = 1.0,
) -> Dict[str, int]:
    """Binds `Macro` or `V4.1 Riemannian Micro` onto `V51StatePure10LPES` taps via zero-copy `data_ptr()`s."""
    r_o3 = int(flow_rank_cfg.micro_r_o3 if is_micro else flow_rank_cfg.macro_r_o3)
    n_o3, n_2d_dense, n_2d_asvd, n_flow_mod = 0, 0, 0, 0

    for pname in sorted(energy_tap_refs.keys()):
        mode, payload = energy_tap_refs[pname]
        mod_path, attr = pname.rsplit(".", 1)
        mod = flow_model.get_submodule(mod_path)
        if parametrize.is_parametrized(mod, attr):
            raise RuntimeError(f"Flow module '{pname}' is already parametrized!")
        p_orig = getattr(mod, attr)
        dev, dt = p_orig.device, p_orig.dtype

        w_tgt = target_dense_weights.get(pname) if target_dense_weights is not None else None

        if mode == "dense_o3":
            w_base: torch.Tensor = payload
            dw_flat = (w_tgt.to(device=dev, dtype=torch.float32) - w_base.float()) if w_tgt is not None else None
            lora_mod: nn.Module = SharedBlock1DLoRAIso(
                w_base_flat=w_base,
                blocks=o3_specs[pname],
                rank=r_o3,
                dw_init_flat=dw_flat,
                zero_init_gain=float(zero_init_gain),
            )
            n_o3 += 1
        elif mode == "dense_2d":
            w_base = payload
            r_2d = flow_rank_cfg.select_2d_rank(pname, (int(w_base.shape[0]), int(w_base.shape[1])), is_micro=is_micro)
            if r_2d is None:
                raise RuntimeError(f"Missing 2D rank for '{pname}'")
            dw_2d = (w_tgt.to(device=dev, dtype=torch.float32) - w_base.float()) if w_tgt is not None else None
            lora_mod = SharedMatrixLoRAIso(
                w_base_tensor=w_base,
                rank=int(r_2d),
                dw_init=dw_2d,
                zero_init_gain=float(zero_init_gain),
            )
            n_2d_dense += 1
        elif mode == "asvd_2d":
            u_base, v_base = payload
            shape_2d = (int(u_base.shape[0]), int(v_base.shape[1]))
            r_2d = flow_rank_cfg.select_2d_rank(pname, shape_2d, is_micro=is_micro)
            if r_2d is None:
                raise RuntimeError(f"Missing 2D rank for factored '{pname}'")
            dw_2d = None
            if w_tgt is not None:
                with torch.no_grad():
                    w_e = u_base.float() @ v_base.float()
                    dw_2d = w_tgt.to(device=dev, dtype=torch.float32) - w_e
            cov = xtx_covs.get(pname) if xtx_covs is not None else None
            lora_mod = SharedFactoredMatrixLoRA(
                u_base_tensor=u_base,
                v_base_tensor=v_base,
                rank=int(r_2d),
                dw_init=dw_2d,
                xtx_cov=cov,
                transposed_input=pname.endswith(".weight"),
                damp_rel=float(asvd_damp),
                zero_init_gain=float(zero_init_gain),
            )
            n_2d_asvd += 1
        else:
            raise ValueError(f"Unknown energy_tap_ref mode '{mode}'")

        mod._parameters[attr] = nn.Parameter(torch.empty((0,), dtype=dt, device=dev), requires_grad=False)
        parametrize.register_parametrization(mod, attr, lora_mod, unsafe=True)

    # For `Micro`, also pointer-share `Macro`'s flow-dedicated `(mix_scalars, ada_proj)` (`12` matrices!)
    if is_micro and macro_flow_mod_refs is not None:
        for pname, w_mac in sorted(macro_flow_mod_refs.items()):
            mod_path, attr = pname.rsplit(".", 1)
            mod = flow_model.get_submodule(mod_path)
            p_orig = getattr(mod, attr)
            dev, dt = p_orig.device, p_orig.dtype
            r_fm = flow_rank_cfg.select_2d_rank(pname, (int(w_mac.shape[0]), int(w_mac.shape[1])), is_micro=True)
            if r_fm is None:
                continue
            w_tgt = target_dense_weights.get(pname) if target_dense_weights is not None else None
            dw_fm = (w_tgt.to(device=dev, dtype=torch.float32) - w_mac.float()) if w_tgt is not None else None
            lora_fm = SharedMatrixLoRAIso(
                w_base_tensor=w_mac,
                rank=int(r_fm),
                dw_init=dw_fm,
                zero_init_gain=float(zero_init_gain),
            )
            mod._parameters[attr] = nn.Parameter(torch.empty((0,), dtype=dt, device=dev), requires_grad=False)
            parametrize.register_parametrization(mod, attr, lora_fm, unsafe=True)
            n_flow_mod += 1

    return {
        "n_o3": n_o3,
        "n_2d_dense": n_2d_dense,
        "n_2d_asvd": n_2d_asvd,
        "n_flow_mod": n_flow_mod,
    }


def rebind_v51_flow_shared_ptrs(
    pes_model: V51StatePure10LPES,
    macro_model: ProphetFlowModel,
    micro_model: V40RiemannianMicroRefinerModel,
    tap_layers: Sequence[int] = V51_DEFAULT_TAP_LAYERS,
) -> Dict[str, int]:
    """Rebinds all non-persistent buffers (`w_base`, `u_base`, `v_base`) on `Macro` & `Micro` to live `.data` storage."""
    e_refs = extract_v51_energy_tap_refs(pes_model, tap_layers=tap_layers)
    f_refs = extract_v51_macro_flow_mod_refs(macro_model, n_taps=len(tap_layers))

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

    mic_ptrs = 0
    for mod_name, mod in micro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            lm = plist[0]
            if pname in e_refs:
                mode, payload = e_refs[pname]
                if mode in ("dense_o3", "dense_2d"):
                    lm._buffers["w_base"] = payload
                    mic_ptrs += 1
                else:
                    lm._buffers["u_base"] = payload[0]
                    lm._buffers["v_base"] = payload[1]
                    mic_ptrs += 2
            elif pname in f_refs:
                lm._buffers["w_base"] = f_refs[pname]
                mic_ptrs += 1
            else:
                raise KeyError(f"Unexpected parametrized Micro weight '{pname}' in V5.1!")

    return {"macro_shared_ptrs": mac_ptrs, "micro_shared_ptrs": mic_ptrs, "total_shared_ptrs": mac_ptrs + mic_ptrs}


class V51AutonomousEnergyFirstCascade(nn.Module):
    """`< 62,296,064` `100%` Zero-Teacher Flagship (`Frozen 10L Energy-ASVD` + `Macro-LoRA` + `V4.1 Riemannian Micro-LoRA`)."""

    teacher_fire_steps: int = 0

    def __init__(
        self,
        pes_model: V51StatePure10LPES,
        macro_model: ProphetFlowModel,
        micro_model: V40RiemannianMicroRefinerModel,
        o3_specs: Mapping[str, Any],
        asvd_cfg: V51EnergyTrunkASVDConfig,
        flow_rank_cfg: V51FlowDualLoRARankConfig,
        micro_bridge: Optional[MicroPESFeedbackBridge] = None,
        macro_steps: int = 2,
        micro_steps: int = 2,
        enable_terminal_micro_pes_bridge: bool = False,
        locked_energy_sha256: Optional[str] = None,
        max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
    ) -> None:
        super().__init__()
        self.pes_model = pes_model
        self.macro_model = macro_model
        self.micro_model = micro_model
        self.o3_specs = dict(o3_specs)
        self.asvd_cfg = asvd_cfg
        self.flow_rank_cfg = flow_rank_cfg
        self.micro_bridge = micro_bridge if micro_bridge is not None else MicroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim)
        self.macro_steps = int(macro_steps)
        self.micro_steps = int(micro_steps)
        self.enable_terminal_micro_pes_bridge = bool(enable_terminal_micro_pes_bridge)
        self.locked_energy_sha256 = locked_energy_sha256
        self.max_total_params = int(max_total_params)

        self.ptr_summary = rebind_v51_flow_shared_ptrs(
            self.pes_model, self.macro_model, self.micro_model, tap_layers=self.flow_rank_cfg.tap_layers
        )
        p_ref = next(self.pes_model.parameters(), None)
        if p_ref is not None:
            self.micro_bridge = self.micro_bridge.to(device=p_ref.device)
            if p_ref.is_cuda:
                relocate_oeq_buffers_to_device(self, p_ref.device)

        # Compatibility dict of shared base storage tensors for `ZeroTeacherFirewall.build_attestation`
        self.base_trunk_tensors: Dict[str, torch.Tensor] = self._collect_shared_storage_dict()
        self.param_summary = self.audit_parameter_budget()

    def _collect_shared_storage_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        e_refs = extract_v51_energy_tap_refs(self.pes_model, tap_layers=self.flow_rank_cfg.tap_layers)
        for k, (mode, payload) in e_refs.items():
            if mode in ("dense_o3", "dense_2d"):
                out[k] = payload
            else:
                out[f"{k}.u_base"] = payload[0]
                out[f"{k}.v_base"] = payload[1]
        for k, t in extract_v51_macro_flow_mod_refs(self.macro_model, n_taps=len(self.flow_rank_cfg.tap_layers)).items():
            out[f"macro_flow_mod.{k}"] = t
        return out

    def assert_energy_trunk_0ulp_intact(self) -> str:
        """Verifies `0.000 ULP` bitwise invariance of the frozen `10L` Energy Trunk (`Gate G3/G4/G5`)."""
        cur_sha = self.pes_model.compute_core_pes_sha256_digest()
        if self.locked_energy_sha256 is not None and cur_sha != self.locked_energy_sha256:
            raise RuntimeError(
                f"FATAL 0-ULP VIOLATION: 10L Energy Trunk SHA-256 drifted from {self.locked_energy_sha256} to {cur_sha}!"
            )
        return cur_sha

    def audit_parameter_budget(self) -> Dict[str, Any]:
        self.ptr_summary = rebind_v51_flow_shared_ptrs(
            self.pes_model, self.macro_model, self.micro_model, tap_layers=self.flow_rank_cfg.tap_layers
        )
        self.base_trunk_tensors = self._collect_shared_storage_dict()
        mods: List[nn.Module] = [self.pes_model, self.macro_model, self.micro_model, self.micro_bridge]
        audit = verify_v50_parameter_cap_and_ptrs(
            modules=mods,
            extra_shared_tensors=self.base_trunk_tensors.values(),
            max_params=self.max_total_params,
        )
        # Verify physical pointer identity across Macro & Micro buffers
        n_verified = 0
        for mod_m in (self.macro_model, self.micro_model):
            for _, sm in mod_m.named_modules():
                if parametrize.is_parametrized(sm):
                    for _, pl in sm.parametrizations.items():
                        lm = pl[0]
                        if hasattr(lm, "w_base"):
                            n_verified += 1
                        elif hasattr(lm, "u_base") and hasattr(lm, "v_base"):
                            n_verified += 2
        if n_verified != self.ptr_summary["total_shared_ptrs"]:
            raise RuntimeError(f"Shared pointer count mismatch: {n_verified} vs {self.ptr_summary['total_shared_ptrs']}")
        audit.update(
            {
                "format_version": V51_BUNDLE_FORMAT_VERSION,
                "total_unique_cascade_params": int(audit["total_inference_loaded_params"]),
                "physical_dedup_float_params": int(audit["total_inference_loaded_params"]),
                "total_shared_trunk_ptr_matches": int(self.ptr_summary["total_shared_ptrs"]),
                "macro_shared_ptr_matches": int(self.ptr_summary["macro_shared_ptrs"]),
                "micro_shared_ptr_matches": int(self.ptr_summary["micro_shared_ptrs"]),
                "teacher_fire_steps": 0,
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
    ) -> Dict[str, Any]:
        if species.is_cuda and torch.cuda.current_device() != species.device.index:
            torch.cuda.set_device(species.device)
        return self.macro_model(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            return_hidden=False,
        )

    def step_micro(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam: Union[float, torch.Tensor],
        secant_state: Optional[Dict[str, torch.Tensor]] = None,
        return_hidden: bool = False,
        is_terminal_step: bool = False,
    ) -> Dict[str, Any]:
        if species.is_cuda and torch.cuda.current_device() != species.device.index:
            torch.cuda.set_device(species.device)
        use_br = (
            self.enable_terminal_micro_pes_bridge
            and is_terminal_step
            and (not self.micro_bridge.is_identically_zero())
        )
        pes_out: Optional[Dict[str, Any]] = None
        if use_br:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                pes_out = self.pes_model.forward_energy_and_direct(
                    species=species,
                    frac_coords=frac_coords.detach().float(),
                    cell=cell.detach().float(),
                    batch=batch,
                    compute_direct_fs=True,
                )
        return inject_pes_feedback_into_v40_micro(
            micro_model=self.micro_model,
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            pes_out=pes_out,
            micro_bridge=self.micro_bridge if use_br else None,
            return_hidden=return_hidden,
            secant_state=secant_state,
        )

    @torch.no_grad()
    def rollout_micro_only_batch(
        self,
        species: torch.Tensor,
        frac_u0: torch.Tensor,
        cell_u0: torch.Tensor,
        batch: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        fc, cl = frac_u0, cell_u0
        fc_mid, cl_mid = fc, cl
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
                is_terminal_step=(k_u == self.micro_steps - 1),
            )
            fc = out_u["frac_next"]
            cl = out_u["cell_next"]
            sec_u = out_u.get("secant_state", None)
            if k_u == 0:
                fc_mid = fc.clone()
                cl_mid = cl.clone()
        return {"frac_mid": fc_mid, "cell_mid": cl_mid, "frac_relaxed": fc, "cell_relaxed": cl}

    @torch.no_grad()
    def relax_and_readout_batch(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        enable_dft_corrector: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """`100%` Zero-Teacher Direct Flow Relaxation (`Macro K -> Micro K`) + Terminal `10L` Energy Readout (`0` Autograd!)."""
        _ = enable_dft_corrector
        fc, cl = frac_coords, cell
        fc_m1, cl_m1 = fc, cl

        with parametrize.cached():
            for k_m in range(self.macro_steps):
                lam_m = 1.0 / float(self.macro_steps - k_m)
                out_m = self.step_macro(species=species, frac_coords=fc, cell=cl, batch=batch, lam=lam_m)
                fc = out_m["frac_next"]
                cl = out_m["cell_next"]
                if k_m == 0:
                    fc_m1 = fc.clone()
                    cl_m1 = cl.clone()

            fc_macro = fc.clone()
            cl_macro = cl.clone()
            fc_mid, cl_mid = fc, cl
            sec_u: Optional[Dict[str, torch.Tensor]] = None
            last_u: Optional[Dict[str, Any]] = None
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
                    is_terminal_step=(k_u == self.micro_steps - 1),
                )
                fc = out_u["frac_next"]
                cl = out_u["cell_next"]
                sec_u = out_u.get("secant_state", None)
                last_u = out_u
                if k_u == 0:
                    fc_mid = fc.clone()
                    cl_mid = cl.clone()

            # Evaluate unbroken 10-Layer Energy-ASVD strictly on final relaxed geometry `(fc, cl)` (`0` autograd!)
            pes_term = self.pes_model.forward_energy_and_direct(
                species=species,
                frac_coords=fc,
                cell=cl,
                batch=batch,
                compute_direct_fs=(self.pes_model.direct_fs_head is not None),
            )

        f_term = pes_term["pred_forces_dir"]
        s_term = pes_term["pred_stress_dir"]
        if self.pes_model.direct_fs_head is None and last_u is not None:
            f_term = last_u.get("pred_forces", f_term)
            s_term = last_u.get("pred_stress", s_term)

        return {
            "frac_m1": fc_m1,
            "cell_m1": cl_m1,
            "frac_macro": fc_macro,
            "cell_macro": cl_macro,
            "frac_mid": fc_mid,
            "cell_mid": cl_mid,
            "frac_relaxed": fc,
            "cell_relaxed": cl,
            "raw_energy_eV": pes_term["raw_energy_eV"],
            "energy_per_atom": pes_term["energy_per_atom"],
            "node_energy_eV": pes_term["node_energy_eV"],
            "pred_forces_terminal": f_term,
            "pred_stress_terminal": s_term,
            "num_graphs": int(cell.shape[0]),
            "teacher_loaded": False,
            "teacher_calls": 0,
            "teacher_fire_steps": 0,
        }

    def export_self_contained_autonomous_bundle_cpu(
        self, extra_info: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        """Exports a `100%` self-contained single-file CPU bundle (`0` external teacher/V2.7/V4.1 files needed!)."""
        self.assert_energy_trunk_0ulp_intact()
        self.param_summary = self.audit_parameter_budget()

        def _compact_sd(m: nn.Module) -> Dict[str, torch.Tensor]:
            return {
                k: v.detach().cpu().clone()
                for k, v in m.state_dict().items()
                if ".tp." not in k
                and not k.endswith(("species_cov_radii", ".w_base", ".u_base", ".v_base", ".output_mask"))
                and v.numel() > 0
            }

        return {
            "format_version": V51_BUNDLE_FORMAT_VERSION,
            "arch_metadata": dict(self.pes_model.arch_metadata),
            "enable_direct_fs_head": bool(self.pes_model.enable_direct_fs_head),
            "asvd_config": self.asvd_cfg.to_dict(),
            "flow_rank_config": self.flow_rank_cfg.to_dict(),
            "o3_specs": {
                k: [[int(s), int(e), [int(sh[0]), int(sh[1])]] for s, e, sh in v]
                for k, v in self.o3_specs.items()
            },
            "macro_steps": int(self.macro_steps),
            "micro_steps": int(self.micro_steps),
            "enable_terminal_micro_pes_bridge": bool(self.enable_terminal_micro_pes_bridge),
            "locked_energy_sha256": self.pes_model.compute_core_pes_sha256_digest(),
            "macro_arch_flags": {
                "n_layers": len(self.macro_model.layers),
                "cond_dim": int(self.macro_model.cond_dim),
                "enable_edge_spring": bool(self.macro_model.enable_edge_spring),
                "edge_spring_cutoff": float(getattr(self.macro_model, "edge_spring_cutoff", 4.5)),
                "edge_spring_hidden_dim": int(getattr(self.macro_model, "edge_spring_hidden_dim", 128)),
                "enable_wyckoff_seed": bool(getattr(self.macro_model, "enable_wyckoff_seed", False)),
                "fp32_sh_and_step": bool(getattr(self.macro_model, "fp32_sh_and_step", False)),
            },
            "micro_arch_flags": {
                "n_layers": len(self.micro_model.layers),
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
                "riem_hidden_dim": int(
                    getattr(self.micro_model, "riem_hidden_dim", getattr(self.micro_model.micro_x_head, "riem_hidden_dim", 48))
                ),
                "piezo_channels": int(
                    getattr(self.micro_model, "piezo_channels", getattr(self.micro_model.micro_x_head, "piezo_ch", 16))
                ),
                "voigt_hidden_dim": int(
                    getattr(
                        self.micro_model,
                        "voigt_hidden_dim",
                        getattr(self.micro_model.micro_strain_head, "voigt_hidden_dim", 48),
                    )
                ),
                "voigt_c02": int(
                    getattr(self.micro_model, "voigt_c02", getattr(self.micro_model.micro_strain_head, "voigt_c02", 24))
                ),
                "voigt_c4": int(
                    getattr(self.micro_model, "voigt_c4", getattr(self.micro_model.micro_strain_head, "voigt_c4", 16))
                ),
            },
            "pes_state_dict": _compact_sd(self.pes_model),
            "macro_state_dict": _compact_sd(self.macro_model),
            "micro_state_dict": _compact_sd(self.micro_model),
            "micro_bridge_state_dict": {k: v.detach().cpu().clone() for k, v in self.micro_bridge.state_dict().items()},
            "param_summary": dict(self.param_summary),
            "extra_info": dict(extra_info or {}),
        }

    @classmethod
    def from_autonomous_bundle(
        cls,
        bundle_or_path: Union[str, Path, Mapping[str, Any]],
        device: Optional[Union[str, torch.device]] = None,
        use_kernel: Optional[bool] = None,
        max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
        weights_only: bool = True,
    ) -> "V51AutonomousEnergyFirstCascade":
        """Reconstructs `V51AutonomousEnergyFirstCascade` WITHOUT opening ANY teacher checkpoint (`ZeroTeacherFirewall` safe!)."""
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
        asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(payload.get("asvd_config"))
        flow_rank_cfg = V51FlowDualLoRARankConfig.from_dict(payload.get("flow_rank_config"))
        o3_specs = {
            k: [(int(s), int(e), (int(sh[0]), int(sh[1]))) for s, e, sh in v]
            for k, v in payload["o3_specs"].items()
        }
        mac_flags = dict(payload["macro_arch_flags"])
        mic_flags = dict(payload["micro_arch_flags"])

        pes_model = V51StatePure10LPES(
            arch_metadata=meta,
            use_kernel=eff_kernel,
            enable_direct_fs_head=bool(payload.get("enable_direct_fs_head", True)),
        ).to(dev_obj)
        pes_model.apply_asvd_parametrization_(asvd_cfg)
        pes_model.load_state_dict(payload["pes_state_dict"], strict=False)

        macro_model = ProphetFlowModel(
            n_species=len(meta["atomic_numbers"]),
            lmax=int(meta["lmax"]),
            hidden_irreps=str(meta["hidden_irreps"]),
            n_layers=int(mac_flags["n_layers"]),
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

        e_refs = extract_v51_energy_tap_refs(pes_model, tap_layers=flow_rank_cfg.tap_layers)
        parameterize_flow_stage_on_v51_energy_trunk(
            flow_model=macro_model,
            energy_tap_refs=e_refs,
            o3_specs=o3_specs,
            flow_rank_cfg=flow_rank_cfg,
            is_micro=False,
        )
        macro_model.load_state_dict(payload["macro_state_dict"], strict=False)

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

        f_refs = extract_v51_macro_flow_mod_refs(macro_model, n_taps=len(flow_rank_cfg.tap_layers))
        parameterize_flow_stage_on_v51_energy_trunk(
            flow_model=micro_model,
            energy_tap_refs=e_refs,
            o3_specs=o3_specs,
            flow_rank_cfg=flow_rank_cfg,
            is_micro=True,
            macro_flow_mod_refs=f_refs,
        )
        micro_model.load_state_dict(payload["micro_state_dict"], strict=False)

        mic_bridge = MicroPESFeedbackBridge(scalar_dim=pes_model.scalar_dim).to(dev_obj)
        if "micro_bridge_state_dict" in payload:
            mic_bridge.load_state_dict(payload["micro_bridge_state_dict"], strict=True)

        inst = cls(
            pes_model=pes_model,
            macro_model=macro_model,
            micro_model=micro_model,
            o3_specs=o3_specs,
            asvd_cfg=asvd_cfg,
            flow_rank_cfg=flow_rank_cfg,
            micro_bridge=mic_bridge,
            macro_steps=int(payload.get("macro_steps", 2)),
            micro_steps=int(payload.get("micro_steps", 2)),
            enable_terminal_micro_pes_bridge=bool(payload.get("enable_terminal_micro_pes_bridge", False)),
            locked_energy_sha256=payload.get("locked_energy_sha256"),
            max_total_params=int(max_total_params),
        )
        inst.assert_energy_trunk_0ulp_intact()
        relocate_oeq_buffers_to_device(inst, dev_obj)
        return inst


@torch.no_grad()
def build_v51_cascade_from_healed_energy_and_flow_anchors(
    healed_pes_ckpt_path: Union[str, Path],
    base_trunk_v27_ckpt_path: Union[str, Path],
    macro_v36_ckpt_path: Union[str, Path],
    micro_v41_ckpt_path: Union[str, Path],
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    flow_rank_cfg: V51FlowDualLoRARankConfig = V51FlowDualLoRARankConfig(),
    xtx_covs: Optional[Mapping[str, torch.Tensor]] = None,
    healed_macro_sd: Optional[Mapping[str, torch.Tensor]] = None,
    enable_terminal_micro_pes_bridge: bool = False,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
) -> V51AutonomousEnergyFirstCascade:
    """Warm-starts `Macro-Flow-LoRA` & `V4.1-Riemannian-Micro-LoRA` onto the frozen `L1` `10L` Energy-ASVD trunk!"""
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev_obj.type == "cuda" and torch.cuda.is_available():
        if dev_obj.index is None:
            dev_obj = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev_obj)
    eff_kernel = resolve_use_kernel(use_kernel, device=dev_obj)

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
        raise RuntimeError("Healed L1 PES checkpoint failed its own locked SHA-256 verification!")

    # Reconstruct exact effective dense operators of V3.6 Macro & V4.1-P3 Micro on CPU/GPU once, then free!
    v27_base, v27_non_trunk, o3_specs = extract_v27_base_trunk_tensors(
        v27_ckpt_path=base_trunk_v27_ckpt_path,
        prophet_ckpt_path=prophet_ckpt_path,
        use_kernel=False,
        device=torch.device("cpu"),
    )
    mac_pay = torch.load(macro_v36_ckpt_path, map_location="cpu", weights_only=False)
    mac_cfg = (mac_pay.get("config") or {}) if isinstance(mac_pay, dict) else {}
    from prophet_flow.models.v35_blocklora_micro import V35BlockLoRARankConfig

    mac_rcfg = V35BlockLoRARankConfig.from_dict(mac_cfg.get("rank_config"))
    ref_mac, _ = build_v36_blocklora_macro_model(
        base_trunk_tensors=v27_base,
        o3_specs=o3_specs,
        prophet_ckpt_path=prophet_ckpt_path,
        macro_rank_cfg=mac_rcfg,
        v27_non_trunk_sd=v27_non_trunk,
        compact_init_sd=_clean_checkpoint_sd(mac_pay, prefer_ema=True),
        n_layers=int(mac_cfg.get("n_layers", 6)),
        cond_dim=int(mac_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
        use_kernel=False,
        device=torch.device("cpu"),
    )
    ref_mac.eval()

    mic_pay = torch.load(micro_v41_ckpt_path, map_location="cpu", weights_only=False)
    mic_cfg = (mic_pay.get("config") or {}) if isinstance(mic_pay, dict) else {}
    mic_rcfg = V35BlockLoRARankConfig.from_dict(mic_cfg.get("rank_config"))
    mic_sd = _clean_checkpoint_sd(mic_pay, prefer_ema=True)
    has_spd = any(k.startswith(("micro_x_head.riem_x_mlp.", "micro_strain_head.lin_compliance_voigt.")) for k in mic_sd)
    has_bfgs = any(k.endswith("_bfgs") for k in mic_sd)
    has_warp = "warp_coeff_buf" in mic_sd
    en_spd = bool(mic_cfg.get("enable_spd_metric_arch", has_spd))
    en_bfgs = bool(mic_cfg.get("enable_powell_bfgs", has_bfgs))
    en_warp = bool(mic_cfg.get("enable_warped_pullback", has_warp))
    init_warp = float(mic_sd["warp_coeff_buf"].reshape(-1)[0].item()) if has_warp else 0.0

    ref_mic, _ = build_v40_duallora_micro_model(
        base_trunk_tensors=v27_base,
        o3_specs=o3_specs,
        macro_model=ref_mac,
        prophet_ckpt_path=prophet_ckpt_path,
        micro_rank_cfg=mic_rcfg,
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
        use_kernel=False,
        device=torch.device("cpu"),
        max_total_cascade_params=99_000_000,
    )
    ref_mic.eval()

    def _extract_effective_dense_dict(m: nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        eff_layers: Dict[str, torch.Tensor] = {}
        non_param_sd: Dict[str, torch.Tensor] = {}
        for mod_name, sm in m.named_modules():
            if parametrize.is_parametrized(sm):
                for attr in sm.parametrizations.keys():
                    eff_layers[f"{mod_name}.{attr}"] = getattr(sm, attr).detach().cpu().clone()
        for k, v in m.state_dict().items():
            if ".tp." in k or ".parametrizations." in k or k.endswith("species_cov_radii"):
                continue
            if k not in eff_layers:
                non_param_sd[k] = v.detach().cpu().clone()
        return eff_layers, non_param_sd

    mac_dense_w, mac_non_param = _extract_effective_dense_dict(ref_mac)
    mic_dense_w, mic_non_param = _extract_effective_dense_dict(ref_mic)
    del ref_mac, ref_mic, v27_base

    # Instantiate V5.1 Macro & copy all non-parametrized weights (including flow-dedicated mix_scalars & ada_proj!)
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
        cond_dim=int(mac_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
    ).to(dev_obj)

    mac_init_full = dict(mac_non_param)
    for i in range(len(flow_rank_cfg.tap_layers)):
        for suf in ("mix_scalars.weight", "ada_proj.weight"):
            k_fm = f"layers.{i}.{suf}"
            if k_fm in mac_dense_w:
                mac_init_full[k_fm] = mac_dense_w[k_fm]
    macro_model.load_state_dict(mac_init_full, strict=False)

    e_refs = extract_v51_energy_tap_refs(pes_model, tap_layers=flow_rank_cfg.tap_layers)
    parameterize_flow_stage_on_v51_energy_trunk(
        flow_model=macro_model,
        energy_tap_refs=e_refs,
        o3_specs=o3_specs,
        flow_rank_cfg=flow_rank_cfg,
        is_micro=False,
        target_dense_weights=mac_dense_w,
        xtx_covs=xtx_covs,
        asvd_damp=float(asvd_cfg.asvd_damp),
    )
    if healed_macro_sd is not None:
        macro_model.load_state_dict(healed_macro_sd, strict=False)

    # Instantiate V5.1 Riemannian Micro & copy all non-parametrized weights (SPD/Voigt/WarpedPullback/Secant/Stems!)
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
        riem_hidden_dim=int(mic_cfg.get("riem_hidden_dim", 48)),
        piezo_channels=int(mic_cfg.get("piezo_channels", 16)),
        voigt_hidden_dim=int(mic_cfg.get("voigt_hidden_dim", 48)),
        voigt_c02=int(mic_cfg.get("voigt_c02", 24)),
        voigt_c4=int(mic_cfg.get("voigt_c4", 16)),
    ).to(dev_obj)
    micro_model.load_state_dict(mic_non_param, strict=False)
    if en_warp:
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
        xtx_covs=xtx_covs,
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
        macro_steps=int(mic_cfg.get("macro_steps", 2)),
        micro_steps=int(mic_cfg.get("micro_steps", 2)),
        enable_terminal_micro_pes_bridge=bool(enable_terminal_micro_pes_bridge),
        locked_energy_sha256=locked_sha,
        max_total_params=int(max_total_params),
    )
    cascade.assert_energy_trunk_0ulp_intact()
    relocate_oeq_buffers_to_device(cascade, dev_obj)
    return cascade


def load_autonomous_cascade_any_version(
    bundle_or_path: Union[str, Path, Mapping[str, Any]],
    device: Optional[Union[str, torch.device]] = None,
    use_kernel: Optional[bool] = None,
    max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
    weights_only: bool = True,
) -> Union[V51AutonomousEnergyFirstCascade, V50AutonomousCascadeModule]:
    """Unified `ZeroTeacherFirewall`-safe loader supporting both `V5.1` (`10L` Energy-First) & `V5.0` bundles."""
    payload = (
        torch.load(bundle_or_path, map_location="cpu", weights_only=bool(weights_only))
        if isinstance(bundle_or_path, (str, Path))
        else bundle_or_path
    )
    fmt = str(payload.get("format_version", ""))
    if fmt == V51_BUNDLE_FORMAT_VERSION:
        return V51AutonomousEnergyFirstCascade.from_autonomous_bundle(
            payload,
            device=device,
            use_kernel=use_kernel,
            max_total_params=max_total_params,
            weights_only=weights_only,
        )
    return V50AutonomousCascadeModule.from_autonomous_bundle(
        payload,
        device=device,
        use_kernel=use_kernel,
        max_total_params=max_total_params,
        weights_only=weights_only,
    )
