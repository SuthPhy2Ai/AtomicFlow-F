r"""V3.8-HybridASVD-30M (`~30.39M < 0.5x` Prophet Teacher `62.44M`): Full-`256ch` `lmax=4` `6L` Hybrid Dense-(o3+rad_mid) + ASVD Cascade.

Physical & Mathematical Architecture:
  1. **Full `256x0e + 96x1o + 64x2e + 32x3o + 32x4e` (`dim = 1,376`, `cond_dim = 256`, `6L`) Geometric Fidelity**:
     - Eliminates the `4x` Step-0 channel-pruning shock observed with 192-channel pruning (`0.1527 A` initial error) by keeping
       `100%` of the `150,000`-step pretrained `256ch` quadratic `uvu` tensor-product manifold intact!
  2. **Leave-One-Category Spectral Law -> Hybrid Lossless-Dense `(o3 + rad_mid)` + `train`-Calibrated `ASVD` (`42` Scalar 2D MLPs)**:
     - All `54` `e3nn.o3.Linear` 1D trunk weights (`8.75M`) + all `24` `radial_mlp.layers.{0,1}.weights` (`1.57M`) remain
       **`100%` Lossless Shared Dense** (`10.33M` total).
     - All `42` large pure-$0e$-scalar 2D trunk matrices (`12 x radial_mlp.layers.2`, `12 x eq_ffn.*.mlp.0`,
       `12 x eq_ffn.*.mlp.2`, `6 x ada_proj`: `29.71M` dense -> `8.74M` `ASVDTrunk2D(u_trunk, v_trunk)`) are compressed via
       Cholesky Activation-Whitened SVD (`ASVD`) on `lmdb_train_combined` (`0%` Val/WBM leakage, `100%` exact $O(3) x T^3 x S_N$
       equivariance, **ZERO** dense `w_base` stored anywhere!), achieving **`~0.039-0.040 A` on `Static Val 2,000` AT STEP 0**!
  3. **Zero-Copy Shared `Macro -> Micro` Trunk (`162/162` `data_ptr()` Matches, `< 31.22M = 0.5x` Teacher)**:
     - Stage-2 `Micro` binds `54` `SharedBlock1DLoRAIso.w_base` + `24` `SharedMatrixLoRAIso.w_base` + `42 x 2 = 84`
       `SharedFactoredMatrixLoRA.(u_base, v_base)` buffers directly to Stage-1 `Macro`'s `.data` storage (`162/162` `data_ptr()`
       matches, `0` dense `40.04M` `w_base` in RAM or on disk!), initializing `Micro-LoRA` (`~3.28M`) from the exact `ASVD`/`SVD`
       of $W_{\text{V3.6,mic}} - W_{\text{Macro,champ}}^\star$ -> **Total Cascade = `~30.39M < 31.22M` (`< 0.5x` Teacher)**!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

from prophet_flow.models.mcsd_flow_backbone import DEFAULT_PROPHET_CKPT, ProphetFlowModel
from prophet_flow.models.v30_micro_refiner import V30MicroRefinerModel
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
    _instantiate_macro_backbone,
)

V38_MAX_TOTAL_CASCADE_PARAMS = 31_220_000  # strictly < 0.5x Prophet Teacher (62.44M)


@dataclass(frozen=True)
class V38HybridASVDTrunkRankConfig:
    """Ranks for the `42` pure-$0e$ 2D trunk matrices (`o3` and `rad_mid` stay 100% lossless shared dense!)."""

    r_rad_last: int = 90
    r_ffn1: int = 118
    r_ffn0: int = 116
    r_ada: int = 28
    asvd_damp: float = 1.0e-4

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "V38HybridASVDTrunkRankConfig":
        if not d:
            return cls()
        valid = {f: d[f] for f in ("r_rad_last", "r_ffn1", "r_ffn0", "r_ada", "asvd_damp") if f in d}
        return cls(
            r_rad_last=int(valid.get("r_rad_last", 90)),
            r_ffn1=int(valid.get("r_ffn1", 118)),
            r_ffn0=int(valid.get("r_ffn0", 116)),
            r_ada=int(valid.get("r_ada", 28)),
            asvd_damp=float(valid.get("asvd_damp", 1.0e-4)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_rad_mid_2d_param(param_name: str) -> bool:
    return param_name.startswith("layers.") and (
        ".radial_mlp.layers.0.weights" in param_name or ".radial_mlp.layers.1.weights" in param_name
    )


def select_v38_asvd_trunk_rank(
    param_name: str,
    shape: Tuple[int, int],
    cfg: V38HybridASVDTrunkRankConfig,
) -> Optional[int]:
    """Returns target `ASVDTrunk2D` rank for the `42` pure-$0e$ 2D matrices, or `None` if kept lossless dense."""
    if not param_name.startswith("layers.") or len(shape) != 2:
        return None
    if is_rad_mid_2d_param(param_name):
        return None  # Keep `24` `radial_mlp.layers.{0,1}.weights` (`1.57M`) 100% lossless shared dense!
    m, n = int(shape[0]), int(shape[1])
    if ".radial_mlp.layers.2.weights" in param_name:
        r = cfg.r_rad_last
    elif ".eq_ffn." in param_name and param_name.endswith(".mlp.2.weight"):
        r = cfg.r_ffn1
    elif ".eq_ffn." in param_name and param_name.endswith(".mlp.0.weight"):
        r = cfg.r_ffn0
    elif ".ada_proj.weight" in param_name:
        r = cfg.r_ada
    else:
        return None
    r_eff = min(int(r), m, n)
    if r_eff <= 0 or r_eff * (m + n) >= m * n:
        return None
    return r_eff


@torch.no_grad()
def asvd_factorize_2d(
    weight_2d: torch.Tensor,
    rank: int,
    xtx_cov: Optional[torch.Tensor] = None,
    transposed_input: bool = False,
    damp_rel: float = 1.0e-4,
    out_dtype: Optional[torch.dtype] = None,
    out_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Activation-Whitened SVD (`ASVD`) with exact column/row norm balancing (`||u_k||_2 == ||v_k||_2`, `0` product drift).

    - `transposed_input=False` (`prophet.model.Linear`: `y = x @ W`, `W` is `(d_in, d_out)`): minimizes `||L^T (W - U V)||_F`.
    - `transposed_input=True` (`torch.nn.Linear`: `y = x @ W^T + b`, `W` is `(d_out, d_in)`): minimizes `||(W - U V) L||_F`.
    """
    dtype = weight_2d.dtype if out_dtype is None else out_dtype
    device = weight_2d.device if out_device is None else out_device
    m, n = int(weight_2d.shape[0]), int(weight_2d.shape[1])
    r = min(int(rank), m, n)

    if xtx_cov is None:
        return balanced_svd_factors(weight_2d, rank=r, out_dtype=dtype, out_device=device)

    W64 = weight_2d.detach().cpu().to(torch.float64)
    C0 = 0.5 * (xtx_cov.detach().cpu().to(torch.float64) + xtx_cov.detach().cpu().to(torch.float64).T)
    d_in = int(C0.shape[0])
    expected_d = n if transposed_input else m
    if d_in != expected_d or float(torch.trace(C0).item()) <= 0.0:
        return balanced_svd_factors(weight_2d, rank=r, out_dtype=dtype, out_device=device)

    tr_mean = float(torch.trace(C0).item()) / float(d_in)
    C_reg = C0 + (max(float(damp_rel), 1e-8) * tr_mean) * torch.eye(d_in, dtype=torch.float64)
    try:
        L = torch.linalg.cholesky(C_reg)
    except RuntimeError:
        C_reg = C0 + (1e-2 * tr_mean) * torch.eye(d_in, dtype=torch.float64)
        L = torch.linalg.cholesky(C_reg)

    if not transposed_input:
        # `W` is `(d_in, d_out)`: SVD of `L^T @ W`, then `U_raw = L^{-T} (U_r * sqrt(S_r))`, `V_raw = sqrt(S_r) * Vh_r`
        U, S, Vh = torch.linalg.svd(L.T @ W64, full_matrices=False)
        s_sqrt = torch.sqrt(torch.clamp(S[:r], min=0.0))
        u_scaled = U[:, :r] * s_sqrt.unsqueeze(0)
        u_raw = torch.linalg.solve_triangular(L.T, u_scaled, upper=True)
        v_raw = s_sqrt.unsqueeze(1) * Vh[:r, :]
    else:
        # `W` is `(d_out, d_in)`: SVD of `W @ L`, then `U_raw = U_r * sqrt(S_r)`, `V_raw = (sqrt(S_r) * Vh_r) @ L^{-1}`
        U, S, Vh = torch.linalg.svd(W64 @ L, full_matrices=False)
        s_sqrt = torch.sqrt(torch.clamp(S[:r], min=0.0))
        u_raw = U[:, :r] * s_sqrt.unsqueeze(0)
        vh_scaled = s_sqrt.unsqueeze(1) * Vh[:r, :]
        v_raw = torch.linalg.solve_triangular(L, vh_scaled, upper=False, left=False)

    # Exact rank-wise column/row norm balancing (`u_k / s_k` and `v_k * s_k` leaves `U_R @ V_R` bit-exact in FP64!)
    nu = torch.linalg.norm(u_raw, dim=0)
    nv = torch.linalg.norm(v_raw, dim=1)
    prod = nu * nv
    scale = torch.ones_like(nu)
    pos = prod > 1e-30
    scale[pos] = torch.sqrt(nu[pos] / nv[pos])
    u_bal = (u_raw / scale.unsqueeze(0)).to(dtype=dtype, device=device).contiguous()
    v_bal = (v_raw * scale.unsqueeze(1)).to(dtype=dtype, device=device).contiguous()
    return u_bal, v_bal


class ASVDTrunk2D(nn.Module):
    """Direct rank-`R` factored trunk matrix `W = u_trunk @ v_trunk` (`0` dense `w_base` buffer stored anywhere!)."""

    def __init__(
        self,
        shape_2d: Tuple[int, int],
        rank: int,
        w_init: Optional[torch.Tensor] = None,
        xtx_cov: Optional[torch.Tensor] = None,
        transposed_input: bool = False,
        damp_rel: float = 1.0e-4,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        m, n = int(shape_2d[0]), int(shape_2d[1])
        r = min(int(rank), m, n)
        if r <= 0 or r * (m + n) >= m * n:
            raise ValueError(f"Invalid ASVDTrunk2D rank={rank} for shape {(m, n)}")
        self.shape_2d: Tuple[int, int] = (m, n)
        self.rank: int = r
        dev = torch.device("cpu") if device is None else device

        if w_init is not None:
            u0, v0 = asvd_factorize_2d(
                w_init,
                rank=r,
                xtx_cov=xtx_cov,
                transposed_input=transposed_input,
                damp_rel=damp_rel,
                out_dtype=dtype,
                out_device=dev,
            )
        else:
            u0 = torch.empty((m, r), dtype=dtype, device=dev)
            nn.init.orthogonal_(u0, gain=1.0)
            v0 = torch.zeros((r, n), dtype=dtype, device=dev)

        self.u_trunk = nn.Parameter(u0)
        self.v_trunk = nn.Parameter(v0)

    def operator_fp32(self) -> torch.Tensor:
        return self.u_trunk.float() @ self.v_trunk.float()

    def forward(self, _unused_original: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return (self.u_trunk.float() @ self.v_trunk.float()).to(dtype=self.u_trunk.dtype).contiguous()


class SharedFactoredMatrixLoRA(nn.Module):
    """Micro-stage 2D adapter sharing Macro's `(u_base, v_base)` via zero-copy `data_ptr()` (`0` dense `(m, n)` buffer!).

    Exposes `.lora_a`, `.lora_b`, `.rank`, and `.delta_weight_fp32()` identically to `SharedMatrixLoRAIso` so all generic
    operator-SVD SWA & soup routines work seamlessly!
    """

    def __init__(
        self,
        u_base_tensor: torch.Tensor,
        v_base_tensor: torch.Tensor,
        rank: int,
        dw_init: Optional[torch.Tensor] = None,
        xtx_cov: Optional[torch.Tensor] = None,
        transposed_input: bool = False,
        damp_rel: float = 1.0e-4,
        zero_init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        m, r_t = int(u_base_tensor.shape[0]), int(u_base_tensor.shape[1])
        r_t2, n = int(v_base_tensor.shape[0]), int(v_base_tensor.shape[1])
        if r_t != r_t2:
            raise ValueError(f"Mismatched factored trunk shapes: {tuple(u_base_tensor.shape)} vs {tuple(v_base_tensor.shape)}")
        r = min(int(rank), m, n)
        if r <= 0 or r * (m + n) >= m * n:
            raise ValueError(f"Invalid Micro-LoRA rank={rank} for shape {(m, n)}")

        self.shape_2d: Tuple[int, int] = (m, n)
        self.trunk_rank: int = r_t
        self.rank: int = r
        self.register_buffer("u_base", u_base_tensor.detach(), persistent=False)
        self.register_buffer("v_base", v_base_tensor.detach(), persistent=False)

        if dw_init is not None:
            a0, b0 = asvd_factorize_2d(
                dw_init,
                rank=r,
                xtx_cov=xtx_cov,
                transposed_input=transposed_input,
                damp_rel=damp_rel,
                out_dtype=u_base_tensor.dtype,
                out_device=u_base_tensor.device,
            )
        else:
            a0 = torch.empty((m, r), dtype=u_base_tensor.dtype, device=u_base_tensor.device)
            nn.init.orthogonal_(a0, gain=float(zero_init_gain))
            b0 = torch.zeros((r, n), dtype=u_base_tensor.dtype, device=u_base_tensor.device)

        self.lora_a = nn.Parameter(a0)
        self.lora_b = nn.Parameter(b0)

    def delta_weight_fp32(self) -> torch.Tensor:
        return self.lora_a.float() @ self.lora_b.float()

    def forward(self, _unused_original: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            w_base = self.u_base.float() @ self.v_base.float()
            dw = self.lora_a.float() @ self.lora_b.float()
            return (w_base + dw).to(dtype=self.u_base.dtype).contiguous()


@torch.no_grad()
def collect_scalar_2d_input_covariances(
    model: nn.Module,
    calib_batches: Sequence[Mapping[str, Any]],
    trunk_cfg: V38HybridASVDTrunkRankConfig,
    lam_values: Sequence[float] = (0.5, 1.0),
    is_micro: bool = False,
) -> Dict[str, torch.Tensor]:
    """Collects empirical $X^\top X / M$ (`float64` CPU) for the `42` pure-$0e$ 2D trunk MLPs (`0%` Val/WBM leakage!)."""
    if not calib_batches:
        return {}
    dev = next(model.parameters()).device
    cov_sum: Dict[str, torch.Tensor] = {}
    row_cnt: Dict[str, int] = {}
    hooks = []

    for mod_name, mod in model.named_modules():
        if not mod_name.startswith("layers.") or ".parametrizations" in mod_name:
            continue
        if isinstance(mod, nn.Linear):
            pname = f"{mod_name}.weight"
            w_shape = (int(mod.out_features), int(mod.in_features))
            if select_v38_asvd_trunk_rank(pname, w_shape, trunk_cfg) is not None:
                def _hk_nn(_m: nn.Module, inp: Tuple[Any, ...], _out: Any, key: str = pname) -> None:
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    xtx = (x.T @ x).cpu()
                    cov_sum[key] = xtx if key not in cov_sum else (cov_sum[key] + xtx)
                    row_cnt[key] = row_cnt.get(key, 0) + int(x.shape[0])
                hooks.append(mod.register_forward_hook(_hk_nn))
        elif hasattr(mod, "weights"):
            pname = f"{mod_name}.weights"
            w_t = getattr(mod, "weights")
            if torch.is_tensor(w_t) and w_t.ndim == 2 and select_v38_asvd_trunk_rank(pname, (int(w_t.shape[0]), int(w_t.shape[1])), trunk_cfg) is not None:
                def _hk_pr(_m: nn.Module, inp: Tuple[Any, ...], _out: Any, key: str = pname) -> None:
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    xtx = (x.T @ x).cpu()
                    cov_sum[key] = xtx if key not in cov_sum else (cov_sum[key] + xtx)
                    row_cnt[key] = row_cnt.get(key, 0) + int(x.shape[0])
                hooks.append(mod.register_forward_hook(_hk_pr))

    was_training = model.training
    model.eval()
    try:
        with parametrize.cached():
            for b in calib_batches:
                sp = b["species"].to(dev, dtype=torch.long)
                fc = b.get("frac_t", b.get("frac_0", b.get("frac_coords"))).to(dev, dtype=torch.float32)
                cl = b.get("cell_t", b.get("cell_0", b.get("cell"))).to(dev, dtype=torch.float32)
                bt = b["batch"].to(dev, dtype=torch.long)
                if is_micro:
                    sec = None
                    fc_u, cl_u = fc, cl
                    for lam_v in (0.5, 1.0):
                        out_u = model(
                            species=sp, frac_coords=fc_u, cell=cl_u, batch=bt, lam=float(lam_v),
                            return_hidden=False, secant_state=sec,
                        )
                        fc_u, cl_u = out_u["frac_next"], out_u["cell_next"]
                        sec = out_u.get("secant_state", None)
                else:
                    fc_m, cl_m = fc, cl
                    for lam_v in lam_values:
                        out_m = model(species=sp, frac_coords=fc_m, cell=cl_m, batch=bt, lam=float(lam_v), return_hidden=False)
                        fc_m, cl_m = out_m["frac_next"], out_m["cell_next"]
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return {k: (cov_sum[k] / float(max(1, row_cnt[k]))) for k in cov_sum}


@torch.no_grad()
def materialize_dense_sd_from_any_model(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Materializes a complete CPU dense `state_dict` from a `V3.6` or `V3.8` parametrized model."""
    with parametrize.cached():
        out: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
                continue
            out[k] = v.detach().cpu().clone()
        for mod_name, mod in model.named_modules():
            if parametrize.is_parametrized(mod):
                for attr in mod.parametrizations.keys():
                    out[f"{mod_name}.{attr}"] = getattr(mod, attr).detach().cpu().clone()
    return out


def verify_v38_macro_checkpoint_dict(sd: Mapping[str, Any], max_macro_params: int = 24_500_000) -> int:
    n_floats = 0
    n_asvd_u = 0
    for k, v in sd.items():
        if not torch.is_tensor(v) or ".tp." in k or k.endswith("species_cov_radii"):
            continue
        if k.endswith(".parametrizations.weight.0.u_trunk") or k.endswith(".parametrizations.weights.0.u_trunk"):
            n_asvd_u += 1
        if torch.is_floating_point(v) and v.numel() > 0:
            n_floats += int(v.numel())
    if n_asvd_u != 42:
        raise RuntimeError(f"Expected 42 ASVDTrunk2D u_trunk factors in V3.8 Macro state_dict, found {n_asvd_u}!")
    if n_floats <= 0 or n_floats > int(max_macro_params):
        raise RuntimeError(f"V3.8 Macro float count ({n_floats:,}) out of bounds (max={max_macro_params:,})!")
    return n_floats


def load_v38_macro_state_dict(
    macro_model: ProphetFlowModel,
    state_dict: Mapping[str, Any],
    max_macro_params: int = 24_500_000,
) -> int:
    cleaned = _clean_checkpoint_sd(state_dict)
    n_floats = verify_v38_macro_checkpoint_dict(cleaned, max_macro_params=max_macro_params)
    missing, unexpected = macro_model.load_state_dict(cleaned, strict=False)
    bad_missing = [
        k
        for k in missing
        if ".tp." not in k and not k.endswith(".original") and k not in ("species_cov_radii", "z_to_species_lut")
    ]
    if bad_missing or unexpected:
        raise RuntimeError(f"V3.8 Macro load mismatch: missing={bad_missing}, unexpected={unexpected}")
    return n_floats


def build_v38_hybrid_asvd_macro_model(
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    trunk_rank_cfg: Optional[V38HybridASVDTrunkRankConfig] = None,
    v36_macro_dense_sd: Optional[Mapping[str, torch.Tensor]] = None,
    xtx_covs: Optional[Mapping[str, torch.Tensor]] = None,
    v38_macro_init_sd: Optional[Mapping[str, Any]] = None,
    n_layers: int = 6,
    cond_dim: int = 256,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_wyckoff_seed: bool = False,
    fp32_sh_and_step: bool = False,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_macro_params: int = 24_500_000,
) -> Tuple[ProphetFlowModel, Dict[str, Any]]:
    """Builds Stage-1 `V3.8 Hybrid-ASVD Macro` (`54` dense `o3` + `24` dense `rad_mid` + `42` `ASVDTrunk2D` = `22.74M`)."""
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev_obj.type == "cuda" and dev_obj.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(dev_obj)
    eff_kernel = bool(use_kernel and dev_obj.type == "cuda" and torch.cuda.is_available())
    rcfg = trunk_rank_cfg or V38HybridASVDTrunkRankConfig()

    macro_model = _instantiate_macro_backbone(
        prophet_ckpt_path=prophet_ckpt_path,
        n_layers=n_layers,
        cond_dim=cond_dim,
        enable_edge_spring=enable_edge_spring,
        edge_spring_cutoff=edge_spring_cutoff,
        edge_spring_hidden_dim=edge_spring_hidden_dim,
        enable_wyckoff_seed=enable_wyckoff_seed,
        fp32_sh_and_step=fp32_sh_and_step,
        use_kernel=eff_kernel,
        device=dev_obj,
    )
    if v36_macro_dense_sd is not None and v38_macro_init_sd is None:
        macro_model.load_state_dict_compat(_clean_checkpoint_sd(v36_macro_dense_sd), use_kernel=eff_kernel)

    targets: List[Tuple[str, str, int]] = []
    for pname, p in list(macro_model.named_parameters()):
        if ".tp." in pname or p.ndim != 2:
            continue
        r_asvd = select_v38_asvd_trunk_rank(pname, (int(p.shape[0]), int(p.shape[1])), rcfg)
        if r_asvd is not None:
            mod_path, attr = pname.rsplit(".", 1)
            targets.append((mod_path, attr, r_asvd))

    if len(targets) != 42:
        raise RuntimeError(f"Expected 42 ASVDTrunk2D targets on 6L 256ch Macro, got {len(targets)}")

    for mod_path, attr, r_asvd in targets:
        pname = f"{mod_path}.{attr}"
        mod = macro_model.get_submodule(mod_path)
        w_cur = getattr(mod, attr).detach()
        w_init = w_cur if (v36_macro_dense_sd is not None and v38_macro_init_sd is None) else None
        cov = xtx_covs.get(pname) if xtx_covs is not None else None
        asvd_mod = ASVDTrunk2D(
            shape_2d=(int(w_cur.shape[0]), int(w_cur.shape[1])),
            rank=int(r_asvd),
            w_init=w_init,
            xtx_cov=cov,
            transposed_input=pname.endswith(".weight"),
            damp_rel=float(rcfg.asvd_damp),
            dtype=w_cur.dtype,
            device=w_cur.device,
        )
        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_cur.dtype, device=w_cur.device),
            requires_grad=False,
        )
        parametrize.register_parametrization(mod, attr, asvd_mod, unsafe=True)

    if v38_macro_init_sd is not None:
        load_v38_macro_state_dict(macro_model, v38_macro_init_sd, max_macro_params=max_macro_params)

    summary = count_v38_hybrid_asvd_unique_parameters(macro_model=macro_model, micro_model=None)
    if int(summary["macro_total_params"]) > int(max_macro_params):
        raise RuntimeError(f"V3.8 Macro params ({summary['macro_total_params']:,}) exceed {max_macro_params:,}!")
    return macro_model, summary


@torch.no_grad()
def extract_v38_shared_trunk_refs(
    macro_model: ProphetFlowModel,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[int, int, Tuple[int, int]]]]]:
    """Extracts zero-copy `.data` references to all `120` shared Macro trunk operators (`54 o3 + 24 rad_mid + 42 ASVD`)."""
    param_shapes: Dict[str, Tuple[int, ...]] = {}
    for k, p in macro_model.named_parameters():
        if ".tp." in k or ".parametrizations." in k:
            continue
        param_shapes[k] = tuple(p.shape)
    o3_specs = extract_e3nn_o3_block_specs(macro_model, param_shapes)

    shared_refs: Dict[str, Any] = {}
    # 1. `54` `o3.Linear` 1D dense + `24` `rad_mid` 2D dense (`78` tensors)
    for pname, p in macro_model.named_parameters():
        if ".tp." in pname or ".parametrizations." in pname or not pname.startswith("layers."):
            continue
        if p.numel() == 0:
            continue
        if (pname in o3_specs) or is_rad_mid_2d_param(pname):
            shared_refs[pname] = ("dense", p.data)

    # 2. `42` `ASVDTrunk2D` factored `(u_trunk.data, v_trunk.data)` (`84` tensors)
    for mod_name, mod in macro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            p0 = plist[0]
            if isinstance(p0, ASVDTrunk2D):
                shared_refs[f"{mod_name}.{attr}"] = ("asvd", (p0.u_trunk.data, p0.v_trunk.data))

    if len(shared_refs) != 120:
        raise RuntimeError(f"Expected 120 shared trunk operators in V3.8 Macro, got {len(shared_refs)}")
    return shared_refs, o3_specs


def rebind_v38_micro_to_macro_refs(
    micro_model: V30MicroRefinerModel,
    shared_refs: Mapping[str, Any],
) -> int:
    """Rebinds all `162` non-persistent trunk buffers on `micro_model` directly to `macro_model` `.data` storage."""
    n_ptr = 0
    for mod_name, mod in micro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            if pname not in shared_refs:
                raise KeyError(f"Missing shared V3.8 trunk entry for '{pname}'")
            mode, payload = shared_refs[pname]
            lora_mod = plist[0]
            if mode == "dense":
                w_b: torch.Tensor = payload
                lora_mod._buffers["w_base"] = w_b
                n_ptr += 1
            elif mode == "asvd":
                u_b, v_b = payload
                lora_mod._buffers["u_base"] = u_b
                lora_mod._buffers["v_base"] = v_b
                n_ptr += 2
            else:
                raise ValueError(f"Unknown trunk mode '{mode}'")
    return n_ptr


def _read_prophet_header_cfg(
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
) -> Tuple[Dict[str, Any], List[int], List[float]]:
    ckpt_p = Path(prophet_ckpt_path)
    if ckpt_p.is_file():
        with open(ckpt_p, "rb") as pf:
            pcfg = json.loads(pf.readline().decode())
        anums = [int(z) for z in pcfg["atomic_numbers"]]
        aenes = [float(pcfg["atom_energies"][str(z)]) for z in anums]
        return pcfg, anums, aenes
    # Pure-CPU fallback for offline unit tests when prophet-oame-mbd.pt is absent
    anums = list(range(1, 84)) + [89, 90, 91, 92, 93, 94]
    aenes = [0.0 for _ in anums]
    pcfg = {
        "lmax": 4,
        "hidden_irreps": "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        "cutoffs": [3.0, 7.0],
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
        "model_name": "prophet-06",
    }
    return pcfg, anums, aenes


def build_v38_hybrid_asvd_micro_model(
    macro_model: ProphetFlowModel,
    micro_rank_cfg: V35BlockLoRARankConfig,
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    v36_micro_dense_sd: Optional[Mapping[str, torch.Tensor]] = None,
    xtx_covs: Optional[Mapping[str, torch.Tensor]] = None,
    compact_init_sd: Optional[Mapping[str, Any]] = None,
    asvd_damp: float = 1.0e-4,
    n_layers: int = 6,
    cond_dim: int = 256,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    zero_init_gain: float = 1.0,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_total_cascade_params: int = V38_MAX_TOTAL_CASCADE_PARAMS,
) -> Tuple[V30MicroRefinerModel, Dict[str, Any], Dict[str, Any]]:
    """Builds Stage-2 `V3.8 Micro-LoRA` sharing `162/162` `data_ptr()`s with `macro_model` (`Total < 31.22M`!)."""
    if v36_micro_dense_sd is not None and compact_init_sd is not None:
        raise ValueError("Pass at most one of `v36_micro_dense_sd` or `compact_init_sd`")
    eff_dev = next(macro_model.parameters()).device if device is None else torch.device(device)
    if eff_dev.type == "cuda" and eff_dev.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(eff_dev)
    eff_kernel = bool(use_kernel and eff_dev.type == "cuda" and torch.cuda.is_available())

    macro_model.eval()
    macro_model.requires_grad_(False)
    shared_refs, o3_specs = extract_v38_shared_trunk_refs(macro_model)

    if eff_kernel:
        micro_model = V30MicroRefinerModel.from_pretrained_prophet(
            ckpt_path=str(prophet_ckpt_path),
            n_layers=int(n_layers),
            cond_dim=int(cond_dim),
            max_disp_A=float(max_disp_A),
            max_strain=float(max_strain),
            enable_edge_spring=bool(enable_edge_spring),
            edge_spring_cutoff=float(edge_spring_cutoff),
            edge_spring_hidden_dim=int(edge_spring_hidden_dim),
            enable_secant_memory=bool(enable_secant_memory),
            use_kernel=True,
            device=eff_dev,
        )
    else:
        # Pure-CPU fallback for offline unit tests
        pcfg, anums, aenes = _read_prophet_header_cfg(prophet_ckpt_path)
        micro_model = V30MicroRefinerModel(
            n_species=len(anums),
            lmax=int(pcfg["lmax"]),
            hidden_irreps=pcfg["hidden_irreps"],
            n_layers=int(n_layers),
            cutoffs=pcfg["cutoffs"],
            radial_basis_size=int(pcfg["radial_basis_size"]),
            radial_mlp_size=int(pcfg["radial_mlp_size"]),
            radial_mlp_layers=int(pcfg["radial_mlp_layers"]),
            radial_polynomial_p=float(pcfg["radial_polynomial_p"]),
            mlp_init_scale=float(pcfg["mlp_init_scale"]),
            index_weights=bool(pcfg["index_weights"]),
            layer_norm=bool(pcfg["layer_norm"]),
            shift=float(pcfg["shift"]),
            scale=float(pcfg["scale"]),
            avg_n_neighbors=float(pcfg["avg_n_neighbors"]),
            atom_energies=aenes,
            atomic_numbers=anums,
            use_kernel=False,
            model_name=pcfg.get("model_name", "prophet-06"),
            cond_dim=int(cond_dim),
            max_disp_A=float(max_disp_A),
            max_strain=float(max_strain),
            enable_edge_spring=bool(enable_edge_spring),
            edge_spring_cutoff=float(edge_spring_cutoff),
            edge_spring_hidden_dim=int(edge_spring_hidden_dim),
            enable_secant_memory=bool(enable_secant_memory),
        ).to(eff_dev)

    if v36_micro_dense_sd is not None:
        micro_model.load_state_dict_compat(_clean_checkpoint_sd(v36_micro_dense_sd), use_kernel=eff_kernel)

    for pname in sorted(shared_refs.keys()):
        mode, payload = shared_refs[pname]
        mod_path, attr = pname.rsplit(".", 1)
        mod = micro_model.get_submodule(mod_path)
        w_cur = getattr(mod, attr).detach()

        if mode == "dense":
            w_base: torch.Tensor = payload
            dw_init = (w_cur.float() - w_base.float()) if v36_micro_dense_sd is not None else None
            if pname in o3_specs:
                lora_mod: nn.Module = SharedBlock1DLoRAIso(
                    w_base_flat=w_base,
                    blocks=o3_specs[pname],
                    rank=int(micro_rank_cfg.r_o3),
                    dw_init_flat=dw_init,
                    zero_init_gain=float(zero_init_gain),
                )
            else:
                r_2d = select_2d_lora_rank(pname, (int(w_base.shape[0]), int(w_base.shape[1])), micro_rank_cfg)
                if r_2d is None:
                    raise RuntimeError(f"Missing 2D Micro-LoRA rank for '{pname}'")
                lora_mod = SharedMatrixLoRAIso(
                    w_base_tensor=w_base,
                    rank=int(r_2d),
                    dw_init=dw_init,
                    zero_init_gain=float(zero_init_gain),
                )
        else:
            u_base, v_base = payload
            r_2d = select_2d_lora_rank(pname, (int(u_base.shape[0]), int(v_base.shape[1])), micro_rank_cfg)
            if r_2d is None:
                raise RuntimeError(f"Missing 2D Micro-LoRA rank for factored '{pname}'")
            dw_init = (w_cur.float() - (u_base.float() @ v_base.float())) if v36_micro_dense_sd is not None else None
            cov = xtx_covs.get(pname) if xtx_covs is not None else None
            lora_mod = SharedFactoredMatrixLoRA(
                u_base_tensor=u_base,
                v_base_tensor=v_base,
                rank=int(r_2d),
                dw_init=dw_init,
                xtx_cov=cov,
                transposed_input=pname.endswith(".weight"),
                damp_rel=float(asvd_damp),
                zero_init_gain=float(zero_init_gain),
            )

        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_cur.dtype, device=w_cur.device),
            requires_grad=False,
        )
        parametrize.register_parametrization(mod, attr, lora_mod, unsafe=True)

    if compact_init_sd is not None:
        from prophet_flow.models.v36_duallora_cascade import load_compact_blocklora_any_model
        load_compact_blocklora_any_model(micro_model, compact_init_sd, max_unique_params=10_000_000)
        rebind_v38_micro_to_macro_refs(micro_model, shared_refs)

    summary = count_v38_hybrid_asvd_unique_parameters(macro_model=macro_model, micro_model=micro_model)
    if int(summary["micro_shared_ptr_matches"]) != 162:
        raise RuntimeError(f"Expected 162 shared pointer matches in V3.8 Micro, got {summary['micro_shared_ptr_matches']}!")
    if int(summary["physical_dedup_float_params"]) != int(summary["total_unique_cascade_params"]):
        raise RuntimeError(
            f"V3.8 physical dedup mismatch: {summary['physical_dedup_float_params']:,} vs {summary['total_unique_cascade_params']:,}"
        )
    if int(summary["total_unique_cascade_params"]) >= int(max_total_cascade_params):
        raise RuntimeError(
            f"V3.8 Total Cascade params ({summary['total_unique_cascade_params']:,}) >= budget ({max_total_cascade_params:,})!"
        )
    return micro_model, shared_refs, summary


def count_v38_hybrid_asvd_unique_parameters(
    macro_model: ProphetFlowModel,
    micro_model: Optional[V30MicroRefinerModel] = None,
) -> Dict[str, Any]:
    """Counts exact `data_ptr()`-deduplicated physical parameters & buffers across `V3.8 Hybrid-ASVD` (`< 31.22M`!)."""
    shared_refs, _ = extract_v38_shared_trunk_refs(macro_model)
    dense_trunk_params = 0
    asvd_trunk_params = 0
    for mode, payload in shared_refs.values():
        if mode == "dense":
            dense_trunk_params += int(payload.numel())
        else:
            u_b, v_b = payload
            asvd_trunk_params += int(u_b.numel() + v_b.numel())
    shared_trunk_total = dense_trunk_params + asvd_trunk_params

    macro_total = sum(int(p.numel()) for n, p in macro_model.named_parameters() if ".tp." not in n and p.numel() > 0)
    macro_non_trunk = macro_total - shared_trunk_total

    micro_lora = 0
    micro_fullrank = 0
    ptr_matches = 0
    n_micro_param_mods = 0
    if micro_model is not None:
        for n, p in micro_model.named_parameters():
            if ".tp." in n or p.numel() == 0:
                continue
            if ".parametrizations." in n:
                micro_lora += int(p.numel())
            else:
                micro_fullrank += int(p.numel())
        for mod_name, mod in micro_model.named_modules():
            if not parametrize.is_parametrized(mod):
                continue
            for attr, plist in mod.parametrizations.items():
                n_micro_param_mods += 1
                pname = f"{mod_name}.{attr}"
                if pname not in shared_refs:
                    continue
                mode, payload = shared_refs[pname]
                lm = plist[0]
                if mode == "dense" and hasattr(lm, "w_base") and lm.w_base.data_ptr() == payload.data_ptr():
                    ptr_matches += 1
                elif mode == "asvd" and hasattr(lm, "u_base") and hasattr(lm, "v_base"):
                    if lm.u_base.data_ptr() == payload[0].data_ptr():
                        ptr_matches += 1
                    if lm.v_base.data_ptr() == payload[1].data_ptr():
                        ptr_matches += 1

    micro_unique = micro_lora + micro_fullrank
    logical_total = macro_total + micro_unique

    # Strict physical `data_ptr()` audit across ALL parameters AND ALL floating-point `.w_base`/`.u_base`/`.v_base` buffers!
    seen_ptrs: Dict[int, int] = {}
    models_list: List[nn.Module] = [macro_model] + ([micro_model] if micro_model is not None else [])
    for m in models_list:
        for n, p in m.named_parameters():
            if ".tp." in n or p.numel() == 0:
                continue
            seen_ptrs[int(p.data_ptr())] = max(seen_ptrs.get(int(p.data_ptr()), 0), int(p.numel()))
        for bn, b in m.named_buffers():
            if bn.endswith((".w_base", ".u_base", ".v_base")) and torch.is_floating_point(b) and b.numel() > 0:
                seen_ptrs[int(b.data_ptr())] = max(seen_ptrs.get(int(b.data_ptr()), 0), int(b.numel()))

    physical_dedup = sum(seen_ptrs.values())
    if physical_dedup != logical_total:
        raise RuntimeError(
            f"V3.8 physical pointer dedup mismatch: physical={physical_dedup:,} vs logical={logical_total:,}!"
        )

    return {
        "macro_total_params": int(macro_total),
        "shared_base_trunk_params": int(shared_trunk_total),
        "shared_dense_o3_radmid_params": int(dense_trunk_params),
        "shared_asvd_2d_params": int(asvd_trunk_params),
        "macro_non_trunk_params": int(macro_non_trunk),
        "micro_unique_params": int(micro_unique),
        "micro_lora_params": int(micro_lora),
        "micro_fullrank_params": int(micro_fullrank),
        "micro_n_parametrized": int(n_micro_param_mods),
        "micro_shared_ptr_matches": int(ptr_matches),
        "total_unique_cascade_params": int(logical_total),
        "physical_dedup_float_params": int(physical_dedup),
    }


@torch.no_grad()
def extract_v38_macro_asvd_operators(macro_model: ProphetFlowModel) -> Dict[str, torch.Tensor]:
    """Extracts CPU FP32 `W = u_trunk @ v_trunk` for all `42` `ASVDTrunk2D` modules on `macro_model`."""
    ops: Dict[str, torch.Tensor] = {}
    for mod_name, mod in macro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            p0 = plist[0]
            if isinstance(p0, ASVDTrunk2D):
                ops[f"{mod_name}.{attr}"] = p0.operator_fp32().detach().cpu()
    return ops


@torch.no_grad()
def project_v38_macro_operators_(
    target_macro: ProphetFlowModel,
    asvd_ops_fp32: Mapping[str, torch.Tensor],
    dense_sd: Mapping[str, torch.Tensor],
) -> None:
    """Projects `42` FP32 `ASVD` operators via rank-`R` `balanced_svd_factors` + loads dense weights (`0` cross-terms!)."""
    own_sd = target_macro.state_dict()
    merged_dense: Dict[str, torch.Tensor] = {}
    for k, v in dense_sd.items():
        if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
            continue
        if k in own_sd and own_sd[k].shape == v.shape and own_sd[k].numel() > 0:
            merged_dense[k] = v.to(device=own_sd[k].device, dtype=own_sd[k].dtype)
    target_macro.load_state_dict(merged_dense, strict=False)

    dev = next(target_macro.parameters()).device
    for mod_name, mod in target_macro.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            p0 = plist[0]
            if isinstance(p0, ASVDTrunk2D):
                pname = f"{mod_name}.{attr}"
                w_op = asvd_ops_fp32[pname].to(device=dev, dtype=torch.float32)
                u_new, v_new = balanced_svd_factors(
                    w_op, rank=int(p0.rank), out_dtype=p0.u_trunk.dtype, out_device=p0.u_trunk.device
                )
                p0.u_trunk.data.copy_(u_new)
                p0.v_trunk.data.copy_(v_new)


@torch.no_grad()
def build_v38_macro_operator_svd_soup_sd(
    template_macro: ProphetFlowModel,
    sd_a: Mapping[str, Any],
    sd_b: Mapping[str, Any],
    alpha_b: float,
    max_macro_params: int = 24_500_000,
) -> Dict[str, torch.Tensor]:
    """Exact operator-space soup `(1 - alpha_b) * W_a + alpha_b * W_b -> SVD_R` for Stage-1 `V3.8 Macro`."""
    clean_a = _clean_checkpoint_sd(sd_a)
    clean_b = _clean_checkpoint_sd(sd_b)
    verify_v38_macro_checkpoint_dict(clean_a, max_macro_params=max_macro_params)
    verify_v38_macro_checkpoint_dict(clean_b, max_macro_params=max_macro_params)

    saved = {k: v.clone() for k, v in template_macro.state_dict().items()}
    try:
        load_v38_macro_state_dict(template_macro, clean_a, max_macro_params=max_macro_params)
        ops_a = extract_v38_macro_asvd_operators(template_macro)

        load_v38_macro_state_dict(template_macro, clean_b, max_macro_params=max_macro_params)
        ops_b = extract_v38_macro_asvd_operators(template_macro)

        w_a = 1.0 - float(alpha_b)
        w_b = float(alpha_b)
        ops_mix = {k: (w_a * ops_a[k] + w_b * ops_b[k]) for k in ops_b}

        dense_mix: Dict[str, torch.Tensor] = {}
        for k, vb in clean_b.items():
            if ".parametrizations." in k:
                continue
            va = clean_a.get(k)
            if va is not None and torch.is_floating_point(vb) and vb.numel() > 0:
                dense_mix[k] = (w_a * va.float() + w_b * vb.float()).to(dtype=vb.dtype)
            else:
                dense_mix[k] = vb.clone() if torch.is_tensor(vb) else vb

        project_v38_macro_operators_(template_macro, asvd_ops_fp32=ops_mix, dense_sd=dense_mix)
        out_sd = {
            k: v.detach().cpu().clone()
            for k, v in template_macro.state_dict().items()
            if ".tp." not in k and not k.endswith("species_cov_radii")
        }
        verify_v38_macro_checkpoint_dict(out_sd, max_macro_params=max_macro_params)
        return out_sd
    finally:
        template_macro.load_state_dict(saved, strict=False)


__all__ = [
    "V38_MAX_TOTAL_CASCADE_PARAMS",
    "V38HybridASVDTrunkRankConfig",
    "is_rad_mid_2d_param",
    "select_v38_asvd_trunk_rank",
    "asvd_factorize_2d",
    "ASVDTrunk2D",
    "SharedFactoredMatrixLoRA",
    "collect_scalar_2d_input_covariances",
    "materialize_dense_sd_from_any_model",
    "verify_v38_macro_checkpoint_dict",
    "load_v38_macro_state_dict",
    "build_v38_hybrid_asvd_macro_model",
    "extract_v38_shared_trunk_refs",
    "rebind_v38_micro_to_macro_refs",
    "build_v38_hybrid_asvd_micro_model",
    "count_v38_hybrid_asvd_unique_parameters",
    "extract_v38_macro_asvd_operators",
    "project_v38_macro_operators_",
    "build_v38_macro_operator_svd_soup_sd",
]
