"""V3.5-BlockLoRA-6L (`54.13M < 62.44M` Prophet Teacher): Shared-Macro + O(3) Block-SVD-LoRA Micro-Refiner.

Physical & Mathematical Architecture (Unanimous 4-Agent Swarm Synthesis `#303-#306`):
  1. Preserves 100% of `6L` message-passing depth (`36 A` receptive field + `2^6` Clebsch-Gordan composition,
     proven essential by `P2-B1`'s `2L` collapse at `RMSD_DFT = 0.03809 A, med_fmax = 0.0721 eV/A`).
  2. Eliminates `P2-A` (`V3.4`) Macro-Micro shared-trunk gradient tug-of-war: `V2.7 C2` (`43.60M`, `6L`) serves
     `Macro (K=2)` 100% frozen AND shares its `40.03M` frozen trunk weights directly via non-persistent buffers
     (`w_base`, zero storage duplication in GPU RAM and zero trunk serialization on disk).
  3. Exploits the **Low-Rank Cross-Stage Delta Law**: across all `6` layers, `dW = W_{V3.2} - W_{V2.7}` is
     strongly low-rank! Using Eckart-Young Waterfill heterogeneous rank allocation:
       - `tpconv.*.radial_mlp.layers.2.weights` (`256 x 3296` / `256 x 1280`): `r_rad_last = 56`
       - `tpconv.*.radial_mlp.layers.{0,1}.weights` (`256 x 256`): `r_rad_mid = 36`
       - `eq_ffn.1.mlp.{0,2}.weight` (`1024 x 736` / `736 x 1024`): `r_ffn1 = 28`
       - `eq_ffn.0.mlp.{0,2}.weight` (`1024 x 736` / `736 x 1024`): `r_ffn0 = 20`
       - `ada_proj.weight` (`1248..1728 x 256`): `r_ada = 28`
       - `54` `e3nn.o3.Linear` 1D block-diagonal tensors: per-irrep-path `O(3)` Block-SVD `r_o3 = 24`
         (storing exact dense `dW_b` whenever `r_b * (m + n) >= m * n`, e.g. `32 x 32` `l=3,4` blocks!)
       - Full-rank `Micro` stem, `mix_scalars`, 1D norms/biases, and un-zeroed `V3.2` physics/Secant heads (`4.37M`).
     Total Unique Cascade Params = `43.60M (Macro)` + `10.53M (MicroUnique, -76.3%!)` = **`54.13M < 62.44M` Teacher**!
  4. Compact `torch.nn.utils.parametrize` + Balanced `Sigma_r^{1/2}` Init + Exact Operator-Space SVD Re-Projection
     for `SWA` and Two-Checkpoint Soups (`0` bilinear cross-term distortion, `100%` compact `<12M` disk checkpoints).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

from prophet_flow.models.mcsd_flow_backbone import ProphetFlowModel
from prophet_flow.models.v30_micro_refiner import V30MicroRefinerModel


@dataclass(frozen=True)
class V35BlockLoRARankConfig:
    """Eckart-Young Waterfill rank schedule across the 6-layer equivariant trunk."""

    r_rad_last: int = 56
    r_rad_mid: int = 36
    r_ffn1: int = 28
    r_ffn0: int = 20
    r_o3: int = 24
    r_ada: int = 28
    min_2d_numel: int = 16384

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "V35BlockLoRARankConfig":
        if not d:
            return cls()
        return cls(
            r_rad_last=int(d.get("r_rad_last", 56)),
            r_rad_mid=int(d.get("r_rad_mid", 36)),
            r_ffn1=int(d.get("r_ffn1", 28)),
            r_ffn0=int(d.get("r_ffn0", 20)),
            r_o3=int(d.get("r_o3", 24)),
            r_ada=int(d.get("r_ada", 28)),
            min_2d_numel=int(d.get("min_2d_numel", 16384)),
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "r_rad_last": int(self.r_rad_last),
            "r_rad_mid": int(self.r_rad_mid),
            "r_ffn1": int(self.r_ffn1),
            "r_ffn0": int(self.r_ffn0),
            "r_o3": int(self.r_o3),
            "r_ada": int(self.r_ada),
            "min_2d_numel": int(self.min_2d_numel),
        }


def select_2d_lora_rank(param_key: str, shape: Tuple[int, ...], rank_cfg: V35BlockLoRARankConfig) -> Optional[int]:
    """Returns target rank `r` for a matched `layers.*` 2D matrix, or `None` to keep full-rank (`mix_scalars`)."""
    if len(shape) != 2 or not param_key.startswith("layers."):
        return None
    m, n = int(shape[0]), int(shape[1])
    if m * n < int(rank_cfg.min_2d_numel):
        return None
    if ".radial_mlp." in param_key:
        r = int(rank_cfg.r_rad_last) if max(m, n) >= 1000 else int(rank_cfg.r_rad_mid)
    elif ".eq_ffn.1.mlp." in param_key:
        r = int(rank_cfg.r_ffn1)
    elif ".eq_ffn.0.mlp." in param_key:
        r = int(rank_cfg.r_ffn0)
    elif ".ada_proj.weight" in param_key:
        r = int(rank_cfg.r_ada)
    else:
        return None
    r_eff = min(r, m, n)
    if r_eff <= 0 or r_eff * (m + n) >= m * n:
        return None
    return r_eff


def balanced_svd_factors(
    dw_2d: torch.Tensor,
    rank: int,
    out_dtype: torch.dtype = torch.float32,
    out_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes exact balanced Eckart-Young factors `(A_0, B_0)` with `A_0 = U_r S_r^{1/2}`, `B_0 = S_r^{1/2} V_r^T`."""
    m, n = int(dw_2d.shape[0]), int(dw_2d.shape[1])
    r = min(int(rank), m, n)
    if r <= 0:
        raise ValueError(f"Expected positive rank, got {rank} for shape {(m, n)}")
    dev = dw_2d.device if out_device is None else out_device
    # Perform SVD in float64 on CPU/GPU for deterministic machine-precision singular vectors
    dw64 = dw_2d.detach().cpu().to(dtype=torch.float64)
    if not bool(torch.any(dw64 != 0)):
        a0 = torch.zeros((m, r), dtype=out_dtype, device=dev)
        b0 = torch.zeros((r, n), dtype=out_dtype, device=dev)
        return a0, b0
    u, s, vh = torch.linalg.svd(dw64, full_matrices=False)
    sqrt_s = torch.sqrt(torch.clamp(s[:r], min=0.0))
    a0 = (u[:, :r] * sqrt_s.unsqueeze(0)).to(dtype=out_dtype, device=dev).contiguous()
    b0 = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(dtype=out_dtype, device=dev).contiguous()
    return a0, b0


class SharedMatrixLoRA(nn.Module):
    """Compact 2D parametrization `W = w_base + lora_a @ lora_b` with non-persistent `w_base` sharing Macro storage."""

    def __init__(
        self,
        w_macro: torch.Tensor,
        rank: int,
        dw_init: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if w_macro.ndim != 2:
            raise ValueError(f"SharedMatrixLoRA expects 2D tensor, got shape {tuple(w_macro.shape)}")
        m, n = int(w_macro.shape[0]), int(w_macro.shape[1])
        r = min(int(rank), m, n)
        if r <= 0 or r * (m + n) >= m * n:
            raise ValueError(f"Invalid LoRA rank={rank} for shape {(m, n)}")

        self.shape_2d: Tuple[int, int] = (m, n)
        self.rank: int = r
        self.register_buffer("w_base", w_macro.detach(), persistent=False)

        if dw_init is not None:
            a0, b0 = balanced_svd_factors(dw_init, rank=r, out_dtype=w_macro.dtype, out_device=w_macro.device)
        else:
            a0 = torch.empty((m, r), dtype=w_macro.dtype, device=w_macro.device)
            nn.init.orthogonal_(a0, gain=0.02)
            b0 = torch.zeros((r, n), dtype=w_macro.dtype, device=w_macro.device)

        self.lora_a = nn.Parameter(a0)
        self.lora_b = nn.Parameter(b0)

    def delta_weight_fp32(self) -> torch.Tensor:
        return self.lora_a.float() @ self.lora_b.float()

    def forward(self, _unused_original: torch.Tensor) -> torch.Tensor:
        # Compute W_base + A @ B in fp32 outside bf16 autocast so C++/OEQ & Linear kernels receive exact fp32 weights
        with torch.amp.autocast("cuda", enabled=False):
            dw = (self.lora_a.float() @ self.lora_b.float()).to(dtype=self.w_base.dtype)
            return (self.w_base + dw).contiguous()


class SharedBlock1DLoRA(nn.Module):
    """Compact O(3)-equivariant block-diagonal parametrization for flattened 1D `e3nn.o3.Linear` weights.

    Each instruction path `(s, e, (m, n))` connects multiplicity spaces of identical `(l, p)` irrep type, so any
    within-block rank-`r` matrix `A_b @ B_b` commutes identically with all `O(3)` Wigner-D representations!
    Small blocks (`r_b * (m + n) >= m * n`, e.g. `32x32` `l=3,4`) store exact dense `dw_b` with fewer parameters.
    """

    def __init__(
        self,
        w_macro_flat: torch.Tensor,
        blocks: Sequence[Tuple[int, int, Tuple[int, int]]],
        rank: int,
        dw_init_flat: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if w_macro_flat.ndim != 1:
            raise ValueError(f"SharedBlock1DLoRA expects 1D tensor, got shape {tuple(w_macro_flat.shape)}")
        self.total_numel = int(w_macro_flat.numel())
        self.rank = int(rank)
        self.blocks: List[Tuple[int, int, Tuple[int, int]]] = [
            (int(s), int(e), (int(sh[0]), int(sh[1]))) for s, e, sh in blocks
        ]
        if not self.blocks or self.blocks[-1][1] != self.total_numel:
            raise ValueError(f"Block slices do not cover 1D weight of numel={self.total_numel}: {self.blocks}")

        self.register_buffer("w_base", w_macro_flat.detach(), persistent=False)

        self.a_list = nn.ParameterList()
        self.b_list = nn.ParameterList()
        self.dense_list = nn.ParameterList()
        # Per-block routing metadata: ("lora", idx_in_ab_list) or ("dense", idx_in_dense_list)
        self.block_modes: List[Tuple[str, int]] = []

        for s, e, (m, n) in self.blocks:
            r_b = min(self.rank, m, n)
            blk_init = (
                dw_init_flat[s:e].detach().reshape(m, n)
                if dw_init_flat is not None
                else None
            )
            if r_b * (m + n) < m * n:
                if blk_init is not None:
                    a0, b0 = balanced_svd_factors(
                        blk_init,
                        rank=r_b,
                        out_dtype=w_macro_flat.dtype,
                        out_device=w_macro_flat.device,
                    )
                else:
                    a0 = torch.empty((m, r_b), dtype=w_macro_flat.dtype, device=w_macro_flat.device)
                    nn.init.orthogonal_(a0, gain=0.02)
                    b0 = torch.zeros((r_b, n), dtype=w_macro_flat.dtype, device=w_macro_flat.device)
                idx = len(self.a_list)
                self.a_list.append(nn.Parameter(a0))
                self.b_list.append(nn.Parameter(b0))
                self.block_modes.append(("lora", idx))
            else:
                if blk_init is not None:
                    d0 = blk_init.to(dtype=w_macro_flat.dtype, device=w_macro_flat.device).contiguous()
                else:
                    d0 = torch.zeros((m, n), dtype=w_macro_flat.dtype, device=w_macro_flat.device)
                idx = len(self.dense_list)
                self.dense_list.append(nn.Parameter(d0))
                self.block_modes.append(("dense", idx))

    def delta_weight_fp32(self) -> torch.Tensor:
        pieces: List[torch.Tensor] = []
        for mode, idx in self.block_modes:
            if mode == "lora":
                pieces.append((self.a_list[idx].float() @ self.b_list[idx].float()).reshape(-1))
            else:
                pieces.append(self.dense_list[idx].float().reshape(-1))
        return torch.cat(pieces, dim=0)

    def forward(self, _unused_original: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            dw_flat = self.delta_weight_fp32().to(dtype=self.w_base.dtype)
            return (self.w_base + dw_flat).contiguous()


def extract_e3nn_o3_block_specs(
    micro_model: nn.Module,
    macro_param_shapes: Mapping[str, Tuple[int, ...]],
) -> Dict[str, List[Tuple[int, int, Tuple[int, int]]]]:
    """Extracts exact `(start, end, (m, n))` block-diagonal layout for every shared `layers.*` `e3nn.o3.Linear`."""
    specs: Dict[str, List[Tuple[int, int, Tuple[int, int]]]] = {}
    for mod_name, mod in micro_model.named_modules():
        if not mod_name.startswith("layers."):
            continue
        if not (hasattr(mod, "instructions") and hasattr(mod, "weight")):
            continue
        w = getattr(mod, "weight")
        if not isinstance(w, torch.Tensor) or w.ndim != 1:
            continue
        pname = f"{mod_name}.weight"
        if pname not in macro_param_shapes or tuple(macro_param_shapes[pname]) != tuple(w.shape):
            continue
        blocks: List[Tuple[int, int, Tuple[int, int]]] = []
        offset = 0
        for ins in mod.instructions:
            sh = (int(ins.path_shape[0]), int(ins.path_shape[1]))
            sz = sh[0] * sh[1]
            blocks.append((offset, offset + sz, sh))
            offset += sz
        if offset == int(w.numel()) and blocks:
            specs[pname] = blocks
    return specs


def _clean_checkpoint_sd(payload_or_sd: Any, prefer_ema: bool = True) -> Dict[str, torch.Tensor]:
    if isinstance(payload_or_sd, dict) and ("ema_state_dict" in payload_or_sd or "model_state_dict" in payload_or_sd):
        raw = (
            (payload_or_sd.get("ema_state_dict") if prefer_ema else None)
            or payload_or_sd.get("model_state_dict")
            or payload_or_sd
        )
    else:
        raw = payload_or_sd
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k == "n_averaged" or ".tp." in k or k.endswith("species_cov_radii"):
            continue
        nk = k[7:] if k.startswith("module.") else k
        out[nk] = v
    return out


def rebind_blocklora_base_buffers(
    micro_model: nn.Module,
    macro_model: ProphetFlowModel,
) -> int:
    """Binds every `SharedMatrixLoRA` / `SharedBlock1DLoRA` `.w_base` directly to `macro_model`'s tensor storage."""
    macro_params = dict(macro_model.named_parameters())
    n_rebound = 0
    for mod_name, mod in micro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            if pname not in macro_params:
                raise KeyError(f"Missing macro base parameter for parametrized '{pname}'")
            w_mac = macro_params[pname].detach()
            lora_mod = plist[0]
            if tuple(lora_mod.w_base.shape) != tuple(w_mac.shape):
                raise ValueError(f"Shape mismatch on '{pname}': {lora_mod.w_base.shape} vs {w_mac.shape}")
            lora_mod._buffers["w_base"] = w_mac
            n_rebound += 1
    return n_rebound


def count_v35_unique_parameters(
    macro_model: ProphetFlowModel,
    micro_model: nn.Module,
) -> Dict[str, Any]:
    """Counts unique logical parameters across `macro_model` and compact `micro_model` (`0` `.tp.` / `0` `w_base` dup)."""
    macro_unique = sum(
        int(p.numel()) for n, p in macro_model.named_parameters() if ".tp." not in n and p.numel() > 0
    )
    micro_lora = 0
    micro_fullrank = 0
    n_zero_placeholders = 0
    for n, p in micro_model.named_parameters():
        if ".tp." in n:
            continue
        if p.numel() == 0:
            n_zero_placeholders += 1
            continue
        if ".parametrizations." in n:
            micro_lora += int(p.numel())
        else:
            micro_fullrank += int(p.numel())
    micro_unique = micro_lora + micro_fullrank
    shared_ptr_matches = 0
    total_lora_modules = 0
    mac_map = dict(macro_model.named_parameters())
    for mod_name, mod in micro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            total_lora_modules += 1
            w_mac = mac_map[f"{mod_name}.{attr}"]
            if plist[0].w_base.data_ptr() == w_mac.data_ptr():
                shared_ptr_matches += 1
    return {
        "macro_unique_params": macro_unique,
        "micro_unique_params": micro_unique,
        "micro_lora_params": micro_lora,
        "micro_fullrank_params": micro_fullrank,
        "total_unique_cascade_params": macro_unique + micro_unique,
        "n_parametrized_tensors": total_lora_modules,
        "n_zero_placeholders": n_zero_placeholders,
        "shared_storage_ptr_matches": shared_ptr_matches,
    }


def is_compact_blocklora_state_dict(sd: Mapping[str, Any]) -> bool:
    has_param_keys = any(".parametrizations." in k for k in sd.keys())
    has_w_base = any(k.endswith(".w_base") for k in sd.keys())
    return bool(has_param_keys and not has_w_base)


def verify_compact_blocklora_checkpoint_dict(
    sd: Mapping[str, Any],
    max_micro_unique_params: int = 14_000_000,
) -> int:
    """Strictly verifies `sd` is a genuine compact `BlockLoRA` state_dict (`0` dense trunk / `0` `w_base` keys)."""
    cleaned = _clean_checkpoint_sd(sd)
    if not is_compact_blocklora_state_dict(cleaned):
        raise RuntimeError("Checkpoint is NOT a compact V3.5 BlockLoRA state_dict (missing parametrizations or leaked w_base)!")
    total_floats = 0
    for k, v in cleaned.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.endswith(".parametrizations.weight.original") or k.endswith(".parametrizations.weights.original"):
            if int(v.numel()) != 0:
                raise RuntimeError(f"Non-empty `.original` tensor leaked in '{k}' with shape {tuple(v.shape)}!")
            continue
        if v.is_floating_point():
            total_floats += int(v.numel())
    if total_floats > int(max_micro_unique_params):
        raise RuntimeError(
            f"Compact BlockLoRA parameter budget exceeded: {total_floats:,} > {max_micro_unique_params:,}"
        )
    return total_floats


def parameterize_micro_with_shared_macro(
    micro_model: V30MicroRefinerModel,
    macro_model: ProphetFlowModel,
    rank_cfg: V35BlockLoRARankConfig,
    v32_dense_sd: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Converts `micro_model` in-place into a compact `V3.5-BlockLoRA` model sharing `macro_model`'s trunk tensors.

    If `v32_dense_sd` is provided (`Step-0` warm-start from `V3.2 Champion`), initializes:
      1. All full-rank `Micro` parameters (stem, `mix_scalars`, 1D norms/biases, and `Force/Stress/EdgeSpring/Micro/Secant` heads)
         verbatim from `v32_dense_sd` (`0` zero-init shock!);
      2. Every shared `layers.*` `2D` matrix & `1D` `e3nn.o3.Linear` tensor via exact balanced SVD (`A_0 = U_r S_r^{1/2}`,
         `B_0 = S_r^{1/2} V_r^T`) of `dW = W_{V3.2} - W_{Macro}`.
    """
    src_sd = _clean_checkpoint_sd(v32_dense_sd) if v32_dense_sd is not None else None
    if src_sd is not None:
        micro_model.load_state_dict_compat(src_sd, use_kernel=micro_model.use_kernel)

    macro_params = dict(macro_model.named_parameters())
    macro_shapes = {k: tuple(p.shape) for k, p in macro_params.items()}
    o3_specs = extract_e3nn_o3_block_specs(micro_model, macro_shapes)

    # Snapshot dense parameter names before mutating `_parameters`
    target_entries: List[Tuple[str, str, str, Any]] = []
    for pname, p_mic in list(micro_model.named_parameters()):
        if ".tp." in pname or not pname.startswith("layers."):
            continue
        if pname not in macro_params or tuple(macro_params[pname].shape) != tuple(p_mic.shape):
            continue
        mod_path, attr = pname.rsplit(".", 1)
        if pname in o3_specs:
            target_entries.append(("o3_1d", mod_path, attr, o3_specs[pname]))
        elif p_mic.ndim == 2:
            r_2d = select_2d_lora_rank(pname, tuple(p_mic.shape), rank_cfg)
            if r_2d is not None:
                target_entries.append(("mat_2d", mod_path, attr, r_2d))

    n_2d_wrapped = 0
    n_o3_wrapped = 0
    for kind, mod_path, attr, meta in target_entries:
        pname = f"{mod_path}.{attr}"
        mod = micro_model.get_submodule(mod_path)
        w_mac = macro_params[pname].detach()
        w_cur = getattr(mod, attr).detach()
        dw_init = (w_cur.float() - w_mac.float()) if src_sd is not None else None

        if kind == "mat_2d":
            lora_mod: nn.Module = SharedMatrixLoRA(w_macro=w_mac, rank=int(meta), dw_init=dw_init)
            n_2d_wrapped += 1
        else:
            lora_mod = SharedBlock1DLoRA(
                w_macro_flat=w_mac,
                blocks=meta,
                rank=int(rank_cfg.r_o3),
                dw_init_flat=dw_init,
            )
            n_o3_wrapped += 1

        # Replace dense tensor with a 0-element non-trainable placeholder BEFORE registering parametrization
        # so `parameters()` and `state_dict()` store ONLY compact `(lora_a, lora_b)`!
        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_mac.dtype, device=w_mac.device),
            requires_grad=False,
        )
        parametrize.register_parametrization(mod, attr, lora_mod, unsafe=True)

    summary = count_v35_unique_parameters(macro_model=macro_model, micro_model=micro_model)
    summary["n_2d_wrapped"] = n_2d_wrapped
    summary["n_o3_wrapped"] = n_o3_wrapped
    return summary


def build_v35_blocklora_micro_model(
    macro_model: ProphetFlowModel,
    prophet_ckpt_path: str,
    rank_cfg: V35BlockLoRARankConfig,
    n_layers: int = 6,
    cond_dim: int = 256,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    use_kernel: bool = True,
    device: Optional[torch.device] = None,
    v32_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    compact_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    max_total_cascade_params: int = 62_440_000,
) -> Tuple[V30MicroRefinerModel, Dict[str, Any]]:
    """Builds a compact `V3.5-BlockLoRA` `V30MicroRefinerModel` sharing `macro_model`'s frozen `6L` trunk."""
    if v32_init_sd is not None and compact_init_sd is not None:
        raise ValueError("Pass at most one of `v32_init_sd` or `compact_init_sd`")
    eff_dev = next(macro_model.parameters()).device if device is None else torch.device(device)
    student = V30MicroRefinerModel.from_pretrained_prophet(
        ckpt_path=prophet_ckpt_path,
        n_layers=int(n_layers),
        cond_dim=int(cond_dim),
        max_disp_A=float(max_disp_A),
        max_strain=float(max_strain),
        enable_edge_spring=bool(enable_edge_spring),
        edge_spring_cutoff=float(edge_spring_cutoff),
        edge_spring_hidden_dim=int(edge_spring_hidden_dim),
        enable_secant_memory=bool(enable_secant_memory),
        use_kernel=bool(use_kernel),
        device=eff_dev,
    )
    summary = parameterize_micro_with_shared_macro(
        micro_model=student,
        macro_model=macro_model,
        rank_cfg=rank_cfg,
        v32_dense_sd=v32_init_sd,
    )
    if compact_init_sd is not None:
        load_compact_blocklora_state_dict(student, compact_init_sd, use_kernel=use_kernel)
        rebind_blocklora_base_buffers(student, macro_model)
        summary = count_v35_unique_parameters(macro_model=macro_model, micro_model=student)

    if int(summary["total_unique_cascade_params"]) >= int(max_total_cascade_params):
        raise RuntimeError(
            f"V3.5 Total Cascade params ({summary['total_unique_cascade_params']:,}) must be strictly "
            f"< Teacher ({max_total_cascade_params:,})!"
        )
    if int(summary["shared_storage_ptr_matches"]) != int(summary["n_parametrized_tensors"]):
        raise RuntimeError(
            f"Storage pointer sharing failed: {summary['shared_storage_ptr_matches']} / {summary['n_parametrized_tensors']}"
        )
    return student, summary


def load_compact_blocklora_state_dict(
    student: V30MicroRefinerModel,
    state_dict: Mapping[str, Any],
    use_kernel: Optional[bool] = None,
) -> None:
    """Loads a compact `V3.5-BlockLoRA` state_dict cleanly across GPU (`use_kernel=True`) and CPU (`e3nn`)."""
    eff_kernel = student.use_kernel if use_kernel is None else bool(use_kernel)
    cleaned = _clean_checkpoint_sd(state_dict)
    verify_compact_blocklora_checkpoint_dict(cleaned)
    if eff_kernel:
        missing, unexpected = student.load_state_dict(cleaned, strict=False)
        bad_missing = [
            k for k in missing if ".tp." not in k and k not in ("species_cov_radii", "z_to_species_lut")
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Compact BlockLoRA load mismatch (kernel=True): missing={bad_missing}, unexpected={unexpected}"
            )
    else:
        missing, unexpected = student.load_state_dict(cleaned, strict=False)
        bad_missing = [
            k for k in missing if ".tp." not in k and k not in ("species_cov_radii", "z_to_species_lut")
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Compact BlockLoRA load mismatch (kernel=False): missing={bad_missing}, unexpected={unexpected}"
            )


@torch.no_grad()
def project_operator_dicts_to_blocklora_model_(
    target_model: V30MicroRefinerModel,
    operator_deltas_fp32: Mapping[str, torch.Tensor],
    fullrank_sd: Mapping[str, torch.Tensor],
) -> None:
    """Projects exact operator-space deltas `{pname: dW_fp32}` via balanced rank-`r` SVD into `target_model`."""
    dev = next(target_model.parameters()).device
    # 1. Load non-parametrized full-rank parameters & buffers
    own_sd = target_model.state_dict()
    merged_full: Dict[str, torch.Tensor] = {}
    for k, v in fullrank_sd.items():
        if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
            continue
        if k in own_sd and own_sd[k].shape == v.shape:
            merged_full[k] = v.to(device=own_sd[k].device, dtype=own_sd[k].dtype)
    target_model.load_state_dict(merged_full, strict=False)

    # 2. Project each parametrized module's operator delta back to exact rank-r balanced SVD factors
    for mod_name, mod in target_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            if pname not in operator_deltas_fp32:
                raise KeyError(f"Missing operator delta for '{pname}'")
            dw = operator_deltas_fp32[pname].to(device=dev, dtype=torch.float32)
            lora_mod = plist[0]
            if isinstance(lora_mod, SharedMatrixLoRA):
                a_new, b_new = balanced_svd_factors(
                    dw,
                    rank=lora_mod.rank,
                    out_dtype=lora_mod.lora_a.dtype,
                    out_device=lora_mod.lora_a.device,
                )
                lora_mod.lora_a.data.copy_(a_new)
                lora_mod.lora_b.data.copy_(b_new)
            elif isinstance(lora_mod, SharedBlock1DLoRA):
                for (s, e, (m, n)), (mode, idx) in zip(lora_mod.blocks, lora_mod.block_modes):
                    blk = dw[s:e].reshape(m, n)
                    if mode == "lora":
                        r_b = int(lora_mod.a_list[idx].shape[1])
                        a_new, b_new = balanced_svd_factors(
                            blk,
                            rank=r_b,
                            out_dtype=lora_mod.a_list[idx].dtype,
                            out_device=lora_mod.a_list[idx].device,
                        )
                        lora_mod.a_list[idx].data.copy_(a_new)
                        lora_mod.b_list[idx].data.copy_(b_new)
                    else:
                        lora_mod.dense_list[idx].data.copy_(
                            blk.to(dtype=lora_mod.dense_list[idx].dtype, device=lora_mod.dense_list[idx].device)
                        )
            else:
                raise TypeError(f"Unsupported parametrization module type: {type(lora_mod)}")


@torch.no_grad()
def extract_operator_deltas_from_model(model: V30MicroRefinerModel) -> Dict[str, torch.Tensor]:
    """Extracts `{pname: dW_fp32_cpu}` across all parametrized modules of `model`."""
    deltas: Dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            lora_mod = plist[0]
            deltas[pname] = lora_mod.delta_weight_fp32().detach().cpu()
    return deltas


@torch.no_grad()
def build_operator_svd_two_model_soup_sd(
    template_model: V30MicroRefinerModel,
    sd_a: Mapping[str, Any],
    sd_b: Mapping[str, Any],
    alpha_b: float,
) -> Dict[str, torch.Tensor]:
    """Computes exact operator-space blend `(1 - alpha_b) * dW_a + alpha_b * dW_b -> SVD_r` with ZERO cross-terms!

    Returns a compact `V3.5-BlockLoRA` state_dict (`~10.53M` floats, exact rank `<= r`).
    """
    clean_a = _clean_checkpoint_sd(sd_a)
    clean_b = _clean_checkpoint_sd(sd_b)
    verify_compact_blocklora_checkpoint_dict(clean_a)
    verify_compact_blocklora_checkpoint_dict(clean_b)

    saved_sd = {k: v.clone() for k, v in template_model.state_dict().items()}
    try:
        load_compact_blocklora_state_dict(template_model, clean_a, use_kernel=template_model.use_kernel)
        dw_a = extract_operator_deltas_from_model(template_model)

        load_compact_blocklora_state_dict(template_model, clean_b, use_kernel=template_model.use_kernel)
        dw_b = extract_operator_deltas_from_model(template_model)

        w_a = 1.0 - float(alpha_b)
        w_b = float(alpha_b)
        dw_mix = {k: (w_a * dw_a[k] + w_b * dw_b[k]) for k in dw_b.keys()}

        full_mix: Dict[str, torch.Tensor] = {}
        for k, vb in clean_b.items():
            if ".parametrizations." in k:
                continue
            va = clean_a.get(k)
            if va is not None and torch.is_floating_point(vb):
                full_mix[k] = (w_a * va.float() + w_b * vb.float()).to(dtype=vb.dtype)
            else:
                full_mix[k] = vb.clone() if isinstance(vb, torch.Tensor) else vb

        project_operator_dicts_to_blocklora_model_(
            target_model=template_model,
            operator_deltas_fp32=dw_mix,
            fullrank_sd=full_mix,
        )
        out_sd = {k: v.detach().cpu().clone() for k, v in template_model.state_dict().items() if ".tp." not in k}
        verify_compact_blocklora_checkpoint_dict(out_sd)
        return out_sd
    finally:
        template_model.load_state_dict(saved_sd, strict=False)
