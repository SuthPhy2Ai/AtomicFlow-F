"""V3.6-DualLoRA-6L (`~58.1M < 62.44M` Prophet Teacher): Single Shared Frozen `6L` Trunk + Disjoint `Macro-LoRA` & `Micro-LoRA`.

Physical & Mathematical Architecture (Unanimous 4-Agent Swarm Synthesis `#327-#330`):
  1. **Zero Trunk Duplication (`1` Shared `40.03M` Base Trunk Across BOTH Stages)**:
     - Extracts the `120` frozen `6L` trunk tensors (`layers.*` `SharedMatrixLoRAIso` + `SharedBlock1DLoRAIso` targets,
       `40,027,648` floats = `40.03M`) ONCE from `V2.7 C2` (`model_vault/v2.7_cycle02/champion.pt`).
     - Both `V3.6 Macro-LoRA` (`K=2`) and `V3.6 Micro-LoRA` (`K=2`) bind their `120` non-persistent `w_base` buffers
       directly to the EXACT SAME `base_trunk_tensors` storage (`240/240` `data_ptr()` matches = `100%` zero-copy sharing!).
  2. **Disjoint `Macro-LoRA` (`~7.6M` Macro-Unique = `~4.0M` LoRA + `3.64M` Macro Stem/Norms/Heads + `EdgeSpring`)**:
     - Attacks `Bucket 2` (`39.3%` of remaining WBM FNs untouched since `V2.7 C2`!) WITHOUT `P2-A` (`V3.4`) shared-trunk
       Macro-vs-Micro gradient tug-of-war and WITHOUT `P1-B` (`V3.3`) `0.020 A` DFT deadzone drift.
     - Uses **Unit-Isometric `gain = 1.0` Orthogonal `A_0` (`A_0^T A_0 = I_r`) + `B_0 = 0` (`dense_list = 0`,
       `edge_spring_head.out_proj = 0`)** at Step 0 (`dw_init = None`), guaranteeing:
         (a) **Bit-exact `V2.7 C2` Step-0 output parity (`max_abs_diff == 0.0`)**;
         (b) **Full-strength isometric Step-0 gradient projection `grad_B = A_0^T grad_W`** (eliminating the `50x / 2,500x`
             `gain=0.02` saddle suppression caught in `#328/#329/#330`!).
  3. **Co-Adapted `Micro-LoRA` (`10.44M` Micro-Unique, Warm-Started from `P2-B2` `54.04M` Champion)**:
     - Preserves `P2-B2` / `P2-B3`'s proven spectral regularization (`MAE = 0.02096`, `R^2 = 0.8465`, `symprec 1e-5 = 53.92%`)
       while adapting cleanly to `100%` on-policy `V3.6 Macro-LoRA (K=2)` basin-entry states.
  4. **Strict Physical `data_ptr()` Deduplicated Parameter Audit (`< 62,440,000` Prophet Teacher)**:
     - `Total Unique Cascade Params = 40.03M (Shared Base Trunk) + ~7.6M (Macro Unique) + 10.44M (Micro Unique) ~ 58.1M < 62.44M`!
"""

from __future__ import annotations

import io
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
    is_compact_blocklora_state_dict,
    select_2d_lora_rank,
    verify_compact_blocklora_checkpoint_dict,
)


class SharedMatrixLoRAIso(nn.Module):
    """Compact 2D parametrization `W = w_base + lora_a @ lora_b` with isometric `gain=1.0` zero-delta initialization."""

    def __init__(
        self,
        w_base_tensor: torch.Tensor,
        rank: int,
        dw_init: Optional[torch.Tensor] = None,
        zero_init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if w_base_tensor.ndim != 2:
            raise ValueError(f"SharedMatrixLoRAIso expects 2D tensor, got shape {tuple(w_base_tensor.shape)}")
        m, n = int(w_base_tensor.shape[0]), int(w_base_tensor.shape[1])
        r = min(int(rank), m, n)
        if r <= 0 or r * (m + n) >= m * n:
            raise ValueError(f"Invalid LoRA rank={rank} for shape {(m, n)}")

        self.shape_2d: Tuple[int, int] = (m, n)
        self.rank: int = r
        self.register_buffer("w_base", w_base_tensor.detach(), persistent=False)

        if dw_init is not None:
            a0, b0 = balanced_svd_factors(
                dw_init, rank=r, out_dtype=w_base_tensor.dtype, out_device=w_base_tensor.device
            )
        else:
            a0 = torch.empty((m, r), dtype=w_base_tensor.dtype, device=w_base_tensor.device)
            nn.init.orthogonal_(a0, gain=float(zero_init_gain))
            b0 = torch.zeros((r, n), dtype=w_base_tensor.dtype, device=w_base_tensor.device)

        self.lora_a = nn.Parameter(a0)
        self.lora_b = nn.Parameter(b0)

    def delta_weight_fp32(self) -> torch.Tensor:
        return self.lora_a.float() @ self.lora_b.float()

    def forward(self, _unused_original: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            dw = (self.lora_a.float() @ self.lora_b.float()).to(dtype=self.w_base.dtype)
            return (self.w_base + dw).contiguous()


class SharedBlock1DLoRAIso(nn.Module):
    """Compact O(3)-equivariant block-diagonal 1D `e3nn.o3.Linear` LoRA with isometric `gain=1.0` zero-delta init."""

    def __init__(
        self,
        w_base_flat: torch.Tensor,
        blocks: Sequence[Tuple[int, int, Tuple[int, int]]],
        rank: int,
        dw_init_flat: Optional[torch.Tensor] = None,
        zero_init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if w_base_flat.ndim != 1:
            raise ValueError(f"SharedBlock1DLoRAIso expects 1D tensor, got shape {tuple(w_base_flat.shape)}")
        self.total_numel = int(w_base_flat.numel())
        self.rank = int(rank)
        self.blocks: List[Tuple[int, int, Tuple[int, int]]] = [
            (int(s), int(e), (int(sh[0]), int(sh[1]))) for s, e, sh in blocks
        ]
        if not self.blocks or self.blocks[-1][1] != self.total_numel:
            raise ValueError(f"Block slices do not cover 1D weight of numel={self.total_numel}: {self.blocks}")

        self.register_buffer("w_base", w_base_flat.detach(), persistent=False)

        self.a_list = nn.ParameterList()
        self.b_list = nn.ParameterList()
        self.dense_list = nn.ParameterList()
        self.block_modes: List[Tuple[str, int]] = []

        for s, e, (m, n) in self.blocks:
            r_b = min(self.rank, m, n)
            blk_init = dw_init_flat[s:e].detach().reshape(m, n) if dw_init_flat is not None else None
            if r_b * (m + n) < m * n:
                if blk_init is not None:
                    a0, b0 = balanced_svd_factors(
                        blk_init,
                        rank=r_b,
                        out_dtype=w_base_flat.dtype,
                        out_device=w_base_flat.device,
                    )
                else:
                    a0 = torch.empty((m, r_b), dtype=w_base_flat.dtype, device=w_base_flat.device)
                    nn.init.orthogonal_(a0, gain=float(zero_init_gain))
                    b0 = torch.zeros((r_b, n), dtype=w_base_flat.dtype, device=w_base_flat.device)
                idx = len(self.a_list)
                self.a_list.append(nn.Parameter(a0))
                self.b_list.append(nn.Parameter(b0))
                self.block_modes.append(("lora", idx))
            else:
                if blk_init is not None:
                    d0 = blk_init.to(dtype=w_base_flat.dtype, device=w_base_flat.device).contiguous()
                else:
                    d0 = torch.zeros((m, n), dtype=w_base_flat.dtype, device=w_base_flat.device)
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


def _instantiate_macro_backbone(
    prophet_ckpt_path: Union[str, Path],
    n_layers: int = 6,
    cond_dim: int = 256,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_wyckoff_seed: bool = False,
    fp32_sh_and_step: bool = False,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
) -> ProphetFlowModel:
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    eff_kernel = bool(use_kernel and dev_obj.type == "cuda" and torch.cuda.is_available())
    if eff_kernel:
        return ProphetFlowModel.from_pretrained_prophet(
            ckpt_path=str(prophet_ckpt_path),
            n_layers=int(n_layers),
            cond_dim=int(cond_dim),
            use_kernel=True,
            device=dev_obj,
            enable_edge_spring=bool(enable_edge_spring),
            edge_spring_cutoff=float(edge_spring_cutoff),
            edge_spring_hidden_dim=int(edge_spring_hidden_dim),
            enable_wyckoff_seed=bool(enable_wyckoff_seed),
            fp32_sh_and_step=bool(fp32_sh_and_step),
        )
    with open(prophet_ckpt_path, "rb") as pf:
        pcfg = json.loads(pf.readline().decode())
        _ = io.BytesIO(pf.read())
    anums = [int(z) for z in pcfg["atomic_numbers"]]
    aenes = [float(pcfg["atom_energies"][str(z)]) for z in anums]
    return ProphetFlowModel(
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
        enable_edge_spring=bool(enable_edge_spring),
        edge_spring_cutoff=float(edge_spring_cutoff),
        edge_spring_hidden_dim=int(edge_spring_hidden_dim),
        enable_wyckoff_seed=bool(enable_wyckoff_seed),
        fp32_sh_and_step=bool(fp32_sh_and_step),
    ).to(dev_obj)


@torch.no_grad()
def extract_v27_base_trunk_tensors(
    v27_ckpt_path: Union[str, Path],
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    n_layers: int = 6,
    cond_dim: int = 256,
    min_2d_numel: int = 16384,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, List[Tuple[int, int, Tuple[int, int]]]]]:
    """Loads `V2.7 C2` once and splits it into:
      1. `base_trunk_tensors`: the `120` frozen `layers.*` trunk tensors (`40.03M` floats on `device`, `requires_grad=False`);
      2. `v27_non_trunk_sd`: CPU state_dict of `V2.7 C2` stem, 1D norms/biases/`mix_scalars`, and Macro heads (`3.57M` floats);
      3. `o3_specs`: exact block-diagonal layout of all `54` `e3nn.o3.Linear` 1D trunk weights.
    """
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    eff_kernel = bool(use_kernel and dev_obj.type == "cuda" and torch.cuda.is_available())
    ref_macro = _instantiate_macro_backbone(
        prophet_ckpt_path=prophet_ckpt_path,
        n_layers=n_layers,
        cond_dim=cond_dim,
        enable_edge_spring=False,
        use_kernel=eff_kernel,
        device=dev_obj,
    )
    payload = torch.load(v27_ckpt_path, map_location="cpu", weights_only=False)
    v27_sd = _clean_checkpoint_sd(payload, prefer_ema=True)
    ref_macro.load_state_dict_compat(v27_sd, use_kernel=eff_kernel)
    ref_macro.eval()
    ref_macro.requires_grad_(False)

    param_shapes = {k: tuple(p.shape) for k, p in ref_macro.named_parameters() if ".tp." not in k}
    o3_specs = extract_e3nn_o3_block_specs(ref_macro, param_shapes)
    probe_rank_cfg = V35BlockLoRARankConfig(
        r_rad_last=32, r_rad_mid=20, r_ffn1=16, r_ffn0=12, r_o3=14, r_ada=16, min_2d_numel=int(min_2d_numel)
    )

    base_trunk_tensors: Dict[str, torch.Tensor] = {}
    for pname, p in ref_macro.named_parameters():
        if ".tp." in pname or not pname.startswith("layers."):
            continue
        is_o3 = pname in o3_specs
        is_2d = (not is_o3) and p.ndim == 2 and (select_2d_lora_rank(pname, tuple(p.shape), probe_rank_cfg) is not None)
        if is_o3 or is_2d:
            t = p.detach().to(device=dev_obj).contiguous()
            t.requires_grad_(False)
            base_trunk_tensors[pname] = t

    v27_non_trunk_sd: Dict[str, torch.Tensor] = {}
    for k, v in ref_macro.state_dict().items():
        if ".tp." in k or k.endswith("species_cov_radii") or k in base_trunk_tensors:
            continue
        v27_non_trunk_sd[k] = v.detach().cpu().clone()

    del ref_macro, payload
    return base_trunk_tensors, v27_non_trunk_sd, o3_specs


def rebind_blocklora_base_dict(
    model: nn.Module,
    base_trunk_tensors: Mapping[str, torch.Tensor],
) -> int:
    """Binds every `SharedMatrixLoRA*` / `SharedBlock1DLoRA*` `.w_base` directly to `base_trunk_tensors` storage."""
    n_rebound = 0
    for mod_name, mod in model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            if pname not in base_trunk_tensors:
                raise KeyError(f"Missing shared base trunk tensor for parametrized '{pname}'")
            w_base = base_trunk_tensors[pname].detach()
            lora_mod = plist[0]
            if tuple(lora_mod.w_base.shape) != tuple(w_base.shape):
                raise ValueError(f"Shape mismatch on '{pname}': {lora_mod.w_base.shape} vs {w_base.shape}")
            lora_mod._buffers["w_base"] = w_base
            n_rebound += 1
    return n_rebound


def parameterize_model_with_shared_trunk(
    target_model: nn.Module,
    base_trunk_tensors: Mapping[str, torch.Tensor],
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    rank_cfg: V35BlockLoRARankConfig,
    dense_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    compute_svd_delta_from_dense: bool = False,
    zero_init_gain: float = 1.0,
    allow_missing_v33_heads: bool = False,
) -> Tuple[int, int]:
    """Wraps all `120` shared `layers.*` tensors on `target_model` (`ProphetFlowModel` or `V30MicroRefinerModel`)."""
    if dense_init_sd is not None:
        cleaned_init = _clean_checkpoint_sd(dense_init_sd)
        if isinstance(target_model, ProphetFlowModel):
            target_model.load_state_dict_compat(
                cleaned_init,
                use_kernel=target_model.use_kernel,
                allow_missing_v33_heads=bool(allow_missing_v33_heads),
            )
        else:
            target_model.load_state_dict_compat(cleaned_init, use_kernel=target_model.use_kernel)

    target_entries: List[Tuple[str, str, str, Any]] = []
    for pname, p_cur in list(target_model.named_parameters()):
        if ".tp." in pname or pname not in base_trunk_tensors:
            continue
        w_base = base_trunk_tensors[pname]
        if tuple(w_base.shape) != tuple(p_cur.shape):
            continue
        mod_path, attr = pname.rsplit(".", 1)
        if pname in o3_specs:
            target_entries.append(("o3_1d", mod_path, attr, o3_specs[pname]))
        elif p_cur.ndim == 2:
            r_2d = select_2d_lora_rank(pname, tuple(p_cur.shape), rank_cfg)
            if r_2d is not None:
                target_entries.append(("mat_2d", mod_path, attr, r_2d))

    n_2d_wrapped = 0
    n_o3_wrapped = 0
    for kind, mod_path, attr, meta in target_entries:
        pname = f"{mod_path}.{attr}"
        mod = target_model.get_submodule(mod_path)
        w_base = base_trunk_tensors[pname].detach()
        w_cur = getattr(mod, attr).detach()
        dw_init = (w_cur.float() - w_base.float()) if compute_svd_delta_from_dense else None

        if kind == "mat_2d":
            lora_mod: nn.Module = SharedMatrixLoRAIso(
                w_base_tensor=w_base,
                rank=int(meta),
                dw_init=dw_init,
                zero_init_gain=float(zero_init_gain),
            )
            n_2d_wrapped += 1
        else:
            lora_mod = SharedBlock1DLoRAIso(
                w_base_flat=w_base,
                blocks=meta,
                rank=int(rank_cfg.r_o3),
                dw_init_flat=dw_init,
                zero_init_gain=float(zero_init_gain),
            )
            n_o3_wrapped += 1

        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_base.dtype, device=w_base.device),
            requires_grad=False,
        )
        parametrize.register_parametrization(mod, attr, lora_mod, unsafe=True)

    return n_2d_wrapped, n_o3_wrapped


def load_compact_blocklora_any_model(
    model: nn.Module,
    state_dict: Mapping[str, Any],
    max_unique_params: int = 14_000_000,
) -> int:
    """Loads a verified compact BlockLoRA state_dict into either `ProphetFlowModel` or `V30MicroRefinerModel`."""
    cleaned = _clean_checkpoint_sd(state_dict)
    n_floats = verify_compact_blocklora_checkpoint_dict(cleaned, max_micro_unique_params=int(max_unique_params))
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    bad_missing = [
        k for k in missing if ".tp." not in k and k not in ("species_cov_radii", "z_to_species_lut")
    ]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Compact V3.6 BlockLoRA load mismatch on {type(model).__name__}: "
            f"missing={bad_missing}, unexpected={unexpected}"
        )
    return n_floats


def _count_adapter_model_params(
    model: nn.Module,
    base_trunk_tensors: Mapping[str, torch.Tensor],
) -> Dict[str, int]:
    lora_numel = 0
    fullrank_numel = 0
    zero_placeholders = 0
    for n, p in model.named_parameters():
        if ".tp." in n:
            continue
        if p.numel() == 0:
            zero_placeholders += 1
            continue
        if ".parametrizations." in n:
            lora_numel += int(p.numel())
        else:
            fullrank_numel += int(p.numel())
    ptr_matches = 0
    total_param_mods = 0
    for mod_name, mod in model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            total_param_mods += 1
            pname = f"{mod_name}.{attr}"
            if pname in base_trunk_tensors and plist[0].w_base.data_ptr() == base_trunk_tensors[pname].data_ptr():
                ptr_matches += 1
    return {
        "unique_params": lora_numel + fullrank_numel,
        "lora_params": lora_numel,
        "fullrank_params": fullrank_numel,
        "n_zero_placeholders": zero_placeholders,
        "n_parametrized_tensors": total_param_mods,
        "shared_ptr_matches": ptr_matches,
    }


def count_v36_duallora_unique_parameters(
    base_trunk_tensors: Mapping[str, torch.Tensor],
    macro_model: ProphetFlowModel,
    micro_model: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Counts TRUE physical deduplicated unique parameters (`data_ptr()`-verified) across `V3.6-DualLoRA`."""
    shared_trunk_params = sum(int(t.numel()) for t in base_trunk_tensors.values())
    mac_stats = _count_adapter_model_params(macro_model, base_trunk_tensors)
    mic_stats = (
        _count_adapter_model_params(micro_model, base_trunk_tensors)
        if micro_model is not None
        else {
            "unique_params": 0,
            "lora_params": 0,
            "fullrank_params": 0,
            "n_zero_placeholders": 0,
            "n_parametrized_tensors": 0,
            "shared_ptr_matches": 0,
        }
    )

    # Physical pointer-deduplicated float count across `base_trunk_tensors` + `macro_model` + `micro_model`
    seen_ptrs: Dict[int, int] = {}
    for t in base_trunk_tensors.values():
        if t.numel() > 0:
            seen_ptrs[int(t.data_ptr())] = int(t.numel())
    for m in ([macro_model] + ([micro_model] if micro_model is not None else [])):
        for n, p in m.named_parameters():
            if ".tp." in n or p.numel() == 0:
                continue
            seen_ptrs[int(p.data_ptr())] = int(p.numel())
        for bn, b in m.named_buffers():
            if bn.endswith(".w_base") and b.numel() > 0:
                seen_ptrs[int(b.data_ptr())] = int(b.numel())

    ptr_dedup_total = sum(seen_ptrs.values())
    logical_total = shared_trunk_params + mac_stats["unique_params"] + mic_stats["unique_params"]
    if ptr_dedup_total != logical_total:
        raise RuntimeError(
            f"Physical pointer deduplication mismatch: ptr_dedup_total={ptr_dedup_total:,} vs logical_total={logical_total:,}!"
        )

    return {
        "shared_base_trunk_params": shared_trunk_params,
        "n_shared_trunk_tensors": len(base_trunk_tensors),
        "macro_unique_params": mac_stats["unique_params"],
        "macro_lora_params": mac_stats["lora_params"],
        "macro_fullrank_params": mac_stats["fullrank_params"],
        "macro_shared_ptr_matches": mac_stats["shared_ptr_matches"],
        "macro_n_parametrized": mac_stats["n_parametrized_tensors"],
        "macro_effective_single_stage_params": shared_trunk_params + mac_stats["unique_params"],
        "micro_unique_params": mic_stats["unique_params"],
        "micro_lora_params": mic_stats["lora_params"],
        "micro_fullrank_params": mic_stats["fullrank_params"],
        "micro_shared_ptr_matches": mic_stats["shared_ptr_matches"],
        "micro_n_parametrized": mic_stats["n_parametrized_tensors"],
        "total_unique_cascade_params": logical_total,
        "physical_dedup_float_params": ptr_dedup_total,
    }


def build_v36_blocklora_macro_model(
    base_trunk_tensors: Mapping[str, torch.Tensor],
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    prophet_ckpt_path: Union[str, Path],
    macro_rank_cfg: V35BlockLoRARankConfig,
    v27_non_trunk_sd: Optional[Mapping[str, torch.Tensor]] = None,
    compact_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    n_layers: int = 6,
    cond_dim: int = 256,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_wyckoff_seed: bool = False,
    fp32_sh_and_step: bool = False,
    zero_init_gain: float = 1.0,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_macro_effective_params: int = 52_000_000,
) -> Tuple[ProphetFlowModel, Dict[str, Any]]:
    """Builds `V3.6 Macro-LoRA` (`ProphetFlowModel` + `EdgeSpring`) sharing `base_trunk_tensors` (`120/120` ptrs)."""
    first_t = next(iter(base_trunk_tensors.values()))
    eff_dev = first_t.device if device is None else torch.device(device)
    eff_kernel = bool(use_kernel and eff_dev.type == "cuda" and torch.cuda.is_available())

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
        device=eff_dev,
    )
    if v27_non_trunk_sd is not None and compact_init_sd is None:
        full_v27_sd: Dict[str, torch.Tensor] = dict(v27_non_trunk_sd)
        for k, t in base_trunk_tensors.items():
            full_v27_sd[k] = t.detach().cpu()
        dense_sd: Optional[Dict[str, torch.Tensor]] = full_v27_sd
    else:
        dense_sd = None

    parameterize_model_with_shared_trunk(
        target_model=macro_model,
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        rank_cfg=macro_rank_cfg,
        dense_init_sd=dense_sd,
        compute_svd_delta_from_dense=False,
        zero_init_gain=float(zero_init_gain),
        allow_missing_v33_heads=True,
    )
    if compact_init_sd is not None:
        load_compact_blocklora_any_model(macro_model, compact_init_sd, max_unique_params=12_000_000)
        rebind_blocklora_base_dict(macro_model, base_trunk_tensors)

    summary = count_v36_duallora_unique_parameters(base_trunk_tensors=base_trunk_tensors, macro_model=macro_model)
    if int(summary["macro_shared_ptr_matches"]) != int(summary["n_shared_trunk_tensors"]):
        raise RuntimeError(
            f"Macro-LoRA shared pointer mismatch: {summary['macro_shared_ptr_matches']} / {summary['n_shared_trunk_tensors']}"
        )
    if int(summary["macro_effective_single_stage_params"]) > int(max_macro_effective_params):
        raise RuntimeError(
            f"Macro-LoRA effective params ({summary['macro_effective_single_stage_params']:,}) exceed {max_macro_effective_params:,}"
        )
    return macro_model, summary


def build_v36_blocklora_micro_model(
    base_trunk_tensors: Mapping[str, torch.Tensor],
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    macro_model: ProphetFlowModel,
    prophet_ckpt_path: Union[str, Path],
    micro_rank_cfg: V35BlockLoRARankConfig,
    compact_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    v32_dense_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    n_layers: int = 6,
    cond_dim: int = 256,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_total_cascade_params: int = 62_440_000,
) -> Tuple[V30MicroRefinerModel, Dict[str, Any]]:
    """Builds `V3.6 Micro-LoRA` sharing the EXACT SAME `base_trunk_tensors` as `macro_model` (`Total < 62.44M`!)."""
    if compact_init_sd is not None and v32_dense_init_sd is not None:
        raise ValueError("Pass at most one of `compact_init_sd` or `v32_dense_init_sd`")
    first_t = next(iter(base_trunk_tensors.values()))
    eff_dev = first_t.device if device is None else torch.device(device)
    eff_kernel = bool(use_kernel and eff_dev.type == "cuda" and torch.cuda.is_available())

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
        use_kernel=eff_kernel,
        device=eff_dev,
    )
    parameterize_model_with_shared_trunk(
        target_model=micro_model,
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        rank_cfg=micro_rank_cfg,
        dense_init_sd=v32_dense_init_sd,
        compute_svd_delta_from_dense=(v32_dense_init_sd is not None),
        zero_init_gain=1.0,
        allow_missing_v33_heads=False,
    )
    if compact_init_sd is not None:
        load_compact_blocklora_any_model(micro_model, compact_init_sd, max_unique_params=14_000_000)
        rebind_blocklora_base_dict(micro_model, base_trunk_tensors)

    summary = count_v36_duallora_unique_parameters(
        base_trunk_tensors=base_trunk_tensors,
        macro_model=macro_model,
        micro_model=micro_model,
    )
    if int(summary["micro_shared_ptr_matches"]) != int(summary["n_shared_trunk_tensors"]):
        raise RuntimeError(
            f"Micro-LoRA shared pointer mismatch: {summary['micro_shared_ptr_matches']} / {summary['n_shared_trunk_tensors']}"
        )
    if int(summary["total_unique_cascade_params"]) >= int(max_total_cascade_params):
        raise RuntimeError(
            f"V3.6 Total Cascade params ({summary['total_unique_cascade_params']:,}) must be strictly "
            f"< Teacher ({max_total_cascade_params:,})!"
        )
    return micro_model, summary


@torch.no_grad()
def extract_operator_deltas_generic(model: nn.Module) -> Dict[str, torch.Tensor]:
    deltas: Dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            deltas[pname] = plist[0].delta_weight_fp32().detach().cpu()
    return deltas


@torch.no_grad()
def project_operator_dicts_generic_(
    target_model: nn.Module,
    operator_deltas_fp32: Mapping[str, torch.Tensor],
    fullrank_sd: Mapping[str, torch.Tensor],
) -> None:
    """Projects exact operator-space deltas `{pname: dW_fp32}` via balanced rank-`r` SVD into `target_model`."""
    dev = next(target_model.parameters()).device
    own_sd = target_model.state_dict()
    merged_full: Dict[str, torch.Tensor] = {}
    for k, v in fullrank_sd.items():
        if ".parametrizations." in k or ".tp." in k or k.endswith("species_cov_radii"):
            continue
        if k in own_sd and own_sd[k].shape == v.shape:
            merged_full[k] = v.to(device=own_sd[k].device, dtype=own_sd[k].dtype)
    target_model.load_state_dict(merged_full, strict=False)

    for mod_name, mod in target_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            pname = f"{mod_name}.{attr}"
            if pname not in operator_deltas_fp32:
                raise KeyError(f"Missing operator delta for '{pname}'")
            dw = operator_deltas_fp32[pname].to(device=dev, dtype=torch.float32)
            lora_mod = plist[0]
            if hasattr(lora_mod, "lora_a") and hasattr(lora_mod, "lora_b"):
                a_new, b_new = balanced_svd_factors(
                    dw,
                    rank=int(lora_mod.rank),
                    out_dtype=lora_mod.lora_a.dtype,
                    out_device=lora_mod.lora_a.device,
                )
                lora_mod.lora_a.data.copy_(a_new)
                lora_mod.lora_b.data.copy_(b_new)
            elif hasattr(lora_mod, "blocks") and hasattr(lora_mod, "block_modes"):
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
                raise TypeError(f"Unsupported LoRA module type: {type(lora_mod)}")


@torch.no_grad()
def build_operator_svd_soup_generic_sd(
    template_model: nn.Module,
    sd_a: Mapping[str, Any],
    sd_b: Mapping[str, Any],
    alpha_b: float,
    max_unique_params: int = 14_000_000,
) -> Dict[str, torch.Tensor]:
    """Exact operator-space soup `(1 - alpha_b) * dW_a + alpha_b * dW_b -> SVD_r` (`0` cross-terms)."""
    clean_a = _clean_checkpoint_sd(sd_a)
    clean_b = _clean_checkpoint_sd(sd_b)
    verify_compact_blocklora_checkpoint_dict(clean_a, max_micro_unique_params=max_unique_params)
    verify_compact_blocklora_checkpoint_dict(clean_b, max_micro_unique_params=max_unique_params)

    saved_sd = {k: v.clone() for k, v in template_model.state_dict().items()}
    try:
        load_compact_blocklora_any_model(template_model, clean_a, max_unique_params=max_unique_params)
        dw_a = extract_operator_deltas_generic(template_model)

        load_compact_blocklora_any_model(template_model, clean_b, max_unique_params=max_unique_params)
        dw_b = extract_operator_deltas_generic(template_model)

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

        project_operator_dicts_generic_(
            target_model=template_model,
            operator_deltas_fp32=dw_mix,
            fullrank_sd=full_mix,
        )
        out_sd = {
            k: v.detach().cpu().clone()
            for k, v in template_model.state_dict().items()
            if ".tp." not in k and not k.endswith("species_cov_radii")
        }
        verify_compact_blocklora_checkpoint_dict(out_sd, max_micro_unique_params=max_unique_params)
        return out_sd
    finally:
        template_model.load_state_dict(saved_sd, strict=False)


@torch.no_grad()
def build_v36_macro_soup_with_v27_anchor_sd(
    template_macro_model: ProphetFlowModel,
    v27_non_trunk_sd: Mapping[str, torch.Tensor],
    sd_macro_b: Mapping[str, Any],
    alpha_b: float,
    max_unique_params: int = 12_000_000,
) -> Dict[str, torch.Tensor]:
    """Interpolates `V3.6 Macro-LoRA` (`dW_b`, `sd_b`) cleanly toward `V2.7 C2` (`dW=0`, `v27_non_trunk_sd`).

    At `alpha_b = 0.0`, recovers exact `V2.7 C2` (`dW = 0`, `edge_spring_head.out_proj = 0`);
    for `alpha_b in (0, 1]`, scales `dW_mix = alpha_b * dW_b` (`rank <= r` exact!) and blends stem/heads linearly.
    """
    clean_b = _clean_checkpoint_sd(sd_macro_b)
    verify_compact_blocklora_checkpoint_dict(clean_b, max_micro_unique_params=max_unique_params)

    saved_sd = {k: v.clone() for k, v in template_macro_model.state_dict().items()}
    try:
        load_compact_blocklora_any_model(template_macro_model, clean_b, max_unique_params=max_unique_params)
        dw_b = extract_operator_deltas_generic(template_macro_model)

        w_a = 1.0 - float(alpha_b)
        w_b = float(alpha_b)
        dw_mix = {k: (w_b * dw) for k, dw in dw_b.items()}

        full_mix: Dict[str, torch.Tensor] = {}
        for k, vb in clean_b.items():
            if ".parametrizations." in k:
                continue
            if k in v27_non_trunk_sd and torch.is_floating_point(vb):
                va = v27_non_trunk_sd[k]
                full_mix[k] = (w_a * va.float() + w_b * vb.float()).to(dtype=vb.dtype)
            elif k.startswith("edge_spring_head.out_proj.") and torch.is_floating_point(vb):
                full_mix[k] = (w_b * vb.float()).to(dtype=vb.dtype)
            else:
                full_mix[k] = vb.clone() if isinstance(vb, torch.Tensor) else vb

        project_operator_dicts_generic_(
            target_model=template_macro_model,
            operator_deltas_fp32=dw_mix,
            fullrank_sd=full_mix,
        )
        out_sd = {
            k: v.detach().cpu().clone()
            for k, v in template_macro_model.state_dict().items()
            if ".tp." not in k and not k.endswith("species_cov_radii")
        }
        verify_compact_blocklora_checkpoint_dict(out_sd, max_micro_unique_params=max_unique_params)
        return out_sd
    finally:
        template_macro_model.load_state_dict(saved_sd, strict=False)


__all__ = [
    "SharedMatrixLoRAIso",
    "SharedBlock1DLoRAIso",
    "extract_v27_base_trunk_tensors",
    "rebind_blocklora_base_dict",
    "parameterize_model_with_shared_trunk",
    "load_compact_blocklora_any_model",
    "count_v36_duallora_unique_parameters",
    "build_v36_blocklora_macro_model",
    "build_v36_blocklora_micro_model",
    "extract_operator_deltas_generic",
    "project_operator_dicts_generic_",
    "build_operator_svd_soup_generic_sd",
    "build_v36_macro_soup_with_v27_anchor_sd",
]
