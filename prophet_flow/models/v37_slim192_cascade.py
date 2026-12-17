"""V3.7-Slim192-lmax4-6L (`~28.9M < 0.5x` Prophet Teacher `62.44M`): True Width-Slimmed `lmax=4` `6L` Pure-Student Cascade.

Physical & Mathematical Architecture (Unanimous 4-Agent Swarm Blueprint `#343-#346`):
  1. **True Width + Latency Slimming Preserving Full $T_d / O_h$ ($l=3, 4$) Crystal-Field Harmonics**:
     - `SLIM192_HIDDEN_IRREPS = "192x0e + 64x1o + 48x2e + 24x3o + 16x4e"` (`dim = 936` vs `1376`, `num_ch = 344` vs `480`,
       `scalar_dim = 192`, `cond_dim = 192`, `n_layers = 6`, `cutoffs = [3.0, 7.0]`).
     - Stage-1 `Slim192 Macro` (`ProphetFlowModel`, `6L` Dense + `MacroPairwiseEdgeSpringHead`): **`23.69M`** floats
       (`21.84M` across `120` `layers.*` trunk tensors + `1.85M` stem/norms/heads).
     - Stage-2 `Slim192 BlockLoRA Micro` (`V30MicroRefinerModel`, `6L` Secant + `EdgeSpring`): binds `100%` (`120/120`
       `data_ptr()` matches!) of its frozen `w_base` buffers directly to `Slim192 Macro`'s `21.84M` `layers.*` parameters,
       adding only **`~5.25M`** `Micro-Unique` parameters (`~2.74M` `Block-SVD-LoRA` + `2.51M` Micro stem/norms/heads) ->
       **Total Physical Deduplicated Cascade = `~28.94M < 31.22M` (`< 0.5x` Prophet Teacher `62.44M`, `-67.2%` vs `88.19M V3.2`)**!
  2. **Exact Commuting $O(3)$-Equivariant Coordinate-Selector Warm-Start (`#346`)**:
     - Dense orthogonal PCA $Q_l$ does NOT commute with `uvu` `ChannelWiseTensorProduct` (`Q^T diag(w) Q`) or `EQFFN`
       per-channel quadratic norms `mean_m(x_{c,m}^2)` and per-channel `SiLU` gates.
     - Importance-ranked coordinate selection $P_{S_l} in {0, 1}^{C_l x C'_l}$ (`192/256, 64/96, 48/64, 24/32, 16/32`)
       commutes **100% exactly** with Wigner $D^{(l)}(R)$, `uvu` diagonal channel products, `RMSLayerNorm`, `Gate`, and `EQFFN`
       (including `EQFFN`'s swapped `[norms, scalars]` in `mlp.0` vs `[scalars, gates]` in `mlp.2`!).
  3. **Zero-Shock Stage-2 Step-0 Initialization (`[P1-T5]`)**:
     - Copies `Slim192 Macro` stem + `aux_energy_head` + `1D` norms/biases/`mix_scalars`, coordinate-slices
       `force_distill_head` & `stress_distill_head` from `V3.6 Micro Champion`, initializes `Micro-LoRA` with unit-isometric
       `gain = 1.0` `A_0^T A_0 = I_r, B_0 = 0` (`wd = 0.0`), and zeros the 6 final Micro displacement/strain/spring/secant
       output projections -> **bit-exact `Slim192 Macro (K=2)` output at Step 0 (`0.0 mA` shock!)**.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
from e3nn import o3

from prophet_flow.models.mcsd_flow_backbone import DEFAULT_PROPHET_CKPT, ProphetFlowModel
from prophet_flow.models.v30_micro_refiner import V30MicroRefinerModel
from prophet_flow.models.v35_blocklora_micro import (
    V35BlockLoRARankConfig,
    _clean_checkpoint_sd,
    extract_e3nn_o3_block_specs,
    select_2d_lora_rank,
    verify_compact_blocklora_checkpoint_dict,
)
from prophet_flow.models.v36_duallora_cascade import (
    SharedBlock1DLoRAIso,
    SharedMatrixLoRAIso,
    load_compact_blocklora_any_model,
    parameterize_model_with_shared_trunk,
    rebind_blocklora_base_dict,
)

SLIM192_HIDDEN_IRREPS = "192x0e + 64x1o + 48x2e + 24x3o + 16x4e"
SLIM192_SCALAR_DIM = 192
SLIM192_COND_DIM = 192
V37_MAX_TOTAL_CASCADE_PARAMS = 31_220_000  # strictly < 0.5x Prophet Teacher (62.44M)


def _read_prophet_header_cfg(prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT) -> Tuple[Dict[str, Any], List[int], List[float]]:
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


def instantiate_v37_slim192_macro_model(
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    hidden_irreps: str = SLIM192_HIDDEN_IRREPS,
    n_layers: int = 6,
    cond_dim: int = SLIM192_COND_DIM,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_wyckoff_seed: bool = False,
    fp32_sh_and_step: bool = False,
    use_kernel: Optional[bool] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> ProphetFlowModel:
    """Constructs `ProphetFlowModel` directly with `Slim192` irreps (`[P0-T2]`: bypasses `from_pretrained_prophet`)."""
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev_obj.type == "cuda" and dev_obj.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(dev_obj)
    eff_kernel = bool((True if use_kernel is None else use_kernel) and dev_obj.type == "cuda" and torch.cuda.is_available())

    pcfg, anums, aenes = _read_prophet_header_cfg(prophet_ckpt_path)
    model = ProphetFlowModel(
        n_species=len(anums),
        lmax=int(pcfg["lmax"]),
        hidden_irreps=str(hidden_irreps),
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
        use_kernel=eff_kernel,
        model_name=pcfg.get("model_name", "prophet-06"),
        cond_dim=int(cond_dim),
        enable_edge_spring=bool(enable_edge_spring),
        edge_spring_cutoff=float(edge_spring_cutoff),
        edge_spring_hidden_dim=int(edge_spring_hidden_dim),
        enable_wyckoff_seed=bool(enable_wyckoff_seed),
        fp32_sh_and_step=bool(fp32_sh_and_step),
    )
    # Copy exact radial Gaussian offsets & atom_energies from Prophet checkpoint if present on disk
    ckpt_p = Path(prophet_ckpt_path)
    if ckpt_p.is_file():
        with open(ckpt_p, "rb") as pf:
            _ = pf.readline()
            raw_sd = torch.load(io.BytesIO(pf.read()), map_location="cpu")
        with torch.no_grad():
            for i_c in range(len(model.cutoffs)):
                k_off = f"edge_radial_fn.{i_c}.offset"
                if k_off in raw_sd and hasattr(model, "edge_radial_fn"):
                    model.edge_radial_fn[i_c].offset.copy_(raw_sd[k_off])
            if "atom_energies" in raw_sd:
                model.aux_energy_head.atom_energies.copy_(raw_sd["atom_energies"])
    return model.to(dev_obj)


def instantiate_v37_slim192_micro_backbone(
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    hidden_irreps: str = SLIM192_HIDDEN_IRREPS,
    n_layers: int = 6,
    cond_dim: int = SLIM192_COND_DIM,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    use_kernel: Optional[bool] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> V30MicroRefinerModel:
    """Constructs `V30MicroRefinerModel` directly with `Slim192` irreps (`[P0-T2]`)."""
    dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev_obj.type == "cuda" and dev_obj.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(dev_obj)
    eff_kernel = bool((True if use_kernel is None else use_kernel) and dev_obj.type == "cuda" and torch.cuda.is_available())

    pcfg, anums, aenes = _read_prophet_header_cfg(prophet_ckpt_path)
    model = V30MicroRefinerModel(
        n_species=len(anums),
        lmax=int(pcfg["lmax"]),
        hidden_irreps=str(hidden_irreps),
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
        use_kernel=eff_kernel,
        model_name=pcfg.get("model_name", "prophet-06"),
        cond_dim=int(cond_dim),
        max_disp_A=float(max_disp_A),
        max_strain=float(max_strain),
        enable_edge_spring=bool(enable_edge_spring),
        edge_spring_cutoff=float(edge_spring_cutoff),
        edge_spring_hidden_dim=int(edge_spring_hidden_dim),
        enable_secant_memory=bool(enable_secant_memory),
    )
    ckpt_p = Path(prophet_ckpt_path)
    if ckpt_p.is_file():
        with open(ckpt_p, "rb") as pf:
            _ = pf.readline()
            raw_sd = torch.load(io.BytesIO(pf.read()), map_location="cpu")
        with torch.no_grad():
            for i_c in range(len(model.cutoffs)):
                k_off = f"edge_radial_fn.{i_c}.offset"
                if k_off in raw_sd and hasattr(model, "edge_radial_fn"):
                    model.edge_radial_fn[i_c].offset.copy_(raw_sd[k_off])
            if "atom_energies" in raw_sd:
                model.aux_energy_head.atom_energies.copy_(raw_sd["atom_energies"])
    return model.to(dev_obj)


def _topk_sorted_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    if k > scores.numel():
        raise ValueError(f"Cannot select k={k} from {scores.numel()} channels")
    if k == scores.numel():
        return torch.arange(k, dtype=torch.long)
    idx = torch.topk(scores.detach().float().cpu(), k=int(k), largest=True, sorted=False).indices
    return torch.sort(idx).values.long()


@torch.no_grad()
def compute_v36_weight_channel_selectors(
    src_macro: ProphetFlowModel,
    dst_irreps: Union[str, o3.Irreps] = SLIM192_HIDDEN_IRREPS,
    dst_cond_dim: int = SLIM192_COND_DIM,
) -> Dict[str, torch.Tensor]:
    """Deterministic weight-energy channel selector $P_{S_l}$ (`0` dataset dependency; exact $O(3)$ equivariance)."""
    irr_src = o3.Irreps(src_macro.hidden_irreps)
    irr_dst = o3.Irreps(dst_irreps)
    if len(irr_src) != len(irr_dst):
        raise ValueError(f"Irrep block count mismatch: {irr_src} vs {irr_dst}")

    src_muls = [mul for mul, _ in irr_src]
    dst_muls = [mul for mul, _ in irr_dst]

    # Accumulate Frobenius / norm importance per irrep multiplicity channel across all layers
    scores_l = [torch.zeros((m,), dtype=torch.float64) for m in src_muls]
    scores_l[0].add_(src_macro.node_z_emb_fn1.weight.detach().float().cpu().pow(2).mean(dim=0).double())
    scores_l[0].add_(src_macro.node_z_emb_fn2.weight.detach().float().cpu().pow(2).mean(dim=0).double())

    for blk in src_macro.layers:
        for i_c in range(len(blk.cutoffs)):
            for idx_l in range(len(src_muls)):
                aw = blk.norm[i_c].affine_weight[idx_l].detach().float().cpu().abs().double()
                scores_l[idx_l].add_(aw)
            # Also include eq_ffn.linear1 diagonal block Frobenius norms
            lin1 = blk.eq_ffn[i_c].linear1
            w1 = lin1.weight.detach().float().cpu().double()
            off = 0
            for ins in lin1.instructions:
                m_i, n_i = ins.path_shape
                blk_w = w1[off : off + m_i * n_i].view(m_i, n_i)
                scores_l[ins.i_in].add_(blk_w.pow(2).mean(dim=1))
                scores_l[ins.i_out].add_(blk_w.pow(2).mean(dim=0))
                off += m_i * n_i

    cond_scores = src_macro.completion_embedder.mlp[2].weight.detach().float().cpu().pow(2).mean(dim=1).double()
    for blk in src_macro.layers:
        cond_scores.add_(blk.ada_proj.weight.detach().float().cpu().pow(2).mean(dim=0).double())

    selectors: Dict[str, torch.Tensor] = {
        f"S_{idx_l}": _topk_sorted_indices(scores_l[idx_l], dst_muls[idx_l])
        for idx_l in range(len(src_muls))
    }
    selectors["S_cond"] = _topk_sorted_indices(cond_scores, int(dst_cond_dim))
    return selectors


@torch.no_grad()
def compute_v36_activation_channel_selectors(
    src_macro: ProphetFlowModel,
    calib_batches: Sequence[Mapping[str, Any]],
    dst_irreps: Union[str, o3.Irreps] = SLIM192_HIDDEN_IRREPS,
    dst_cond_dim: int = SLIM192_COND_DIM,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, torch.Tensor]:
    """Ranks channels $S_l$ (`192/256, 64/96, 48/64, 24/32, 16/32`) by empirical activation energy $E[||h_{l,c}||^2]$ (`#346`)."""
    if not calib_batches:
        return compute_v36_weight_channel_selectors(src_macro, dst_irreps=dst_irreps, dst_cond_dim=dst_cond_dim)

    dev_obj = next(src_macro.parameters()).device if device is None else torch.device(device)
    irr_src = o3.Irreps(src_macro.hidden_irreps)
    irr_dst = o3.Irreps(dst_irreps)
    src_muls = [mul for mul, _ in irr_src]
    src_dims = [ir.dim for _, ir in irr_src]
    dst_muls = [mul for mul, _ in irr_dst]

    energy_l = [torch.zeros((m,), dtype=torch.float64) for m in src_muls]
    cond_energy = torch.zeros((int(src_macro.cond_dim),), dtype=torch.float64)
    n_nodes_tot = 0

    src_macro.eval()
    with parametrize.cached():
        for b in calib_batches:
            sp = b["species"].to(dev_obj, dtype=torch.long)
            fc = b.get("frac_t", b.get("frac_0", b.get("frac_coords"))).to(dev_obj, dtype=torch.float32)
            cl = b.get("cell_t", b.get("cell_0", b.get("cell"))).to(dev_obj, dtype=torch.float32)
            bt = b["batch"].to(dev_obj, dtype=torch.long)
            lam = b.get("lam", 0.5)
            if torch.is_tensor(lam):
                lam = lam.to(dev_obj, dtype=torch.float32)

            out = src_macro(species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam, return_hidden=True)
            h_dict = out.get("hidden", {})
            for h_sc, h_irr in h_dict.values():
                s_cpu = h_sc.detach().float().cpu().double()
                energy_l[0].add_(s_cpu.pow(2).sum(dim=0))
                h_cpu = h_irr.detach().float().cpu().double()
                off = 0
                for idx_l, (mul, d_ir) in enumerate(zip(src_muls, src_dims)):
                    seg = h_cpu[:, off : off + mul * d_ir].view(-1, mul, d_ir)
                    energy_l[idx_l].add_(seg.pow(2).mean(dim=-1).sum(dim=0))
                    off += mul * d_ir
                n_nodes_tot += int(h_cpu.shape[0])

            B_g = int(cl.shape[0])
            lam_t = torch.full((B_g,), float(lam), device=dev_obj) if not torch.is_tensor(lam) else lam.view(-1)
            c_vec = src_macro.completion_embedder(lam_t).detach().float().cpu().double()
            cond_energy.add_(c_vec.pow(2).sum(dim=0))

    if n_nodes_tot == 0:
        return compute_v36_weight_channel_selectors(src_macro, dst_irreps=dst_irreps, dst_cond_dim=dst_cond_dim)

    selectors: Dict[str, torch.Tensor] = {
        f"S_{idx_l}": _topk_sorted_indices(energy_l[idx_l], dst_muls[idx_l])
        for idx_l in range(len(src_muls))
    }
    selectors["S_cond"] = _topk_sorted_indices(cond_energy, int(dst_cond_dim))
    return selectors


def _slice_e3nn_linear_weight(
    lin_src: o3.Linear,
    lin_dst: o3.Linear,
    w_src_flat: torch.Tensor,
    in_selectors: Sequence[torch.Tensor],
    out_selectors: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Slices every `(m_in, n_out)` block of an `e3nn.o3.Linear` 1D flat weight tensor (`path_weight` already rescales `1/sqrt(m_in)`!)."""
    if len(lin_src.instructions) != len(lin_dst.instructions):
        raise ValueError(f"e3nn Linear instruction count mismatch: {len(lin_src.instructions)} vs {len(lin_dst.instructions)}")
    w_f = w_src_flat.detach().float().cpu()
    chunks: List[torch.Tensor] = []
    off_src = 0
    for ins_s, ins_d in zip(lin_src.instructions, lin_dst.instructions):
        m_s, n_s = ins_s.path_shape
        m_d, n_d = ins_d.path_shape
        blk = w_f[off_src : off_src + m_s * n_s].view(m_s, n_s)
        off_src += m_s * n_s
        s_in = in_selectors[ins_s.i_in]
        s_out = out_selectors[ins_s.i_out]
        if s_in.numel() != m_d or s_out.numel() != n_d:
            raise ValueError(f"e3nn slice mismatch: got {(s_in.numel(), s_out.numel())}, expected {(m_d, n_d)}")
        chunks.append(blk.index_select(0, s_in).index_select(1, s_out).reshape(-1))
    assert off_src == w_f.numel(), f"Consumed {off_src} != {w_f.numel()}"
    out = torch.cat(chunks, dim=0)
    assert out.numel() == lin_dst.weight.numel(), f"Output numel {out.numel()} != {lin_dst.weight.numel()}"
    return out.to(dtype=lin_dst.weight.dtype)


def _slice_nn_linear(
    w_src: torch.Tensor,
    b_src: Optional[torch.Tensor],
    out_sel: Optional[torch.Tensor],
    in_sel: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    scale_by_fan_in: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Slices `torch.nn.Linear` `(out_features, in_features)` with variance-preserving `sqrt(d_in_src / d_in_dst)`."""
    w = w_src.detach().float().cpu()
    d_in_src = int(w.shape[1])
    if out_sel is not None:
        w = w.index_select(0, out_sel)
    if in_sel is not None:
        w = w.index_select(1, in_sel)
        if scale_by_fan_in and in_sel.numel() > 0 and in_sel.numel() != d_in_src:
            w = w * math.sqrt(float(d_in_src) / float(in_sel.numel()))
    b_out: Optional[torch.Tensor] = None
    if b_src is not None:
        b = b_src.detach().float().cpu()
        if out_sel is not None:
            b = b.index_select(0, out_sel)
        b_out = b.to(dtype=out_dtype)
    return w.to(dtype=out_dtype), b_out


def _slice_prophet_mlp_linear_weights(
    w_src: torch.Tensor,
    in_sel: torch.Tensor,
    out_sel: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Slices `prophet.model.Linear.weights` `(in_size, out_size)` (`x @ weights`) with `sqrt(in_src / in_dst)`."""
    w = w_src.detach().float().cpu()
    in_src = int(w.shape[0])
    w_sub = w.index_select(0, in_sel).index_select(1, out_sel)
    if in_sel.numel() != in_src:
        w_sub = w_sub * math.sqrt(float(in_src) / float(in_sel.numel()))
    return w_sub.to(dtype=out_dtype)


def _build_tpconv_selectors(
    tpconv_src_cpu: Any,
    in_irrep_sels: Sequence[torch.Tensor],
    s_irrep_list: Sequence[torch.Tensor],
    src_muls: Sequence[int],
) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
    """Builds exact selectors for `radial_mlp.layers.2.weights`, `linear_2` input, and `linear_2`/`skip` output (`#346`)."""
    # 1. `radial_mlp.layers.2.weights` column selector (ordered by `tp.instructions`, which is already `inv`-sorted!)
    rad_col_chunks: List[torch.Tensor] = []
    rad_off = 0
    for ins in tpconv_src_cpu.tp.instructions:
        m_p = int(ins.path_shape[0])
        sel_in1 = in_irrep_sels[ins.i_in1]
        rad_col_chunks.append(rad_off + sel_in1)
        rad_off += m_p
    s_rad_cols = torch.cat(rad_col_chunks, dim=0)

    # 2. `linear_2` input selector per regrouped degree `L` (`tp.sort.irreps_sorted` groups all paths by `ir_out`)
    # Because `instructions_tp` in `TPConvolution.__init__` was already permuted by `inv`, `tp.sort.irreps_sorted`
    # has the exact same path sequence as `tp.instructions`!
    deg_chunks: Dict[Tuple[int, int], List[torch.Tensor]] = {}
    deg_offsets: Dict[Tuple[int, int], int] = {}
    for ins, (mul_s, ir_s) in zip(tpconv_src_cpu.tp.instructions, tpconv_src_cpu.sort.irreps_sorted):
        assert int(mul_s) == int(ins.path_shape[0])
        key = (ir_s.l, ir_s.p)
        cur_off = deg_offsets.get(key, 0)
        deg_chunks.setdefault(key, []).append(cur_off + in_irrep_sels[ins.i_in1])
        deg_offsets[key] = cur_off + int(mul_s)

    lin2_in_sels: List[torch.Tensor] = []
    for _, ir_reg in tpconv_src_cpu.linear_2.irreps_in:
        lin2_in_sels.append(torch.cat(deg_chunks[(ir_reg.l, ir_reg.p)], dim=0))

    # 3. `linear_2` & `skip` output selector (`(output_irreps + gate_irreps).regroup()`):
    # `0e` = `[S_0 (256->192), gates_for_1o_2e_3o_4e (224->152)]`, followed by `S_1, S_2, S_3, S_4`!
    gate_chunks: List[torch.Tensor] = [s_irrep_list[0]]
    g_off = int(src_muls[0])
    for idx_l in range(1, len(src_muls)):
        gate_chunks.append(g_off + s_irrep_list[idx_l])
        g_off += int(src_muls[idx_l])
    s_0e_plus_gates = torch.cat(gate_chunks, dim=0)
    lin2_out_sels = [s_0e_plus_gates] + list(s_irrep_list[1:])
    return s_rad_cols, lin2_in_sels, lin2_out_sels


def _slice_eq_ffn_into_sd(
    prefix: str,
    ffn_src: Any,
    ffn_dst: Any,
    src_sd: Mapping[str, torch.Tensor],
    dst_sd_ref: Mapping[str, torch.Tensor],
    out_sd: Dict[str, torch.Tensor],
    s_irrep_list: Sequence[torch.Tensor],
    s_all_ch: torch.Tensor,
    src_scalar_dim: int,
) -> None:
    """Slices `EQFFN` (`linear1` + swapped `[norms, scalars]` `mlp.0` & `[scalars, gates]` `mlp.2` per `#346`)."""
    k_l1_w = f"{prefix}.linear1.weight"
    out_sd[k_l1_w] = _slice_e3nn_linear_weight(
        ffn_src.linear1, ffn_dst.linear1, src_sd[k_l1_w], s_irrep_list, s_irrep_list
    )
    for meta_sfx in ("linear1.bias", "linear1.output_mask"):
        k_m = f"{prefix}.{meta_sfx}"
        if k_m in dst_sd_ref:
            out_sd[k_m] = dst_sd_ref[k_m].clone()

    s_0 = s_irrep_list[0]
    n_all_src = int(ffn_src.num_ch)
    # `mlp.0` input is `[slice_norm_list (num_ch), scalars_feat (scalar_dim)]`!
    s_mlp_in = torch.cat([s_all_ch, n_all_src + s_0], dim=0)
    # `mlp.2` output is `[m1 (scalar_dim), m2 (num_ch)]`!
    s_mlp_out = torch.cat([s_0, int(src_scalar_dim) + s_all_ch], dim=0)

    w0_src = src_sd[f"{prefix}.mlp.0.weight"].detach().float().cpu()
    w2_src = src_sd[f"{prefix}.mlp.2.weight"].detach().float().cpu()
    w0_col = w0_src.index_select(1, s_mlp_in)
    w2_row = w2_src.index_select(0, s_mlp_out)
    d_ffn_dst = int(dst_sd_ref[f"{prefix}.mlp.0.weight"].shape[0])
    ffn_imp = w0_col.norm(dim=1) * w2_row.norm(dim=0)
    s_ffn = _topk_sorted_indices(ffn_imp, d_ffn_dst)

    w0_d, b0_d = _slice_nn_linear(
        src_sd[f"{prefix}.mlp.0.weight"],
        src_sd[f"{prefix}.mlp.0.bias"],
        out_sel=s_ffn,
        in_sel=s_mlp_in,
        out_dtype=dst_sd_ref[f"{prefix}.mlp.0.weight"].dtype,
    )
    w2_d, b2_d = _slice_nn_linear(
        src_sd[f"{prefix}.mlp.2.weight"],
        src_sd[f"{prefix}.mlp.2.bias"],
        out_sel=s_mlp_out,
        in_sel=s_ffn,
        out_dtype=dst_sd_ref[f"{prefix}.mlp.2.weight"].dtype,
    )
    out_sd[f"{prefix}.mlp.0.weight"] = w0_d
    out_sd[f"{prefix}.mlp.0.bias"] = b0_d
    out_sd[f"{prefix}.mlp.2.weight"] = w2_d
    out_sd[f"{prefix}.mlp.2.bias"] = b2_d


@torch.no_grad()
def project_v36_macro_to_v37_slim192_(
    dst_macro: ProphetFlowModel,
    src_macro: ProphetFlowModel,
    selectors: Optional[Mapping[str, torch.Tensor]] = None,
    head_out_scale: float = 0.50,
) -> Dict[str, torch.Tensor]:
    """Projects 100% of `V3.6 Macro` (`256x0e+96x1o+64x2e+32x3o+32x4e`) into `V3.7 Slim192 Macro` (`505/505` keys!)."""
    if selectors is None:
        selectors = compute_v36_weight_channel_selectors(
            src_macro, dst_irreps=dst_macro.hidden_irreps, dst_cond_dim=dst_macro.cond_dim
        )
    s_list = [selectors[f"S_{i}"].cpu().long() for i in range(len(dst_macro.hidden_irreps))]
    s_0 = s_list[0]
    s_1 = s_list[1]
    s_2 = s_list[2]
    s_cond = selectors["S_cond"].cpu().long()

    src_muls = [mul for mul, _ in src_macro.hidden_irreps]
    src_S = int(src_macro.scalar_dim)
    src_C_cond = int(src_macro.cond_dim)

    # Concatenated channel index across all 5 irreps `(256+96+64+32+32 = 480 -> 344)`
    ch_chunks: List[torch.Tensor] = []
    ch_off = 0
    for idx_l, m_l in enumerate(src_muls):
        ch_chunks.append(ch_off + s_list[idx_l])
        ch_off += int(m_l)
    s_all_ch = torch.cat(ch_chunks, dim=0)
    src_C_all = ch_off

    # Instantiate lightweight 2-layer CPU `use_kernel=False` templates ONLY if `use_kernel=True` (`layers[1..5]` share identical specs!)
    src_cpu = (
        src_macro
        if not src_macro.use_kernel
        else ProphetFlowModel(
            n_species=src_macro.n_species,
            lmax=src_macro.lmax,
            hidden_irreps=str(src_macro.hidden_irreps),
            n_layers=min(2, int(src_macro.n_layers)),
            cutoffs=src_macro.cutoffs,
            radial_basis_size=src_macro.radial_basis_size,
            cond_dim=src_macro.cond_dim,
            use_kernel=False,
            enable_edge_spring=src_macro.enable_edge_spring,
            edge_spring_cutoff=src_macro.edge_spring_cutoff,
            edge_spring_hidden_dim=src_macro.edge_spring_hidden_dim,
        )
    )
    dst_cpu = (
        dst_macro
        if not dst_macro.use_kernel
        else ProphetFlowModel(
            n_species=dst_macro.n_species,
            lmax=dst_macro.lmax,
            hidden_irreps=str(dst_macro.hidden_irreps),
            n_layers=min(2, int(dst_macro.n_layers)),
            cutoffs=dst_macro.cutoffs,
            radial_basis_size=dst_macro.radial_basis_size,
            cond_dim=dst_macro.cond_dim,
            use_kernel=False,
            enable_edge_spring=dst_macro.enable_edge_spring,
            edge_spring_cutoff=dst_macro.edge_spring_cutoff,
            edge_spring_hidden_dim=dst_macro.edge_spring_hidden_dim,
        )
    )

    with parametrize.cached():
        # Materialize full dense `W = w_base + dW` if `src_macro` is a parametrized `V3.6 Macro-LoRA`!
        src_sd: Dict[str, torch.Tensor] = {}
        for k, v in src_macro.state_dict().items():
            if ".parametrizations." in k or ".tp." in k:
                continue
            src_sd[k] = v.detach().cpu()
        for mod_name, mod in src_macro.named_modules():
            if parametrize.is_parametrized(mod):
                for attr in mod.parametrizations.keys():
                    src_sd[f"{mod_name}.{attr}"] = getattr(mod, attr).detach().cpu()

    dst_ref = {k: v.detach().cpu() for k, v in dst_macro.state_dict().items() if ".tp." not in k}
    out_sd: Dict[str, torch.Tensor] = {}

    # 1. Non-resized buffers & embeddings
    out_sd["z2species"] = dst_ref["z2species"].clone()
    if "species_cov_radii" in dst_ref:
        out_sd["species_cov_radii"] = dst_ref["species_cov_radii"].clone()
    for emb_k in ("node_z_emb_fn1.weight", "node_z_emb_fn2.weight"):
        out_sd[emb_k] = src_sd[emb_k].index_select(1, s_0).to(dtype=dst_ref[emb_k].dtype)
    for i_c in range(len(dst_macro.cutoffs)):
        k_off = f"edge_radial_fn.{i_c}.offset"
        if k_off in dst_ref:
            out_sd[k_off] = src_sd[k_off].to(dtype=dst_ref[k_off].dtype)
        for rp in ("rbf_proj1", "rbf_proj2"):
            w_d, b_d = _slice_nn_linear(
                src_sd[f"{rp}.{i_c}.weight"],
                src_sd[f"{rp}.{i_c}.bias"],
                out_sel=s_0,
                in_sel=None,
                out_dtype=dst_ref[f"{rp}.{i_c}.weight"].dtype,
                scale_by_fan_in=False,
            )
            out_sd[f"{rp}.{i_c}.weight"] = w_d
            out_sd[f"{rp}.{i_c}.bias"] = b_d

    # 2. `mc_proj` & `update_mlp` (`ScalarMLP(2*S, S, S)`)
    s_2s = torch.cat([s_0, src_S + s_0], dim=0)
    for mlp_name in ("mc_proj", "update_mlp"):
        w0, b0 = _slice_nn_linear(
            src_sd[f"{mlp_name}.net.0.weight"],
            src_sd[f"{mlp_name}.net.0.bias"],
            out_sel=s_0,
            in_sel=s_2s,
            out_dtype=dst_ref[f"{mlp_name}.net.0.weight"].dtype,
        )
        out_sd[f"{mlp_name}.net.0.weight"] = w0
        out_sd[f"{mlp_name}.net.0.bias"] = b0
        out_sd[f"{mlp_name}.net.1.weight"] = src_sd[f"{mlp_name}.net.1.weight"].index_select(0, s_0).to(dst_ref[f"{mlp_name}.net.1.weight"].dtype)
        out_sd[f"{mlp_name}.net.1.bias"] = src_sd[f"{mlp_name}.net.1.bias"].index_select(0, s_0).to(dst_ref[f"{mlp_name}.net.1.bias"].dtype)
        w3, b3 = _slice_nn_linear(
            src_sd[f"{mlp_name}.net.3.weight"],
            src_sd[f"{mlp_name}.net.3.bias"],
            out_sel=s_0,
            in_sel=s_0,
            out_dtype=dst_ref[f"{mlp_name}.net.3.weight"].dtype,
        )
        out_sd[f"{mlp_name}.net.3.weight"] = w3
        out_sd[f"{mlp_name}.net.3.bias"] = b3

    # 3. `completion_embedder` & `init_cond_proj`
    # Note: `CompletionEmbedder` frequency input dim is `embed_dim + 1` (`257` vs `193`); keep first `193` Fourier features!
    s_fourier = torch.arange(int(dst_ref["completion_embedder.mlp.0.weight"].shape[1]), dtype=torch.long)
    wc0, bc0 = _slice_nn_linear(
        src_sd["completion_embedder.mlp.0.weight"],
        src_sd["completion_embedder.mlp.0.bias"],
        out_sel=s_cond,
        in_sel=s_fourier,
        out_dtype=dst_ref["completion_embedder.mlp.0.weight"].dtype,
    )
    wc2, bc2 = _slice_nn_linear(
        src_sd["completion_embedder.mlp.2.weight"],
        src_sd["completion_embedder.mlp.2.bias"],
        out_sel=s_cond,
        in_sel=s_cond,
        out_dtype=dst_ref["completion_embedder.mlp.2.weight"].dtype,
    )
    wic, bic = _slice_nn_linear(
        src_sd["init_cond_proj.weight"],
        src_sd["init_cond_proj.bias"],
        out_sel=s_0,
        in_sel=s_cond,
        out_dtype=dst_ref["init_cond_proj.weight"].dtype,
    )
    out_sd["completion_embedder.mlp.0.weight"] = wc0
    out_sd["completion_embedder.mlp.0.bias"] = bc0
    out_sd["completion_embedder.mlp.2.weight"] = wc2
    out_sd["completion_embedder.mlp.2.bias"] = bc2
    out_sd["init_cond_proj.weight"] = wic
    out_sd["init_cond_proj.bias"] = bic

    # 4. All 6 `ProphetFlowBlock` layers (`layers[0]` uses template 0, `layers[1..L-1]` use template `min(l_idx, len-1)`)
    for l_idx in range(dst_macro.n_layers):
        blk_s = src_cpu.layers[min(l_idx, len(src_cpu.layers) - 1)]
        blk_d = dst_cpu.layers[min(l_idx, len(dst_cpu.layers) - 1)]
        in_irr_sels = [s_0] if l_idx == 0 else s_list

        for i_c in range(len(dst_macro.cutoffs)):
            tp_p = f"layers.{l_idx}.tpconv.{i_c}"
            tpc_s = blk_s.tpconv[i_c]
            tpc_d = blk_d.tpconv[i_c]

            out_sd[f"{tp_p}.linear_1.weight"] = _slice_e3nn_linear_weight(
                tpc_s.linear_1, tpc_d.linear_1, src_sd[f"{tp_p}.linear_1.weight"], in_irr_sels, in_irr_sels
            )
            out_sd[f"{tp_p}.linear_1.bias"] = dst_ref[f"{tp_p}.linear_1.bias"].clone()
            out_sd[f"{tp_p}.linear_1.output_mask"] = dst_ref[f"{tp_p}.linear_1.output_mask"].clone()

            s_rad_cols, lin2_in_sels, lin2_out_sels = _build_tpconv_selectors(
                tpc_s, in_irr_sels, s_list, src_muls
            )
            rw0 = src_sd[f"{tp_p}.radial_mlp.layers.0.weights"].detach().float().cpu()
            rw1 = src_sd[f"{tp_p}.radial_mlp.layers.1.weights"].detach().float().cpu()
            rw2 = src_sd[f"{tp_p}.radial_mlp.layers.2.weights"].detach().float().cpu()
            d_rad_h1 = int(dst_ref[f"{tp_p}.radial_mlp.layers.0.weights"].shape[1])
            d_rad_h2 = int(dst_ref[f"{tp_p}.radial_mlp.layers.1.weights"].shape[1])
            s_rad_h1 = _topk_sorted_indices(rw0.index_select(0, s_0).norm(dim=0) * rw1.norm(dim=1), d_rad_h1)
            s_rad_h2 = _topk_sorted_indices(
                rw1.index_select(0, s_rad_h1).norm(dim=0) * rw2.index_select(1, s_rad_cols).norm(dim=1), d_rad_h2
            )
            out_sd[f"{tp_p}.radial_mlp.layers.0.weights"] = _slice_prophet_mlp_linear_weights(
                src_sd[f"{tp_p}.radial_mlp.layers.0.weights"], s_0, s_rad_h1, dst_ref[f"{tp_p}.radial_mlp.layers.0.weights"].dtype
            )
            out_sd[f"{tp_p}.radial_mlp.layers.1.weights"] = _slice_prophet_mlp_linear_weights(
                src_sd[f"{tp_p}.radial_mlp.layers.1.weights"], s_rad_h1, s_rad_h2, dst_ref[f"{tp_p}.radial_mlp.layers.1.weights"].dtype
            )
            out_sd[f"{tp_p}.radial_mlp.layers.2.weights"] = _slice_prophet_mlp_linear_weights(
                src_sd[f"{tp_p}.radial_mlp.layers.2.weights"], s_rad_h2, s_rad_cols, dst_ref[f"{tp_p}.radial_mlp.layers.2.weights"].dtype
            )

            out_sd[f"{tp_p}.linear_2.weight"] = _slice_e3nn_linear_weight(
                tpc_s.linear_2, tpc_d.linear_2, src_sd[f"{tp_p}.linear_2.weight"], lin2_in_sels, lin2_out_sels
            )
            out_sd[f"{tp_p}.linear_2.bias"] = dst_ref[f"{tp_p}.linear_2.bias"].clone()
            out_sd[f"{tp_p}.linear_2.output_mask"] = dst_ref[f"{tp_p}.linear_2.output_mask"].clone()

            out_sd[f"{tp_p}.skip.weight"] = _slice_e3nn_linear_weight(
                tpc_s.skip, tpc_d.skip, src_sd[f"{tp_p}.skip.weight"], in_irr_sels, lin2_out_sels
            )
            out_sd[f"{tp_p}.skip.bias"] = dst_ref[f"{tp_p}.skip.bias"].clone()
            out_sd[f"{tp_p}.skip.output_mask"] = dst_ref[f"{tp_p}.skip.output_mask"].clone()

            for idx_ln, sel_ln in enumerate(lin2_out_sels):
                k_ln = f"{tp_p}.layer_norm.affine_weight.{idx_ln}"
                out_sd[k_ln] = src_sd[k_ln].index_select(0, sel_ln).to(dst_ref[k_ln].dtype)

            for g_sfx in ("weight", "output_mask"):
                k_g = f"{tp_p}.gate.scalars_gates_vectors_elemwise.{g_sfx}"
                out_sd[k_g] = dst_ref[k_g].clone()

            for idx_n, sel_n in enumerate(s_list):
                k_n = f"layers.{l_idx}.norm.{i_c}.affine_weight.{idx_n}"
                out_sd[k_n] = src_sd[k_n].index_select(0, sel_n).to(dst_ref[k_n].dtype)

            _slice_eq_ffn_into_sd(
                prefix=f"layers.{l_idx}.eq_ffn.{i_c}",
                ffn_src=blk_s.eq_ffn[i_c],
                ffn_dst=blk_d.eq_ffn[i_c],
                src_sd=src_sd,
                dst_sd_ref=dst_ref,
                out_sd=out_sd,
                s_irrep_list=s_list,
                s_all_ch=s_all_ch,
                src_scalar_dim=src_S,
            )

        # `mix_irreps`: `output_irreps * 2 -> output_irreps` (`10` input blocks = `s_list + s_list`)
        mix_p = f"layers.{l_idx}.mix_irreps"
        out_sd[f"{mix_p}.weight"] = _slice_e3nn_linear_weight(
            blk_s.mix_irreps, blk_d.mix_irreps, src_sd[f"{mix_p}.weight"], list(s_list) + list(s_list), s_list
        )
        out_sd[f"{mix_p}.bias"] = dst_ref[f"{mix_p}.bias"].clone()
        out_sd[f"{mix_p}.output_mask"] = dst_ref[f"{mix_p}.output_mask"].clone()

        wms, bms = _slice_nn_linear(
            src_sd[f"layers.{l_idx}.mix_scalars.weight"],
            src_sd[f"layers.{l_idx}.mix_scalars.bias"],
            out_sel=s_0,
            in_sel=s_2s,
            out_dtype=dst_ref[f"layers.{l_idx}.mix_scalars.weight"].dtype,
        )
        out_sd[f"layers.{l_idx}.mix_scalars.weight"] = wms
        out_sd[f"layers.{l_idx}.mix_scalars.bias"] = bms

        # `ada_proj`: `[gamma_s (S), beta_s (S), alpha_s (S), alpha_irr/gamma_irr (C or 2C)]`
        ada_parts = [s_0, src_S + s_0, 2 * src_S + s_0, 3 * src_S + s_all_ch]
        if l_idx > 0:
            ada_parts.append(3 * src_S + src_C_all + s_all_ch)
        s_ada_out = torch.cat(ada_parts, dim=0)
        wad, bad = _slice_nn_linear(
            src_sd[f"layers.{l_idx}.ada_proj.weight"],
            src_sd[f"layers.{l_idx}.ada_proj.bias"],
            out_sel=s_ada_out,
            in_sel=s_cond,
            out_dtype=dst_ref[f"layers.{l_idx}.ada_proj.weight"].dtype,
        )
        out_sd[f"layers.{l_idx}.ada_proj.weight"] = wad
        out_sd[f"layers.{l_idx}.ada_proj.bias"] = bad

    # 5. `velocity_x_head`, `strain_head`, `aux_energy_head`, and `edge_spring_head`
    s_sc = torch.cat([s_0, src_S + s_cond], dim=0)

    for idx_n, sel_n in enumerate(s_list):
        k_vn = f"velocity_x_head.norm_irr.affine_weight.{idx_n}"
        out_sd[k_vn] = src_sd[k_vn].index_select(0, sel_n).to(dst_ref[k_vn].dtype)
    _slice_eq_ffn_into_sd(
        prefix="velocity_x_head.eq_ffn",
        ffn_src=src_cpu.velocity_x_head.eq_ffn,
        ffn_dst=dst_cpu.velocity_x_head.eq_ffn,
        src_sd=src_sd,
        dst_sd_ref=dst_ref,
        out_sd=out_sd,
        s_irrep_list=s_list,
        s_all_ch=s_all_ch,
        src_scalar_dim=src_S,
    )
    out_sd["velocity_x_head.lin_vec_in.weight"] = _slice_e3nn_linear_weight(
        src_cpu.velocity_x_head.lin_vec_in,
        dst_cpu.velocity_x_head.lin_vec_in,
        src_sd["velocity_x_head.lin_vec_in.weight"],
        s_list,
        [s_1],
    )
    out_sd["velocity_x_head.lin_vec_in.bias"] = dst_ref["velocity_x_head.lin_vec_in.bias"].clone()
    out_sd["velocity_x_head.lin_vec_in.output_mask"] = dst_ref["velocity_x_head.lin_vec_in.output_mask"].clone()

    wvg0, bvg0 = _slice_nn_linear(
        src_sd["velocity_x_head.scalar_gate.0.weight"],
        src_sd["velocity_x_head.scalar_gate.0.bias"],
        out_sel=s_0,
        in_sel=s_sc,
        out_dtype=dst_ref["velocity_x_head.scalar_gate.0.weight"].dtype,
    )
    out_sd["velocity_x_head.scalar_gate.0.weight"] = wvg0
    out_sd["velocity_x_head.scalar_gate.0.bias"] = bvg0
    out_sd["velocity_x_head.scalar_gate.1.weight"] = src_sd["velocity_x_head.scalar_gate.1.weight"].index_select(0, s_0).to(dst_ref["velocity_x_head.scalar_gate.1.weight"].dtype)
    out_sd["velocity_x_head.scalar_gate.1.bias"] = src_sd["velocity_x_head.scalar_gate.1.bias"].index_select(0, s_0).to(dst_ref["velocity_x_head.scalar_gate.1.bias"].dtype)
    wvg3, bvg3 = _slice_nn_linear(
        src_sd["velocity_x_head.scalar_gate.3.weight"],
        src_sd["velocity_x_head.scalar_gate.3.bias"],
        out_sel=s_1,
        in_sel=s_0,
        out_dtype=dst_ref["velocity_x_head.scalar_gate.3.weight"].dtype,
    )
    out_sd["velocity_x_head.scalar_gate.3.weight"] = wvg3
    out_sd["velocity_x_head.scalar_gate.3.bias"] = bvg3
    out_sd["velocity_x_head.lin_vec_out.weight"] = (
        _slice_e3nn_linear_weight(
            src_cpu.velocity_x_head.lin_vec_out,
            dst_cpu.velocity_x_head.lin_vec_out,
            src_sd["velocity_x_head.lin_vec_out.weight"],
            [s_1],
            [torch.tensor([0], dtype=torch.long)],
        )
        * float(head_out_scale)
    )
    out_sd["velocity_x_head.lin_vec_out.bias"] = dst_ref["velocity_x_head.lin_vec_out.bias"].clone()
    out_sd["velocity_x_head.lin_vec_out.output_mask"] = dst_ref["velocity_x_head.lin_vec_out.output_mask"].clone()

    # `strain_head`
    out_sd["strain_head.sym_basis"] = dst_ref["strain_head.sym_basis"].clone()
    for idx_n, sel_n in enumerate(s_list):
        k_sn = f"strain_head.norm_irr.affine_weight.{idx_n}"
        out_sd[k_sn] = src_sd[k_sn].index_select(0, sel_n).to(dst_ref[k_sn].dtype)
    out_sd["strain_head.lin_strain_in.weight"] = _slice_e3nn_linear_weight(
        src_cpu.strain_head.lin_strain_in,
        dst_cpu.strain_head.lin_strain_in,
        src_sd["strain_head.lin_strain_in.weight"],
        s_list,
        [s_2, s_2],
    )
    out_sd["strain_head.lin_strain_in.bias"] = dst_ref["strain_head.lin_strain_in.bias"].clone()
    out_sd["strain_head.lin_strain_in.output_mask"] = dst_ref["strain_head.lin_strain_in.output_mask"].clone()

    C_st_src = int(src_cpu.strain_head.strain_channels)
    s_ctx3 = torch.cat([s_2, C_st_src + s_2, 2 * C_st_src + s_2], dim=0)
    wsc0, bsc0 = _slice_nn_linear(
        src_sd["strain_head.ctx_mlp.0.weight"],
        src_sd["strain_head.ctx_mlp.0.bias"],
        out_sel=s_0,
        in_sel=s_sc,
        out_dtype=dst_ref["strain_head.ctx_mlp.0.weight"].dtype,
    )
    out_sd["strain_head.ctx_mlp.0.weight"] = wsc0
    out_sd["strain_head.ctx_mlp.0.bias"] = bsc0
    out_sd["strain_head.ctx_mlp.1.weight"] = src_sd["strain_head.ctx_mlp.1.weight"].index_select(0, s_0).to(dst_ref["strain_head.ctx_mlp.1.weight"].dtype)
    out_sd["strain_head.ctx_mlp.1.bias"] = src_sd["strain_head.ctx_mlp.1.bias"].index_select(0, s_0).to(dst_ref["strain_head.ctx_mlp.1.bias"].dtype)
    wsc3, bsc3 = _slice_nn_linear(
        src_sd["strain_head.ctx_mlp.3.weight"],
        src_sd["strain_head.ctx_mlp.3.bias"],
        out_sel=s_ctx3,
        in_sel=s_0,
        out_dtype=dst_ref["strain_head.ctx_mlp.3.weight"].dtype,
    )
    out_sd["strain_head.ctx_mlp.3.weight"] = wsc3
    out_sd["strain_head.ctx_mlp.3.bias"] = bsc3

    d_att_dst = int(dst_ref["strain_head.attn_mlp.0.weight"].shape[0])
    att_imp = src_sd["strain_head.attn_mlp.0.weight"].float().norm(dim=1) * src_sd["strain_head.attn_mlp.2.weight"].float().norm(dim=0)
    s_att = _topk_sorted_indices(att_imp, d_att_dst)
    wat0, bat0 = _slice_nn_linear(
        src_sd["strain_head.attn_mlp.0.weight"],
        src_sd["strain_head.attn_mlp.0.bias"],
        out_sel=s_att,
        in_sel=s_sc,
        out_dtype=dst_ref["strain_head.attn_mlp.0.weight"].dtype,
    )
    wat2, bat2 = _slice_nn_linear(
        src_sd["strain_head.attn_mlp.2.weight"],
        src_sd["strain_head.attn_mlp.2.bias"],
        out_sel=None,
        in_sel=s_att,
        out_dtype=dst_ref["strain_head.attn_mlp.2.weight"].dtype,
    )
    out_sd["strain_head.attn_mlp.0.weight"] = wat0
    out_sd["strain_head.attn_mlp.0.bias"] = bat0
    out_sd["strain_head.attn_mlp.2.weight"] = wat2
    out_sd["strain_head.attn_mlp.2.bias"] = bat2

    out_sd["strain_head.lin_strain_out.weight"] = (
        _slice_e3nn_linear_weight(
            src_cpu.strain_head.lin_strain_out,
            dst_cpu.strain_head.lin_strain_out,
            src_sd["strain_head.lin_strain_out.weight"],
            [s_2, s_2],
            [torch.tensor([0], dtype=torch.long), torch.tensor([0], dtype=torch.long)],
        )
        * float(head_out_scale)
    )
    out_sd["strain_head.lin_strain_out.bias"] = dst_ref["strain_head.lin_strain_out.bias"].clone()
    out_sd["strain_head.lin_strain_out.output_mask"] = dst_ref["strain_head.lin_strain_out.output_mask"].clone()

    # `aux_energy_head`
    out_sd["aux_energy_head.atom_energies"] = src_sd["aux_energy_head.atom_energies"].to(dst_ref["aux_energy_head.atom_energies"].dtype)
    out_sd["aux_energy_head.readout.weight"] = _slice_e3nn_linear_weight(
        src_cpu.aux_energy_head.readout,
        dst_cpu.aux_energy_head.readout,
        src_sd["aux_energy_head.readout.weight"],
        [s_0],
        [torch.tensor([0], dtype=torch.long)],
    )
    out_sd["aux_energy_head.readout.bias"] = dst_ref["aux_energy_head.readout.bias"].clone()
    out_sd["aux_energy_head.readout.output_mask"] = dst_ref["aux_energy_head.readout.output_mask"].clone()

    # `edge_spring_head` (keep `out_proj = 0` at Step 0 for smooth bond-spring onset)
    if dst_macro.enable_edge_spring:
        if "edge_spring_head.node_proj.weight" in src_sd and int(dst_macro.edge_spring_hidden_dim) == int(src_macro.edge_spring_hidden_dim):
            wnp, _ = _slice_nn_linear(
                src_sd["edge_spring_head.node_proj.weight"], None, out_sel=None, in_sel=s_sc,
                out_dtype=dst_ref["edge_spring_head.node_proj.weight"].dtype,
            )
            wep, _ = _slice_nn_linear(
                src_sd["edge_spring_head.edge_proj.weight"], None, out_sel=None, in_sel=s_0,
                out_dtype=dst_ref["edge_spring_head.edge_proj.weight"].dtype,
            )
            out_sd["edge_spring_head.node_proj.weight"] = wnp
            out_sd["edge_spring_head.edge_proj.weight"] = wep
            for es_k in (
                "edge_spring_head.phys_proj.weight",
                "edge_spring_head.phys_proj.bias",
                "edge_spring_head.in_mlp.0.weight",
                "edge_spring_head.in_mlp.0.bias",
                "edge_spring_head.in_mlp.2.weight",
                "edge_spring_head.in_mlp.2.bias",
            ):
                out_sd[es_k] = src_sd[es_k].to(dst_ref[es_k].dtype)
            out_sd["edge_spring_head.out_proj.weight"] = torch.zeros_like(dst_ref["edge_spring_head.out_proj.weight"])
            out_sd["edge_spring_head.out_proj.bias"] = torch.zeros_like(dst_ref["edge_spring_head.out_proj.bias"])
        else:
            for k_es in dst_ref:
                if k_es.startswith("edge_spring_head."):
                    out_sd[k_es] = dst_ref[k_es].clone()

    missing = set(dst_ref.keys()) - set(out_sd.keys())
    extra = set(out_sd.keys()) - set(dst_ref.keys())
    if missing or extra:
        raise RuntimeError(f"Slim192 warm-start key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    for k, v in out_sd.items():
        if tuple(v.shape) != tuple(dst_ref[k].shape):
            raise RuntimeError(f"Slim192 warm-start shape mismatch on '{k}': {tuple(v.shape)} vs {tuple(dst_ref[k].shape)}")

    dst_macro.load_state_dict_compat(out_sd, use_kernel=dst_macro.use_kernel)
    return {k: v.clone() for k, v in selectors.items()}


@torch.no_grad()
def extract_slim192_macro_shared_trunk(
    slim_macro_model: ProphetFlowModel,
    min_2d_numel: int = 8192,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[Tuple[int, int, Tuple[int, int]]]]]:
    """Extracts the `120` frozen `layers.*` trunk parameter `.data` views directly from `slim_macro_model` (`0` copy!)."""
    slim_macro_model.eval()
    slim_macro_model.requires_grad_(False)
    param_shapes = {k: tuple(p.shape) for k, p in slim_macro_model.named_parameters() if ".tp." not in k}
    o3_specs = extract_e3nn_o3_block_specs(slim_macro_model, param_shapes)
    probe_cfg = V35BlockLoRARankConfig(
        r_rad_last=36, r_rad_mid=22, r_ffn1=18, r_ffn0=14, r_o3=16, r_ada=18, min_2d_numel=int(min_2d_numel)
    )

    base_trunk_tensors: Dict[str, torch.Tensor] = {}
    for pname, p in slim_macro_model.named_parameters():
        if ".tp." in pname or not pname.startswith("layers."):
            continue
        is_o3 = pname in o3_specs
        is_2d = (not is_o3) and p.ndim == 2 and (select_2d_lora_rank(pname, tuple(p.shape), probe_cfg) is not None)
        if is_o3 or is_2d:
            base_trunk_tensors[pname] = p.data
    return base_trunk_tensors, o3_specs


def count_v37_slim192_unique_parameters(
    macro_model: ProphetFlowModel,
    micro_model: V30MicroRefinerModel,
    base_trunk_tensors: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    """Counts exact `data_ptr()`-deduplicated physical parameters across `V3.7 Slim192 Macro + BlockLoRA Micro`."""
    macro_total = sum(p.numel() for n, p in macro_model.named_parameters() if ".tp." not in n)
    shared_trunk_params = sum(int(t.numel()) for t in base_trunk_tensors.values())
    macro_non_trunk = macro_total - shared_trunk_params

    micro_lora_params = 0
    micro_fullrank_params = 0
    for pname, p in micro_model.named_parameters():
        if ".tp." in pname:
            continue
        if ".parametrizations." in pname:
            micro_lora_params += int(p.numel())
        else:
            micro_fullrank_params += int(p.numel())
    micro_unique = micro_lora_params + micro_fullrank_params

    ptr_matches = 0
    n_parametrized = 0
    for mod_name, mod in micro_model.named_modules():
        if not parametrize.is_parametrized(mod):
            continue
        for attr, plist in mod.parametrizations.items():
            n_parametrized += 1
            pname = f"{mod_name}.{attr}"
            if pname in base_trunk_tensors and plist[0].w_base.data_ptr() == base_trunk_tensors[pname].data_ptr():
                ptr_matches += 1

    # Physical storage deduplication check across every parameter & `w_base` buffer of BOTH models
    seen_ptrs: Dict[int, int] = {}
    for m in (macro_model, micro_model):
        for n, p in m.named_parameters():
            if ".tp." in n:
                continue
            seen_ptrs[p.data_ptr()] = max(seen_ptrs.get(p.data_ptr(), 0), int(p.numel()))
        for n, b in m.named_buffers():
            if n.endswith(".w_base") and torch.is_floating_point(b):
                seen_ptrs[b.data_ptr()] = max(seen_ptrs.get(b.data_ptr(), 0), int(b.numel()))

    physical_dedup = sum(seen_ptrs.values())
    total_unique_cascade = macro_total + micro_unique

    return {
        "macro_total_params": int(macro_total),
        "shared_base_trunk_params": int(shared_trunk_params),
        "n_shared_trunk_tensors": len(base_trunk_tensors),
        "macro_non_trunk_params": int(macro_non_trunk),
        "micro_unique_params": int(micro_unique),
        "micro_lora_params": int(micro_lora_params),
        "micro_fullrank_params": int(micro_fullrank_params),
        "micro_shared_ptr_matches": int(ptr_matches),
        "micro_n_parametrized": int(n_parametrized),
        "total_unique_cascade_params": int(total_unique_cascade),
        "physical_dedup_float_params": int(physical_dedup),
    }


@torch.no_grad()
def _warm_slice_v36_micro_force_stress_heads_(
    dst_micro: V30MicroRefinerModel,
    v36_micro_model: V30MicroRefinerModel,
    selectors: Mapping[str, torch.Tensor],
) -> int:
    """Slices `force_distill_head` & `stress_distill_head` from `V3.6 Micro Champion` into `Slim192 Micro`."""
    s_list = [selectors[f"S_{i}"].cpu().long() for i in range(len(dst_micro.hidden_irreps))]
    s_0, s_1, s_2 = s_list[0], s_list[1], s_list[2]
    s_cond = selectors["S_cond"].cpu().long()
    src_muls = [mul for mul, _ in v36_micro_model.hidden_irreps]
    src_S = int(v36_micro_model.scalar_dim)

    ch_chunks: List[torch.Tensor] = []
    ch_off = 0
    for idx_l, m_l in enumerate(src_muls):
        ch_chunks.append(ch_off + s_list[idx_l])
        ch_off += int(m_l)
    s_all_ch = torch.cat(ch_chunks, dim=0)
    s_sc = torch.cat([s_0, src_S + s_cond], dim=0)

    src_cpu = V30MicroRefinerModel(
        n_species=v36_micro_model.n_species,
        lmax=v36_micro_model.lmax,
        hidden_irreps=str(v36_micro_model.hidden_irreps),
        n_layers=1,
        cutoffs=v36_micro_model.cutoffs,
        radial_basis_size=v36_micro_model.radial_basis_size,
        cond_dim=v36_micro_model.cond_dim,
        use_kernel=False,
        enable_edge_spring=False,
        enable_secant_memory=False,
    )
    dst_cpu = V30MicroRefinerModel(
        n_species=dst_micro.n_species,
        lmax=dst_micro.lmax,
        hidden_irreps=str(dst_micro.hidden_irreps),
        n_layers=1,
        cutoffs=dst_micro.cutoffs,
        radial_basis_size=dst_micro.radial_basis_size,
        cond_dim=dst_micro.cond_dim,
        use_kernel=False,
        enable_edge_spring=False,
        enable_secant_memory=False,
    )

    with parametrize.cached():
        src_sd = {
            k: v.detach().cpu()
            for k, v in v36_micro_model.state_dict().items()
            if k.startswith(("force_distill_head.", "stress_distill_head."))
        }
    dst_ref = {
        k: v.detach().cpu()
        for k, v in dst_micro.state_dict().items()
        if k.startswith(("force_distill_head.", "stress_distill_head."))
    }
    patch: Dict[str, torch.Tensor] = {}

    # `force_distill_head`
    for idx_n, sel_n in enumerate(s_list):
        k_fn = f"force_distill_head.norm_irr.affine_weight.{idx_n}"
        patch[k_fn] = src_sd[k_fn].index_select(0, sel_n).to(dst_ref[k_fn].dtype)
    _slice_eq_ffn_into_sd(
        prefix="force_distill_head.eq_ffn",
        ffn_src=src_cpu.force_distill_head.eq_ffn,
        ffn_dst=dst_cpu.force_distill_head.eq_ffn,
        src_sd=src_sd,
        dst_sd_ref=dst_ref,
        out_sd=patch,
        s_irrep_list=s_list,
        s_all_ch=s_all_ch,
        src_scalar_dim=src_S,
    )
    patch["force_distill_head.lin_vec_in.weight"] = _slice_e3nn_linear_weight(
        src_cpu.force_distill_head.lin_vec_in,
        dst_cpu.force_distill_head.lin_vec_in,
        src_sd["force_distill_head.lin_vec_in.weight"],
        s_list,
        [s_1],
    )
    patch["force_distill_head.lin_vec_in.bias"] = dst_ref["force_distill_head.lin_vec_in.bias"].clone()
    patch["force_distill_head.lin_vec_in.output_mask"] = dst_ref["force_distill_head.lin_vec_in.output_mask"].clone()

    wfg0, bfg0 = _slice_nn_linear(
        src_sd["force_distill_head.scalar_gate.0.weight"],
        src_sd["force_distill_head.scalar_gate.0.bias"],
        out_sel=s_0,
        in_sel=s_sc,
        out_dtype=dst_ref["force_distill_head.scalar_gate.0.weight"].dtype,
    )
    patch["force_distill_head.scalar_gate.0.weight"] = wfg0
    patch["force_distill_head.scalar_gate.0.bias"] = bfg0
    patch["force_distill_head.scalar_gate.1.weight"] = src_sd["force_distill_head.scalar_gate.1.weight"].index_select(0, s_0).to(dst_ref["force_distill_head.scalar_gate.1.weight"].dtype)
    patch["force_distill_head.scalar_gate.1.bias"] = src_sd["force_distill_head.scalar_gate.1.bias"].index_select(0, s_0).to(dst_ref["force_distill_head.scalar_gate.1.bias"].dtype)
    wfg3, bfg3 = _slice_nn_linear(
        src_sd["force_distill_head.scalar_gate.3.weight"],
        src_sd["force_distill_head.scalar_gate.3.bias"],
        out_sel=s_1,
        in_sel=s_0,
        out_dtype=dst_ref["force_distill_head.scalar_gate.3.weight"].dtype,
    )
    patch["force_distill_head.scalar_gate.3.weight"] = wfg3
    patch["force_distill_head.scalar_gate.3.bias"] = bfg3
    patch["force_distill_head.lin_force_out.weight"] = _slice_e3nn_linear_weight(
        src_cpu.force_distill_head.lin_force_out,
        dst_cpu.force_distill_head.lin_force_out,
        src_sd["force_distill_head.lin_force_out.weight"],
        [s_1],
        [torch.tensor([0], dtype=torch.long)],
    )
    patch["force_distill_head.lin_force_out.bias"] = dst_ref["force_distill_head.lin_force_out.bias"].clone()
    patch["force_distill_head.lin_force_out.output_mask"] = dst_ref["force_distill_head.lin_force_out.output_mask"].clone()

    # `stress_distill_head`
    patch["stress_distill_head.sym_basis"] = dst_ref["stress_distill_head.sym_basis"].clone()
    for idx_n, sel_n in enumerate(s_list):
        k_sn = f"stress_distill_head.norm_irr.affine_weight.{idx_n}"
        patch[k_sn] = src_sd[k_sn].index_select(0, sel_n).to(dst_ref[k_sn].dtype)
    patch["stress_distill_head.lin_stress_in.weight"] = _slice_e3nn_linear_weight(
        src_cpu.stress_distill_head.lin_stress_in,
        dst_cpu.stress_distill_head.lin_stress_in,
        src_sd["stress_distill_head.lin_stress_in.weight"],
        s_list,
        [s_2, s_2],
    )
    patch["stress_distill_head.lin_stress_in.bias"] = dst_ref["stress_distill_head.lin_stress_in.bias"].clone()
    patch["stress_distill_head.lin_stress_in.output_mask"] = dst_ref["stress_distill_head.lin_stress_in.output_mask"].clone()

    C_st_src = int(src_cpu.stress_distill_head.strain_channels)
    s_ctx3 = torch.cat([s_2, C_st_src + s_2, 2 * C_st_src + s_2], dim=0)
    wss0, bss0 = _slice_nn_linear(
        src_sd["stress_distill_head.ctx_mlp.0.weight"],
        src_sd["stress_distill_head.ctx_mlp.0.bias"],
        out_sel=s_0,
        in_sel=s_sc,
        out_dtype=dst_ref["stress_distill_head.ctx_mlp.0.weight"].dtype,
    )
    patch["stress_distill_head.ctx_mlp.0.weight"] = wss0
    patch["stress_distill_head.ctx_mlp.0.bias"] = bss0
    patch["stress_distill_head.ctx_mlp.1.weight"] = src_sd["stress_distill_head.ctx_mlp.1.weight"].index_select(0, s_0).to(dst_ref["stress_distill_head.ctx_mlp.1.weight"].dtype)
    patch["stress_distill_head.ctx_mlp.1.bias"] = src_sd["stress_distill_head.ctx_mlp.1.bias"].index_select(0, s_0).to(dst_ref["stress_distill_head.ctx_mlp.1.bias"].dtype)
    wss3, bss3 = _slice_nn_linear(
        src_sd["stress_distill_head.ctx_mlp.3.weight"],
        src_sd["stress_distill_head.ctx_mlp.3.bias"],
        out_sel=s_ctx3,
        in_sel=s_0,
        out_dtype=dst_ref["stress_distill_head.ctx_mlp.3.weight"].dtype,
    )
    patch["stress_distill_head.ctx_mlp.3.weight"] = wss3
    patch["stress_distill_head.ctx_mlp.3.bias"] = bss3

    d_att_dst = int(dst_ref["stress_distill_head.attn_mlp.0.weight"].shape[0])
    att_imp = src_sd["stress_distill_head.attn_mlp.0.weight"].float().norm(dim=1) * src_sd["stress_distill_head.attn_mlp.2.weight"].float().norm(dim=0)
    s_att = _topk_sorted_indices(att_imp, d_att_dst)
    wat0, bat0 = _slice_nn_linear(
        src_sd["stress_distill_head.attn_mlp.0.weight"],
        src_sd["stress_distill_head.attn_mlp.0.bias"],
        out_sel=s_att,
        in_sel=s_sc,
        out_dtype=dst_ref["stress_distill_head.attn_mlp.0.weight"].dtype,
    )
    wat2, bat2 = _slice_nn_linear(
        src_sd["stress_distill_head.attn_mlp.2.weight"],
        src_sd["stress_distill_head.attn_mlp.2.bias"],
        out_sel=None,
        in_sel=s_att,
        out_dtype=dst_ref["stress_distill_head.attn_mlp.2.weight"].dtype,
    )
    patch["stress_distill_head.attn_mlp.0.weight"] = wat0
    patch["stress_distill_head.attn_mlp.0.bias"] = bat0
    patch["stress_distill_head.attn_mlp.2.weight"] = wat2
    patch["stress_distill_head.attn_mlp.2.bias"] = bat2
    patch["stress_distill_head.lin_stress_out.weight"] = _slice_e3nn_linear_weight(
        src_cpu.stress_distill_head.lin_stress_out,
        dst_cpu.stress_distill_head.lin_stress_out,
        src_sd["stress_distill_head.lin_stress_out.weight"],
        [s_2, s_2],
        [torch.tensor([0], dtype=torch.long), torch.tensor([0], dtype=torch.long)],
    )
    patch["stress_distill_head.lin_stress_out.bias"] = dst_ref["stress_distill_head.lin_stress_out.bias"].clone()
    patch["stress_distill_head.lin_stress_out.output_mask"] = dst_ref["stress_distill_head.lin_stress_out.output_mask"].clone()

    cur_sd = dst_micro.state_dict()
    dev = next(dst_micro.parameters()).device
    for k, v in patch.items():
        cur_sd[k].copy_(v.to(device=dev, dtype=cur_sd[k].dtype))
    return len(patch)


@torch.no_grad()
def build_v37_slim192_blocklora_micro_model(
    macro_model: ProphetFlowModel,
    base_trunk_tensors: Mapping[str, torch.Tensor],
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    micro_rank_cfg: V35BlockLoRARankConfig,
    prophet_ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    compact_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    v36_micro_teacher_for_heads: Optional[V30MicroRefinerModel] = None,
    channel_selectors: Optional[Mapping[str, torch.Tensor]] = None,
    hidden_irreps: str = SLIM192_HIDDEN_IRREPS,
    n_layers: int = 6,
    cond_dim: int = SLIM192_COND_DIM,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    zero_init_gain: float = 1.0,
    use_kernel: Optional[bool] = None,
    device: Optional[Union[str, torch.device]] = None,
    max_total_cascade_params: int = V37_MAX_TOTAL_CASCADE_PARAMS,
) -> Tuple[V30MicroRefinerModel, Dict[str, Any]]:
    """Builds `V3.7 Slim192 BlockLoRA Micro` sharing `120/120` `w_base` pointers with `macro_model` (`< 31.22M` Total!)."""
    dev_obj = next(macro_model.parameters()).device if device is None else torch.device(device)
    micro_model = instantiate_v37_slim192_micro_backbone(
        prophet_ckpt_path=prophet_ckpt_path,
        hidden_irreps=hidden_irreps,
        n_layers=n_layers,
        cond_dim=cond_dim,
        max_disp_A=max_disp_A,
        max_strain=max_strain,
        enable_edge_spring=enable_edge_spring,
        edge_spring_cutoff=edge_spring_cutoff,
        edge_spring_hidden_dim=edge_spring_hidden_dim,
        enable_secant_memory=enable_secant_memory,
        use_kernel=use_kernel,
        device=dev_obj,
    )

    if compact_init_sd is None:
        # Copy `Slim192 Macro` stem, `aux_energy_head`, and non-trunk `layers.*` 1D norms/biases/`mix_scalars`
        mac_sd = macro_model.state_dict()
        mic_sd = micro_model.state_dict()
        copy_prefixes = (
            "node_z_emb_fn1.",
            "node_z_emb_fn2.",
            "rbf_proj1.",
            "rbf_proj2.",
            "mc_proj.",
            "update_mlp.",
            "edge_radial_fn.",
            "completion_embedder.",
            "init_cond_proj.",
            "aux_energy_head.",
        )
        for k, v in mac_sd.items():
            if ".tp." in k or k in base_trunk_tensors:
                continue
            if (k.startswith(copy_prefixes) or k.startswith("layers.")) and k in mic_sd and mic_sd[k].shape == v.shape:
                mic_sd[k].copy_(v)

        if v36_micro_teacher_for_heads is not None and channel_selectors is not None:
            _warm_slice_v36_micro_force_stress_heads_(
                dst_micro=micro_model,
                v36_micro_model=v36_micro_teacher_for_heads,
                selectors=channel_selectors,
            )

        # Zero-initialize ALL 6 Micro displacement/strain/spring/secant final output projections (`0.0 mA` Step-0 shock!)
        micro_model.micro_x_head.lin_disp_out.weight.zero_()
        micro_model.micro_strain_head.lin_strain_out.weight.zero_()
        if micro_model.enable_secant_memory:
            micro_model.micro_x_head.sec_disp_out.weight.zero_()
            micro_model.micro_strain_head.sec_strain_out.weight.zero_()
        if micro_model.edge_spring_head is not None:
            micro_model.edge_spring_head.out_proj.weight.zero_()
            micro_model.edge_spring_head.out_proj.bias.zero_()
            if micro_model.enable_secant_memory and hasattr(micro_model.edge_spring_head, "sec_out_proj"):
                micro_model.edge_spring_head.sec_out_proj.weight.zero_()
                micro_model.edge_spring_head.sec_out_proj.bias.zero_()

    parameterize_model_with_shared_trunk(
        target_model=micro_model,
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        rank_cfg=micro_rank_cfg,
        dense_init_sd=None,
        compute_svd_delta_from_dense=False,
        zero_init_gain=float(zero_init_gain),
    )

    if compact_init_sd is not None:
        max_mic = int(max_total_cascade_params) - sum(p.numel() for n, p in macro_model.named_parameters() if ".tp." not in n)
        load_compact_blocklora_any_model(micro_model, compact_init_sd, max_unique_params=max(max_mic, 8_000_000))
        rebind_blocklora_base_dict(micro_model, base_trunk_tensors)

    summary = count_v37_slim192_unique_parameters(
        macro_model=macro_model,
        micro_model=micro_model,
        base_trunk_tensors=base_trunk_tensors,
    )
    if summary["micro_shared_ptr_matches"] != summary["n_shared_trunk_tensors"]:
        raise RuntimeError(
            f"V3.7 Micro pointer sharing mismatch: {summary['micro_shared_ptr_matches']} vs {summary['n_shared_trunk_tensors']}"
        )
    if summary["physical_dedup_float_params"] != summary["total_unique_cascade_params"]:
        raise RuntimeError(
            f"V3.7 physical dedup mismatch: {summary['physical_dedup_float_params']:,} vs {summary['total_unique_cascade_params']:,}"
        )
    if summary["total_unique_cascade_params"] >= int(max_total_cascade_params):
        raise RuntimeError(
            f"V3.7 Cascade params ({summary['total_unique_cascade_params']:,}) >= budget ({max_total_cascade_params:,})!"
        )
    return micro_model, summary


def patch_aux_criterion_repa_scalar_dim_(
    aux_criterion: nn.Module,
    student_scalar_dim: int = SLIM192_SCALAR_DIM,
) -> int:
    """Patches `EquivariantLayerProjector.scalar_proj[0]` (`256 -> student_scalar_dim=192`) inside `aux_criterion` (`[P0-FD1]`).

    `EquivariantREPALoss.__init__` constructs `EquivariantLayerProjector` without forwarding `student_scalar_dim`,
    leaving `scalar_proj[0]` as `nn.Linear(256, teacher_scalar_dim)`. Replacing `scalar_proj[0]` before `.to(device)`,
    `dist.broadcast`, `load_state_dict`, and optimizer init guarantees exact `192`-dim compatibility with `0` edits
    to `V1.0–V3.6` modules!
    """
    patched = 0
    target_in = int(student_scalar_dim)
    for mod in aux_criterion.modules():
        if hasattr(mod, "scalar_proj") and hasattr(mod, "s_irreps") and isinstance(mod.scalar_proj, nn.Sequential):
            if len(mod.scalar_proj) > 0 and isinstance(mod.scalar_proj[0], nn.Linear):
                old_lin: nn.Linear = mod.scalar_proj[0]
                if int(old_lin.in_features) != target_in:
                    new_lin = nn.Linear(
                        target_in,
                        int(old_lin.out_features),
                        bias=(old_lin.bias is not None),
                    ).to(device=old_lin.weight.device, dtype=old_lin.weight.dtype)
                    mod.scalar_proj[0] = new_lin
                patched += 1
    return patched


__all__ = [
    "SLIM192_HIDDEN_IRREPS",
    "SLIM192_SCALAR_DIM",
    "SLIM192_COND_DIM",
    "V37_MAX_TOTAL_CASCADE_PARAMS",
    "instantiate_v37_slim192_macro_model",
    "instantiate_v37_slim192_micro_backbone",
    "compute_v36_weight_channel_selectors",
    "compute_v36_activation_channel_selectors",
    "project_v36_macro_to_v37_slim192_",
    "extract_slim192_macro_shared_trunk",
    "count_v37_slim192_unique_parameters",
    "build_v37_slim192_blocklora_micro_model",
    "patch_aux_criterion_repa_scalar_dim_",
]
