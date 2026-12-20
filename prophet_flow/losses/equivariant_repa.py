"""Centrosymmetric-safe Equivariant Representation Alignment (L_REPA).

Aligns intermediate Student MCSD layers (e.g., layers[2], layers[4]) to a frozen
Prophet teacher truncated at layers[8] (avoiding Prophet layers[9] which drops
all l >= 1 steerable irreps):
  - Early alignment: student.layers[l_early](G_t) <-> teacher.layers[4](G_t)
  - Late alignment:  student.layers[l_late](G_t)  <-> teacher.layers[8](G_1_tilde*(G_t))
where G_1_tilde*(G_t) uses the periodic-safe, O(3)-equivariant Left-Polar Metric Co-Frame.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

from prophet_flow._vendor.prophet import load_model
from prophet_flow._vendor.prophet.model import EQFFN, bessel_basis, polynomial_cutoff, scatter
from prophet_flow.manifold import left_polar_coframe_cell, zero_com_torus_logmap


DEFAULT_PROPHET_CKPT = "checkpoints/prophet-oame-mbd.pt"


class FrozenTeacherBox:
    """Holds frozen Prophet teacher outside nn.Module parameters()/state_dict()."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        model, config = load_model(ckpt_path, use_kernel=use_kernel)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if device is not None:
            model = model.to(device=device, dtype=torch.float32)
        self.model = model
        self.config = config
        self.max_cutoff = float(max(config["cutoffs"]))

    def ensure_device(self, device: torch.device) -> nn.Module:
        param_dev = next(self.model.parameters()).device
        if param_dev != device:
            self.model = self.model.to(device=device, dtype=torch.float32)
        return self.model


@torch.no_grad()
def build_batched_pbc_graph(
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    cutoff: float = 7.0,
    shift_chunk_size: int = 27,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch vectorized GPU periodic neighbor list matching Prophet/matscipy.

    Follows Prophet convention:
        r_e = (frac_coords[senders] - frac_coords[receivers] + shifts) @ cell[batch[senders]]
    Supports unwrapped fractional coordinates, skewed triclinic cells, and
    periodic self-images (senders == receivers with non-zero lattice shift).

    Returns:
        senders:   LongTensor (E,)
        receivers: LongTensor (E,)
        shifts:    FloatTensor (E, 3) integer shift vectors adjusted for unwrapped frac_coords
    """
    device = frac_coords.device
    num_graphs = cell.shape[0]
    n_atoms = frac_coords.shape[0]
    if n_atoms == 0 or num_graphs == 0:
        empty_idx = torch.zeros((0,), dtype=torch.long, device=device)
        empty_sh = torch.zeros((0, 3), dtype=torch.float32, device=device)
        return empty_idx, empty_sh[:, 0].to(torch.long), empty_sh

    frac_f32 = frac_coords.detach().to(torch.float32)
    cell_f32 = cell.detach().to(torch.float32)

    k_floor = torch.floor(frac_f32)
    frac_box = frac_f32 - k_floor  # strictly in [0, 1)^3

    counts = torch.bincount(batch, minlength=num_graphs)
    n_max = int(counts.max().item())
    if n_max == 0:
        empty_idx = torch.zeros((0,), dtype=torch.long, device=device)
        empty_sh = torch.zeros((0, 3), dtype=torch.float32, device=device)
        return empty_idx, empty_idx.clone(), empty_sh

    perm = torch.argsort(batch, stable=True)
    batch_sorted = batch[perm]
    cum_offsets = torch.cumsum(counts, dim=0) - counts
    local_idx = torch.arange(n_atoms, device=device) - cum_offsets[batch_sorted]

    frac_pad = torch.zeros((num_graphs, n_max, 3), dtype=torch.float32, device=device)
    valid_pad = torch.zeros((num_graphs, n_max), dtype=torch.bool, device=device)
    idx_pad = torch.zeros((num_graphs, n_max), dtype=torch.long, device=device)

    frac_pad[batch_sorted, local_idx] = frac_box[perm]
    valid_pad[batch_sorted, local_idx] = True
    idx_pad[batch_sorted, local_idx] = perm

    # Exact Cauchy-Schwarz lattice shift bound: |df_a + S_a| <= cutoff * ||(L^{-1})_{:, a}||_2
    inv_cell = torch.linalg.inv(cell_f32)
    col_norms = torch.linalg.norm(inv_cell, dim=1)  # (B, 3)
    max_shells = (torch.floor(cutoff * col_norms.max(dim=0).values).to(torch.long) + 1).clamp(min=1, max=8)

    sx = torch.arange(-int(max_shells[0].item()), int(max_shells[0].item()) + 1, device=device)
    sy = torch.arange(-int(max_shells[1].item()), int(max_shells[1].item()) + 1, device=device)
    sz = torch.arange(-int(max_shells[2].item()), int(max_shells[2].item()) + 1, device=device)
    grid_x, grid_y, grid_z = torch.meshgrid(sx, sy, sz, indexing="ij")
    all_shifts = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1), grid_z.reshape(-1)], dim=-1)  # (M_s, 3)

    df_box = frac_pad[:, :, None, :] - frac_pad[:, None, :, :]  # (B, N_max, N_max, 3): sender i - receiver j
    base_cart = torch.einsum("bijc,bcd->bijd", df_box, cell_f32)
    pair_valid = valid_pad[:, :, None] & valid_pad[:, None, :]
    same_atom = torch.eye(n_max, dtype=torch.bool, device=device).unsqueeze(0)
    cutoff_sq = float(cutoff * cutoff)

    senders_list = []
    receivers_list = []
    shifts_list = []

    for start_s in range(0, all_shifts.shape[0], shift_chunk_size):
        s_chunk = all_shifts[start_s : start_s + shift_chunk_size]  # (Cs, 3)
        shift_cart = torch.einsum("sc,bcd->bsd", s_chunk.to(torch.float32), cell_f32)  # (B, Cs, 3)
        r_vec = base_cart[:, :, :, None, :] + shift_cart[:, None, None, :, :]  # (B, N_max, N_max, Cs, 3)
        dist_sq = torch.sum(r_vec * r_vec, dim=-1)
        is_zero_shift = (s_chunk == 0).all(dim=-1).view(1, 1, 1, -1)

        mask = (
            pair_valid[:, :, :, None]
            & (dist_sq < cutoff_sq)
            & (dist_sq > 1e-12)
            & (~(same_atom[:, :, :, None] & is_zero_shift))
        )
        b_sel, i_sel, j_sel, s_sel = torch.where(mask)
        if b_sel.numel() > 0:
            snd = idx_pad[b_sel, i_sel]
            rcv = idx_pad[b_sel, j_sel]
            s_box = s_chunk[s_sel].to(torch.float32)
            sh_adj = s_box - k_floor[snd] + k_floor[rcv]
            senders_list.append(snd)
            receivers_list.append(rcv)
            shifts_list.append(sh_adj)

    if not senders_list:
        empty_idx = torch.zeros((0,), dtype=torch.long, device=device)
        empty_sh = torch.zeros((0, 3), dtype=torch.float32, device=device)
        return empty_idx, empty_idx.clone(), empty_sh

    return torch.cat(senders_list, dim=0), torch.cat(receivers_list, dim=0), torch.cat(shifts_list, dim=0)


@torch.no_grad()
def extract_prophet_teacher_features(
    teacher_box: FrozenTeacherBox,
    species: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    target_layers: Sequence[int] = (4, 8),
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Runs frozen Prophet up to max(target_layers) without autograd force graph."""
    device = frac_coords.device
    teacher = teacher_box.ensure_device(device)
    max_layer = max(target_layers)
    assert max_layer <= 8, "Prophet layer 9 drops l>=1 irreps; hook layers <= 8 for equivariant REPA."

    with torch.amp.autocast("cuda", enabled=False):
        frac_f32 = frac_coords.detach().to(torch.float32)
        cell_f32 = cell.detach().to(torch.float32)
        sp_long = species.detach().to(torch.long)

        senders, receivers, shifts = build_batched_pbc_graph(
            frac_f32, cell_f32, batch, cutoff=teacher_box.max_cutoff
        )
        pos = torch.bmm(frac_f32.unsqueeze(1), cell_f32[batch]).squeeze(1)
        if senders.numel() > 0:
            edge_batch = batch[senders]
            displacements = (
                pos[senders]
                - pos[receivers]
                + torch.bmm(shifts.unsqueeze(1), cell_f32[edge_batch]).squeeze(1)
            )
        else:
            displacements = torch.zeros((0, 3), dtype=torch.float32, device=device)

        node_z_feat1 = teacher.node_z_emb_fn1(sp_long)
        node_z_feat2 = teacher.node_z_emb_fn2(sp_long)

        edge_distance = torch.linalg.norm(displacements, ord=2, dim=-1)
        medge_masks = [edge_distance < c for c in teacher.cutoffs]
        multi_scalars = []
        for i, c in enumerate(teacher.cutoffs):
            m = medge_masks[i]
            senders_, receivers_ = senders[m], receivers[m]
            edge_dist = edge_distance[m]
            if teacher.model_name == "prophet-06":
                edge_radial = teacher.edge_radial_fn[i](edge_dist)
            else:
                edge_radial = bessel_basis(edge_dist, teacher.radial_basis_size, c)
            edge_radial = teacher.rbf_proj1[i](edge_radial)
            edge_envelope = polynomial_cutoff(edge_dist, c).unsqueeze(-1)
            edge_atom_type = node_z_feat1[senders_]
            msg_aggr = scatter(
                edge_atom_type * edge_radial * edge_envelope,
                receivers_,
                dim=0,
                dim_size=len(sp_long),
            )
            multi_scalars.append(msg_aggr)

        node_scalars = torch.cat(multi_scalars, dim=-1)
        node_scalars = teacher.mc_proj(node_scalars)
        node_scalars = teacher.update_mlp(torch.cat([node_z_feat2, node_scalars], dim=-1))

        multi_edge_scalars = []
        medge_envelopes = []
        for i, c in enumerate(teacher.cutoffs):
            m = medge_masks[i]
            senders_, receivers_ = senders[m], receivers[m]
            edge_dist = edge_distance[m]
            if teacher.model_name == "prophet-06":
                edge_radial = teacher.edge_radial_fn[i](edge_dist)
            else:
                edge_radial = bessel_basis(edge_dist, teacher.radial_basis_size, c)
            edge_radial = teacher.rbf_proj2[i](edge_radial)
            edge_envelope = polynomial_cutoff(edge_dist, c).unsqueeze(-1)
            edge_scalar = (node_scalars[senders_] + node_scalars[receivers_]) * edge_radial * edge_envelope
            multi_edge_scalars.append(edge_scalar)
            medge_envelopes.append(edge_envelope)

        sh = o3.spherical_harmonics(
            o3.Irreps.spherical_harmonics(teacher.lmax),
            displacements,
            normalize=True,
            normalization="component",
        )

        target_set = set(target_layers)
        outputs: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        node_irreps = None
        for idx in range(max_layer + 1):
            node_scalars, node_irreps = teacher.layers[idx](
                node_scalars,
                node_irreps,
                sp_long,
                sh,
                multi_edge_scalars,
                senders,
                receivers,
                medge_masks,
                medge_envelopes,
            )
            if idx in target_set:
                outputs[idx] = (node_scalars.detach(), node_irreps.detach())

    return outputs


class EquivariantLayerProjector(nn.Module):
    """O(3)-equivariant projector mapping Student (s, F) to Teacher (s, F)."""

    def __init__(
        self,
        student_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        teacher_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        student_scalar_dim: int = 256,
        teacher_scalar_dim: int = 256,
    ) -> None:
        super().__init__()
        self.s_irreps = o3.Irreps(student_irreps)
        self.t_irreps = o3.Irreps(teacher_irreps)
        self.shared_irreps = o3.Irreps(
            [(mul, ir) for mul, ir in self.t_irreps if ir.l <= self.s_irreps.lmax]
        )

        self.scalar_proj = nn.Sequential(
            nn.Linear(student_scalar_dim, teacher_scalar_dim),
            nn.LayerNorm(teacher_scalar_dim),
            nn.SiLU(),
            nn.Linear(teacher_scalar_dim, teacher_scalar_dim),
        )
        self.eq_ffn = EQFFN(self.s_irreps)
        self.irrep_linear = o3.Linear(self.s_irreps, self.shared_irreps)

    def forward(
        self, s_student: torch.Tensor, f_student: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Run e3nn linear & EQFFN in fp32 for strict O(3) precision under bf16 autocast
        with torch.amp.autocast("cuda", enabled=False):
            s_f32 = s_student.to(torch.float32)
            f_f32 = f_student.to(torch.float32)
            s_hat = self.scalar_proj(s_f32)
            _, f_gated = self.eq_ffn(s_f32, f_f32)
            f_hat = self.irrep_linear(f_gated)
        return s_hat, f_hat


class EquivariantREPALoss(nn.Module):
    """Dual-anchor centrosymmetric-safe equivariant REPA distillation loss."""

    def __init__(
        self,
        teacher_box: Optional[FrozenTeacherBox] = None,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        student_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        teacher_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        early_pair: Tuple[int, int] = (2, 4),
        late_pair: Tuple[int, int] = (4, 8),
        degree_weights: Sequence[float] = (1.0, 1.5, 1.5, 0.75, 0.75),
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self._teacher_box = (
            teacher_box if teacher_box is not None else FrozenTeacherBox(ckpt_path=ckpt_path, use_kernel=use_kernel)
        )
        self.early_pair = (int(early_pair[0]), int(early_pair[1]))
        self.late_pair = (int(late_pair[0]), int(late_pair[1]))
        self.eps = float(eps)

        self.proj_early = EquivariantLayerProjector(
            student_irreps=student_irreps, teacher_irreps=teacher_irreps
        )
        self.proj_late = EquivariantLayerProjector(
            student_irreps=student_irreps, teacher_irreps=teacher_irreps
        )

        shared_irreps = self.proj_early.shared_irreps
        self.shared_dim = shared_irreps.dim
        self._degree_slices: list[Tuple[int, int, int, float]] = []
        offset = 0
        for mul, ir in shared_irreps:
            span = mul * ir.dim
            w_l = float(degree_weights[ir.l]) if ir.l < len(degree_weights) else 1.0
            self._degree_slices.append((offset, offset + span, span, w_l))
            offset += span

    def _parity_safe_layer_loss(
        self,
        s_hat: torch.Tensor,
        f_hat: torch.Tensor,
        s_teacher: torch.Tensor,
        f_teacher_full: torch.Tensor,
    ) -> torch.Tensor:
        """Joint-RMS spherical equivariant alignment + scalar cosine loss.

        Joint RMS across all degrees guarantees denominator > 0 even at centrosymmetric
        inversion centers where odd-parity teacher blocks (1o, 3o) are identically zero.
        """
        f_teacher = f_teacher_full[:, : self.shared_dim].to(torch.float32)
        s_teacher_f32 = s_teacher.to(torch.float32)

        # 1. Scalar stream cosine loss
        s_hat_norm = F.normalize(s_hat, p=2, dim=-1, eps=self.eps)
        s_tgt_norm = F.normalize(s_teacher_f32, p=2, dim=-1, eps=self.eps)
        loss_scalar = (1.0 - torch.sum(s_hat_norm * s_tgt_norm, dim=-1)).mean()

        # 2. Joint-RMS normalized equivariant spherical distance per irrep degree
        rms_s = torch.sqrt(torch.mean(f_hat * f_hat, dim=-1, keepdim=True) + self.eps)
        rms_t = torch.sqrt(torch.mean(f_teacher * f_teacher, dim=-1, keepdim=True) + self.eps)

        f_s_unit = f_hat / rms_s
        f_t_unit = f_teacher / rms_t

        loss_eq = s_hat.sum() * 0.0
        for start, end, span, w_l in self._degree_slices:
            diff = f_s_unit[:, start:end] - f_t_unit[:, start:end]
            mse_deg = torch.sum(diff * diff, dim=-1).mean() / float(span)
            loss_eq = loss_eq + w_l * mse_deg

        return loss_scalar + loss_eq

    def forward(
        self,
        hidden_dict: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        species: torch.Tensor,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        frac_1: torch.Tensor,
        cell_1: torch.Tensor,
        batch: torch.Tensor,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]] | torch.Tensor:
        """Computes L_REPA = 0.5 * (L_REPA_early(G_t) + L_REPA_late(G_1_tilde*(G_t)))."""
        s_early_idx, t_early_idx = self.early_pair
        s_late_idx, t_late_idx = self.late_pair

        # Adaptive fallback if a 10-layer or custom student passes different layer keys
        avail_keys = sorted(hidden_dict.keys())
        max_k = avail_keys[-1]
        # Auto-adapt 6L defaults (2, 4) -> (4, max_k - 1) when running deeper models (e.g. 10L max_k=9)
        if max_k >= 8 and self.early_pair == (2, 4) and self.late_pair == (4, 8):
            s_early_idx = 4 if 4 in hidden_dict else avail_keys[len(avail_keys) // 3]
            s_late_idx = (max_k - 1) if (max_k - 1) in hidden_dict else avail_keys[-2]
        if s_early_idx not in hidden_dict:
            s_early_idx = avail_keys[0]
        if s_late_idx not in hidden_dict:
            s_late_idx = avail_keys[-1]

        num_graphs = cell_t.shape[0]

        # 1. Instantaneous geometry teacher features at G_t -> layers[t_early_idx]
        t_feats_gt = extract_prophet_teacher_features(
            self._teacher_box,
            species=species,
            frac_coords=frac_t,
            cell=cell_t,
            batch=batch,
            target_layers=(t_early_idx,),
        )

        # 2. Periodic-safe Left-Polar Metric Co-Frame equilibrium G_1_tilde*(G_t) -> layers[t_late_idx]
        with torch.no_grad():
            delta_f_01 = zero_com_torus_logmap(frac_t, frac_1, batch=batch, num_graphs=num_graphs)
            frac_1_coframe = torch.remainder(frac_t.to(torch.float32) + delta_f_01.to(torch.float32), 1.0)
            cell_1_coframe = left_polar_coframe_cell(cell_t, cell_1)

        t_feats_g1 = extract_prophet_teacher_features(
            self._teacher_box,
            species=species,
            frac_coords=frac_1_coframe,
            cell=cell_1_coframe,
            batch=batch,
            target_layers=(t_late_idx,),
        )

        s_s_early, f_s_early = hidden_dict[s_early_idx]
        s_hat_early, f_hat_early = self.proj_early(s_s_early, f_s_early)
        s_t_early, f_t_early = t_feats_gt[t_early_idx]
        loss_early = self._parity_safe_layer_loss(s_hat_early, f_hat_early, s_t_early, f_t_early)

        s_s_late, f_s_late = hidden_dict[s_late_idx]
        s_hat_late, f_hat_late = self.proj_late(s_s_late, f_s_late)
        s_t_late, f_t_late = t_feats_g1[t_late_idx]
        loss_late = self._parity_safe_layer_loss(s_hat_late, f_hat_late, s_t_late, f_t_late)

        total_loss = 0.5 * (loss_early + loss_late)
        if return_stats:
            stats = {
                "repa_early_loss": float(loss_early.detach().item()),
                "repa_late_loss": float(loss_late.detach().item()),
            }
            return total_loss, stats
        return total_loss
