"""Crystal quotient manifold (T^{3N} / T^3) geometry and worldline utilities.

Provides exact periodic translation-invariant (T^3) and O(3)-compatible tangent
maps between fractional/Cartesian crystal configurations:
  - Circular-mean initialized 2-step zero-CoM torus logarithmic map
  - Continuous worldline trajectory unwrapping without Hungarian jumps
  - Instantaneous Cartesian chord displacement (1o) and fractional pullback step
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch


def wrap_fractional(delta_frac: torch.Tensor) -> torch.Tensor:
    """Wrap fractional coordinate differences into [-0.5, 0.5) via minimum image.

    Computes delta - round(delta) in float64 for boundary precision, while
    preserving straight-through gradients with respect to delta_frac.
    """
    orig_dtype = delta_frac.dtype
    rounded = torch.round(delta_frac.detach().to(torch.float64)).to(orig_dtype)
    return delta_frac - rounded


def mod_unit_interval(frac: torch.Tensor) -> torch.Tensor:
    """Map fractional coordinates strictly into [0, 1) while keeping exact gradients."""
    orig_dtype = frac.dtype
    k = torch.floor(frac.detach().to(torch.float64)).to(orig_dtype)
    rem = frac - k
    extra = (rem.detach() >= 1.0).to(orig_dtype) - (rem.detach() < 0.0).to(orig_dtype)
    return rem - extra


def _infer_num_graphs(batch: torch.Tensor, num_graphs: Optional[int] = None) -> int:
    if num_graphs is not None:
        return int(num_graphs)
    if batch.numel() == 0:
        return 0
    return int(batch.max().item()) + 1


def scatter_mean_atoms(
    src: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
) -> torch.Tensor:
    """Compute per-graph mean over atoms in float64-accumulated precision."""
    if batch is None:
        return src.mean(dim=-2, keepdim=True)
    if src.numel() == 0:
        B = _infer_num_graphs(batch, num_graphs)
        return torch.zeros((B, src.shape[-1]), dtype=src.dtype, device=src.device)

    B = _infer_num_graphs(batch, num_graphs)
    work_dtype = torch.float64 if src.dtype == torch.float64 else torch.float32
    src_w = src.to(work_dtype)
    out = torch.zeros((B, src.shape[-1]), dtype=work_dtype, device=src.device)
    out.index_add_(0, batch, src_w)
    counts = torch.zeros((B, 1), dtype=work_dtype, device=src.device)
    counts.index_add_(
        0,
        batch,
        torch.ones((src.shape[0], 1), dtype=work_dtype, device=src.device),
    )
    return (out / counts.clamp_min(1.0)).to(src.dtype)


def project_zero_com(
    vec: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
) -> torch.Tensor:
    """Project per-atom vectors onto the zero-center-of-mass subspace per crystal."""
    if vec.numel() == 0:
        return vec
    if batch is None:
        return vec - vec.mean(dim=-2, keepdim=True)
    mean_per_graph = scatter_mean_atoms(vec, batch=batch, num_graphs=num_graphs)
    return vec - mean_per_graph.index_select(0, batch)


def zero_com_torus_logmap(
    frac_a: torch.Tensor,
    frac_b: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
    num_iters: int = 2,
    return_shift: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute exact zero-CoM minimum-image tangent vector on T^{3N} / T^3.

    Uses exact S^1 circular-mean (Fourier 1st harmonic atan2) initialization so
    arbitrary periodic translations of either frac_a or frac_b never hit
    the +/-0.5 branch cut, followed by num_iters (default: 2) zero-CoM
    torus refinement steps:
        Delta F^(m) = wrap(F_b - c^(m-1) - F_a),
        c^(m)       = c^(m-1) + mean_{i in b}(Delta F^(m)).

    Args:
        frac_a: Starting fractional coordinates, shape (N, 3) or (..., N, 3).
        frac_b: Target fractional coordinates, same shape as frac_a.
        batch: Optional graph assignment LongTensor (N,) for batched (N, 3).
        num_graphs: Optional explicit batch size B.
        num_iters: Number of zero-CoM refinement iterations after circular init.
        return_shift: If True, also return the optimal periodic shift c_star.

    Returns:
        delta_frac of shape frac_a.shape satisfying sum_{i in b} delta_frac_i = 0,
        or (delta_frac, c_star) if return_shift=True.
    """
    if frac_a.shape != frac_b.shape:
        raise ValueError(f"Shape mismatch: frac_a {frac_a.shape} vs frac_b {frac_b.shape}")
    orig_dtype = frac_a.dtype

    with torch.no_grad():
        fa = frac_a.detach().to(torch.float64)
        fb = frac_b.detach().to(torch.float64)
        raw_diff = fb - fa
        two_pi = 2.0 * math.pi
        sin_sum = scatter_mean_atoms(torch.sin(two_pi * raw_diff), batch=batch, num_graphs=num_graphs)
        cos_sum = scatter_mean_atoms(torch.cos(two_pi * raw_diff), batch=batch, num_graphs=num_graphs)
        c_shift = torch.atan2(sin_sum, cos_sum) / two_pi  # (B, 3) or (..., 1, 3)

        for _ in range(max(int(num_iters), 1)):
            c_expanded = c_shift.index_select(0, batch) if batch is not None else c_shift
            delta_step = (fb - c_expanded - fa) - torch.round(fb - c_expanded - fa)
            mean_step = scatter_mean_atoms(delta_step, batch=batch, num_graphs=num_graphs)
            c_shift = c_shift + mean_step

        c_expanded = c_shift.index_select(0, batch) if batch is not None else c_shift
        int_offset = torch.round(fb - c_expanded - fa)

    # Differentiable straight-through zero-CoM tangent vector
    diff_unwrapped = (frac_b - frac_a) - int_offset.to(orig_dtype)
    delta_zero_com = project_zero_com(diff_unwrapped, batch=batch, num_graphs=num_graphs)

    if return_shift:
        return delta_zero_com, c_shift.to(orig_dtype)
    return delta_zero_com


def unwrap_trajectory_worldlines(
    frac_traj: torch.Tensor,
    zero_com_increments: bool = True,
) -> torch.Tensor:
    """Unwrap a discrete trajectory along continuous atom worldlines without permutations.

    Given frac_traj of shape (K, N, 3) or (..., K, N, 3), applies incremental
    minimum-image unwrapping (and optional zero-CoM projection) between consecutive frames:
        Delta F_{m -> m+1}^o = project_zero_com(wrap(F_{m+1}^raw - F_m^raw))
        F_{m+1} = F_m + Delta F_{m -> m+1}^o.
    """
    if frac_traj.dim() < 3:
        raise ValueError(f"Expected trajectory with at least 3 dims (..., K, N, 3), got {frac_traj.shape}")
    orig_dtype = frac_traj.dtype
    traj64 = frac_traj.to(torch.float64)
    raw_steps = traj64[..., 1:, :, :] - traj64[..., :-1, :, :]
    wrapped_steps = raw_steps - torch.round(raw_steps)
    if zero_com_increments:
        wrapped_steps = wrapped_steps - wrapped_steps.mean(dim=-2, keepdim=True)

    f0 = mod_unit_interval(traj64[..., :1, :, :])
    cumulative = torch.cumsum(wrapped_steps, dim=-3)
    unwrapped = torch.cat([f0, f0 + cumulative], dim=-3)
    return unwrapped.to(orig_dtype)


def compute_cartesian_chord(
    frac_a: torch.Tensor,
    frac_b: torch.Tensor,
    cell_a: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
    num_iters: int = 2,
) -> torch.Tensor:
    """Compute O(3)-equivariant (1o) zero-CoM Cartesian chord in instantaneous frame L_a.

    Formula:
        Delta R_{a -> b} = Delta F_{a -> b}^o @ L_a  in R^{N x 3} (units: Angstrom).
    """
    delta_frac = zero_com_torus_logmap(
        frac_a, frac_b, batch=batch, num_graphs=num_graphs, num_iters=num_iters
    )
    orig_dtype = frac_a.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    df = delta_frac.to(work_dtype)
    ca = cell_a.to(work_dtype)

    if batch is None:
        if ca.dim() == 2:
            chord = df @ ca
        else:
            chord = torch.matmul(df, ca)
    else:
        cell_per_atom = ca.index_select(0, batch)  # (N, 3, 3)
        chord = torch.bmm(df.unsqueeze(-2), cell_per_atom).squeeze(-2)

    return project_zero_com(chord.to(orig_dtype), batch=batch, num_graphs=num_graphs)


def step_fractional_coords(
    frac_coords: torch.Tensor,
    w_cart: torch.Tensor,
    cell: torch.Tensor,
    lam: Union[float, torch.Tensor] = 1.0,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
    wrap: bool = True,
) -> torch.Tensor:
    """Pull back Cartesian displacement vector w_cart by cell^{-1} and step frac_coords.

    Formula:
        F_next = (F + lam * (w_cart @ cell^{-1})) mod 1.
    Strictly O(3)-invariant (including inversion -I) and supercell-consistent.
    """
    orig_dtype = frac_coords.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    w_zero = project_zero_com(w_cart, batch=batch, num_graphs=num_graphs).to(work_dtype)
    inv_cell = torch.linalg.inv(cell.to(torch.float64)).to(work_dtype)

    if batch is None:
        if inv_cell.dim() == 2:
            delta_f = w_zero @ inv_cell
        else:
            delta_f = torch.matmul(w_zero, inv_cell)
        if isinstance(lam, torch.Tensor):
            lam_w = lam.to(work_dtype).view(*([1] * (delta_f.dim() - 1)), 1)
            delta_f = lam_w * delta_f
        else:
            delta_f = float(lam) * delta_f
    else:
        inv_per_atom = inv_cell.index_select(0, batch)  # (N, 3, 3)
        delta_f = torch.bmm(w_zero.unsqueeze(-2), inv_per_atom).squeeze(-2)
        if isinstance(lam, torch.Tensor):
            lam_atom = lam.to(work_dtype).index_select(0, batch).unsqueeze(-1)
            delta_f = lam_atom * delta_f
        else:
            delta_f = float(lam) * delta_f

    frac_next = frac_coords + delta_f.to(orig_dtype)
    return mod_unit_interval(frac_next) if wrap else frac_next
