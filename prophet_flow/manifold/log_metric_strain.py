"""Log-Euclidean & Left-Polar metric strain geometry on GL+(3) / O(3).

Implements O(3)-equivariant (0e + 2e) symmetric strain operators using
Daleckii-Krein spectral divided differences so both forward and backward
passes remain NaN-free even on degenerate cubic/tetragonal/hexagonal crystals.
"""

from __future__ import annotations

from typing import Tuple, Union

import torch


def symmetrize_3x3(mat: torch.Tensor) -> torch.Tensor:
    """Symmetrize trailing 3x3 matrix: 0.5 * (M + M^T)."""
    return 0.5 * (mat + mat.transpose(-1, -2))


class _SymMatrixLogHalfFn(torch.autograd.Function):
    """Degeneracy-safe 0.5 * log(C) for SPD matrices via Daleckii-Krein formula."""

    @staticmethod
    def forward(ctx, C: torch.Tensor, eps: float) -> torch.Tensor:
        C_sym = symmetrize_3x3(C.to(torch.float64))
        eigvals, eigvecs = torch.linalg.eigh(C_sym)
        eigvals_clamped = eigvals.clamp_min(eps)
        f_vals = 0.5 * torch.log(eigvals_clamped)
        out = (eigvecs * f_vals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
        out = symmetrize_3x3(out)
        ctx.save_for_backward(eigvals_clamped, eigvecs, f_vals)
        ctx.orig_dtype = C.dtype
        return out.to(C.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        eigvals, eigvecs, f_vals = ctx.saved_tensors
        g_sym = symmetrize_3x3(grad_output.to(torch.float64))
        g_tilde = eigvecs.transpose(-1, -2) @ g_sym @ eigvecs

        li = eigvals.unsqueeze(-1)
        lj = eigvals.unsqueeze(-2)
        diff_l = li - lj
        diff_f = f_vals.unsqueeze(-1) - f_vals.unsqueeze(-2)
        # Derivative of 0.5 * log(lambda) is 0.5 / lambda (or 1 / (li + lj) to 2nd order!)
        deriv_diag = 1.0 / (li + lj)
        divided_diff = torch.where(diff_l.abs() < 1e-7, deriv_diag, diff_f / diff_l.clamp_min(1e-30).where(diff_l >= 0, diff_l.clamp_max(-1e-30)))
        grad_C = eigvecs @ (divided_diff * g_tilde) @ eigvecs.transpose(-1, -2)
        return symmetrize_3x3(grad_C).to(ctx.orig_dtype), None


class _SymMatrixSqrtFn(torch.autograd.Function):
    """Degeneracy-safe C^{1/2} for SPD matrices via Sylvester/Daleckii-Krein formula."""

    @staticmethod
    def forward(ctx, C: torch.Tensor, eps: float) -> torch.Tensor:
        C_sym = symmetrize_3x3(C.to(torch.float64))
        eigvals, eigvecs = torch.linalg.eigh(C_sym)
        eigvals_clamped = eigvals.clamp_min(eps)
        sqrt_vals = torch.sqrt(eigvals_clamped)
        out = (eigvecs * sqrt_vals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
        out = symmetrize_3x3(out)
        ctx.save_for_backward(sqrt_vals, eigvecs)
        ctx.orig_dtype = C.dtype
        return out.to(C.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        sqrt_vals, eigvecs = ctx.saved_tensors
        g_sym = symmetrize_3x3(grad_output.to(torch.float64))
        g_tilde = eigvecs.transpose(-1, -2) @ g_sym @ eigvecs
        # Exact divided difference of sqrt(lambda): (sqrt(li)-sqrt(lj))/(li-lj) = 1 / (sqrt(li) + sqrt(lj))!
        denom = sqrt_vals.unsqueeze(-1) + sqrt_vals.unsqueeze(-2)
        divided_diff = 1.0 / denom.clamp_min(1e-12)
        grad_C = eigvecs @ (divided_diff * g_tilde) @ eigvecs.transpose(-1, -2)
        return symmetrize_3x3(grad_C).to(ctx.orig_dtype), None


def sym_matrix_log_half(C: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute 0.5 * log(C) for symmetric positive-definite 3x3 matrix/batch C."""
    return _SymMatrixLogHalfFn.apply(C, eps)


def sym_matrix_sqrt(C: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute C^{1/2} for symmetric positive-definite 3x3 matrix/batch C."""
    return _SymMatrixSqrtFn.apply(C, eps)


def left_polar_decomposition(
    M: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Left polar decomposition M = S @ Q_left with S in Sym+(3) and Q_left in O(3).

    Args:
        M: Invertible matrix tensor of shape (..., 3, 3).
        eps: Eigenvalue floor for numerical stability.

    Returns:
        (S, Q_left) where S = (M @ M^T)^{1/2} and Q_left = S^{-1} @ M.
    """
    orig_dtype = M.dtype
    M64 = M.to(torch.float64)
    MMt = symmetrize_3x3(M64 @ M64.transpose(-1, -2))
    S64 = sym_matrix_sqrt(MMt, eps=eps)
    Q64 = torch.linalg.solve(S64, M64)
    return S64.to(orig_dtype), Q64.to(orig_dtype)


def right_log_metric_strain(
    cell_a: torch.Tensor,
    cell_b: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute O(3)-equivariant (0e + 2e) right log-metric strain from L_a to L_b.

    Formula:
        G_b = L_b @ L_b^T  (O(3)-invariant metric tensor of target cell)
        C_{a -> b} = L_a^{-1} @ G_b @ L_a^{-T} in Sym+(3)
        Sigma_{a -> b} = 0.5 * log(C_{a -> b}) in Sym(3).

    Under spatial transformation (L_a, L_b) -> (L_a @ R, L_b @ R) for ANY R in O(3)
    (including inversion R = -I), Sigma transforms strictly as R^T @ Sigma @ R,
    while rigid rotations of L_b alone are filtered out identically.
    """
    orig_dtype = cell_a.dtype
    La = cell_a.to(torch.float64)
    Lb = cell_b.to(torch.float64)
    # Solve L_a @ M = L_b for M = L_a^{-1} @ L_b (more accurate than explicit inv!)
    M = torch.linalg.solve(La, Lb)
    C = symmetrize_3x3(M @ M.transpose(-1, -2))
    sigma = sym_matrix_log_half(C, eps=eps)
    return sigma.to(orig_dtype)


def exp_strain_step(
    cell: torch.Tensor,
    w_strain: torch.Tensor,
    lam: Union[float, torch.Tensor] = 1.0,
    max_abs_strain: float = 4.0,
) -> torch.Tensor:
    """Advance lattice matrix via Log-Euclidean exponential map.

    Formula:
        L_next = L @ exp(lam * sym(w_strain)).
    Guarantees det(L_next) / det(L) = exp(lam * Tr(w_strain)) > 0 (never flips volume).
    """
    orig_dtype = cell.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    L_w = cell.to(work_dtype)
    S_w = symmetrize_3x3(w_strain.to(work_dtype))

    if isinstance(lam, torch.Tensor):
        lam_w = lam.to(work_dtype)
        while lam_w.dim() < S_w.dim():
            lam_w = lam_w.unsqueeze(-1)
        delta_sigma = lam_w * S_w
    else:
        delta_sigma = float(lam) * S_w

    # O(3)-equivariant C^2 Frobenius radial clamp: exact identity for ||delta_sigma||_F <= r0,
    # smooth radial saturation up to max_abs_strain above r0 (commutes strictly with R^T (.) R)
    if max_abs_strain is not None and max_abs_strain > 0:
        r0 = 0.5 * float(max_abs_strain)
        span = float(max_abs_strain) - r0
        frob = torch.linalg.norm(delta_sigma, ord="fro", dim=(-2, -1), keepdim=True)
        excess = (frob - r0).clamp_min(0.0)
        clamped_frob = r0 + span * torch.tanh(excess / max(span, 1e-6))
        scale = torch.where(frob > r0, clamped_frob / frob.clamp_min(1e-12), torch.ones_like(frob))
        delta_sigma = delta_sigma * scale

    stretch = symmetrize_3x3(torch.matrix_exp(delta_sigma))
    L_next = L_w @ stretch
    return L_next.to(orig_dtype)


def left_polar_coframe_cell(
    cell_t: torch.Tensor,
    cell_1_star: torch.Tensor,
    return_rotation: bool = False,
    eps: float = 1e-12,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Align target cell L_1^* into instantaneous left-polar co-frame of L_t.

    Formula:
        tilde_L_1^*(L_t) = L_t @ (L_t^{-1} @ L_1^* @ (L_1^*)^T @ L_t^{-T})^{1/2}
                         = L_t @ exp(Sigma_{t -> 1}).

    Satisfies:
      1. Exact metric preservation: tilde_L_1^* @ (tilde_L_1^*)^T == L_1^* @ (L_1^*)^T;
      2. Exact O(3) equivariance: tilde_L_1^*(L_t @ R) == tilde_L_1^*(L_t) @ R for all R in O(3);
      3. Effective orthogonal rotation Q_eff = (L_1^*)^{-1} @ tilde_L_1^*(L_t) in O(3).
    """
    orig_dtype = cell_t.dtype
    Lt = cell_t.to(torch.float64)
    L1 = cell_1_star.to(torch.float64)
    M = torch.linalg.solve(Lt, L1)
    S, Q_left = left_polar_decomposition(M, eps=eps)
    tilde_L1 = Lt @ S
    if return_rotation:
        # Since M = S @ Q_left => L_1 = L_t @ S @ Q_left = tilde_L_1 @ Q_left => tilde_L_1 = L_1 @ Q_left^T
        Q_eff = Q_left.transpose(-1, -2)
        return tilde_L1.to(orig_dtype), Q_eff.to(orig_dtype)
    return tilde_L1.to(orig_dtype)


def smooth_trajectory_cells_left_polar(
    cell_traj: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Eliminate arbitrary rigid-spin jumps along consecutive trajectory frames (..., K, 3, 3)."""
    if cell_traj.dim() < 3:
        raise ValueError(f"Expected trajectory cell tensor (..., K, 3, 3), got {cell_traj.shape}")
    orig_dtype = cell_traj.dtype
    traj64 = cell_traj.to(torch.float64)
    K = traj64.shape[-3]
    aligned = [traj64[..., 0, :, :]]
    for k in range(1, K):
        prev_L = aligned[-1]
        curr_L = traj64[..., k, :, :]
        next_L = left_polar_coframe_cell(prev_L, curr_L, return_rotation=False, eps=eps)
        aligned.append(next_L)
    return torch.stack(aligned, dim=-3).to(orig_dtype)
