"""Vendored MIT-licensed equivariant layer primitives from Kairos Materials Prophet.

See LICENSE and LICENSE-THIRD-PARTY in this directory for attribution and terms.
"""

from .layer_norm import RMSLayerNorm
from .model import (
    EQFFN,
    GaussianSmearing,
    Prophet,
    ScalarMLP,
    TPConvolution,
    bessel_basis,
    has_openequivariance,
    load_model,
    polynomial_cutoff,
    resolve_use_kernel,
    scatter,
)

__all__ = [
    "EQFFN",
    "GaussianSmearing",
    "Prophet",
    "RMSLayerNorm",
    "ScalarMLP",
    "TPConvolution",
    "bessel_basis",
    "has_openequivariance",
    "load_model",
    "polynomial_cutoff",
    "resolve_use_kernel",
    "scatter",
]
