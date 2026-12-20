"""AtomicFlow-F: Quotient-Manifold Riemannian Flow with Conservative E+F Trunk."""

from __future__ import annotations

from typing import Any

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AtomicFlowCalculator",
    "AtomicFlowRelaxer",
    "RelaxationResult",
    "relax_atoms_batch",
]


def __getattr__(name: str) -> Any:
    if name == "AtomicFlowCalculator":
        from prophet_flow.calculator import AtomicFlowCalculator

        return AtomicFlowCalculator
    if name in ("AtomicFlowRelaxer", "RelaxationResult", "relax_atoms_batch"):
        from prophet_flow import relaxer

        return getattr(relaxer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
