"""AtomicFlow-F: Quotient-Manifold Riemannian Flow with Conservative E+F Trunk.

Top-level alias package re-exporting the public inference API from ``prophet_flow``
so both ``from atomicflow import ...`` and ``from prophet_flow import ...`` work
identically without breaking backward compatibility.
"""

from __future__ import annotations

from typing import Any

from prophet_flow import __version__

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
