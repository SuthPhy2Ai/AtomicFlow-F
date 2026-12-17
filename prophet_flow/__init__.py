"""AtomicFlow-F: Quotient-Manifold Riemannian Flow with Conservative E+F Trunk."""

from __future__ import annotations

import sys
from pathlib import Path

__version__ = "1.0.0"

# Ensure vendored MIT-licensed `prophet` equivariant primitives are importable
# from any working directory without requiring manual PYTHONPATH configuration.
_VENDOR_PROPHET = Path(__file__).resolve().parent.parent / "third_party" / "prophet"
if _VENDOR_PROPHET.is_dir():
    _vendor_str = str(_VENDOR_PROPHET)
    if _vendor_str not in sys.path:
        sys.path.append(_vendor_str)

