from .model import Prophet, has_openequivariance, load_model, resolve_use_kernel

__all__ = ["KairosCalculator", "Prophet", "has_openequivariance", "load_model", "resolve_use_kernel"]


def __getattr__(name: str):
    if name == "KairosCalculator":
        from .calculator import KairosCalculator

        return KairosCalculator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

