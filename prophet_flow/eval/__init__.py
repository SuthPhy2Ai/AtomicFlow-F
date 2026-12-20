"""Matbench Discovery evaluation helpers and zero-teacher runtime firewall.

Exports from ``official_matbench_metrics`` are loaded lazily so importing
``prophet_flow.eval.zero_teacher_firewall`` (e.g. from ``AtomicFlowCalculator``
or ``AtomicFlowRelaxer``) does not eagerly import ``pandas`` or ``pymatgen``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_MATBENCH_DATA_DIR",
    "DEFAULT_WBM_SUMMARY_CSV",
    "LEGACY_2023_WBM_SUMMARY_CSV",
    "DEFAULT_WBM_CSE_JSONL",
    "DEFAULT_MP_ELEM_REFS_JSON",
    "STABILITY_THRESHOLD",
    "MAX_E_FORM_ERROR_THRESHOLD",
    "RMSD_AUC_CUTOFF",
    "OFFICIAL_DISCOVERY_KEYS",
    "EACH_TRUE_COL",
    "E_FORM_DFT_COL",
    "UNIQ_PROTO_COL",
    "MAT_ID_COL",
    "SUBSET_FULL",
    "SUBSET_UNIQ",
    "calculate_cps",
    "load_mp_elemental_ref_energies",
    "compute_official_mp2020_e_form",
    "pred_hull_dist",
    "classify_stable",
    "stable_metrics",
    "wbm_uniq_proto_prevalence",
    "prepare_model_predictions",
    "calc_discovery_metrics",
    "format_leaderboard_round3",
    "evaluate_official_wbm_discovery",
    "rmsd_auc",
    "get_sym_info_from_structs",
    "pred_vs_ref_struct_symmetry",
    "calc_geo_opt_metrics",
    "evaluate_official_wbm_geo_opt",
]

_EXPORT_SET = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _EXPORT_SET:
        from . import official_matbench_metrics

        return getattr(official_matbench_metrics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _EXPORT_SET)
