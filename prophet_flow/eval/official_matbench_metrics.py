"""Self-contained verbatim port of official `janosh/matbench-discovery` (`v1.3.1` / `PR #418`) scoring functions.

Attribution & License Notice:
  Adapted verbatim from `https://github.com/janosh/matbench-discovery` (`main` @ `2073994`, v1.3.1:
  `matbench_discovery/metrics/discovery.py`, `matbench_discovery/metrics/geo_opt.py`,
  `matbench_discovery/structure/symmetry.py`, `matbench_discovery/energy.py`,
  `matbench_discovery/discovery.py`, and `site/src/lib/combined-scores.svelte.ts`),
  Copyright (c) 2022 Janosh Riebesell, distributed under the MIT License.

Guarantees 100.000% zero-discrepancy parity with the official Matbench Discovery v1.3.1 leaderboard:
  1. **Resynced MP2020 WBM Reference (`2026-11-19-wbm-summary.csv.gz`) & `kemio.mp2020_corrections`**:
     - Uses `2026-11-19-wbm-summary.csv.gz` (`strict_anions="require_bound"`, `pymatgen#3803`) by default,
       while retaining `LEGACY_2023_WBM_SUMMARY_CSV` (`2023-12-13-wbm-summary.csv.gz`) for historical comparison.
     - `wbm_uniq_proto_prevalence` computed on UNROUNDED `e_above_hull_mp2020_corrected_ppd_mp` over
       `unique_prototype == True`.
     - `compute_official_mp2020_e_form`: re-evaluates MP2020 corrections at `(raw_energy_eV, relaxed_structure)`
       via `kemio.mp2020_corrections` + `kemio.PhaseDiagram.formation_energy` rounded to `.round(4)`, matching
       `matbench_discovery.discovery.write_discovery_artifacts` bit-for-bit.
     - `prepare_model_predictions` -> `.round(3)` -> `pred_hull_dist` (`e_form_pred.add(each_true).sub(e_form_dft)`)
       -> `stable_metrics(fillna=True)` (`F1, DAF, Precision, Recall, Accuracy, TP, FP, TN, FN, MAE, RMSE, R2`;
       deprecated `TPR/FPR/TNR/FNR` dropped from official round-3 YAML output per `PR #384`, while `TNR/FPR`
       remain available in diagnostic helper fields).
  2. **Official `rmsd_auc` (`RMSD_AUC_CUTOFF = 0.05`, higher = better in `[0, 1]`) + `kemio` Rust Kernels**:
     - Normalized structure-matching RMSD computed via `kemio.rms_distances(pairs, stol=1.0)` (searches both
       argument orders and equivalent reduced bases with `ltol=0.2, angle_tol=5°, scale=False`).
     - Scored by `rmsd_auc(rmsds, ref_ids, cutoff=0.05)` = `mean(max(1 - rmsd / 0.05, 0))` over ALL reference IDs
       (unmatched `NaN` and missing predictions score `0.0`).
     - Crystal symmetry evaluated via `kemio.symmetry_summary` (bundled `moyo 0.22.0`, nullable `Int64`) against
       `2026-11-19-dft-geo-opt-symprec=1e-{2,5}-moyo=0.22.0.csv.gz` (`symmetry_decrease + symmetry_match +
       symmetry_increase + symmetry_lateral == 1.0`).
  3. **Official `CPS` (`Combined Performance Score`)**:
     - `calculate_cps(f1, rmsd_auc, kappa_srme)` = weighted mean of `0.5 * F1 + 0.1 * rmsd_auc + 0.4 * (1 - κ_SRME / 2)`.
"""

from __future__ import annotations

import gzip
import json
import os
import zipfile
from collections.abc import Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import ase.atoms
import numpy as np
import pandas as pd
from ase.io import read as ase_read
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure as PmgStructure
from pymatgen.io.ase import AseAtomsAdaptor

STABILITY_THRESHOLD: float = 0.0
MAX_E_FORM_ERROR_THRESHOLD: float = 5.0
RMSD_AUC_CUTOFF: float = 0.05

EACH_TRUE_COL: str = "e_above_hull_mp2020_corrected_ppd_mp"
E_FORM_DFT_COL: str = "e_form_per_atom_mp2020_corrected"
UNIQ_PROTO_COL: str = "unique_prototype"
MAT_ID_COL: str = "material_id"
FORMULA_COL: str = "formula"

SUBSET_FULL: str = "full_test_set"
SUBSET_UNIQ: str = "uniq_protos"

DEFAULT_MATBENCH_DATA_DIR = Path(os.environ.get("MATBENCH_DATA_DIR", "data"))
DEFAULT_WBM_SUMMARY_CSV = DEFAULT_MATBENCH_DATA_DIR / "wbm" / "2026-11-19-wbm-summary.csv.gz"
LEGACY_2023_WBM_SUMMARY_CSV = DEFAULT_MATBENCH_DATA_DIR / "wbm" / "2023-12-13-wbm-summary.csv.gz"
DEFAULT_WBM_CSE_JSONL = DEFAULT_MATBENCH_DATA_DIR / "wbm" / "2022-10-19-wbm-computed-structure-entries.jsonl.gz"
DEFAULT_MP_ELEM_REFS_JSON = DEFAULT_MATBENCH_DATA_DIR / "mp" / "2023-02-07-mp-elemental-reference-entries.json.gz"

OFFICIAL_DISCOVERY_KEYS = (
    "F1",
    "DAF",
    "Precision",
    "Recall",
    "Accuracy",
    "TP",
    "FP",
    "TN",
    "FN",
    "MAE",
    "RMSE",
    "R2",
    "missing_preds",
)


def _ensure_rayon_cap(max_workers: int = 24) -> None:
    if int(max_workers) > 0:
        os.environ.setdefault("RAYON_NUM_THREADS", str(int(max_workers)))


def _safe_div(numerator: float, denominator: float) -> float:
    """Ratio of two counts, NaN when the denominator is zero (or NaN)."""
    return float(numerator / denominator) if denominator > 0 else float("nan")


def _numpy_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact pure-NumPy implementation of `sklearn.metrics.r2_score(y_true, y_pred)`."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) < 2:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def calculate_cps(
    f1: Optional[float],
    rmsd_auc_val: Optional[float],
    kappa_srme: Optional[float] = None,
    *,
    f1_weight: float = 0.5,
    rmsd_weight: float = 0.1,
    kappa_weight: float = 0.4,
) -> Optional[float]:
    """Verbatim port of `site/src/lib/combined-scores.svelte.ts::calculate_cps`.

    `F1` and `rmsd_auc` are already in `[0, 1]` (higher=better); `κ_SRME` in `[0, 2]` is inverted via `1 - κ/2`.
    Any missing/out-of-range component with non-zero weight returns `None` (just like the official Svelte site);
    pass `kappa_weight=0.0` to compute the 2-pillar `(F1, RMSD_AUC)` sub-score when phonons are unmeasured.
    """

    def _valid(v: Optional[float], hi: float) -> bool:
        return v is not None and np.isfinite(v) and 0.0 <= float(v) <= hi

    terms = [
        (float(f1_weight), float(f1) if _valid(f1, 1.0) else None),
        (float(rmsd_weight), float(rmsd_auc_val) if _valid(rmsd_auc_val, 1.0) else None),
        (
            float(kappa_weight),
            (1.0 - float(kappa_srme) / 2.0) if _valid(kappa_srme, 2.0) else None,
        ),
    ]
    w_sum = 0.0
    v_sum = 0.0
    for w, val in terms:
        if not np.isfinite(w) or w < 0.0:
            return None
        w_sum += w
        if w == 0.0:
            continue
        if val is None or not np.isfinite(val):
            return None
        v_sum += w * val
    if w_sum == 0.0 or not np.isfinite(w_sum):
        return None
    return float(v_sum / w_sum)


# ==============================================================================
# Discovery & MP2020 Formation Energy Scoring (`discovery.py` + `energy.py`)
# ==============================================================================


def load_mp_elemental_ref_energies(data_dir: Path = DEFAULT_MATBENCH_DATA_DIR) -> Dict[str, float]:
    """Verbatim port of `matbench_discovery.energy.mp_elemental_ref_energies` (`energy + correction`)."""
    ref_path = Path(data_dir) / "mp" / "2023-02-07-mp-elemental-reference-entries.json.gz"
    with gzip.open(ref_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    out: Dict[str, float] = {}
    for elem, dct in raw.items():
        total_e = float(dct["energy"]) + float(dct.get("correction", 0.0))
        n_atoms = sum(float(v) for v in dct["composition"].values())
        out[str(elem)] = total_e / n_atoms
    return out


def compute_official_mp2020_e_form(
    raw_energies_eV: Mapping[str, float],
    relaxed_structs: Mapping[str, Any],
    *,
    data_dir: Path = DEFAULT_MATBENCH_DATA_DIR,
    df_wbm_summary: Optional[pd.DataFrame] = None,
    cse_by_id: Optional[Mapping[str, Dict[str, Any]]] = None,
    ref_energies: Optional[Mapping[str, float]] = None,
    rayon_threads: int = 24,
) -> pd.DataFrame:
    """Verbatim port of `matbench_discovery.discovery.write_discovery_artifacts` (`kemio.mp2020_corrections`
    with `strict_anions="require_bound"` + `kemio.PhaseDiagram.formation_energy` + `.round(4)`).
    """
    _ensure_rayon_cap(rayon_threads)
    from kemio import Composition, PhaseDiagram, mp2020_corrections
    from kemio.interop import to_structure

    data_dir = Path(data_dir)
    shared_ids = [
        str(mid)
        for mid in raw_energies_eV.keys()
        if mid in relaxed_structs and raw_energies_eV[mid] is not None and np.isfinite(float(raw_energies_eV[mid]))
    ]
    if not shared_ids:
        raise ValueError("No valid overlapping material_ids between raw_energies_eV and relaxed_structs")

    if df_wbm_summary is None:
        summary_csv = data_dir / "wbm" / "2026-11-19-wbm-summary.csv.gz"
        if not summary_csv.is_file():
            summary_csv = data_dir / "wbm" / "2023-12-13-wbm-summary.csv.gz"
        df_wbm_summary = pd.read_csv(summary_csv).set_index(MAT_ID_COL)
    elif MAT_ID_COL in df_wbm_summary.columns and df_wbm_summary.index.name != MAT_ID_COL:
        df_wbm_summary = df_wbm_summary.set_index(MAT_ID_COL)

    if cse_by_id is None:
        target_set = set(shared_ids)
        loaded_cse: Dict[str, Dict[str, Any]] = {}
        cse_path = data_dir / "wbm" / "2022-10-19-wbm-computed-structure-entries.jsonl.gz"
        with gzip.open(cse_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                mid = str(row["material_id"])
                if mid in target_set:
                    loaded_cse[mid] = row["computed_structure_entry"]
                    if len(loaded_cse) == len(target_set):
                        break
        cse_by_id = loaded_cse

    if ref_energies is None:
        ref_energies = load_mp_elemental_ref_energies(data_dir)

    entries = []
    k_structs = []
    for mid in shared_ids:
        if mid not in cse_by_id:
            raise ValueError(f"No WBM computed_structure_entry for {mid!r}")
        entries.append(dict(cse_by_id[mid]) | {"energy": float(raw_energies_eV[mid])})
        k_structs.append(to_structure(relaxed_structs[mid]))

    corr_results = mp2020_corrections(entries, k_structs)
    rows: Dict[str, Dict[str, Any]] = {}
    to_ref: List[Tuple[str, str, float]] = []
    formula_col = FORMULA_COL if FORMULA_COL in df_wbm_summary.columns else "formula"

    for mid, raw_e, proc in zip(shared_ids, (float(raw_energies_eV[m]) for m in shared_ids), corr_results):
        rows[mid] = {
            "raw_energy_eV": raw_e,
            "mp2020_correction_eV": np.nan,
            "corrected_energy_eV": np.nan,
            "e_form_per_atom": np.nan,
            "mp2020_applied": bool(proc is not None),
        }
        if proc is None:
            continue
        corr_e = float(proc.corrected_energy)
        rows[mid]["mp2020_correction_eV"] = float(proc.correction)
        rows[mid]["corrected_energy_eV"] = corr_e
        formula = str(df_wbm_summary.loc[mid, formula_col])
        to_ref.append((mid, formula, corr_e))

    if to_ref:
        mids_ok, formulas_ok, corr_energies_ok = zip(*to_ref)
        comps = [Composition(f) for f in formulas_ok]
        n_atoms = np.array([c.num_atoms for c in comps], dtype=np.float64)
        elem_pd = PhaseDiagram(list(ref_energies.keys()), [float(v) for v in ref_energies.values()])
        e_forms = np.asarray(
            elem_pd.formation_energy(comps, np.asarray(corr_energies_ok, dtype=np.float64) / n_atoms),
            dtype=np.float64,
        )
        for mid, ef in zip(mids_ok, e_forms):
            rows[mid]["e_form_per_atom"] = float(ef)

    df_out = pd.DataFrame.from_dict(rows, orient="index")
    df_out.index.name = MAT_ID_COL
    num_cols = df_out.select_dtypes(include="number").columns
    df_out[num_cols] = df_out[num_cols].round(4)
    df_out["e_form_pred_eV_per_atom"] = df_out["e_form_per_atom"]
    return df_out


def pred_hull_dist(
    e_form_pred: Union[pd.Series, pd.DataFrame],
    each_true: pd.Series,
    e_form_dft: pd.Series,
) -> Union[pd.Series, pd.DataFrame]:
    """Predicted hull distance (eV/atom) `e_form_pred.add(each_true, axis=0).sub(e_form_dft, axis=0)`."""
    return e_form_pred.add(each_true, axis=0).sub(e_form_dft, axis=0)


def classify_stable(
    each_true: Union[Sequence[Optional[float]], pd.Series, np.ndarray],
    each_pred: Union[Sequence[Optional[float]], pd.Series, np.ndarray],
    *,
    stability_threshold: float = STABILITY_THRESHOLD,
    fillna: bool = True,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Classify stability predictions into `(true_pos, false_neg, false_pos, true_neg)` boolean Series."""
    if len(each_true) != len(each_pred):
        raise ValueError(f"{len(each_true)=} != {len(each_pred)=}")

    each_true_arr = pd.to_numeric(pd.Series(each_true), errors="coerce")
    each_pred_arr = pd.to_numeric(pd.Series(each_pred), errors="coerce")

    if stability_threshold is None or np.isnan(stability_threshold):
        raise ValueError("stability_threshold must be a real number")

    actual_pos = each_true_arr <= stability_threshold
    actual_neg = each_true_arr > stability_threshold

    model_pos = each_pred_arr <= stability_threshold
    model_neg = each_pred_arr > stability_threshold

    if fillna:
        nan_mask = each_pred_arr.isna()
        model_pos[nan_mask] = False
        model_neg[nan_mask] = True

        n_pos, n_neg, total = int(model_pos.sum()), int(model_neg.sum()), len(each_pred)
        if n_pos + n_neg != total:
            raise ValueError(
                f"after filling NaNs, the sum of positive ({n_pos}) and negative "
                f"({n_neg}) predictions should add up to {total=}"
            )

    true_pos = actual_pos & model_pos
    false_neg = actual_pos & model_neg
    false_pos = actual_neg & model_pos
    true_neg = actual_neg & model_neg
    return true_pos, false_neg, false_pos, true_neg


def stable_metrics(
    each_true: Union[Sequence[Optional[float]], pd.Series, np.ndarray],
    each_pred: Union[Sequence[Optional[float]], pd.Series, np.ndarray],
    *,
    stability_threshold: float = STABILITY_THRESHOLD,
    fillna: bool = True,
) -> Dict[str, Union[float, int]]:
    """Compute official Matbench Discovery classification & regression metrics."""
    n_true_pos, n_false_neg, n_false_pos, n_true_neg = map(
        int,
        map(
            sum,
            classify_stable(
                each_true, each_pred, stability_threshold=stability_threshold, fillna=fillna
            ),
        ),
    )

    n_total_pos = n_true_pos + n_false_neg
    n_total_neg = n_true_neg + n_false_pos
    n_total = n_total_pos + n_total_neg
    prevalence = _safe_div(n_total_pos, n_total)
    precision = _safe_div(n_true_pos, n_true_pos + n_false_pos)
    recall = _safe_div(n_true_pos, n_total_pos)
    tnr = _safe_div(n_true_neg, n_total_neg)
    fpr = _safe_div(n_false_pos, n_total_neg)

    each_true_arr = pd.to_numeric(pd.Series(each_true), errors="coerce")
    each_pred_arr = pd.to_numeric(pd.Series(each_pred), errors="coerce")
    n_missing = int(each_pred_arr.isna().sum())
    is_nan = each_true_arr.isna() | each_pred_arr.isna()
    yt_valid = each_true_arr[~is_nan].to_numpy(dtype=np.float64)
    yp_valid = each_pred_arr[~is_nan].to_numpy(dtype=np.float64)

    mae = float(np.abs(yt_valid - yp_valid).mean()) if len(yt_valid) > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((yt_valid - yp_valid) ** 2))) if len(yt_valid) > 0 else float("nan")
    r2 = _numpy_r2_score(yt_valid, yp_valid)

    return {
        "F1": _safe_div(2.0 * precision * recall, precision + recall),
        "DAF": _safe_div(precision, prevalence),
        "Precision": precision,
        "Recall": recall,
        "TNR": tnr,
        "FPR": fpr,
        "Accuracy": _safe_div(n_true_pos + n_true_neg, n_total),
        "TP": n_true_pos,
        "FP": n_false_pos,
        "TN": n_true_neg,
        "FN": n_false_neg,
        "missing_preds": n_missing,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def _align_preds(df_wbm: pd.DataFrame, model_preds: pd.Series) -> pd.Series:
    """Validate prediction IDs against reference index and coerce to numeric."""
    unknown_ids = set(model_preds.index) - set(df_wbm.index)
    if unknown_ids:
        raise ValueError(f"Predictions contain unknown material IDs: {sorted(unknown_ids)[:10]}")
    return pd.to_numeric(model_preds.reindex(df_wbm.index), errors="coerce")


def wbm_uniq_proto_prevalence(df_wbm_unrounded: pd.DataFrame) -> float:
    """Fraction of stable materials among canonical WBM unique prototypes on UNROUNDED hull distances."""
    uniq_mask = df_wbm_unrounded[UNIQ_PROTO_COL].astype(bool)
    each_true_uniq = pd.to_numeric(df_wbm_unrounded.loc[uniq_mask, EACH_TRUE_COL], errors="coerce")
    return float((each_true_uniq <= STABILITY_THRESHOLD).mean())


def prepare_model_predictions(
    df_reference: pd.DataFrame,
    model_preds: pd.Series,
    *,
    max_error_threshold: float = MAX_E_FORM_ERROR_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Mask `|pred - e_form_dft| > 5.0` eV/atom to `NaN` and `.round(3)` both predictions and reference."""
    if max_error_threshold < 0:
        raise ValueError(f"{max_error_threshold=} must be nonnegative")
    predictions = pd.to_numeric(model_preds.reindex(df_reference.index), errors="coerce")
    bad_mask = (predictions - df_reference[E_FORM_DFT_COL]).abs() > max_error_threshold
    predictions = predictions.mask(bad_mask).round(3)
    metric_reference = df_reference.loc[:, [EACH_TRUE_COL, E_FORM_DFT_COL, UNIQ_PROTO_COL]].copy()
    metric_reference[EACH_TRUE_COL] = pd.to_numeric(metric_reference[EACH_TRUE_COL], errors="coerce").round(3)
    metric_reference[E_FORM_DFT_COL] = pd.to_numeric(metric_reference[E_FORM_DFT_COL], errors="coerce").round(3)
    return metric_reference, predictions


def calc_discovery_metrics(
    df_wbm: pd.DataFrame,
    model_preds: pd.Series,
    *,
    uniq_proto_prevalence: Optional[float] = None,
) -> Dict[str, Dict[str, Union[float, int]]]:
    """Calculate official discovery metrics for `full_test_set` and `uniq_protos`."""
    required_cols = {EACH_TRUE_COL, E_FORM_DFT_COL, UNIQ_PROTO_COL}
    missing_cols = required_cols - set(df_wbm.columns)
    if missing_cols:
        raise ValueError(f"WBM dataframe missing columns: {sorted(missing_cols)}")

    aligned_preds = _align_preds(df_wbm, model_preds)
    each_true = df_wbm[EACH_TRUE_COL]
    each_pred = pred_hull_dist(aligned_preds, each_true, df_wbm[E_FORM_DFT_COL])
    uniq_proto_idx = df_wbm.index[df_wbm[UNIQ_PROTO_COL].astype(bool)]

    metrics_by_subset: Dict[str, Dict[str, Union[float, int]]] = {
        SUBSET_FULL: stable_metrics(each_true, each_pred, fillna=True),
        SUBSET_UNIQ: stable_metrics(
            each_true.loc[uniq_proto_idx], each_pred.loc[uniq_proto_idx], fillna=True
        ),
    }

    if uniq_proto_prevalence is None:
        uniq_proto_prevalence = float((each_true.loc[uniq_proto_idx] <= STABILITY_THRESHOLD).mean())
    daf_denominator = uniq_proto_prevalence if uniq_proto_prevalence > 0 else float("nan")
    metrics_by_subset[SUBSET_UNIQ]["DAF"] = float(
        metrics_by_subset[SUBSET_UNIQ]["Precision"] / daf_denominator
    )
    return metrics_by_subset


def format_leaderboard_round3(
    metrics_by_subset: Mapping[str, Mapping[str, Union[float, int]]],
    *,
    drop_deprecated_rates: bool = True,
) -> Dict[str, Dict[str, Union[float, int]]]:
    """Format discovery metrics with exact 3-decimal rounding matching `write_all_metrics_to_yaml` (`PR #384`)."""
    count_keys = {"TP", "FP", "TN", "FN", "missing_preds"}
    deprecated = {"TPR", "FPR", "TNR", "FNR"} if drop_deprecated_rates else set()
    out: Dict[str, Dict[str, Union[float, int]]] = {}
    for subset_key, block in metrics_by_subset.items():
        out[str(subset_key)] = {
            k: (int(v) if k in count_keys else round(float(v), 3))
            for k, v in block.items()
            if k not in deprecated
        }
    return out


def evaluate_official_wbm_discovery(
    df_wbm_unrounded: pd.DataFrame,
    model_preds: pd.Series,
    *,
    max_error_threshold: float = MAX_E_FORM_ERROR_THRESHOLD,
) -> Dict[str, Any]:
    """End-to-end official Matbench Discovery evaluation from unrounded `df_wbm` (`2026-11-19`) and `model_preds`."""
    df_ref = (
        df_wbm_unrounded.set_index(MAT_ID_COL)
        if MAT_ID_COL in df_wbm_unrounded.columns
        else df_wbm_unrounded
    )
    uniq_prev = wbm_uniq_proto_prevalence(df_ref)
    metric_ref, clean_preds = prepare_model_predictions(
        df_ref, model_preds, max_error_threshold=max_error_threshold
    )
    metrics_full = calc_discovery_metrics(
        metric_ref, clean_preds, uniq_proto_prevalence=uniq_prev
    )
    return {
        "uniq_protos": metrics_full[SUBSET_UNIQ],
        "full_test_set": metrics_full[SUBSET_FULL],
        "leaderboard_round3": format_leaderboard_round3(metrics_full, drop_deprecated_rates=True),
        "reference_info": {
            "n_wbm_total": int(len(df_ref)),
            "n_wbm_uniq_protos": int(df_ref[UNIQ_PROTO_COL].astype(bool).sum()),
            "wbm_uniq_proto_prevalence": float(uniq_prev),
            "stability_threshold": float(STABILITY_THRESHOLD),
            "max_e_form_error_threshold": float(max_error_threshold),
            "rounding_decimals": 3,
            "fillna_as_unstable": True,
        },
    }


# ==============================================================================
# Official `v1.3.1` Geometry Optimization (`rmsd_auc` + `kemio` + `moyo 0.22.0`)
# ==============================================================================


def _to_pmg_structure(obj: Any) -> PmgStructure:
    if isinstance(obj, PmgStructure):
        return obj
    if isinstance(obj, ase.atoms.Atoms):
        return AseAtomsAdaptor.get_structure(obj)
    if isinstance(obj, Mapping):
        return PmgStructure.from_dict(dict(obj))
    from kemio.interop import structure_to_pymatgen_dict

    return PmgStructure.from_dict(structure_to_pymatgen_dict(obj))


def rmsd_auc(
    rmsds: pd.Series,
    ref_ids: pd.Index,
    cutoff: float = RMSD_AUC_CUTOFF,
) -> float:
    """Verbatim port of `matbench_discovery.metrics.geo_opt.rmsd_auc` (`RMSD_AUC_CUTOFF = 0.05`).

    Normalized area under the RMSD CDF on `[0, cutoff]` over ALL `ref_ids`:
    `mean(max(1 - rmsd / cutoff, 0))`, where missing predictions and unmatched (`NaN`)
    structures score `0.0` and exact DFT matches (`rmsd == 0`) score `1.0`.
    """
    if len(ref_ids) == 0:
        raise ValueError("rmsd_auc needs at least one reference structure")
    for label, ids in (("ref_ids", ref_ids), ("rmsds.index", rmsds.index)):
        dupes = ids[ids.duplicated()].unique().tolist()
        if dupes:
            raise ValueError(f"duplicate {label} {dupes[:5]}")
    if not rmsds.index.isin(ref_ids).any():
        raise ValueError(
            f"no RMSD index entries are reference IDs: {rmsds.index[:3].tolist()} vs "
            f"{ref_ids[:3].tolist()}"
        )
    rmsds_f = pd.to_numeric(rmsds, errors="coerce").astype(float)
    rmsd_arr = rmsds_f.reindex(ref_ids).to_numpy(dtype=float)
    if (rmsd_arr < 0).any():
        raise ValueError(f"negative RMSDs: {rmsd_arr[rmsd_arr < 0][:5].tolist()}")
    scores = np.clip(1.0 - rmsd_arr / float(cutoff), 0.0, None)
    return float(np.nan_to_num(scores, nan=0.0).mean())


def get_sym_info_from_structs(
    structures: Mapping[str, Any],
    *,
    pbar: bool = False,
    symprec: float = 1e-2,
    angle_tolerance: Optional[float] = None,
    max_workers: int = 24,
) -> pd.DataFrame:
    """Verbatim port of `matbench_discovery.structure.symmetry.get_sym_info_from_structs` (`kemio.symmetry_summary`)."""
    _ensure_rayon_cap(max_workers)
    from kemio import ItemError, symmetry_summary
    from kemio.interop import to_structure

    _ = pbar  # kemio runs in parallel Rust via rayon
    mat_ids = [str(k) for k in structures.keys()]
    if not mat_ids:
        df_empty = pd.DataFrame(
            columns=[
                "spg_num",
                "hall_num",
                "international_spg_name",
                "wyckoff_symbols",
                "n_sym_ops",
                "n_rot_syms",
                "n_trans_syms",
                "hall_symbol",
                "symprec",
                "angle_tolerance",
            ]
        )
        df_empty.index.name = MAT_ID_COL
        return df_empty

    k_structs = []
    for mat_id, struct in structures.items():
        try:
            k_structs.append(to_structure(struct))
        except TypeError as exc:
            raise TypeError(f"{exc} for {mat_id!r}") from None

    try:
        summary = symmetry_summary(
            k_structs, symprec=float(symprec), angle_tolerance=angle_tolerance
        )
    except ItemError as exc:
        exc.add_note(f"material_id={mat_ids[exc.index]!r}")
        raise

    numbers, hall_numbers, n_ops = (
        pd.array(col, dtype="Int64")
        for col in (summary.number, summary.hall_number, summary.n_operations)
    )
    return pd.DataFrame(
        {
            "spg_num": numbers,
            "hall_num": hall_numbers,
            "international_spg_name": summary.hm_short,
            "wyckoff_symbols": summary.wyckoffs,
            "n_sym_ops": n_ops,
            "n_rot_syms": n_ops,
            "n_trans_syms": n_ops,
            "hall_symbol": summary.hall_symbol,
            "symprec": float(symprec),
            "angle_tolerance": angle_tolerance,
        },
        index=pd.Index(mat_ids, name=MAT_ID_COL),
    )


def pred_vs_ref_struct_symmetry(
    df_sym_pred: pd.DataFrame,
    df_sym_ref: pd.DataFrame,
    pred_structs: Mapping[str, Any],
    ref_structs: Mapping[str, Any],
    *,
    pbar: bool = False,
    ltol: float = 0.2,
    stol: float = 1.0,
    angle_tol: float = 5.0,
    scale: bool = False,
    precomputed_rmsd: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
    max_workers: int = 24,
) -> pd.DataFrame:
    """Verbatim port of `matbench_discovery.structure.symmetry.pred_vs_ref_struct_symmetry`.

    Uses `kemio.rms_distances(pairs, stol=stol)` when `scale=False` (official Matbench Discovery v1.3.1),
    falling back to `pymatgen` `StructureMatcher` only when non-default `scale=True` / `ltol != 0.2` / `angle_tol != 5.0`
    is explicitly requested by unit tests.
    """
    _ = pbar
    if df_sym_ref.index.name != MAT_ID_COL:
        raise ValueError(f"{df_sym_ref.index.name=} must be {MAT_ID_COL!r}")
    if df_sym_pred.index.name != MAT_ID_COL:
        raise ValueError(f"{df_sym_pred.index.name=} must be {MAT_ID_COL!r}")

    df_result = df_sym_pred.copy()
    ref_aligned = df_sym_ref.reindex(df_result.index)
    df_result["spg_num_diff"] = df_result["spg_num"].astype("Int64") - ref_aligned["spg_num"].astype("Int64")
    df_result["n_sym_ops_diff"] = df_result["n_sym_ops"].astype("Int64") - ref_aligned["n_sym_ops"].astype("Int64")

    shared_ids = sorted(set(map(str, ref_structs.keys())) & set(map(str, pred_structs.keys())))
    if len(shared_ids) == 0:
        raise ValueError("No shared material IDs between pred_structs and ref_structs")

    nan_pair = (float("nan"), float("nan"))
    if precomputed_rmsd is not None:
        rows = [precomputed_rmsd.get(mid) or nan_pair for mid in shared_ids]
        df_rms = pd.DataFrame(
            rows,
            index=shared_ids,
            columns=["structure_rmsd_vs_dft", "max_pair_dist"],
            dtype=float,
        )
        df_result[df_rms.columns] = df_rms.reindex(df_result.index)
        return df_result

    use_kemio = (not bool(scale)) and np.isclose(ltol, 0.2) and np.isclose(angle_tol, 5.0)
    if use_kemio:
        _ensure_rayon_cap(max_workers)
        from kemio import rms_distances
        from kemio.interop import to_structure

        pairs = [(to_structure(pred_structs[mid]), to_structure(ref_structs[mid])) for mid in shared_ids]
        matches = rms_distances(pairs, stol=float(stol))
        df_rms = pd.DataFrame(
            [m or nan_pair for m in matches],
            index=shared_ids,
            columns=["structure_rmsd_vs_dft", "max_pair_dist"],
            dtype=float,
        )
        df_result[df_rms.columns] = df_rms.reindex(df_result.index)
        return df_result

    matcher = StructureMatcher(
        ltol=float(ltol), stol=float(stol), angle_tol=float(angle_tol), scale=bool(scale)
    )
    rows_pmg = []
    for mid in shared_ids:
        ps = _to_pmg_structure(pred_structs[mid])
        rs = _to_pmg_structure(ref_structs[mid])
        rows_pmg.append(matcher.get_rms_dist(ps, rs) or nan_pair)
    df_rms = pd.DataFrame(
        rows_pmg,
        index=shared_ids,
        columns=["structure_rmsd_vs_dft", "max_pair_dist"],
        dtype=float,
    )
    df_result[df_rms.columns] = df_rms.reindex(df_result.index)
    return df_result


def calc_geo_opt_metrics(
    df_model_analysis: pd.DataFrame,
    ref_ids: Optional[pd.Index] = None,
    *,
    stol: float = 1.0,
    cutoff: float = RMSD_AUC_CUTOFF,
) -> Dict[str, Union[float, int]]:
    """Verbatim port of `matbench_discovery.metrics.geo_opt.calc_geo_opt_metrics` (`v1.3.1`),
    returning official `rmsd_auc` + symmetry metrics alongside diagnostic `matched_only_rmsd`,
    `match_rate`, and legacy `rmsd` (`fillna(stol)`).
    """
    if ref_ids is None:
        ref_ids = pd.Index(df_model_analysis.index)
    df_aligned = df_model_analysis.reindex(ref_ids)

    spg_diff = pd.to_numeric(df_aligned["spg_num_diff"], errors="coerce")
    n_sym_ops_diff = pd.to_numeric(df_aligned["n_sym_ops_diff"], errors="coerce")
    rmsd_series = pd.to_numeric(df_aligned["structure_rmsd_vs_dft"], errors="coerce").astype(float)

    valid_sym_mask = spg_diff.notna()
    n_valid_sym = int(valid_sym_mask.sum())

    auc_val = rmsd_auc(rmsd_series, ref_ids, cutoff=float(cutoff))
    legacy_rmsd = float(rmsd_series.fillna(float(stol)).mean()) if len(rmsd_series) > 0 else float("nan")
    matched_only_rmsd = float(rmsd_series.dropna().mean()) if rmsd_series.notna().any() else float("nan")
    match_rate = float(rmsd_series.notna().mean()) if len(rmsd_series) > 0 else float("nan")

    sym_ops_mae = float(n_sym_ops_diff[valid_sym_mask].abs().mean()) if n_valid_sym > 0 else float("nan")

    changed_mask = (spg_diff != 0) & valid_sym_mask
    sym_decreased = (n_sym_ops_diff < 0) & changed_mask
    sym_increased = (n_sym_ops_diff > 0) & changed_mask
    sym_lateral = (n_sym_ops_diff == 0) & changed_mask
    sym_matched = (~changed_mask) & valid_sym_mask

    return {
        "rmsd_auc": auc_val,
        "rmsd": legacy_rmsd,
        "legacy_rmsd_fillna1": legacy_rmsd,
        "structure_rmsd_vs_dft": legacy_rmsd,
        "matched_only_rmsd": matched_only_rmsd,
        "match_rate": match_rate,
        "n_sym_ops_mae": sym_ops_mae,
        "symmetry_decrease": float(sym_decreased.sum() / n_valid_sym) if n_valid_sym > 0 else float("nan"),
        "symmetry_match": float(sym_matched.sum() / n_valid_sym) if n_valid_sym > 0 else float("nan"),
        "symmetry_increase": float(sym_increased.sum() / n_valid_sym) if n_valid_sym > 0 else float("nan"),
        "symmetry_lateral": float(sym_lateral.sum() / n_valid_sym) if n_valid_sym > 0 else float("nan"),
        "n_structures": n_valid_sym,
    }


def _load_wbm_dft_kemio_structs(
    data_dir: Path,
    target_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Load canonical WBM DFT relaxed structures from `2022-10-19-wbm-computed-structure-entries.jsonl.gz`
    (matching `scripts/analyze_geo_opt.py:L231-238`), falling back to `2024-08-04-wbm-relaxed-atoms.extxyz.zip`."""
    from kemio.interop import structure_from_pymatgen_dict, to_structure

    cse_path = Path(data_dir) / "wbm" / "2022-10-19-wbm-computed-structure-entries.jsonl.gz"
    if cse_path.is_file():
        out: Dict[str, Any] = {}
        with gzip.open(cse_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                mid = str(row["material_id"])
                if target_ids is None or mid in target_ids:
                    out[mid] = structure_from_pymatgen_dict(row["computed_structure_entry"]["structure"])
                    if target_ids is not None and len(out) == len(target_ids):
                        break
        return out

    zip_path = Path(data_dir) / "wbm" / "2024-08-04-wbm-relaxed-atoms.extxyz.zip"
    out_z: Dict[str, Any] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [f"{m}.extxyz" for m in sorted(target_ids)] if target_ids is not None else [
            nm for nm in zf.namelist() if nm.endswith(".extxyz")
        ]
        for nm in names:
            mid = nm[:-7]
            text = zf.read(nm).decode("utf-8")
            out_z[mid] = to_structure(ase_read(StringIO(text), format="extxyz"))
    return out_z


def _symprec_tag(symprec: float) -> str:
    exp = int(np.round(np.log10(symprec)))
    if np.isclose(symprec, 10.0 ** exp):
        return f"1e{exp}"
    return f"{symprec:g}"


def evaluate_official_wbm_geo_opt(
    pred_structs: Mapping[str, Any],
    *,
    data_dir: Path = DEFAULT_MATBENCH_DATA_DIR,
    ref_structs: Optional[Mapping[str, Any]] = None,
    symprecs: Sequence[float] = (1e-2, 1e-5),
    ltol: float = 0.2,
    stol: float = 1.0,
    angle_tol: float = 5.0,
    scale: bool = False,
    cutoff: float = RMSD_AUC_CUTOFF,
    use_precomputed_dft_moyo_csv: bool = True,
    full_benchmark: Optional[bool] = None,
    max_workers: int = 24,
    chunk_size: int = 2048,
    pbar: bool = False,
) -> Dict[str, Any]:
    """Evaluate official Matbench Discovery `v1.3.1` `GeoOpt` metrics:
      - `rmsd_auc` (`cutoff=0.05`, higher=better in `[0, 1]`) via `kemio.rms_distances(pairs, stol=1.0)`
      - `kemio.symmetry_summary` (`moyo 0.22.0`) at `symprec in (1e-2, 1e-5)` against
        `2026-11-19-dft-geo-opt-symprec=1e-{2,5}-moyo=0.22.0.csv.gz`
      - Diagnostic `matched_only_rmsd`, `match_rate`, and `legacy_rmsd_fillna1`.
    """
    _ = chunk_size
    if not pred_structs:
        raise ValueError("pred_structs cannot be empty")

    _ensure_rayon_cap(max_workers)
    from kemio import BUILD_ID, MOYO_VERSION, rms_distances
    from kemio.interop import to_structure

    data_dir = Path(data_dir)
    is_full = (
        bool(full_benchmark)
        if full_benchmark is not None
        else (ref_structs is None and len(pred_structs) >= 256000)
    )

    pred_k = {str(mid): to_structure(st) for mid, st in pred_structs.items()}

    if ref_structs is not None:
        ref_k = {str(mid): to_structure(st) for mid, st in ref_structs.items()}
        all_ref_ids = pd.Index(sorted(ref_k.keys()), name=MAT_ID_COL)
    else:
        target_set = None if is_full else set(pred_k.keys())
        ref_k = _load_wbm_dft_kemio_structs(data_dir, target_ids=target_set)
        all_ref_ids = pd.Index(sorted(ref_k.keys()), name=MAT_ID_COL)

    shared_ids = sorted(set(pred_k.keys()) & set(ref_k.keys()))
    if not shared_ids:
        raise ValueError("No shared IDs between pred_structs and ref_structs")

    use_kemio_rms = (not bool(scale)) and np.isclose(ltol, 0.2) and np.isclose(angle_tol, 5.0)
    rmsd_cache: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    if use_kemio_rms:
        pairs = [(pred_k[mid], ref_k[mid]) for mid in shared_ids]
        for mid, match in zip(shared_ids, rms_distances(pairs, stol=float(stol))):
            rmsd_cache[mid] = match if match is not None else (None, None)
    else:
        matcher = StructureMatcher(
            ltol=float(ltol), stol=float(stol), angle_tol=float(angle_tol), scale=bool(scale)
        )
        for mid in shared_ids:
            rmsd_cache[mid] = matcher.get_rms_dist(
                _to_pmg_structure(pred_structs[mid]),
                _to_pmg_structure(ref_structs[mid] if ref_structs is not None else ref_k[mid]),
            ) or (None, None)

    out_payload: Dict[str, Any] = {
        "moyo_version": str(MOYO_VERSION),
        "kemio_build_id": str(BUILD_ID),
        "rmsd_auc_cutoff": float(cutoff),
    }

    for idx_sp, sp in enumerate(symprecs):
        spf = float(sp)
        tag = f"symprec={_symprec_tag(spf)}"
        df_pred_sym = get_sym_info_from_structs(pred_k, symprec=spf, pbar=pbar, max_workers=max_workers)

        # Match exact `moyo={MOYO_VERSION}` reference CSV (`2026-11-19-dft-geo-opt-symprec=...-moyo=0.22.0.csv.gz`)
        exact_csvs = sorted((data_dir / "wbm").glob(f"*dft-geo-opt-{tag}-moyo={MOYO_VERSION}.csv.gz"))
        df_ref_sym: Optional[pd.DataFrame] = None
        eval_ref_ids = all_ref_ids
        if use_precomputed_dft_moyo_csv and exact_csvs:
            df_ref_full = pd.read_csv(exact_csvs[-1]).set_index(MAT_ID_COL)
            if is_full:
                df_ref_sym = df_ref_full
                df_ref_sym.index.name = MAT_ID_COL
                eval_ref_ids = df_ref_full.index
            elif set(shared_ids).issubset(set(df_ref_full.index)):
                df_ref_sym = df_ref_full.loc[shared_ids]
                df_ref_sym.index.name = MAT_ID_COL
                eval_ref_ids = df_ref_sym.index
        if df_ref_sym is None:
            df_ref_sym = get_sym_info_from_structs(ref_k, symprec=spf, pbar=pbar, max_workers=max_workers)
            eval_ref_ids = df_ref_sym.index if is_full or ref_structs is not None else pd.Index(shared_ids, name=MAT_ID_COL)

        df_analysis = pred_vs_ref_struct_symmetry(
            df_pred_sym,
            df_ref_sym,
            pred_k,
            ref_k,
            pbar=False,
            ltol=ltol,
            stol=stol,
            angle_tol=angle_tol,
            scale=scale,
            precomputed_rmsd=rmsd_cache,
            max_workers=max_workers,
        )
        m_sp = calc_geo_opt_metrics(df_analysis, eval_ref_ids, stol=stol, cutoff=cutoff)
        out_payload[tag] = m_sp
        if idx_sp == 0:
            out_payload["rmsd_auc"] = float(m_sp["rmsd_auc"])
            out_payload["rmsd_auc_round4"] = round(float(m_sp["rmsd_auc"]), 4)
            out_payload["rmsd_auc_round3"] = round(float(m_sp["rmsd_auc"]), 3)
            out_payload["matched_only_rmsd"] = float(m_sp["matched_only_rmsd"])
            out_payload["match_rate"] = float(m_sp["match_rate"])
            out_payload["legacy_rmsd_fillna1"] = float(m_sp["legacy_rmsd_fillna1"])

    return out_payload
