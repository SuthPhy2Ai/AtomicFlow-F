#!/usr/bin/env python3
"""Official Matbench Discovery (>= 1.4.0) Scorer for AtomicFlow-F.

Scores AtomicFlow-F predictions strictly using the upstream `matbench-discovery`
official APIs (aligned with PR #418 / #426 / #431 / #435 / #437):
  - Discovery: `matbench_discovery.metrics.discovery.calc_discovery_metrics`
    (updated 2026 MP2020 WBM summary, paired index alignment, 6-decimal e_form).
  - Geo Opt: `matbench_discovery.symmetry.{analyze_symmetry, pred_vs_ref_struct_symmetry}`
    + `matbench_discovery.metrics.geo_opt.calc_geo_opt_metrics` (`moyopy >= 0.22.0`,
    `RMSD_AUC_CUTOFF = 0.05`, `symprec in {1e-2, 1e-5}`).
  - Phonons: `matbench_discovery.metrics.phonons.calc_kappa_metrics` (`phono3py >= 3.30.0`,
    `0.03 A` displacement, `300 K` Wigner-RTA, diffuson floor censoring).
  - CPS: `0.5 * F1 + 0.1 * RMSD_AUC + 0.4 * (1 - kappa_SRME / 2)`.

Usage:
    python scripts/score_official_mbd.py \
      --discovery-csv ./wbm_eval_out/2026-12-17-v53c-wbm-IS2RE-6dec.csv.gz \
      --geo-jsonl ./wbm_eval_out/wbm_geo_opt.jsonl.gz \
      --phonons-json ./phonons_out/2026-12-16-phonons-kappa-103.json.gz \
      --output-dir ./official_scores_out
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from pymatgen.core import Structure


def score_discovery(discovery_csv: Path) -> dict[str, Any]:
    from matbench_discovery.data import DataFiles, df_wbm
    from matbench_discovery.enums import Key, MbdKey
    from matbench_discovery.metrics.discovery import calc_discovery_metrics

    df_pred = pd.read_csv(discovery_csv).set_index(Key.mat_id)
    e_col = next(
        (c for c in ("e_form_per_atom_pred", "e_form_per_atom", MbdKey.e_form_dft) if c in df_pred.columns),
        df_pred.columns[0],
    )
    preds = df_pred[e_col]

    # Unique prototypes + Full test set using latest official reference summary
    _ = DataFiles.wbm_summary
    out: dict[str, Any] = {"pred_column": str(e_col), "n_preds": int(len(preds))}
    for subset_name, mask in (
        ("full_test_set", pd.Series(True, index=df_wbm.index)),
        ("unique_prototypes", df_wbm[Key.uniq_proto].astype(bool)),
    ):
        df_ref = df_wbm.loc[mask]
        m = calc_discovery_metrics(df_ref, preds.reindex(df_ref.index))
        out[subset_name] = {k: (float(v) if hasattr(v, "item") else v) for k, v in m.items()}
    return out


def score_geo_opt(geo_jsonl: Path, output_dir: Path) -> dict[str, Any]:
    from matbench_discovery import symmetry
    from matbench_discovery.enums import DataFiles, Key
    from matbench_discovery.metrics import geo_opt

    t0 = time.perf_counter()
    moyo_ver = importlib.metadata.version("moyopy")
    df_ml = pd.read_json(geo_jsonl, lines=True).set_index("material_id")
    model_structs = {str(mid): Structure.from_dict(st) for mid, st in df_ml["structure"].items()}

    dft_structs: dict[str, Structure] = {}
    with pd.read_json(
        DataFiles.wbm_computed_structure_entries.path, lines=True, orient="records", chunksize=10_000
    ) as reader:
        for chunk in reader:
            cses = chunk.set_index(Key.mat_id)[Key.computed_structure_entry]
            dft_structs |= {str(mid): Structure.from_dict(cse[Key.structure]) for mid, cse in cses.items()}

    dft_ref_files = {
        1e-2: DataFiles.wbm_dft_geo_opt_symprec_1e_2.path,
        1e-5: DataFiles.wbm_dft_geo_opt_symprec_1e_5.path,
    }
    results: dict[str, Any] = {
        "moyo_version": moyo_ver,
        "n_structures": len(model_structs),
    }
    for symprec in (1e-2, 1e-5):
        tag = "symprec=1e-2" if symprec == 1e-2 else "symprec=1e-5"
        df_dft = pd.read_csv(dft_ref_files[symprec], index_col=0)
        df_mod = symmetry.analyze_symmetry(model_structs, symprec=symprec, pbar=False)
        df_cmp = symmetry.pred_vs_ref_struct_symmetry(df_mod, df_dft, model_structs, dft_structs, pbar=False)
        df_cmp.to_csv(output_dir / f"geo-opt-{tag}-moyo={moyo_ver}.csv.gz", compression="gzip")
        m_dict = geo_opt.calc_geo_opt_metrics(df_cmp, df_dft.index)
        results[tag] = {k: (float(v) if hasattr(v, "item") or isinstance(v, (int, float)) else v) for k, v in m_dict.items()}
    results["rmsd_auc"] = results["symprec=1e-2"]["rmsd_auc"]
    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return results


def score_phonons(phonons_json: Path) -> dict[str, Any]:
    from matbench_discovery.metrics import phonons

    df_pred = pd.read_json(phonons_json)
    if "material_id" in df_pred.columns:
        df_pred = df_pred.set_index("material_id")
    summary = phonons.calc_kappa_metrics(df_pred)
    out = {k: (float(v) if hasattr(v, "item") else v) for k, v in summary.items()}
    if "has_imag_ph_modes" in df_pred.columns:
        out["n_imaginary"] = int(df_pred["has_imag_ph_modes"].sum())
    if "broken_symmetry" in df_pred.columns:
        out["n_broken_symmetry"] = int(df_pred["broken_symmetry"].sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score AtomicFlow-F using official matbench-discovery >= 1.4.0 APIs.")
    ap.add_argument("--discovery-csv", type=Path, default=None, help="6-decimal WBM e_form CSV(.gz).")
    ap.add_argument("--geo-jsonl", type=Path, default=None, help="Relaxed WBM structures JSONL(.gz).")
    ap.add_argument("--phonons-json", type=Path, default=None, help="Official PhononDB-103 kappa JSON(.gz).")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory to save official JSON summaries.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "matbench_discovery_version": importlib.metadata.version("matbench-discovery"),
    }

    if args.discovery_csv is not None:
        disc = score_discovery(args.discovery_csv)
        (args.output_dir / "official_discovery.json").write_text(json.dumps(disc, indent=2) + "\n", encoding="utf-8")
        summary["discovery"] = disc
        print("[Official Discovery]", json.dumps(disc, indent=2))

    if args.geo_jsonl is not None:
        geo = score_geo_opt(args.geo_jsonl, args.output_dir)
        (args.output_dir / "official_geo_opt.json").write_text(json.dumps(geo, indent=2) + "\n", encoding="utf-8")
        summary["geo_opt"] = geo
        print("[Official Geo Opt]", json.dumps(geo, indent=2))

    if args.phonons_json is not None:
        ph = score_phonons(args.phonons_json)
        (args.output_dir / "official_phonons.json").write_text(json.dumps(ph, indent=2) + "\n", encoding="utf-8")
        summary["phonons"] = ph
        print("[Official Phonons]", json.dumps(ph, indent=2))

    if "discovery" in summary and "geo_opt" in summary and "phonons" in summary:
        f1_u = summary["discovery"]["unique_prototypes"]["F1"]
        f1_f = summary["discovery"]["full_test_set"]["F1"]
        auc = summary["geo_opt"]["rmsd_auc"]
        ks = summary["phonons"]["srme"]
        summary["cps"] = {
            "unique_prototypes": round(0.5 * f1_u + 0.1 * auc + 0.4 * (1.0 - ks / 2.0), 6),
            "full_test_set": round(0.5 * f1_f + 0.1 * auc + 0.4 * (1.0 - ks / 2.0), 6),
        }
        print("[Official CPS]", json.dumps(summary["cps"], indent=2))

    (args.output_dir / "official_combined_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
