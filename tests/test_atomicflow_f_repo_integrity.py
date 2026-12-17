"""Offline repository integrity, config schema, firewall & inference CLI tests for AtomicFlow-F."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "third_party" / "prophet", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def test_training_configs_parse_and_have_zero_cluster_paths() -> None:
    cfg_dir = REPO_ROOT / "configs"
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) >= 4
    for yml in yamls:
        raw = yml.read_text(encoding="utf-8")
        assert not re.search(r"/(?:data|home)/[a-zA-Z0-9_-]+/", raw), f"Hardcoded absolute path in {yml.name}"
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict) and "paths" in parsed and "model" in parsed


def test_audited_result_jsons_consistent() -> None:
    cps_p = REPO_ROOT / "results" / "official_cps_summary_pure_flow.json"
    disc_p = REPO_ROOT / "results" / "official_discovery_6dec_pure_flow.json"
    geo_p = REPO_ROOT / "results" / "official_geo_opt_pure_flow.json"
    ph_p = REPO_ROOT / "results" / "official_phonondb103_summary.json"

    cps = json.loads(cps_p.read_text("utf-8"))
    disc = json.loads(disc_p.read_text("utf-8"))
    geo = json.loads(geo_p.read_text("utf-8"))
    ph = json.loads(ph_p.read_text("utf-8"))

    f1_u = disc["official_discovery_6dec"]["unique_prototypes"]["F1"]
    f1_f = disc["official_discovery_6dec"]["full_test_set"]["F1"]
    auc = geo["rmsd_auc"]
    ks = ph["metrics"]["kappa_SRME"]

    recalc_u = 0.5 * f1_u + 0.1 * auc + 0.4 * (1.0 - ks / 2.0)
    recalc_f = 0.5 * f1_f + 0.1 * auc + 0.4 * (1.0 - ks / 2.0)
    assert abs(recalc_u - cps["metrics"]["CPS_unique_prototypes_exact"]) < 1e-5
    assert abs(recalc_f - cps["metrics"]["CPS_full_test_set_exact"]) < 1e-5
    assert ph["n_imaginary"] == 0 and ph["n_failed"] == 0


def test_infer_crystals_cli_parses_cleanly(tmp_path: Path) -> None:
    import infer_crystals

    inp = tmp_path / "dummy.cif"
    inp.write_text("", encoding="utf-8")
    args = infer_crystals.parse_args(
        ["--input", str(inp), "--output-dir", str(tmp_path / "out"), "--batch-size", "16", "--conservative-forces"]
    )
    assert args.batch_size == 16
    assert args.conservative_forces is True


def test_prophet_vendor_bootstrap_and_kernel_resolution() -> None:
    import inspect
    import prophet_flow
    from prophet.model import has_openequivariance, resolve_use_kernel
    from prophet_flow.calculator import AtomicFlowCalculator

    assert hasattr(prophet_flow, "__version__")
    assert isinstance(has_openequivariance(), bool)
    assert resolve_use_kernel(False, device="cpu", warn_on_fallback=False) is False
    sig = inspect.signature(AtomicFlowCalculator.__init__)
    assert "checkpoint_path" in sig.parameters
    assert "checkpoint" in sig.parameters

