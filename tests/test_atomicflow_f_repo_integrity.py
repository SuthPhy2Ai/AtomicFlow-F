"""Offline repository integrity, packaging, security, and CLI tests for AtomicFlow-F."""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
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


def test_prophet_vendor_packaging_and_top_level_exports() -> None:
    import prophet_flow
    from prophet_flow import AtomicFlowCalculator, AtomicFlowRelaxer, RelaxationResult, relax_atoms_batch
    from prophet_flow._vendor.prophet.model import has_openequivariance, resolve_use_kernel
    from prophet_flow.models.v50_autonomous_flagship import V50AutonomousCascadeModule
    from prophet_flow.models.v51_energy_trunk_asvd import (
        V51AutonomousEnergyFirstCascade,
        load_autonomous_cascade_any_version,
    )

    assert hasattr(prophet_flow, "__version__")
    assert isinstance(has_openequivariance(), bool)
    assert resolve_use_kernel(False, device="cpu", warn_on_fallback=False) is False
    assert not any("third_party" in p for p in sys.path)
    assert not (REPO_ROOT / "third_party").exists()

    calc_sig = inspect.signature(AtomicFlowCalculator.__init__)
    assert "checkpoint_path" in calc_sig.parameters
    assert "checkpoint" in calc_sig.parameters
    assert calc_sig.parameters["weights_only"].default is True

    rel_sig = inspect.signature(AtomicFlowRelaxer.__init__)
    assert "checkpoint_path" in rel_sig.parameters
    assert rel_sig.parameters["weights_only"].default is True
    assert inspect.signature(load_autonomous_cascade_any_version).parameters["weights_only"].default is True
    assert inspect.signature(V51AutonomousEnergyFirstCascade.from_autonomous_bundle).parameters["weights_only"].default is True
    assert inspect.signature(V50AutonomousCascadeModule.from_autonomous_bundle).parameters["weights_only"].default is True
    assert callable(relax_atoms_batch)
    assert RelaxationResult is not None


def test_static_import_security_and_hygiene_audit() -> None:
    pkg_root = REPO_ROOT / "prophet_flow"
    forbidden_everywhere = {"prophet"}
    forbidden_in_runtime = {"prophet", "matscipy", "torch_geometric"}

    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root)
        # Training-only data-prep helpers (prophet_flow/data/) may use optional [train] deps
        # such as matscipy; inference/runtime packages must NEVER import matscipy or torch_geometric.
        forbidden = forbidden_everywhere if rel.parts[0] == "data" else forbidden_in_runtime
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, (
                        f"Forbidden top-level import {alias.name!r} in {py_file.relative_to(REPO_ROOT)}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, (
                    f"Forbidden top-level import {node.module!r} in {py_file.relative_to(REPO_ROOT)}"
                )

    # Verify inference loaders do not hardcode weights_only=False.
    strict_loader_files = [
        pkg_root / "calculator.py",
        pkg_root / "relaxer.py",
        pkg_root / "_vendor" / "prophet" / "model.py",
    ]
    for path in strict_loader_files:
        text = path.read_text(encoding="utf-8")
        assert "weights_only=False" not in text, f"Found weights_only=False in {path.relative_to(REPO_ROOT)}"

    # Verify no internal workflow/user leaks in tracked docs, configs, README, and package.
    leak_pat = re.compile(
        r"RULE\[user_global\]|@supervisor|@critic|@flow-distill|@data-physics|sutianhao|antigravity"
    )
    text_exts = {".py", ".sh", ".md", ".yaml", ".yml", ".txt", ".toml", ".html"}
    scan_targets = [
        REPO_ROOT / "README.md",
        *sorted((REPO_ROOT / "docs").rglob("*")),
        *sorted((REPO_ROOT / "configs").rglob("*.yaml")),
        *sorted((REPO_ROOT / "scripts").rglob("*")),
        *sorted(pkg_root.rglob("*.py")),
    ]
    for path in scan_targets:
        if not path.is_file() or "__pycache__" in path.parts or path.suffix.lower() not in text_exts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        match = leak_pat.search(text)
        assert match is None, f"Internal tag/leak {match.group(0)!r} found in {path.relative_to(REPO_ROOT)}"


def test_readme_documents_force_free_submission_and_non_submitted_fire_warning() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "n_steps: 5" in readme and "converged: null" in readme
    assert "NOT USED FOR MATBENCH DISCOVERY SUBMISSION" in readme
    assert "test_set_informed: [discovery, phonons]" in readme
    assert "Optional Self-PES FIRE Refinement" in readme
    assert "matbench_discovery_leaderboard.html" not in readme
    assert not (REPO_ROOT / "docs" / "matbench_discovery_leaderboard.html").exists()


def test_wheel_build_contains_vendored_prophet_and_imports_outside_repo(tmp_path: Path) -> None:
    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
            str(REPO_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pip wheel failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    wheels = list(wheel_dir.glob("atomicflow_f-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
    whl = wheels[0]

    with zipfile.ZipFile(whl, "r") as zf:
        names = set(zf.namelist())

    assert "prophet_flow/__init__.py" in names
    assert "prophet_flow/calculator.py" in names
    assert "prophet_flow/relaxer.py" in names
    assert "prophet_flow/_vendor/prophet/__init__.py" in names
    assert "prophet_flow/_vendor/prophet/model.py" in names
    assert "prophet_flow/_vendor/prophet/layer_norm.py" in names
    assert "prophet_flow/_vendor/prophet/LICENSE" in names
    assert "prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY" in names
    assert any(n.endswith(".dist-info/licenses/LICENSE") for n in names), "Missing PEP 639 LICENSE in .dist-info/licenses/"
    assert any(n.endswith("LICENSE-THIRD-PARTY") and ".dist-info/licenses/" in n for n in names), (
        "Missing PEP 639 vendored LICENSE-THIRD-PARTY in .dist-info/licenses/"
    )
    assert not any(n.startswith("prophet/") for n in names), "Wheel must not ship top-level prophet/"
    assert not any(n.endswith("/_vendor/prophet/graph.py") for n in names)
    assert not any(n.endswith("/_vendor/prophet/calculator.py") for n in names)

    # Extract wheel into a clean directory outside REPO_ROOT and import with blocked optional deps.
    site_dir = tmp_path / "isolated_site"
    site_dir.mkdir()
    with zipfile.ZipFile(whl, "r") as zf:
        zf.extractall(site_dir)

    probe = """
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path

BLOCKED = {"prophet", "matscipy", "torch_geometric"}

class Blocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked forbidden import: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())
sys.path.insert(0, sys.argv[1])

import prophet_flow
from prophet_flow import AtomicFlowCalculator, AtomicFlowRelaxer, relax_atoms_batch
from prophet_flow._vendor.prophet.model import has_openequivariance, resolve_use_kernel
from prophet_flow.eval.zero_teacher_firewall import ZeroTeacherFirewall
from prophet_flow.models.v50_autonomous_flagship import V50AutonomousCascadeModule
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51AutonomousEnergyFirstCascade,
    V51StatePure10LPES,
    load_autonomous_cascade_any_version,
)

site_root = Path(sys.argv[1]).resolve()
assert Path(prophet_flow.__file__).resolve().is_relative_to(site_root), prophet_flow.__file__
assert "prophet" not in sys.modules
assert "pandas" not in sys.modules and "pymatgen" not in sys.modules, (
    "Lazy eval/__init__.py must not eagerly import pandas or pymatgen"
)
assert callable(AtomicFlowCalculator) and callable(AtomicFlowRelaxer) and callable(relax_atoms_batch)
assert ZeroTeacherFirewall is not None and V51StatePure10LPES is not None
assert V51AutonomousEnergyFirstCascade is not None and V50AutonomousCascadeModule is not None
assert callable(load_autonomous_cascade_any_version)
assert isinstance(has_openequivariance(), bool)
assert resolve_use_kernel(False, device="cpu", warn_on_fallback=False) is False
print("ISOLATED_WHEEL_IMPORT_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    res = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(site_dir)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ISOLATED_WHEEL_IMPORT_OK" in res.stdout


def test_released_checkpoint_loads_with_weights_only_true() -> None:
    ckpt = REPO_ROOT / "checkpoints" / "autonomous_champion.pt"
    if not ckpt.is_file():
        pytest.skip("checkpoints/autonomous_champion.pt not present locally")
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict)
    assert payload.get("format_version") == "v5.1_energy_trunk_first_bundle"
    assert int(payload.get("macro_steps", -1)) == 2
    assert int(payload.get("micro_steps", -1)) == 3
    assert payload.get("locked_energy_sha256")
