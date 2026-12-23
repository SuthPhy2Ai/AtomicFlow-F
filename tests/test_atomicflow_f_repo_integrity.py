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
    abs_path_pat = re.compile(r"(?<![:/])/(?:data|home|Users|mnt|scratch|workspace)/[a-zA-Z0-9_-]+/")
    parsed_map: dict[str, dict] = {}
    for yml in yamls:
        raw = yml.read_text(encoding="utf-8")
        assert not abs_path_pat.search(raw), f"Hardcoded absolute path in {yml.name}"
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict) and "paths" in parsed and "model" in parsed
        parsed_map[yml.name] = parsed

    # Verify Stage L0 -> L1a -> L2 -> L3/L4 checkpoint wiring consistency.
    l0_script = (REPO_ROOT / "scripts" / "calibrate_asvd_trunk.py").read_text(encoding="utf-8")
    assert '"l0_seq_asvd_10l_init.pt"' in l0_script
    assert parsed_map["stage_l1a_pes.yaml"]["paths"]["v52_l1_healed_pes_ckpt"].endswith("l0_seq_asvd_10l_init.pt")
    assert "atomicflow_f_vault/autonomous_champion.pt" not in (
        parsed_map["stage_l3_l4_flow.yaml"]["paths"]["v52_autonomous_bundle"]
    ), "Stage L3/L4 warmstart bundle must not self-reference L4's final output vault"
    assert '"warmstart"' in l0_script and '"base_trunk.pt"' in l0_script
    launcher = (REPO_ROOT / "scripts" / "train_atomicflow_f.sh").read_text(encoding="utf-8")
    for required_flag in (
        "--l1-warmstart-ckpt",
        "l0_seq_asvd_10l_init.pt",
        "--v52-warmstart-bundle",
        "--allow-gate-fail",
    ):
        assert required_flag in launcher, f"Missing {required_flag!r} in scripts/train_atomicflow_f.sh"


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
    import atomicflow
    import prophet_flow
    from atomicflow import (
        AtomicFlowCalculator as AliasCalculator,
        AtomicFlowRelaxer as AliasRelaxer,
        RelaxationResult as AliasRelaxationResult,
        relax_atoms_batch as alias_relax_atoms_batch,
    )
    from prophet_flow import AtomicFlowCalculator, AtomicFlowRelaxer, RelaxationResult, relax_atoms_batch
    from prophet_flow._vendor.prophet.model import has_openequivariance, resolve_use_kernel
    from prophet_flow.models.autonomous_pes_cascade import V50AutonomousCascadeModule
    from prophet_flow.models.v51_energy_trunk_asvd import (
        V51AutonomousEnergyFirstCascade,
        load_autonomous_cascade_any_version,
    )

    assert hasattr(prophet_flow, "__version__")
    assert atomicflow.__version__ == prophet_flow.__version__
    assert AliasCalculator is AtomicFlowCalculator
    assert AliasRelaxer is AtomicFlowRelaxer
    assert AliasRelaxationResult is RelaxationResult
    assert alias_relax_atoms_batch is relax_atoms_batch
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

    for py_file in (
        sorted((REPO_ROOT / "atomicflow").rglob("*.py"))
        + sorted(pkg_root.rglob("*.py"))
        + sorted((REPO_ROOT / "scripts").rglob("*.py"))
    ):
        in_pkg = py_file.is_relative_to(pkg_root) or py_file.is_relative_to(REPO_ROOT / "atomicflow")
        rel = py_file.relative_to(pkg_root) if py_file.is_relative_to(pkg_root) else py_file.relative_to(REPO_ROOT)
        # Training-only data-prep helpers (prophet_flow/data/ and scripts/) may use optional [train]
        # deps such as matscipy; inference/runtime packages must NEVER import matscipy or torch_geometric,
        # and NO file anywhere in the repo may import external `prophet`.
        forbidden = forbidden_everywhere if (not in_pkg or rel.parts[0] == "data") else forbidden_in_runtime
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

    # Verify no internal workflow/user leaks or dev-slang tokens in tracked files.
    leak_terms = [
        "RULE" + "[user_global]",
        "@" + "supervisor",
        "@" + "critic",
        "@" + "flow-distill",
        "@" + "data-physics",
        "sutian" + "hao",
        "anti" + "gravity",
        "top10" + "_flagship",
        "hard" + "_slowcook",
        "BANNED_" + "REDTEAM_IDS",
        "redteam-" + "zero-leakage",
        "boost" + "_v53",
        "2-line " + "patched copy",
    ]
    leak_pat = re.compile("|".join(re.escape(t) for t in leak_terms))
    text_exts = {".py", ".sh", ".md", ".yaml", ".yml", ".txt", ".toml", ".html", ".json"}
    scan_targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "pyproject.toml",
        *sorted((REPO_ROOT / "atomicflow").rglob("*.py")),
        *sorted((REPO_ROOT / "docs").rglob("*")),
        *sorted((REPO_ROOT / "configs").rglob("*.yaml")),
        *sorted((REPO_ROOT / "results").rglob("*")),
        *sorted((REPO_ROOT / "scripts").rglob("*")),
        *sorted((REPO_ROOT / "tests").rglob("*")),
        *sorted(pkg_root.rglob("*.py")),
    ]
    for path in scan_targets:
        if not path.is_file() or "__pycache__" in path.parts or path.suffix.lower() not in text_exts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        match = leak_pat.search(text)
        assert match is None, f"Internal tag/leak {match.group(0)!r} found in {path.relative_to(REPO_ROOT)}"


def test_readme_documents_fire_submission_and_force_free_baseline() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "n_steps: 5" in readme and "converged: null" in readme
    assert "NOT USED FOR MATBENCH DISCOVERY SUBMISSION" not in readme
    assert "`test_set_informed` covers `discovery`, `geo_opt` and `phonons`" in readme
    assert "Primary submission for Matbench Discovery" in readme
    assert "FrechetCellFilter" in readme and "ASE FIRE" in readme
    assert "matbench-v5.3c-fire-1" in readme and "matbench-v5.3c-1" in readme
    assert "Five-step baseline" in readme
    fire = REPO_ROOT / "results" / "optional_discussion_self_fire"
    summary = json.loads((fire / "official_cps_summary.json").read_text("utf-8"))
    assert summary["n_structures"] == 256963 and summary["teacher_fire_steps"] == 0
    assert summary["is_pure_zero_fire_flow"] is False
    assert f"{summary['CPS_yaml_rounded']:.5f}" in readme
    assert f"{summary['unique_prototypes_F1']:.6f}" in readme
    assert "matbench_discovery_leaderboard.html" not in readme
    assert r"\AA" not in readme, "GitHub MathJax does not support \\AA; use Unicode Å / mÅ"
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

    assert "atomicflow/__init__.py" in names
    assert "atomicflow/calculator.py" in names
    assert "atomicflow/relaxer.py" in names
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

import atomicflow
import prophet_flow
assert atomicflow.__version__ == prophet_flow.__version__
for exp_name in ("AtomicFlowCalculator", "AtomicFlowRelaxer", "RelaxationResult", "relax_atoms_batch", "__version__"):
    assert exp_name in dir(atomicflow), f"Missing {exp_name} in dir(atomicflow)"
for heavy_mod in ("torch", "ase", "pandas", "pymatgen"):
    assert heavy_mod not in sys.modules, f"Bare import atomicflow/prophet_flow eagerly imported {heavy_mod}"

from atomicflow import (
    AtomicFlowCalculator as AliasCalc,
    AtomicFlowRelaxer as AliasRel,
    RelaxationResult as AliasRes,
    relax_atoms_batch as AliasBatch,
)
from atomicflow.calculator import AtomicFlowCalculator as SubAliasCalc
from atomicflow.relaxer import (
    AtomicFlowRelaxer as SubAliasRel,
    RelaxationResult as SubAliasRes,
    relax_atoms_batch as SubAliasBatch,
)
from prophet_flow import AtomicFlowCalculator, AtomicFlowRelaxer, RelaxationResult, relax_atoms_batch
from prophet_flow._vendor.prophet.model import has_openequivariance, resolve_use_kernel
from prophet_flow.eval.zero_teacher_firewall import ZeroTeacherFirewall
from prophet_flow.models.autonomous_pes_cascade import V50AutonomousCascadeModule
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51AutonomousEnergyFirstCascade,
    V51StatePure10LPES,
    load_autonomous_cascade_any_version,
)

site_root = Path(sys.argv[1]).resolve()
assert Path(prophet_flow.__file__).resolve().is_relative_to(site_root), prophet_flow.__file__
assert Path(atomicflow.__file__).resolve().is_relative_to(site_root), atomicflow.__file__
assert AliasCalc is AtomicFlowCalculator and SubAliasCalc is AtomicFlowCalculator
assert AliasRel is AtomicFlowRelaxer and SubAliasRel is AtomicFlowRelaxer
assert AliasRes is RelaxationResult and SubAliasRes is RelaxationResult
assert AliasBatch is relax_atoms_batch and SubAliasBatch is relax_atoms_batch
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


def test_data_prep_scripts_syntax_and_zero_cluster_paths() -> None:
    dp_dir = REPO_ROOT / "scripts" / "data_prep"
    expected = {
        "audit_independent_parent_crystals.py",
        "build_dft_tail_spliced_pool.py",
        "build_multi_element_transmute.py",
        "build_omat24_spliced_pool.py",
        "build_static_dft_base.py",
        "export_training_manifest.py",
        "generate_hard_regime_trajectories.py",
        "verify_wbm_overlap_from_manifest.py",
        "verify_zero_wbm_leakage.py",
    }
    found = {p.name for p in dp_dir.glob("*.py")}
    assert expected.issubset(found), f"Missing data_prep scripts: {expected - found}"

    abs_path_pat = re.compile(r"(?<![:/])/(?:data|home|Users|mnt|scratch|workspace)/[a-zA-Z0-9_-]+/")
    for py_file in sorted((REPO_ROOT / "scripts").rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file))
        m = abs_path_pat.search(src)
        assert m is None, f"Hardcoded cluster path {m.group(0)!r} in {py_file.relative_to(REPO_ROOT)}"

    # Ensure every moved scripts/_stages/ module resolves REPO_ROOT via parents[2], never stale parents[1].
    for st_file in sorted((REPO_ROOT / "scripts" / "_stages").glob("*.py")):
        if st_file.name == "__init__.py":
            continue
        src = st_file.read_text(encoding="utf-8")
        assert "parents[1]" not in src, (
            f"Stale parents[1] path resolution in {st_file.relative_to(REPO_ROOT)}"
        )
        assert "parents[2]" in src, (
            f"Missing parents[2] REPO_ROOT bootstrap in {st_file.relative_to(REPO_ROOT)}"
        )


def test_manifest_and_wbm_overlap_audit_jsons_consistent() -> None:
    mf_sum_p = REPO_ROOT / "results" / "manifest_export_summary.json"
    audit_p = REPO_ROOT / "results" / "wbm_overlap_audit_manifest.json"
    sums_p = REPO_ROOT / "results" / "RELEASE_SHA256SUMS.txt"

    mf_sum = json.loads(mf_sum_p.read_text("utf-8"))
    audit = json.loads(audit_p.read_text("utf-8"))
    sums_txt = sums_p.read_text("utf-8")

    totals = mf_sum["totals"]
    assert totals["total_active_records_8_pools"] == 1_072_352
    assert totals["unique_parent_crystals"] == 725_317
    assert totals["total_active_transmuted_records"] == 65_212
    assert mf_sum["transmuted_breakdown"]["unique_transmute_seed_parents_union"] == 57_233
    assert sum(mf_sum["transmuted_breakdown"]["by_pool"].values()) == 65_212
    assert sum(mf_sum["transmuted_breakdown"]["by_k_transmute"].values()) == 65_212
    assert sum(mf_sum["transmuted_breakdown"]["by_parent_family"].values()) == 65_212

    assert audit["strict_zero_leakage_passed"] is True
    ma = audit["manifest_audit"]
    assert ma["total_active_records"] == 1_072_352
    assert ma["non_mp_real_records"] == 699_767
    assert ma["non_mptrj_mp_real_records"] == 6_928
    assert ma["transmuted_manifest_records"] == 65_212
    assert ma["non_mptrj_plus_synthetic_total_records"] == 771_907
    assert ma["mptrj_real_records"] == 300_445
    assert (
        ma["non_mp_real_records"]
        + ma["non_mptrj_mp_real_records"]
        + ma["transmuted_manifest_records"]
        + ma["mptrj_real_records"]
        == 1_072_352
    )
    assert ma["non_mp_real_wbm_formula_hits_canonical"] == 0
    assert ma["non_mp_real_wbm_formula_hits_pymatgen"] == 0
    assert ma["non_mp_real_wbm_formula_hits_pymatgen_sample"] == []
    assert ma["non_mptrj_mp_wbm_formula_hits_canonical"] == 0
    assert ma["non_mptrj_mp_wbm_formula_hits_pymatgen"] == 0
    assert ma["transmuted_manifest_wbm_formula_hits_canonical"] == 0
    assert ma["transmuted_manifest_wbm_formula_hits_pymatgen"] == 0

    ta = audit["transmuted_structures_archive_audit"]
    assert ta["records_verified"] == 65_212
    assert ta["matches_manifest_count"] is True
    assert ta["formula_recomputation_mismatches"] == 0
    assert ta["gate1_wbm_formula_hits"] == 0
    assert ta["gate2_init_wbm_prototype_hits"] == 0
    assert ta["gate2_relaxed_wbm_prototype_hits"] == 0
    assert ta["zero_wbm_overlap_verified"] is True

    dg2 = audit["disk_mp_gate2_prototype_audit"]
    assert dg2["enabled"] is True
    assert dg2["gate2_prototype_hits_by_pool"].get("full_mpa_static_train", 0) == 0
    assert (
        dg2["gate2_prototype_hits_unique_prototype_true"]
        + dg2["gate2_prototype_hits_unique_prototype_false_only"]
        == dg2["total_gate2_prototype_hits"]
    )

    for fname, meta in mf_sum["exported_artifacts"].items():
        assert f"{meta['sha256']}  {fname}" in sums_txt, f"Missing SHA256 for {fname} in RELEASE_SHA256SUMS.txt"


def test_official_diatomics_and_md_jsons_consistent() -> None:
    diat_p = REPO_ROOT / "results" / "official_diatomics_summary.json"
    md_p = REPO_ROOT / "results" / "official_md_summary.json"
    sums_txt = (REPO_ROOT / "results" / "RELEASE_SHA256SUMS.txt").read_text("utf-8")

    diat = json.loads(diat_p.read_text("utf-8"))
    md = json.loads(md_p.read_text("utf-8"))

    expected_ckpt = "acc46b2b81800ad85eeda98c9a098673f84081d588c2d2208459809dc6a3aa9b"
    expected_trunk = "98aee6948f9f6d8739ac9e9852b89a08170df06d4c25eebeea4414589ca1885c"
    assert diat["checkpoint_sha256"] == expected_ckpt
    assert diat["locked_energy_sha256"] == expected_trunk
    assert diat["n_curves_predicted"] == 87
    cov = diat["metrics"]["pbe_vib_freq_coverage"]
    assert cov["n_valid"] == 81 and cov["n_eligible"] == 81
    assert cov["failed_elements"] == [] and cov["missing_elements"] == []
    assert f"{diat['pred_file_sha256']}  {diat['pred_file']}" in sums_txt

    assert md["checkpoint_sha256"] == expected_ckpt
    assert md["locked_energy_sha256"] == expected_trunk
    assert md["n_systems"] == 8 and md["n_completed_20ps"] == 8
    assert len(md["per_system"]) == 8
    for sys_name, row in md["per_system"].items():
        assert row["rollout_duration_fs"] >= 20000.0, f"{sys_name} did not finish 20 ps"
    assert f"{md['pred_file_sha256']}  {md['pred_file']}" in sums_txt


def test_export_and_verify_manifest_helpers_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip
    import importlib

    dp_dir = REPO_ROOT / "scripts" / "data_prep"
    monkeypatch.syspath_prepend(str(dp_dir))

    # Importing data-prep scripts must NEVER clobber CUDA_VISIBLE_DEVICES.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "sentinel_gpu_7")
    for mod_name in (
        "build_static_dft_base",
        "verify_zero_wbm_leakage",
        "export_training_manifest",
        "verify_wbm_overlap_from_manifest",
    ):
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])
        else:
            importlib.import_module(mod_name)
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "sentinel_gpu_7", f"{mod_name} clobbered CUDA_VISIBLE_DEVICES"

    etm = importlib.import_module("export_training_manifest")
    vwo = importlib.import_module("verify_wbm_overlap_from_manifest")

    assert etm.resolve_parent("r3m_alex<agm004961548>_k3_HgK2S6Tb_r0", {}) == ("Alexandria", "agm_id", "agm004961548")
    assert etm.resolve_parent("omat24<agm001234567_0_1>", {}) == ("Alexandria", "agm_id", "agm001234567")
    assert etm.resolve_parent("row-42_m0_r1", {42: "mp-149"}) == ("MP", "mp_id", "mp-149")
    assert etm.resolve_parent("row-99_m0_r0", {}) == ("MP", "mp15w_unlabeled_row", "mp15w_nompid_99")
    assert etm.resolve_parent("mp-1234", {}) == ("MP", "mp_id", "mp-1234")
    args = etm.parse_args(["--out-dir", str(tmp_path / "out")])
    assert args.out_dir == tmp_path / "out"

    # End-to-end offline export -> deterministic gzip check -> verify pass + overlap/empty-archive failure checks.
    lmdb = pytest.importorskip("lmdb")
    lz4_frame = pytest.importorskip("lz4.frame")
    msgpack = pytest.importorskip("msgpack")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    np = pytest.importorskip("numpy")

    ds_root = tmp_path / "data_store"
    pool_dir = ds_root / "tier2_hard_regime" / "lmdb_train_combined"
    pool_dir.mkdir(parents=True)

    cell = np.diag([4.0, 4.0, 4.0]).astype(np.float32)
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float32)
    cells = np.stack([cell, cell], axis=0)
    fracs = np.stack([frac, frac], axis=0)

    records = [
        ("alex<agm0000001>_m0_r0", "salex_clean", 0, 221, [14, 14], 0),  # Si (non-MP real)
        ("mp-100001_m0_r0", "mp15w_non_mptrj_gate1", 0, 221, [13, 13], 0),  # Al (non-MPtrj MP)
        ("r3m_alex<agm0000001>_k2_CuZn_r0", "multi_transmute_v27", 5, 221, [29, 30], 2),  # CuZn (transmuted)
        ("mp-100002_m0_r0", "mptrj", 0, 221, [26, 26], 0),  # Fe (standard MPtrj)
    ]
    env = lmdb.open(str(pool_dir / "trajectories.lmdb"), subdir=False, map_size=16 * 1024 * 1024)
    meta_rows = []
    with env.begin(write=True) as txn:
        for i, (tid, src, cm, spg, z_list, k_tr) in enumerate(records):
            rec = {
                "traj_id": tid,
                "source_dataset": src,
                "climb_mode": cm,
                "k_transmute": k_tr,
                "num_atoms": len(z_list),
                "atomic_numbers": np.asarray(z_list, dtype=np.int16).tobytes(),
                "cells": cells.tobytes(),
                "frac_coords": fracs.tobytes(),
            }
            txn.put(f"{i:09d}".encode("ascii"), lz4_frame.compress(msgpack.packb(rec, use_bin_type=True)))
            meta_rows.append(
                {
                    "idx": i,
                    "traj_id": tid,
                    "source_dataset": src,
                    "climb_mode": cm,
                    "spg_end": spg,
                    "num_atoms": len(z_list),
                }
            )
        txn.put(b"__len__", str(len(records)).encode("ascii"))
    env.close()
    pq.write_table(pa.Table.from_pylist(meta_rows), pool_dir / "meta_index.parquet")

    out1 = tmp_path / "exp1"
    out2 = tmp_path / "exp2"
    sum1 = etm.export_all(ds_root, None, None, None, out1, strict_v53c_assertions=False)
    sum2 = etm.export_all(ds_root, None, None, None, out2, strict_v53c_assertions=False)
    assert sum1["totals"]["total_active_records_8_pools"] == 4
    assert sum1["totals"]["total_active_transmuted_records"] == 1
    assert sum1["transmuted_breakdown"]["unique_transmute_seed_parents_union"] == 1
    # Deterministic mtime=0 gzip hashes must match across independent runs.
    for fname in sum1["exported_artifacts"]:
        assert sum1["exported_artifacts"][fname]["sha256"] == sum2["exported_artifacts"][fname]["sha256"]

    # Mini WBM summary with an unrelated formula (AuPt) -> clean pass.
    wbm_dir = tmp_path / "wbm"
    wbm_dir.mkdir()
    wbm_sum = wbm_dir / "mini-wbm-summary.csv.gz"
    wbm_m1 = wbm_dir / "mini-moyo-1e2.csv.gz"
    wbm_m5 = wbm_dir / "mini-moyo-1e5.csv.gz"
    with gzip.open(wbm_sum, "wt", encoding="utf-8") as fh:
        fh.write("material_id,formula,unique_prototype,protostructure_spglib,protostructure_spglib_initial_structure\n")
        fh.write("wbm-1-1,AuPt,True,AB_cP2_221_a_b:Au-Pt,AB_cP2_221_a_b:Au-Pt\n")
    for mp_p in (wbm_m1, wbm_m5):
        with gzip.open(mp_p, "wt", encoding="utf-8") as fh:
            fh.write("material_id,spg_num,wyckoff_symbols\n")

    rep_ok = vwo.run_verification(
        manifest_tsv_gz=out1 / "training_structures_manifest.tsv.gz",
        transmuted_jsonl_gz=out1 / "transmuted_structures_65212.jsonl.gz",
        wbm_summary_csv=wbm_sum,
        wbm_moyo_1e2_csv=wbm_m1,
        wbm_moyo_1e5_csv=wbm_m5,
        out_json=tmp_path / "audit_ok.json",
        data_store=ds_root,
        workers=1,
    )
    assert rep_ok["strict_zero_leakage_passed"] is True
    assert rep_ok["manifest_audit"]["non_mp_real_records"] == 1
    assert rep_ok["manifest_audit"]["non_mptrj_mp_real_records"] == 1
    assert rep_ok["manifest_audit"]["transmuted_manifest_records"] == 1
    assert rep_ok["manifest_audit"]["mptrj_real_records"] == 1
    assert rep_ok["transmuted_structures_archive_audit"]["zero_wbm_overlap_verified"] is True

    # Empty transmuted archive MUST fail (no false pass).
    empty_tr = tmp_path / "empty_tr.jsonl.gz"
    with gzip.open(empty_tr, "wt", encoding="utf-8") as fh:
        fh.write("")
    rep_empty = vwo.run_verification(
        manifest_tsv_gz=out1 / "training_structures_manifest.tsv.gz",
        transmuted_jsonl_gz=empty_tr,
        wbm_summary_csv=wbm_sum,
        wbm_moyo_1e2_csv=wbm_m1,
        wbm_moyo_1e5_csv=wbm_m5,
        out_json=tmp_path / "audit_empty.json",
        data_store=None,
        workers=1,
    )
    assert rep_empty["transmuted_structures_archive_audit"]["zero_wbm_overlap_verified"] is False
    assert rep_empty["strict_zero_leakage_passed"] is False

    # Injected WBM overlap (CuZn in WBM) MUST fail and exit non-zero in main().
    wbm_hit = wbm_dir / "mini-wbm-hit.csv.gz"
    with gzip.open(wbm_hit, "wt", encoding="utf-8") as fh:
        fh.write("material_id,formula,unique_prototype,protostructure_spglib,protostructure_spglib_initial_structure\n")
        fh.write("wbm-1-2,CuZn,True,AB_cP2_221_a_b:Cu-Zn,AB_cP2_221_a_b:Cu-Zn\n")
    with pytest.raises(SystemExit) as exc_info:
        vwo.main(
            [
                "--manifest-tsv-gz",
                str(out1 / "training_structures_manifest.tsv.gz"),
                "--transmuted-jsonl-gz",
                str(out1 / "transmuted_structures_65212.jsonl.gz"),
                "--wbm-summary-csv",
                str(wbm_hit),
                "--wbm-moyo-1e2-csv",
                str(wbm_m1),
                "--wbm-moyo-1e5-csv",
                str(wbm_m5),
                "--workers",
                "1",
                "--out-json",
                str(tmp_path / "audit_hit.json"),
            ]
        )
    assert exc_info.value.code == 1
    rep_hit = json.loads((tmp_path / "audit_hit.json").read_text(encoding="utf-8"))
    assert rep_hit["strict_zero_leakage_passed"] is False
    assert rep_hit["transmuted_structures_archive_audit"]["gate1_wbm_formula_hits"] == 1


