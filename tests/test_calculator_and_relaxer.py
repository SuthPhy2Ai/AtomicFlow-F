"""Comprehensive physics, diatomics, MD, phonons, relaxer & firewall tests for AtomicFlow-F."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.utils.parametrize as parametrize
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.calculator import PropertyNotImplementedError
from ase.md.verlet import VelocityVerlet

from prophet_flow import AtomicFlowCalculator, AtomicFlowRelaxer, relax_atoms_batch
from prophet_flow._vendor.prophet.model import has_openequivariance
from prophet_flow.eval import zero_teacher_firewall as ztf
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51EnergyTrunkASVDConfig,
    V51StatePure10LPES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CKPT = REPO_ROOT / "checkpoints" / "autonomous_champion.pt"


def _build_tiny_l1_checkpoint(tmp_path: Path) -> Path:
    """Create a tiny deterministic 10L V51StatePure10LPES checkpoint for fast CPU/GPU unit tests."""
    torch.manual_seed(2026)
    atomic_numbers = [1, 6, 8, 11, 14, 17, 26]
    meta: dict[str, Any] = {
        "model_name": "prophet-06",
        "atomic_numbers": atomic_numbers,
        "hidden_irreps": "16x0e + 4x1o + 4x2e",
        "lmax": 2,
        "cutoffs": [3.0, 7.0],
        "n_layers": 10,
        "radial_basis_size": 8,
        "radial_mlp_size": 8,
        "radial_mlp_layers": 2,
        "radial_polynomial_p": 6.0,
        "mlp_init_scale": 4.0,
        "index_weights": False,
        "layer_norm": True,
        "shift": -2.5,
        "scale": 0.5,
        "avg_n_neighbors": 12.0,
        "atom_energies": [-1.0 * (i + 1) for i in range(len(atomic_numbers))],
    }
    asvd_cfg = V51EnergyTrunkASVDConfig(r_ffn0=4, r_ffn1=4, r_rad_last=4, keep_l9_rad_dense=True)
    pes = V51StatePure10LPES(arch_metadata=meta, use_kernel=False, enable_direct_fs_head=False)
    pes.apply_asvd_parametrization_(asvd_cfg)
    pes.eval()
    digest = pes.compute_core_pes_sha256_digest()
    pes_sd = {
        k: v.detach().cpu()
        for k, v in pes.state_dict().items()
        if ".tp." not in k and not k.endswith(".output_mask")
    }
    ckpt_path = tmp_path / "tiny_l1_healed_10l_pes.pt"
    torch.save(
        {
            "arch_metadata": meta,
            "asvd_config": asvd_cfg.to_dict(),
            "pes_state_dict": pes_sd,
            "enable_direct_fs_head": False,
            "locked_energy_sha256": digest,
        },
        ckpt_path,
    )
    return ckpt_path


@pytest.fixture(scope="module")
def tiny_l1_ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_tiny_l1_checkpoint(tmp_path_factory.mktemp("tiny_l1"))


def _available_devices_and_kernels() -> list[tuple[str, bool]]:
    cases = [("cpu", False)]
    if torch.cuda.is_available():
        cases.append(("cuda:0", False))
        if has_openequivariance():
            cases.append(("cuda:0", True))
    return cases


@pytest.mark.parametrize("device,use_kernel", _available_devices_and_kernels())
def test_calculator_conservative_fd_forces_stress_o3_extensivity(
    tiny_l1_ckpt: Path, device: str, use_kernel: bool
) -> None:
    with AtomicFlowCalculator(
        checkpoint_path=tiny_l1_ckpt, device=device, use_kernel=use_kernel
    ) as calc:
        atoms = bulk("Si", "diamond", a=5.43)
        atoms.rattle(stdev=0.12, seed=7)
        cell = atoms.cell.array.copy()
        cell[0, 1] += 0.15
        cell[1, 2] -= 0.10
        atoms.set_cell(cell, scale_atoms=True)
        atoms.calc = calc

        e0 = atoms.get_potential_energy()
        f0 = atoms.get_forces()
        s0_voigt = atoms.get_stress(voigt=True)
        s0_full = atoms.get_stress(voigt=False)

        assert np.isfinite(e0)
        assert f0.shape == (len(atoms), 3) and np.isfinite(f0).all()
        assert s0_voigt.shape == (6,) and np.isfinite(s0_voigt).all()
        assert s0_full.shape == (3, 3) and np.allclose(s0_full, s0_full.T, atol=1e-7)
        # Newton's 3rd law: zero net force
        assert np.linalg.norm(f0.sum(axis=0)) < 1e-6

        # Central finite-difference force verification (-dE/dr)
        h = 1.0e-3
        pos0 = atoms.get_positions().copy()
        f_fd = np.zeros_like(f0)
        for i in range(len(atoms)):
            for d in range(3):
                ap = atoms.copy()
                ap.positions[i, d] = pos0[i, d] + h
                ap.calc = calc
                ep = ap.get_potential_energy()
                am = atoms.copy()
                am.positions[i, d] = pos0[i, d] - h
                am.calc = calc
                em = am.get_potential_energy()
                f_fd[i, d] = -(ep - em) / (2.0 * h)
        assert np.max(np.abs(f0 - f_fd)) < 2e-3

        # Central finite-strain stress verification (hydrostatic xx + all 3 off-diagonal shears yz/xz/xy)
        vol = abs(float(np.linalg.det(atoms.cell.array)))
        eps_h = 1.0e-3
        shear_cases = [
            (0, np.diag([1.0, 0.0, 0.0]), 1.0),
            (3, np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], float), 2.0),
            (4, np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], float), 2.0),
            (5, np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float), 2.0),
        ]
        for idx_voigt, mat, sym_factor in shear_cases:
            ap = atoms.copy()
            ap.set_cell(atoms.cell.array @ (np.eye(3) + eps_h * mat), scale_atoms=True)
            ap.calc = calc
            ep = ap.get_potential_energy()
            am = atoms.copy()
            am.set_cell(atoms.cell.array @ (np.eye(3) - eps_h * mat), scale_atoms=True)
            am.calc = calc
            em = am.get_potential_energy()
            s_fd = (ep - em) / (2.0 * eps_h * vol * sym_factor)
            assert abs(float(s0_voigt[idx_voigt]) - s_fd) < 2e-3

        # Left-handed cell (det < 0) & improper O(3) parity
        inv = atoms.copy()
        inv.set_cell(-atoms.cell.array, scale_atoms=False)
        inv.set_positions(-atoms.get_positions())
        inv.calc = calc
        assert abs(inv.get_potential_energy() - e0) < 1e-5
        assert np.allclose(inv.get_forces(), -f0, atol=1e-5)
        assert np.allclose(inv.get_stress(voigt=True), s0_voigt, atol=1e-5)

        # 2x2x2 supercell extensivity (energy, forces, and stress)
        sc = atoms.repeat((2, 2, 2))
        sc.calc = calc
        assert abs(sc.get_potential_energy() - 8.0 * e0) < 1e-4
        assert np.allclose(sc.get_forces(), np.tile(f0, (8, 1)), atol=1e-5)
        assert np.allclose(sc.get_stress(voigt=True), s0_voigt, atol=1e-5)

        # N=1 primitive FCC cell with periodic self-images
        fcc_prim = bulk("Fe", "fcc", a=3.6)
        fcc_prim.calc = calc
        assert np.isfinite(fcc_prim.get_potential_energy())
        assert np.allclose(fcc_prim.get_forces(), 0.0, atol=1e-6)
        assert np.isfinite(fcc_prim.get_stress(voigt=True)).all()


@pytest.mark.parametrize("device,use_kernel", _available_devices_and_kernels())
def test_calculator_diatomics_50A_pbc_and_open_boundary_and_zero_edges(
    tiny_l1_ckpt: Path, device: str, use_kernel: bool
) -> None:
    """Covers Matbench Discovery diatomics.py: 50A periodic box across [0.5, 12.0] A + isolated atom."""
    with AtomicFlowCalculator(
        checkpoint_path=tiny_l1_ckpt, device=device, use_kernel=use_kernel
    ) as calc:
        # 50 A periodic cubic box mirroring matbench_discovery/diatomics.py
        for dist in (0.5, 1.5, 3.0, 4.5, 6.99999999, 7.0, 8.0, 12.0):
            dimer = Atoms(
                "Si2",
                positions=[[25.0, 25.0, 25.0], [25.0 + dist, 25.0, 25.0]],
                cell=[50.0, 50.0, 50.0],
                pbc=True,
            )
            dimer.calc = calc
            e = dimer.get_potential_energy()
            f = dimer.get_forces()
            s = dimer.get_stress(voigt=True)
            assert np.isfinite(e), f"Non-finite energy at r={dist}"
            assert np.isfinite(f).all(), f"Non-finite forces at r={dist}"
            assert np.isfinite(s).all(), f"Non-finite stress at r={dist}"
            assert np.allclose(f[0], -f[1], atol=1e-6)
            if dist >= 7.0:
                assert np.allclose(f, 0.0, atol=1e-8)
                assert np.allclose(s, 0.0, atol=1e-8)

        # Isolated N=1 periodic atom (0 edges in both cutoffs)
        solo = Atoms("Si", positions=[[15.0, 15.0, 15.0]], cell=[30.0, 30.0, 30.0], pbc=True)
        solo.calc = calc
        assert np.isfinite(solo.get_potential_energy())
        assert np.allclose(solo.get_forces(), 0.0, atol=1e-8)
        assert np.allclose(solo.get_stress(voigt=True), 0.0, atol=1e-8)

        # Non-periodic open-boundary dimer matches 50 A periodic box and rejects stress cleanly
        mol = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [2.35, 0.0, 0.0]], pbc=False)
        mol.calc = calc
        e_mol = mol.get_potential_energy()
        f_mol = mol.get_forces()

        # Requesting stress on the SAME non-periodic molecule raises PropertyNotImplementedError without wiping E/F cache
        with pytest.raises(PropertyNotImplementedError):
            mol.get_stress()
        assert mol.calc.results["energy"] == e_mol

        pbc_ref = Atoms(
            "Si2",
            positions=[[25.0, 25.0, 25.0], [27.35, 25.0, 25.0]],
            cell=[50.0, 50.0, 50.0],
            pbc=True,
        )
        pbc_ref.calc = calc
        assert abs(e_mol - pbc_ref.get_potential_energy()) < 1e-5
        assert np.allclose(f_mol, pbc_ref.get_forces(), atol=1e-5)

        # Switching to a NEW non-periodic molecule and calling get_stress() first MUST clear stale results!
        mol2 = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]], pbc=False)
        mol2.calc = calc
        with pytest.raises(PropertyNotImplementedError):
            mol2.get_stress()
        assert calc.results == {}
        e_mol2 = mol2.get_potential_energy()
        assert np.isfinite(e_mol2) and abs(e_mol2 - e_mol) > 1e-6

        # NaN positions and NaN cell must be rejected cleanly
        nan_pos = Atoms("Si2", positions=[[0.0, np.nan, 0.0], [2.3, 0.0, 0.0]], cell=[10, 10, 10], pbc=True)
        nan_pos.calc = calc
        with pytest.raises(ValueError, match="non-finite"):
            nan_pos.get_potential_energy()

        nan_cell = Atoms("Si2", positions=[[0, 0, 0], [2.3, 0, 0]], cell=[[np.nan, 0, 0], [0, 10, 0], [0, 0, 10]], pbc=True)
        nan_cell.calc = calc
        with pytest.raises(ValueError, match="non-finite"):
            nan_cell.get_potential_energy()

        # Mixed PBC and unsupported atomic number rejected cleanly
        mixed = Atoms("Si2", positions=[[0, 0, 0], [2.3, 0, 0]], cell=[10, 10, 10], pbc=[True, True, False])
        mixed.calc = calc
        with pytest.raises(ValueError, match="mixed PBC"):
            mixed.get_potential_energy()

        bad_z = Atoms([84], positions=[[5, 5, 5]], cell=[20, 20, 20], pbc=True)
        bad_z.calc = calc
        with pytest.raises(ValueError, match="Unsupported atomic numbers"):
            bad_z.get_potential_energy()


def test_calculator_md_caching_stale_error_clear_and_phonon_batch_parity(tiny_l1_ckpt: Path) -> None:
    """Covers Matbench Discovery md.py repeated steps, error cache clearing, and phonon 0.03 A batching."""
    with AtomicFlowCalculator(checkpoint_path=tiny_l1_ckpt, device="cpu", use_kernel=False) as calc:
        atoms = bulk("Si", "diamond", a=5.43)
        atoms.rattle(stdev=0.05, seed=11)
        atoms.calc = calc

        # MD repeated steps (energy, free_energy, forces, stress voigt=True)
        dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)
        dyn.run(4)
        e_md = atoms.get_potential_energy()
        fe_md = atoms.get_potential_energy(force_consistent=True)
        f_md = atoms.get_forces()
        s_md = atoms.get_stress(voigt=True)
        assert e_md == fe_md
        assert np.isfinite(e_md) and np.isfinite(f_md).all() and np.isfinite(s_md).all()

        # Velocity-only update must hit ASE cache (0 new forward passes)
        calls = {"n": 0}
        orig_fwd = calc._forward_batch_conservative

        def _spy(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            return orig_fwd(*args, **kwargs)

        calc._forward_batch_conservative = _spy  # type: ignore[method-assign]
        atoms.set_velocities(atoms.get_velocities() * 1.01)
        _ = atoms.get_potential_energy()
        assert calls["n"] == 0

        # Error during step k+1 MUST clear self.results so stale step k values cannot leak
        bad = atoms.copy()
        bad.set_cell(np.zeros((3, 3)), scale_atoms=False)
        bad.calc = calc
        with pytest.raises(ValueError, match="degenerate"):
            bad.get_potential_energy()
        assert calc.results == {}

        calc._forward_batch_conservative = orig_fwd  # type: ignore[method-assign]

        # Phonon 0.03 A supercell batched parity inside inference_mode(False) + parametrize.cached()
        sc = bulk("Si", "diamond", a=5.43).repeat((2, 2, 2))
        sc_p = sc.copy()
        sc_p.positions[0, 0] += 0.03
        sc_m = sc.copy()
        sc_m.positions[0, 0] -= 0.03
        seq_f = []
        for s_item in (sc, sc_p, sc_m):
            s_copy = s_item.copy()
            s_copy.calc = calc
            seq_f.append(s_copy.get_forces())
        with torch.inference_mode(False), parametrize.cached():
            batch_f = calc.predict_forces_batch([sc, sc_p, sc_m])
        assert batch_f.shape == (3, len(sc), 3)
        assert np.allclose(batch_f, np.stack(seq_f, axis=0), atol=1e-5)


def test_calculator_security_and_firewall_coexistence_and_reentrancy(tiny_l1_ckpt: Path, tmp_path: Path) -> None:
    # enable_dft_corrector=True and device='mps' must be rejected
    with pytest.raises(ValueError, match="enable_dft_corrector"):
        AtomicFlowCalculator(checkpoint_path=tiny_l1_ckpt, device="cpu", enable_dft_corrector=True)
    with pytest.raises(ValueError, match="mps"):
        AtomicFlowCalculator(checkpoint_path=tiny_l1_ckpt, device="mps")

    # Tampered SHA-256 must fail when require_locked_sha256=True
    tampered = tmp_path / "tampered.pt"
    payload = torch.load(tiny_l1_ckpt, map_location="cpu", weights_only=True)
    payload["locked_energy_sha256"] = "0" * 64
    torch.save(payload, tampered)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        AtomicFlowCalculator(checkpoint_path=tampered, device="cpu", require_locked_sha256=True)

    # AtomicFlowRelaxer must reject standalone L1 PES checkpoint cleanly
    with pytest.raises(ValueError, match="full V5.1\\+ autonomous flow bundle"):
        AtomicFlowRelaxer(tiny_l1_ckpt, device="cpu")

    # ZeroTeacherFirewall coexistence, same-instance re-entrancy & non-poisoning violation slicing
    base_depth = ztf._STRICT_FIREWALL_DEPTH
    fw_same = ztf.ZeroTeacherFirewall(strict=True)
    with fw_same:
        assert ztf._STRICT_FIREWALL_DEPTH == base_depth + 1
        with fw_same:
            assert ztf._STRICT_FIREWALL_DEPTH == base_depth + 2
        assert ztf._STRICT_FIREWALL_DEPTH == base_depth + 1
    assert ztf._STRICT_FIREWALL_DEPTH == base_depth

    with AtomicFlowCalculator(checkpoint_path=tiny_l1_ckpt, device="cpu", use_kernel=False) as calc1:
        assert ztf._STRICT_FIREWALL_DEPTH == base_depth + 1
        # Simulate a caught forbidden-path violation while calc1 is alive
        with pytest.raises(RuntimeError, match="ZERO-TEACHER FIREWALL VIOLATION"):
            open("/nonexistent/prophet-oame-mbd.pt", "rb")
        # A newly created calculator in the same process must NOT be poisoned by prior violation,
        # AND must still record the shared checkpoint in its own opened_checkpoint_paths_during_guard!
        with AtomicFlowCalculator(checkpoint_path=tiny_l1_ckpt, device="cpu", use_kernel=False) as calc2:
            assert ztf._STRICT_FIREWALL_DEPTH == base_depth + 2
            assert calc2.attestation["teacher_loaded"] is False
            assert calc2.attestation["total_inference_loaded_params"] < ztf.V50_EXACT_TEACHER_PARAM_CEILING
            assert str(tiny_l1_ckpt.resolve()) in calc2.attestation["opened_checkpoint_paths_during_guard"]
        assert ztf._STRICT_FIREWALL_DEPTH == base_depth + 1
    assert ztf._STRICT_FIREWALL_DEPTH == base_depth

    # Constructing AtomicFlowCalculator inside torch.inference_mode() must produce normal usable weights,
    # and calling it after close() must fail cleanly.
    with torch.inference_mode():
        calc_inf = AtomicFlowCalculator(checkpoint_path=tiny_l1_ckpt, device="cpu", use_kernel=False)
    try:
        si = bulk("Si", "diamond", a=5.43)
        si.calc = calc_inf
        assert np.isfinite(si.get_potential_energy()) and np.isfinite(si.get_forces()).all()

        # Pre-poisoned outer parametrize.cached() guard must reject conservative autograd clearly
        with parametrize.cached():
            with torch.inference_mode():
                _ = calc_inf.pes_model.layers[0].eq_ffn[0].mlp[0].weight
            with pytest.raises(RuntimeError, match="inference tensors"):
                calc_inf.predict_forces_batch([si])
    finally:
        calc_inf.close()
    with pytest.raises(RuntimeError, match="closed"):
        calc_inf.predict_forces_batch([si])


@pytest.mark.skipif(not REAL_CKPT.is_file(), reason="checkpoints/autonomous_champion.pt not present")
def test_real_checkpoint_relaxer_and_calculator_parity() -> None:
    """End-to-end test on real autonomous_champion.pt: 5-step force-free flow + terminal readout + coexistence."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    si = bulk("Si", "diamond", a=5.55)
    si.rattle(stdev=0.08, seed=2026)
    si.info["material_id"] = "test-si-rattled"

    nacl = bulk("NaCl", "rocksalt", a=5.70)
    nacl.rattle(stdev=0.05, seed=2027)
    nacl.info["material_id"] = "test-nacl-rattled"

    with AtomicFlowRelaxer(REAL_CKPT, device=device) as relaxer:
        assert relaxer.macro_steps == 2
        assert relaxer.micro_steps == 3
        assert relaxer.n_steps == 5
        assert relaxer.total_forward_passes == 6
        meta = relaxer.runtime_metadata()
        assert meta["n_steps"] == 5 and meta["converged"] is None
        assert meta["force_driven_relaxation_steps"] == 0
        assert meta["zero_teacher_attestation"]["total_inference_loaded_params"] == 62_248_732

        # Empty input returns [] and passing a single Atoms raises TypeError
        assert relaxer.relax_atoms_batch([]) == []
        with pytest.raises(TypeError, match="sequence of ASE Atoms"):
            relaxer.relax_atoms_batch(si)  # type: ignore[arg-type]

        # Non-PBC input rejected cleanly
        with pytest.raises(ValueError, match="full 3D PBC"):
            relaxer.relax_atoms(Atoms("Si2", positions=[[0, 0, 0], [2.3, 0, 0]], pbc=False))

        # Run 5-step force-free flow without & with terminal conservative force readout
        res_e_only = relaxer.relax_atoms_batch([si, nacl], compute_conservative_forces=False)
        res_with_f = relaxer.relax_atoms_batch([si, nacl], compute_conservative_forces=True)

        assert len(res_e_only) == 2 and len(res_with_f) == 2
        for r0, r1 in zip(res_e_only, res_with_f, strict=True):
            assert r0.n_steps == 5 and r0.converged is None
            assert r1.n_steps == 5 and r1.converged is None
            assert "converged" not in r0.relaxed_atoms.info
            assert r0.teacher_calls == 0 and r0.teacher_fire_steps == 0
            assert r1.teacher_calls == 0 and r1.teacher_fire_steps == 0
            assert r0.conservative_forces_eV_A is None
            assert r1.conservative_forces_eV_A is not None
            assert r1.conservative_stress_eV_A3 is not None
            # Terminal conservative readout MUST NOT mutate relaxed geometry or canonical energy!
            # (Allow 1e-5 tolerance for non-deterministic CUDA FP32 atomic scatter-add ULP jitter.)
            assert np.allclose(r0.relaxed_atoms.positions, r1.relaxed_atoms.positions, atol=1e-5)
            assert np.allclose(r0.relaxed_atoms.cell.array, r1.relaxed_atoms.cell.array, atol=1e-5)
            assert abs(r0.energy_eV - r1.energy_eV) < 1e-5
            summary = r1.to_summary_dict()
            assert summary["n_steps"] == 5 and summary["converged"] is None
            assert "conservative_fmax_eV_A" in summary

        # Heterogeneous unsorted batch with sort_by_atoms=True restores exact input order & parity
        si4 = si.repeat((2, 1, 1))
        si4.info["material_id"] = "het-si-4"
        nacl2 = nacl.copy()
        nacl2.info["material_id"] = "het-nacl-2"
        si8 = si.repeat((2, 2, 1))
        si8.info["material_id"] = "het-si-8"
        het_unsorted = [si4, nacl2, si8]
        res_unsort = relaxer.relax_atoms_batch(het_unsorted, batch_size=2, max_batch_atoms=6, sort_by_atoms=False)
        res_sorted = relaxer.relax_atoms_batch(het_unsorted, batch_size=2, max_batch_atoms=6, sort_by_atoms=True)
        assert [r.material_id for r in res_sorted] == ["het-si-4", "het-nacl-2", "het-si-8"]
        assert [len(r.relaxed_atoms) for r in res_sorted] == [4, 2, 8]
        for ra, rb in zip(res_unsort, res_sorted, strict=True):
            assert abs(ra.energy_eV - rb.energy_eV) < 1e-4

        # Scoping regimes: outer torch.inference_mode() and parametrize.cached()
        with torch.inference_mode():
            r_inf = relaxer.relax_atoms(si, compute_conservative_forces=True)
            assert np.max(np.abs(r_inf.conservative_forces_eV_A - res_with_f[0].conservative_forces_eV_A)) < 1e-4
        with torch.inference_mode(), parametrize.cached():
            r_inf_cache = relaxer.relax_atoms(si, compute_conservative_forces=False)
            assert r_inf_cache.n_steps == 5
            with pytest.raises(RuntimeError, match="inference"):
                relaxer.relax_atoms(si, compute_conservative_forces=True)
        with parametrize.cached():
            r_c0 = relaxer.relax_atoms(si, compute_conservative_forces=False)
            r_c1 = relaxer.relax_atoms(si, compute_conservative_forces=True)
            assert abs(r_c0.energy_eV - r_c1.energy_eV) < 1e-5
            assert np.max(np.abs(r_c1.conservative_forces_eV_A - res_with_f[0].conservative_forces_eV_A)) < 1e-4

        # OOM bisection test (flow chunk + conservative subbatch)
        orig_relax_chunk = relaxer._relax_chunk
        injected_flow = {"done": False}

        def _oom_once_flow(chunk: Any, compute_conservative_forces: bool) -> Any:
            if not injected_flow["done"] and len(chunk) > 1:
                injected_flow["done"] = True
                raise torch.cuda.OutOfMemoryError("synthetic flow OOM")
            return orig_relax_chunk(chunk, compute_conservative_forces=compute_conservative_forces)

        relaxer._relax_chunk = _oom_once_flow  # type: ignore[method-assign]
        try:
            res_oom = relaxer.relax_atoms_batch([si, nacl], batch_size=2, compute_conservative_forces=True)
            assert injected_flow["done"] is True
            assert [r.material_id for r in res_oom] == ["test-si-rattled", "test-nacl-rattled"]
            for ra, rb in zip(res_with_f, res_oom, strict=True):
                assert abs(ra.energy_eV - rb.energy_eV) < 1e-4
        finally:
            relaxer._relax_chunk = orig_relax_chunk  # type: ignore[method-assign]

        # Coexistence check: AtomicFlowCalculator on the same process matches terminal conservative readout!
        with AtomicFlowCalculator(checkpoint_path=REAL_CKPT, device=device) as calc:
            assert str(REAL_CKPT.resolve()) in calc.attestation["opened_checkpoint_paths_during_guard"]
            check_si = res_with_f[0].relaxed_atoms.copy()
            check_si.calc = calc
            e_calc = check_si.get_potential_energy()
            f_calc = check_si.get_forces()
            assert abs(e_calc - res_with_f[0].energy_eV) < 1e-4
            assert np.max(np.abs(f_calc - res_with_f[0].conservative_forces_eV_A)) < 1e-4

            # Real checkpoint diatomics smoke (50 A box, r=2.3 A, r=4.5 A, and r=8.0 A zero-edge)
            for r_d in (2.3, 4.5, 8.0):
                dimer = Atoms(
                    "Si2",
                    positions=[[25.0, 25.0, 25.0], [25.0 + r_d, 25.0, 25.0]],
                    cell=[50.0, 50.0, 50.0],
                    pbc=True,
                )
                dimer.calc = calc
                assert np.isfinite(dimer.get_potential_energy())
                f_d = dimer.get_forces()
                assert np.isfinite(f_d).all()
                if r_d >= 7.0:
                    assert np.allclose(f_d, 0.0, atol=1e-8)

    # Use-after-close must raise cleanly
    with pytest.raises(RuntimeError, match="closed"):
        relaxer.relax_atoms(si)

    # Top-level convenience wrapper smoke
    out_conv = relax_atoms_batch([si], REAL_CKPT, device=device, compute_conservative_forces=False)
    assert len(out_conv) == 1 and out_conv[0].n_steps == 5 and out_conv[0].converged is None
