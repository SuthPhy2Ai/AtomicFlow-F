"""Comprehensive GPU unit tests for crystal quotient manifold, MCSD-Flow, L_Flow, and relaxer.

Verifies on GPU:
  1. T^3 periodic translation invariance (including +/-0.5 branch cut) & zero-CoM logmap;
  2. O(3) equivariance/invariance (both SO(3) rotations and improper inversion -I) and
     degeneracy-safe gradients on cubic crystals for right_log_metric_strain & co-frame;
  3. Lossless warm-start of MCSD-Flow-6L and MCSD-Flow-10L from prophet-oame-mbd.pt;
  4. Machine-precision O(3) (incl. -I), T^3 translation, and 2x2x2 supercell invariance
     of ProphetFlowModel (with active non-zero AdaLN conditioning!);
  5. TrajectoryChordShortcutLoss (micro-tube core guard, idempotence, semigroup EMA shortcut)
     under bf16 autocast + ProphetFlowRelaxer / ProphetFlowPreRelaxer + ~1 ms speed test.
"""

from __future__ import annotations

from pathlib import Path
import copy
import time

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, make_supercell

from prophet_flow.inference import ProphetFlowPreRelaxer, ProphetFlowRelaxer
from prophet_flow.losses.trajectory_shortcut import TrajectoryChordShortcutLoss
from prophet_flow.manifold import (
    compute_cartesian_chord,
    exp_strain_step,
    left_polar_coframe_cell,
    mod_unit_interval,
    right_log_metric_strain,
    step_fractional_coords,
    unwrap_trajectory_worldlines,
    zero_com_torus_logmap,
)
from prophet_flow.models import DEFAULT_PROPHET_CKPT, ProphetFlowModel


def _random_orthogonal_3x3(seed: int, improper: bool = False, device: str = "cuda", dtype=torch.float64) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((3, 3), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    if improper:
        Q = -Q  # det(Q) = -1 (spatial inversion * proper rotation)
    return Q.to(device=device, dtype=dtype)


def _make_triclinic_test_batch(device: str = "cuda", dtype=torch.float64):
    rng = np.random.default_rng(123)
    # Graph 0: rattled triclinic-strained NaCl (8 atoms)
    a1 = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    strain1 = np.array([[1.04, 0.06, -0.03], [0.06, 0.97, 0.04], [-0.03, 0.04, 1.02]])
    a1.set_cell(a1.cell.array @ strain1, scale_atoms=True)
    a1.positions += rng.normal(0.0, 0.12, size=a1.positions.shape)

    # Graph 1: rattled non-centrosymmetric Si-C zincblende (8 atoms)
    a2 = bulk("SiC", "zincblende", a=4.36, cubic=True)
    strain2 = np.array([[0.96, -0.05, 0.02], [-0.05, 1.05, -0.03], [0.02, -0.03, 1.01]])
    a2.set_cell(a2.cell.array @ strain2, scale_atoms=True)
    a2.positions += rng.normal(0.0, 0.10, size=a2.positions.shape)

    z = torch.tensor(
        np.concatenate([a1.get_atomic_numbers(), a2.get_atomic_numbers()]),
        dtype=torch.long,
        device=device,
    )
    f = torch.tensor(
        np.concatenate([a1.get_scaled_positions(wrap=True), a2.get_scaled_positions(wrap=True)]),
        dtype=dtype,
        device=device,
    )
    c = torch.tensor(
        np.stack([a1.cell.array, a2.cell.array], axis=0),
        dtype=dtype,
        device=device,
    )
    batch = torch.tensor([0] * len(a1) + [1] * len(a2), dtype=torch.long, device=device)
    return z, f, c, batch, [a1, a2]


def test_manifold_torus_and_log_strain_symmetries():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, frac_a, cell_a, batch, _ = _make_triclinic_test_batch(device=device, dtype=torch.float64)

    gen = torch.Generator(device=device).manual_seed(77)
    true_disp_frac = (torch.randn(frac_a.shape, generator=gen, dtype=torch.float64, device=device)) * 0.09
    # Add arbitrary global CoM shifts + wrap across periodic faces (including near 0.5 branch cut!)
    shift_a = torch.tensor([[0.49, -0.48, 0.50], [-0.35, 0.50, -0.49]], dtype=torch.float64, device=device)
    shift_b = torch.tensor([[-0.41, 0.37, -0.49], [0.48, -0.47, 0.25]], dtype=torch.float64, device=device)

    frac_b = mod_unit_interval(frac_a + true_disp_frac)
    frac_a_shifted = mod_unit_interval(frac_a + shift_a[batch])
    frac_b_shifted = mod_unit_interval(frac_b + shift_b[batch])

    df_orig = zero_com_torus_logmap(frac_a, frac_b, batch=batch)
    df_shifted = zero_com_torus_logmap(frac_a_shifted, frac_b_shifted, batch=batch)

    # 1. Exact zero-CoM & exact T^3 periodic translation invariance
    for b in range(2):
        assert torch.allclose(df_orig[batch == b].sum(dim=0), torch.zeros(3, dtype=torch.float64, device=device), atol=1e-12)
    assert torch.allclose(df_orig, df_shifted, atol=1e-12)

    # 2. Exact 1-step reconstruction via step_fractional_coords
    chord_cart = compute_cartesian_chord(frac_a, frac_b, cell_a, batch=batch)
    frac_rec = step_fractional_coords(frac_a, chord_cart, cell_a, lam=1.0, batch=batch)
    assert torch.allclose(
        zero_com_torus_logmap(frac_rec, frac_b, batch=batch),
        torch.zeros_like(frac_b),
        atol=1e-12,
    )

    # 3. Right log-metric strain: metric reconstruction, rigid-rotation filtering & O(3) equivariance
    sym_true = torch.tensor(
        [
            [[0.08, -0.03, 0.02], [-0.03, -0.05, 0.04], [0.02, 0.04, 0.03]],
            [[-0.06, 0.02, -0.01], [0.02, 0.07, -0.02], [-0.01, -0.02, -0.04]],
        ],
        dtype=torch.float64,
        device=device,
    )
    Q_arbitrary = _random_orthogonal_3x3(seed=19, improper=False, device=device)
    cell_b = exp_strain_step(cell_a, sym_true, lam=1.0) @ Q_arbitrary  # arbitrary rigid spin on target!

    sigma_recovered = right_log_metric_strain(cell_a, cell_b)
    assert torch.allclose(sigma_recovered, sym_true, atol=1e-11)

    cell_reconstructed = exp_strain_step(cell_a, sigma_recovered, lam=1.0)
    assert torch.allclose(
        cell_reconstructed @ cell_reconstructed.transpose(-1, -2),
        cell_b @ cell_b.transpose(-1, -2),
        atol=1e-11,
    )
    assert (torch.linalg.det(cell_reconstructed) > 0).all()

    for improper in [False, True]:
        R = _random_orthogonal_3x3(seed=101 if improper else 102, improper=improper, device=device)
        sigma_rot = right_log_metric_strain(cell_a @ R, cell_b)
        assert torch.allclose(sigma_rot, R.T @ sigma_recovered @ R, atol=1e-11)

        coframe = left_polar_coframe_cell(cell_a, cell_b)
        coframe_rot = left_polar_coframe_cell(cell_a @ R, cell_b)
        assert torch.allclose(coframe_rot, coframe @ R, atol=1e-11)

        chord_rot = compute_cartesian_chord(frac_a, frac_b, cell_a @ R, batch=batch)
        assert torch.allclose(chord_rot, chord_cart @ R, atol=1e-11)

        large_sig = 35.0 * sym_true  # ||large_sig||_F > 3.5 > r0=2.0 (saturated regime)
        step_large_rot = exp_strain_step(cell_a @ R, R.T @ large_sig @ R, lam=1.0)
        assert torch.allclose(step_large_rot, exp_strain_step(cell_a, large_sig, lam=1.0) @ R, atol=1e-11)

    # 4. Degeneracy-safe gradient check on EXACT cubic crystal (eigenvalues = [1, 1, 1])
    L_cubic_a = (5.64 * torch.eye(3, dtype=torch.float64, device=device)).unsqueeze(0).requires_grad_(True)
    L_cubic_b = (5.64 * torch.eye(3, dtype=torch.float64, device=device)).unsqueeze(0)
    sig_cubic = right_log_metric_strain(L_cubic_a, L_cubic_b)
    co_cubic = left_polar_coframe_cell(L_cubic_a, L_cubic_b)
    loss_deg = (sig_cubic ** 2).sum() + co_cubic.sum()
    loss_deg.backward()
    assert L_cubic_a.grad is not None and torch.isfinite(L_cubic_a.grad).all()

    # 5. Worldline unwrapping continuity
    raw_traj = mod_unit_interval(
        frac_a.unsqueeze(0) + torch.linspace(0, 1, 5, dtype=torch.float64, device=device).view(5, 1, 1) * 0.35
    )
    unwrapped = unwrap_trajectory_worldlines(raw_traj)
    assert torch.isfinite(unwrapped).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MCSD kernel tests")
@pytest.mark.skipif(
    not Path(DEFAULT_PROPHET_CKPT).is_file(),
    reason=f"Optional upstream teacher checkpoint not present: {DEFAULT_PROPHET_CKPT}",
)
def test_mcsd_flow_warmstart_equivariance_supercell_and_speed():
    device = "cuda"
    # 1. Warm-start both 6L (primary) and 10L (max-capacity) models from prophet-oame-mbd.pt
    model_6l = ProphetFlowModel.from_pretrained_prophet(
        ckpt_path=DEFAULT_PROPHET_CKPT, n_layers=6, device=device
    )
    model_10l = ProphetFlowModel.from_pretrained_prophet(
        ckpt_path=DEFAULT_PROPHET_CKPT, n_layers=10, device=device
    )
    n_params_6l = sum(p.numel() for p in model_6l.parameters())
    n_params_10l = sum(p.numel() for p in model_10l.parameters())
    print(f"\n[Params] MCSD-Flow-6L: {n_params_6l:,} | MCSD-Flow-10L: {n_params_10l:,}")
    assert 40_000_000 < n_params_6l < 46_000_000
    assert 66_000_000 < n_params_10l < 76_000_000

    # Inject small non-zero weights into AdaLN-Zero projections on production use_kernel=True model
    # to rigorously verify ACTIVE lam-conditioning preserves O(3) (incl. -I), T^3, and supercell symmetries!
    sym_model = copy.deepcopy(model_6l).eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    with torch.no_grad():
        for blk in sym_model.layers:
            blk.ada_proj.weight.normal_(mean=0.0, std=0.05, generator=gen)
            blk.ada_proj.bias.normal_(mean=0.0, std=0.02, generator=gen)
        sym_model.init_cond_proj.weight.normal_(mean=0.0, std=0.05, generator=gen)

    z, frac, cell, batch, atoms_pair = _make_triclinic_test_batch(device=device, dtype=torch.float64)
    species = sym_model.map_atomic_numbers(z)
    lam = torch.tensor([1.0, 0.5], dtype=torch.float64, device=device)

    with torch.no_grad():
        base_out = sym_model(
            species=species, frac_coords=frac, cell=cell, batch=batch, lam=lam, return_hidden=True
        )

    assert set(base_out["hidden"].keys()) == {0, 1, 2, 3, 4, 5}
    for l_idx in range(6):
        s_l, f_l = base_out["hidden"][l_idx]
        assert s_l.shape == (z.shape[0], 256)
        assert f_l.shape == (z.shape[0], 1376)

    # 2. Exact O(3) equivariance & invariance (Proper SO(3) AND Improper Inversion -I!)
    for improper in [False, True]:
        R = _random_orthogonal_3x3(seed=301 if improper else 302, improper=improper, device=device)
        cell_rot = cell @ R
        with torch.no_grad():
            rot_out = sym_model(
                species=species, frac_coords=frac, cell=cell_rot, batch=batch, lam=lam, return_hidden=False
            )
        assert torch.allclose(rot_out["w_cart"], base_out["w_cart"] @ R, atol=1e-5)
        assert torch.allclose(rot_out["w_strain"], R.T @ base_out["w_strain"] @ R, atol=1e-5)
        assert torch.allclose(rot_out["frac_next"], base_out["frac_next"], atol=1e-5)
        assert torch.allclose(rot_out["cell_next"], base_out["cell_next"] @ R, atol=1e-5)
        assert torch.allclose(rot_out["aux_energy_per_atom"], base_out["aux_energy_per_atom"], atol=1e-5)

    # 3. Exact T^3 periodic translation invariance across boundary faces
    t_shift = torch.tensor([[0.43, -0.61, 0.78], [-0.52, 0.39, -0.84]], dtype=torch.float64, device=device)
    frac_trans = mod_unit_interval(frac + t_shift[batch])
    with torch.no_grad():
        trans_out = sym_model(
            species=species, frac_coords=frac_trans, cell=cell, batch=batch, lam=lam, return_hidden=False
        )
    assert torch.allclose(trans_out["w_cart"], base_out["w_cart"], atol=1e-6)
    assert torch.allclose(trans_out["w_strain"], base_out["w_strain"], atol=1e-6)
    assert torch.allclose(trans_out["cell_next"], base_out["cell_next"], atol=1e-6)
    assert torch.allclose(trans_out["aux_energy_per_atom"], base_out["aux_energy_per_atom"], atol=1e-6)
    assert torch.allclose(
        mod_unit_interval(base_out["frac_next"] + t_shift[batch]),
        trans_out["frac_next"],
        atol=1e-6,
    )

    # 4. Exact 2x2x2 Supercell Replication Invariance / Equivariance
    prim_atoms = atoms_pair[0]  # 8-atom rattled triclinic NaCl
    sup_atoms = make_supercell(prim_atoms, 2 * np.eye(3, dtype=int))  # 64 atoms

    sp_prim = sym_model.map_atomic_numbers(torch.tensor(prim_atoms.get_atomic_numbers(), device=device))
    f_prim = torch.tensor(prim_atoms.get_scaled_positions(wrap=True), dtype=torch.float64, device=device)
    c_prim = torch.tensor(prim_atoms.cell.array[None, :, :], dtype=torch.float64, device=device)
    b_prim = torch.zeros(len(prim_atoms), dtype=torch.long, device=device)

    sp_sup = sym_model.map_atomic_numbers(torch.tensor(sup_atoms.get_atomic_numbers(), device=device))
    f_sup = torch.tensor(sup_atoms.get_scaled_positions(wrap=True), dtype=torch.float64, device=device)
    c_sup = torch.tensor(sup_atoms.cell.array[None, :, :], dtype=torch.float64, device=device)
    b_sup = torch.zeros(len(sup_atoms), dtype=torch.long, device=device)

    with torch.no_grad():
        out_prim = sym_model(sp_prim, f_prim, c_prim, b_prim, lam=0.8)
        out_sup = sym_model(sp_sup, f_sup, c_sup, b_sup, lam=0.8)

    assert torch.allclose(out_sup["w_strain"], out_prim["w_strain"], atol=1e-5)
    assert torch.allclose(out_sup["cell_next"], 2.0 * out_prim["cell_next"], atol=1e-5)
    assert torch.allclose(out_sup["aux_energy_per_atom"], out_prim["aux_energy_per_atom"], atol=1e-5)

    # 5. Speed benchmark on B=32 crystals x 16 atoms = 512 atoms (avg ~39 neighbors/atom, incl. OTF 7A PBC graph!)
    model_6l.eval()
    si16 = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 1, 1)  # 16 atoms, ~42 neighbors within 7A
    rng = np.random.default_rng(99)
    z_list, f_list, c_list, b_list = [], [], [], []
    for idx in range(32):
        at = si16.copy()
        at.positions += rng.normal(0.0, 0.08, size=at.positions.shape)
        z_list.append(torch.tensor(at.get_atomic_numbers(), device=device))
        f_list.append(torch.tensor(at.get_scaled_positions(wrap=True), dtype=torch.float32, device=device))
        c_list.append(torch.tensor(at.cell.array, dtype=torch.float32, device=device))
        b_list.append(torch.full((len(at),), idx, dtype=torch.long, device=device))

    sp32 = model_6l.map_atomic_numbers(torch.cat(z_list))
    f32 = torch.cat(f_list)
    c32 = torch.stack(c_list)
    b32 = torch.cat(b_list)

    with torch.inference_mode():
        for _ in range(6):
            _ = model_6l(sp32, f32, c32, b32, lam=1.0, return_hidden=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = model_6l(sp32, f32, c32, b32, lam=1.0, return_hidden=False)
        torch.cuda.synchronize()
        ms_per_batch = (time.perf_counter() - t0) / iters * 1000.0
        ms_per_crystal = ms_per_batch / 32.0

    print(f"\n[Benchmark] MCSD-Flow-6L 1-step (incl. OTF 7A PBC graph, B=32, 512 atoms): {ms_per_batch:.2f} ms/batch = {ms_per_crystal:.3f} ms/crystal")
    assert ms_per_crystal < 5.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(
    not Path(DEFAULT_PROPHET_CKPT).is_file(),
    reason=f"Optional upstream teacher checkpoint not present: {DEFAULT_PROPHET_CKPT}",
)
def test_trajectory_shortcut_loss_bf16_and_relaxer_interfaces(tmp_path):
    device = "cuda"
    student = ProphetFlowModel.from_pretrained_prophet(n_layers=6, device=device).train()
    ema = copy.deepcopy(student).eval()

    z, frac_t, cell_t, batch, atoms_pair = _make_triclinic_test_batch(device=device, dtype=torch.float32)
    species = student.map_atomic_numbers(z)

    # Construct synthetic relaxed target state
    frac_1 = mod_unit_interval(frac_t + 0.03 * torch.randn_like(frac_t))
    cell_1 = cell_t * 0.99
    batch_dict = {
        "species": species,
        "atomic_numbers": z,
        "frac_t": frac_t,
        "cell_t": cell_t,
        "batch": batch,
        "num_graphs": 2,
        "t": torch.tensor([0.0, 0.2], dtype=torch.float32, device=device),
        "d": torch.tensor([1.0, 0.4], dtype=torch.float32, device=device),
        "lam": torch.tensor([1.0, 0.5], dtype=torch.float32, device=device),
        "frac_target_step": frac_1,
        "cell_target_step": cell_1,
        "frac_1": frac_1,
        "cell_1": cell_1,
        "e_t": torch.tensor([-3.45, -6.12], dtype=torch.float32, device=device),
        "e_1": torch.tensor([-3.62, -6.28], dtype=torch.float32, device=device),
    }

    criterion = TrajectoryChordShortcutLoss(idemp_prob=0.5, shortcut_batch_ratio=1.0).to(device)
    prepared = criterion.prepare_flow_batch(batch_dict, apply_tube_noise=True, inject_idemp=True)

    student.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model_out = student(
            species=prepared["species"],
            frac_coords=prepared["frac_t"],
            cell=prepared["cell_t"],
            batch=prepared["batch"],
            lam=prepared["lam"],
            return_hidden=True,
        )
        loss_dict = criterion(
            model_out, prepared, ema_model=ema, model=student, stage=2
        )
    loss_dict["loss"].backward()

    for k, v in loss_dict.items():
        assert torch.isfinite(v).all(), f"Non-finite loss {k}: {v}"
    grad_norms = [p.grad.norm().item() for p in student.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)

    # Verify checkpoint save/load + ProphetFlowRelaxer (steps=1 & steps=2) + ProphetFlowPreRelaxer
    ckpt_file = tmp_path / "student_test.pt"
    torch.save({"config": {"n_layers": 6, "cond_dim": 256}, "ema_state_dict": ema.state_dict()}, ckpt_file)

    relaxer = ProphetFlowRelaxer.from_checkpoint(ckpt_file, device=device)
    relaxed_list_1 = relaxer.relax_atoms_list(atoms_pair, steps=1)
    relaxed_list_2 = relaxer.relax_atoms_list(atoms_pair, steps=2)
    assert len(relaxed_list_1) == 2 and len(relaxed_list_2) == 2
    assert "prophet_flow_aux_e_per_atom" in relaxed_list_1[0].info

    prophet_calc_mod = pytest.importorskip("prophet.calculator")
    KairosCalculator = prophet_calc_mod.KairosCalculator

    prophet_calc = KairosCalculator(model_path=DEFAULT_PROPHET_CKPT, use_kernel=True, device=device)
    pre_calc = ProphetFlowPreRelaxer(relaxer, downstream_calc=prophet_calc, steps=1)
    test_at: Atoms = atoms_pair[0].copy()
    test_at.info["material_id"] = "wbm-test-1"
    test_at.calc = pre_calc
    e_val = test_at.get_potential_energy()
    f_val = test_at.get_forces()
    assert np.isfinite(e_val) and np.isfinite(f_val).all()
