"""Unit tests for `AtomicFlow V5.2` symmetric `±δ` `FC2 + FC3` anharmonic phonon losses & polar species filter."""

from __future__ import annotations

import torch

from prophet_flow.losses.v52_anharmonic_phonon_loss import (
    build_polar_species_index_sets,
    build_symmetric_anharmonic_triplets,
    compute_polar_anharmonic_graph_mask,
    is_polar_anharmonic_species_list,
    symmetric_fc2_fc3_anharmonic_loss,
)
from prophet_flow.models.v51_energy_trunk_asvd import default_v51_arch_metadata


def test_symmetric_antipodal_triplets_exact_inversion_and_voigt_volume_symmetry() -> None:
    torch.manual_seed(52)
    species = torch.tensor([0, 28, 8, 10, 13, 13], dtype=torch.long)  # 3 crystals (2 atoms each)
    batch = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    frac_0 = torch.tensor(
        [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8], [0.05, 0.15, 0.25], [0.55, 0.65, 0.75], [0.2, 0.2, 0.2], [0.7, 0.7, 0.7]],
        dtype=torch.float32,
    )
    cell_0 = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1) * 5.0

    tri = build_symmetric_anharmonic_triplets(
        species, frac_0, cell_0, batch, rattle_amp_range=(0.02, 0.04), voigt_strain_range=(0.003, 0.006), voigt_prob=0.5
    )
    # Antipodal wrap-around sum: (f_+ - f_0) + (f_- - f_0) == 0 (mod 1)
    dp = (tri["frac_plus"] - frac_0 + 0.5) % 1.0 - 0.5
    dm = (tri["frac_minus"] - frac_0 + 0.5) % 1.0 - 0.5
    assert torch.allclose(dp + dm, torch.zeros_like(dp), atol=1e-5)

    # Exact symmetric Voigt determinant: det(C_+) * det(C_-) == det(C_0)^2
    det0 = torch.linalg.det(cell_0.double())
    detp = torch.linalg.det(tri["cell_plus"].double())
    detm = torch.linalg.det(tri["cell_minus"].double())
    assert torch.allclose(detp * detm, det0 * det0, rtol=1e-5)

    # Pure phonon crystals keep cell_0 identical
    for b_i in range(3):
        if not bool(tri["is_voigt_b"][b_i].item()):
            assert torch.allclose(tri["cell_plus"][b_i], cell_0[b_i], atol=1e-6)
            assert torch.allclose(tri["cell_minus"][b_i], cell_0[b_i], atol=1e-6)


def test_fc2_fc3_decoupling_and_exact_gradient_flow() -> None:
    # Construct analytic potential F(u) = -k * u - 0.5 * gamma * u^2 on a 2-atom crystal
    u = torch.tensor([[0.03, -0.02, 0.01], [-0.03, 0.02, -0.01]], dtype=torch.float32)
    du_rms = torch.tensor([float(torch.sqrt((u ** 2).sum(dim=-1).mean()).item())], dtype=torch.float32)
    batch = torch.tensor([0, 0], dtype=torch.long)

    k_true, g_true = 4.0, 25.0
    f0_ref = torch.zeros_like(u)
    fp_ref = -k_true * u - 0.5 * g_true * (u ** 2)
    fm_ref = +k_true * u - 0.5 * g_true * (u ** 2)

    # Student with exact harmonic k_true, wrong anharmonic g_stu = 0.0 (purely harmonic!)
    k_param = torch.tensor(k_true, requires_grad=True)
    g_param = torch.tensor(0.0, requires_grad=True)
    f0_stu = torch.zeros_like(u) * k_param
    fp_stu = -k_param * u - 0.5 * g_param * (u ** 2)
    fm_stu = +k_param * u - 0.5 * g_param * (u ** 2)
    s_z = torch.zeros((1, 3, 3), dtype=torch.float32)

    l_fc2, l_fc3, l_eq0, m = symmetric_fc2_fc3_anharmonic_loss(
        f_pred_0=f0_stu, f_pred_p=fp_stu, f_pred_m=fm_stu,
        f_ref_0=f0_ref, f_ref_p=fp_ref, f_ref_m=fm_ref,
        s_pred_0=s_z, s_pred_p=s_z, s_pred_m=s_z,
        s_ref_0=s_z, s_ref_p=s_z, s_ref_m=s_z,
        du_rms_b=du_rms,
        deps_frob_b=torch.zeros((1,), dtype=torch.float32),
        is_voigt_b=torch.zeros((1,), dtype=torch.bool),
        batch=batch,
        polar_graph_mask=torch.tensor([True]),
    )
    # FC2 must be ~0 (exact harmonic match), while FC3 must be strictly > 0 and drive g_param toward g_true!
    assert float(l_fc2.item()) < 1e-4, f"Expected near-zero FC2 loss, got {l_fc2.item()}"
    assert float(l_fc3.item()) > 0.1, f"Expected positive FC3 loss, got {l_fc3.item()}"
    assert float(l_eq0.item()) < 1e-4
    (l_fc2 + l_fc3 + l_eq0).backward()
    assert torch.isfinite(k_param.grad) and torch.isfinite(g_param.grad)
    assert float(g_param.grad.item()) < 0.0  # Negative grad pushes g_param UP toward g_true=25.0!
    assert m["k_fc2_srme_p"] < 1e-4 and m["k_fc3_srme_p"] > 0.5


def test_polar_species_index_mapping_uses_exact_atomic_numbers() -> None:
    anums = default_v51_arch_metadata()["atomic_numbers"]
    z2i = {z: i for i, z in enumerate(anums)}
    hh, ch, cat = build_polar_species_index_sets(anums)

    # CuH, AgBr, BaO, PbS, NaF -> True; FeNi, AlSi -> False
    assert is_polar_anharmonic_species_list([z2i[29], z2i[1]], hh, ch, cat) is True   # CuH
    assert is_polar_anharmonic_species_list([z2i[47], z2i[35]], hh, ch, cat) is True  # AgBr
    assert is_polar_anharmonic_species_list([z2i[56], z2i[8]], hh, ch, cat) is True   # BaO
    assert is_polar_anharmonic_species_list([z2i[82], z2i[16]], hh, ch, cat) is True  # PbS
    assert is_polar_anharmonic_species_list([z2i[11], z2i[9]], hh, ch, cat) is True   # NaF
    assert is_polar_anharmonic_species_list([z2i[26], z2i[28]], hh, ch, cat) is False # FeNi
    assert is_polar_anharmonic_species_list([z2i[13], z2i[14]], hh, ch, cat) is False # AlSi

    sp = torch.tensor([z2i[29], z2i[1], z2i[26], z2i[28], z2i[56], z2i[8]], dtype=torch.long)
    bt = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    mask = compute_polar_anharmonic_graph_mask(sp, bt, 3, hh, ch, cat)
    assert mask.tolist() == [True, False, True]


def test_voigt_elastic_c_ijkl_and_single_atom_edge_cases() -> None:
    # 2-graph mixed batch: graph 0 = pure fixed-cell phonon (FC2 + FC3), graph 1 = Voigt strained (FC2 + C_ijkl)
    u = torch.tensor(
        [[0.03, -0.02, 0.01], [-0.03, 0.02, -0.01], [0.02, 0.01, -0.01], [-0.02, -0.01, 0.01]],
        dtype=torch.float32,
    )
    bt = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    du_rms = torch.tensor([0.0374166, 0.0244949], dtype=torch.float32)
    deps_frob = torch.tensor([0.0, 0.008], dtype=torch.float32)
    is_voigt = torch.tensor([False, True], dtype=torch.bool)

    f0_p = torch.zeros_like(u, requires_grad=True)
    fp_p = (-3.0 * u - 10.0 * (u ** 2)).detach().clone().requires_grad_(True)
    fm_p = (+3.0 * u - 10.0 * (u ** 2)).detach().clone().requires_grad_(True)
    f0_r = torch.zeros_like(u)
    fp_r = -4.0 * u - 20.0 * (u ** 2)
    fm_r = +4.0 * u - 20.0 * (u ** 2)

    s0_p = torch.zeros((2, 3, 3), dtype=torch.float32, requires_grad=True)
    sp_p = (torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1) * 0.010).requires_grad_(True)
    sm_p = (-torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1) * 0.010).requires_grad_(True)
    s0_r = torch.zeros((2, 3, 3), dtype=torch.float32)
    sp_r = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1) * 0.018
    sm_r = -torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1) * 0.018

    l_fc2, l_fc3, l_eq0, _ = symmetric_fc2_fc3_anharmonic_loss(
        f_pred_0=f0_p, f_pred_p=fp_p, f_pred_m=fm_p,
        f_ref_0=f0_r, f_ref_p=fp_r, f_ref_m=fm_r,
        s_pred_0=s0_p, s_pred_p=sp_p, s_pred_m=sm_p,
        s_ref_0=s0_r, s_ref_p=sp_r, s_ref_m=sm_r,
        du_rms_b=du_rms,
        deps_frob_b=deps_frob,
        is_voigt_b=is_voigt,
        batch=bt,
        polar_graph_mask=torch.tensor([True, False]),
    )
    tot = l_fc2 + l_fc3 + l_eq0
    assert torch.isfinite(tot) and float(l_fc2.item()) > 0.0 and float(l_fc3.item()) > 0.0
    tot.backward()
    assert sp_p.grad is not None and torch.isfinite(sp_p.grad).all()
    assert float(sp_p.grad[1].abs().sum().item()) > 0.0  # Voigt elastic gradient active on graph 1
    assert float(sp_p.grad[0].abs().sum().item()) == 0.0  # Fixed-cell graph 0 excluded from C_ijkl
    assert sm_p.grad is not None and torch.isfinite(sm_p.grad).all() and float(sm_p.grad[1].abs().sum().item()) > 0.0
    assert fp_p.grad is not None and torch.isfinite(fp_p.grad).all()

    # 1-atom primitive-cell (N=1, B=1) zero-division guard
    tri_1 = build_symmetric_anharmonic_triplets(
        species=torch.tensor([13], dtype=torch.long),
        frac_0=torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
        cell_0=torch.eye(3, dtype=torch.float32).unsqueeze(0) * 4.0,
        batch=torch.tensor([0], dtype=torch.long),
        voigt_prob=0.0,
    )
    assert torch.isfinite(tri_1["frac_plus"]).all() and torch.isfinite(tri_1["du_rms_b"]).all()
    z_f = torch.zeros((1, 3), dtype=torch.float32, requires_grad=True)
    z_s = torch.zeros((1, 3, 3), dtype=torch.float32, requires_grad=True)
    l2_1, l3_1, le_1, _ = symmetric_fc2_fc3_anharmonic_loss(
        z_f, z_f, z_f, z_f.detach(), z_f.detach(), z_f.detach(),
        z_s, z_s, z_s, z_s.detach(), z_s.detach(), z_s.detach(),
        tri_1["du_rms_b"], tri_1["deps_frob_b"], tri_1["is_voigt_b"], torch.tensor([0], dtype=torch.long),
    )
    assert torch.isfinite(l2_1) and torch.isfinite(l3_1) and torch.isfinite(le_1)
