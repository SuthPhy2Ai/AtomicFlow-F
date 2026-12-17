"""Unit tests for `AtomicFlow V5.3` localized 5-point `(0, ±δ, ±2δ)` `FC2 + FC3` anharmonic & stress losses."""

from __future__ import annotations

import torch

from prophet_flow.losses.v53_anharmonic_5pt_loss import (
    build_v53_5pt_anharmonic_quintets,
    build_v53_priority_species_index_sets,
    compute_v53_priority_graph_mask,
    is_v53_soft_anharmonic_species_list,
    supercell_tile_factors_for_atom_count,
    symmetric_5pt_fc2_fc3_stress_loss,
    tile_small_crystals_to_supercell_for_5pt,
)
from prophet_flow.models.v51_energy_trunk_asvd import default_v51_arch_metadata


def test_5pt_quintet_exact_inversion_voigt_volume_and_localized_zero_com() -> None:
    torch.manual_seed(53)
    # 4 crystals: 4 atoms each so localized 1-2 atom kicks break cubic symmetry cleanly!
    species = torch.tensor([0, 28, 0, 28, 8, 10, 8, 10, 13, 13, 13, 13, 46, 34, 46, 34], dtype=torch.long)
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.long)
    frac_0 = torch.rand((16, 3), dtype=torch.float32)
    cell_0 = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(4, 1, 1) * 5.5

    q = build_v53_5pt_anharmonic_quintets(
        species, frac_0, cell_0, batch,
        rattle_amp_range=(0.02, 0.04),
        voigt_strain_range=(0.002, 0.006),
        voigt_prob=0.25,
        localized_prob=0.60,
    )
    # Exact antipodal wrap-around symmetry for BOTH ±1δ and ±2δ!
    dp1 = (q["frac_p1"] - frac_0 + 0.5) % 1.0 - 0.5
    dm1 = (q["frac_m1"] - frac_0 + 0.5) % 1.0 - 0.5
    dp2 = (q["frac_p2"] - frac_0 + 0.5) % 1.0 - 0.5
    dm2 = (q["frac_m2"] - frac_0 + 0.5) % 1.0 - 0.5
    assert torch.allclose(dp1 + dm1, torch.zeros_like(dp1), atol=1e-5)
    assert torch.allclose(dp2 + dm2, torch.zeros_like(dp2), atol=1e-5)
    assert torch.allclose(dp2, 2.0 * dp1, atol=1e-5)

    # Exact zero-CoM per crystal
    for b_i in range(4):
        m = batch == b_i
        assert torch.allclose(dp1[m].mean(dim=0), torch.zeros(3), atol=1e-5)

    # Exact symmetric Voigt determinant for BOTH ±ε and ±2ε: det(C_+) * det(C_-) == det(C_0)^2
    det0 = torch.linalg.det(cell_0.double())
    assert torch.allclose(torch.linalg.det(q["cell_p1"].double()) * torch.linalg.det(q["cell_m1"].double()), det0 * det0, rtol=1e-5)
    assert torch.allclose(torch.linalg.det(q["cell_p2"].double()) * torch.linalg.det(q["cell_m2"].double()), det0 * det0, rtol=1e-5)

    # Fixed-cell graphs keep cell_0 bit-identical
    for b_i in range(4):
        if not bool(q["is_voigt_b"][b_i].item()):
            assert torch.allclose(q["cell_p1"][b_i], cell_0[b_i], atol=1e-6)
            assert torch.allclose(q["cell_p2"][b_i], cell_0[b_i], atol=1e-6)


def test_5pt_richardson_fc2_cancels_cubic_and_fc3_drives_anharmonic_gradient() -> None:
    # Analytic potential F(u) = -k * u - 0.5 * g * u^2 - (1/6) * c * u^3
    # Richardson 5-pt stencil (-F(+2d) + 8F(+d) - 8F(-d) + F(-2d)) / (12 d) cancels BOTH g*u^2 AND c*u^3 identically!
    u = torch.tensor([[0.03, -0.02, 0.01], [-0.03, 0.02, -0.01]], dtype=torch.float32)
    du_char = torch.tensor([float(torch.sqrt((u ** 2).sum(dim=-1).mean()).item())], dtype=torch.float32)
    batch = torch.tensor([0, 0], dtype=torch.long)

    k_t, g_t, c_t = 4.0, 28.0, 400.0
    def _f(mult: float, k: torch.Tensor, g: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        um = mult * u
        return -k * um - 0.5 * g * (um ** 2) - (1.0 / 6.0) * c * (um ** 3)

    kt, gt, ct = torch.tensor(k_t), torch.tensor(g_t), torch.tensor(c_t)
    kp = torch.tensor(k_t, requires_grad=True)
    gp = torch.tensor(0.0, requires_grad=True)   # wrong FC3!
    cp = torch.tensor(0.0, requires_grad=True)   # wrong FC4!
    s_z = torch.zeros((1, 3, 3), dtype=torch.float32, requires_grad=True)

    l_fc2, l_fc3, l_eq0, m = symmetric_5pt_fc2_fc3_stress_loss(
        f_pred_0=_f(0.0, kp, gp, cp), f_pred_p1=_f(1.0, kp, gp, cp), f_pred_m1=_f(-1.0, kp, gp, cp),
        f_pred_p2=_f(2.0, kp, gp, cp), f_pred_m2=_f(-2.0, kp, gp, cp),
        f_ref_0=_f(0.0, kt, gt, ct), f_ref_p1=_f(1.0, kt, gt, ct), f_ref_m1=_f(-1.0, kt, gt, ct),
        f_ref_p2=_f(2.0, kt, gt, ct), f_ref_m2=_f(-2.0, kt, gt, ct),
        s_pred_0=s_z, s_pred_p1=s_z, s_pred_m1=s_z, s_pred_p2=s_z, s_pred_m2=s_z,
        s_ref_0=s_z.detach(), s_ref_p1=s_z.detach(), s_ref_m1=s_z.detach(), s_ref_p2=s_z.detach(), s_ref_m2=s_z.detach(),
        du_char_b=du_char,
        deps_frob_b=torch.zeros((1,), dtype=torch.float32),
        is_voigt_b=torch.zeros((1,), dtype=torch.bool),
        batch=batch,
        priority_graph_mask=torch.tensor([True]),
    )
    # 4th-order Richardson FC2 MUST be ~0 even when BOTH g and c are completely wrong!
    assert float(l_fc2.item()) < 1e-4, f"Expected near-zero 4th-order Richardson FC2, got {l_fc2.item()}"
    assert float(l_fc3.item()) > 0.1, f"Expected positive 5-pt FC3 loss, got {l_fc3.item()}"
    (l_fc2 + l_fc3 + l_eq0).backward()
    assert torch.isfinite(kp.grad) and torch.isfinite(gp.grad) and torch.isfinite(cp.grad)
    assert float(gp.grad.item()) < 0.0  # pushes gp UP toward g_t=28.0!
    assert float(cp.grad.item()) < 0.0  # pushes cp UP toward c_t=400.0!
    assert m["k_fc2_srme_5pt"] < 1e-4 and m["k_fc3_srme_5pt"] > 0.5


def test_5pt_voigt_elastic_stress_eq0_and_single_atom_edge_cases() -> None:
    u = torch.tensor(
        [[0.03, -0.02, 0.01], [-0.03, 0.02, -0.01], [0.02, 0.01, -0.01], [-0.02, -0.01, 0.01]],
        dtype=torch.float32,
    )
    bt = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    du_char = torch.tensor([0.0374, 0.0245], dtype=torch.float32)
    deps_frob = torch.tensor([0.0, 0.006], dtype=torch.float32)
    is_voigt = torch.tensor([False, True], dtype=torch.bool)

    f0_p = torch.zeros_like(u, requires_grad=True)
    fp1_p = (-3.0 * u - 10.0 * (u ** 2)).detach().clone().requires_grad_(True)
    fm1_p = (+3.0 * u - 10.0 * (u ** 2)).detach().clone().requires_grad_(True)
    fp2_p = (-6.0 * u - 40.0 * (u ** 2)).detach().clone().requires_grad_(True)
    fm2_p = (+6.0 * u - 40.0 * (u ** 2)).detach().clone().requires_grad_(True)

    f0_r = torch.zeros_like(u)
    fp1_r, fm1_r = -4.0 * u - 20.0 * (u ** 2), +4.0 * u - 20.0 * (u ** 2)
    fp2_r, fm2_r = -8.0 * u - 80.0 * (u ** 2), +8.0 * u - 80.0 * (u ** 2)

    eye2 = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    s0_p = (eye2 * 0.002).clone().requires_grad_(True)
    sp1_p = (eye2 * 0.010).clone().requires_grad_(True)
    sm1_p = (-eye2 * 0.010).clone().requires_grad_(True)
    sp2_p = (eye2 * 0.020).clone().requires_grad_(True)
    sm2_p = (-eye2 * 0.020).clone().requires_grad_(True)

    s0_r = torch.zeros_like(eye2)
    sp1_r, sm1_r = eye2 * 0.018, -eye2 * 0.018
    sp2_r, sm2_r = eye2 * 0.036, -eye2 * 0.036

    l_fc2, l_fc3, l_eq0, _ = symmetric_5pt_fc2_fc3_stress_loss(
        f0_p, fp1_p, fm1_p, fp2_p, fm2_p, f0_r, fp1_r, fm1_r, fp2_r, fm2_r,
        s0_p, sp1_p, sm1_p, sp2_p, sm2_p, s0_r, sp1_r, sm1_r, sp2_r, sm2_r,
        du_char_b=du_char, deps_frob_b=deps_frob, is_voigt_b=is_voigt, batch=bt,
        priority_graph_mask=torch.tensor([True, False]),
    )
    tot = l_fc2 + l_fc3 + l_eq0
    assert torch.isfinite(tot) and float(l_fc2.item()) > 0.0 and float(l_fc3.item()) > 0.0 and float(l_eq0.item()) > 0.0
    tot.backward()
    # Equilibrium stress anchor active on BOTH graphs!
    assert s0_p.grad is not None and torch.isfinite(s0_p.grad).all() and float(s0_p.grad.abs().sum().item()) > 0.0
    # Voigt elastic gradient active ONLY on graph 1 (not fixed-cell graph 0!)
    assert sp1_p.grad is not None and float(sp1_p.grad[1].abs().sum().item()) > 0.0
    assert float(sp1_p.grad[0].abs().sum().item()) == 0.0
    assert sp2_p.grad is not None and float(sp2_p.grad[1].abs().sum().item()) > 0.0

    # 1-atom primitive-cell (N=1, B=1) zero-division guard
    q1 = build_v53_5pt_anharmonic_quintets(
        species=torch.tensor([13], dtype=torch.long),
        frac_0=torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
        cell_0=torch.eye(3, dtype=torch.float32).unsqueeze(0) * 4.0,
        batch=torch.tensor([0], dtype=torch.long),
        voigt_prob=0.0,
        localized_prob=1.0,
    )
    assert torch.isfinite(q1["frac_p2"]).all() and torch.isfinite(q1["du_char_b"]).all()
    zf = torch.zeros((1, 3), dtype=torch.float32, requires_grad=True)
    zs = torch.zeros((1, 3, 3), dtype=torch.float32, requires_grad=True)
    l2, l3, le, _ = symmetric_5pt_fc2_fc3_stress_loss(
        zf, zf, zf, zf, zf, zf.detach(), zf.detach(), zf.detach(), zf.detach(), zf.detach(),
        zs, zs, zs, zs, zs, zs.detach(), zs.detach(), zs.detach(), zs.detach(), zs.detach(),
        q1["du_char_b"], q1["deps_frob_b"], q1["is_voigt_b"], torch.tensor([0], dtype=torch.long),
    )
    assert torch.isfinite(l2) and torch.isfinite(l3) and torch.isfinite(le)


def test_v53_priority_species_mapping_covers_salts_and_iii_v_antimonides() -> None:
    anums = default_v51_arch_metadata()["atomic_numbers"]
    z2i = {z: i for i, z in enumerate(anums)}
    sets = build_v53_priority_species_index_sets(anums)

    assert is_v53_soft_anharmonic_species_list([z2i[29], z2i[1]], *sets) is True    # CuH
    assert is_v53_soft_anharmonic_species_list([z2i[47], z2i[35]], *sets) is True   # AgBr
    assert is_v53_soft_anharmonic_species_list([z2i[31], z2i[51]], *sets) is True   # GaSb
    assert is_v53_soft_anharmonic_species_list([z2i[13], z2i[51]], *sets) is True   # AlSb
    assert is_v53_soft_anharmonic_species_list([z2i[26], z2i[28]], *sets) is False  # FeNi
    assert is_v53_soft_anharmonic_species_list([z2i[14], z2i[14]], *sets) is False  # Si

    sp = torch.tensor([z2i[31], z2i[51], z2i[26], z2i[28], z2i[11], z2i[9]], dtype=torch.long)
    bt = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    mask = compute_v53_priority_graph_mask(sp, bt, 3, *sets)
    assert mask.tolist() == [True, False, True]


def test_rocksalt_2atom_supercell_tiling_unlocks_nonzero_fc3() -> None:
    """Group-theoretic proof test: 2-atom primitive rocksalt has FC3 == 0 under PBC, whereas 2x2x2 supercell unlocks FC3 > 0!"""
    assert supercell_tile_factors_for_atom_count(2) == (2, 2, 2)
    assert supercell_tile_factors_for_atom_count(5) == (2, 2, 1)
    assert supercell_tile_factors_for_atom_count(8) == (1, 1, 1)

    # 2-atom primitive NaCl rocksalt (FCC lattice vectors, a = 5.64 A)
    a = 5.64
    cell_prim = torch.tensor([[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]], dtype=torch.float32).unsqueeze(0)
    frac_prim = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=torch.float32)
    sp_prim = torch.tensor([10, 16], dtype=torch.long)
    bt_prim = torch.tensor([0, 0], dtype=torch.long)

    sp_sc, frac_sc, cell_sc, bt_sc = tile_small_crystals_to_supercell_for_5pt(sp_prim, frac_prim, cell_prim, bt_prim)
    assert sp_sc.shape == (16,) and frac_sc.shape == (16, 3) and cell_sc.shape == (1, 3, 3)
    assert torch.allclose(cell_sc, 2.0 * cell_prim, atol=1e-5)

    # Born-Mayer repulsive pair potential V(r) = A * exp(-r / rho) * (1 - r / rcut)^3 summed over exact {-2..2}^3 periodic images
    shifts_5 = torch.tensor(
        [[sx, sy, sz] for sx in range(-2, 3) for sy in range(-2, 3) for sz in range(-2, 3)],
        dtype=torch.float64,
    )

    def _born_mayer_forces(frac: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        f = torch.remainder(frac.double().detach(), 1.0).clone().requires_grad_(True)
        c = cell.double()
        df = (f.unsqueeze(1) - f.unsqueeze(0)).unsqueeze(2) + shifts_5.view(1, 1, -1, 3)
        dr = torch.matmul(df, c)
        r_sq = (dr * dr).sum(dim=-1)
        valid = (r_sq > 0.01) & (r_sq < 4.5 * 4.5)
        r = torch.sqrt(r_sq[valid])
        e = 0.5 * torch.sum(10000.0 * torch.exp(-r / 0.32) * ((1.0 - r / 4.5) ** 3))
        grad_f = torch.autograd.grad(e, f)[0]
        return (-torch.matmul(grad_f, torch.linalg.inv(c).T)).float()

    # 1. Primitive 2-atom cell: single-atom kick + zero-CoM -> FC3 MUST be identically 0 by inversion symmetry!
    torch.manual_seed(7)
    q_prim = build_v53_5pt_anharmonic_quintets(sp_prim, frac_prim, cell_prim, bt_prim, voigt_prob=0.0, localized_prob=1.0)
    fp0 = _born_mayer_forces(frac_prim, cell_prim[0])
    fpp = _born_mayer_forces(q_prim["frac_p2"], cell_prim[0])
    fpm = _born_mayer_forces(q_prim["frac_m2"], cell_prim[0])
    fc3_prim = torch.linalg.norm(fpp + fpm - 2.0 * fp0)
    assert float(fc3_prim.item()) < 1e-4, f"Expected exact zero FC3 on 2-atom primitive rocksalt, got {fc3_prim.item()}"

    # 2. Tiled 16-atom 2x2x2 supercell: localized kick cleanly breaks inversion -> STRONG nonzero FC3!
    torch.manual_seed(7)
    q_sc = build_v53_5pt_anharmonic_quintets(sp_sc, frac_sc, cell_sc, bt_sc, voigt_prob=0.0, localized_prob=1.0)
    fs0 = _born_mayer_forces(frac_sc, cell_sc[0])
    fsp = _born_mayer_forces(q_sc["frac_p2"], cell_sc[0])
    fsm = _born_mayer_forces(q_sc["frac_m2"], cell_sc[0])
    fc3_sc = torch.linalg.norm(fsp + fsm - 2.0 * fs0)
    assert float(fc3_sc.item()) > 0.01 and float(fc3_sc.item()) > 1000.0 * max(float(fc3_prim.item()), 1e-6), (
        f"Expected strong nonzero FC3 on 2x2x2 rocksalt supercell, got sc={fc3_sc.item()} vs prim={fc3_prim.item()}"
    )
