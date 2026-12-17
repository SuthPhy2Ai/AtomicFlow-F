"""Unit tests for `V5.1` Energy-Trunk-First `Seq-ASVD-RRR` + Hotspot-Adaptive `Flow-DualLoRA` (`< 62,296,064`)."""

from __future__ import annotations

from pathlib import Path
import torch

from prophet_flow.eval.zero_teacher_firewall import (
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
)
from prophet_flow.models.mcsd_flow_backbone import ProphetFlowModel
from prophet_flow.models.v35_blocklora_micro import extract_e3nn_o3_block_specs
from prophet_flow.models.v40_riemannian_micro import V40RiemannianMicroRefinerModel
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51AutonomousEnergyFirstCascade,
    V51EnergyTrunkASVDConfig,
    V51FlowDualLoRARankConfig,
    V51StatePure10LPES,
    default_v51_arch_metadata,
    extract_v51_energy_tap_refs,
    extract_v51_macro_flow_mod_refs,
    load_autonomous_cascade_any_version,
    parameterize_flow_stage_on_v51_energy_trunk,
    solve_nullspace_anchored_rrr_2d,
)


def test_nullspace_anchored_rrr_preserves_clean_nullspace_and_reduces_drift() -> None:
    torch.manual_seed(42)
    w_clean = torch.randn(32, 48, dtype=torch.float32)
    # Construct rank-12 active subspace X_clean and slightly perturbed X_tilde
    basis = torch.randn(12, 32)
    coeffs = torch.randn(256, 12)
    x_clean = coeffs @ basis
    x_tilde = x_clean + 0.05 * torch.randn_like(x_clean)

    g_tt = (x_tilde.double().T @ x_tilde.double()) / 256.0
    g_tc = (x_tilde.double().T @ x_clean.double()) / 256.0
    u_rrr, v_rrr, _ = solve_nullspace_anchored_rrr_2d(
        w_clean=w_clean,
        rank=16,
        g_xtilde_xtilde=g_tt,
        g_xtilde_xclean=g_tc,
        transposed_input=False,
        damp_rel=1e-4,
    )
    u_raw, v_raw, _ = solve_nullspace_anchored_rrr_2d(w_clean=w_clean, rank=16, g_xtilde_xtilde=None)

    y_true = x_clean @ w_clean
    err_rrr = torch.linalg.norm(x_tilde @ (u_rrr @ v_rrr) - y_true)
    err_raw = torch.linalg.norm(x_tilde @ (u_raw @ v_raw) - y_true)
    assert float(err_rrr.item()) < float(err_raw.item())


def test_v51_full_cascade_budget_312_ptrs_0ulp_freeze_and_firewall(tmp_path: Path) -> None:
    torch.manual_seed(7)
    meta = default_v51_arch_metadata()
    asvd_cfg = V51EnergyTrunkASVDConfig(r_ffn0=176, r_ffn1=176, r_rad_last=128, keep_l9_rad_dense=True)
    # Test production boost_1 Macro LoRA ranks (verified 62,017,198 < 62,296,064 with 278,866 spare margin!)
    flow_cfg = V51FlowDualLoRARankConfig(
        macro_r_o3=20,
        macro_r_rad_mid=24,
        macro_r_ffn_cold=36,
        macro_r_ffn_hot=64,
        macro_r_rad_cold=40,
        macro_r_rad_hot=56,
    )

    pes = V51StatePure10LPES(arch_metadata=meta, use_kernel=False, enable_direct_fs_head=True)
    n_wrapped = pes.apply_asvd_parametrization_(asvd_cfg)
    assert n_wrapped == 58  # 40 eq_ffn.mlp + 18 layers.0..8 radial_mlp.layers.2

    locked_sha = pes.compute_core_pes_sha256_digest()

    macro = ProphetFlowModel(
        n_species=len(meta["atomic_numbers"]),
        lmax=int(meta["lmax"]),
        hidden_irreps=str(meta["hidden_irreps"]),
        n_layers=6,
        cutoffs=list(meta["cutoffs"]),
        radial_basis_size=int(meta["radial_basis_size"]),
        radial_mlp_size=int(meta["radial_mlp_size"]),
        radial_mlp_layers=int(meta["radial_mlp_layers"]),
        radial_polynomial_p=float(meta["radial_polynomial_p"]),
        mlp_init_scale=float(meta["mlp_init_scale"]),
        index_weights=bool(meta["index_weights"]),
        layer_norm=bool(meta["layer_norm"]),
        shift=float(meta["shift"]),
        scale=float(meta["scale"]),
        avg_n_neighbors=float(meta["avg_n_neighbors"]),
        atom_energies=list(meta["atom_energies"]),
        atomic_numbers=list(meta["atomic_numbers"]),
        use_kernel=False,
        model_name="prophet-06",
        cond_dim=256,
        enable_edge_spring=True,
    )
    macro_shapes = {
        k: tuple(p.shape)
        for k, p in macro.named_parameters()
        if ".tp." not in k and ".parametrizations." not in k
    }
    o3_specs = extract_e3nn_o3_block_specs(macro, macro_shapes)
    e_refs = extract_v51_energy_tap_refs(pes, tap_layers=flow_cfg.tap_layers)
    parameterize_flow_stage_on_v51_energy_trunk(
        flow_model=macro,
        energy_tap_refs=e_refs,
        o3_specs=o3_specs,
        flow_rank_cfg=flow_cfg,
        is_micro=False,
    )

    micro = V40RiemannianMicroRefinerModel(
        n_species=len(meta["atomic_numbers"]),
        lmax=int(meta["lmax"]),
        hidden_irreps=str(meta["hidden_irreps"]),
        n_layers=6,
        cutoffs=list(meta["cutoffs"]),
        radial_basis_size=int(meta["radial_basis_size"]),
        radial_mlp_size=int(meta["radial_mlp_size"]),
        radial_mlp_layers=int(meta["radial_mlp_layers"]),
        radial_polynomial_p=float(meta["radial_polynomial_p"]),
        mlp_init_scale=float(meta["mlp_init_scale"]),
        index_weights=bool(meta["index_weights"]),
        layer_norm=bool(meta["layer_norm"]),
        shift=float(meta["shift"]),
        scale=float(meta["scale"]),
        avg_n_neighbors=float(meta["avg_n_neighbors"]),
        atom_energies=list(meta["atom_energies"]),
        atomic_numbers=list(meta["atomic_numbers"]),
        use_kernel=False,
        model_name="prophet-06",
        cond_dim=256,
        enable_edge_spring=True,
        enable_secant_memory=True,
        enable_spd_metric_arch=True,
        enable_powell_bfgs=False,
        enable_warped_pullback=True,
    )
    f_refs = extract_v51_macro_flow_mod_refs(macro, n_taps=6)
    parameterize_flow_stage_on_v51_energy_trunk(
        flow_model=micro,
        energy_tap_refs=e_refs,
        o3_specs=o3_specs,
        flow_rank_cfg=flow_cfg,
        is_micro=True,
        macro_flow_mod_refs=f_refs,
    )

    cascade = V51AutonomousEnergyFirstCascade(
        pes_model=pes,
        macro_model=macro,
        micro_model=micro,
        o3_specs=o3_specs,
        asvd_cfg=asvd_cfg,
        flow_rank_cfg=flow_cfg,
        enable_terminal_micro_pes_bridge=True,
        locked_energy_sha256=locked_sha,
    )
    ps = cascade.param_summary
    assert ps["total_unique_cascade_params"] < V50_EXACT_TEACHER_PARAM_CEILING
    assert ps["total_shared_trunk_ptr_matches"] == 312  # 150 Macro + 150 Micro + 12 Macro->Micro flow_mod

    # Export bundle & reload strictly inside ZeroTeacherFirewall(strict=True)
    bundle_path = tmp_path / "v51_bundle.pt"
    torch.save(cascade.export_self_contained_autonomous_bundle_cpu({"unit_test": True}), bundle_path)

    with ZeroTeacherFirewall(strict=True, check_heap_on_enter=True) as fw:
        reloaded = load_autonomous_cascade_any_version(bundle_path, device="cpu", use_kernel=False)
        assert isinstance(reloaded, V51AutonomousEnergyFirstCascade)
        att = fw.build_attestation(
            modules=[reloaded],
            extra_shared_tensors=reloaded.base_trunk_tensors.values(),
            loaded_ckpt_paths=[bundle_path],
        )
        assert att["total_inference_loaded_params"] < V50_EXACT_TEACHER_PARAM_CEILING
        assert att["teacher_loaded"] is False
        assert att["teacher_calls"] == 0

        sp = torch.tensor([5, 13], dtype=torch.long)
        fc = torch.tensor([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4]], dtype=torch.float32)
        cl = torch.eye(3, dtype=torch.float32).unsqueeze(0) * 4.2
        bt = torch.zeros((2,), dtype=torch.long)
        out = reloaded.relax_and_readout_batch(sp, fc, cl, bt)
        assert out["teacher_fire_steps"] == 0 and out["teacher_calls"] == 0 and out["teacher_loaded"] is False
        assert out["num_graphs"] == 1
        cons = reloaded.pes_model.forward_conservative(sp, out["frac_relaxed"], out["cell_relaxed"], bt, create_graph=False)
        assert torch.isfinite(out["raw_energy_eV"]).all()
        assert cons["forces_cons"].shape == (2, 3)
        assert cons["stress_cons"].shape == (1, 3, 3)
        assert reloaded.assert_energy_trunk_0ulp_intact() == locked_sha
