#!/usr/bin/env python3
"""`V5.1` Layer-by-Layer Calibration & Fixed-Geometry Readout Gate (`L0` `Seq-ASVD-RRR` + `L2` Fixed-Geo Gate).

Modes:
  1. `--mode l0_calibrate` (`Gate G0`):
     - Verifies `0.000` meV full-rank parity between `V51StatePure10LPES` and `Prophet-06` (`BatchedProphetEvaluator`).
     - Collects `1,024` strictly zero-leakage training crystals (`lmdb_train_combined` + `v50_mptrj_dft_frames.pt`, `0%` Val/WBM).
     - Compares `10L` Raw-SVD vs Topological `Seq-ASVD-RRR` (`rad_2 -> ffn_0 -> ffn_2` across `l = 0..9`), logging the
       per-layer cumulative error curve `MAE(l = 0..9)`.
     - Automatically boosts the top-2 highest-sensitivity layers to `(r_ffn=224, r_rad=160)` from the `3.88M` spare budget
       if needed, enforces `Gate G0` (`val_e_mae_vs_teacher_meV <= 6.0 meV/atom` at `0` SGD steps!), and writes
       `l0_seq_asvd_10l_init.pt` + `l0_seq_asvd_audit.json`.
  2. `--mode l2_fixed_geo_audit` (`Gate G2`):
     - Loads frozen `L1` healed `10L` Energy Trunk (`l1_healed_10l_pes.pt`, asserting `locked_energy_sha256`).
     - Evaluates `L1` Zero-Teacher energy readout vs `Prophet-06` Teacher on `V4.1-Riemannian-P3-58M`-relaxed
       `Static Val 2,000` structures (`val_2000_pairs.pt`, `0%` WBM!) + `val_true_dft_equilibria` hull classification.
     - Enforces `Gate G2` (`e_mae_on_v41_geo <= 3.0 meV/atom`, `p95 <= 8.5 meV/atom`, `self_F1 >= teacher_F1 - 0.005`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(os.environ.get("PROPHET_FLOW_ROOT", str(Path(__file__).resolve().parents[1])))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prophet_flow.data.batched_prophet_fire import BatchedProphetEvaluator
from prophet_flow.data.trajectory_lmdb import TrajectoryLMDBDataset
from prophet_flow.eval.zero_teacher_firewall import V50_EXACT_TEACHER_PARAM_CEILING
from prophet_flow.models.v35_blocklora_micro import V35BlockLoRARankConfig, _clean_checkpoint_sd
from prophet_flow.models.v36_duallora_cascade import build_v36_blocklora_macro_model, extract_v27_base_trunk_tensors
from prophet_flow.models.v40_riemannian_micro import build_v40_duallora_micro_model
from prophet_flow.models.v51_energy_trunk_asvd import (
    V51EnergyTrunkASVDConfig,
    V51FlowDualLoRARankConfig,
    V51StatePure10LPES,
    extract_prophet10_metadata_and_sd,
    relocate_oeq_buffers_to_device,
    run_topological_seq_asvd_rrr_10l,
)


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _build_zero_leakage_calib_batches(
    pes_ref: V51StatePure10LPES,
    train_lmdb_dir: Path,
    mptrj_frames_pt: Path,
    val_pairs_pt: Path,
    val_sidecar: Optional[Mapping[str, Any]] = None,
    n_crystals: int = 1024,
    batch_size: int = 32,
    seed: int = 5100,
) -> List[Dict[str, torch.Tensor]]:
    """Builds `1,024` zero-leakage calibration crystals (`50%` off-eq train LMDB + `50%` MPtrj train equilibria)."""
    _ = pes_ref
    rng = random.Random(int(seed))
    val_ids: set[str] = set()
    if val_pairs_pt.is_file():
        vp = torch.load(val_pairs_pt, map_location="cpu", weights_only=False)
        pairs = vp if isinstance(vp, list) else list(vp.get("pairs", vp))
        for it in pairs:
            for k_id in ("traj_id", "mp_id", "material_id"):
                tid = str(it.get(k_id, ""))
                if tid:
                    val_ids.add(tid)
    if val_sidecar is not None:
        for fr_v in val_sidecar.get("val_true_dft_equilibria", []):
            for k_id in ("mp_id", "material_id", "traj_id"):
                vid = str(fr_v.get(k_id, ""))
                if vid:
                    val_ids.add(vid)

    raw_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    if mptrj_frames_pt.is_file():
        m_frames = torch.load(mptrj_frames_pt, map_location="cpu", weights_only=False)
        idxs = list(range(len(m_frames)))
        rng.shuffle(idxs)
        target_half = int(n_crystals) // 2
        for i in idxs:
            if len(raw_items) >= target_half:
                break
            fr = m_frames[i]
            mid = str(fr.get("mp_id", fr.get("material_id", fr.get("traj_id", ""))))
            if mid and mid in val_ids:
                continue
            sp = torch.from_numpy(np.asarray(fr["species"], dtype=np.int64))
            fc = torch.from_numpy(np.asarray(fr["frac_coords"], dtype=np.float32))
            cl = torch.from_numpy(np.asarray(fr["cell"], dtype=np.float32))
            if 1 <= len(sp) <= 160:
                raw_items.append((sp, fc, cl))

    if train_lmdb_dir.is_dir() and (train_lmdb_dir / "trajectories.lmdb").is_file():
        ds = TrajectoryLMDBDataset(db_dir=train_lmdb_dir, fixed_point_prob=0.0, one_step_prob=1.0, ridge_prob=0.0, seed=seed)
        n_need = max(0, int(n_crystals) - len(raw_items))
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            if len(raw_items) >= int(n_crystals):
                break
            rec = ds[i]
            tid = str(rec.get("traj_id", ""))
            if tid and tid in val_ids:
                continue
            sp = rec["species"].long()
            # Mix initial distorted `frac_t` and relaxed `frac_1` so ASVD covers both basin-entry and equilibrium!
            use_eq = (len(raw_items) % 2 == 1)
            fc = (rec["frac_1"] if use_eq else rec["frac_t"]).float()
            cl = (rec["cell_1"] if use_eq else rec["cell_t"]).float()
            if 1 <= int(sp.numel()) <= 160:
                raw_items.append((sp, fc, cl))
        ds.close()

    batches: List[Dict[str, torch.Tensor]] = []
    for s0 in range(0, len(raw_items), int(batch_size)):
        chunk = raw_items[s0 : s0 + int(batch_size)]
        sp_l, fc_l, cl_l, bt_l = [], [], [], []
        for bi, (sp, fc, cl) in enumerate(chunk):
            sp_l.append(sp)
            fc_l.append(fc)
            cl_l.append(cl)
            bt_l.append(torch.full((int(sp.numel()),), bi, dtype=torch.long))
        batches.append(
            {
                "species": torch.cat(sp_l),
                "frac_coords": torch.cat(fc_l),
                "cell": torch.stack(cl_l),
                "batch": torch.cat(bt_l),
            }
        )
    return batches


@torch.no_grad()
def evaluate_10l_pes_on_val_sidecar(
    pes_model: V51StatePure10LPES,
    pes_clean_ref: V51StatePure10LPES,
    val_sidecar: Mapping[str, Any],
    device: torch.device,
    val_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, float]:
    """Evaluates `pes_model` vs `pes_clean_ref` on Polymorph Sidecar, optional `Static Val 2,000` eq, & `256` phonon twins (`0%` WBM!)."""
    pes_model.eval()
    pes_clean_ref.eval()

    dft_eqs = val_sidecar["val_true_dft_equilibria"]
    err_vs_teach_mev: List[float] = []
    err_vs_dft_mev: List[float] = []
    eh_true_l, eh_stu_l, eh_tea_l = [], [], []

    for s0 in range(0, len(dft_eqs), 48):
        sub = dft_eqs[s0 : s0 + 48]
        sp_l, fc_l, cl_l, bt_l, ev_l, eh_l = [], [], [], [], [], []
        for bi, fr in enumerate(sub):
            sp = torch.from_numpy(fr["species"].astype(np.int64)).to(device)
            sp_l.append(sp)
            fc_l.append(torch.from_numpy(fr["frac_coords"].astype(np.float32)).to(device))
            cl_l.append(torch.from_numpy(fr["cell"].astype(np.float32)).to(device))
            bt_l.append(torch.full((int(sp.numel()),), bi, dtype=torch.long, device=device))
            ev_l.append(float(fr["raw_vasp_e_pa"]))
            eh_l.append(float(fr.get("e_hull_mp_train", float("nan"))))

        sp_t, fc_t, cl_t, bt_t = torch.cat(sp_l), torch.cat(fc_l), torch.stack(cl_l), torch.cat(bt_l)
        out_s = pes_model.forward_energy_and_direct(sp_t, fc_t, cl_t, bt_t, compute_direct_fs=False)
        out_t = pes_clean_ref.forward_energy_and_direct(sp_t, fc_t, cl_t, bt_t, compute_direct_fs=False)
        es_np = out_s["energy_per_atom"].detach().cpu().numpy()
        et_np = out_t["energy_per_atom"].detach().cpu().numpy()
        ev_np = np.asarray(ev_l, dtype=np.float64)

        err_vs_teach_mev.extend(float(x) for x in (es_np - et_np) * 1000.0)
        err_vs_dft_mev.extend(float(x) for x in (es_np - ev_np) * 1000.0)
        for i_e, eh_v in enumerate(eh_l):
            if np.isfinite(eh_v):
                eh_true_l.append(eh_v)
                eh_stu_l.append(eh_v + float(es_np[i_e] - ev_np[i_e]))
                eh_tea_l.append(eh_v + float(et_np[i_e] - ev_np[i_e]))

    yt = np.asarray(eh_true_l) <= 0.0005
    ys = np.asarray(eh_stu_l) <= 0.0005
    yte = np.asarray(eh_tea_l) <= 0.0005
    tp_s = float(np.sum(yt & ys))
    f1_s = (2.0 * tp_s / max(float(2 * tp_s + np.sum((~yt) & ys) + np.sum(yt & (~ys))), 1.0))
    tp_t = float(np.sum(yt & yte))
    f1_t = (2.0 * tp_t / max(float(2 * tp_t + np.sum((~yt) & yte) + np.sum(yt & (~yte))), 1.0))

    twins = val_sidecar["phonon_twins_256"]
    f_mae_l, f_cos_l, srme_l = [], [], []
    for s0 in range(0, len(twins), 32):
        sub = twins[s0 : s0 + 32]
        sp_l, f0_l, c0_l, fd_l, cd_l, fr0_l, frd_l, bt_l = [], [], [], [], [], [], [], []
        for bi, tw in enumerate(sub):
            z_t = torch.from_numpy(tw["atomic_numbers"].astype(np.int64)).to(device)
            sp_l.append(pes_model.map_atomic_numbers(z_t))
            f0_l.append(torch.from_numpy(tw["frac_0"].astype(np.float32)).to(device))
            c0_l.append(torch.from_numpy(tw["cell_0"].astype(np.float32)).to(device))
            fd_l.append(torch.from_numpy(tw["frac_delta"].astype(np.float32)).to(device))
            cd_l.append(torch.from_numpy(tw["cell_delta"].astype(np.float32)).to(device))
            fr0_l.append(torch.from_numpy(tw["f_ref_0"].astype(np.float32)).to(device))
            frd_l.append(torch.from_numpy(tw["f_ref_delta"].astype(np.float32)).to(device))
            bt_l.append(torch.full((int(z_t.numel()),), bi, dtype=torch.long, device=device))

        sp_t, bt_t = torch.cat(sp_l), torch.cat(bt_l)
        o0 = pes_model.forward_conservative(sp_t, torch.cat(f0_l), torch.stack(c0_l), bt_t, create_graph=False)
        od = pes_model.forward_conservative(sp_t, torch.cat(fd_l), torch.stack(cd_l), bt_t, create_graph=False)
        fp0, fpd = o0["forces_cons"], od["forces_cons"]
        fr0, frd = torch.cat(fr0_l), torch.cat(frd_l)
        f_mae_l.append(float(torch.mean(torch.linalg.norm(fpd - frd, dim=-1)).item() * 1000.0))
        act = torch.linalg.norm(frd, dim=-1) >= 0.02
        if bool(act.any()):
            f_cos_l.append(float(torch.nn.functional.cosine_similarity(fpd[act], frd[act], dim=-1).mean().item()))
        df_p, df_r = fpd - fp0, frd - fr0
        num = torch.linalg.norm(df_p - df_r, dim=-1)
        den = 0.5 * (torch.linalg.norm(df_p, dim=-1) + torch.linalg.norm(df_r, dim=-1)) + 0.005
        srme_l.append(float(torch.mean(num / den).item()))

    arr_t = np.asarray(err_vs_teach_mev, dtype=np.float64)
    arr_d = np.asarray(err_vs_dft_mev, dtype=np.float64)
    out_m: Dict[str, float] = {
        "val_e_mae_vs_teacher_meV": round(float(np.mean(np.abs(arr_t))), 4),
        "val_e_p95_vs_teacher_meV": round(float(np.percentile(np.abs(arr_t), 95)), 4),
        "val_e_bias_vs_teacher_meV": round(float(np.mean(arr_t)), 4),
        "val_e_mae_vs_dft_meV": round(float(np.mean(np.abs(arr_d))), 4),
        "val_self_readout_F1": round(float(f1_s), 5),
        "val_teacher_readout_F1": round(float(f1_t), 5),
        "val_f_mae_phonon_meV_A": round(float(np.mean(f_mae_l)), 4),
        "val_f_cos_phonon": round(float(np.mean(f_cos_l)) if f_cos_l else 1.0, 5),
        "val_k_phonon_srme_proxy": round(float(np.mean(srme_l)), 5),
    }
    if val_pairs is not None and len(val_pairs) > 0:
        v2k_diff_mev: List[float] = []
        for s0 in range(0, len(val_pairs), 64):
            sub_p = val_pairs[s0 : s0 + 64]
            sp_l, fq_l, cq_l, bt_l = [], [], [], []
            for bi, it in enumerate(sub_p):
                z_t = torch.from_numpy(np.asarray(it["atomic_numbers"], dtype=np.int64)).to(device)
                sp_l.append(pes_model.map_atomic_numbers(z_t))
                fq_l.append(torch.from_numpy(np.asarray(it.get("frac_dft", it.get("frac_1")), dtype=np.float32)).to(device))
                cq_l.append(torch.from_numpy(np.asarray(it.get("cell_dft", it.get("cell_1")), dtype=np.float32)).to(device))
                bt_l.append(torch.full((int(z_t.numel()),), bi, dtype=torch.long, device=device))
            sp_t, fq_t, cq_t, bt_t = torch.cat(sp_l), torch.cat(fq_l), torch.stack(cq_l), torch.cat(bt_l)
            es_q = pes_model.forward_energy_and_direct(sp_t, fq_t, cq_t, bt_t, compute_direct_fs=False)["energy_per_atom"]
            et_q = pes_clean_ref.forward_energy_and_direct(sp_t, fq_t, cq_t, bt_t, compute_direct_fs=False)["energy_per_atom"]
            v2k_diff_mev.extend(float(x) for x in (es_q - et_q).detach().cpu().numpy() * 1000.0)
        arr_2k = np.asarray(v2k_diff_mev, dtype=np.float64)
        out_m["val2000_eq_e_mae_vs_teacher_meV"] = round(float(np.mean(np.abs(arr_2k))), 4)
        out_m["val2000_eq_e_p95_vs_teacher_meV"] = round(float(np.percentile(np.abs(arr_2k), 95)), 4)
        out_m["val2000_eq_e_bias_vs_teacher_meV"] = round(float(np.mean(arr_2k)), 4)
    return out_m


def run_l0_calibrate(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if dev.type == "cuda" and torch.cuda.is_available():
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev)

    t0 = time.perf_counter()
    meta, clean_sd = extract_prophet10_metadata_and_sd(args.prophet_checkpoint)
    use_kern = dev.type == "cuda" and torch.cuda.is_available()

    pes_ref = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=False).to(dev)
    pes_ref.load_dense_prophet10_weights_(clean_sd)
    pes_ref.eval()
    relocate_oeq_buffers_to_device(pes_ref, dev)

    # 1. Verify 0.000 meV full-rank parity against `BatchedProphetEvaluator` on 32 crystals!
    ev_teach = BatchedProphetEvaluator(checkpoint_path=str(args.prophet_checkpoint), device=str(dev))
    val_sidecar = torch.load(args.val_sidecar_pt, map_location="cpu", weights_only=False)
    eq32 = val_sidecar["val_true_dft_equilibria"][:32]
    sp_l, fc_l, pos_l, cl_l, bt_l, n_l = [], [], [], [], [], []
    for bi, fr in enumerate(eq32):
        sp = torch.from_numpy(fr["species"].astype(np.int64))
        fc = torch.from_numpy(fr["frac_coords"].astype(np.float32))
        cl = torch.from_numpy(fr["cell"].astype(np.float32))
        sp_l.append(sp)
        fc_l.append(fc)
        pos_l.append(fc @ cl)
        cl_l.append(cl)
        bt_l.append(torch.full((len(sp),), bi, dtype=torch.long))
        n_l.append(len(sp))
    sp_t, fc_t, pos_t, cl_t, bt_t = (
        torch.cat(sp_l).to(dev),
        torch.cat(fc_l).to(dev),
        torch.cat(pos_l).to(dev),
        torch.stack(cl_l).to(dev),
        torch.cat(bt_l).to(dev),
    )
    nt_t = torch.tensor(n_l, dtype=torch.long, device=dev)
    e_teach, _, _, _ = ev_teach.evaluate(sp_t, pos_t, cl_t, bt_t, nt_t)
    out_ref = pes_ref.forward_energy_and_direct(sp_t, fc_t, cl_t, bt_t, compute_direct_fs=False)
    parity_diff_mev = float(
        torch.max(torch.abs((out_ref["raw_energy_eV"] - e_teach.to(torch.float64)) / nt_t.to(torch.float64))).item()
        * 1000.0
    )
    del ev_teach
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if parity_diff_mev > 0.05:
        raise RuntimeError(f"Full-rank V51StatePure10LPES parity failed vs BatchedProphetEvaluator: {parity_diff_mev:.4f} meV!")
    print(f"[L0 Parity Check PASSED] Full-rank V51StatePure10LPES vs Prophet-06 max_diff = {parity_diff_mev:.6f} meV/atom", flush=True)

    # 2. Build 1,024 zero-leakage calibration crystals
    calib_batches = _build_zero_leakage_calib_batches(
        pes_ref=pes_ref,
        train_lmdb_dir=Path(args.train_lmdb_dir),
        mptrj_frames_pt=Path(args.mptrj_frames_pt),
        val_pairs_pt=Path(args.val_pairs_pt),
        val_sidecar=val_sidecar,
        n_crystals=int(args.n_calib_crystals),
        batch_size=32,
        seed=5100,
    )
    print(f"[L0 Calibration Corpus] Loaded {len(calib_batches)} zero-leakage batches (0% Val / 0% WBM).", flush=True)

    # 3. Baseline Raw-SVD check (`0` whitening)
    asvd_cfg = V51EnergyTrunkASVDConfig(
        r_ffn0=int(args.r_ffn),
        r_ffn1=int(args.r_ffn),
        r_rad_last=int(args.r_rad_last),
        keep_l9_rad_dense=True,
        asvd_damp=1.0e-4,
    )
    pes_raw = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=False).to(dev)
    pes_raw.load_dense_prophet10_weights_(clean_sd)
    pes_raw.apply_asvd_parametrization_(asvd_cfg)
    relocate_oeq_buffers_to_device(pes_raw, dev)
    raw_val = evaluate_10l_pes_on_val_sidecar(pes_raw, pes_ref, val_sidecar, dev)
    del pes_raw
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[L0 Baseline Raw-SVD] Val E_MAE_vs_Teacher = {raw_val['val_e_mae_vs_teacher_meV']:.3f} meV/atom", flush=True)

    # 4. Run Topological `Seq-ASVD-RRR` (`rad_2 -> ffn_0 -> ffn_2` across `l = 0..9`)
    def _build_and_eval_seq_asvd(cfg_cur: V51EnergyTrunkASVDConfig) -> Tuple[V51StatePure10LPES, Dict[str, Any], Dict[str, float]]:
        pt = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=True).to(dev)
        pt.load_dense_prophet10_weights_(clean_sd)
        relocate_oeq_buffers_to_device(pt, dev)
        rep = run_topological_seq_asvd_rrr_10l(pes_clean_ref=pes_ref, pes_target=pt, calib_batches=calib_batches, asvd_cfg=cfg_cur)
        vm = evaluate_10l_pes_on_val_sidecar(pt, pes_ref, val_sidecar, dev)
        return pt, rep, vm

    pes_seq, seq_rep, seq_val = _build_and_eval_seq_asvd(asvd_cfg)
    print(
        f"[L0 Seq-ASVD-RRR Pass 1] Val E_MAE_vs_Teacher = {seq_val['val_e_mae_vs_teacher_meV']:.3f} meV/atom "
        f"(P95={seq_val['val_e_p95_vs_teacher_meV']:.3f} meV, F_ph={seq_val['val_f_mae_phonon_meV_A']:.2f} meV/A)",
        flush=True,
    )

    # 5. Dynamic Rank Boost from `1.438M` true cascade margin (`60,858,140` vs `62,296,064`) if `val_e_mae > 6.0`:
    #    Cap strictly to top-2 sensitive layers -> `(r_ffn=216, r_rad=160)` (`+829,440` max -> `61,687,580 < 62,296,064`)!
    boost_applied = False
    if float(seq_val["val_e_mae_vs_teacher_meV"]) > float(args.gate_g0_max_mae_mev):
        prog = seq_rep["layer_progression"]
        jumps = []
        prev_e = 0.0
        for row in prog:
            cur_e = float(row["cumulative_calib_e_mae_meV"])
            if int(row["n_matrices_wrapped"]) > 0:
                jumps.append((cur_e - prev_e, int(row["layer"])))
            prev_e = cur_e
        jumps.sort(reverse=True)
        top_layers = [str(lid) for _, lid in jumps[:2]]
        print(f"[L0 Auto-Rank-Boost] Boosting top-2 sensitive layers {top_layers} -> (r_ffn=216, r_rad=160)...", flush=True)
        del pes_seq
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        asvd_cfg.per_layer_overrides = {lid_s: [216, 160] for lid_s in top_layers}
        pes_seq, seq_rep, seq_val = _build_and_eval_seq_asvd(asvd_cfg)
        boost_applied = True
        print(
            f"[L0 Seq-ASVD-RRR Boosted] Val E_MAE_vs_Teacher = {seq_val['val_e_mae_vs_teacher_meV']:.3f} meV/atom "
            f"(P95={seq_val['val_e_p95_vs_teacher_meV']:.3f} meV, F_ph={seq_val['val_f_mae_phonon_meV_A']:.2f} meV/A)",
            flush=True,
        )

    pes_unique_params = sum(
        p.numel() for k, p in pes_seq.named_parameters() if ".tp." not in k and p.numel() > 0
    ) + int(pes_seq.atom_energies.numel())
    # Exact Flow + Bridge unique overhead is `21,693,123` (`60,858,140 - 39,165,017`); enforce strict L0 ceiling check!
    est_full_cascade_params = int(pes_unique_params) + 21_693_123
    if est_full_cascade_params >= int(V50_EXACT_TEACHER_PARAM_CEILING):
        raise RuntimeError(
            f"L0 PES budget overflow: est_full_cascade_params={est_full_cascade_params:,} >= {V50_EXACT_TEACHER_PARAM_CEILING:,}!"
        )
    passed_g0 = float(seq_val["val_e_mae_vs_teacher_meV"]) <= float(args.gate_g0_max_mae_mev)

    compact_pes_sd = {
        k: v.detach().cpu().clone()
        for k, v in pes_seq.state_dict().items()
        if ".tp." not in k and not k.endswith(("species_cov_radii", ".output_mask")) and v.numel() > 0
    }
    init_ckpt_path = out_dir / "l0_seq_asvd_10l_init.pt"
    tmp_pt = init_ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "stage": "L0_seq_asvd_rrr_init",
            "arch_metadata": dict(pes_seq.arch_metadata),
            "enable_direct_fs_head": True,
            "asvd_config": asvd_cfg.to_dict(),
            "pes_state_dict": compact_pes_sd,
            "pes_unique_params": int(pes_unique_params),
            "val_metrics": seq_val,
        },
        tmp_pt,
    )
    os.replace(tmp_pt, init_ckpt_path)

    audit = {
        "layer_stage": "L0_Seq_ASVD_RRR_Calibration",
        "passed_gate_g0": bool(passed_g0),
        "gate_g0_max_mae_meV": float(args.gate_g0_max_mae_mev),
        "full_rank_parity_max_diff_meV": round(parity_diff_mev, 6),
        "raw_unwhitened_svd_val": raw_val,
        "seq_asvd_rrr_val": seq_val,
        "error_reduction_factor_vs_raw_svd": round(
            float(raw_val["val_e_mae_vs_teacher_meV"]) / max(float(seq_val["val_e_mae_vs_teacher_meV"]), 1e-6), 2
        ),
        "dynamic_rank_boost_applied": bool(boost_applied),
        "asvd_config": asvd_cfg.to_dict(),
        "pes_10l_unique_params": int(pes_unique_params),
        "est_full_cascade_unique_params": int(est_full_cascade_params),
        "true_cascade_spare_margin_below_ceiling": int(V50_EXACT_TEACHER_PARAM_CEILING - est_full_cascade_params),
        "layer_progression": seq_rep["layer_progression"],
        "init_checkpoint": str(init_ckpt_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(out_dir / "l0_seq_asvd_audit.json", audit)
    if not passed_g0:
        raise RuntimeError(
            f"Gate G0 FAILED: Seq-ASVD-RRR Val E_MAE={seq_val['val_e_mae_vs_teacher_meV']:.3f} meV > {args.gate_g0_max_mae_mev} meV!"
        )
    print(f"[L0 Gate G0 PASSED] {json.dumps(seq_val)} | PESParams={pes_unique_params:,}", flush=True)


@torch.no_grad()
def run_l2_fixed_geo_audit(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if dev.type == "cuda" and torch.cuda.is_available():
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev)

    use_kern = dev.type == "cuda" and torch.cuda.is_available()
    l1_ck = torch.load(args.l1_healed_pes_ckpt, map_location="cpu", weights_only=False)
    meta = dict(l1_ck["arch_metadata"])
    asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(l1_ck["asvd_config"])
    pes_sd = l1_ck.get("ema_pes_sd") or l1_ck["pes_state_dict"]
    locked_sha = l1_ck["locked_energy_sha256"]

    pes_l1 = V51StatePure10LPES(
        arch_metadata=meta,
        use_kernel=use_kern,
        enable_direct_fs_head=bool(l1_ck.get("enable_direct_fs_head", True)),
    ).to(dev)
    pes_l1.apply_asvd_parametrization_(asvd_cfg)
    pes_l1.load_state_dict(pes_sd, strict=False)
    pes_l1.eval()
    relocate_oeq_buffers_to_device(pes_l1, dev)
    if pes_l1.compute_core_pes_sha256_digest() != locked_sha:
        raise RuntimeError("L2 Gate: L1 healed PES SHA-256 verification failed!")

    _, clean_sd = extract_prophet10_metadata_and_sd(args.prophet_checkpoint)
    pes_ref = V51StatePure10LPES(arch_metadata=meta, use_kernel=use_kern, enable_direct_fs_head=False).to(dev)
    pes_ref.load_dense_prophet10_weights_(clean_sd)
    pes_ref.eval()
    relocate_oeq_buffers_to_device(pes_ref, dev)

    # Instantiate V4.1-Riemannian-P3-58M on `dev` to relax `val_2000_pairs.pt` (`0%` WBM!)
    v27_base, v27_non_trunk, o3_specs = extract_v27_base_trunk_tensors(
        v27_ckpt_path=args.v27_base_checkpoint,
        prophet_ckpt_path=args.prophet_checkpoint,
        use_kernel=use_kern,
        device=dev,
    )
    mac_pay = torch.load(args.v36_macro_checkpoint, map_location="cpu", weights_only=False)
    mac_cfg = (mac_pay.get("config") or {}) if isinstance(mac_pay, dict) else {}
    mac_m, _ = build_v36_blocklora_macro_model(
        base_trunk_tensors=v27_base,
        o3_specs=o3_specs,
        prophet_ckpt_path=args.prophet_checkpoint,
        macro_rank_cfg=V35BlockLoRARankConfig.from_dict(mac_cfg.get("rank_config")),
        v27_non_trunk_sd=v27_non_trunk,
        compact_init_sd=_clean_checkpoint_sd(mac_pay, prefer_ema=True),
        n_layers=int(mac_cfg.get("n_layers", 6)),
        cond_dim=int(mac_cfg.get("cond_dim", 256)),
        enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
        enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
        fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
        use_kernel=use_kern,
        device=dev,
    )
    mac_m.eval()

    mic_pay = torch.load(args.v41_micro_checkpoint, map_location="cpu", weights_only=False)
    mic_cfg = (mic_pay.get("config") or {}) if isinstance(mic_pay, dict) else {}
    mic_sd = _clean_checkpoint_sd(mic_pay, prefer_ema=True)
    init_warp = float(mic_sd["warp_coeff_buf"].reshape(-1)[0].item()) if "warp_coeff_buf" in mic_sd else 0.0
    mic_m, _ = build_v40_duallora_micro_model(
        base_trunk_tensors=v27_base,
        o3_specs=o3_specs,
        macro_model=mac_m,
        prophet_ckpt_path=args.prophet_checkpoint,
        micro_rank_cfg=V35BlockLoRARankConfig.from_dict(mic_cfg.get("rank_config")),
        compact_init_sd=mic_sd,
        allow_missing_v40_heads=True,
        n_layers=int(mic_cfg.get("n_layers", 6)),
        cond_dim=int(mic_cfg.get("cond_dim", 256)),
        max_disp_A=float(mic_cfg.get("max_disp_A", 0.50)),
        max_strain=float(mic_cfg.get("max_strain", 0.10)),
        enable_edge_spring=bool(mic_cfg.get("enable_edge_spring", True)),
        edge_spring_cutoff=float(mic_cfg.get("edge_spring_cutoff", 4.5)),
        edge_spring_hidden_dim=int(mic_cfg.get("edge_spring_hidden_dim", 128)),
        enable_secant_memory=bool(mic_cfg.get("enable_secant_memory", True)),
        enable_spd_metric_arch=bool(mic_cfg.get("enable_spd_metric_arch", True)),
        enable_powell_bfgs=bool(mic_cfg.get("enable_powell_bfgs", False)),
        enable_warped_pullback=bool(mic_cfg.get("enable_warped_pullback", "warp_coeff_buf" in mic_sd)),
        init_warp_coeff=init_warp,
        riem_hidden_dim=int(mic_cfg.get("riem_hidden_dim", 48)),
        piezo_channels=int(mic_cfg.get("piezo_channels", 16)),
        voigt_hidden_dim=int(mic_cfg.get("voigt_hidden_dim", 48)),
        voigt_c02=int(mic_cfg.get("voigt_c02", 24)),
        voigt_c4=int(mic_cfg.get("voigt_c4", 16)),
        use_kernel=use_kern,
        device=dev,
        max_total_cascade_params=99_000_000,
    )
    mic_m.eval()
    relocate_oeq_buffers_to_device(mac_m, dev)
    relocate_oeq_buffers_to_device(mic_m, dev)

    vp = torch.load(args.val_pairs_pt, map_location="cpu", weights_only=False)
    pairs = vp if isinstance(vp, list) else list(vp.get("pairs", vp))
    diff_v41_mev: List[float] = []
    for s0 in range(0, len(pairs), 48):
        sub = pairs[s0 : s0 + 48]
        sp_l, f0_l, c0_l, bt_l = [], [], [], []
        for bi, it in enumerate(sub):
            z = torch.from_numpy(np.asarray(it["atomic_numbers"], dtype=np.int64)).to(dev)
            sp_l.append(pes_l1.map_atomic_numbers(z))
            f0_l.append(torch.from_numpy(np.asarray(it.get("frac_init", it.get("frac_0")), dtype=np.float32)).to(dev))
            c0_l.append(torch.from_numpy(np.asarray(it.get("cell_init", it.get("cell_0")), dtype=np.float32)).to(dev))
            bt_l.append(torch.full((int(z.numel()),), bi, dtype=torch.long, device=dev))
        sp_t, fc, cl, bt_t = torch.cat(sp_l), torch.cat(f0_l), torch.stack(c0_l), torch.cat(bt_l)
        for km in range(2):
            om = mac_m(sp_t, fc, cl, bt_t, lam=1.0 / float(2 - km))
            fc, cl = om["frac_next"], om["cell_next"]
        sec = None
        for ku in range(2):
            ou = mic_m(sp_t, fc, cl, bt_t, lam=1.0 / float(2 - ku), secant_state=sec)
            fc, cl, sec = ou["frac_next"], ou["cell_next"], ou.get("secant_state")

        es = pes_l1.forward_energy_and_direct(sp_t, fc, cl, bt_t, compute_direct_fs=False)["energy_per_atom"]
        et = pes_ref.forward_energy_and_direct(sp_t, fc, cl, bt_t, compute_direct_fs=False)["energy_per_atom"]
        diff_v41_mev.extend(float(x) for x in (es - et).detach().cpu().numpy() * 1000.0)

    del mac_m, mic_m, v27_base
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    val_sidecar = torch.load(args.val_sidecar_pt, map_location="cpu", weights_only=False)
    side_m = evaluate_10l_pes_on_val_sidecar(pes_l1, pes_ref, val_sidecar, dev)

    arr = np.asarray(diff_v41_mev, dtype=np.float64)
    mae_v41 = float(np.mean(np.abs(arr)))
    p95_v41 = float(np.percentile(np.abs(arr), 95))
    bias_v41 = float(np.mean(arr))
    f1_gap = float(side_m["val_self_readout_F1"]) - float(side_m["val_teacher_readout_F1"])

    passed_g2 = (
        mae_v41 <= 3.0
        and p95_v41 <= 8.5
        and f1_gap >= -0.005
    )
    audit = {
        "layer_stage": "L2_Fixed_V41_Geometry_Zero_Teacher_Readout_Audit",
        "passed_gate_g2": bool(passed_g2),
        "locked_energy_sha256": locked_sha,
        "n_val2000_relaxed_crystals": int(len(arr)),
        "e_mae_on_v41_relaxed_meV": round(mae_v41, 4),
        "e_p95_on_v41_relaxed_meV": round(p95_v41, 4),
        "e_bias_on_v41_relaxed_meV": round(bias_v41, 4),
        "sidecar_val_metrics": side_m,
        "self_minus_teacher_val_F1": round(f1_gap, 5),
    }
    _atomic_write_json(out_dir / "l2_fixed_geo_readout_audit.json", audit)
    if not passed_g2:
        if getattr(args, "allow_gate_fail", False):
            print(f"[L2 Gate G2 WARNING (--allow-gate-fail)] {json.dumps(audit)}", flush=True)
            return
        raise RuntimeError(f"Gate G2 FAILED: {json.dumps(audit)}")
    print(f"[L2 Gate G2 PASSED] {json.dumps(audit)}", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["l0_calibrate", "l2_fixed_geo_audit"], required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--prophet-checkpoint", type=str, default="checkpoints/prophet-oame-mbd.pt")
    ap.add_argument("--train-lmdb-dir", type=str, default=str(ROOT / "data_store" / "tier2_hard_regime" / "lmdb_train_combined"))
    ap.add_argument("--mptrj-frames-pt", type=str, default=str(ROOT / "data_store" / "v50_autonomous_calib" / "v50_mptrj_dft_frames.pt"))
    ap.add_argument("--val-pairs-pt", type=str, default=str(ROOT / "data_store" / "exp_dft_tail_splicing" / "val_2000_pairs.pt"))
    ap.add_argument("--val-sidecar-pt", type=str, default=str(ROOT / "data_store" / "v50_autonomous_calib" / "val_2000_pes_phonon_ref.pt"))
    ap.add_argument("--l1-healed-pes-ckpt", type=str, default="")
    ap.add_argument("--v27-base-checkpoint", type=str, default=str(ROOT / "checkpoints" / "warmstart" / "base_trunk.pt"))
    ap.add_argument("--v36-macro-checkpoint", type=str, default=str(ROOT / "checkpoints" / "warmstart" / "macro_lora.pt"))
    ap.add_argument("--v41-micro-checkpoint", type=str, default=str(ROOT / "checkpoints" / "warmstart" / "micro_riemannian.pt"))
    ap.add_argument("--r-ffn", type=int, default=176)
    ap.add_argument("--r-rad-last", type=int, default=128)
    ap.add_argument("--n-calib-crystals", type=int, default=1024)
    ap.add_argument("--gate-g0-max-mae-mev", type=float, default=6.0)
    ap.add_argument("--allow-gate-fail", action="store_true", help="Log Gate G2 failures as warnings (for short SMOKE=1 runs).")
    ap.add_argument("--device", type=str, default="cuda:0")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "l0_calibrate":
        run_l0_calibrate(args)
    else:
        run_l2_fixed_geo_audit(args)


if __name__ == "__main__":
    main()
