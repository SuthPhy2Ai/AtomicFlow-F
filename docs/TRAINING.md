# Training Reproduction Guide — AtomicFlow-F (V5.3c)

This guide documents the complete **4-stage progressive decoupled training pipeline** that produces the unified **AtomicFlow-F** (`-F` = *Full*; `V5.3c`) checkpoint (`62,248,732` unique parameters, `238 MB`).

![Four-Stage Progressive Parent-Model Distillation and Three-Mode Unified Deployment](../assets/Fig_FourStage_Progressive_Distillation.png)

*Figure note (Panel d): On PhononDB-103, `+ Supercell` (`0.093`, exact `0.0927`, **AtomicFlow-F**) is the flow-only 0-FIRE pre-relaxation ablation (`E+F only` `0.105` → `+ Primitive` `0.098` → `+ Supercell` `0.093`), whereas `+ Self-FIRE` (`0.088`, exact `0.0876`) is the standard official `matbench-discovery` `scripts/run_phonons.py` ASE-FIRE unit-cell relaxation protocol (dashed reference `Parent` = `0.065`); on WBM, `2+3` (`0-FIRE`, MAE = 20.4 meV/at., F1 = 0.922) is the pure force-free five-step baseline (**AtomicFlow / AtomicFlow-F**) and `+FIRE` (`17.8 meV/at.`, F1 = 0.931) adds post-flow internal ASE FIRE refinement on the same frozen trunk.*

---

## 1. Stage-by-Stage Overview

| Stage | Script | Config | Steps | Trainable Components | Core Physical Objective |
| :---: | :--- | :--- | ---: | :--- | :--- |
| **L0** | `scripts/calibrate_asvd_trunk.py --mode l0_calibrate` | — | 0 (closed-form) | 10L `Seq-ASVD-RRR` scalar projections | Activation-whitened topological SVD calibration of `Prophet-OAME-MBD` |
| **L1a** | `scripts/train_cascade.py --stage l1_v53_5pt_anharmonic_pes` | `configs/stage_l1a_pes.yaml` | 10,000 | 10L PES trunk (`E + F`) | 5-point `(0, ±δ, ±2δ)` localized supercell `FC2 + FC3 + FC4`, 4-interval Cauchy-Born work, 2.4 meV anti-overbinding DDP zero-bias anchor |
| **L1b** | `scripts/train_cascade.py --stage l1_v53_5pt_anharmonic_pes` | `configs/stage_l1b_pes.yaml` | 12,000 | 10L PES trunk (`E + F`) | Low-LR continuation (`lr_asvd=1.0e-5`, `--l1-warmstart-ckpt`) on soft-ionic/halide/pnictide anharmonic supercells |
| **L1c** | `scripts/train_cascade.py --stage l1_v53_5pt_anharmonic_pes` | `configs/stage_l1c_pes.yaml` | 12,000 | 10L PES trunk (`E + F`) → **0-ULP Lock** | Terminal cosine polish (`lr_asvd=6e-6`, `lr_dense=6e-7`, `--l1-warmstart-ckpt`), then permanently freeze trunk (`SHA-256 = 98aee694...885c`) |
| **L2** | `scripts/calibrate_asvd_trunk.py --mode l2_fixed_geo_audit` | — | Audit only | None (frozen) | Verify zero-teacher readout on fixed `Val 2,000` geometry (`MAE = 1.153 meV/atom`, `bias = -0.092 meV`) |
| **L3** | `scripts/train_cascade.py --stage l3_v53_macro_heal` | `configs/stage_l3_l4_flow.yaml` | 6,000 | Macro Flow LoRA (`K = 2`) | Quotient-manifold periodic zero-CoM + log-Euclidean cell-strain transport + `V33SymBreakMacroAux` (`Val K2 RMSD = 0.05623 Å`) |
| **L4** | `scripts/train_cascade.py --stage l4_v53_micro_k3_riemannian` | `configs/stage_l3_l4_flow.yaml` | 10,000 | Micro Flow LoRA (`K = 3`) + Riemannian heads | SPD Riemannian metric + 6×6 Voigt pullback + unrolled `K = 3` terminal polish + `K = 2` vs `K = 3` tournament & `ZeroTeacherFirewall` Vault export (`Val K3 RMSD = 0.05318 Å`, `E_Rel = 1.481 meV`) |

---

## 2. Key Technical Design Choices

1. **Energy-Trunk-First & Permanent 0-ULP Freeze**: Training and permanently locking the 10-layer conservative `E + F` PES trunk before fitting the flow adapters guarantees that downstream geometric flow training can never degrade formation energy or anharmonic phonon accuracy. The trunk weights are shared zero-copy (`312` storage pointers) with both flow adapters.
2. **Localized 5-Point Supercell `FC2 + FC3 + FC4` Distillation**: Primitive 2-atom rocksalt cells (`NaF`, `NaCl`, `AgBr`, etc.) suffer periodic inversion aliasing (`-0.5 ≡ +0.5 mod 1`), which forces third-order force differences `F(+δ) + F(-δ) - 2F(0)` to vanish identically. Expanding `2..6`-atom primitive cells to `(2,2,2)` / `(2,2,1)` supercells during Pass B breaks inversion aliasing and yields strong anharmonic supervision (`prophet_flow/losses/v53_anharmonic_5pt_loss.py`), driving `PhononDB-103 κ_SRME` down to **0.0876** (`0 / 103` imaginary modes).
3. **Off-Equilibrium Anti-Overbinding Anchor**: Rather than shifting per-element reference energies (which degrades equilibrium accuracy), L1 applies a Huber-normalized DDP zero-bias anchor plus a `2.4 meV` margin penalty on off-equilibrium overbinding frames.
4. **Controlled `K = 2` vs `K = 3` Tournament**: Stage L4 trains a `K = 3` unrolled Riemannian micro-refiner (`lam = 1/3 → 1/2 → 1`) and evaluates all checkpoints (`latest_student`, `latest_ema`, `best_ema`, `swa`, `operator_svd_soup`) under both `K = 2` and `K = 3` on `Val 2,000`. All 6 `K = 3` candidates outperformed all 6 `K = 2` candidates; `latest_student__K3` was promoted to the final self-contained zero-teacher bundle.

---

## 3. Running Training

### Prerequisites

1. Install dependencies (including LMDB / Parquet / PyG packages for training):
   ```bash
   pip install -r requirements.txt && pip install --no-deps --no-build-isolation -e .
   pip install lmdb lz4 msgpack pyarrow matscipy torch-geometric pytest
   ```
2. Place `prophet-oame-mbd.pt` in `./checkpoints/prophet-oame-mbd.pt` and build or stage the curated training LMDBs + calibration sidecar under `./data_store/` using the scripts in [`scripts/data_prep/`](../scripts/data_prep/) and `scripts/prepare_mptrj_calibration.py` (see [`docs/DATASETS.md`](DATASETS.md) and `configs/stage_l3_l4_flow.yaml`).

### Fast 4-Step Smoke Test (Recommended First)

Verifies DDP communication, 5-point supercell loss, 0-ULP SHA locking, exact parameter ceiling (`62,248,732 < 62,296,064`), and `ZeroTeacherFirewall(strict=True)` Vault export in a few minutes:

```bash
SMOKE=1 NGPU=2 bash scripts/train_atomicflow_f.sh
```

### Full Production Training

```bash
# Run all stages end-to-end on 2 GPUs (e.g., 2x 96 GB GPUs)
NGPU=2 bash scripts/train_atomicflow_f.sh

# Or run selected stages (e.g., L3 + L4 given a locked L1c checkpoint)
STAGES="L2 L3 L4" L1C_CKPT=./checkpoints/l1c_healed_10l_pes.pt NGPU=2 \
  bash scripts/train_atomicflow_f.sh
```

### Reference Hardware & Compute Cost

Measured on `2× NVIDIA RTX PRO 6000 Blackwell (96 GB)` with `bf16` enabled for L3/L4 and `TF32` disabled (`IEEE FP32/FP64` force fidelity):
- **L1 (L1a / L1b / L1c)**: ~14–18 h per 10k–12k-step phase (~45–57 GB peak VRAM/GPU).
- **L3 (6,000 steps)**: ~4 h (~18–29 GB peak VRAM/GPU).
- **L4 (10,000 steps + tournament)**: ~11–18 h (~22–38 GB peak VRAM/GPU).

---

## 4. Unit Tests

Run the offline physics, loss, and firewall unit tests (no GPU or training LMDB required for CPU-compatible checks):

```bash
pytest -q tests/
```
