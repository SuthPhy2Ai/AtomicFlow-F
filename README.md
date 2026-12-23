# AtomicFlow-F

**Quotient-Manifold Riemannian Flow with a Conservative Energy & Force (E + F) Trunk**

[![Model](https://img.shields.io/static/v1?label=Model&message=V5.3c%20E%2BF&color=2563eb)](#architecture--four-stage-progressive-parent-model-distillation)
[![Parameters](https://img.shields.io/static/v1?label=Params&message=62.25M%20%7C%200%20Teacher&color=10b981)](#architecture--four-stage-progressive-parent-model-distillation)
[![Primary CPS](https://img.shields.io/static/v1?label=Pure%20Flow%20CPS&message=0.9177&color=059669)](#matbench-discovery-results)
[![Phonons](https://img.shields.io/static/v1?label=PhononDB-103%20%CE%BA_SRME&message=0.0876&color=f59e0b)](#matbench-discovery-results)
[![License](https://img.shields.io/static/v1?label=License&message=MIT%20%2F%20CC-BY-4.0&color=64748b)](#authors--license)

**AtomicFlow-F** is the unified **Energy + Conservative Force** (`targets: EFS_G`) release of **AtomicFlow** (standard V5.3c single checkpoint, 62.25M deduplicated parameters, 100% zero teacher at inference). A single locked 10-layer O(3)-equivariant `Seq-ASVD` potential energy surface (PES) trunk is shared zero-copy with two lightweight geometric flow adapters:

- **WBM Discovery & Geometry Optimization Protocol (5-Step Force-Free Flow + Terminal Readout, 0 FIRE)**: Starting from each unrelaxed crystal, AtomicFlow-F executes strictly **5 forward-only flow updates** (Macro `K = 2` + Riemannian Micro `K = 3`, `n_steps: 5`, `converged: null`, **0 force/stress feedback steps, 0 FIRE/L-BFGS steps**) followed by **1 single-point terminal readout on the final frame** (energy, and optional force/stress prediction) and **stops immediately** (~6.5–9.7 ms/crystal on a single GPU). **No force-driven geometry relaxation is ever used for or submitted to Matbench Discovery WBM discovery or geometry optimization.**
- **Unified Conservative `EFS_G` Interface (`AtomicFlowCalculator`)**: Exposes exact conservative forces (**F** = −∇*E*) and Born-Huang virial stress (**σ**) from the exact same single checkpoint via ASE [`AtomicFlowCalculator`](prophet_flow/calculator.py) to run Matbench Discovery's force-based shared ASE runners (**Phonons** — PhononDB-103 κ<sub>SRME</sub> = **0.0876**, **0 / 103** imaginary modes — **MD**, and **Diatomics**) with zero teacher calls.

### Matbench Discovery Submission Protocol

| Benchmark Task | Execution Path (Same Single 62.25M Checkpoint) | Relaxation Steps | Force-Driven Relaxation (FIRE / L-BFGS)? |
| :--- | :--- | :---: | :---: |
| **WBM Discovery (`IS2RE-SR`) & Geo Opt** | [`AtomicFlowRelaxer`](prophet_flow/relaxer.py) — 2 Macro + 3 Micro force-free flow updates + **1 terminal readout on the final frame, then stop** | `n_steps: 5`, `converged: null` | **None (0 steps — strictly never submitted)** |
| **Phonons (`PhononDB-103`), MD, Diatomics** | [`AtomicFlowCalculator`](prophet_flow/calculator.py) — exact conservative `EFS_G` (`F = -∇E`, `σ`) via shared ASE runners | Single-point / runner-driven | N/A (force/stress PES evaluation) |

---

## Matbench Discovery Results

All metrics below are evaluated strictly with the latest official `matbench-discovery` v1.4.0 protocol (aligned through PR #418 / #426 / #431 / #435 / #437: updated MP2020 WBM summary with 6-decimal `e_form` [`pymatgen 2026.12.15`], `moyopy 0.22.0` `rmsd_auc` with 0.05 cutoff, `phono3py 3.30.0` 0.03 Å 300 K Wigner-RTA with diffuson-floor censoring, homonuclear diatomics H–U, and 20 ps NVT DynaMat v1.0 MD [shared runners with `pymatgen 2026.10.24`]) using the **exact same single 62.25M checkpoint (`autonomous_champion.pt`)** across all **256,963 WBM** crystals, **103 / 103 PhononDB-103** structures, **87 / 87** supported homonuclear diatomics, and **8 / 8** DynaMat v1.0 MD systems.

### Primary & Submitted Mode: Pure 5-Step Force-Free Flow + Terminal Readout (0 FIRE Steps, 0 Teacher Calls)

| Task / Metric | Unique Prototypes (215,488) | Full Test Set (256,963) |
| :--- | :---: | :---: |
| **CPS (Combined Performance Score) ↑** | **0.9177** *(yaml: 0.9176)* | **0.9082** |
| **PhononDB-103 κ<sub>SRME</sub> ↓** | **0.0876** *(0 / 103 imaginary)* | **0.0876** *(W₁ = 0.0300 THz)* |
| **PhononDB-103 κ<sub>SRE</sub> / κ<sub>SRD</sub>** | 4.02% / +0.0028 | 4.02% / +0.0028 *(0 broken sym.)* |
| **Discovery F1 ↑** | **0.9222** | **0.9031** |
| **Discovery DAF ↑** | 6.192 | 5.556 |
| **Precision / Recall / Accuracy ↑** | 94.26% / 90.26% / 97.68% | 92.30% / 88.41% / 96.85% |
| **Discovery MAE ↓** *(eV/atom)* | 0.0204 | 0.0203 |
| **Discovery RMSE ↓** *(eV/atom)* | 0.0709 | 0.0708 |
| **Discovery R² ↑** | **0.8521** | **0.8456** |
| **Geo Opt RMSD AUC ↑** *(moyopy 0.22.0)* | **0.7415** *(0 FIRE steps)* | **0.7415** |
| **Symmetry Match (Σ = 10⁻² / 10⁻⁵) ↑** | **81.35%** / 45.24% | **81.35%** / 45.24% |

$$
\mathrm{CPS} = 0.5 \cdot F_1 + 0.1 \cdot \text{RMSD-AUC} + 0.4 \cdot \left(1 - \frac{\kappa_{\mathrm{SRME}}}{2}\right)
$$

- **Audited Official JSON Artifacts**: [`results/`](results/) (WBM discovery, geometry optimization, PhononDB-103, homonuclear diatomics, 20 ps NVT MD, and WBM training-overlap audit)

### Official Shared-Runner `EFS_G` Benchmarks (`AtomicFlowCalculator`, Same Single Checkpoint)

Evaluated directly with the official upstream `matbench-discovery` v1.4.0 shared runners (`scripts/run_diatomics.py`, `scripts/run_md.py` + `scripts/evals/md.py`, and `scripts/run_phonons.py`) backed by [`AtomicFlowCalculator`](prophet_flow/calculator.py) (`targets: EFS_G`, 0 teacher calls):

| Shared-Runner Benchmark | Coverage / Completion | Key Official Metrics (`matbench-discovery 1.4.0`) | Audited Summary |
| :--- | :---: | :--- | :--- |
| **Phonons (`PhononDB-103`)** | **103 / 103** *(0 failed, 0 imaginary)* | κ<sub>SRME</sub> = **0.0876**, κ<sub>SRE</sub> = 4.02%, κ<sub>SRD</sub> = +0.0028, W₁ = 0.0300 THz | [`official_phonondb103_summary.json`](results/official_phonondb103_summary.json) |
| **Molecular Dynamics (20 ps NVT, DynaMat v1.0)** | **8 / 8** *(all 20,000 fs, 0 blow-ups)* | RDF err = **2.5127**, ADF err = **1.0737**, vDOS err = **5.0074**, P<sub>MAE</sub> = **0.1823 GPa**, P<sub>W1</sub> = 0.1966 GPa, P<sub>err</sub> = 26.58% | [`official_md_summary.json`](results/official_md_summary.json) |
| **Homonuclear Diatomics (H–U)** | **87 / 87** supported *(81 / 81 eligible ω<sub>vib</sub>, 0 failed)* | E<sub>MAE</sub> = **0.2650 eV**, F<sub>MAE</sub> = **0.5324 eV/Å**, r<sub>0</sub> err = **0.1486 Å**, ω<sub>vib</sub> err = **42.38 cm⁻¹**, tortuosity = 1.182, F–E mismatch = **0.0044** | [`official_diatomics_summary.json`](results/official_diatomics_summary.json) |

*(Note: AtomicFlow-F supports the standard 89 elements H–Bi and Ac–Pu; radioactive Z = 84–88 [Po, At, Rn, Fr, Ra] are unsupported and excluded cleanly by the diatomics runner, leaving 87 / 87 supported curves and 81 / 81 eligible PBE vibrational-frequency curves. For PhononDB-103, the full 103-crystal sweep in [`results/official_phonondb103_run_info.json`](results/official_phonondb103_run_info.json) was executed on the standalone Stage-1 PES file `l1_healed_10l_pes.pt` [`SHA-256 = 38a1ee39...db1`]; all 556 tensors of its 10-layer conservative PES `pes_state_dict` [`SHA-256 = c405754d...e5fa`, locked core trunk `98aee694...885c`] are **0-ULP bit-identical** [`max_abs_diff = 0.0`] to the PES inside unified `autonomous_champion.pt` [`SHA-256 = acc46b2b...aa9b`], and `scripts/run_phonons.py --dry-run` was verified directly on `autonomous_champion.pt`.)*

---

## Architecture & Four-Stage Progressive Parent-Model Distillation

![Four-Stage Progressive Parent-Model Distillation and Three-Mode Unified Deployment](assets/Fig_FourStage_Progressive_Distillation.png)

*Figure note (Panel d): On **PhononDB-103**, `+ Supercell` (`0.093`, exact `0.0927`, **AtomicFlow-F**) shows the flow-only 0-FIRE pre-relaxation ablation (`E+F only` `0.105` → `+ Primitive` `0.098` → `+ Supercell` `0.093`), whereas `+ Self-FIRE` (`0.088`, exact **`0.0876`**) is the standard official `matbench-discovery` `scripts/run_phonons.py` protocol (ASE `FrechetCellFilter + FIRE` unit-cell relaxation with `AtomicFlowCalculator` prior to `0.03 Å` supercell displacements; dashed reference `Parent` = `0.065`). On **WBM** (right), **`2+3` (`0-FIRE`, MAE = 20.4 meV/at., F1 = 0.922)** is the sole Matbench Discovery WBM submission; `+FIRE` (`17.8 meV/at.`, `0.931`) is an optional non-submitted ablation.*

Unlike standard single-stage MLIP or direct-flow training, **AtomicFlow / AtomicFlow-F** is trained via a **four-stage progressive parent-model distillation pipeline** (*Energy-First* hierarchy; zero runtime teacher weights or calls):

1. **Stage 1 (`L0 + L1`, 34,000 steps: `10k + 12k + 12k`) — Reduced-Rank `0e` SVD & Supercell 5-Point Anharmonic Curvature Distillation**:
   - Initializes a continuous 10-layer O(3)-equivariant backbone from `Prophet-OAME-MBD` via layer-ordered reduced-rank SVD (`r = 176 / 128`) across **58 pure-`0e` scalar matrices** while keeping all **90 O(3)-equivariant operators uncompressed**.
   - Co-samples 40% near-equilibrium `MPtrj` DFT frames (`Pass A`: FP64 scalar energy, zero-bias & `2.4 meV/atom` off-equilibrium underestimation guard) with `(2, 2, 2)` / `(2, 2, 1)` supercell antipodal 5-point `(0, ±δ, ±2δ)` Richardson quintets (`Pass B`: eliminating primitive $`Fm\bar{3}m`$ inversion aliasing to supervise `FC2 + FC3 + FC4` and elastic stiffness $`C_{ijkl}`$), combined via **FP64 PCGrad** orthogonal gradient projection (`phonon F cosine = 0.9859`, `E MAE = 1.17 meV/atom` vs. parent).
2. **Stage 2 (`L2`, 0 steps — Permanent Bit-Exact Freeze)**:
   - Permanently freezes the calibrated conservative energy functional $`E_{\phi^*}`$ (`SHA-256 = 98aee694...885c`, fixed-geometry validation `E MAE = 1.15 meV/atom`) and exposes **6 shared layers (`[0, 2, 4, 6, 7, 8]`, `312` directly shared tensors)** so subsequent flow training cannot perturb energy or anharmonic phonon fidelity.
3. **Stage 3 (`L3`, 6,000 steps) — Coarse Macro Quotient-Manifold Flow (`K = 2`)**:
   - Trains Schur-equivariant multiplicity-space LoRA adapters atop frozen $`\phi^*`$ for nonlinear global basin entry on $`\mathcal{M}_N = (\mathbb{T}^{3N}/\mathbb{T}^3)\times\mathrm{Sym}^+(3)`$, combining dual-basin geodesic splicing, intermediate representation alignment (`REPA` `2→4, 4→8`), velocity/thermodynamic distillation, semigroup shortcut $`\alpha_{1\oplus 2}`$, and short-bond Pauli/EOS barriers (`N = 2,560` validation `RMSD: 64.4 → 56.2 mÅ`).
4. **Stage 4 (`L4`, 10,000 steps) — Anisotropic SPD Riemannian Micro-Refinement (`K = 3`)**:
   - Trains 3-pass Riemannian micro-evolution (`α_k ∈ {1/3, 1/2, 1}`) inside the 16 mÅ O(3) DFT reconciliation tube using pre-distilled differentiation-free $`\hat{\mathbf{F}}_k, \hat{\boldsymbol{\sigma}}_k`$, $`\mathrm{Sym}^+(3)`$ node inverse stiffness $`\mathbf{M}_i^{-1}`$, $`\mathrm{Sym}^+(6)`$ Kelvin/Mandel crystal compliance $`\mathbf{S}_6`$, and neural Barzilai–Borwein secant memory $`\mathcal{H}_{k-1}`$ (`N = 4,066` validation `RMSD = 53.2 mÅ`, `6/6` candidates improved).
   - Exports a single self-contained unified checkpoint (`0` teacher calls) supporting three evaluation modes: energy-only **`AtomicFlow`** (`0-FIRE`, $`E_{\phi^*}`$ only), primary **`AtomicFlow-F`** (`0-FIRE` direct WBM relaxation + analytical supercell $`-\nabla E_{\phi^*}`$), and exploratory **`AtomicFlow-F (Self-FIRE)`** (post-flow internal $`-\nabla E_{\phi^*}`$ FIRE refinement).

| Property | Specification |
| :--- | :--- |
| **Model Identity** | AtomicFlow-F (Standard V5.3c single checkpoint) |
| **Deduplicated Parameters** | 62,248,732 (< 62,296,064 ceiling; 312 zero-copy shared trunk pointers) |
| **Shared Energy & Force Trunk** | 10-layer O(3)-equivariant `Seq-ASVD` conservative PES (0-ULP locked) |
| **Flow Adapters** | Macro Quotient-Manifold Flow (K = 2) + SPD Riemannian Micro Flow (K = 3) |
| **Zero-Teacher Firewall** | `ZeroTeacherFirewall(strict=True)` — 0 teacher weights, 0 teacher calls |
| **Training Data Leakage Audit** | **0 WBM formula or prototype hits** across all `771,907` non-MPtrj & synthetic records (`699,767` Alexandria/sAlex/OMat24 + `6,928` non-MPtrj MP + `65,212` transmuted init/relaxed); the remaining `300,445` records (`771,907 + 300,445 = 1,072,352`) are standard public `MPtrj`, within which all `109,041` static MPtrj DFT equilibria (`20,215` formula-matching polymorphs) have **0 WBM prototype hits**; 0% PhononDB-103 supercell force/κ labels (see [`docs/DATASETS.md`](docs/DATASETS.md) & [`results/wbm_overlap_audit_manifest.json`](results/wbm_overlap_audit_manifest.json)) |
| **Matbench Discovery Disclosure** | `test_set_informed: [discovery, phonons]` (0 WBM formula/prototype hits across all `771,907` non-MPtrj/synthetic records; 0 WBM prototype hits across all `109,041` static MPtrj equilibria; 0% PhononDB-103 supercell force/κ labels; cross-generation diagnostics on WBM & PhononDB-103 informed V3.6/V5.3 loss design & L1a→L1c trunk progression; see [`docs/DATASETS.md`](docs/DATASETS.md)) |
| **Locked Trunk SHA-256** | `98aee6948f9f6d8739ac9e9852b89a08170df06d4c25eebeea4414589ca1885c` |
| **Checkpoint SHA-256 (Full)** | `acc46b2b81800ad85eeda98c9a098673f84081d588c2d2208459809dc6a3aa9b` (238 MB) |

---

## Datasets, Parent Trajectory Construction & Dual-Basin DFT Splicing

![Parent-Model Off-Equilibrium Trajectory Construction and Geodesic Dual-Basin DFT Tail Splicing](assets/Fig_Trajectory_DualBasin_Construction.png)

**Upstream Teacher Lineage & Off-Equilibrium Trajectory Construction**: The shared 10-layer trunk initializes from the public [Prophet-OAME-MBD](https://github.com/kairos-materials/prophet) backbone (pretrained on `MPtrj`, `OMat24`, `sAlex`, and WBM-filtered `ELEMENTA`). To teach global off-equilibrium vector fields without surrogate equilibrium drift:
1. **Off-Equilibrium Perturbation & Quotient Unwrapping (Panel a)**: Clean non-WBM training seeds undergo inverse climbing, `300–1000 K` thermal rattling (`60.8k` active `omat24_train_spliced` trajectories: `34.4k` OMat24 rattled + `26.3k` sAlex-val rattled), and `k = 1..5` cross-prototype elemental substitutions (`65.2k` trajectories), relaxed offline under parent $`-\nabla E_{\mathrm{ref}}`$ and unwrapped continuously onto the quotient manifold $`\mathcal{M}_N`$.
2. **Geodesic Dual-Basin DFT Tail Splicing (Panel b)**: Because surrogate potentials exhibit a systematic equilibrium offset relative to PBE-DFT (`+13.2 meV/atom` median relaxation excess, `0.70 GPa` residual stress), we pair the teacher stream ($`\mathcal{I}_{\mathrm{teach}} \to G_{\mathrm{ref}}^*`$, `136k`) with a geodesically tail-spliced DFT stream ($`\mathcal{I}_{\mathrm{DFT}}`$, `72.8k`) that replaces terminal frames ($`\tau = 1`$) on $`\mathcal{M}_N`$ with polar-aligned DFT minima $`(\mathbf{X}_{\mathrm{DFT}}^*, \mathbf{L}_0\mathbf{U}_{\mathrm{DFT}}^*)`$ inside an O(3)-equivariant 16 mÅ reconciliation tube, reinforced by `864k` static/MPtrj DFT anchors (Panels c, d: `5.6 mÅ` matched DFT RMSD and `-0.07 meV/atom` MACE basin shift vs. `11.0 mÅ` and `-4.24 meV/atom` for 500-step MACE FIRE across `N = 2,048` WBM crystals).

**Student Training Corpus**: Across all **8 curated disk training pools** (`1,072,352` active records after runtime leakage filtering), folding every multi-view perturbation, trajectory snapshot, and multi-element transmutation back to its unique DFT parent ID yields **725,317 unique public DFT parent crystals** (**126,508** Materials Project + **598,809** Alexandria/sAlex):

| Pool Category | Pools | Active Records | Unique Parent Crystals | Role |
| :--- | :---: | ---: | ---: | :--- |
| **Offline Teacher Trajectories** | 5 LMDBs | 208,788 | 136,776 | Inverse-climbing, OMat24-spliced, DFT tail & transmuted trajectories |
| **Static DFT Equilibria** | 2 LMDBs | 703,614 | 703,614 | MP + Alexandria / sAlex equilibrium anchors (online strain/sublattice noise) |
| **L1 MPtrj DFT Calibration Pool** | 1 `.pt` | 159,950 *(102,449 near-eq)* | 76,943 *(61,754 near-eq)* | L1 5-point supercell anharmonic `E + F` PES training |
| **Deduplicated 8-Pool Union** | **8 Pools** | **1,072,352** | **725,317** | **0 WBM hits on all 771,907 non-MPtrj/synthetic records; 115 runtime exclusions** |

**Synthetic Element-Transmuted Trajectories (`65,212` Active)**: Included within the offline trajectory pools are **65,212** synthetic element-transmuted trajectories (`k = 1..5` counts `3,875 / 17,360 / 22,810 / 14,764 / 6,403`), seeded strictly from clean non-WBM **train-only** equilibrium crystals (**50,485** from Alexandria `agm*` and **14,727** from Materials Project `mp-*`, `57,233` unique seeds) via first-principles periodic-table chemical similarity groups (zero WBM formulas or structures used) across two generators:
- **`k = 1` (`3,875` trajectories in `tier2_train_combined`)**: [`generate_hard_regime_trajectories.py`](scripts/data_prep/generate_hard_regime_trajectories.py) (`climb_mode = 5`), seeded from `tier1_100k/anchors` (train split) via full/half-site single-species substitution with hard-regime strain/shock (`±8–22%` / `0.38–0.88 Å`), offline `BatchedProphetFIRE`, pre-FIRE `HardRegimeSplitGuard`, and post-FIRE `WBMLeakageFirewall`.
- **`k = 2..5` (`20,322` in `v27_multi_transmute` + `41,015` in `v40_p3_multi_transmute` = `61,337`)**: [`build_multi_element_transmute.py`](scripts/data_prep/build_multi_element_transmute.py), seeded from `full_mpa_static_train` + `tier1_100k/lmdb_train` via multi-element substitution & superlattice site-splitting with mild shear/jitter (`0.02–0.08` / `0.06–0.22 Å`), offline `BatchedProphetFIRE`, and 3-stage generation-time `WBMLeakageFirewall`.
- Post-hoc independent verification across all **65,212** trajectories confirms **0 WBM formula or prototype hits** on both initial and relaxed structures.

**Published Overlap Filter & Complete Training Structure Lists**:
- **Overlap filter & data-prep code**: [`prophet_flow/data/leakage_firewall.py`](prophet_flow/data/leakage_firewall.py) and [`scripts/data_prep/`](scripts/data_prep/) (all pool builders, transmutation generators, manifest exporter, and independent WBM overlap verifier).
- **Training structure manifests, transmuted archive & shared-runner outputs** (hosted on [GitHub Releases `v1.0.0`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/v1.0.0); full checksums in [`results/RELEASE_SHA256SUMS.txt`](results/RELEASE_SHA256SUMS.txt), audit report in [`results/wbm_overlap_audit_manifest.json`](results/wbm_overlap_audit_manifest.json)): [`training_structures_manifest.tsv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/training_structures_manifest.tsv.gz) (`1,072,352` active records), [`unique_parent_crystals_725317.tsv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/unique_parent_crystals_725317.tsv.gz) (`725,317` unique DFT parent IDs), [`transmuted_structures_65212.jsonl.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/transmuted_structures_65212.jsonl.gz) (all `65,212` initial + relaxed transmuted crystal structures), [`2026-12-22-diatomics.json.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/2026-12-22-diatomics.json.gz), and [`2026-12-22-md-metrics.csv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/2026-12-22-md-metrics.csv.gz).

See [`docs/DATASETS.md`](docs/DATASETS.md) for the complete 8-pool breakdown, transmutation provenance, granular `2026-11-19` `moyopy 0.22.0` WBM overlap table, and independent verification commands.

> [!NOTE]
> **Data Overlap Audit vs. `test_set_informed` Disclosure**: Zero WBM reduced formulas or prototypes appear across all `771,907` non-MPtrj and synthetic transmuted training records. The remaining `300,445` records (`771,907 + 300,445 = 1,072,352`) are strictly from the standard permitted `MPtrj` dataset, within which all `109,041` static MPtrj DFT equilibria (`20,215` polymorph formula candidates) have `0` WBM prototype hits (see [`docs/DATASETS.md`](docs/DATASETS.md) for exact frame-level `moyopy 0.22.0` counts on the remaining `191,404` MPtrj L1/trajectory records). Zero PhononDB-103 supercell force/κ labels enter training. Because aggregate error diagnostics from earlier development generations (including V3.5/V3.6 WBM evaluations and V5.2 anharmonic errors on polar rocksalts) informed subsequent architecture/loss design and L1a→L1c trunk progression, Matbench Discovery submissions transparently declare `test_set_informed: [discovery, phonons]`.

---

## Inference & Evaluation Quickstart

### Installation

```bash
git clone https://github.com/SuthPhy2Ai/AtomicFlow-F.git
cd AtomicFlow-F
pip install -r requirements.txt && pip install --no-deps --no-build-isolation -e .
# Or install directly as a self-contained wheel (no repo checkout or PYTHONPATH required):
# pip install "atomicflow-f @ git+https://github.com/SuthPhy2Ai/AtomicFlow-F.git"
# Optional (recommended on NVIDIA GPUs for ~3-5x faster fused equivariant kernels):
# pip install openequivariance
```

Download the standalone `autonomous_champion.pt` (238 MB, CC-BY-4.0) checkpoint from [GitHub Releases (`v1.0.0`)](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/v1.0.0) into `./checkpoints/`:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/autonomous_champion.pt \
  https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/autonomous_champion.pt
echo "acc46b2b81800ad85eeda98c9a098673f84081d588c2d2208459809dc6a3aa9b  checkpoints/autonomous_champion.pt" | sha256sum -c -
```

### 1. General-Purpose Crystal Inference CLI (Single File or Directory)

```bash
# Pure 5-step force-free flow relaxation + 1 terminal energy readout on any CIF / VASP / extxyz or folder
python scripts/infer_crystals.py \
  --checkpoint ./checkpoints/autonomous_champion.pt \
  --input ./my_cifs/ \
  --output-dir ./infer_out \
  --batch-size 32 --save-cifs

# Also compute exact conservative forces (-dE/dr) and virial stress on relaxed crystals
python scripts/infer_crystals.py \
  --checkpoint ./checkpoints/autonomous_champion.pt \
  --input ./my_crystal.cif \
  --output-dir ./infer_out --conservative-forces
```

For an instant zero-input test on rattled diamond Si:

```bash
python scripts/run_single_crystal_demo.py \
  --checkpoint ./checkpoints/autonomous_champion.pt \
  --device auto --conservative-forces
```

### 2. Python API: 5-Step Force-Free Flow (`AtomicFlowRelaxer`) & Conservative ASE (`AtomicFlowCalculator`)

```python
from ase.build import bulk
from atomicflow import AtomicFlowCalculator, AtomicFlowRelaxer  # alias for prophet_flow

# (A) WBM submission protocol: 5 force-free flow updates + 1 terminal single-point readout, then stop (0 FIRE)
atoms = bulk("Si", "diamond", a=5.55)
atoms.rattle(stdev=0.08, seed=2026)

with AtomicFlowRelaxer("./checkpoints/autonomous_champion.pt", device="auto") as relaxer:
    res = relaxer.relax_atoms(atoms, compute_conservative_forces=True)
    # res.n_steps == 5, res.converged is None, res.teacher_fire_steps == 0
    # res.conservative_forces_eV_A is a single-point readout on the final frame (never updates geometry)
    relaxed_atoms, energy_eV = res.relaxed_atoms, res.energy_eV

# (B) Unified conservative EFS_G ASE calculator (Phonons, MD, Diatomics)
with AtomicFlowCalculator(
    checkpoint_path="./checkpoints/autonomous_champion.pt",
    device="auto",
) as calc:
    eq_atoms = bulk("Si", "diamond", a=5.43)
    eq_atoms.calc = calc
    energy_eV = eq_atoms.get_potential_energy()
    forces_eV_A = eq_atoms.get_forces()
    stress_voigt = eq_atoms.get_stress()
```

### 3. Official Matbench Discovery (>= 1.4.0) Evaluation

```bash
# Step 1: Full 256,963 WBM pure 5-step force-free flow + terminal readout (0 FIRE steps, 0 Teacher)
# (Multi-GPU: run --num-shards 2 --shard-id 0 and --shard-id 1, then run again with --merge-shards)
python scripts/eval_wbm_autonomous.py \
  --mode autonomous \
  --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./wbm_eval_out \
  --device cuda:0 --num-shards 1 --shard-id 0 --resume

# Step 2: Score Discovery (6-dec MP2020), Geo Opt (moyopy 0.22.0), Phonons & CPS
# strictly via upstream matbench-discovery >= 1.4.0 APIs
python scripts/score_official_mbd.py \
  --discovery-csv ./wbm_eval_out/wbm_predictions_merged.csv.gz \
  --geo-jsonl ./wbm_eval_out/wbm_geo_opt.jsonl.gz \
  --phonons-json ./phonons_out/2026-12-16-phonons-kappa-103.json.gz \
  --output-dir ./official_scores_out
```

For official `matbench-discovery` PhononDB-103 force-set generation (`0.03 Å` displacement, `phono3py >= 3.30.0`), pair [`prophet_flow/calculator.py`](prophet_flow/calculator.py) with [`scripts/atomicflow_phonon_adapter.py`](scripts/atomicflow_phonon_adapter.py).

---

## Reproducing Training (End-to-End Pipeline)

All training modules (`prophet_flow/losses/`, `prophet_flow/data/`), YAML configs (`configs/stage_*.yaml`), calibration scripts, DDP trainers, and unit tests are included for full reproduction of the progressive decoupled cascade (**L0 → L1a → L1b → L1c → L2 → L3 → L4**):

```bash
# Install additional training & test dependencies
pip install lmdb lz4 msgpack pyarrow matscipy torch-geometric pytest

# 1. Verify offline physics, loss & firewall unit tests
pytest -q tests/

# 2. Run a 4-step end-to-end multi-GPU smoke test across all stages
SMOKE=1 NGPU=2 bash scripts/train_atomicflow_f.sh

# 3. Full production training (2 GPUs)
NGPU=2 bash scripts/train_atomicflow_f.sh
```

See [`docs/TRAINING.md`](docs/TRAINING.md) for stage-by-stage objectives, hyperparameter configs (`configs/stage_l1a_pes.yaml`, `stage_l1b_pes.yaml`, `stage_l1c_pes.yaml`, `stage_l3_l4_flow.yaml`), VRAM/compute budgets, and single-stage launch options.

---

## Open Discussion (Non-Primary): Optional Self-PES FIRE Refinement

> [!IMPORTANT]
> **NOT USED FOR MATBENCH DISCOVERY SUBMISSION**: **AtomicFlow-F NEVER submits any force-driven relaxation (FIRE / L-BFGS) results to Matbench Discovery.** All Matbench Discovery WBM discovery and geometry optimization submissions use **exclusively the 5-step force-free flow followed by a single-point terminal readout on the final frame and immediate stop (`0` FIRE steps, `n_steps: 5`, `converged: null`)**. Because the exact same single checkpoint also provides conservative forces (**F** = −∇*E*) for Phonons, MD, and Diatomics, the post-hoc refinement study below is retained **strictly as an exploratory scientific discussion—never as a leaderboard submission**.

Warm-starting ASE `FrechetCellFilter + FIRE` (f<sub>max</sub> = 0.02 eV/Å) from the 5-step Flow structure using **only the same checkpoint's own conservative force head** (0 teacher calls) converges in **18.1 steps on average** (median 15.0 steps; 98.72% converged, **0 diverged** across all 256,963 WBM crystals):

| Mode *(Same Single 62.25M Checkpoint, 0 Teacher)* | Steps | Uniq CPS | Full CPS | Uniq F1 | Full F1 | MAE *(eV/at)* | RMSD AUC | Σ = 10⁻² / 10⁻⁵ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Submitted Primary: Pure Flow + Terminal Readout (0-FIRE)** | 5 flow + 1 readout | **0.9177** | **0.9082** | 0.9222 | 0.9031 | 0.0204 | 0.7415 | 81.35% / 45.24% |
| *Exploratory Only (NOT Submitted): Flow + Self-PES FIRE* | +18.1 FIRE | *0.9291* | *0.9198* | *0.9311* | *0.9125* | *0.0178* | *0.8107* | *81.49% / 50.92%* |

Details and reproduction scripts are isolated under [`scripts/optional_discussion/`](scripts/optional_discussion/) and [`results/optional_discussion_self_fire/`](results/optional_discussion_self_fire/).

---

## Repository Structure

```text
AtomicFlow-F/
├── assets/                        # High-resolution 4-stage distillation & dual-basin trajectory figures
├── atomicflow/                    # Top-level alias package (`from atomicflow import AtomicFlowCalculator, AtomicFlowRelaxer`)
├── configs/                       # Stage L1a / L1b / L1c / L3-L4 training YAML configs (`stage_*.yaml`)
├── docs/
│   ├── DATASETS.md                # Full 8-pool dataset provenance, schema & triple zero-leakage audit
│   └── TRAINING.md                # End-to-end L0 -> L4 training reproduction guide
├── prophet_flow/                  # Core models, losses, data/firewall, manifold, AtomicFlowCalculator, AtomicFlowRelaxer
│   └── _vendor/prophet/           # Minimal MIT-licensed equivariant primitives (packaged in wheel)
├── scripts/
│   ├── data_prep/                 # Pool builders, k=1..5 transmutation generators, manifest exporter & WBM overlap auditor
│   ├── _stages/                   # Internal stage helper modules imported by `train_cascade.py`
│   ├── infer_crystals.py          # General-purpose single/batch CIF/VASP/extxyz inference CLI
│   ├── run_single_crystal_demo.py # Zero-input rattled-Si quick demo
│   ├── eval_wbm_autonomous.py     # Full 256,963 WBM pure 0-FIRE inference
│   ├── eval_phonondb103_autonomous.py
│   ├── score_official_mbd.py      # Official matbench-discovery >= 1.4.0 scorer
│   ├── atomicflow_phonon_adapter.py
│   ├── train_atomicflow_f.sh      # End-to-end L0 -> L4 training launcher (with SMOKE=1)
│   ├── prepare_mptrj_calibration.py
│   ├── calibrate_asvd_trunk.py
│   ├── train_cascade.py           # Unified DDP L1/L3/L4 trainer
│   └── optional_discussion/       # Non-primary Flow warm-start + self-PES FIRE discussion
├── tests/                         # Offline physics, 5-pt anharmonic loss, ASVD & integrity tests
└── results/                       # Audited official JSON summaries & Release SHA-256 manifest
```

---

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Jie Xiong, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code under [MIT](LICENSE); model checkpoint under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives under MIT ([`prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY`](prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY)).
