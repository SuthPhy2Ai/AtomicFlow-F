# AtomicFlow-F

**Quotient-Manifold Riemannian Flow with a Conservative Energy & Force (E + F) Trunk**

[![Preprint](https://img.shields.io/static/v1?label=Preprint&message=v1%20PDF&color=7c3aed)](https://suthphy2ai.github.io/AtomicFlow-F/paper/v1.pdf)
[![Model](https://img.shields.io/static/v1?label=Model&message=V5.3c%20E%2BF&color=2563eb)](#architecture--four-stage-progressive-parent-model-distillation)
[![Parameters](https://img.shields.io/static/v1?label=Params&message=62.25M&color=10b981)](#architecture--four-stage-progressive-parent-model-distillation)
[![Primary CPS](https://img.shields.io/static/v1?label=Flow%20%2B%20FIRE%20CPS&message=0.92905&color=059669)](#matbench-discovery-results)
[![Phonons](https://img.shields.io/static/v1?label=PhononDB-103%20%CE%BA_SRME&message=0.0876&color=f59e0b)](#matbench-discovery-results)
[![License](https://img.shields.io/static/v1?label=License&message=MIT%20%2F%20CC-BY-4.0&color=64748b)](#authors--license)

**AtomicFlow-F** (where `-F` denotes **Full**) is the full unified **Energy + Conservative Force/Stress** (`targets: EFS_G`) release of **AtomicFlow** (`V5.3c`, 62.25M unique parameters; no external teacher calls at inference), pairing 5-pass force-free crystal relaxation with the complete conservative PES derivative interface (in contrast to energy-only `AtomicFlow`). A single frozen 10-layer O(3)-equivariant `Seq-ASVD` potential energy surface (PES) trunk is shared zero-copy with two lightweight geometric flow adapters.

![AtomicFlow-F Force-Free Quotient-Manifold Flow and Shared Conservative E+F Architecture](assets/Fig_ForceFree_Paradigm.png)

*Unified `62.25M` architecture: a frozen 10-layer O(3)-equivariant `Seq-ASVD` conservative PES trunk (`6` of `10` layers shared zero-copy, `58` scalar `0e` SVD blocks) drives both 5-pass force-free quotient-manifold relaxation (Macro `K = 2` + SPD Riemannian Micro `K = 3` → `1` terminal energy readout) and exact conservative forces (`F = -∇E`) and virial stress (`σ`) for anharmonic phonons, MD, and diatomics.*

- **WBM discovery and geometry optimization** use five force-free flow updates followed by ASE FIRE with the same model’s conservative forces and stress. The primary result for [PR #434](https://github.com/janosh/matbench-discovery/pull/434) has unique-prototype F1 **0.931061** and local CPS **0.92905**. The five-step flow-only result remains the baseline.
- **Unified Conservative `EFS_G` Interface (`AtomicFlowCalculator`)**: Exposes exact conservative forces (**F** = −∇*E*) and Born-Huang virial stress (**σ**) from the same checkpoint via ASE [`AtomicFlowCalculator`](prophet_flow/calculator.py) for force-based benchmarks (**Phonons** — PhononDB-103 κ<sub>SRME</sub> = **0.0876**, **0 / 103** imaginary modes — **MD**, and **Diatomics**).
- **Manuscript (Preprint v1)**: *Force-free crystal relaxation and conservative lattice dynamics via geometric deep learning* — [Main PDF (`v1.pdf`)](https://suthphy2ai.github.io/AtomicFlow-F/paper/v1.pdf) · [Supplementary Data (`v1_supplementary.pdf`)](https://suthphy2ai.github.io/AtomicFlow-F/paper/v1_supplementary.pdf) · [All Versions (`paper/`)](paper/README.md).

---

## Architecture & Four-Stage Progressive Parent-Model Distillation

![Four-Stage Progressive Parent-Model Distillation and Three-Mode Unified Deployment](assets/Fig_FourStage_Progressive_Distillation.png)

*Figure note (Panel d): On **PhononDB-103**, `+ Supercell` (`0.093`, exact `0.0927`, **AtomicFlow-F**) shows the flow-only 0-FIRE pre-relaxation ablation (`E+F only` `0.105` → `+ Primitive` `0.098` → `+ Supercell` `0.093`), whereas `+ Self-FIRE` (`0.088`, exact **`0.0876`**) is the standard official `matbench-discovery` `scripts/run_phonons.py` protocol (ASE `FrechetCellFilter + FIRE` unit-cell relaxation with `AtomicFlowCalculator` prior to `0.03 Å` supercell displacements; dashed reference `Parent` = `0.065`). On **WBM** (right), **`2+3` (`0-FIRE`, MAE = 20.4 meV/at., F1 = 0.922)** is the pure force-free five-step baseline (**AtomicFlow / AtomicFlow-F**), and **`+FIRE` (`17.8 meV/at.`, `0.931`, **AtomicFlow-F [Self-FIRE]**)** adds post-flow internal ASE FIRE refinement on the same frozen trunk ([PR #434](https://github.com/janosh/matbench-discovery/pull/434)).*

Unlike standard single-stage MLIP or direct-flow training, **AtomicFlow / AtomicFlow-F** is trained via a **four-stage progressive parent-model distillation pipeline** (*Energy-First* hierarchy):

1. **Stage 1 (`L0 + L1`, 34,000 steps: `10k + 12k + 12k`) — Reduced-Rank `0e` SVD & Supercell 5-Point Anharmonic Curvature Distillation**:
   - Initializes a continuous 10-layer O(3)-equivariant backbone from `Prophet-OAME-MBD` via layer-ordered reduced-rank SVD (`r = 176 / 128`) across **58 pure-`0e` scalar matrices** while keeping all **90 O(3)-equivariant operators uncompressed**.
   - Co-samples 40% near-equilibrium `MPtrj` DFT frames (`Pass A`: FP64 scalar energy, zero-bias & `2.4 meV/atom` off-equilibrium underestimation guard) with `(2, 2, 2)` / `(2, 2, 1)` supercell antipodal 5-point `(0, ±δ, ±2δ)` Richardson quintets (`Pass B`: eliminating primitive $`Fm\bar{3}m`$ inversion aliasing to supervise `FC2 + FC3 + FC4` and elastic stiffness $`C_{ijkl}`$), combined via **FP64 PCGrad** orthogonal gradient projection (`phonon F cosine = 0.9859`, `E MAE = 1.17 meV/atom` vs. parent).
2. **Stage 2 (`L2`, Permanent Freeze & Sharing)**:
   - Permanently freezes the calibrated conservative energy functional $`E_{\phi^*}`$ (fixed-geometry validation `E MAE = 1.15 meV/atom`) and exposes **6 shared layers (`[0, 2, 4, 6, 7, 8]`, `312` directly shared tensors)** so subsequent flow training cannot perturb energy or anharmonic phonon fidelity.
3. **Stage 3 (`L3`, 6,000 steps) — Coarse Macro Quotient-Manifold Flow (`K = 2`)**:
   - Trains Schur-equivariant multiplicity-space LoRA adapters atop frozen $`\phi^*`$ for nonlinear global basin entry on $`\mathcal{M}_N = (\mathbb{T}^{3N}/\mathbb{T}^3)\times\mathrm{Sym}^+(3)`$, combining dual-basin geodesic splicing, intermediate representation alignment (`REPA` `2→4, 4→8`), velocity/thermodynamic distillation, semigroup shortcut $`\alpha_{1\oplus 2}`$, and short-bond Pauli/EOS barriers (`N = 2,560` validation `RMSD: 64.4 → 56.2 mÅ`).
4. **Stage 4 (`L4`, 10,000 steps) — Anisotropic SPD Riemannian Micro-Refinement (`K = 3`)**:
   - Trains 3-pass Riemannian micro-evolution (`α_k ∈ {1/3, 1/2, 1}`) inside the 16 mÅ O(3) DFT reconciliation tube using pre-distilled differentiation-free $`\hat{\mathbf{F}}_k, \hat{\boldsymbol{\sigma}}_k`$, $`\mathrm{Sym}^+(3)`$ node inverse stiffness $`\mathbf{M}_i^{-1}`$, $`\mathrm{Sym}^+(6)`$ Kelvin/Mandel crystal compliance $`\mathbf{S}_6`$, and neural Barzilai–Borwein secant memory $`\mathcal{H}_{k-1}`$ (`N = 4,066` validation `RMSD = 53.2 mÅ`, `6/6` candidates improved).
   - Exports a single unified checkpoint supporting three evaluation modes: energy-only **`AtomicFlow`** ($`E_{\phi^*}(\hat{G}^*)`$), **`AtomicFlow-F`** (force-free relaxation + conservative $`-\nabla E_{\phi^*}`$), and **`AtomicFlow-F (Self-FIRE)`** (post-flow internal $`-\nabla E_{\phi^*}`$ refinement).

| Property | Specification |
| :--- | :--- |
| **Model Identity** | AtomicFlow-F (`-F` = *Full*; `V5.3c` unified checkpoint) |
| **Deduplicated Parameters** | 62,248,732 (< 62,296,064 ceiling; 312 zero-copy shared trunk pointers) |
| **Shared Energy & Force Trunk** | 10-layer O(3)-equivariant `Seq-ASVD` conservative PES (frozen after Stage 2) |
| **Flow Adapters** | Macro Quotient-Manifold Flow (`K = 2`) + SPD Riemannian Micro Flow (`K = 3`) |
| **Inference Isolation** | `ZeroTeacherFirewall(strict=True)` — standalone checkpoint, no external teacher calls |
| **Matbench Discovery Disclosure** | `test_set_informed` covers `discovery`, `geo_opt` and `phonons` (see [`docs/DATASETS.md`](docs/DATASETS.md) & [`results/wbm_overlap_audit_manifest.json`](results/wbm_overlap_audit_manifest.json)) |
| **Checkpoint SHA-256** | `acc46b2b81800ad85eeda98c9a098673f84081d588c2d2208459809dc6a3aa9b` (238 MB; locked trunk `98aee694...885c`) |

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
| **Deduplicated 8-Pool Union** | **8 Pools** | **1,072,352** | **725,317** | **126,508 MP + 598,809 Alexandria/sAlex (115 runtime exclusions)** |

**Synthetic Element-Transmuted Trajectories (`65,212` Active)**: Included within the offline trajectory pools are **65,212** synthetic element-transmuted trajectories (`k = 1..5` counts `3,875 / 17,360 / 22,810 / 14,764 / 6,403`), seeded from clean train-only equilibrium crystals (**50,485** Alexandria `agm*` and **14,727** Materials Project `mp-*`, `57,233` unique seeds) via periodic-table chemical similarity groups:
- **`k = 1` (`3,875` trajectories in `tier2_train_combined`)**: [`generate_hard_regime_trajectories.py`](scripts/data_prep/generate_hard_regime_trajectories.py) (`climb_mode = 5`), single-species substitution with hard-regime strain/shock (`±8–22%` / `0.38–0.88 Å`) and offline `BatchedProphetFIRE`.
- **`k = 2..5` (`61,337` in `v27_multi_transmute` + `v40_p3_multi_transmute`)**: [`build_multi_element_transmute.py`](scripts/data_prep/build_multi_element_transmute.py), multi-element substitution & superlattice site-splitting (`0.02–0.08` shear / `0.06–0.22 Å` jitter) with offline `BatchedProphetFIRE`.

**Published Overlap Filter & Training Structure Lists**:
- **Filter & data-prep code**: [`prophet_flow/data/leakage_firewall.py`](prophet_flow/data/leakage_firewall.py) and [`scripts/data_prep/`](scripts/data_prep/).
- **Manifests & shared-runner outputs** ([GitHub Releases `v1.0.0`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/v1.0.0); checksums in [`results/RELEASE_SHA256SUMS.txt`](results/RELEASE_SHA256SUMS.txt), audit report in [`results/wbm_overlap_audit_manifest.json`](results/wbm_overlap_audit_manifest.json)): [`training_structures_manifest.tsv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/training_structures_manifest.tsv.gz) (`1,072,352` records), [`unique_parent_crystals_725317.tsv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/unique_parent_crystals_725317.tsv.gz) (`725,317` parents), [`transmuted_structures_65212.jsonl.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/transmuted_structures_65212.jsonl.gz) (`65,212` transmuted structures), [`2026-12-22-diatomics.json.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/2026-12-22-diatomics.json.gz), and [`2026-12-22-md-metrics.csv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/2026-12-22-md-metrics.csv.gz).

See [`docs/DATASETS.md`](docs/DATASETS.md) for the complete 8-pool breakdown, WBM overlap screening audit (`0` hits across all `771,907` non-MPtrj/synthetic records and `109,041` static MPtrj equilibria), and `test_set_informed` protocol details.

---

## Matbench Discovery Results

### Primary submission for Matbench Discovery

[PR #434](https://github.com/janosh/matbench-discovery/pull/434) covers all five tasks. Full prediction archives and audited comparison summaries are hosted directly in this repository and its GitHub Releases: [`matbench-v5.3c-fire-1`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-fire-1) (full WBM flow + ASE FIRE discovery and geometry optimization), [`matbench-v5.3c-1`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-1) (five-step force-free WBM baseline, PhononDB-103, and homonuclear diatomics), [`v1.0.0`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/v1.0.0) (standalone V5.3c `autonomous_champion.pt` checkpoint, training manifests, and 20 ps NVT MD metrics), and [`results/`](results/) (side-by-side pure-flow and [`optional_discussion_self_fire/`](results/optional_discussion_self_fire/) comparison reports).

The [FIRE release](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-fire-1) uses the full 17 December WBM evaluation. Two macro and three micro updates predict the lattice and coordinates without forces. ASE FIRE then refines both through `FrechetCellFilter` using the same checkpoint. Comparing the WBM results informed this choice. No teacher participates in inference.

| Metric | Flow + FIRE | [Five-step baseline](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-1) |
| --- | ---: | ---: |
| F1 on 215,488 unique prototypes | 0.931061 | 0.922339 |
| F1 on 256,963 WBM structures | 0.912485 | 0.903231 |
| MAE on unique prototypes (eV/atom) | 0.017769 | 0.020331 |
| Full-set MAE (eV/atom) | 0.017547 | 0.020299 |
| Geometry RMSD AUC | 0.810708 | 0.741526 |
| Local CPS using rounded model-card metrics | **0.92905** | 0.91763 |

CPS uses unique-prototype F1, full-set geometry RMSD AUC and the shared PhononDB-103 κ-SRME of 0.0876. Scores await maintainer review. For the submitted phonon and diatomic files use the baseline release. The checkpoint and MD results are in [v1.0.0](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/v1.0.0).

$$
\mathrm{CPS} = 0.5 \cdot F_1 + 0.1 \cdot \text{RMSD-AUC} + 0.4 \cdot \left(1 - \frac{\kappa_{\mathrm{SRME}}}{2}\right)
$$

- **Audited Official JSON Artifacts**: [`results/`](results/) (WBM discovery, geometry optimization, PhononDB-103, homonuclear diatomics, 20 ps NVT MD, and WBM training-overlap audit)

### Archived software-release `EFS_G` Benchmarks (`AtomicFlowCalculator`)

The following table records the original software-release evaluations. The subsequent shared-runner results used for PR #434 are in the benchmark releases above. The original evaluations used the upstream `matbench-discovery` v1.4.0 shared runners (`scripts/run_diatomics.py`, `scripts/run_md.py` + `scripts/evals/md.py`, and `scripts/run_phonons.py`) backed by [`AtomicFlowCalculator`](prophet_flow/calculator.py) (`targets: EFS_G`):

| Shared-Runner Benchmark | Coverage / Completion | Key Official Metrics (`matbench-discovery 1.4.0`) | Audited Summary |
| :--- | :---: | :--- | :--- |
| **Phonons (`PhononDB-103`)** | **103 / 103** *(0 failed, 0 imaginary)* | κ<sub>SRME</sub> = **0.0876**, κ<sub>SRE</sub> = 4.02%, κ<sub>SRD</sub> = +0.0028, W₁ = 0.0300 THz | [`official_phonondb103_summary.json`](results/official_phonondb103_summary.json) |
| **Molecular Dynamics (20 ps NVT, DynaMat v1.0)** | **8 / 8** *(all 20,000 fs, 0 blow-ups)* | RDF err = **2.5127**, ADF err = **1.0737**, vDOS err = **5.0074**, P<sub>MAE</sub> = **0.1823 GPa**, P<sub>W1</sub> = 0.1966 GPa, P<sub>err</sub> = 26.58% | [`official_md_summary.json`](results/official_md_summary.json) |
| **Homonuclear Diatomics (H–U)** | **87 / 87** supported *(81 / 81 eligible ω<sub>vib</sub>, 0 failed)* | E<sub>MAE</sub> = **0.2650 eV**, F<sub>MAE</sub> = **0.5324 eV/Å**, r<sub>0</sub> err = **0.1486 Å**, ω<sub>vib</sub> err = **42.38 cm⁻¹**, tortuosity = 1.182, F–E mismatch = **0.0044** | [`official_diatomics_summary.json`](results/official_diatomics_summary.json) |

*(AtomicFlow-F supports 89 elements H–Bi and Ac–Pu, excluding radioactive Z = 84–88, covering 87 / 87 supported diatomics and 81 / 81 eligible PBE vibrational-frequency curves; PhononDB-103 shares the identical frozen Stage-1 conservative PES trunk inside `autonomous_champion.pt`.)*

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

# (A) WBM baseline: 5 force-free flow updates + 1 terminal single-point readout, then stop (0 FIRE)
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
    # Primary WBM path, starting from the five-step result above
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    relaxed_atoms.calc = calc
    optimizer = FIRE(FrechetCellFilter(relaxed_atoms), maxstep=0.20, logfile=None)
    converged = optimizer.run(fmax=0.02, steps=100)
    n_steps = 5 + optimizer.get_number_of_steps()
    final_energy_eV = relaxed_atoms.get_potential_energy()

    eq_atoms = bulk("Si", "diamond", a=5.43)
    eq_atoms.calc = calc
    energy_eV = eq_atoms.get_potential_energy()
    forces_eV_A = eq_atoms.get_forces()
    stress_voigt = eq_atoms.get_stress()
```

### 3. Official Matbench Discovery (>= 1.4.0) Evaluation

```bash
# Step 1: Full 256,963 WBM 5-step force-free flow + terminal readout
# (Multi-GPU: run --num-shards 2 --shard-id 0 and --shard-id 1, then run again with --merge-shards)
python scripts/eval_wbm_autonomous.py \
  --mode autonomous \
  --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./wbm_eval_out \
  --device cuda:0 --num-shards 1 --shard-id 0 --resume

# Step 2. Refine the flow outputs with the same checkpoint.
# Use an empty output directory. These four shards can run sequentially.
fire=scripts/optional_discussion/run_flow_warmstart_self_fire.py
for shard in 0 1 2 3; do
  python "$fire" --mode run_shard --out-dir ./fire_out --shard-idx "$shard" --num-shards 4 --device cuda:0 || exit 1
done
python "$fire" --mode merge_and_score_discovery --out-dir ./fire_out
python "$fire" --mode score_geo_opt --out-dir ./fire_out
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

## FIRE convergence and reproducibility

FIRE took a mean of 18.105 iterations (median 15). The maximum filtered force reached 0.02 eV/Å or lower in 253,668 structures. The remaining 3,295 reached the 100-iteration cap. Each record includes the five flow updates in its step count. The baseline has `n_steps: 5` and `converged: null`.

The original GPU run used an internal implementation. Its exact worker builds were not recorded. The public export reproduced all 256,963 six-decimal formation energies. A separate check of the first 512 frozen geometries recovered the original raw energies within 4.63 × 10⁻⁶ eV/atom. The [evaluator](scripts/optional_discussion/) and [historical summaries](results/optional_discussion_self_fire/) retain their original paths.

---

## Repository Structure

```text
AtomicFlow-F/
├── assets/                        # High-resolution paradigm overview, 4-stage distillation & dual-basin trajectory figures
├── atomicflow/                    # Top-level alias package (`from atomicflow import AtomicFlowCalculator, AtomicFlowRelaxer`)
├── configs/                       # Stage L1a / L1b / L1c / L3-L4 training YAML configs (`stage_*.yaml`)
├── docs/
│   ├── DATASETS.md                # Full 8-pool dataset provenance, schema & triple zero-leakage audit
│   └── TRAINING.md                # End-to-end L0 -> L4 training reproduction guide
├── paper/
│   ├── README.md                  # Manuscript version archive, SHA-256 checksums & BibTeX citation
│   ├── v1.pdf                     # Preprint v1 main manuscript (served at suthphy2ai.github.io/AtomicFlow-F/paper/v1.pdf)
│   └── v1_supplementary.pdf       # Preprint v1 Supplementary Data (Notes 1-8, Algorithms S1-S2, Figs. S1-S3, Tables S1-S9)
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
│   └── optional_discussion/       # Full WBM flow warm-start and FIRE evaluator
├── tests/                         # Offline physics, 5-pt anharmonic loss, ASVD & integrity tests
└── results/                       # Audited official JSON summaries & Release SHA-256 manifest
```

---

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Jie Xiong, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code under [MIT](LICENSE); model checkpoint under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives under MIT ([`prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY`](prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY)).
