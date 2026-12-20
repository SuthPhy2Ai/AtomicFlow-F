# AtomicFlow-F

**Quotient-Manifold Riemannian Flow with a Conservative Energy & Force (E + F) Trunk**

[![Model](https://img.shields.io/static/v1?label=Model&message=V5.3c%20E%2BF&color=2563eb)](#architecture)
[![Parameters](https://img.shields.io/static/v1?label=Params&message=62.25M%20%7C%200%20Teacher&color=10b981)](#architecture)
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

All metrics below are evaluated strictly with the latest official `matbench-discovery` v1.4.0 protocol (aligned through PR #418 / #426 / #431 / #435 / #437: updated MP2020 WBM summary with 6-decimal `e_form`, `pymatgen 2026.12.15`, `moyopy 0.22.0` `rmsd_auc` with 0.05 cutoff, and `phono3py 3.30.0` 0.03 Å 300 K Wigner-RTA with diffuson-floor censoring) across all **256,963 WBM** crystals and **103 / 103 PhononDB-103** structures.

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

- **Audited Official JSON Artifacts**: [`results/`](results/)

---

## Architecture

| Property | Specification |
| :--- | :--- |
| **Model Identity** | AtomicFlow-F (Standard V5.3c single checkpoint) |
| **Deduplicated Parameters** | 62,248,732 (< 62,296,064 ceiling; 312 zero-copy shared trunk pointers) |
| **Shared Energy & Force Trunk** | 10-layer O(3)-equivariant `Seq-ASVD` conservative PES (0-ULP locked) |
| **Flow Adapters** | Macro Quotient-Manifold Flow (K = 2) + SPD Riemannian Micro Flow (K = 3) |
| **Zero-Teacher Firewall** | `ZeroTeacherFirewall(strict=True)` — 0 teacher weights, 0 teacher calls |
| **Training Data Leakage Audit** | Triple zero-leakage: 0% WBM structures/labels; 0% PhononDB-103 supercell force/κ labels (103 IDs runtime-excluded; see [`docs/DATASETS.md`](docs/DATASETS.md) for 12 static MP alias cells & upstream MPtrj lineage) |
| **Matbench Discovery Disclosure** | `test_set_informed: [discovery, phonons]` (0% test data in training; cross-generation diagnostics on WBM & PhononDB-103 informed V3.6/V5.3 loss design & L1a→L1c trunk progression) |
| **Locked Trunk SHA-256** | `98aee6948f9f6d8739ac9e9852b89a08170df06d4c25eebeea4414589ca1885c` |
| **Checkpoint SHA-256 (Full)** | `acc46b2b81800ad85eeda98c9a098673f84081d588c2d2208459809dc6a3aa9b` (238 MB) |

---

## Datasets & Zero-Leakage Provenance

**Upstream Teacher Lineage**: The shared 10-layer trunk initializes from the public [Prophet-OAME-MBD](https://github.com/kairos-materials/prophet) backbone (pretrained on `MPtrj`, `OMat24`, `sAlex`, and WBM-filtered `ELEMENTA`).

**Student Training Corpus**: Across all **8 curated disk training pools** (`1,072,352` active records after runtime leakage filtering), folding every multi-view perturbation, trajectory snapshot, and multi-element transmutation back to its unique DFT parent ID yields **725,317 unique public DFT parent crystals** (**126,508** Materials Project + **598,809** Alexandria/sAlex):

| Pool Category | Pools | Active Records | Unique Parent Crystals | Role |
| :--- | :---: | ---: | ---: | :--- |
| **Offline Teacher Trajectories** | 5 LMDBs | 208,788 | 136,776 | Inverse-climbing, OMat24-spliced, DFT tail & transmuted trajectories |
| **Static DFT Equilibria** | 2 LMDBs | 703,614 | 703,614 | MP + Alexandria / sAlex equilibrium anchors (online strain/sublattice noise) |
| **L1 MPtrj DFT Calibration Pool** | 1 `.pt` | 159,950 *(102,449 near-eq)* | 76,943 *(61,754 near-eq)* | L1 5-point supercell anharmonic `E + F` PES training |
| **Deduplicated 8-Pool Union** | **8 Pools** | **1,072,352** | **725,317** | **0 WBM prototype hits; 115 runtime exclusions (65 LMDB + 50 MPtrj)** |

See [`docs/DATASETS.md`](docs/DATASETS.md) for the complete 8-pool breakdown, cross-database deduplication bounds, LMDB binary schema, triple zero-leakage audit (`prophet_flow/data/leakage_firewall.py`), and data preparation commands.

> [!NOTE]
> **Data Zero-Overlap vs. `test_set_informed` Disclosure**: Zero WBM test structures/labels and zero PhononDB-103 supercell force/κ labels enter training. Because aggregate error diagnostics from earlier development generations (e.g., V3.6 WBM false negatives and V5.2 anharmonic errors on polar rocksalts) informed subsequent architecture/loss design and L1a→L1c trunk progression, Matbench Discovery submissions transparently declare `test_set_informed: [discovery, phonons]` in accordance with the benchmark schema (see [`docs/DATASETS.md`](docs/DATASETS.md)).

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

Download the standalone `autonomous_champion.pt` (238 MB, CC-BY-4.0) checkpoint from [GitHub Releases (`v1.0.0`)](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases) into `./checkpoints/`:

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
from prophet_flow import AtomicFlowCalculator, AtomicFlowRelaxer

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

All training modules (`prophet_flow/losses/`, `prophet_flow/data/`), YAML configs (`configs/v53_*.yaml`), calibration scripts, DDP trainers, and unit tests are included for full reproduction of the progressive decoupled cascade (**L0 → L1a → L1b → L1c → L2 → L3 → L4**):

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

See [`docs/TRAINING.md`](docs/TRAINING.md) for stage-by-stage objectives, hyperparameter configs (`configs/v53_l1a_suite.yaml`, `v53_l1b_suite.yaml`, `v53_l1c_suite.yaml`, `v53c_l3_l4_suite.yaml`), VRAM/compute budgets, and single-stage launch options.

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
├── configs/                       # Complete L1a / L1b / L1c / L3 / L4 training YAML configs
├── docs/
│   ├── DATASETS.md                # Full 8-pool dataset provenance, schema & triple zero-leakage audit
│   └── TRAINING.md                # End-to-end L0 -> L4 training reproduction guide
├── prophet_flow/                  # Models, losses, data/firewall, manifold, AtomicFlowCalculator, AtomicFlowRelaxer
│   └── _vendor/prophet/           # Minimal MIT-licensed equivariant primitives (packaged in wheel)
├── scripts/
│   ├── infer_crystals.py          # General-purpose single/batch CIF/VASP/extxyz inference CLI
│   ├── run_single_crystal_demo.py # Zero-input rattled-Si quick demo
│   ├── eval_wbm_autonomous.py     # Full 256,963 WBM pure 0-FIRE inference
│   ├── score_official_mbd.py      # Official matbench-discovery >= 1.4.0 scorer
│   ├── atomicflow_phonon_adapter.py
│   ├── train_atomicflow_f.sh      # End-to-end L0 -> L4 training launcher (with SMOKE=1)
│   ├── 62_prepare_v50_mptrj_calibration.py
│   ├── 68_v51_layerwise_calib_and_probe.py
│   ├── 73_train_v53c_cascade.py   # Unified DDP L1/L3/L4 trainer (+ helper modules)
│   └── optional_discussion/       # Non-primary Flow warm-start + self-PES FIRE discussion
├── tests/                         # Offline physics, 5-pt anharmonic loss, ASVD & integrity tests
└── results/                       # Audited official JSON summaries
```

---

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code under [MIT](LICENSE); model checkpoint under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives under MIT ([`prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY`](prophet_flow/_vendor/prophet/LICENSE-THIRD-PARTY)).
