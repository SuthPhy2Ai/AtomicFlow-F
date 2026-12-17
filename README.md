# AtomicFlow-F

**Quotient-Manifold Riemannian Flow with a Conservative Energy & Force (E + F) Trunk**

[![Model](https://img.shields.io/static/v1?label=Model&message=V5.3c%20E%2BF&color=2563eb)](#architecture)
[![Parameters](https://img.shields.io/static/v1?label=Params&message=62.25M%20%7C%200%20Teacher&color=10b981)](#architecture)
[![Primary CPS](https://img.shields.io/static/v1?label=Pure%20Flow%20CPS&message=0.9177%20%28%2311%2F72%29&color=059669)](#matbench-discovery-results)
[![Phonons](https://img.shields.io/static/v1?label=PhononDB-103%20%CE%BA_SRME&message=0.0876%20%28%234%2F72%29&color=f59e0b)](#matbench-discovery-results)
[![License](https://img.shields.io/static/v1?label=License&message=MIT%20%2F%20CC-BY-4.0&color=64748b)](#authors--license)

**AtomicFlow-F** is the unified **Energy + Conservative Force** release of **AtomicFlow** (standard V5.3c checkpoint, 62.25M deduplicated parameters, 100% zero teacher at inference). A single locked 10-layer O(3)-equivariant `Seq-ASVD` potential energy surface (PES) trunk is shared zero-copy with two lightweight geometric flow adapters:

- **Primary Paradigm — Force-Free 6-Step Flow (0 FIRE steps, 0 autograd passes)**: Relaxes crystals directly on the quotient manifold in 5 forward-only flow passes (Macro K=2 + Riemannian Micro K=3) followed by 1 autonomous energy readout (6 forward passes total, ~6.5–9.7 ms/crystal on a single GPU).
- **Unified Conservative E + F Interface**: Exposes exact conservative forces (**F** = −∇*E*) and virial stress (**σ**) from the exact same checkpoint via ASE `AtomicFlowCalculator`, enabling anharmonic thermal conductivity (`PhononDB-103` κ<sub>SRME</sub> = **0.0876**, Global **#4 / 72**, **0 / 103** imaginary modes) and dynamics with zero teacher calls.

---

## Matbench Discovery Results

Evaluated using the official `matbench-discovery` v1.4.0 pipeline (`pymatgen 2026.12.15`, `moyopy 0.22.0`, `phono3py 3.30.0`) across all **256,963 WBM** structures and **103 / 103 PhononDB-103** crystals, ranked against the **83 live official models** (71 with full 3-task CPS, `janosh/matbench-discovery` commit `e9db784`, PR #431 rescored).

### Primary Mode: Pure 6-Step Flow (0 FIRE Steps, 0 Teacher Calls)

| Task / Metric | Unique Prototypes (215,488) | Full Test Set (256,963) | Live Official Rank |
| :--- | :---: | :---: | :---: |
| **CPS (Combined Performance Score)** | **0.9177** *(yaml: 0.9176)* | **0.9082** | **#11 / 72** (Uniq) · **#12 / 72** (Full) |
| **PhononDB-103 κ<sub>SRME</sub> ↓** | **0.0876** *(0/103 imaginary)* | **0.0876** *(W₁ = 0.0300 THz)* | **#4 / 72** |
| **Discovery F1 ↑** | **0.9222** | **0.9031** | #16 / 83 (Uniq) · #15 / 83 (Full) |
| **Discovery DAF ↑** | 6.192 | 5.556 | — |
| **Precision / Recall / Accuracy ↑** | 94.26% / 90.26% / 97.68% | 92.30% / 88.41% / 96.85% | — |
| **Discovery MAE ↓** *(eV/atom)* | 0.0204 | 0.0203 | #24 / 83 (Uniq) · #25 / 83 (Full) |
| **Discovery RMSE ↓** *(eV/atom)* | 0.0709 | 0.0708 | #36 / 83 |
| **Discovery R² ↑** | **0.8521** | **0.8456** | #36 / 83 |
| **Geo Opt RMSD AUC ↑** *(moyopy 0.22)* | **0.7415** *(0 FIRE steps)* | **0.7415** | #40 / 73 |
| **Symmetry Match (Σ = 10⁻² / 10⁻⁵) ↑** | **81.35%** / 45.24% | **81.35%** / 45.24% | #30 / 73 *(10⁻²)* |

$$
\mathrm{CPS} = 0.5 \cdot F_1 + 0.1 \cdot \text{RMSD-AUC} + 0.4 \cdot \left(1 - \frac{\kappa_{\mathrm{SRME}}}{2}\right)
$$

- **Beats Iterative MLIPs Without FIRE**: On live Unique Prototypes CPS, pure 6-step AtomicFlow-F (**0.9177**) surpasses iterative MLIPs including DPA-4.1-Air-OAM (0.9171), TACE-OAM-L (0.9137), eSEN-30M-OAM (0.9130), EquFlash (0.9115), and Nequip-OAM-XL (0.9107).
- **Interactive Leaderboard (All 83 Official Models)**: [`docs/matbench_discovery_leaderboard.html`](docs/matbench_discovery_leaderboard.html)
- **Audited Metric JSONs**: [`results/`](results/)

---

## Architecture

| Property | Specification |
| :--- | :--- |
| **Model Identity** | AtomicFlow-F (Standard V5.3c single checkpoint) |
| **Deduplicated Parameters** | 62,248,732 (< 62,296,064 ceiling; 312 zero-copy shared trunk pointers) |
| **Shared Energy & Force Trunk** | 10-layer O(3)-equivariant `Seq-ASVD` conservative PES (0-ULP locked) |
| **Flow Adapters** | Macro Quotient-Manifold Flow (K = 2) + SPD Riemannian Micro Flow (K = 3) |
| **Zero-Teacher Firewall** | `ZeroTeacherFirewall(strict=True)` — 0 teacher weights, 0 teacher calls |
| **Leakage Audit** | Triple zero-leakage (0% WBM, 0% Val 2000, 0 / 103 PhononDB-103 overlap) |
| **Locked Trunk SHA-256** | `98aee6948f9f6d8739ac9e9852b89a08170df06d4c25eebeea4414589ca1885c` |
| **Checkpoint Digest (16 MB)** | `d2ffbe7e5963fbc38b42fa59b73f556b6a29b139a25b8728f4b5a8a8af8278f6` (238 MB) |

---

## Quickstart

### Installation

```bash
git clone https://github.com/SuthPhy2Ai/AtomicFlow-F.git
cd AtomicFlow-F
pip install -r requirements.txt && pip install --no-deps -e .
```

Place `autonomous_champion.pt` (238 MB) in `./checkpoints/`.

### 1. Single-Crystal Demo (Primary 6-Step Pure Flow + Conservative E/F)

```bash
python scripts/run_single_crystal_demo.py \
  --checkpoint ./checkpoints/autonomous_champion.pt \
  --device auto --conservative-forces
```

### 2. ASE Conservative Calculator (`AtomicFlowCalculator`)

```python
from ase.build import bulk
from prophet_flow.calculator import AtomicFlowCalculator

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = AtomicFlowCalculator(
    checkpoint="./checkpoints/autonomous_champion.pt",
    device="cuda:0",
)

energy_eV = atoms.get_potential_energy()
forces_eV_A = atoms.get_forces()
stress_voigt = atoms.get_stress()
```

### 3. Full Benchmark Reproduction (WBM 256,963 & PhononDB-103)

```bash
# Full 256,963 WBM pure 6-step flow evaluation (0 FIRE steps, 0 Teacher)
PYTHONPATH=.:third_party/prophet python scripts/eval_wbm_autonomous.py \
  --mode autonomous \
  --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./wbm_eval_out \
  --device cuda:0 --num-shards 2 --shard-id 0 --resume

# Full 103/103 PhononDB-103 conservative thermal conductivity evaluation (0 Teacher)
PYTHONPATH=.:third_party/prophet python scripts/eval_phonondb103_autonomous.py \
  --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./phonondb103_out \
  --device cuda:0 --resume
```

---

## Open Discussion (Non-Primary): Optional Self-PES FIRE Refinement

> [!NOTE]
> **Positioning**: Pure **0-FIRE 6-step Flow** is the primary paradigm of AtomicFlow-F. Because the same checkpoint also provides exact conservative forces (**F** = −∇*E*), the result below is included strictly as an **open-ended scientific discussion** of unified Flow + PES models—not as our primary leaderboard mode.

Warm-starting ASE `FrechetCellFilter + FIRE` (f<sub>max</sub> = 0.02 eV/Å) from the 6-step Flow structure using **only the same checkpoint's own conservative force head** (0 teacher calls) converges in **18.1 steps on average** (median 15.0 steps, ~10× fewer than cold-start MLIPs; 98.72% converged, **0 diverged** across all 256,963 WBM crystals):

| Mode *(Same Single 62.25M Checkpoint, 0 Teacher)* | Steps | Uniq CPS | Full CPS | Uniq F1 | Full F1 | MAE *(eV/at)* | RMSD AUC | Live CPS Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary: Pure Flow (0-FIRE)** | 6 passes | **0.9177** | **0.9082** | 0.9222 | 0.9031 | 0.0204 | 0.7415 | #11 / 72 *(Uniq)* |
| *Open Discussion: Flow + Self-PES FIRE* | +18.1 FIRE | *0.9291* | *0.9198* | *0.9311* | *0.9125* | *0.0178* | *0.8107* | *#8 / 72 (Both)* |

Details and reproduction scripts are isolated under [`scripts/optional_discussion/`](scripts/optional_discussion/) and [`results/optional_discussion_self_fire/`](results/optional_discussion_self_fire/).

---

## Repository Structure

```text
AtomicFlow-F/
├── prophet_flow/                  # Core O(3) flow models, ASE AtomicFlowCalculator, ZeroTeacherFirewall
├── third_party/prophet/           # Minimal MIT-licensed equivariant primitives
├── scripts/
│   ├── run_single_crystal_demo.py # End-to-end 6-step flow + conservative E/F demo
│   ├── eval_wbm_autonomous.py     # Full 256,963 WBM pure 0-FIRE evaluation
│   ├── eval_phonondb103_autonomous.py
│   ├── atomicflow_phonon_adapter.py
│   └── optional_discussion/       # Non-primary Flow warm-start + self-PES FIRE discussion
├── results/                       # Audited official JSON summaries
└── docs/matbench_discovery_leaderboard.html
```

---

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code under [MIT](LICENSE); model checkpoint under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives under MIT ([`third_party/prophet/LICENSE-THIRD-PARTY`](third_party/prophet/LICENSE-THIRD-PARTY)).
