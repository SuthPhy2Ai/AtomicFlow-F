# AtomicFlow-F

> **Quotient-Manifold Riemannian Flow with a Unified Conservative Energy & Force (`E + F`) Trunk**
>
> *Standard `V5.3c` Release (`62,248,732` unique parameters · Single `238 MB` Zero-Teacher Checkpoint)*

**AtomicFlow-F** is the unified **Energy + Conservative Force (`E + F`)** release of **AtomicFlow** (standard **`V5.3c`** checkpoint, `62.25M` deduplicated parameters, `100%` zero teacher at inference). It shares a single locked 10-layer $\mathrm{O}(3)$-equivariant `Seq-ASVD` conservative potential energy surface (PES) trunk zero-copy in memory across two lightweight quotient-manifold flow adapters:

1. **Primary Paradigm — Force-Free 6-Step Flow Relaxation (`0` FIRE steps, `0` autograd passes)**: For high-throughput crystal relaxation and thermodynamic stability screening (`IS2RE-SR`), AtomicFlow-F transports unrelaxed crystals directly to equilibrium in **5 forward-only flow passes** (`Macro K=2 + Riemannian Micro K=3`) plus **1 terminal energy readout** (`6` passes total, `9.66 ms/crystal` single-GPU average across all 256,963 WBM crystals; `~6.5 ms/crystal` dedicated).
2. **Exact Conservative `E + F` / Stress (`-∇E`) Interface**: Because the shared 10-layer trunk (`0-ULP SHA-256 = 98aee694...885c`) is trained with localized 5-point anharmonic `FC2 + FC3 + FC4` supervision, **the exact same checkpoint** natively exposes conservative atomic forces ($F = -\nabla_r E$) and virial stress ($\sigma$) via `AtomicFlowCalculator` (`ASE`) for lattice dynamics, thermal conductivity (`PhononDB-103 κ_SRME = 0.08757`, **Global `#4 / 72`**, **`0 / 103` imaginary modes**), and molecular dynamics—with **zero teacher weights loaded or called** (`ZeroTeacherFirewall(strict=True)`).

---

## Official Matbench Discovery Results (vs. Live 83-Model Official Leaderboard)

Evaluated with the official `matbench-discovery 1.4.0` pipeline (`pymatgen 2026.12.15`, `moyopy 0.22.0`, `phono3py 3.30.0`) on all **256,963 WBM** structures and all **103 / 103 PhononDB-103** crystals, ranked against all **83 official models** (`71` with full 3-task `CPS`, `janosh/matbench-discovery` commit `e9db784` / PR `#431` rescored):

### Primary Paradigm: Pure 6-Step Flow (`0` FIRE steps, `0` Teacher calls)

| Task / Metric | Unique Prototypes (`215,488`) | Full Test Set (`256,963`) | Live Official Rank |
| :--- | :---: | :---: | :---: |
| **Combined Performance Score (`CPS`)** | **`0.91773`** (`yaml: 0.91763`) | **`0.90819`** | **`#11 / 72`** (Uniq) · **`#12 / 72`** (Full) |
| **Phonon Thermal Conductivity (`κ_SRME`)** | **`0.08757`** (`0/103` imaginary) | **`0.08757`** (`W₁ = 0.0300 THz`) | **`#4 / 72`** (Global Top 4!) |
| **Discovery `F1`** | **`0.92219`** | **`0.90310`** | `#16 / 83` (Uniq) · `#15 / 83` (Full) |
| **Discovery `DAF` / `Precision` / `Recall`** | `6.192` / `94.26%` / `90.26%` | `5.556` / `92.30%` / `88.41%` | High-purity screening |
| **Discovery `MAE` / `RMSE` (`eV/atom`)** | `0.02036` / `0.07087` | `0.02033` / `0.07079` | `#24 / 83` (MAE) |
| **Discovery `R²`** | **`0.85213`** | **`0.84558`** | `#36 / 83` |
| **Geometry Opt `RMSD AUC` (`moyopy 0.22.0`)** | **`0.74153`** (`0` FIRE steps) | **`0.74153`** (`Σ=10⁻² = 81.35%`) | `#40 / 73` (`Σ=10⁻² #30/73`) |

- **CPS Formula**: $\text{CPS} = 0.5 \times F_1 + 0.1 \times \text{RMSD\_AUC} + 0.4 \times (1 - \kappa_{\text{SRME}} / 2)$.
- In pure `0`-FIRE 6-step mode, **AtomicFlow-F** outperforms iterative MLIPs including **`DPA-4.1-Air-OAM` (`0.91707`)**, **`TACE-OAM-L` (`0.91369`)**, **`eSEN-30M-OAM` (`0.91301`)**, **`EquFlash` (`0.91152`)**, and **`Nequip-OAM-XL` (`0.91066`)** on the live official Unique Prototypes `CPS` leaderboard.
- Interactive full-83-model comparison table: [`docs/matbench_discovery_leaderboard.html`](docs/matbench_discovery_leaderboard.html).
- Raw audited result JSONs: [`results/`](results/).

---

## Architecture & Training Summary

- **Unified Shared-Trunk Architecture**: A single 10-layer $\mathrm{O}(3)$-equivariant `Seq-ASVD` conservative `E + F` trunk (`0-ULP` permanently locked after Stage 1, `SHA-256 = 98aee6948f9f6d8739ac9e9852b89a08170df06d4c25eebeea4414589ca1885c`) is shared zero-copy (`312` pointer matches) with two lightweight `boost_v53` flow adapters:
  - **Macro Quotient-Manifold Flow (`K = 2`)** for global atomic + log-Euclidean cell-strain transport;
  - **SPD Riemannian Micro-Refinement Flow (`K = 3`)** for terminal basin contraction.
- **Triple Zero-Leakage**: Strict disk-verified exclusion of all **WBM**, **Val 2,000**, and **103 / 103 PhononDB-103** prototypes/structures from all training corpora.
- **Zero-Teacher Inference Guarantee**: Enforced programmatically via `ZeroTeacherFirewall(strict=True)` (`teacher_loaded = False`, `teacher_calls = 0`, `teacher_fire_steps = 0`, `62,248,732 < 62,296,064` unique parameters).

---

## Quickstart

```bash
git clone https://github.com/SuthPhy2Ai/AtomicFlow-F.git
cd AtomicFlow-F
pip install -r requirements.txt && pip install --no-deps -e .
```

Place the `AtomicFlow-F` (`V5.3c`) checkpoint `autonomous_champion.pt` (`238 MB`, `sha256_head16mb = d2ffbe7e5963fbc38b42fa59b73f556b6a29b139a25b8728f4b5a8a8af8278f6`) into `./checkpoints/`.

### 1. Primary Pure 6-Step Flow Relaxation + Energy & Conservative Force Demo

```bash
python scripts/run_single_crystal_demo.py \
  --checkpoint ./checkpoints/autonomous_champion.pt \
  --device auto --conservative-forces
```

### 2. Using the Conservative ASE `AtomicFlowCalculator` (`E`, `F = -∇E`, Stress `σ`)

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

### 3. Full WBM (256,963) Pure-Flow & PhononDB-103 (103/103) Evaluation

```bash
# Full 256,963 WBM pure 6-step flow evaluation (0 FIRE steps, 0 Teacher)
PYTHONPATH=.:third_party/prophet python scripts/eval_wbm_autonomous.py \
  --mode autonomous --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./wbm_eval_out --device cuda:0 --num-shards 2 --shard-id 0 --resume

# Full 103/103 PhononDB-103 conservative thermal conductivity evaluation (0 Teacher)
PYTHONPATH=.:third_party/prophet python scripts/eval_phonondb103_autonomous.py \
  --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./phonondb103_out --device cuda:0 --resume
```

---

## Open Discussion (Non-Primary): Optional Self-PES FIRE Refinement

> **Positioning Note**: Pure **0-FIRE 6-step Flow** is the **primary paradigm** of AtomicFlow-F. The following experiment is presented **solely as an open-ended scientific discussion** of unified Flow + conservative PES representations—not as our main leaderboard submission.

Because **AtomicFlow-F** carries both a fast quotient-manifold flow operator and a high-precision conservative `E + F` PES in the **same single `62.25M` checkpoint**, one natural open question is: *how accurately and cheaply can the model refine structures if we optionally warm-start ASE `FrechetCellFilter + FIRE` from the Flow output using only its own conservative force head (`0` teacher calls)?*

On the full **256,963 WBM** test set (official `.venv314`, `fmax = 0.02 eV/Å`, `0` teacher calls):
- **Step Reduction**: Converges in only **18.1 steps mean / 15.0 steps median** (`98.72%` converged, **`0` diverged**)—roughly **10× fewer steps** than standard cold-start MLIPs.
- **Accuracy Reference (vs. Live 83-Model Leaderboard)**:
  - **Unique Prototypes**: `CPS = 0.92909` (`#8 / 72`), `F1 = 0.93106` (`#9 / 83`), `MAE = 0.01777 eV/atom` (`#10 / 83`), `R² = 0.86592`, `RMSD AUC = 0.81071` (`#14 / 73`), `Σ=10⁻² = 81.49%`.
  - **Full Test Set**: `CPS = 0.91980` (`#8 / 72`), `F1 = 0.91249` (`#9 / 83`), `MAE = 0.01755 eV/atom` (`#11 / 83`), `R² = 0.86088`, `Σ=10⁻⁵ = 50.92%`.

See [`scripts/optional_discussion/README.md`](scripts/optional_discussion/README.md) and [`results/optional_discussion_self_fire/`](results/optional_discussion_self_fire/) for full details and reproduction scripts.

---

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code under [MIT](LICENSE); model checkpoint under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives in [`third_party/prophet/`](third_party/prophet/) under MIT.
