# Open Discussion (Non-Primary): Optional Self-PES FIRE Refinement

> [!IMPORTANT]
> **NOT USED FOR MATBENCH DISCOVERY SUBMISSION**: **AtomicFlow-F NEVER submits any force-driven relaxation (FIRE / L-BFGS) results to Matbench Discovery.** Our Matbench Discovery WBM discovery and geometry optimization protocol is strictly **5-step force-free flow relaxation + 1 terminal single-point readout on the final frame and immediate stop (`0` FIRE steps, `n_steps: 5`, `converged: null`)**. This directory is retained **strictly as an exploratory post-hoc scientific discussion—never submitted to any benchmark leaderboard**—to quantify the refinement accessible when the exact same single checkpoint's conservative force head (**F** = −∇*E*) is optionally invoked after Flow warm-start.

## Empirical Summary (Full 256,963 WBM, Official `matbench-discovery` v1.4.0 / `moyopy 0.22.0`)

Because **AtomicFlow-F** (V5.3c) unifies a quotient-manifold Riemannian flow operator with a high-accuracy conservative 10-layer E + F potential energy surface (PhononDB-103 κ<sub>SRME</sub> = 0.0876, 0 / 103 imaginary) inside a single 62.25M checkpoint (0 teacher calls):

1. **Flow Warm-Start Efficiency**: Starting ASE `FrechetCellFilter + FIRE` (f<sub>max</sub> = 0.02 eV/Å) from the 5-step Flow structure converges in **18.1 steps on average** (median 15.0 steps, 98.72% converged, **0 diverged** across all 256,963 crystals).
2. **Official Benchmark Summary**:

| Metric | Unique Prototypes (215,488) | Full Test Set (256,963) |
| :--- | :---: | :---: |
| **CPS ↑** | 0.9291 | 0.9198 |
| **Discovery F1 ↑** | 0.9311 | 0.9125 |
| **Discovery DAF ↑** | 6.080 | 5.431 |
| **Discovery MAE ↓** *(eV/atom)* | 0.0178 | 0.0175 |
| **Discovery RMSE ↓** *(eV/atom)* | 0.0675 | 0.0672 |
| **Discovery R² ↑** | 0.8659 | 0.8609 |
| **Geo Opt RMSD AUC ↑** | 0.8107 | 0.8107 |
| **Symmetry Match (10⁻² / 10⁻⁵) ↑** | 81.49% / 50.92% | 81.49% / 50.92% |

Full JSON audit artifacts are archived under [`../../results/optional_discussion_self_fire/`](../../results/optional_discussion_self_fire/).
