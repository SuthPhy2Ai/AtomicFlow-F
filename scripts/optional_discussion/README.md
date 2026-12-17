# Open Discussion (Non-Primary): Optional Self-PES FIRE Refinement

> [!NOTE]
> The **primary paradigm** of **AtomicFlow-F** is **pure 6-step force-free flow relaxation** (0 FIRE steps, 0 autograd passes at inference, 0 teacher calls). This directory is provided **strictly as an open-ended scientific discussion**—not as our main workflow—to quantify the upper-bound accuracy attainable when the exact same single checkpoint's conservative force head (**F** = −∇*E*) is optionally invoked after Flow warm-start.

## Empirical Summary (Full 256,963 WBM, Official `.venv314` / `moyopy 0.22.0`)

Because **AtomicFlow-F** (V5.3c) unifies a quotient-manifold Riemannian flow operator with a high-accuracy conservative 10-layer E + F potential energy surface (PhononDB-103 κ<sub>SRME</sub> = 0.0876, Global #4 / 72, 0 / 103 imaginary) inside a single 62.25M checkpoint (0 teacher calls):

1. **Flow Warm-Start Efficiency**: Starting ASE `FrechetCellFilter + FIRE` (f<sub>max</sub> = 0.02 eV/Å) from the 6-step Flow structure converges in **18.1 steps on average** (median 15.0 steps, 98.72% converged, **0 diverged** across all 256,963 crystals)—roughly 10× fewer steps than conventional cold-start MLIP relaxations.
2. **Comparison vs. Live 83-Model Matbench Discovery Leaderboard**:

| Metric | Unique Prototypes (215,488) | Full Test Set (256,963) | Live Official Rank |
| :--- | :---: | :---: | :---: |
| **CPS** | 0.9291 | 0.9198 | #8 / 72 (Both) |
| **Discovery F1** | 0.9311 | 0.9125 | #9 / 83 (Both) |
| **Discovery MAE** *(eV/atom)* | 0.0178 | 0.0175 | #10 / 83 (Uniq) · #11 / 83 (Full) |
| **Geo Opt RMSD AUC** | 0.8107 | 0.8107 | #14 / 73 |
| **Symmetry Match (10⁻² / 10⁻⁵)** | 81.49% / 50.92% | 81.49% / 50.92% | #23 / 73 *(10⁻²)* |

Full JSON audit artifacts are archived under [`../../results/optional_discussion_self_fire/`](../../results/optional_discussion_self_fire/).
