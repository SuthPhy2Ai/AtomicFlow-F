# Open Discussion (Non-Primary): Optional Flow Warm-Start + Self-PES FIRE Refinement

> **Scope Statement**: The **primary paradigm** of **AtomicFlow-F** is **pure 6-step force-free flow relaxation** (`0` FIRE steps, `0` autograd passes at inference, `0` teacher calls). The script and results in this directory are provided **strictly as an open-ended scientific discussion**—not as our primary headline workflow—to examine how much additional geometric/thermodynamic refinement is accessible when the **exact same single checkpoint's** conservative force head ($F = -\nabla E$) is optionally invoked after Flow warm-start.

## Key Empirical Observation (Full 256,963 WBM, Official `.venv314` / `moyopy 0.22.0`)

Because **AtomicFlow-F** (`V5.3c`) unifies a fast quotient-manifold Riemannian flow operator with a high-accuracy conservative 10-layer `E + F` potential energy surface (`PhononDB-103 κ_SRME = 0.08757`, Global `#4 / 72`, `0/103` imaginary) inside a **single `62.25M` checkpoint (`0` teacher calls)**:

1. **Flow Warm-Start Efficiency**: Starting ASE `FrechetCellFilter + FIRE(fmax=0.02 eV/Å)` from the pure 6-step Flow structure converges in only **18.1 steps on average** (median **15.0 steps**, `98.72%` converged, **`0` diverged** across all `256,963` crystals)—roughly **10× fewer steps** than conventional cold-start MLIP relaxations.
2. **Upper-Bound Benchmark Reference (vs. Live 83-Model Matbench Discovery Leaderboard)**:
   - **Unique Prototypes (`215,488`)**: `F1 = 0.93106` (`#9 / 83`), `MAE = 0.01777 eV/atom` (`#10 / 83`), `RMSD AUC = 0.81071` (`#14 / 73`), **`CPS = 0.92909` (`#8 / 72`)**.
   - **Full Test Set (`256,963`)**: `F1 = 0.91249` (`#9 / 83`), `MAE = 0.01755 eV/atom` (`#11 / 83`), `sym_match (1e-2) = 81.49%`, `sym_match (1e-5) = 50.92%`, **`CPS = 0.91980` (`#8 / 72`)**.

Full JSON audit files are archived under `results/optional_discussion_self_fire/`.
