# Primary WBM evaluation with ASE FIRE

The [Matbench submission](https://github.com/janosh/matbench-discovery/pull/434) uses the existing full-scale flow warm-start and FIRE evaluation. The directory retains its historical name. Full WBM scores informed the protocol selection. The [five-step baseline](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-1) ends before refinement.

Of the 256,963 structures, 253,668 met the filtered force threshold of 0.02 eV/Å and 3,295 reached 100 iterations. There were no divergences. The mean FIRE count was 18.105 and the median was 15. The indexed submission adds five initial flow steps to each count.

## Historical full evaluation

The table below reproduces the original analysis. The current submission uses the shared-runner phonons and rounded model-card metrics for a local CPS of 0.92905. See the [reproduction commands](../../README.md#3-official-matbench-discovery-140-evaluation).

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
