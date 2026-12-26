# Datasets, Provenance & Zero-Leakage Protocol

This document provides the complete data inventory, parent-model trajectory construction, geodesic dual-basin DFT tail splicing, synthetic transmutation provenance, overlap filter specification, published training-structure manifests, and independent WBM leakage audit results for **AtomicFlow-F** (`-F` = *Full*; `V5.3c`).

![Parent-Model Off-Equilibrium Trajectory Construction and Geodesic Dual-Basin DFT Tail Splicing](../assets/Fig_Trajectory_DualBasin_Construction.png)

---

## 1. Training Lineage & Corpus Summary

### Upstream Pretrained Teacher Lineage

**AtomicFlow-F** initializes its 10-layer O(3)-equivariant `Seq-ASVD` trunk from the public **[Prophet-OAME-MBD](https://github.com/kairos-materials/prophet)** backbone (`targets: EFS_G`, pretrained on `MPtrj`, `OMat24`, `sAlex`, and `ELEMENTA` with WBM overlap removed). During student training, frozen `Prophet-OAME-MBD` acts as the offline relaxation trajectory teacher and finite-difference PES oracle; **at inference, zero teacher weights are loaded and zero teacher calls are executed** (programmatically enforced by `ZeroTeacherFirewall(strict=True)`).

### Student Training Data: Deduplicated Parent Crystal Inventory

To avoid inflating dataset counts with data augmentation, all multi-view climbing perturbations, multi-frame relaxation snapshots, and element-transmuted trajectories are deterministically folded back to their **unique underlying public DFT parent crystal ID** (`mp-*` / `mvc-*` / `mp15w-*` / `agm*`). Across all **8 disk training pools** (`1,072,467` raw records; `1,072,352` active records after runtime leakage filtering), AtomicFlow-F accesses **725,317 unique public DFT parent crystals**:

| Counting Scope | Active Records / Frames | Unique Parent Crystals | Materials Project | Alexandria (`agm*`) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1. Full 8-Pool Union (Filtered)** | 1,072,352 | **725,317** | 126,508 | 598,809 | Primary audited scope across all 8 training pools |
| **2. Pure Non-Transmuted Parents** | 1,007,140 | 725,316 | 126,507 | 598,809 | 65,212 transmuted trajectories reuse existing seeds (+1 seed: `mp-1176418`) |
| **3. V5.3c Active Subset (L1 Near-Eq)** | 1,014,851 | 722,869 | 124,060 | 598,809 | L1 uses 102,449 near-equilibrium frames (`fmax <= 0.40 eV/Å`, `stress <= 35 kbar`) |
| **4. Flow Training Pool Only (7 LMDBs)** | 912,402 | 715,029 | 116,220 | 598,809 | Excludes 10,288 MPtrj parents unique to L1 calibration |
| **5. Offline Teacher Trajectory Pools (5 LMDBs)** | 208,788 | 136,776 | 21,462 | 115,314 | 91.7% (125,370) also appear in the static DFT anchor pools |

---

## 2. Pool-by-Pool Breakdown (8 Training Pools)

| Pool Directory (under `./data_store/`) | Role | Raw Records | Runtime Excluded | Active Records | Unique Parents | Builder Script |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `tier2_hard_regime/lmdb_train_combined` | Flow + L1 | 74,681 | 0 | 74,681 | 35,803 | [`generate_hard_regime_trajectories.py`](../scripts/data_prep/generate_hard_regime_trajectories.py) |
| `exp_dft_tail_splicing/lmdb_train_spliced` | Flow + L1 | 12,000 | 3 | 11,997 | 11,997 | [`build_dft_tail_spliced_pool.py`](../scripts/data_prep/build_dft_tail_spliced_pool.py) |
| `omat24_spliced/lmdb_train_omat24_spliced` | Flow + L1 | 60,773 | 0 | 60,773 | 55,726 | [`build_omat24_spliced_pool.py`](../scripts/data_prep/build_omat24_spliced_pool.py) |
| `v27_multi_transmute/lmdb_train_multi_transmute` | Flow | 20,324 | 2 | 20,322 | 19,945 | [`build_multi_element_transmute.py`](../scripts/data_prep/build_multi_element_transmute.py) |
| `v40_p3_multi_transmute_extra40k/lmdb_train_multi_transmute` | Flow | 41,015 | 0 | 41,015 | 39,433 | [`build_multi_element_transmute.py`](../scripts/data_prep/build_multi_element_transmute.py) |
| `full_mpa_static_base/lmdb_static_train` | Static Anchor | 580,174 | 60 | 580,114 | 580,114 | [`build_static_dft_base.py`](../scripts/data_prep/build_static_dft_base.py) |
| `omat24_spliced/lmdb_static_salex_train` | Static Anchor | 123,500 | 0 | 123,500 | 123,500 | [`build_omat24_spliced_pool.py`](../scripts/data_prep/build_omat24_spliced_pool.py) |
| `v50_autonomous_calib/v50_mptrj_dft_frames.pt` | L1 PES | 160,000 | 50 | 159,950 | 76,943 | [`prepare_mptrj_calibration.py`](../scripts/prepare_mptrj_calibration.py) |
| **Global Deduplicated Union** | **All** | **1,072,467** | **115** | **1,072,352** | **725,317** | [`audit_independent_parent_crystals.py`](../scripts/data_prep/audit_independent_parent_crystals.py) |

### Cross-Database Deduplication Lower Bound

Among the 725,317 unique parent IDs, 125,048 are `mp-*`, 4 are `mvc-*`, 1,456 are unlabeled `mp15w` rows, and 598,809 are Alexandria `agm*`. Even under an adversarial upper-bound cross-database match between Materials Project and Alexandria by `(reduced_formula, spacegroup)` (807 pairs) plus pure reduced formula for unannotated static entries (10,624 pairs, total 11,431 = 1.58%), the conservative physical lower bound remains **712,430–713,886 distinct DFT parent crystals**.

---

## 3. Synthetic Element-Transmuted Structures (`65,212` Active Trajectories)

Because AtomicFlow relaxes unrelaxed substituted crystals in 5 forward passes, **65,212** of the `208,788` offline `Prophet-OAME-MBD` relaxation trajectories are synthetic element-transmuted structures (`64,029` unique reduced formulas) generated strictly from clean, non-WBM **train-only** equilibrium parent crystals (`57,233` unique parent seeds: **50,485** trajectories seeded from Alexandria `agm*` and **14,727** seeded from Materials Project `mp-*`, never touching any validation split):

| Pool | Generator Script | Substitutions (`k`) | Active Trajectories | Parent Seed Origin |
| :--- | :--- | :---: | ---: | :--- |
| `tier2_train_combined` (`climb_mode=5`) | [`generate_hard_regime_trajectories.py`](../scripts/data_prep/generate_hard_regime_trajectories.py) | `k = 1` | **3,875** | `2,353` Alexandria (`salex_clean`) + `1,522` MP (`mptrj`) from `tier1_100k/anchors` (train split) |
| `v27_multi_transmute` | [`build_multi_element_transmute.py`](../scripts/data_prep/build_multi_element_transmute.py) | `k ∈ {2, 3, 4, 5}` | **20,322** *(20,324 raw, 2 runtime-excluded)* | Clean train-only `full_mpa_static_train` + `tier1_100k/lmdb_train` |
| `v40_p3_multi_transmute` | [`build_multi_element_transmute.py`](../scripts/data_prep/build_multi_element_transmute.py) | `k ∈ {2, 3, 4, 5}` | **41,015** | Clean train-only `full_mpa_static_train` + `tier1_100k/lmdb_train` |
| **Total Transmuted** | — | **`k = 1..5`** | **65,212** | **50,485 Alexandria + 14,727 MP (`57,233` unique seeds)** |

Exact substitution-order histogram across all `65,212` active transmuted trajectories (from [`results/manifest_export_summary.json`](../results/manifest_export_summary.json)):
- `k = 1`: `3,875` | `k = 2`: `17,360` | `k = 3`: `22,810` | `k = 4`: `14,764` | `k = 5`: `6,403`

**Construction Recipes (Zero WBM Formulas or Structures Used)**:
- **Parent Pool Provenance (`65,212` trajectories from `57,233` unique non-WBM train-only seeds)**: `35,726` `static_train:salex_full`, `12,406` `tier1_train:salex_clean`, `8,570` `tier1_train:mptrj`, `4,293` `static_train:mp15w_full`, `2,353` `tier2:salex_clean_transmuted`, `1,522` `tier2:mptrj_transmuted`, `285` `static_train:mp15w_non_mptrj_gate1`, and `57` `tier1_train:mp15w_non_mptrj_gate1` (never touching any validation split).
- **Generator A — `k = 1` Single-Element Hard-Regime Transmutations (`3,875` trajectories, [`generate_hard_regime_trajectories.py`](../scripts/data_prep/generate_hard_regime_trajectories.py), `climb_mode = 5`)**: Samples train-split anchors from `tier1_100k/anchors`, performs full- or half-site single-species substitution from first-principles same/adjacent-group periodic-table tables (no WBM formulas/structures inspected), rescales cell volume by covalent-radius cubed ratios with hard-regime anisotropic cell strain (`±8–22%`), atomic displacement shock (`0.38–0.88 Å`), and repulsive-core guard (`d_ij >= 0.76 (r_i + r_j)`), filters pre-FIRE via `HardRegimeSplitGuard` (0% WBM formula overlap & 0% opposite-split overlap), relaxes offline with frozen `Prophet-OAME-MBD` (`BatchedProphetFIRE`, `fmax <= 0.03 eV/Å`), and filters post-FIRE via `WBMLeakageFirewall`.
- **Generator B — `k = 2..5` Multi-Element Combinatorial Transmutations (`61,337` trajectories, [`build_multi_element_transmute.py`](../scripts/data_prep/build_multi_element_transmute.py))**: Samples clean train-only seeds from `full_mpa_static_train` and `tier1_100k/lmdb_train`, replaces `k ∈ {2..5}` elements via first-principles periodic-table similarity groups plus crystallographic superlattice site-splitting on binary/ternary parents to form ordered 3–5 element cells (zero WBM formulas or structures used), rescales volume by covalent-radius cubed ratios with mild anisotropic shear (`0.02–0.08`), symmetry-breaking jitter (`0.06–0.22 Å`), and repulsive-core guard (`d_ij >= 0.76 (r_i + r_j)`), relaxes offline with `BatchedProphetFIRE` (`fmax <= 0.03 eV/Å`), and enforces 3-stage generation-time `WBMLeakageFirewall` filtering (pre-substitution formula, pre-FIRE initial geometry, and post-FIRE relaxed geometry).
- **Post-Hoc Full-Archive Verification**: Independent auditing of all **65,212** exported initial and relaxed transmuted structures against `2026-11-19-wbm-summary.csv.gz` + `moyopy 0.22.0` (`parse_formula_string` and `pymatgen.core.Composition`) confirms **0 WBM reduced-formula hits and 0 WBM prototype hits** on both initial and relaxed endpoints.

---

## 4. Published Overlap Filter, Training Structure Lists & Audited WBM Overlap Results

### Overlap Filter & Data-Prep Code (Published in This Repository)

- **Overlap Filter Implementation**: [`prophet_flow/data/leakage_firewall.py`](../prophet_flow/data/leakage_firewall.py) (`WBMLeakageFirewall`, enforcing Gate-1 unconditional reduced-formula exclusion on all non-MPtrj / Alexandria / synthetic structures, Gate-2 primitive-cell Cheshire-invariant `moyopy` + `spglib` + initial/relaxed AFLOW `protostructure_spglib` deduplication, and Gate-3 composition-disjoint train/val splitting).
- **Data-Prep & Verification Scripts**: [`scripts/data_prep/`](../scripts/data_prep/) (all pool builders, transmutation generators, `verify_zero_wbm_leakage.py`, `export_training_manifest.py`, and `verify_wbm_overlap_from_manifest.py`).

### Published Training Structure Lists & Transmuted Archive

To enable independent third-party overlap audits, we publish three deterministic (`mtime=0`) gzip-compressed provenance artifacts on [GitHub Releases (`v1.0.0`)](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/v1.0.0) alongside `autonomous_champion.pt` and the official shared-runner MD/Diatomics prediction files (full checksum list in [`results/RELEASE_SHA256SUMS.txt`](../results/RELEASE_SHA256SUMS.txt) and [`results/manifest_export_summary.json`](../results/manifest_export_summary.json)):

| Artifact | Contents | Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| [`training_structures_manifest.tsv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/training_structures_manifest.tsv.gz) | Complete list of all **1,072,352** active training records across all 8 pools (pool, record ID, parent ID/family, source dataset, canonical reduced formula, atom count, transmutation & L1 flags) | 15.0 MiB | `868037a8b1404172c8b469f541a6ab205a0ab01e48e5b9a4e0312a2cb7212bb8` |
| [`unique_parent_crystals_725317.tsv.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/unique_parent_crystals_725317.tsv.gz) | Complete deduplicated list of all **725,317** unique public DFT parent crystal IDs (`mp-*`, `mvc-*`, `mp15w_nompid_*`, `agm*`) with pool membership and transmuted-child counts | 5.3 MiB | `e485c194004916fff868f8730f79ff39237b1770b6df606c66888c8c74c67742` |
| [`transmuted_structures_65212.jsonl.gz`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/transmuted_structures_65212.jsonl.gz) | Full initial and relaxed crystal structures (`atomic_numbers`, `cell_init`, `frac_init`, `cell_relaxed`, `frac_relaxed`, parent seed ID/source, `k_transmute`, IEEE-754 lossless `:.9g`) for all **65,212** active synthetic transmuted trajectories | 30.9 MiB | `051ed7b97445d89ccf93dedce334c9a520a10f2764fee4642487ca163e8f179e` |

### Independent WBM Overlap Audit (`2026-11-19-wbm-summary.csv.gz` + `moyopy 0.22.0`)

Running [`scripts/data_prep/verify_wbm_overlap_from_manifest.py`](../scripts/data_prep/verify_wbm_overlap_from_manifest.py) across 100% of the exported `1,072,352` active training records against all **256,963** WBM entries (`215,488` `unique_prototype=True`, `168,150` unique reduced formulas, `276,517` `moyo 0.22.0` `1e-2` prototypes, `362,559` `1e-5` prototypes, `249,535` AFLOW primitive prototypes; full JSON in [`results/wbm_overlap_audit_manifest.json`](../results/wbm_overlap_audit_manifest.json)) yields:

| Training Subset | Active Records | WBM Reduced-Formula Hits | WBM Gate-2 Prototype Hits (`moyo 0.22.0` + `spglib` + AFLOW) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Non-MP real pools** (`Alexandria`/`sAlex`/`OMat24`) | 699,767 | **0** | **0** | 100% Gate-1 reduced-formula excluded (canonical & `pymatgen`) |
| **Non-MPtrj MP entries** (`mp15w_non_mptrj_gate1`) | 6,928 | **0** | **0** | 100% Gate-1 reduced-formula excluded (`6,563` static + `241` `tier2` + `124` `spliced`) |
| **Synthetic transmuted structures** (`k = 1..5`, init + relaxed) | 65,212 | **0** | **0** | Verified on both `init` and `relaxed` frames across all 64,029 unique formulas |
| **Subtotal: All Non-MPtrj + Synthetic Data** | **771,907** | **0** | **0** | **Zero WBM formula or prototype overlap** |
| **Standard public `MPtrj` — static DFT equilibria** (`full_mpa_static_train`) | 109,041 | 20,215 *(polymorph candidates)* | **0** | All 20,215 formula-matching static MPtrj equilibria pass full Gate-2 (`0` hits) |
| **Standard public `MPtrj` — L1 PES frames** (`v50_mptrj_dft_frames_l1`) | 159,950 | 25,665 *(polymorph candidates)* | **1** frame (`mp-999539#frame159964`, `MnO`) | Passed `moyo 0.21.0` at build time; 1 `MnO` frame matches under `2026-11-19` `moyo 0.22.0` (`unique_prototype=True`) |
| **Standard public `MPtrj` — trajectory frames** (`tier2` `mptrj` + `exp_dft_tail_spliced`) | 31,454 | 8,182 *(16,364 init+final frames)* | 2,066 frames *(978 unique canonical `MPtrj` IDs)* | 100% from permitted public `MPtrj`: `496` `tier2:init` + `1,475` `tier2:final` + `60` `spliced:init` + `35` `spliced:final` (`1,231` hit only WBM's `unique_prototype=False` MP-overlap subset; `835` hit `unique_prototype=True`) |

**Summary of Overlap Scope**: Across all **771,907** non-MPtrj and synthetic transmuted training records (`699,767` Alexandria/sAlex/OMat24 + `6,928` non-MPtrj MP + `65,212` synthetic transmuted structures on both initial and relaxed frames), there are **0 WBM reduced-formula hits and 0 WBM prototype hits**. The remaining **300,445** records (`771,907 + 300,445 = 1,072,352`) come strictly from standard public `MPtrj` (an explicitly permitted Matbench Discovery training set shared by all MPtrj/OAM leaderboard models): within those `300,445` records, all **109,041** static MPtrj DFT equilibria in `full_mpa_static_train` (including `20,215` formula-matching polymorph candidates) have **0 WBM Gate-2 prototype hits**, while the remaining `191,404` MPtrj L1/trajectory records contain the `1` (`v50_mptrj_dft_frames_l1`) + `2,066` (trajectory) = `2,067` `moyopy 0.22.0` prototype hits (`1,231` `unique_prototype=False`-only and `836` `unique_prototype=True`, across `979` unique canonical `MPtrj` parent IDs).

---

## 5. PhononDB-103 Exclusion, `Val 2,000` & `test_set_informed` Disclosure

1. **PhononDB-103 (103 crystals)**:
   - **0%** of PhononDB-103 anharmonic supercell force sets or thermal conductivity targets appear anywhere in training or validation.
   - Runtime ID filtering (`3,394` forbidden tokens combining `Val 2,000` IDs + all `103` PhononDB-103 `mp-*` IDs) explicitly removes **65 LMDB records** and **50 MPtrj frames** across Stages L1, L3, and L4.
   - *Transparent provenance note*: Upstream `Prophet-OAME-MBD` was pretrained on standard public `MPtrj` (like all other `MPtrj`/`OAM` models on the leaderboard), and 14 `row-<rid>` alias entries in `tier2` map to static MP equilibrium cells (2 in `Val 2,000`, 12 in `PhononDB-103`, 0 in WBM). No PhononDB-103 supercell forces or κ values are ever used.
2. **Offline Validation Set (`Val 2,000`)**:
   - Within every training stage, intra-run checkpoint selection, early stopping, and the controlled `K = 2` vs `K = 3` tournament are performed exclusively on offline `Val 2,000` (`val_2000_pairs.pt` + `val_2000_pes_phonon_ref.pt`, zero WBM overlap; `phonon_twins_256` has 0 ID and 0 formula overlap with PhononDB-103).

### Benchmark feedback and protocol selection

Under the `matbench-discovery` metadata schema, `test_set_informed` covers not only test data in training, but also benchmark evaluation feedback from earlier related checkpoints that informed architectural, loss, or training-stage design:
- **Earlier-generation WBM feedback (`discovery`)**: Earlier AtomicFlow development checkpoints were evaluated on WBM — specifically, the `MAE = 0.02096 eV/atom` (full test set, `P2-B2` / `V3.5-BlockLoRA-6L`), `R² = 0.8465`, and `symprec = 1e-5` match `53.92%` (unique prototypes, `P2-B3` / `V3.5-UltraLite-6L`) quoted in the `prophet_flow/models/v36_duallora_cascade.py` docstring are indeed WBM evaluation metrics from V3.5 that motivated the V3.6 dual-LoRA cascade and subsequent V4/V5 architecture iterations.
- **Earlier-generation PhononDB-103 feedback (`phonons`)**: Aggregate error diagnostics of `V5.2` anharmonic `FC3` and equilibrium-stress errors on polar rocksalts (such as `NaF` and `AgBr`, noted in `prophet_flow/losses/v53_anharmonic_5pt_loss.py`) plus off-equilibrium overbinding diagnostics across `L1a → L1b → L1c` informed the V5.3 5-point localized supercell anharmonic loss and trunk-continuation schedule.

- **WBM protocol selection (`discovery`, `geo_opt`)**. We compared the full WBM discovery and geometry results for five-step flow alone and flow followed by ASE FIRE. This comparison informed our choice of FIRE for [PR #434](https://github.com/janosh/matbench-discovery/pull/434). The GitHub releases [`matbench-v5.3c-1`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-1) (five-step baseline) and [`matbench-v5.3c-fire-1`](https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/tag/matbench-v5.3c-fire-1) (flow + ASE FIRE), together with [`results/`](../results/), preserve both evaluations.

The [model card](https://github.com/iamusen/matbench-discovery/blob/e9a830ca7b5ec008119a22b6b4db8bf72340c14a/matbench_discovery/models/atomicflow/atomicflow.yml) records these three disclosures under `test_set_informed`.

---

## 6. Data Formats & Preparation Commands

### LMDB Trajectory Schema (`prophet_flow/data/trajectory_lmdb.py`)

Each LMDB directory contains `trajectories.lmdb` + `meta_index.parquet`. Each serialized sample stores:
- `traj_id` / `mp_id` (`str`): Sample / parent crystal identifier.
- `atomic_numbers` (`int16[N]`): Atomic numbers `Z ∈ [1, 118]`.
- `cells` (`float32[8, 3, 3]`) and `frac_coords` (`float32[8, N, 3]`) for trajectory pools (8 arclength-subsampled frames from initial `k=0` to relaxed `k=7`), or `cell_1` (`float32[3, 3]`) and `frac_1` (`float32[N, 3]`) for static equilibrium pools.
- Optional metadata (`source_dataset`, `climb_mode`, `k_transmute`, `parent_anchor_id`, `parent_source`, `is_dft_spliced`, `is_static_equilibrium`).

### Preparing Calibration & Verifying Overlap

```bash
# 1. Build v50_mptrj_dft_frames.pt and val_2000_pes_phonon_ref.pt from MPtrj + Val 2,000
python scripts/prepare_mptrj_calibration.py --help

# 2. Download the published training manifest & 65,212 transmuted structures from Release v1.0.0
mkdir -p release_assets
for f in training_structures_manifest.tsv.gz unique_parent_crystals_725317.tsv.gz transmuted_structures_65212.jsonl.gz; do
  curl -fsSL -o "release_assets/$f" \
    "https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/$f"
done
(cd release_assets && grep -E 'training_structures|unique_parent|transmuted_structures' ../results/RELEASE_SHA256SUMS.txt | sha256sum -c -)

# 3. Independently verify WBM overlap on the published training list & 65,212 transmuted structures
python scripts/data_prep/verify_wbm_overlap_from_manifest.py \
  --manifest-tsv-gz ./release_assets/training_structures_manifest.tsv.gz \
  --transmuted-jsonl-gz ./release_assets/transmuted_structures_65212.jsonl.gz \
  --wbm-summary-csv ./data/wbm/2026-11-19-wbm-summary.csv.gz \
  --wbm-moyo-1e2-csv ./data/wbm/2026-11-19-dft-geo-opt-symprec=1e-2-moyo=0.22.0.csv.gz \
  --wbm-moyo-1e5-csv ./data/wbm/2026-11-19-dft-geo-opt-symprec=1e-5-moyo=0.22.0.csv.gz \
  --out-json ./wbm_overlap_check.json
```

---

## 7. Official Evaluation Benchmarks

| Benchmark | Size | Reference Files (`matbench-discovery >= 1.4.0`) |
| :--- | ---: | :--- |
| **WBM Discovery** | 256,963 total / 215,488 unique | `2026-11-19` updated MP2020 `wbm_summary` (`DataFiles.wbm_summary`) |
| **WBM Geometry Optimization** | 256,963 structures | `wbm_computed_structure_entries` + `moyopy 0.22.0` (`symprec = 1e-2, 1e-5`) |
| **PhononDB-103 Thermal Conductivity** | 103 crystals (54,551 supercells) | `2024-11-09-phononDB-PBE-103-structures.extxyz` + `noNAC` κ reference |
| **Homonuclear Diatomics** | 92 elements (H–U) | `diatomics/diatomics-dft.json.gz` (PBE reference curves) |
| **Molecular Dynamics (NVT, 20 ps)** | 8 DynaMat v1.0 systems | `md/2026-06-29-dynamat-v1.0-reference-trajectories.h5` |

---

## 8. Upstream Data Sources, Licenses & Redistribution Policy

To respect upstream licensing and keep this repository lightweight, **raw third-party DFT databases are not redistributed in this repository**. Users reproducing full training from scratch should obtain the upstream public datasets directly from their official hosts under the respective licenses listed below:

| Resource | Role in AtomicFlow-F | Official Source | License |
| :--- | :--- | :--- | :--- |
| **Materials Project & MPtrj** | Static anchors, MPtrj trajectories & L1 DFT calibration (`mp-*` / `mvc-*`) | [materialsproject.org](https://materialsproject.org/) · [MPtrj (Figshare)](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842) | CC-BY-4.0 |
| **Alexandria & sAlex** | Static DFT equilibrium anchors & transmutation seeds (`agm*`) | [alexandria.icams.rub.de](https://alexandria.icams.rub.de/) · [sAlex (Meta FAIR / Hugging Face)](https://huggingface.co/datasets/fairchem/OMat24) | CC-BY-4.0 |
| **OMat24** | Non-equilibrium rattled trajectory parents (`omat24_spliced`) | [fair-chem / OMat24](https://huggingface.co/datasets/fairchem/OMat24) | CC-BY-4.0 |
| **Prophet-OAME-MBD** | Upstream 10L backbone initialization & offline training teacher (0 teacher weights/calls at inference) | [kairos-materials/prophet](https://github.com/kairos-materials/prophet) | MIT (code) / CC-BY-4.0 (weights) |
| **WBM (Matbench Discovery)** | Overlap screening, development feedback and protocol selection (`discovery`, `geo_opt`) | [janosh/matbench-discovery](https://github.com/janosh/matbench-discovery) | CC-BY-4.0 / MIT |
| **PhononDB-103** | Anharmonic thermal conductivity benchmark (0% supercell force/κ labels in training; development feedback disclosed under `phonons`) | [PhononDB (A. Togo)](https://github.com/atztogo/phonondb) · [Matbench Discovery](https://github.com/janosh/matbench-discovery) | CC-BY-4.0 |

> [!NOTE]
> **Attribution & Provenance**: AtomicFlow-F student training accesses only public `CC-BY-4.0` structures (`MPtrj`, `Alexandria`/`sAlex`, `OMat24`) and never directly accesses or redistributes upstream third-party proprietary or non-commercial DFT archives. All zero-leakage filtering (`prophet_flow/data/leakage_firewall.py`), data preparation & transmutation scripts (`scripts/data_prep/`), calibration (`scripts/prepare_mptrj_calibration.py`), and multi-stage training code (`scripts/train_atomicflow_f.sh`) are provided in this repository under the MIT License.
