# Datasets, Provenance & Zero-Leakage Protocol

This document provides the complete data inventory, provenance accounting, zero-leakage verification, and disk schema for reproducing **AtomicFlow-F** (V5.3c).

---

## 1. Training Lineage & Corpus Summary

### Upstream Pretrained Teacher Lineage

**AtomicFlow-F** initializes its 10-layer O(3)-equivariant `Seq-ASVD` trunk from the public **[Prophet-OAME-MBD](https://github.com/kairos-materials/prophet)** backbone (`targets: EFS_G`, pretrained on `MPtrj`, `OMat24`, `sAlex`, and `ELEMENTA` with WBM overlap removed). During student training, frozen `Prophet-OAME-MBD` acts as the offline relaxation trajectory teacher and finite-difference PES oracle; **at inference, zero teacher weights are loaded and zero teacher calls are executed** (programmatically enforced by `ZeroTeacherFirewall(strict=True)`).

### Student Training Data: Deduplicated Parent Crystal Inventory

To avoid inflating dataset counts with data augmentation, all multi-view climbing perturbations, multi-frame relaxation snapshots, and multi-element transmuted trajectories are deterministically folded back to their **unique underlying DFT parent crystal ID** (`mp-*` / `mvc-*` / `mp15w-*` / `agm*`). Across all **8 disk training pools** (`1,072,467` raw records; `1,072,352` active records after runtime zero-leakage filtering), AtomicFlow-F directly accesses **725,317 unique public DFT parent crystals**:

| Counting Scope | Active Records / Frames | Unique Parent Crystals | Materials Project | Alexandria (`agm*`) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1. Full 8-Pool Union (Filtered)** | 1,072,352 | **725,317** | 126,508 | 598,809 | Primary audited scope across all 8 training pools |
| **2. Pure Non-Transmuted Parents** | 1,007,140 | 725,316 | 126,507 | 598,809 | 65,212 transmuted trajectories reuse existing seeds (+1 seed) |
| **3. V5.3c Active Subset (L1 Near-Eq)** | 1,014,851 | 722,869 | 124,060 | 598,809 | L1 uses 102,449 near-equilibrium frames (`fmax <= 0.40 eV/Å`, `stress <= 35 kbar`) |
| **4. Flow Training Pool Only (7 LMDBs)** | 912,402 | 715,029 | 116,220 | 598,809 | Excludes 10,288 MPtrj parents unique to L1 calibration |
| **5. Offline Teacher Trajectory Pools (5 LMDBs)** | 208,788 | 136,776 | 21,462 | 115,314 | 91.7% (125,370) also appear in the static DFT anchor pools |

---

## 2. Pool-by-Pool Breakdown (8 Training Pools)

| Pool Directory (under `./data_store/`) | Role | Raw Records | Runtime Excluded | Active Records | Unique Parents | Description |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `tier2_hard_regime/lmdb_train_combined` | Flow + L1 | 74,681 | 0 | 74,681 | 35,803 | Multi-mode inverse-climbing trajectories + 3,875 single-element substitutions |
| `exp_dft_tail_splicing/lmdb_train_spliced` | Flow + L1 | 12,000 | 3 | 11,997 | 11,997 | Hard-tail DFT trajectory splicing (1:1 real MP parents) |
| `omat24_spliced/lmdb_train_omat24_spliced` | Flow + L1 | 60,773 | 0 | 60,773 | 55,726 | OMat24 rattled-300/500/1000 sub-frame trajectories |
| `v27_multi_transmute/lmdb_train_multi_transmute` | Flow | 20,324 | 2 | 20,322 | 19,945 | Multi-element transmuted (`k = 2..5`) trajectories folded to parent seeds |
| `v40_p3_multi_transmute_extra40k/lmdb_train_multi_transmute` | Flow | 41,015 | 0 | 41,015 | 39,433 | Extended multi-element hard-basin transmuted trajectories |
| `full_mpa_static_base/lmdb_static_train` | Static Anchor | 580,174 | 60 | 580,114 | 580,114 | MP + Alexandria static DFT equilibria (online strain/sublattice noise during training) |
| `omat24_spliced/lmdb_static_salex_train` | Static Anchor | 123,500 | 0 | 123,500 | 123,500 | sAlex static DFT equilibria (disjoint from `full_mpa`) |
| `v50_autonomous_calib/v50_mptrj_dft_frames.pt` | L1 PES | 160,000 | 50 | 159,950 | 76,943 | MPtrj DFT relaxation frames (102,449 near-eq frames / 61,754 parents active in L1) |
| **Global Deduplicated Union** | **All** | **1,072,467** | **115** | **1,072,352** | **725,317** | **Zero unrecognized IDs; average augmentation factor 1.48×** |

### Cross-Database Deduplication Lower Bound

Among the 725,317 unique parent IDs, 125,048 are `mp-*`, 4 are `mvc-*`, 1,456 are unlabeled `mp15w` rows, and 598,809 are Alexandria `agm*`. Even under an adversarial upper-bound cross-database match between Materials Project and Alexandria by `(reduced_formula, spacegroup)` (807 pairs) plus pure reduced formula for unannotated static entries (10,624 pairs, total 11,431 = 1.58%), the conservative physical lower bound remains **712,430–713,886 distinct DFT parent crystals**.

---

## 3. Triple Zero-Leakage Protocol

Leakage prevention is enforced programmatically at both dataset construction (`prophet_flow/data/leakage_firewall.py`) and training runtime (`scripts/73_train_v53c_cascade.py`):

1. **WBM Test Set (256,963 crystals / 215,488 unique prototypes)**:
   - `WBMLeakageFirewall` checks every generated/synthetic/non-MP structure against all 168,150 WBM reduced formulas, 276,531 `moyopy` (`symprec=1e-2`) prototypes, and 362,561 (`symprec=1e-5`) prototypes.
   - Binary disk scan verified **0 WBM prototype hits** across all synthetic transmutation pools (`v27_multi_transmute`, `v40_p3_multi_transmute_extra40k`), `omat24_spliced`, `salex_static`, `full_mpa`, `v50_mptrj_dft_frames.pt`, and `Val 2,000`.
2. **PhononDB-103 (103 crystals)**:
   - **0%** of PhononDB-103 anharmonic supercell force sets or thermal conductivity targets appear anywhere in training or validation.
   - Runtime ID filtering (`3,394` forbidden IDs combining `Val 2,000` tokens + all `103` PhononDB-103 `mp-*` IDs) explicitly removes **65 LMDB records** and **50 MPtrj frames** across Stages L1, L3, and L4.
   - *Transparent provenance note*: Upstream `Prophet-OAME-MBD` was pretrained on standard public `MPtrj` (like all other `MPtrj`/`OAM` models on the leaderboard), and 14 `row-<rid>` alias entries in `tier2` map to static MP equilibrium cells (2 in `Val 2,000`, 12 in `PhononDB-103`, 0 in WBM). No PhononDB-103 supercell forces or κ values are ever used.
3. **Offline Validation Set (`Val 2,000`)**:
   - Within every training stage, intra-run checkpoint selection, early stopping, and the controlled `K = 2` vs `K = 3` tournament are performed exclusively on offline `Val 2,000` (`val_2000_pairs.pt` + `val_2000_pes_phonon_ref.pt`, zero WBM overlap; `phonon_twins_256` has 0 ID and 0 formula overlap with PhononDB-103).

### Benchmark Transparency (`test_set_informed: [discovery, phonons]`)

Under the `matbench-discovery` metadata schema, `test_set_informed` covers not only test data in training, but also benchmark evaluation feedback from earlier related checkpoints that informed architectural, loss, or training-stage design:
- **Zero test data in training**: As documented above, 0% of WBM structures/labels and 0% of PhononDB-103 supercell force/κ labels enter AtomicFlow-F training (with the transparent provenance note on upstream `MPtrj` pretraining and the 12 `row-<rid>` static MP alias entries).
- **Cross-generation diagnostic feedback**: Aggregate error analyses of earlier checkpoints (`V3.6` WBM false negatives; `V5.2` anharmonic `FC3` and equilibrium-stress errors on polar rocksalts such as `NaF`/`AgBr`, plus off-equilibrium overbinding diagnostics across `L1a → L1b → L1c`) informed the V5.3 5-point localized supercell anharmonic loss, anti-overbinding anchor, and trunk-continuation schedule. Accordingly, Matbench Discovery submissions transparently disclose `test_set_informed: [discovery, phonons]`.

---

## 4. Data Formats & Preparation Commands

### LMDB Trajectory Schema (`prophet_flow/data/trajectory_lmdb.py`)

Each LMDB directory contains `data.mdb` + `meta_index.parquet`. Each serialized sample stores:
- `material_id` (`str`): Parent crystal identifier.
- `atomic_numbers` (`int64[N]`): Atomic numbers `Z ∈ [1, 118]`.
- `frac_0`, `cell_0` (`float32[N, 3]`, `float32[3, 3]`): Initial unrelaxed fractional coordinates and lattice matrix (Å).
- `frac_1`, `cell_1` (`float32[N, 3]`, `float32[3, 3]`): Target equilibrium fractional coordinates and lattice matrix (Å).
- Optional intermediate trajectory snapshots and `is_dft` / `is_static` flags for curriculum sampling.

### Preparing the L1 MPtrj Calibration & Validation Sidecar

```bash
# Build v50_mptrj_dft_frames.pt and val_2000_pes_phonon_ref.pt from MPtrj + Val 2,000
python scripts/62_prepare_v50_mptrj_calibration.py --help
```

---

## 5. Official Evaluation Benchmarks

| Benchmark | Size | Reference Files (`matbench-discovery >= 1.4.0`) |
| :--- | ---: | :--- |
| **WBM Discovery** | 256,963 total / 215,488 unique | `2026-11-19` updated MP2020 `wbm_summary` (`DataFiles.wbm_summary`) |
| **WBM Geometry Optimization** | 256,963 structures | `wbm_computed_structure_entries` + `moyopy 0.22.0` (`symprec = 1e-2, 1e-5`) |
| **PhononDB-103 Thermal Conductivity** | 103 crystals (54,551 supercells) | `2024-11-09-phononDB-PBE-103-structures.extxyz` + `noNAC` κ reference |

---

## 6. Upstream Data Sources, Licenses & Redistribution Policy

To respect upstream licensing and keep this repository lightweight, **raw third-party DFT databases are not redistributed in this repository**. Users reproducing full training from scratch should obtain the upstream public datasets directly from their official hosts under the respective licenses listed below:

| Resource | Role in AtomicFlow-F | Official Source | License |
| :--- | :--- | :--- | :--- |
| **Materials Project & MPtrj** | Static anchors & L1 DFT calibration (`mp-*` / `mvc-*`) | [materialsproject.org](https://materialsproject.org/) · [MPtrj (Figshare)](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842) | CC-BY-4.0 |
| **Alexandria & sAlex** | Static DFT equilibrium anchors (`agm*`) | [alexandria.icams.rub.de](https://alexandria.icams.rub.de/) · [sAlex (Meta FAIR / Hugging Face)](https://huggingface.co/datasets/fairchem/OMat24) | CC-BY-4.0 |
| **OMat24** | Non-equilibrium rattled trajectory parents (`omat24_spliced`) | [fair-chem / OMat24](https://huggingface.co/datasets/fairchem/OMat24) | CC-BY-4.0 |
| **Prophet-OAME-MBD** | Upstream 10L backbone initialization & offline training teacher (0 teacher weights/calls at inference) | [kairos-materials/prophet](https://github.com/kairos-materials/prophet) | MIT (code) / CC-BY-4.0 (weights) |
| **WBM (Matbench Discovery)** | Benchmark evaluation & zero-leakage exclusion only (0% WBM structures/labels in training; earlier-generation diagnostics informed architecture/loss design — disclosed via `test_set_informed: [discovery, phonons]`) | [janosh/matbench-discovery](https://github.com/janosh/matbench-discovery) | CC-BY-4.0 / MIT |
| **PhononDB-103** | Anharmonic thermal conductivity benchmark (0% supercell force/κ labels in training; aggregate diagnostics from earlier checkpoints informed L1 loss/stage design — disclosed via `test_set_informed: [discovery, phonons]`) | [PhononDB (A. Togo)](https://github.com/atztogo/phonondb) · [Matbench Discovery](https://github.com/janosh/matbench-discovery) | CC-BY-4.0 |

> [!NOTE]
> **Attribution & Provenance**: AtomicFlow-F student training accesses only public `CC-BY-4.0` structures (`MPtrj`, `Alexandria`/`sAlex`, `OMat24`) and never directly accesses or redistributes upstream third-party proprietary or non-commercial DFT archives. All zero-leakage filtering (`prophet_flow/data/leakage_firewall.py`), calibration (`scripts/62_prepare_v50_mptrj_calibration.py`), and multi-stage training code (`scripts/train_atomicflow_f.sh`) are provided in this repository under the MIT License.

