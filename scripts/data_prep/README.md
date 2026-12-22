# Data Preparation, Transmutation & Zero-Leakage Audit Scripts

This directory contains the complete dataset construction, chemical transmutation, zero-WBM-leakage verification, and training-manifest export scripts used for **AtomicFlow-F (V5.3c)**.

## Script Inventory

| Script | Role | Output Pool / Artifact |
| :--- | :--- | :--- |
| `09_build_full_mpa_static_base.py` | Curates static DFT equilibria from Materials Project (`mp15w`) and Alexandria (`Alex-MP-20`) under Three-Gate `WBMLeakageFirewall` filtering (Gate 1 strict reduced-formula exclusion on all non-MP / non-MPtrj entries; Gate 2 primitive-cell Cheshire `moyopy`+`spglib`+AFLOW exclusion on MP entries; Gate 3 composition-disjoint train/val split). | `data_store/full_mpa_static_base/lmdb_static_{train,val}` |
| `06_generate_hard_regime_trajectories.py` | Generates inverse-climbing hard-regime trajectories (`climb_mode=4` gradient ascent, `climb_mode=5` **3,875 single-element (`k=1`) chemical transmutations**, `climb_mode=6` high-disorder packing) relaxed offline with frozen `Prophet-OAME-MBD` (`BatchedProphetFIRE`, `fmax <= 0.03 eV/Å`), then merges with Tier-1 into `lmdb_train_combined`. | `data_store/tier2_hard_regime/lmdb_train_combined` |
| `10_pilot_dft_tail_splicing.py` | Generates hard-tail DFT-spliced relaxation trajectories (`11,997` active records) from non-WBM training anchors. | `data_store/exp_dft_tail_splicing/lmdb_train_spliced` |
| `12_build_omat24_spliced_lmdb.py` | Extracts disjoint `sAlex` static equilibria (`123,500` active records) and OMat24/sAlex rattled relaxation trajectories (`60,773` active records) with smooth C¹ Hermite DFT-tail splicing under Gate 1/3 filtering. | `data_store/omat24_spliced/lmdb_{static_salex_train,train_omat24_spliced}` |
| `20_build_multi_element_transmute.py` | Generates multi-element (`k ∈ {2, 3, 4, 5}`) combinatorial chemical transmutations (`20,322` active in `v27_multi_transmute` + `41,015` active in `v40_p3_multi_transmute_extra40k`) from clean non-WBM train-only MP + Alexandria anchors using first-principles periodic-table similarity groups and superlattice site-splitting, relaxed offline with `BatchedProphetFIRE` under 3-stage `WBMLeakageFirewall` filtering. | `data_store/v27_multi_transmute/` & `data_store/v40_p3_multi_transmute_extra40k/` |
| `10_verify_zero_wbm_leakage.py` | Independent pure-CPU `pymatgen.core.Composition` auditor verifying zero non-MP WBM reduced-formula overlap and zero train/val composition overlap across all LMDBs. | `zero_leakage_audit_proof.json` |
| `audit_independent_parent_crystals.py` | Cryptographically attested parent-crystal deduplication auditor reproducing exact V5.3c runtime exclusion counts (`3,394` forbidden tokens, `1,072,352` active records, `725,317` unique DFT parent crystals). | `independent_parent_crystals_audit_certificate.json` |
| `export_training_manifest.py` | Exports the complete list of all `1,072,352` active training records (`training_structures_manifest.tsv.gz`), all `725,317` unique parent IDs (`unique_parent_crystals_725317.tsv.gz`), and all `65,212` synthetic transmuted initial+relaxed crystal structures (`transmuted_structures_65212.jsonl.gz`). | Release provenance archives + `results/manifest_export_summary.json` |
| `verify_wbm_overlap_from_manifest.py` | Independently audits the exported training manifest and `65,212` transmuted structure archive (plus optional full disk Gate-2 check on MP pools) against the latest official `matbench-discovery` WBM reference (`2026-11-19-wbm-summary.csv.gz` + `moyopy 0.22.0`). | `results/wbm_overlap_audit_manifest.json` |

## Independent Verification Commands

To independently verify zero WBM overlap on the published training list and `65,212` transmuted structures (CPU only, no GPU or training LMDBs required):

```bash
python scripts/data_prep/verify_wbm_overlap_from_manifest.py \
  --manifest-tsv-gz ./release_assets/training_structures_manifest.tsv.gz \
  --transmuted-jsonl-gz ./release_assets/transmuted_structures_65212.jsonl.gz \
  --wbm-summary-csv ./data/wbm/2026-11-19-wbm-summary.csv.gz \
  --wbm-moyo-1e2-csv ./data/wbm/2026-11-19-dft-geo-opt-symprec=1e-2-moyo=0.22.0.csv.gz \
  --wbm-moyo-1e5-csv ./data/wbm/2026-11-19-dft-geo-opt-symprec=1e-5-moyo=0.22.0.csv.gz \
  --out-json ./wbm_overlap_check.json
```

All overlap filter logic is implemented in [`prophet_flow/data/leakage_firewall.py`](../../prophet_flow/data/leakage_firewall.py).
