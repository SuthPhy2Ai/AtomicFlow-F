"""CSR-Vectorized Composition-Clustered Batch Sampler & 5-Bucket Mixed-Regime Curriculum.

Indexes 800,000+ crystal records in <0.35s (<25 MB RAM) using Compressed Sparse Row (CSR)
sorted index arrays, grouping mini-batches by `composition_id` so each GPU batch contains:
1. Cross-progress & cross-regime same-basin positive pairs (`high_excitation` <-> `near_basin`
   views of same `basin_id`, preferentially anchoring hard-regime trajectories onto clean Tier-1
   `easy_med` near-basin views when available in `(composition_id, basin_id)`, or pairing
   WBM-scale and near-basin OTF inverse perturbations on `static_full_mpa` crystals);
2. Tier-1 same-composition cross-basin polymorph hard negatives (`composition_id` equal, `basin_id` !=);
3. Tier-2 GAD saddle/ridge decoys (`ridge_decoy` views with `is_saddle_or_ridge=True`);
4. Tier-3 cross-composition negatives across the rest of the batch (and DDP `all_gather`).

5 Canonical Physical Perturbation Buckets (`BUCKET_NAMES`):
  0. `easy_med`        : `climb_mode in {0, 1, 2, 3}` (Tier-1 GAD-saddle / Langevin / Wyckoff / CSP)
  1. `static_full_mpa` : `climb_mode == 7` (~750k MPtrj + sAlex static DFT equilibria with OTF inverse)
  2. `grad_ascent`     : `climb_mode == 4` (Pure `+grad E` Gradient Ascent `0.45-1.25 A`)
  3. `transmute`       : `climb_mode == 5` (WBM-safe Chemical Element-Substitution Shock `0.40-1.30 A`)
  4. `random_pack`     : `climb_mode == 6` (or `>=6` except `7`: High-Disorder Random Packing + Tunneling)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from torch.utils.data import Dataset, Sampler

SampleSpec = Tuple[int, str]

BUCKET_NAMES: Tuple[str, str, str, str, str] = (
    "easy_med",
    "static_full_mpa",
    "grad_ascent",
    "transmute",
    "random_pack",
)


def climb_mode_to_bucket(climb_mode: int) -> str:
    """Map integer `climb_mode` to one of the 5 canonical physical perturbation buckets."""
    m = int(climb_mode)
    if m <= 3:
        return "easy_med"
    if m == 7:
        return "static_full_mpa"
    if m == 4:
        return "grad_ascent"
    if m == 5:
        return "transmute"
    return "random_pack"


def _vectorized_climb_modes_to_bucket_ids(cmodes: np.ndarray) -> np.ndarray:
    """Vectorized C-speed mapping from `climb_mode` array -> int8 bucket index in `0..4`."""
    m = np.asarray(cmodes, dtype=np.int64)
    out = np.full(m.shape, 4, dtype=np.int8)  # default >=6 (except 7) -> 4 (random_pack)
    out[m <= 3] = 0
    out[m == 7] = 1
    out[m == 4] = 2
    out[m == 5] = 3
    return out


def _cosine_ease(alpha: float) -> float:
    a = min(max(float(alpha), 0.0), 1.0)
    return 0.5 * (1.0 - math.cos(math.pi * a))


@dataclass(frozen=True)
class CurriculumStepState:
    """Resolved 5-bucket sampling weights & dynamic 1-step jump probability at normalized step `u`."""

    u: float
    bucket_probs: Tuple[float, float, float, float, float]
    static_prob: float
    hard_prob: float
    one_step_prob: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "u": self.u,
            "bucket_probs": {k: float(v) for k, v in zip(BUCKET_NAMES, self.bucket_probs)},
            "curric_static_prob": self.static_prob,
            "curric_hard_prob": self.hard_prob,
            "curric_1step_prob": self.one_step_prob,
        }


class MixedRegimeCurriculum:
    """Smooth step-level 3-Phase curriculum over 5 perturbation buckets & `p_1step(u)`."""

    def __init__(
        self,
        enable: bool = False,
        stage1_steps: int = 4500,
        stage2_steps: int = 5000,
        stage3_steps: int = 2500,
        phase1_start_weights: Sequence[float] = (0.20, 0.40, 0.16, 0.16, 0.08),
        phase1_end_weights: Sequence[float] = (0.14, 0.30, 0.20, 0.20, 0.16),
        phase2_weights: Sequence[float] = (0.14, 0.28, 0.20, 0.20, 0.18),
        phase3_weights: Sequence[float] = (0.20, 0.30, 0.16, 0.20, 0.14),
        phase1_1step_range: Tuple[float, float] = (0.40, 0.58),
        phase2_1step_range: Tuple[float, float] = (0.58, 0.68),
        phase3_1step_prob: float = 0.62,
        phase3_ramp_fraction: float = 0.40,
    ) -> None:
        self.enable = bool(enable)
        self.stage1_steps = max(1, int(stage1_steps))
        self.stage2_steps = max(1, int(stage2_steps))
        self.stage3_steps = max(1, int(stage3_steps))
        self.default_total_steps = self.stage1_steps + self.stage2_steps + self.stage3_steps

        self.w_p1_start = self._norm5(phase1_start_weights)
        self.w_p1_end = self._norm5(phase1_end_weights)
        self.w_p2 = self._norm5(phase2_weights)
        self.w_p3 = self._norm5(phase3_weights)

        self.p1_1step_start = float(phase1_1step_range[0])
        self.p1_1step_end = float(phase1_1step_range[1])
        self.p2_1step_start = float(phase2_1step_range[0])
        self.p2_1step_end = float(phase2_1step_range[1])
        self.p3_1step = float(phase3_1step_prob)
        self.phase3_ramp_fraction = min(max(float(phase3_ramp_fraction), 1e-4), 1.0)

    @staticmethod
    def _norm5(vals: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.shape == (4,):
            # Backward-compatible 4-bucket layout (easy_med, grad_ascent, transmute, random_pack)
            arr = np.array([arr[0], 0.0, arr[1], arr[2], arr[3]], dtype=np.float64)
        if arr.shape != (5,) or np.any(arr < 0.0) or float(arr.sum()) <= 0.0:
            raise ValueError(f"Expected 5 (or legacy 4) non-negative weights with positive sum, got {vals}")
        return arr / float(arr.sum())

    @classmethod
    def from_config(
        cls,
        mc_cfg: Optional[Mapping[str, Any]],
        stage1_steps: int,
        stage2_steps: int,
        stage3_steps: int,
    ) -> "MixedRegimeCurriculum":
        if not mc_cfg:
            return cls(
                enable=False,
                stage1_steps=stage1_steps,
                stage2_steps=stage2_steps,
                stage3_steps=stage3_steps,
            )
        return cls(
            enable=bool(mc_cfg.get("enable", False)),
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            stage3_steps=stage3_steps,
            phase1_start_weights=tuple(mc_cfg.get("phase1_start_weights", (0.20, 0.40, 0.16, 0.16, 0.08))),
            phase1_end_weights=tuple(mc_cfg.get("phase1_end_weights", (0.14, 0.30, 0.20, 0.20, 0.16))),
            phase2_weights=tuple(mc_cfg.get("phase2_weights", (0.14, 0.28, 0.20, 0.20, 0.18))),
            phase3_weights=tuple(mc_cfg.get("phase3_weights", (0.20, 0.30, 0.16, 0.20, 0.14))),
            phase1_1step_range=tuple(mc_cfg.get("phase1_1step_range", (0.40, 0.58))),
            phase2_1step_range=tuple(mc_cfg.get("phase2_1step_range", (0.58, 0.68))),
            phase3_1step_prob=float(mc_cfg.get("phase3_1step_prob", 0.62)),
            phase3_ramp_fraction=float(mc_cfg.get("phase3_ramp_fraction", 0.40)),
        )

    def get_state(
        self,
        step: int,
        total_steps: Optional[int] = None,
        available_mask: Optional[np.ndarray] = None,
    ) -> CurriculumStepState:
        """Evaluate smooth 3-phase 5-bucket weights & `p_1step(u)` at global step `step`."""
        T = float(max(1, int(total_steps) if total_steps is not None else self.default_total_steps))
        u = min(max(float(step) / T, 0.0), 1.0)

        denom_stages = float(self.stage1_steps + self.stage2_steps + self.stage3_steps)
        u1 = float(self.stage1_steps) / denom_stages
        u2 = float(self.stage1_steps + self.stage2_steps) / denom_stages

        if u <= u1:
            a1 = _cosine_ease(u / max(u1, 1e-8))
            raw_w = (1.0 - a1) * self.w_p1_start + a1 * self.w_p1_end
            p_1step = (1.0 - a1) * self.p1_1step_start + a1 * self.p1_1step_end
        elif u <= u2:
            a2 = _cosine_ease((u - u1) / max(u2 - u1, 1e-8))
            raw_w = (1.0 - a2) * self.w_p1_end + a2 * self.w_p2
            p_1step = (1.0 - a2) * self.p2_1step_start + a2 * self.p2_1step_end
        else:
            span3 = max(1.0 - u2, 1e-8)
            a3 = _cosine_ease((u - u2) / (span3 * self.phase3_ramp_fraction))
            raw_w = (1.0 - a3) * self.w_p2 + a3 * self.w_p3
            p_1step = (1.0 - a3) * self.p2_1step_end + a3 * self.p3_1step

        if available_mask is not None:
            mask = np.asarray(available_mask, dtype=bool).reshape(-1)
            if mask.shape == (4,):
                mask = np.array([mask[0], False, mask[1], mask[2], mask[3]], dtype=bool)
            if mask.shape == (5,) and np.any(mask):
                masked_w = np.where(mask, raw_w, 0.0)
                w_sum = float(masked_w.sum())
                if w_sum > 1e-12:
                    raw_w = masked_w / w_sum
                else:
                    raw_w = mask.astype(np.float64) / float(mask.sum())
            else:
                raw_w = raw_w / float(raw_w.sum())
        else:
            raw_w = raw_w / float(raw_w.sum())

        p_1step = float(min(max(p_1step, 0.0), 1.0))
        probs_tuple = (
            float(raw_w[0]),
            float(raw_w[1]),
            float(raw_w[2]),
            float(raw_w[3]),
            float(raw_w[4]),
        )
        static_prob = float(probs_tuple[1])
        hard_prob = float(max(0.0, min(1.0, probs_tuple[2] + probs_tuple[3] + probs_tuple[4])))
        return CurriculumStepState(
            u=u,
            bucket_probs=probs_tuple,
            static_prob=static_prob,
            hard_prob=hard_prob,
            one_step_prob=p_1step,
        )


class CompositionClusteredBatchSampler(Sampler[List[SampleSpec]]):
    """CSR-vectorized clustered batch sampler yielding `(dataset_pos, role)` tuples (`<0.35s` for 800k rows)."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        basins_per_comp: int = 2,
        views_per_basin: int = 2,
        polymorph_oversample_prob: float = 0.50,
        ridge_injection_prob: float = 0.12,
        num_replicas: int = 1,
        rank: int = 0,
        drop_last: bool = True,
        seed: int = 42,
        mixed_curriculum: Optional[MixedRegimeCurriculum] = None,
    ) -> None:
        if batch_size < 2:
            raise ValueError("batch_size must be >= 2")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.basins_per_comp = max(1, int(basins_per_comp))
        self.views_per_basin = max(1, int(views_per_basin))
        self.polymorph_oversample_prob = float(polymorph_oversample_prob)
        self.ridge_injection_prob = float(ridge_injection_prob)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.mixed_curriculum = mixed_curriculum
        self._step_offset = 0
        self._total_steps = (
            mixed_curriculum.default_total_steps if mixed_curriculum is not None else 1
        )

        N = len(dataset)  # type: ignore[arg-type]
        if N == 0:
            raise ValueError("Cannot build CompositionClusteredBatchSampler on empty dataset")

        meta = getattr(dataset, "metadata", None)
        if meta and "composition_id" in meta and "basin_id" in meta:
            cids = np.asarray(meta["composition_id"], dtype=np.int64)
            bids = np.asarray(meta["basin_id"], dtype=np.int64)
            rflags = (
                np.asarray(meta["has_ridge_decoy"], dtype=bool)
                if "has_ridge_decoy" in meta
                else np.zeros(N, dtype=bool)
            )
            cmodes = (
                np.asarray(meta["climb_mode"], dtype=np.int64)
                if "climb_mode" in meta
                else np.zeros(N, dtype=np.int64)
            )
        else:
            cids = np.empty(N, dtype=np.int64)
            bids = np.empty(N, dtype=np.int64)
            rflags = np.zeros(N, dtype=bool)
            cmodes = np.zeros(N, dtype=np.int64)
            for pos in range(N):
                rec = dataset.read_raw_record(pos)  # type: ignore[attr-defined]
                cids[pos] = int(rec["composition_id"])
                bids[pos] = int(rec["basin_id"])
                rflags[pos] = bool(rec.get("has_ridge_decoy", False))
                cmodes[pos] = int(rec.get("climb_mode", 0))

        self.has_ridge_arr = rflags
        bkt_ids = _vectorized_climb_modes_to_bucket_ids(cmodes)
        self.bucket_counts = np.bincount(bkt_ids, minlength=5).astype(np.int64)
        self.available_bucket_mask = self.bucket_counts > 0

        # CSR grouping via single C-speed lexsort over (composition_id, basin_id, bucket_id)
        order = np.lexsort((bkt_ids, bids, cids)).astype(np.int32)
        c_s = cids[order]
        b_s = bids[order]
        k_s = bkt_ids[order]

        comp_change = np.empty(N, dtype=bool)
        comp_change[0] = True
        comp_change[1:] = c_s[1:] != c_s[:-1]
        comp_starts = np.flatnonzero(comp_change).astype(np.int32)
        comp_ends = np.empty_like(comp_starts)
        comp_ends[:-1] = comp_starts[1:]
        comp_ends[-1] = N
        U_c = len(comp_starts)

        basin_change = np.empty(N, dtype=bool)
        basin_change[0] = True
        basin_change[1:] = comp_change[1:] | (b_s[1:] != b_s[:-1])
        basin_starts = np.flatnonzero(basin_change).astype(np.int32)
        basin_ends = np.empty_like(basin_starts)
        basin_ends[:-1] = basin_starts[1:]
        basin_ends[-1] = N
        U_b = len(basin_starts)

        comp_first_basin = np.searchsorted(basin_starts, comp_starts).astype(np.int32)
        comp_last_basin = np.empty_like(comp_first_basin)
        comp_last_basin[:-1] = comp_first_basin[1:]
        comp_last_basin[-1] = U_b
        n_basins_per_comp = comp_last_basin - comp_first_basin

        self._p_sorted = order            # int32[N]: dataset_pos in sorted CSR order
        self._k_sorted = k_s              # int8[N] : bucket_id (0..4) in sorted CSR order
        self._basin_starts = basin_starts # int32[U_b]
        self._basin_ends = basin_ends     # int32[U_b]
        self._comp_first_basin = comp_first_basin  # int32[U_c]
        self._comp_last_basin = comp_last_basin    # int32[U_c]
        self._num_unique_comps = U_c

        self.all_comps = c_s[comp_starts]  # sorted unique composition_ids
        self._all_comp_indices = np.arange(U_c, dtype=np.int32)
        self._multi_basin_comp_indices = np.flatnonzero(n_basins_per_comp >= 2).astype(np.int32)
        self.multi_basin_comps = self.all_comps[self._multi_basin_comp_indices]

        # Per-bucket unique composition index arrays (into 0..U_c-1)
        row_comp_idx = np.repeat(self._all_comp_indices, comp_ends - comp_starts)
        self._bucket_comp_indices: List[np.ndarray] = []
        self._bucket_poly_comp_indices: List[np.ndarray] = []
        for b_id in range(5):
            if self.bucket_counts[b_id] == 0:
                empty_i32 = np.empty(0, dtype=np.int32)
                self._bucket_comp_indices.append(empty_i32)
                self._bucket_poly_comp_indices.append(empty_i32)
            else:
                b_cidx = np.unique(row_comp_idx[k_s == b_id]).astype(np.int32)
                self._bucket_comp_indices.append(b_cidx)
                self._bucket_poly_comp_indices.append(b_cidx[n_basins_per_comp[b_cidx] >= 2])

        effective_items = max(N, self.batch_size * self.num_replicas)
        total_batches = effective_items // (self.batch_size * self.num_replicas)
        if not self.drop_last and effective_items % (self.batch_size * self.num_replicas) != 0:
            total_batches += 1
        self._num_batches_per_rank = max(1, total_batches)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_progress(self, step_offset: int, total_steps: Optional[int] = None) -> None:
        """Synchronize global step offset & total curriculum horizon before creating DataLoader iterator."""
        self._step_offset = max(0, int(step_offset))
        if total_steps is not None:
            self._total_steps = max(1, int(total_steps))

    def get_progress_metrics(
        self,
        step: Optional[int] = None,
        fallback_one_step_prob: Optional[float] = None,
    ) -> Dict[str, float]:
        """Return exact `(curric_static_prob, curric_hard_prob, curric_1step_prob)` active at `step`."""
        q_step = self._step_offset if step is None else max(0, int(step))
        if self.mixed_curriculum is not None and self.mixed_curriculum.enable:
            st = self.mixed_curriculum.get_state(
                step=q_step,
                total_steps=self._total_steps,
                available_mask=self.available_bucket_mask,
            )
            return {
                "curric_static_prob": float(st.static_prob),
                "curric_hard_prob": float(st.hard_prob),
                "curric_1step_prob": float(st.one_step_prob),
            }
        tot = int(self.bucket_counts.sum())
        static_p = float(self.bucket_counts[1] / tot) if tot > 0 else 0.0
        hard_p = float(self.bucket_counts[2:].sum() / tot) if tot > 0 else 0.0
        static_1step = (
            float(fallback_one_step_prob)
            if fallback_one_step_prob is not None
            else float(getattr(self.dataset, "one_step_prob", 0.30))
        )
        return {
            "curric_static_prob": static_p,
            "curric_hard_prob": hard_p,
            "curric_1step_prob": static_1step,
        }

    def __len__(self) -> int:
        return self._num_batches_per_rank

    def __iter__(self) -> Iterator[List[SampleSpec]]:
        rng = np.random.default_rng(self.seed + 9973 * self.epoch + 131 * self.rank)
        p_sorted = self._p_sorted
        k_sorted = self._k_sorted
        b_starts = self._basin_starts
        b_ends = self._basin_ends
        c_first_b = self._comp_first_basin
        c_last_b = self._comp_last_basin
        rflags = self.has_ridge_arr

        # Static path (100% backward-compatible with V1.0 & Tier-1 ablations)
        if self.mixed_curriculum is None or not self.mixed_curriculum.enable:
            comp_perm = rng.permutation(self._all_comp_indices)
            cursor = 0
            n_poly = len(self._multi_basin_comp_indices)

            for _ in range(self._num_batches_per_rank):
                batch_specs: List[SampleSpec] = []
                while len(batch_specs) < self.batch_size:
                    if n_poly > 0 and rng.random() < self.polymorph_oversample_prob:
                        c_idx = int(self._multi_basin_comp_indices[int(rng.integers(0, n_poly))])
                    else:
                        c_idx = int(comp_perm[cursor % len(comp_perm)])
                        cursor += 1
                        if cursor % len(comp_perm) == 0:
                            comp_perm = rng.permutation(self._all_comp_indices)

                    bf = int(c_first_b[c_idx])
                    bl = int(c_last_b[c_idx])
                    nb = bl - bf
                    if nb <= self.basins_per_comp:
                        chosen_b = list(range(bf, bl))
                        if nb > 1:
                            rng.shuffle(chosen_b)
                    else:
                        chosen_b = (bf + rng.choice(nb, size=self.basins_per_comp, replace=False)).tolist()

                    for b_idx in chosen_b:
                        if len(batch_specs) >= self.batch_size:
                            break
                        bs = int(b_starts[b_idx])
                        be = int(b_ends[b_idx])
                        pool_len = be - bs
                        if self.views_per_basin >= 2 and (self.batch_size - len(batch_specs)) >= 2:
                            p1 = int(p_sorted[bs + int(rng.integers(0, pool_len))])
                            p2 = int(p_sorted[bs + int(rng.integers(0, pool_len))])
                            batch_specs.append((p1, "high_excitation"))
                            if bool(rflags[p2]) and rng.random() < self.ridge_injection_prob:
                                batch_specs.append((p2, "ridge_decoy"))
                            else:
                                batch_specs.append((p2, "near_basin"))
                        else:
                            p1 = int(p_sorted[bs + int(rng.integers(0, pool_len))])
                            batch_specs.append((p1, "any"))

                yield batch_specs[: self.batch_size]
            return

        # Dynamic 3-Phase 5-Bucket Mixed-Regime Curriculum path
        bkt_perms: List[np.ndarray] = [
            rng.permutation(c_arr) if len(c_arr) > 0 else c_arr
            for c_arr in self._bucket_comp_indices
        ]
        bkt_cursors = [0, 0, 0, 0, 0]

        for batch_idx in range(self._num_batches_per_rank):
            cur_step = self._step_offset + batch_idx
            st = self.mixed_curriculum.get_state(
                step=cur_step,
                total_steps=self._total_steps,
                available_mask=self.available_bucket_mask,
            )
            probs_arr = np.asarray(st.bucket_probs, dtype=np.float64)
            probs_arr = probs_arr / float(probs_arr.sum())
            p_1step = st.one_step_prob

            batch_specs = []
            while len(batch_specs) < self.batch_size:
                bkt_id = int(rng.choice(5, p=probs_arr))
                b_comps = bkt_perms[bkt_id]
                if len(b_comps) == 0:
                    c_idx = int(self._all_comp_indices[int(rng.integers(0, self._num_unique_comps))])
                else:
                    poly_c = self._bucket_poly_comp_indices[bkt_id]
                    if len(poly_c) > 0 and rng.random() < self.polymorph_oversample_prob:
                        c_idx = int(poly_c[int(rng.integers(0, len(poly_c)))])
                    else:
                        cur_c = bkt_cursors[bkt_id]
                        c_idx = int(b_comps[cur_c % len(b_comps)])
                        cur_c += 1
                        if cur_c % len(b_comps) == 0:
                            bkt_perms[bkt_id] = rng.permutation(self._bucket_comp_indices[bkt_id])
                        bkt_cursors[bkt_id] = cur_c

                bf = int(c_first_b[c_idx])
                bl = int(c_last_b[c_idx])

                # Partition basins of composition `c_idx` into those containing `bkt_id` vs sibling polymorph basins
                primary_b: List[int] = []
                sibling_b: List[int] = []
                for b_idx in range(bf, bl):
                    bs = int(b_starts[b_idx])
                    be = int(b_ends[b_idx])
                    # Fast O(log(be-bs)) or tiny-slice check since k_sorted[bs:be] is sorted ascending!
                    k_slice = k_sorted[bs:be]
                    pos_l = int(np.searchsorted(k_slice, bkt_id, side="left"))
                    if pos_l < len(k_slice) and int(k_slice[pos_l]) == bkt_id:
                        primary_b.append(b_idx)
                    else:
                        sibling_b.append(b_idx)

                if len(primary_b) > 1:
                    rng.shuffle(primary_b)
                if len(primary_b) < self.basins_per_comp and len(sibling_b) > 0:
                    if len(sibling_b) > 1:
                        rng.shuffle(sibling_b)
                    chosen_b = (primary_b + sibling_b)[: self.basins_per_comp]
                else:
                    chosen_b = primary_b[: self.basins_per_comp] if primary_b else sibling_b[: self.basins_per_comp]

                for b_idx in chosen_b:
                    if len(batch_specs) >= self.batch_size:
                        break
                    bs = int(b_starts[b_idx])
                    be = int(b_ends[b_idx])
                    k_slice = k_sorted[bs:be]

                    # Sub-slice for target bucket `bkt_id` (contiguous in sorted k_slice!)
                    bl_k = int(np.searchsorted(k_slice, bkt_id, side="left"))
                    br_k = int(np.searchsorted(k_slice, bkt_id, side="right"))
                    if br_k > bl_k:
                        p1 = int(p_sorted[bs + bl_k + int(rng.integers(0, br_k - bl_k))])
                    else:
                        p1 = int(p_sorted[bs + int(rng.integers(0, be - bs))])

                    # Sub-slice for Tier-1 `easy_med` (bucket 0, always at front of k_slice if present!)
                    br_easy = int(np.searchsorted(k_slice, 0, side="right"))

                    if self.views_per_basin >= 2 and (self.batch_size - len(batch_specs)) >= 2:
                        if br_easy > 0:
                            p2 = int(p_sorted[bs + int(rng.integers(0, br_easy))])
                        else:
                            p2 = int(p_sorted[bs + int(rng.integers(0, be - bs))])

                        role1 = (
                            "high_excitation_1step"
                            if rng.random() < p_1step
                            else "high_excitation_multistep"
                        )
                        if bool(rflags[p2]) and rng.random() < self.ridge_injection_prob:
                            role2 = "ridge_decoy"
                        else:
                            role2 = (
                                "near_basin_1step"
                                if rng.random() < p_1step
                                else "near_basin_multistep"
                            )
                        batch_specs.append((p1, role1))
                        batch_specs.append((p2, role2))
                    else:
                        role_single = "one_step" if rng.random() < p_1step else "chord"
                        batch_specs.append((p1, role_single))

            yield batch_specs[: self.batch_size]
