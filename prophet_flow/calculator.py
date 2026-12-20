"""Conservative ASE Calculator (EFS_G) for AtomicFlow V5.x (100% Zero-Teacher).

Backs Matbench Discovery shared ASE runners (``phonons``, ``diatomics``, ``md``)
using the unified 10-layer O(3)-equivariant Seq-ASVD potential energy surface
(``V51StatePure10LPES``). Supports both V5.1+ autonomous bundles
(``autonomous_champion.pt``) and standalone frozen L1 PES checkpoints
(``l1_healed_10l_pes.pt``) strictly inside ``ZeroTeacherFirewall(strict=True)``.
"""

from __future__ import annotations

import gc
import math
import traceback
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.utils.parametrize as parametrize
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

_RCUT_A = 7.0
_DEFAULT_MAX_EDGES_PER_SUBBATCH = 64_000
_OOM_SUBSTRINGS = (
    "out of memory",
    "cuda error: out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def _disable_tf32_defensively() -> None:
    """Ensure TF32 matmul stays disabled for full FP32/FP64 force fidelity.

    Uses PyTorch 2.9+ ``fp32_precision`` APIs when available and falls back to
    legacy ``allow_tf32`` flags without mixing the two APIs on the same backend.
    """
    if not torch.cuda.is_available():
        return
    matmul = torch.backends.cuda.matmul
    matmul_set = False
    if hasattr(matmul, "fp32_precision"):
        try:
            matmul.fp32_precision = "ieee"
            matmul_set = True
        except Exception:
            matmul_set = False
    if not matmul_set and hasattr(matmul, "allow_tf32"):
        matmul.allow_tf32 = False

    cudnn = getattr(torch.backends, "cudnn", None)
    if cudnn is not None:
        cudnn_set = False
        conv = getattr(cudnn, "conv", None)
        if conv is not None and hasattr(conv, "fp32_precision"):
            try:
                conv.fp32_precision = "ieee"
                cudnn_set = True
            except Exception:
                cudnn_set = False
        elif hasattr(cudnn, "fp32_precision"):
            try:
                cudnn.fp32_precision = "ieee"
                cudnn_set = True
            except Exception:
                cudnn_set = False
        if not cudnn_set and hasattr(cudnn, "allow_tf32"):
            cudnn.allow_tf32 = False


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_types: list[type[BaseException]] = [torch.cuda.OutOfMemoryError]
    if hasattr(torch, "OutOfMemoryError"):
        oom_types.append(torch.OutOfMemoryError)
    oom_tuple = tuple(oom_types)
    accel_err = getattr(torch, "AcceleratorError", None)
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, oom_tuple):
            return True
        if isinstance(cur, RuntimeError) or (accel_err is not None and isinstance(cur, accel_err)):
            msg = str(cur).lower()
            if any(tok in msg for tok in _OOM_SUBSTRINGS):
                return True
        cur = cur.__cause__ or cur.__context__
    return False


def _assert_no_poisoned_parametrize_cache(context: str) -> None:
    """Reject conservative autograd inside an inference-mode or pre-poisoned parametrize cache."""
    if getattr(parametrize, "_cache_enabled", 0) <= 0:
        return
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            f"{context}: cannot run conservative autograd inside an outer "
            "torch.inference_mode() + parametrize.cached() block because cached "
            "inference tensors cannot be saved for backward."
        )
    cache = getattr(parametrize, "_cache", None)
    if isinstance(cache, dict):
        for val in cache.values():
            if isinstance(val, torch.Tensor) and val.is_inference():
                raise RuntimeError(
                    f"{context}: active outer parametrize.cached() holds inference tensors "
                    "populated under torch.inference_mode(), which cannot be saved for backward."
                )


def _atoms_to_periodic_fp64(atoms: Atoms) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Convert an ASE ``Atoms`` object to ``(z, frac64, lat64, is_periodic)``.

    Periodic structures keep their exact cell in float64 with fractional
    coordinates wrapped into ``[0, 1)`` (guarding against ``np.mod(-eps, 1) == 1``).
    Fully non-periodic structures (e.g. open-boundary dimers) are centered in a
    cubic box padded by at least ``20.0 A`` (min side ``30.0 A``) so no atom
    interacts with its periodic image under the ``7.0 A`` cutoff.
    Mixed PBC is rejected.
    """
    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    if z.size > 0 and bool(np.any((z <= 0) | (z >= 119))):
        raise ValueError(f"Atomic numbers out of valid range [1, 118]: {z[(z <= 0) | (z >= 119)]}")
    pos64 = np.asarray(atoms.get_positions(), dtype=np.float64)
    if pos64.size > 0 and not np.isfinite(pos64).all():
        raise ValueError("Structure has non-finite atomic positions.")
    lat64 = np.asarray(atoms.cell.array, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)

    if bool(pbc.all()):
        if not np.isfinite(lat64).all() or abs(float(np.linalg.det(lat64))) <= 1.0e-8:
            raise ValueError("Periodic structure has degenerate (near-zero) or non-finite cell volume.")
        if len(pos64) == 0:
            return z, np.zeros((0, 3), dtype=np.float64), lat64, True
        frac64 = np.linalg.solve(lat64.T, pos64.T).T
        frac64 = np.mod(frac64, 1.0)
        frac64 = np.where(frac64 >= 1.0, 0.0, frac64)
        return z, frac64, lat64, True

    if not bool(pbc.any()):
        if len(pos64) == 0:
            return z, np.zeros((0, 3), dtype=np.float64), np.eye(3, dtype=np.float64) * 30.0, False
        span = float(np.max(pos64.max(axis=0) - pos64.min(axis=0)))
        box_len = max(30.0, span + 20.0)
        lat64 = np.eye(3, dtype=np.float64) * box_len
        center = 0.5 * (pos64.max(axis=0) + pos64.min(axis=0))
        frac64 = (pos64 - center + 0.5 * box_len) / box_len
        return z, frac64, lat64, False

    raise ValueError(
        f"AtomicFlowCalculator does not support mixed PBC: {tuple(bool(x) for x in pbc)}"
    )


def _estimate_directed_edges(atoms: Atoms, r_cut: float = _RCUT_A) -> int:
    """Conservative upper estimate of directed edges per structure for sub-batching."""
    n = len(atoms)
    if n == 0:
        return 1
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if bool(pbc.all()):
        vol = abs(float(np.linalg.det(np.asarray(atoms.cell.array, dtype=np.float64))))
        if not math.isfinite(vol) or vol <= 1.0e-8:
            return n * n
        sphere_vol = (4.0 / 3.0) * math.pi * (r_cut**3)
        est_deg = (n / vol) * sphere_vol
        return max(n, int(math.ceil(n * est_deg * 1.15)))
    return n * (n - 1)


def _assert_clean_compact_load(
    module: torch.nn.Module,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    context: str,
) -> None:
    if unexpected_keys:
        raise RuntimeError(
            f"{context}: unexpected state_dict keys ({len(unexpected_keys)}): "
            f"{list(unexpected_keys)[:10]}"
        )
    buf_and_param = dict(module.named_parameters())
    buf_and_param.update(dict(module.named_buffers()))
    bad_missing: list[str] = []
    for key in missing_keys:
        if ".tp." in key or key.endswith(".output_mask"):
            continue
        tensor = buf_and_param.get(key)
        if tensor is not None and tensor.numel() == 0:
            continue
        bad_missing.append(key)
    if bad_missing:
        raise RuntimeError(
            f"{context}: missing non-compact keys ({len(bad_missing)}): {bad_missing[:10]}"
        )


def _exit_firewall_safely(firewall: Any) -> None:
    try:
        firewall.__exit__(None, None, None)
    except Exception:
        pass


class AtomicFlowCalculator(Calculator):
    """Conservative ASE Calculator (``EFS_G``) for AtomicFlow V5.x (0 Teacher calls)."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | torch.device = "cuda",
        use_kernel: bool | None = None,
        enable_dft_corrector: bool = False,
        require_locked_sha256: bool = True,
        max_edges_per_subbatch: int = _DEFAULT_MAX_EDGES_PER_SUBBATCH,
        *,
        checkpoint: str | Path | None = None,
        weights_only: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if checkpoint_path is None:
            checkpoint_path = checkpoint
        elif checkpoint is not None and str(checkpoint_path) != str(checkpoint):
            raise ValueError("Pass only one of `checkpoint_path` or `checkpoint` (not conflicting values).")
        if checkpoint_path is None:
            raise TypeError("AtomicFlowCalculator() missing required argument: 'checkpoint_path'")

        from prophet_flow._vendor.prophet.model import resolve_use_kernel
        from prophet_flow.eval.zero_teacher_firewall import (
            V50_EXACT_TEACHER_PARAM_CEILING,
            ZeroTeacherFirewall,
        )
        from prophet_flow.models.v51_energy_trunk_asvd import (
            V51_BUNDLE_FORMAT_VERSION,
            V51EnergyTrunkASVDConfig,
            V51StatePure10LPES,
            load_autonomous_cascade_any_version,
            relocate_oeq_buffers_to_device,
        )

        if enable_dft_corrector:
            raise ValueError(
                "enable_dft_corrector=True is forbidden for conservative EFS_G evaluation."
            )
        if max_edges_per_subbatch < 1:
            raise ValueError(f"max_edges_per_subbatch must be >= 1, got {max_edges_per_subbatch}")

        if isinstance(device, str) and device.lower() == "auto":
            req_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            req_dev = torch.device(device)
        if req_dev.type == "mps":
            raise ValueError(
                "AtomicFlowCalculator requires float64 geometric/energy accumulation and does not "
                "support device='mps' (use device='cuda' or device='cpu')."
            )
        if req_dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device={str(device)!r} but CUDA is unavailable "
                "(pass device='cpu' or device='auto' explicitly to run without CUDA)."
            )
        if req_dev.type == "cuda" and req_dev.index is None:
            req_dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.device = req_dev

        self.use_kernel = resolve_use_kernel(use_kernel, device=self.device)
        self.enable_dft_corrector = False
        self.require_locked_sha256 = bool(require_locked_sha256)
        self.max_edges_per_subbatch = int(max_edges_per_subbatch)
        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint_realpath = str(Path(checkpoint_path).resolve(strict=True))
        self.cascade: Any = None
        self.checkpoint_kind: str = ""
        self.locked_energy_sha256: str = ""
        self.attestation: dict[str, Any] = {}

        _disable_tf32_defensively()
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        # Keep ZeroTeacherFirewall entered across the calculator's lifetime
        # (no per-step heap scan overhead, and audit log stays intact).
        self._firewall = ZeroTeacherFirewall(strict=True, check_heap_on_enter=True)
        self._firewall.__enter__()
        self._fw_finalizer = weakref.finalize(self, _exit_firewall_safely, self._firewall)
        try:
            with torch.inference_mode(False):
                payload = torch.load(
                    self.checkpoint_realpath,
                    map_location="cpu",
                    weights_only=bool(weights_only),
                )
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected dict checkpoint at {self.checkpoint_realpath}")

                fmt = str(payload.get("format_version") or "")
                expected_sha = payload.get("locked_energy_sha256")
                if fmt == V51_BUNDLE_FORMAT_VERSION:
                    if self.require_locked_sha256 and not expected_sha:
                        raise RuntimeError(
                            f"Bundle missing required locked_energy_sha256: {self.checkpoint_realpath}"
                        )
                    self.checkpoint_kind = "autonomous_bundle"
                    self.cascade = load_autonomous_cascade_any_version(
                        bundle_or_path=payload,
                        device=self.device,
                        use_kernel=self.use_kernel,
                        max_total_params=V50_EXACT_TEACHER_PARAM_CEILING,
                        weights_only=weights_only,
                    )
                    self.cascade.eval()
                    self.cascade.requires_grad_(False)
                    self.pes_model = self.cascade.pes_model
                    if not isinstance(self.pes_model, V51StatePure10LPES):
                        raise TypeError(
                            f"Expected V51StatePure10LPES in bundle, got {type(self.pes_model).__name__}"
                        )
                    digest = str(self.pes_model.compute_core_pes_sha256_digest())
                    if expected_sha and digest != str(expected_sha):
                        raise RuntimeError(
                            f"Bundle PES SHA-256 mismatch: loaded {digest} != expected {expected_sha}"
                        )
                    self.locked_energy_sha256 = digest
                    self.attestation = self._firewall.build_attestation(
                        modules=[self.cascade],
                        extra_shared_tensors=self.cascade.base_trunk_tensors.values(),
                        loaded_ckpt_paths=[self.checkpoint_realpath],
                        max_params=V50_EXACT_TEACHER_PARAM_CEILING,
                    )
                elif (
                    ("ema_pes_sd" in payload or "pes_state_dict" in payload)
                    and "arch_metadata" in payload
                    and "asvd_config" in payload
                    and not fmt
                ):
                    if self.require_locked_sha256 and not expected_sha:
                        raise RuntimeError(
                            f"Standalone L1 checkpoint missing required locked_energy_sha256 "
                            f"(use finalized l1_healed_10l_pes.pt, not best/latest.pt): "
                            f"{self.checkpoint_realpath}"
                        )
                    self.checkpoint_kind = "standalone_l1_pes"
                    meta = dict(payload["arch_metadata"])
                    asvd_cfg = V51EnergyTrunkASVDConfig.from_dict(payload["asvd_config"])
                    pes_sd = payload.get("ema_pes_sd") or payload["pes_state_dict"]
                    has_dir_head = any(k.startswith("direct_fs_head.") for k in pes_sd)
                    enable_dir = bool(payload.get("enable_direct_fs_head", has_dir_head))
                    pes = V51StatePure10LPES(
                        arch_metadata=meta,
                        use_kernel=self.use_kernel,
                        enable_direct_fs_head=enable_dir,
                    ).to(self.device)
                    pes.apply_asvd_parametrization_(asvd_cfg)
                    incompatible = pes.load_state_dict(pes_sd, strict=False)
                    _assert_clean_compact_load(
                        pes,
                        incompatible.missing_keys,
                        incompatible.unexpected_keys,
                        context=f"AtomicFlowCalculator({Path(self.checkpoint_realpath).name})",
                    )
                    relocate_oeq_buffers_to_device(pes, self.device)
                    pes.eval()
                    pes.requires_grad_(False)
                    digest = str(pes.compute_core_pes_sha256_digest())
                    if expected_sha and digest != str(expected_sha):
                        raise RuntimeError(
                            f"L1 PES SHA-256 mismatch: loaded {digest} != expected {expected_sha}"
                        )
                    self.pes_model = pes
                    self.locked_energy_sha256 = digest
                    # build_attestation calls assert_clean() and strict '<' verify_v50_parameter_cap_and_ptrs.
                    self.attestation = self._firewall.build_attestation(
                        modules=[self.pes_model],
                        loaded_ckpt_paths=[self.checkpoint_realpath],
                        max_params=V50_EXACT_TEACHER_PARAM_CEILING,
                    )
                else:
                    raise ValueError(
                        f"Unsupported AtomicFlow checkpoint (format_version={fmt!r}) at "
                        f"{self.checkpoint_realpath}; only V5.1+ bundles and finalized "
                        f"standalone L1 PES checkpoints are supported."
                    )
        except BaseException:
            self.close()
            raise

        # Alias for generic runtime inspection (e.g. matbench_discovery.runs.detect_runtime).
        self.model = self.pes_model

    def __enter__(self) -> "AtomicFlowCalculator":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        """Exit the active ZeroTeacherFirewall context cleanly."""
        if hasattr(self, "_fw_finalizer") and self._fw_finalizer.alive:
            self._fw_finalizer()

    def _forward_batch_conservative(
        self, atoms_list: Sequence[Atoms]
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[bool]]:
        if not self._fw_finalizer.alive:
            raise RuntimeError(
                "AtomicFlowCalculator is closed; ZeroTeacherFirewall is no longer active."
            )
        if not atoms_list:
            return (
                np.zeros((0,), dtype=np.float64),
                [],
                np.zeros((0, 3, 3), dtype=np.float64),
                [],
            )
        _assert_no_poisoned_parametrize_cache("AtomicFlowCalculator")

        with torch.inference_mode(False), torch.enable_grad():
            sp_list: list[torch.Tensor] = []
            frac_list: list[torch.Tensor] = []
            cell_list: list[torch.Tensor] = []
            batch_list: list[torch.Tensor] = []
            counts: list[int] = []
            periodic_flags: list[bool] = []

            for b_idx, atoms in enumerate(atoms_list):
                z_np, frac_np, lat_np, is_pbc = _atoms_to_periodic_fp64(atoms)
                n = int(z_np.shape[0])
                z_t = torch.from_numpy(z_np).to(self.device)
                sp_list.append(self.pes_model.map_atomic_numbers(z_t))
                # Keep frac/cell in float64 so 0.03 A displacements, edge lengths, SH,
                # and autograd probes retain full geometric precision before casting to p_dtype.
                frac_list.append(torch.from_numpy(frac_np).to(self.device))
                cell_list.append(torch.from_numpy(lat_np).to(self.device))
                batch_list.append(torch.full((n,), b_idx, dtype=torch.long, device=self.device))
                counts.append(n)
                periodic_flags.append(is_pbc)

            species = torch.cat(sp_list, dim=0)
            frac_coords = torch.cat(frac_list, dim=0)
            cell = torch.stack(cell_list, dim=0)
            batch = torch.cat(batch_list, dim=0)

            out = self.pes_model.forward_conservative(
                species=species,
                frac_coords=frac_coords,
                cell=cell,
                batch=batch,
                enable_dft_corrector=False,
                create_graph=False,
                compute_direct_fs=False,
            )
            energies = out["raw_energy_eV"].detach().cpu().numpy().astype(np.float64)
            forces_cat = out["forces_cons"].detach().cpu().numpy().astype(np.float64)
            stresses = out["stress_cons"].detach().cpu().numpy().astype(np.float64)

        forces_list: list[np.ndarray] = []
        offset = 0
        for n in counts:
            forces_list.append(forces_cat[offset : offset + n].copy())
            offset += n
        return energies, forces_list, stresses, periodic_flags

    def _predict_subbatch_with_oom_bisect(self, items: list[Atoms]) -> np.ndarray:
        """Evaluate equal-size supercells; bisect outside ``except`` so VRAM is freed."""
        hit_oom = False
        try:
            _, forces_list, _, _ = self._forward_batch_conservative(items)
            return np.stack(forces_list, axis=0)
        except Exception as exc:
            if not _is_cuda_oom(exc) or len(items) == 1:
                raise
            traceback.clear_frames(exc.__traceback__)
            hit_oom = True

        assert hit_oom
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        mid = len(items) // 2
        left = self._predict_subbatch_with_oom_bisect(items[:mid])
        right = self._predict_subbatch_with_oom_bisect(items[mid:])
        return np.concatenate([left, right], axis=0)

    def predict_forces_batch(self, atoms_list: Sequence[Atoms]) -> np.ndarray:
        """Evaluate conservative forces for equal-size supercells with edge-cap & OOM bisection."""
        items = list(atoms_list)
        if not items:
            return np.zeros((0, 0, 3), dtype=np.float64)
        n_atoms = len(items[0])
        if any(len(a) != n_atoms for a in items):
            raise ValueError("predict_forces_batch requires equal atom counts per structure.")
        est_edges = max(max(_estimate_directed_edges(a) for a in items), 1)
        edge_bs = max(self.max_edges_per_subbatch // est_edges, 1)
        if edge_bs >= len(items):
            return self._predict_subbatch_with_oom_bisect(items)
        chunks = [
            self._predict_subbatch_with_oom_bisect(items[i : i + edge_bs])
            for i in range(0, len(items), edge_bs)
        ]
        return np.concatenate(chunks, axis=0)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        explicit_props = properties is not None
        req_props = list(properties) if properties is not None else list(self.implemented_properties)
        super().calculate(atoms, req_props, list(system_changes))
        target = self.atoms
        if target is None:
            raise ValueError("atoms must not be None")
        if system_changes:
            # Clear stale cached results immediately when atoms changed (even if
            # the subsequent non-periodic stress guard raises PropertyNotImplementedError).
            self.results = {}
        if explicit_props and "stress" in req_props and not bool(np.asarray(target.pbc, dtype=bool).any()):
            raise PropertyNotImplementedError(
                "Stress is not defined for non-periodic structures in AtomicFlowCalculator."
            )
        # Clear cached results before inference so an exception cannot leave stale
        # step-(t-1) values paired with the updated step-t self.atoms.
        self.results = {}
        energies, forces_list, stresses, periodic_flags = self._forward_batch_conservative([target])
        energy_ev = float(energies[0])
        is_pbc = periodic_flags[0]
        results: dict[str, Any] = {
            "energy": energy_ev,
            "free_energy": energy_ev,
            "forces": forces_list[0],
        }
        if is_pbc:
            results["stress"] = full_3x3_to_voigt_6_stress(stresses[0])
        elif explicit_props and "stress" in req_props:
            raise PropertyNotImplementedError(
                "Stress is not defined for non-periodic structures in AtomicFlowCalculator."
            )
        self.results = results
