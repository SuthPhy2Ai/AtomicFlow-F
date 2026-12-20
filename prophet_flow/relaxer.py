"""5-Step Force-Free Quotient-Manifold Flow Relaxer + Terminal Readout API for AtomicFlow-F.

Protocol (Matbench Discovery WBM Discovery & Geometry Optimization, ``IS2RE-SR``):
  1. Starting from each unrelaxed 3D periodic crystal, execute strictly ``5``
     forward-only flow updates (Macro ``K = 2`` + Riemannian Micro ``K = 3``,
     ``0`` force/stress feedback steps, ``0`` FIRE / L-BFGS steps).
  2. Perform ``1`` terminal single-point readout on the final (5th-step) frame
     for total energy (exact FP64-summed) and auxiliary direct force/stress
     diagnostics, then **stop immediately** (``n_steps = 5``, ``converged = None``).
  3. Optionally (``compute_conservative_forces=True``), evaluate exact
     conservative forces (``F = -dE/dr``) and Born-Huang virial stress on that
     exact final frame as a single-point readout only—**never** updating geometry.

All model loading and inference run strictly inside ``ZeroTeacherFirewall(strict=True)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import gc
from pathlib import Path
import traceback
from typing import Any
import weakref

from ase import Atoms
import numpy as np
import torch
import torch.nn.utils.parametrize as parametrize

from prophet_flow.calculator import (
    _assert_no_poisoned_parametrize_cache,
    _disable_tf32_defensively,
    _exit_firewall_safely,
    _is_cuda_oom,
)
from prophet_flow.eval.zero_teacher_firewall import (
    V50_EXACT_TEACHER_PARAM_CEILING,
    ZeroTeacherFirewall,
    max_force_per_graph,
    stress_voigt_inf_gpa,
)


def _wrap_frac_fp32(frac_arr: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinates cleanly into ``[0, 1)`` in float32."""
    f64 = np.mod(np.asarray(frac_arr, dtype=np.float64), 1.0)
    f64 = np.where((f64 >= 1.0) | (f64 < 0.0), 0.0, f64)
    f32 = f64.astype(np.float32, copy=False)
    return np.where((f32 >= 1.0) | (f32 < 0.0), np.float32(0.0), f32)


def _validate_periodic_crystal(
    atoms: Atoms,
    supported_z: frozenset[int],
    idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate a single 3D periodic crystal on CPU prior to tensor transfer."""
    mat_id = atoms.info.get("material_id", f"index={idx}")
    if len(atoms) == 0:
        raise ValueError(f"Structure {mat_id!r} has 0 atoms; AtomicFlowRelaxer requires non-empty 3D crystals.")
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not bool(pbc.all()):
        raise ValueError(
            f"Structure {mat_id!r} has pbc={tuple(bool(x) for x in pbc)}; "
            "AtomicFlowRelaxer requires full 3D PBC (use AtomicFlowCalculator for non-periodic molecules)."
        )
    lat64 = np.asarray(atoms.cell.array, dtype=np.float64)
    if not np.isfinite(lat64).all() or abs(float(np.linalg.det(lat64))) <= 1.0e-8:
        raise ValueError(f"Structure {mat_id!r} has a degenerate or non-finite unit cell.")
    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    if bool(np.any((z <= 0) | (z >= 119))):
        bad = sorted(set(int(v) for v in z[(z <= 0) | (z >= 119)]))
        raise ValueError(f"Structure {mat_id!r} has out-of-range atomic numbers: {bad}")
    unsupported = sorted(set(int(v) for v in z if int(v) not in supported_z))
    if unsupported:
        raise ValueError(f"Structure {mat_id!r} has unsupported atomic numbers: {unsupported}")
    pos64 = np.asarray(atoms.get_positions(), dtype=np.float64)
    if not np.isfinite(pos64).all():
        raise ValueError(f"Structure {mat_id!r} has non-finite atomic coordinates.")
    frac64 = np.linalg.solve(lat64.T, pos64.T).T
    frac32 = _wrap_frac_fp32(frac64)
    lat32 = lat64.astype(np.float32, copy=False)
    return z, frac32, lat32


def _split_chunks_by_atoms(
    items: Sequence[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]],
    batch_size: int,
    max_batch_atoms: int,
) -> list[list[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]]]:
    chunks: list[list[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]]] = []
    cur: list[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]] = []
    cur_atoms = 0
    for entry in items:
        n = int(entry[2].shape[0])
        if cur and (len(cur) >= batch_size or cur_atoms + n > max_batch_atoms):
            chunks.append(cur)
            cur = []
            cur_atoms = 0
        cur.append(entry)
        cur_atoms += n
    if cur:
        chunks.append(cur)
    return chunks


@dataclass(frozen=True)
class RelaxationResult:
    """Immutable result of 5-step force-free flow relaxation + terminal single-point readout."""

    relaxed_atoms: Atoms
    energy_eV: float
    energy_per_atom_eV: float
    n_steps: int
    converged: None
    direct_forces_eV_A: np.ndarray
    direct_stress_eV_A3: np.ndarray
    direct_fmax_eV_A: float
    direct_smax_GPa: float
    conservative_forces_eV_A: np.ndarray | None = None
    conservative_stress_eV_A3: np.ndarray | None = None
    teacher_calls: int = 0
    teacher_fire_steps: int = 0
    material_id: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar metadata for logging or benchmark exports."""
        out: dict[str, Any] = {
            "material_id": self.material_id,
            "num_atoms": len(self.relaxed_atoms),
            "energy_eV": float(self.energy_eV),
            "energy_per_atom_eV": float(self.energy_per_atom_eV),
            "n_steps": int(self.n_steps),
            "converged": self.converged,
            "direct_fmax_eV_A": float(self.direct_fmax_eV_A),
            "direct_smax_GPa": float(self.direct_smax_GPa),
            "teacher_calls": int(self.teacher_calls),
            "teacher_fire_steps": int(self.teacher_fire_steps),
        }
        if self.conservative_forces_eV_A is not None:
            f_norms = np.linalg.norm(self.conservative_forces_eV_A, axis=-1)
            out["conservative_fmax_eV_A"] = float(f_norms.max()) if f_norms.size else 0.0
        if self.conservative_stress_eV_A3 is not None:
            out["conservative_smax_GPa"] = float(
                stress_voigt_inf_gpa(self.conservative_stress_eV_A3)
            )
        return out


class AtomicFlowRelaxer:
    """Zero-teacher 5-step force-free flow relaxer + terminal single-point readout (0 FIRE steps)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "auto",
        use_kernel: bool | None = None,
        require_locked_sha256: bool = True,
        default_batch_size: int = 48,
        default_max_batch_atoms: int = 2048,
        max_total_params: int = V50_EXACT_TEACHER_PARAM_CEILING,
        weights_only: bool = True,
    ) -> None:
        from prophet_flow._vendor.prophet.model import resolve_use_kernel
        from prophet_flow.models.v51_energy_trunk_asvd import (
            V51_BUNDLE_FORMAT_VERSION,
            V51AutonomousEnergyFirstCascade,
            V51StatePure10LPES,
            load_autonomous_cascade_any_version,
        )

        if default_batch_size < 1:
            raise ValueError(f"default_batch_size must be >= 1, got {default_batch_size}")
        if default_max_batch_atoms < 1:
            raise ValueError(f"default_max_batch_atoms must be >= 1, got {default_max_batch_atoms}")

        if isinstance(device, str) and device.lower() == "auto":
            req_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            req_dev = torch.device(device)
        if req_dev.type == "mps":
            raise ValueError(
                "AtomicFlowRelaxer requires float64 energy accumulation and does not "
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
        self.require_locked_sha256 = bool(require_locked_sha256)
        self.default_batch_size = int(default_batch_size)
        self.default_max_batch_atoms = int(default_max_batch_atoms)
        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint_realpath = str(Path(checkpoint_path).resolve(strict=True))
        self.locked_energy_sha256: str = ""
        self.attestation: dict[str, Any] = {}
        self._batch_call_count: int = 0

        _disable_tf32_defensively()
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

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
                if fmt != V51_BUNDLE_FORMAT_VERSION:
                    raise ValueError(
                        f"AtomicFlowRelaxer requires a full V5.1+ autonomous flow bundle "
                        f"(format_version={V51_BUNDLE_FORMAT_VERSION!r}), got {fmt!r} at "
                        f"{self.checkpoint_realpath}. Standalone L1 PES checkpoints only support "
                        "AtomicFlowCalculator."
                    )
                expected_sha = payload.get("locked_energy_sha256")
                if self.require_locked_sha256 and not expected_sha:
                    raise RuntimeError(
                        f"Bundle missing required locked_energy_sha256: {self.checkpoint_realpath}"
                    )
                cascade = load_autonomous_cascade_any_version(
                    bundle_or_path=payload,
                    device=self.device,
                    use_kernel=self.use_kernel,
                    max_total_params=int(max_total_params),
                    weights_only=weights_only,
                )
                if not isinstance(cascade, V51AutonomousEnergyFirstCascade):
                    raise TypeError(
                        f"Expected V51AutonomousEnergyFirstCascade, got {type(cascade).__name__}"
                    )
                if not isinstance(cascade.pes_model, V51StatePure10LPES):
                    raise TypeError(
                        f"Expected V51StatePure10LPES, got {type(cascade.pes_model).__name__}"
                    )
                cascade.eval()
                cascade.requires_grad_(False)
                if int(cascade.macro_steps) < 1 or int(cascade.micro_steps) < 1:
                    raise ValueError(
                        f"Invalid flow step configuration: macro_steps={cascade.macro_steps}, "
                        f"micro_steps={cascade.micro_steps} (expected >= 1 each)."
                    )
                digest = str(cascade.pes_model.compute_core_pes_sha256_digest())
                if expected_sha and digest != str(expected_sha):
                    raise RuntimeError(
                        f"Bundle PES SHA-256 mismatch: loaded {digest} != expected {expected_sha}"
                    )
                self.cascade = cascade
                self.pes_model = cascade.pes_model
                self.model = cascade
                self.locked_energy_sha256 = digest
                self.supported_atomic_numbers = frozenset(
                    int(z) for z in self.pes_model.atomic_numbers
                )
                self.attestation = self._firewall.build_attestation(
                    modules=[self.cascade],
                    extra_shared_tensors=self.cascade.base_trunk_tensors.values(),
                    loaded_ckpt_paths=[self.checkpoint_realpath],
                    max_params=int(max_total_params),
                )
        except BaseException:
            self.close()
            raise

    @property
    def macro_steps(self) -> int:
        return int(self.cascade.macro_steps)

    @property
    def micro_steps(self) -> int:
        return int(self.cascade.micro_steps)

    @property
    def n_steps(self) -> int:
        return self.macro_steps + self.micro_steps

    @property
    def total_forward_passes(self) -> int:
        return self.n_steps + 1

    def __enter__(self) -> "AtomicFlowRelaxer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        """Exit the active ZeroTeacherFirewall context cleanly."""
        if hasattr(self, "_fw_finalizer") and self._fw_finalizer.alive:
            self._fw_finalizer()

    def assert_firewall_clean(self, *, check_heap: bool = True) -> None:
        if not self._fw_finalizer.alive:
            raise RuntimeError(
                "AtomicFlowRelaxer is closed; ZeroTeacherFirewall is no longer active."
            )
        self._firewall.assert_clean(check_heap=check_heap)

    def runtime_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable protocol, hardware, checkpoint, and firewall metadata."""
        hardware = (
            torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else "cpu"
        )
        return {
            "protocol": "force_free_quotient_manifold_riemannian_flow_terminal_readout",
            "device": str(self.device),
            "hardware": hardware,
            "use_kernel": bool(self.use_kernel),
            "macro_steps": self.macro_steps,
            "micro_steps": self.micro_steps,
            "n_steps": self.n_steps,
            "converged": None,
            "energy_readout_passes": 1,
            "total_forward_passes": self.total_forward_passes,
            "force_driven_relaxation_steps": 0,
            "enable_terminal_micro_pes_bridge": bool(
                getattr(self.cascade, "enable_terminal_micro_pes_bridge", False)
            ),
            "checkpoint_realpath": self.checkpoint_realpath,
            "locked_energy_sha256": self.locked_energy_sha256,
            "zero_teacher_attestation": dict(self.attestation),
        }

    def _run_conservative_subbatch(
        self,
        species: torch.Tensor,
        frac_relaxed: torch.Tensor,
        cell_relaxed: torch.Tensor,
        counts: list[int],
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Single-point conservative (-dE/dr, virial stress) readout on final flow frames only."""
        batch = torch.cat(
            [torch.full((n,), gi, dtype=torch.long, device=self.device) for gi, n in enumerate(counts)],
            dim=0,
        )
        with torch.enable_grad():
            out_c = self.pes_model.forward_conservative(
                species=species,
                frac_coords=frac_relaxed.detach().to(torch.float64),
                cell=cell_relaxed.detach().to(torch.float64),
                batch=batch,
                enable_dft_corrector=False,
                create_graph=False,
                compute_direct_fs=False,
            )
            f_cat = out_c["forces_cons"].detach().cpu().numpy().astype(np.float64)
            s_arr = out_c["stress_cons"].detach().cpu().numpy().astype(np.float64)
        f_list: list[np.ndarray] = []
        off = 0
        for n in counts:
            f_list.append(f_cat[off : off + n].copy())
            off += n
        return f_list, s_arr

    def _run_conservative_with_oom_bisect(
        self,
        species: torch.Tensor,
        frac_relaxed: torch.Tensor,
        cell_relaxed: torch.Tensor,
        counts: list[int],
    ) -> tuple[list[np.ndarray], np.ndarray]:
        hit_oom = False
        try:
            return self._run_conservative_subbatch(species, frac_relaxed, cell_relaxed, counts)
        except Exception as exc:
            if not _is_cuda_oom(exc) or len(counts) <= 1:
                raise
            traceback.clear_frames(exc.__traceback__)
            hit_oom = True

        assert hit_oom
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        mid = len(counts) // 2
        n_left = sum(counts[:mid])
        fl, sl = self._run_conservative_with_oom_bisect(
            species[:n_left], frac_relaxed[:n_left], cell_relaxed[:mid], counts[:mid]
        )
        fr, sr = self._run_conservative_with_oom_bisect(
            species[n_left:], frac_relaxed[n_left:], cell_relaxed[mid:], counts[mid:]
        )
        return fl + fr, np.concatenate([sl, sr], axis=0)

    def _relax_chunk(
        self,
        chunk: list[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]],
        compute_conservative_forces: bool,
    ) -> list[tuple[int, RelaxationResult]]:
        if not chunk:
            return []
        if compute_conservative_forces:
            _assert_no_poisoned_parametrize_cache("AtomicFlowRelaxer")

        counts = [int(z.shape[0]) for _, _, z, _, _ in chunk]
        b_size = len(chunk)

        # Keep the flow phase in its own parametrize.cached() scope so macro/micro LoRA
        # cached dense weights are released BEFORE any conservative autograd pass.
        # Avoid entering inference_mode if an outer parametrize.cached() block is active
        # (so we never populate inference tensors into a caller's shared cache).
        use_inf_mode = getattr(parametrize, "_cache_enabled", 0) == 0

        with torch.inference_mode(use_inf_mode), parametrize.cached():
            z_t = torch.from_numpy(np.concatenate([z for _, _, z, _, _ in chunk], axis=0)).to(
                device=self.device, dtype=torch.long
            )
            species = self.pes_model.map_atomic_numbers(z_t)
            fc = torch.from_numpy(np.concatenate([f for _, _, _, f, _ in chunk], axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            cl = torch.from_numpy(np.stack([c for _, _, _, _, c in chunk], axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            bt = torch.cat(
                [torch.full((n,), gi, dtype=torch.long, device=self.device) for gi, n in enumerate(counts)],
                dim=0,
            )

            with torch.no_grad():
                res = self.cascade.relax_and_readout_batch(
                    species=species,
                    frac_coords=fc,
                    cell=cl,
                    batch=bt,
                    enable_dft_corrector=None,
                )
                if (
                    bool(res.get("teacher_loaded", False))
                    or int(res["teacher_calls"]) != 0
                    or int(res["teacher_fire_steps"]) != 0
                ):
                    raise RuntimeError("ZERO-TEACHER / 0-FIRE VIOLATION detected in flow output!")

                raw_e_np = res["raw_energy_eV"].detach().cpu().numpy().astype(np.float64)
                e_pa_np = res["energy_per_atom"].detach().cpu().numpy().astype(np.float64)
                f_dir_cat = res["pred_forces_terminal"].detach().cpu().numpy().astype(np.float64)
                s_dir_arr = res["pred_stress_terminal"].detach().cpu().numpy().astype(np.float64)
                fmax_dir_np = max_force_per_graph(res["pred_forces_terminal"], bt, b_size).detach().cpu().numpy()
                smax_dir_np = stress_voigt_inf_gpa(res["pred_stress_terminal"]).detach().cpu().numpy()
                frac_rel_np = res["frac_relaxed"].detach().cpu().numpy()
                cell_rel_np = res["cell_relaxed"].detach().cpu().numpy()
                del res
            del z_t, species, fc, cl, bt

        # Validate flow outputs BEFORE optional conservative autograd so singular/NaN cells
        # raise a clean ValueError instead of an opaque LinAlgError inside radius-graph build.
        parsed_geoms: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        off = 0
        for b_idx, (orig_idx, src_atoms, _, _, _) in enumerate(chunk):
            n = counts[b_idx]
            f_raw = np.asarray(frac_rel_np[off : off + n], dtype=np.float64)
            c_sub = np.asarray(cell_rel_np[b_idx], dtype=np.float64)
            f_dir_sub = f_dir_cat[off : off + n].copy()
            s_dir_sub = s_dir_arr[b_idx].copy()
            off += n
            if not (
                np.isfinite(raw_e_np[b_idx])
                and np.isfinite(f_raw).all()
                and np.isfinite(c_sub).all()
                and abs(float(np.linalg.det(c_sub))) > 1.0e-8
            ):
                mat_id_err = src_atoms.info.get("material_id", f"index={orig_idx}")
                raise ValueError(f"Non-finite or degenerate flow prediction for {mat_id_err!r}.")
            f_sub = _wrap_frac_fp32(f_raw).astype(np.float64)
            parsed_geoms.append((f_sub, c_sub, f_dir_sub, s_dir_sub))

        cons_f_list: list[np.ndarray] | None = None
        cons_s_arr: np.ndarray | None = None
        if compute_conservative_forces:
            _assert_no_poisoned_parametrize_cache("AtomicFlowRelaxer")
            with torch.inference_mode(False), parametrize.cached():
                z_cons = torch.from_numpy(np.concatenate([z for _, _, z, _, _ in chunk], axis=0)).to(
                    device=self.device, dtype=torch.long
                )
                sp_cons = self.pes_model.map_atomic_numbers(z_cons)
                fc_cons = torch.from_numpy(np.concatenate([g[0] for g in parsed_geoms], axis=0)).to(
                    device=self.device, dtype=torch.float64
                )
                cl_cons = torch.from_numpy(np.stack([g[1] for g in parsed_geoms], axis=0)).to(
                    device=self.device, dtype=torch.float64
                )
                cons_f_list, cons_s_arr = self._run_conservative_with_oom_bisect(
                    species=sp_cons,
                    frac_relaxed=fc_cons,
                    cell_relaxed=cl_cons,
                    counts=counts,
                )
            for b_idx, (orig_idx, src_atoms, _, _, _) in enumerate(chunk):
                if not (np.isfinite(cons_f_list[b_idx]).all() and np.isfinite(cons_s_arr[b_idx]).all()):
                    mat_id_err = src_atoms.info.get("material_id", f"index={orig_idx}")
                    raise ValueError(f"Non-finite conservative force/stress readout for {mat_id_err!r}.")

        out_pairs: list[tuple[int, RelaxationResult]] = []
        n_steps = self.n_steps
        for b_idx, (orig_idx, src_atoms, z_np, _, _) in enumerate(chunk):
            f_sub, c_sub, f_dir_sub, s_dir_sub = parsed_geoms[b_idx]
            mat_id = src_atoms.info.get("material_id")
            relaxed = Atoms(
                numbers=z_np.copy(),
                scaled_positions=f_sub,
                cell=c_sub,
                pbc=True,
            )
            if mat_id is not None:
                relaxed.info["material_id"] = str(mat_id)
            relaxed.info["energy_eV"] = float(raw_e_np[b_idx])
            relaxed.info["energy_per_atom_eV"] = float(e_pa_np[b_idx])
            relaxed.info["n_steps"] = n_steps

            out_pairs.append(
                (
                    orig_idx,
                    RelaxationResult(
                        relaxed_atoms=relaxed,
                        energy_eV=float(raw_e_np[b_idx]),
                        energy_per_atom_eV=float(e_pa_np[b_idx]),
                        n_steps=n_steps,
                        converged=None,
                        direct_forces_eV_A=f_dir_sub,
                        direct_stress_eV_A3=s_dir_sub,
                        direct_fmax_eV_A=float(fmax_dir_np[b_idx]),
                        direct_smax_GPa=float(smax_dir_np[b_idx]),
                        conservative_forces_eV_A=(
                            cons_f_list[b_idx] if cons_f_list is not None else None
                        ),
                        conservative_stress_eV_A3=(
                            cons_s_arr[b_idx].copy() if cons_s_arr is not None else None
                        ),
                        teacher_calls=0,
                        teacher_fire_steps=0,
                        material_id=str(mat_id) if mat_id is not None else None,
                    ),
                )
            )
        return out_pairs

    def _relax_chunk_with_oom_bisect(
        self,
        chunk: list[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]],
        compute_conservative_forces: bool,
    ) -> list[tuple[int, RelaxationResult]]:
        hit_oom = False
        try:
            return self._relax_chunk(chunk, compute_conservative_forces=compute_conservative_forces)
        except Exception as exc:
            if not _is_cuda_oom(exc) or len(chunk) <= 1:
                raise
            traceback.clear_frames(exc.__traceback__)
            hit_oom = True

        assert hit_oom
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        mid = len(chunk) // 2
        left = self._relax_chunk_with_oom_bisect(chunk[:mid], compute_conservative_forces)
        right = self._relax_chunk_with_oom_bisect(chunk[mid:], compute_conservative_forces)
        return left + right

    def relax_atoms(
        self,
        atoms: Atoms,
        *,
        compute_conservative_forces: bool = False,
    ) -> RelaxationResult:
        """Relax a single 3D crystal via 5-step force-free flow + terminal readout (0 FIRE)."""
        return self.relax_atoms_batch(
            [atoms],
            batch_size=1,
            compute_conservative_forces=compute_conservative_forces,
        )[0]

    def relax_atoms_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        batch_size: int | None = None,
        max_batch_atoms: int | None = None,
        compute_conservative_forces: bool = False,
        sort_by_atoms: bool = False,
    ) -> list[RelaxationResult]:
        """Relax a sequence of 3D periodic crystals in 5 force-free flow steps + 1 terminal readout."""
        if not self._fw_finalizer.alive:
            raise RuntimeError(
                "AtomicFlowRelaxer is closed; ZeroTeacherFirewall is no longer active."
            )
        if isinstance(atoms_list, Atoms):
            raise TypeError(
                "relax_atoms_batch expects a sequence of ASE Atoms; use relax_atoms(atoms) for a single structure."
            )
        if not atoms_list:
            return []
        bs = self.default_batch_size if batch_size is None else int(batch_size)
        max_a = self.default_max_batch_atoms if max_batch_atoms is None else int(max_batch_atoms)
        if bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {bs}")
        if max_a < 1:
            raise ValueError(f"max_batch_atoms must be >= 1, got {max_a}")

        validated: list[tuple[int, Atoms, np.ndarray, np.ndarray, np.ndarray]] = []
        for idx, atoms in enumerate(atoms_list):
            z, frac32, lat32 = _validate_periodic_crystal(atoms, self.supported_atomic_numbers, idx)
            validated.append((idx, atoms, z, frac32, lat32))

        ordered = (
            sorted(validated, key=lambda x: (int(x[2].shape[0]), x[0]))
            if sort_by_atoms
            else validated
        )
        chunks = _split_chunks_by_atoms(ordered, batch_size=bs, max_batch_atoms=max_a)

        self._batch_call_count += 1
        do_heap_scan = (self._batch_call_count % 64) == 0
        self.assert_firewall_clean(check_heap=False)
        indexed_results: list[tuple[int, RelaxationResult]] = []
        for chunk in chunks:
            indexed_results.extend(
                self._relax_chunk_with_oom_bisect(
                    chunk, compute_conservative_forces=bool(compute_conservative_forces)
                )
            )
        self.assert_firewall_clean(check_heap=do_heap_scan)

        if sort_by_atoms:
            indexed_results.sort(key=lambda pair: pair[0])
        return [res for _, res in indexed_results]


def relax_atoms_batch(
    atoms_list: Sequence[Atoms],
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
    use_kernel: bool | None = None,
    batch_size: int = 48,
    max_batch_atoms: int = 2048,
    compute_conservative_forces: bool = False,
    require_locked_sha256: bool = True,
    sort_by_atoms: bool = False,
    weights_only: bool = True,
) -> list[RelaxationResult]:
    """Convenience wrapper: 5-step force-free flow relaxation + terminal readout (0 FIRE)."""
    with AtomicFlowRelaxer(
        checkpoint_path=checkpoint_path,
        device=device,
        use_kernel=use_kernel,
        require_locked_sha256=require_locked_sha256,
        default_batch_size=batch_size,
        default_max_batch_atoms=max_batch_atoms,
        weights_only=weights_only,
    ) as relaxer:
        return relaxer.relax_atoms_batch(
            atoms_list,
            batch_size=batch_size,
            max_batch_atoms=max_batch_atoms,
            compute_conservative_forces=compute_conservative_forces,
            sort_by_atoms=sort_by_atoms,
        )
