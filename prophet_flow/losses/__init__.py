"""Unified Orthogonal 5-Loss Suite for Prophet-Flow Distillation & Contrastive Alignment."""

from .basin_supcon import BasinSupConLoss
from .combined_curriculum import (
    CurriculumWeights,
    ProphetFlowAuxCriterion,
    compute_vf_cosine_violation_rate,
)
from .dispersive_reg import DispersiveFlowLoss, compute_effective_rank
from .equivariant_repa import (
    DEFAULT_PROPHET_CKPT,
    EquivariantLayerProjector,
    EquivariantREPALoss,
    FrozenTeacherBox,
    build_batched_pbc_graph,
    extract_prophet_teacher_features,
)
from .invariant_pooling import CrystalInvariantPooler
from .thermo_physics import ThermoPhysicsLoss, symmetric_stress_to_voigt_gpa
from .trajectory_shortcut import TrajectoryChordShortcutLoss

__all__ = [
    "TrajectoryChordShortcutLoss",
    "CrystalInvariantPooler",
    "FrozenTeacherBox",
    "build_batched_pbc_graph",
    "extract_prophet_teacher_features",
    "EquivariantLayerProjector",
    "EquivariantREPALoss",
    "BasinSupConLoss",
    "DispersiveFlowLoss",
    "compute_effective_rank",
    "ThermoPhysicsLoss",
    "symmetric_stress_to_voigt_gpa",
    "CurriculumWeights",
    "ProphetFlowAuxCriterion",
    "compute_vf_cosine_violation_rate",
    "DEFAULT_PROPHET_CKPT",
]
