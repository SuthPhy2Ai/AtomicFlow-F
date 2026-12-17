"""AtomicFlow batched FC3 phonon adapter (reuses shared relaxation and FC2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from matbench_discovery.phonons.adapters.standard import StandardPhononAdapter
from matbench_discovery.phonons.thermal_conductivity import batched_displacement_forces

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from phono3py.api_phono3py import Phono3py

    from matbench_discovery.phonons.pipeline import PhononSettings


class AtomicFlowPhononAdapter(StandardPhononAdapter):
    """Use the official shared relaxation/FC2 and AtomicFlow's batched FC3 forces."""

    name = "atomicflow"

    def calc_fc3(
        self,
        phono3py: Phono3py,
        calculator: Calculator,
        settings: PhononSettings,
        *,
        max_evaluations: int | None = None,
    ) -> np.ndarray:
        """Evaluate AtomicFlow FC3 displacement supercells in conservative GPU batches."""
        n_atoms = len(phono3py.supercell)
        batch_size = settings.batch_size
        if settings.max_atoms_per_batch is not None:
            batch_size = max(settings.max_atoms_per_batch // n_atoms, 1)

        predict_batch = getattr(calculator, "predict_forces_batch", None)
        if predict_batch is None:
            raise TypeError(
                "AtomicFlow calculator has no predict_forces_batch method for batched FC3"
            )

        def evaluate_batch(batch_atoms: list[Atoms]) -> np.ndarray:
            return predict_batch(batch_atoms)

        # Cache frozen ASVD u@v parametrization weights across FC3 displacement batches.
        import torch

        with torch.inference_mode(False), torch.nn.utils.parametrize.cached():
            force_set = batched_displacement_forces(
                phono3py.supercells_with_displacements,
                evaluate_batch,
                batch_size=batch_size,
                n_atoms=n_atoms,
                max_evaluations=max_evaluations,
            )
        phono3py.forces = force_set
        return force_set
