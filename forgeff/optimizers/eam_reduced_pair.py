"""Memory-bounded pair-table refinement on a reduced radial basis."""

import logging

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import lsq_linear

from forgeff.calculator import make_calculator
from forgeff.optimizers.eam_basis import radial_correction_basis

logger = logging.getLogger(__name__)


@njit(cache=False)
def _pair_response(numbers, neighbors_i, neighbors_j, distances, vectors, pair_columns, columns, basis, r0, dr):
    response = np.zeros((1 + 3 * len(numbers), columns))
    for k in range(len(distances)):
        i, j, r = neighbors_i[k], neighbors_j[k], distances[k]
        offset = pair_columns[numbers[i], numbers[j]]
        if r <= 0 or offset < 0:
            continue
        segment = max(0, min(int((r - r0) / dr), basis.shape[1] - 1))
        x = r - (r0 + segment * dr)
        for column in range(basis.shape[2]):
            a, b, c, d = basis[:, segment, column]
            response[0, offset + column] += 0.5 * (((a * x + b) * x + c) * x + d)
            derivative = ((3 * a * x + 2 * b) * x + c) / r
            for axis in range(3):
                response[1 + 3 * i + axis, offset + column] += derivative * vectors[k, axis]
    return response


def fit_reduced_pair(loss, blocks: list[str], radial_basis_knots: int | list[float], correction_bound: float, tol: float, max_iter: int | None):
    """Fit bounded additive pair corrections without building a dataset-wide matrix."""
    data = loss.pot_data
    grid = data.r_grid
    if not np.isfinite(correction_bound) or correction_bound <= 0:
        raise ValueError("correction_bound must be finite and positive.")
    if loss.setting.stress_weight != 0:
        raise ValueError("Reduced pair fitting requires stress_weight = 0.")
    if not len(loss.images):
        raise ValueError("Reduced pair fitting requires training configurations.")

    projection = radial_correction_basis(grid, radial_basis_knots)
    basis = CubicSpline(grid, projection, axis=0).c
    calculator = make_calculator(data, engine="numba", mode="train")
    per_pair = projection.shape[1]
    columns = len(blocks) * per_pair
    pair_columns = np.full((int(data.species.max()) + 1,) * 2, -1, dtype=np.int64)
    block_maps = data._block_maps()
    numbers = []
    for index, block in enumerate(blocks):
        _, (i, j) = block_maps[block]
        left, right = int(data.species[i]), int(data.species[j])
        pair_columns[left, right] = pair_columns[right, left] = index * per_pair
        numbers.append((left, right))
    gram = np.zeros((columns, columns))
    rhs = np.zeros(columns)
    energy, forces = loss.loss_energy, loss.loss_forces
    force_indices = set(forces.idcs_frc)
    count = len(loss.images)

    for index, atoms in enumerate(loss.images):
        energy_weight = loss.setting.energy_weight * energy.configuration_weight[index]
        force_weight = loss.setting.forces_weight * forces.configuration_weight[index] if index in force_indices else 0
        if not (energy_weight or force_weight) or not any(left in atoms.numbers and right in atoms.numbers for left, right in numbers):
            continue
        calculator.calculate(atoms)
        cache = calculator.engine._neighbor_cache
        design = _pair_response(atoms.numbers, cache.i_list, cache.j_list, cache.dist, cache.vectors,
                                pair_columns, columns, basis, grid[0], grid[1] - grid[0])
        target = np.zeros(design.shape[0])
        if energy_weight:
            if energy.energy_per_atom:
                energy_weight *= energy.inverse_numbers_of_atoms[index] ** 2
            if energy.energy_per_conf:
                energy_weight /= count
            scale = np.sqrt(energy_weight)
            design[0] *= scale
            target[0] = scale * (atoms.calc.targets["energy"] - calculator.results["energy"])
        else:
            design[0] = 0
        if force_weight:
            if forces.forces_per_atom:
                force_weight *= forces.inverse_numbers_of_atoms[index]
            if forces.forces_per_conf:
                force_weight /= count
            scale = np.sqrt(force_weight)
            design[1:] *= scale
            target[1:] = scale * (atoms.calc.targets["forces"] - calculator.results["forces"]).ravel()
        else:
            design[1:] = 0
        gram += design.T @ design
        rhs += design.T @ target

    eigenvalues, vectors = np.linalg.eigh(gram)
    keep = eigenvalues > 1e-12 * eigenvalues[-1]
    if not np.any(keep):
        raise ValueError(f"No active training responses for {blocks}.")
    sigma = np.sqrt(eigenvalues[keep])
    reduced = sigma[:, None] * vectors[:, keep].T
    target = (vectors[:, keep].T @ rhs) / sigma
    result = lsq_linear(reduced, target, bounds=(-correction_bound, correction_bound), tol=tol, max_iter=max_iter)
    if not result.success:
        raise RuntimeError(f"EAM reduced pair fit failed: {result.message}")

    initial = data.parameters.copy()
    parameters = initial + (result.x.reshape(len(blocks), per_pair) @ projection.T).ravel()
    try:
        # Keep each image's result for Trainer without retaining every neighbor list.
        data.parameters = parameters
        calculator.update_parameters(data)
        for atoms in loss.images:
            calculator.calculate(atoms)
            atoms.calc.update_parameters(data)
            atoms.calc.atoms = calculator.atoms
            atoms.calc.results = calculator.results
    except Exception:
        loss._set_parameters(initial)
        raise
    logger.info("Reduced pair fit used %d of %d radial correction directions.", np.count_nonzero(keep), columns)
    return parameters
