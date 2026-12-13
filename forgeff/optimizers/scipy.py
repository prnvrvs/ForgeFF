"""Optimizers based on SciPy."""

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
from ase.stress import voigt_6_to_full_3x3_stress
from scipy.optimize import (
    OptimizeResult,
    differential_evolution,
    dual_annealing,
    least_squares,
    lsq_linear,
    minimize,
)

from forgeff.loss import LossFunctionBase
from forgeff.optimizers.base import ParallelOptimizerBase
from forgeff.optimizers.eam_basis import (
    embedding_correction_basis,
    embedding_power_basis,
    radial_correction_basis,
    tapered_density_basis,
)
from forgeff.parallel import is_master
from forgeff.potentials.eam.adp_data import ADPData
from forgeff.potentials.eam.data import EAMData

logger = logging.getLogger(__name__)


class Callback:
    """Callback after each iteration."""

    def __init__(self, loss: LossFunctionBase) -> None:
        self.loss = loss
        self.iter = 0

    def __call__(self, intermediate_result: OptimizeResult) -> None:
        fun = intermediate_result.fun
        if is_master(self.loss.comm):
            logger.info("loss %d: %s", self.iter, fun)
            for handler in logger.handlers:
                handler.flush()
        self.iter += 1


class ScipyOptimizerBase(ParallelOptimizerBase):
    """SciPy Optimizer."""

    @property
    def optimized_default(self) -> list[str]:
        return []

    @property
    def optimized_allowed(self) -> list[str]:
        return []

    def print_result(self, result: OptimizeResult) -> None:
        """Print `result`."""
        logger.info("")
        for handler in logger.handlers:
            handler.flush()
        logger.info("Optimization result:")
        logger.info("  Message: %s", result.message)
        logger.info("  Success: %s", result.success)
        logger.info("  Status code: %s", result.status)
        logger.info("  Number of function evaluations: %s", result.nfev)
        logger.info("  Number of iterations: %s", result.nit)


class ScipyDualAnnealingOptimizer(ScipyOptimizerBase):
    def _optimize(self, **kwargs: dict[str, Any]) -> npt.NDArray[np.float64]:
        parameters = self.loss.pot_data.parameters
        bounds = self.loss.pot_data.get_bounds()
        callback = Callback(self.loss)
        callback(OptimizeResult(x=parameters, fun=self.rank0_loss(parameters)))
        result = dual_annealing(
            self.rank0_loss,
            bounds=bounds,
            callback=callback,
            seed=40,
            x0=parameters,
        )
        self.print_result(result)
        return result.x


class ScipyDifferentialEvolutionOptimizer(ScipyOptimizerBase):
    def _optimize(self, **kwargs: dict[str, Any]) -> npt.NDArray[np.float64]:
        parameters = self.loss.pot_data.parameters
        bounds = self.loss.pot_data.get_bounds()
        callback = Callback(self.loss)
        callback(OptimizeResult(x=parameters, fun=self.rank0_loss(parameters)))
        result = differential_evolution(
            self.rank0_loss,
            bounds,
            popsize=30,
            callback=callback,
            x0=parameters,
        )
        self.print_result(result)
        return result.x


class ScipyMinimizeOptimizer(ScipyOptimizerBase):
    """`Optimizer` class using `scipy.minimize`."""

    def _optimize(self, **kwargs: dict[str, Any]) -> npt.NDArray[np.float64]:
        """Optimize using `scipy.optimize.minimize`.

        Returns
        -------
        npt.NDArray[np.float64]

        Raises
        ------
        ValueError
            If `jac` and `scaling` is set at the same time.

        """
        parameters = self.loss.pot_data.parameters
        bounds = self.loss.pot_data.get_bounds()
        callback = Callback(self.loss)
        callback(OptimizeResult(x=parameters, fun=self.rank0_loss(parameters)))

        if kwargs.get("jac") is True:
            if "scaling" in self.optimized:
                msg = "`jac` cannot (so far) be used to optimize `scaling`."
                raise ValueError(msg)
            kwargs["jac"] = self.rank0_jac
        elif kwargs.get("jac") is None:
            # Default to numerical derivatives when the optimizer does not
            # explicitly request an analytical Jacobian.
            kwargs["jac"] = "2-point"
        if kwargs.get("method", "").lower() in {
            "cg",
            "bfgs",
            "newton-cg",
            "dogleg",
            "trust-ncg",
            "trust-exact",
            "trust-krylov",
        }:
            bounds = None

        result = minimize(
            self.rank0_loss,
            parameters,
            bounds=bounds,
            callback=callback,
            **kwargs,
        )
        self.print_result(result)
        return result.x


class EAMLeastSquaresOptimizerBase(ScipyOptimizerBase):
    """Build weighted residuals for EAM least-squares optimizers."""

    def _residuals(self, parameters: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        loss = self.loss
        loss._set_parameters(parameters)
        loss._run_calculations()

        energy, forces, stress = loss.loss_energy, loss.loss_forces, loss.loss_stress
        settings = loss.setting
        count = len(loss.images)
        force_indices = set(forces.idcs_frc)
        stress_indices = set(stress.idcs_str)
        residuals = []
        for i, atoms in enumerate(loss.images):
            results, targets = atoms.calc.results, atoms.calc.targets
            if settings.energy_weight:
                weight = settings.energy_weight * energy.configuration_weight[i]
                if energy.energy_per_atom:
                    weight *= energy.inverse_numbers_of_atoms[i] ** 2
                if energy.energy_per_conf:
                    weight /= count
                residuals.append(np.array([np.sqrt(weight) * (results["energy"] - targets["energy"])]))
            if settings.forces_weight and i in force_indices:
                weight = settings.forces_weight * forces.configuration_weight[i]
                if forces.forces_per_atom:
                    weight *= forces.inverse_numbers_of_atoms[i]
                if forces.forces_per_conf:
                    weight /= count
                residuals.append(np.sqrt(weight) * (results["forces"] - targets["forces"]).ravel())
            if settings.stress_weight and i in stress_indices:
                weight = settings.stress_weight * stress.configuration_weight[i]
                if stress.stress_times_volume:
                    weight *= stress.volumes[i] ** 2
                    if stress.energy_per_atom:
                        weight *= stress.inverse_numbers_of_atoms[i] ** 2
                if stress.stress_per_conf:
                    weight /= count
                difference = voigt_6_to_full_3x3_stress(results["stress"] - targets["stress"])
                residuals.append(np.sqrt(weight) * difference.ravel())
        if not residuals:
            raise ValueError("EAM least squares requires at least one active training target.")
        return np.concatenate(residuals)

    def optimize(self, **kwargs: Any) -> None:
        if self.loss.comm.size != 1:
            raise ValueError("Run EAM least squares with one MPI rank.")
        super().optimize(**kwargs)

    def _validate_problem(self) -> None:
        data = self.loss.pot_data
        if not isinstance(data, EAMData) or isinstance(data, ADPData) or self.loss.engine not in {"numpy", "numba"}:
            raise ValueError("EAM least squares requires EAM alloy or FS with the numpy or numba engine.")
        weights = (self.loss.setting.energy_weight, self.loss.setting.forces_weight, self.loss.setting.stress_weight)
        if not np.all(np.isfinite(weights)) or min(weights) < 0:
            raise ValueError("EAM least squares requires finite nonnegative loss weights.")


class EAMLinearLeastSquaresOptimizer(EAMLeastSquaresOptimizerBase):
    """Fit EAM pair and embedding tables with fixed density tables."""

    def _optimize(
        self,
        *,
        tol: float = 1e-10,
        max_iter: int | None = None,
        radial_basis_knots: int | list[float] | None = None,
        correction_bound: float = 10.0,
        embedding_powers: list[float] | None = None,
    ) -> npt.NDArray[np.float64]:
        self._validate_problem()
        data = self.loss.pot_data
        if embedding_powers is not None:
            if radial_basis_knots is not None:
                raise ValueError("Choose either embedding_powers or radial_basis_knots.")
            return self._fit_embedding_powers(embedding_powers)
        if radial_basis_knots is not None:
            valid = {name for name in data._block_maps() if name.startswith("pair.")}
            if self.loss.engine != "numba" or not self.optimized or not set(self.optimized) <= valid:
                raise ValueError("radial_basis_knots requires the numba engine and named pair blocks.")
            from forgeff.optimizers.eam_reduced_pair import fit_reduced_pair

            return fit_reduced_pair(
                self.loss, self.optimized, radial_basis_knots, correction_bound, tol, max_iter,
            )
        allowed = {"phi_values", "emb_values"}
        allowed.update(name for name in data._block_maps() if name.startswith(("pair.", "embedding.")))
        if not self.optimized or not set(self.optimized) <= allowed:
            raise ValueError("lsq_linear requires optimized pair or embedding blocks and fixed density tables.")
        for group, prefix in (("phi_values", "pair."), ("emb_values", "embedding.")):
            if group in self.optimized and any(name.startswith(prefix) for name in self.optimized):
                raise ValueError(f"lsq_linear cannot optimize {group} together with individual {prefix} blocks.")

        initial = data.parameters.copy()
        basis = np.zeros_like(initial)
        try:
            baseline = self._residuals(basis)
            matrix = np.empty((baseline.size, basis.size), order="F")
            for column in range(basis.size):
                basis[column] = 1.0
                matrix[:, column] = self._residuals(basis) - baseline
                basis[column] = 0.0

            bounds = np.asarray(data.get_bounds(), dtype=float).T
            result = lsq_linear(matrix, -baseline, bounds=bounds, tol=tol, max_iter=max_iter)
            if not result.success:
                raise RuntimeError(f"EAM linear least-squares fit failed: {result.message}")
            self.rank0_loss(result.x)
        except Exception:
            self.loss._set_parameters(initial)
            raise
        return result.x


    def _fit_embedding_powers(self, powers: list[float]) -> npt.NDArray[np.float64]:
        """Fit separate embedding power amplitudes on the native density grid."""
        data = self.loss.pot_data
        valid_blocks = {name for name in data._block_maps() if name.startswith("embedding.")}
        if not self.optimized or not set(self.optimized) <= valid_blocks:
            raise ValueError("embedding_powers requires named embedding blocks only.")
        grid = data.rho_grid
        projection = embedding_power_basis(grid, powers)
        powers = np.asarray(powers, dtype=float)
        initial = data.parameters.copy()
        tables = np.zeros((len(self.optimized), len(grid)))
        try:
            baseline = self._residuals(tables.ravel())
            design = np.empty((len(baseline), len(self.optimized) * len(powers)), order="F")
            for species in range(len(self.optimized)):
                for column in range(len(powers)):
                    tables[species] = projection[:, column]
                    design[:, species * len(powers) + column] = self._residuals(tables.ravel()) - baseline
                tables[species] = 0.0
            amplitudes, *_ = np.linalg.lstsq(design, -baseline, rcond=None)
            parameters = (amplitudes.reshape(-1, len(powers)) @ projection.T).ravel()
            logger.info("Embedding power coefficients for %s: %s", self.optimized,
                        amplitudes.reshape(-1, len(powers)) / grid[-1] ** powers)
            self.rank0_loss(parameters)
        except Exception:
            self.loss._set_parameters(initial)
            raise
        return parameters


class EAMNonlinearLeastSquaresOptimizer(EAMLeastSquaresOptimizerBase):
    """Fit EAM tables with SciPy's bounded nonlinear least squares."""

    def _optimize(self, **kwargs: Any) -> npt.NDArray[np.float64]:
        self._validate_problem()
        data = self.loss.pot_data
        allowed = {"phi_values", "rho_values", "emb_values"} | set(data._block_maps())
        if not self.optimized or not set(self.optimized) <= allowed:
            raise ValueError("least_squares requires valid EAM parameter blocks.")
        for group, prefix in (("phi_values", "pair."), ("rho_values", "density."), ("emb_values", "embedding.")):
            if group in self.optimized and any(name.startswith(prefix) for name in self.optimized):
                raise ValueError(f"least_squares cannot optimize {group} together with individual {prefix} blocks.")

        initial = data.parameters.copy()
        if "radial_basis_knots" in kwargs:
            return self._optimize_reduced(initial, **kwargs)
        lower, upper = kwargs.pop("bounds", np.asarray(data.get_bounds(), dtype=float).T)
        try:
            result = least_squares(self._residuals, initial, bounds=(lower, upper), **kwargs)
            if not result.success:
                raise RuntimeError(f"EAM nonlinear least-squares fit failed: {result.message}")
            self.rank0_loss(result.x)
        except Exception:
            self.loss._set_parameters(initial)
            raise
        return result.x


    def _optimize_reduced(
        self,
        initial: npt.NDArray[np.float64],
        *,
        radial_basis_knots: int | list[float],
        density_basis_knots: int | list[float] | None = None,
        embedding_basis_knots: int | list[float] | None = None,
        embedding_powers: list[float] | None = None,
        embedding_correction_bound: float = 1.0,
        density_correction_bound: float = 0.5,
        density_decay_lengths: list[float] | None = None,
        density_reference_radius: float | None = None,
        density_taper_start: float | None = None,
        density_initial_amplitude: float = 0.0,
        density_max_amplitude: float = 2.0,
        correction_bound: float = 10.0,
        **kwargs: Any,
    ) -> npt.NDArray[np.float64]:
        if "bounds" in kwargs:
            raise ValueError("Use correction_bound and density_max_amplitude for reduced radial fits.")
        if not any(name.startswith("density.") for name in self.optimized) or not all(
            name.startswith(("pair.", "density.", "embedding.")) for name in self.optimized
        ):
            raise ValueError("A reduced fit requires named density blocks and accepts named pair and embedding blocks.")
        if not np.isfinite([density_initial_amplitude, density_max_amplitude, correction_bound]).all() or not (
            0 <= density_initial_amplitude <= density_max_amplitude and density_max_amplitude > 0 and correction_bound > 0
        ):
            raise ValueError("Reduced radial amplitudes and bounds must be finite and consistent.")

        grid = self.loss.pot_data.r_grid
        pair_basis = radial_correction_basis(grid, radial_basis_knots)
        if density_basis_knots is not None:
            if any(value is not None for value in (density_decay_lengths, density_reference_radius, density_taper_start)):
                raise ValueError("Choose either density_basis_knots or tapered density settings.")
            if not np.isfinite(density_correction_bound) or density_correction_bound <= 0:
                raise ValueError("density_correction_bound must be finite and positive.")
            density_basis = radial_correction_basis(grid, density_basis_knots)
            density_start, density_lower, density_upper = 0.0, -density_correction_bound, density_correction_bound
        else:
            if density_decay_lengths is None or density_reference_radius is None or density_taper_start is None:
                raise ValueError("Set density_basis_knots or specify the tapered density basis settings.")
            density_basis = tapered_density_basis(grid, density_decay_lengths, density_reference_radius, density_taper_start)
            density_start, density_lower, density_upper = density_initial_amplitude, 0.0, density_max_amplitude
        basis_by_kind = {"pair": pair_basis, "density": density_basis}
        if any(name.startswith("embedding.") for name in self.optimized):
            if not np.isfinite(embedding_correction_bound) or embedding_correction_bound <= 0:
                raise ValueError("embedding_correction_bound must be finite and positive.")
            if (embedding_basis_knots is None) == (embedding_powers is None):
                raise ValueError("Choose either embedding_basis_knots or embedding_powers for the embedding blocks.")
            rho_grid = self.loss.pot_data.rho_grid
            if embedding_powers is None:
                basis_by_kind["embedding"] = embedding_correction_basis(rho_grid, embedding_basis_knots)
            else:
                projection = embedding_power_basis(rho_grid, embedding_powers)
                basis_by_kind["embedding"] = projection
                offsets = np.cumsum([0, *(len(rho_grid) if name.startswith("embedding.") else len(grid)
                                           for name in self.optimized)])
                segments = [initial[offsets[i] : offsets[i + 1]] for i in range(len(self.optimized))]
                initial_projected = np.concatenate([
                    projection @ np.linalg.lstsq(projection, values, rcond=None)[0]
                    if name.startswith("embedding.") else values
                    for name, values in zip(self.optimized, segments, strict=True)
                ])
        elif embedding_powers is not None:
            raise ValueError("embedding_powers requires named embedding blocks.")
        initial_basis = initial_projected if embedding_powers is not None else initial
        bases = [basis_by_kind[name.split(".", 1)[0]] for name in self.optimized]
        sizes = np.cumsum([0, *(basis.shape[1] for basis in bases)])
        start, lower, upper = (np.empty(sizes[-1]) for _ in range(3))
        for index, name in enumerate(self.optimized):
            slc = slice(sizes[index], sizes[index + 1])
            if name.startswith("density."):
                start[slc], lower[slc], upper[slc] = density_start, density_lower, density_upper
            else:
                bound = embedding_correction_bound if name.startswith("embedding.") else correction_bound
                start[slc], lower[slc], upper[slc] = 0.0, -bound, bound

        def expand(amplitudes):
            correction = [basis @ amplitudes[sizes[i] : sizes[i + 1]] for i, basis in enumerate(bases)]
            return initial_basis + np.concatenate(correction)

        try:
            result = least_squares(lambda x: self._residuals(expand(x)), start, bounds=(lower, upper), **kwargs)
            if not result.success:
                raise RuntimeError(f"EAM reduced radial fit failed: {result.message}")
            parameters = expand(result.x)
            self.rank0_loss(parameters)
        except Exception:
            self.loss._set_parameters(initial)
            raise
        return parameters
