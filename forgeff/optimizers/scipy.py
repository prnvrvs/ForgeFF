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

    def _optimize(self, *, tol: float = 1e-10, max_iter: int | None = None) -> npt.NDArray[np.float64]:
        self._validate_problem()
        data = self.loss.pot_data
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
