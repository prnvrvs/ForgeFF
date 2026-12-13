"""Reduced radial bases for EAM training."""

import numpy as np
from scipy.interpolate import CubicSpline


def _spline_correction_basis(grid: np.ndarray, knots: int | list[float], anchor: int) -> np.ndarray:
    if isinstance(knots, int):
        if not 2 <= knots <= len(grid):
            raise ValueError("The number of basis knots must be between 2 and the table length.")
        coarse = np.linspace(grid[0], grid[-1], knots)
    else:
        coarse = np.asarray(knots, dtype=float)
        if coarse.ndim != 1 or not 2 <= coarse.size <= len(grid) or not np.isfinite(coarse).all():
            raise ValueError("Provide a finite, one-dimensional list of basis knots.")
        if not np.all(np.diff(coarse) > 0) or not np.allclose(coarse[[0, -1]], grid[[0, -1]], atol=1e-10, rtol=0):
            raise ValueError("Basis knots must increase strictly and span the original table grid.")
        coarse = coarse.copy()
        coarse[[0, -1]] = grid[[0, -1]]
    projection = CubicSpline(coarse, np.eye(len(coarse)), axis=0)(grid)
    projection = np.delete(projection, anchor, axis=1)
    projection[anchor] = 0.0
    return projection


def radial_correction_basis(grid: np.ndarray, knots: int | list[float]) -> np.ndarray:
    """Map spline corrections to the table grid with a fixed cutoff."""
    return _spline_correction_basis(grid, knots, -1)


def embedding_correction_basis(grid: np.ndarray, knots: int | list[float]) -> np.ndarray:
    """Map spline corrections to a density grid with a fixed zero-density value."""
    if grid[0] != 0:
        raise ValueError("The embedding grid must start at zero density.")
    return _spline_correction_basis(grid, knots, 0)


def tapered_density_basis(
    grid: np.ndarray, decay_lengths: list[float], reference_radius: float, taper_start: float,
) -> np.ndarray:
    """Build exponentially decaying terms with a smooth taper to zero."""
    lengths = np.asarray(decay_lengths, dtype=float)
    if lengths.ndim != 1 or not lengths.size or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("density_decay_lengths must contain finite positive lengths.")
    if not np.isfinite(reference_radius) or not grid[0] <= taper_start < grid[-1]:
        raise ValueError("Use a finite density_reference_radius and a density_taper_start inside the radial grid.")
    x = np.clip((grid - taper_start) / (grid[-1] - taper_start), 0.0, 1.0)
    taper = 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
    with np.errstate(over="ignore", invalid="ignore"):
        basis = np.exp(-(grid[:, None] - reference_radius) / lengths) * taper[:, None]
    if not np.isfinite(basis).all():
        raise ValueError("Density basis is not finite over the radial grid.")
    return basis


def embedding_power_basis(grid: np.ndarray, powers: list[float]) -> np.ndarray:
    """Evaluate positive powers on the normalized, zero-anchored density grid."""
    powers = np.asarray(powers, dtype=float)
    if powers.ndim != 1 or not 1 <= powers.size < len(grid) or not np.isfinite(powers).all():
        raise ValueError("Specify a finite, nonempty list of embedding powers shorter than the density grid.")
    if np.any(powers <= 0) or np.unique(powers).size != powers.size or grid[0] != 0:
        raise ValueError("Embedding powers must be distinct and positive, and the density grid must start at zero.")
    return (grid[:, None] / grid[-1]) ** powers
