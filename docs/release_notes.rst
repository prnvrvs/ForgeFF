Release Notes
=============

v1.1.8
------

- Added bounded, reduced-basis EAM pair fitting through TOML. The solver
  accumulates energy and force contributions one configuration at a time
  and supports multiple pair tables in one fit.
- Added joint reduced-basis fitting for EAM density, pair, and embedding
  tables. TOML accepts uniform knot counts or explicit knot positions.
- Added configurable embedding powers such as 0.5, 2, and 4 for linear
  embedding fits and nonlinear fits with adjustable density. The fitted
  functions are exported on the standard EAM grids.
- Expanded the training guide with solver selection, runnable TOML examples,
  and the distinction between adjustable correction knots and output grids.

See :doc:`cli/train` for configuration examples.

v1.1.7
------

- Added TOML training steps for bounded EAM least squares. Use
  ``lsq_linear`` to fit pair and embedding tables with fixed density, and
  ``least_squares`` to refine density against weighted energies and forces.
- NumPy and Numba EAM engines reuse directed neighbor lists across parameter
  updates and share spline coefficients across configurations.
- Custom and Numba pair calculators count periodic self-image interactions
  once and accept chemical symbols in multispecies configurations. NumPy EAM evaluates the zero-density embedding energy for isolated
  atoms, matching Numba.
- The EAM examples use the default force loss weight of ``0.01``.

See :doc:`cli/train` for the TOML options.

v1.1.6
------

This release tightens the public template workflow and keeps the launch-facing
docs aligned with the CLI.

Highlights
~~~~~~~~~~

- ``ForgeFF -t`` is now the single public template entry point.
- The wizard now asks for species labels when a dataset format does not expose
  them, and it works with both MLIP ``.cfg`` and potfit force inputs.
- The docs now route users more clearly between TOML examples, Python
  walkthroughs, and the template wizard.
- A non-EAM pairwise Python walkthrough was added so the gallery is not
  EAM-only.

Previous robustness and export updates remain in place:

- LAMMPS EAM and ADP export now forwards header metadata into the body writer
  and resamples tabulated data with explicit endpoint slopes.
- The EAM and ADP small-cell self-image handling has been fixed so total
  energy and site-energy bookkeeping stay consistent with ASE.
- SW export and calculator edge cases for empty structures and similar
  robustness issues have been cleaned up.
- Loss, optimizer, and parser edge cases were fixed so mixed datasets,
  Jacobians, and configuration parsing behave predictably.
- The performance plots and benchmark styling have been refreshed for a
  cleaner presentation.

Export notes
------------

- EAM/alloy, EAM/fs, and ADP export use a uniform sampling grid before writing the LAMMPS table.
- Tersoff export follows the LAMMPS triangular parameter ordering for all supported species counts.

See also
--------

- :doc:`cli/export`
- :doc:`performance`
- :doc:`toml`
