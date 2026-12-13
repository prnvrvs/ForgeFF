``forgeff train``
=================

This command trains the potential starting from ``potentials.initial`` based on
``configurations.training``.
The trained potential is written in ``potentials.final``.
After the fit, the command automatically prints a compact error summary for
the trained potential on the same training dataset.

For native ForgeFF families, ``potentials.final`` is typically ``final.npy``.
For analytical ASE-backed fits, you can also set it to ``final.toml`` to write
the fitted parameters back into a TOML potential file.

Usage
-----

.. code-block:: bash

    forgeff train forgeff.train.toml

Run the bundled fixed-density Al example from the repository root:

.. code-block:: bash

    forgeff train examples/toml/eam/alloy/forgeff.train.toml

Input paths are resolved relative to the training TOML file. The
``potentials.final`` path is resolved the same way. The bundled example
writes its fitted potential to ``examples/toml/eam/alloy/final.npy``.
The printed training error summary uses ``configurations.training``.
Use separate configurations to measure validation error.

Choosing a fitting method
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 48 29

   * - TOML method
     - When to use it
     - Example
   * - ``minimize``
     - Minimize the scalar loss with a general-purpose SciPy solver.
       Select an algorithm such as ``L-BFGS-B`` in ``[steps.kwargs]``.
     - :ref:`train-general-purpose`
   * - ``lsq_linear``
     - Fit EAM pair or embedding terms with the density tables fixed.
     - :ref:`train-eam-linear`
   * - ``lsq_linear`` with ``radial_basis_knots``
     - Refine named EAM pair tables with a bounded spline correction.
       The solver processes one configuration at a time.
     - :ref:`train-eam-reduced-pair`
   * - ``least_squares``
     - Fit EAM density tables or jointly refine density, pair, and embedding terms.
     - :ref:`train-eam-nonlinear`

The names in ``optimized`` select the parameter groups that can change
during a step. Analytical pair forms use named scalar parameters. Tabulated
EAM and ADP models use named table blocks. An existing potential supplies
the starting values for each fit.

The EAM least-squares methods shown below run on one MPI rank. For methods
that support MPI, launch an MPI-enabled installation with, for example:

.. code-block:: bash

    mpirun -np 4 forgeff train forgeff.train.toml

.. _train-general-purpose:

General-purpose fitting
-----------------------

.. code-block:: toml

    [[steps]]
    method = "minimize"

    [steps.kwargs]
    method = "L-BFGS-B"

    [steps.kwargs.options]
    maxiter = 200

Use ``optimized`` to select parameter groups when a step should change only
part of the potential. The full training settings include the starting and
output potentials, training configurations, and loss weights.

.. literalinclude:: forgeff.train.toml
   :language: toml

.. _train-eam-linear:

Linear least squares for EAM
----------------------------

For tabulated EAM alloy and Finnis–Sinclair fits with fixed density tables,
choose the pair and embedding blocks to fit. For example, for unary Al:

.. code-block:: toml

    [[steps]]
    method = "lsq_linear"
    optimized = ["pair.AlAl", "embedding.Al"]

The step minimizes the configured weighted loss subject to the EAM parameter
bounds. It builds a dense response matrix with one column per fitted parameter
and one row per active target component. Run with one MPI rank and select
the NumPy or Numba engine.


.. _train-eam-reduced-pair:

Reduced radial basis for large pair fits
----------------------------------------

For a large EAM alloy or Finnis–Sinclair fit, use ``radial_basis_knots``
to fit selected named pair blocks with coarse spline corrections:

.. code-block:: toml

    [common]
    engine = "numba"
    species = ["Fe", "C"]

    [loss]
    energy_weight = 1.0
    forces_weight = 0.01
    stress_weight = 0.0

    [[steps]]
    method = "lsq_linear"
    optimized = ["pair.FeFe", "pair.FeC", "pair.CC"]

    [steps.kwargs]
    radial_basis_knots = 16
    correction_bound = 2.0

The solver accumulates energy and force contributions one configuration at
a time. It uses the pair curves in ``potentials.initial`` as the starting
point. With 16 correction knots and one fixed cutoff correction, it fits
15 values per pair, or 45 values for the three Fe–C pair blocks. Each fitted
knot correction is bounded by ±2 eV. Cubic interpolation defines the change
between knots.

ForgeFF adds the correction to the starting pair curve and samples the result
on the original radial grid. The output grid can have many more points than
there are adjustable values. The density and embedding tables keep their
original values.

.. _train-eam-nonlinear:

Nonlinear least squares for EAM density
---------------------------------------

To refine the unary Al density table against energies and forces with the
pair and embedding tables fixed, use the fitted potential as the initial
potential and select the density block:

.. code-block:: toml

    [loss]
    energy_weight = 1.0
    forces_weight = 0.01
    stress_weight = 0.0

    [[steps]]
    method = "least_squares"
    optimized = ["density.Al"]

    [steps.kwargs]
    bounds = [0.0, 10.0]

This step uses SciPy's bounded nonlinear least squares with the NumPy or
Numba EAM engine on one MPI rank. For an iterative solver for the linear
subproblems, set ``tr_solver = "lsmr"`` in ``[steps.kwargs]``. The
numerical Jacobian is still built on the CPU.

The default energy and force loss weights are ``1.0`` and ``0.01``.
The example sets the stress weight to zero. When comparing an EAM potential
with a zero isolated-atom reference to DFT, align the energy reference before
fitting. A constant per-atom energy shift leaves force and stress targets
unchanged.

Reduced-basis density and embedding fits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a binary EAM extension, a smaller nonlinear pilot fit can use the same
radial correction basis for the cross pair and tapered exponential
corrections for the two directional density tables. For a Finnis–Sinclair
potential with species ordered as Fe, C:

.. code-block:: toml

    [[steps]]
    method = "least_squares"
    optimized = ["density.FeC", "density.CFe", "pair.FeC"]

    [steps.kwargs]
    radial_basis_knots = 33
    density_decay_lengths = [0.25, 0.5, 1.0]
    density_reference_radius = 2.0
    density_taper_start = 4.5
    density_initial_amplitude = 0.04
    density_max_amplitude = 2.0
    correction_bound = 10.0

Distances in the density basis are in ångströms. Each exponential is scaled
to one at the reference radius before tapering, and its amplitude is fitted
between zero and ``density_max_amplitude``. These corrections are added to
the initial density tables. To refine the cross pair on the full training set,
use the pilot output as ``potentials.initial`` with the reduced-basis
``lsq_linear`` step above.


For more flexibility, use ``density_basis_knots`` and
``density_correction_bound`` in place of the tapered density settings.
Each selected density block gets a separate cubic-spline correction with
symmetric coefficient bounds in model density units. The correction at
the radial cutoff stays zero.


For a joint fit, add named embedding blocks to ``optimized`` and set
``embedding_basis_knots`` and ``embedding_correction_bound``. The
embedding grid must start at zero density. The correction at zero density
stays zero, preserving each isolated-atom energy reference.


A knot setting accepts an integer for uniform spacing or an explicit list of
increasing positions. Include both endpoints of the original table grid.
Radial and density-function knots use distances in ångströms, while
embedding knots use model density units. The exported EAM grids remain
uniform.


With fixed pair and density tables, ``lsq_linear`` can also fit a compact
embedding basis. For example, to fit the coefficients of the powers
0.5, 2, and 4 independently for Fe and C:

.. code-block:: toml

    [[steps]]
    method = "lsq_linear"
    optimized = ["embedding.Fe", "embedding.C"]

    [steps.kwargs]
    embedding_powers = [0.5, 2.0, 4.0]

The fitted functions are sampled on the original density grid and exported
as standard EAM embedding tables. All powers must be positive, so each
embedding function is zero at zero density.


To jointly fit these powers with density tables, use ``least_squares``,
select both the named density and embedding blocks, and specify
``embedding_powers`` in place of ``embedding_basis_knots``. The
starting embedding tables are projected onto the specified powers before
optimization. ``embedding_correction_bound`` applies to the change in
each power's amplitude on the normalized density grid.

See also
--------

- :doc:`error`
- :doc:`../loss`
