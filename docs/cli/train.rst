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

or

.. code-block:: bash

    mpirun -np 4 forgeff train forgeff.train.toml

``forgeff.train.toml``
======================

.. literalinclude:: forgeff.train.toml
    :language: toml

If some of the following parameters are already given in the initial potential,
they are treated as the initial guess, which may or may not be optimized
depending on the above setting.

The exact parameter groups depend on the potential family and are defined by
the potential file itself. For example:

- analytical pair forms use named scalar parameters
- tabulated EAM/ADP potentials use named term arrays

See also
--------

- :doc:`error`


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
Numba EAM engine on one MPI rank.

The default energy and force loss weights are ``1.0`` and ``0.01``.
The example sets the stress weight to zero. When comparing an EAM potential
with a zero isolated-atom reference to DFT, align the energy reference before
fitting. A constant per-atom energy shift leaves force and stress targets
unchanged.
