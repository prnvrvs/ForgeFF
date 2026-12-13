# Alloy EAM Example

This folder contains a simple alloy-style tabulated EAM potential:

- `initial.toml`
- `forgeff.train.toml`

The `initial.toml` file uses one species and one table per EAM term. The
training setting points to `../../data/unary/training.cfg`, so you can replace
that path with your own configuration list before running a real fit.

The example uses `lsq_linear` to fit the pair and embedding tables against
energies and forces with the density table fixed. The force loss weight is
`0.01`. To refine density afterward, use the fitted potential as
`potentials.initial` in a separate training configuration and select:

```toml
[[steps]]
method = "least_squares"
optimized = ["density.Al"]

[steps.kwargs]
bounds = [0.0, 10.0]
```
