# Development

Run commands from the repository root. The project targets Python 3.11 and
`.python-version` selects the version used by uv.

```bash
uv sync --locked
uv run pytest
uv run ruff check mjxsim tests examples
uv build
```

`uv build` produces a wheel and source distribution in `dist/`. The wheel
contains the typed `mjxsim` package; the source distribution also includes the
documentation, examples, and tests. To test a single area:

```bash
uv run pytest tests/test_action_normalization.py
uv run pytest tests/test_jax_drlr2_integration.py
```

Existing public imports, action contracts, and checkpoint behavior matter to
consuming projects. Prefer a compatibility wrapper when moving an implementation,
and test the resulting wheel as well as an editable checkout.

## Accelerators

The lockfile is portable and does not select a CUDA version. Install compatible
JAX and PyTorch builds for the machine after syncing. For example, uv can
select a PyTorch backend from the installed driver:

```bash
uv pip install --torch-backend=auto torch torchvision
```

Choose the appropriate JAX CUDA extra from the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
These commands customize the managed environment; use `uv run --no-sync`
afterward, because a later `uv sync` restores the locked dependencies. Record
the actual JAX, PyTorch, CUDA, and MuJoCo versions with experiment results.

For benchmarks, keep the backends in separate processes, warm up JAX-compiled
functions, and synchronize device work before measuring. See the
[benchmark example](../../examples/benchmark_diffusion_policy_backends.py).

[Documentation](../README.md) · [Main README](../../README.md)
