# Contributing

## Local setup

Create the CUDA/PyTorch environment using `environment.yaml` and the versions
documented in `README.md`, then install the repository in editable mode:

```bash
python -m pip install --upgrade 'setuptools>=61' wheel
python -m pip install -e '.[dev]'
pre-commit install
```

PyTorch, torchvision, torch-cluster, xformers, MANO, and model checkpoints are
platform-specific and intentionally remain part of the environment setup rather
than the default Python package dependencies.

## Quality checks

Run the same local checks before submitting changes:

```bash
make check
```

Use `make format` to apply the repository's Ruff formatting and import rules.

## Repository boundaries

- `src/` contains the installable `hug` package.
- `tools/` contains DAS-Ego conversion and validation commands.
- `configs/` contains versioned training configuration.
- `docs/` contains durable workflow documentation.
- Raw captures, generated events, checkpoints, local models, training outputs,
  visual reports, and backup files are local artifacts and must not be committed.

Never change pose semantics, mask sources, camera calibration, or dataset labels
as a mechanical cleanup. Those changes require the geometry and visual checks
described in the detailed DAS-Ego workflow document.
