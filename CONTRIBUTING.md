# Contributing to CellTwin

Thank you for helping. CellTwin aims to be research-grade software, so scientific
correctness and reproducibility come before feature count.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # run the test suite
python -m mypy              # package and consumer API type checks
ruff check . && ruff format --check .   # lint and formatting
python examples/end_to_end_synthetic.py # full workflow
```

Verify the source distribution and wheel with `python scripts/check_distribution.py`.
This builds a wheel from the sdist, creates a fresh temporary environment, installs
runtime dependencies and pytest, and runs the tests plus standalone SDK workflow
outside the checkout. It needs network access to install dependencies. External-data
tests are explicitly skipped in this distribution check.

Optional documentation tooling: `pip install -e ".[docs]"`, then `mkdocs serve`.

## Coding standards

- Python 3.11+, full type hints, NumPy-style docstrings with units for every physical
  argument and return value.
- Descriptive scientific names with unit suffixes (`capacity_ah`, `time_s`, `r0_ohm`).
  SI units internally, except Ah, Wh and °C, which are labelled explicitly.
- Current is **positive during discharge** everywhere inside the package.
- Never silently fill, interpolate, clip or drop measurements. Report problems through
  `ValidationReport`, warnings (`DataQualityWarning`, `IdentifiabilityWarning`,
  `OperatingLimitWarning`) or exceptions.
- Prefer a simple physics-based method over machine learning when it is sufficient.
- Add no runtime dependency without discussion; optional features use extras.
- No speculative abstractions: add a base class when a second implementation exists.

## Scientific validation requirements

Every new model or estimator must come with:

1. **Verification tests** against analytical solutions or conservation laws where they
   exist, including irregular time steps and extreme step sizes.
2. **Parameter-recovery tests** on synthetic data from known parameters, both noise-free
   (near-exact recovery) and noisy (recovery within reported uncertainty).
3. **Negative tests** showing that poorly excited data trigger identifiability warnings
   and that invalid inputs raise informative errors.
4. Documentation of the governing equations, assumptions, parameter units and physical
   meaning, and known limitations.

Never invent validation metrics, citations or performance claims. Synthetic data must
be labelled as synthetic. Use only public, appropriately licensed, or synthetic data,
and record the source and licence of any dataset added to the repository. Do not
contribute proprietary datasets or confidential characterization methods.

## Pull requests

- Keep changes focused; include tests and update `CHANGELOG.md`.
- CI (lint + tests on Python 3.11–3.13) must pass.
- Describe the scientific motivation and how the change was validated.
