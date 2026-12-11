# Contributing

Bug reports, questions and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/ialireza13/neo_e_means
cd neo_e_means
python -m pip install -e ".[dev]"
```

## Tests

```bash
python -m pytest tests -q
NEO_EMEANS_NO_FAISS=1 python -m pytest tests/test_torch.py -q   # torch backend
```

The torch tests run in their own process because on macOS torch and faiss each load an
OpenMP runtime, and the two crash when loaded together. CUDA-only tests run when a GPU is
present.

## Pull requests

- Keep defaults and the `faiss.contrib.e_means` interface backward compatible. New behaviour
  goes behind an option whose default keeps the old results.
- Add a test for every bug fix and new option. The NumPy and torch backends should give the
  same memberships for the same input (see `tests/test_torch.py`).
- Note the change in `CHANGELOG.md` under "Unreleased".

## Releases

Maintainers bump `version` in `pyproject.toml` and `CITATION.cff`, update `CHANGELOG.md`, and
push a `vX.Y.Z` tag. The publish workflow checks that the tag matches the version and uploads to
PyPI.
