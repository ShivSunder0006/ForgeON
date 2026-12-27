# ForgeON

A compact text-embedding model (17M parameters), to be trained from scratch on a Kaggle TPU for searching technical documentation.

**Status:** early. The project tooling exists. No model has been trained, and there are no results yet. See [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md).

## Set up

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if necessary.

```
uv sync
uv run python -m pytest
uv run python -m forgeon.cli smoke configs/smoke.yaml --simulate 8
```

The last command is slow on a CPU, because its matrices are sized for a TPU. The tests cover the same code with small ones.

## Read more

- [ROADMAP.md](ROADMAP.md): the plan, phase by phase
- [DECISIONS.md](DECISIONS.md): what was decided and why
- [docs/DATASETS.md](docs/DATASETS.md): data sources and licenses

Code is licensed under [Apache 2.0](LICENSE).
