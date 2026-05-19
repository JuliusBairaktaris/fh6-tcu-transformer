# uv packaging notes

The project uses [`uv`](https://docs.astral.sh/uv/) for dependency management.
`pyproject.toml` + `uv.lock` are committed; `requirements.txt` is not used.

## Why uv

- **Lock file**: full transitive graph pinned by hash. `uv sync --frozen`
  reproduces the exact environment that was used to develop the project.
- **Parallel resolver**: 10–100× faster than pip's sequential resolver.
- **Project-local venv**: `.venv/` is created and managed automatically.
- **Local-wheel routing**: AMD's ROCm wheels (which aren't on a public index)
  are declared as local-path sources in `[tool.uv.sources]`, so `uv sync`
  hard-links them from the AMD installer directory rather than re-downloading.

## ROCm wheel routing

AMD's AI Software installer pre-downloads the ROCm PyTorch wheel to
`C:\Program Files\AMD\AMDInstallManager\DownloadedFiles\`. `pyproject.toml`
points `[tool.uv.sources]` at those local `.whl` paths directly. Stock
CPython 3.12 from python.org is the interpreter; `python-preference =
"only-system"` keeps uv from downloading its own.

## Refreshing after an AMD bundle upgrade

1. Run the AMD installer. New wheels land with new version-suffixed
   filenames.
2. Update the version pins in `[project]` AND the file paths in
   `[tool.uv.sources]` in `pyproject.toml`.
3. `uv lock` to recompute hashes.
4. `uv sync` to install.
5. Smoke test: `uv run python -c "import torch; print(torch.cuda.is_available())"`
   must print `True`.
