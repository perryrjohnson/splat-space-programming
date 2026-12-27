# Contributing to Splat-Space Programming

## Environment & Checks

```bash
uv sync --group dev --extra models
git config core.hooksPath .githooks   # enable the conventional-commit message check
uv run ruff check .
uv run pytest
```

- **Gradient-free sandbox invariant:** Never add `torch`, `jax`, `tensorflow`, or differentiable optimizers to the core dependencies or allow them inside `src/splat_space/sandbox/`. Offline dataset fitting scripts (`scripts/build_ports2d.py`, `scripts/build_ports2d_scaling.py`) use the optional `fit` extra (`uv run --with torch`).
- **Frozen real-3DGS scorers:** Do not edit `src/splat_space/gs3d/industrial.py` or `src/splat_space/gs3d/real3d.py`. Their exact file bytes are SHA-256 hashed into `scorer_src_sha` / `harness_config_hash` for all archived official runs.
- **Secrets & large artifacts:** Never commit `.env`, API keys, `.npz`/`.ply`/`.splat` datasets (`data/`), or run logs (`outputs/`).
- **Commit messages:** Imperative lowercase conventional commits (`<type>[(scope)]: <summary>`, ≤7 words, no trailing period).
