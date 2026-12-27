# Security Policy

## Sandbox Model & Threat Boundary

This repository executes Python code written by LLMs inside an AST-filtered subprocess (`src/splat_space/sandbox/` and `src/splat_space/gs3d/sandbox.py`).

**Important:** The AST policy and import/attribute guards are a **research integrity guardrail** (preventing accidental gradient-descent imports, network calls, or peeking outside the working directory during benchmark runs). They are **not** a hardened OS security boundary against adversarial arbitrary code execution.

When running live LLM evaluations:
- Run sweeps inside an isolated container, VM, or unprivileged user environment.
- Never mount sensitive credentials, SSH keys, or production files into the working tree.
- Always supply explicit `--max-cost-usd` and `--max-episode-cost-usd` caps and review provider billing limits.

## Reporting Issues

If you discover a sandbox escape affecting benchmark integrity or another security issue, please open a private security advisory on GitHub or contact the maintainer directly rather than posting exploit payloads publicly.
