"""Isolated subprocess Python sandbox for gradient-free 2DGS parameter programming."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from splat_space.gs2d.metrics import SplatDiffReport, compute_splat_diff
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D
from splat_space.sandbox.budget import RenderBudget, RenderRecord
from splat_space.sandbox.policy import (
    ALLOWED_MODULES,
    FORBIDDEN_ESCAPE_ATTRS,
    FORBIDDEN_NUMPY_IO_ATTRS,
    FORBIDDEN_SUBMODULES,
    PolicyCheckResult,
    validate_code,
)

# Executed inside a fresh, isolated subprocess with no access to ground-truth files.
_WORKER_SCRIPT = textwrap.dedent(
    """
    import builtins
    import json
    import sys
    import traceback
    import numpy as np

    try:
        import resource
    except Exception:
        resource = None

    ALLOWED_MODULES = set(json.loads(sys.argv[1]))
    FORBIDDEN_SUBMODULES = set(json.loads(sys.argv[2]))
    FORBIDDEN_FROMLIST = set(json.loads(sys.argv[3]))
    STATE_IN = sys.argv[4]
    STATE_OUT = sys.argv[5]
    SCRATCH_IN = sys.argv[6]
    SCRATCH_OUT = sys.argv[7]
    CODE_PATH = sys.argv[8]
    RESULT_PATH = sys.argv[9]
    MEMORY_LIMIT_MB = int(sys.argv[10])

    _real_import = builtins.__import__
    # `numpy.testing`, `numpy.ctypeslib`, and `numpy.f2py` are in `numpy.__all__` and touched by
    # SciPy's internal `array_api_compat` (`from numpy import *`), while remaining blocked for user
    # code via AST `FORBIDDEN_SUBMODULES`, `FORBIDDEN_ESCAPE_ATTRS`, and `_safe_import`.
    _META_BLOCKED = set(FORBIDDEN_SUBMODULES) - {"numpy.testing", "numpy.ctypeslib", "numpy.f2py"}

    class _ForbiddenSubmoduleFinder:
        def find_spec(self, fullname, path=None, target=None):
            for banned in _META_BLOCKED:
                if fullname == banned or fullname.startswith(banned + "."):
                    raise ImportError(f"Submodule '{fullname}' is blocked in sandbox")
            return None

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are disabled in sandbox")
        root = name.split(".")[0]
        if root not in ALLOWED_MODULES:
            raise ImportError(f"Module '{name}' is blocked in sandbox")
        for banned in FORBIDDEN_SUBMODULES:
            if name == banned or name.startswith(banned + "."):
                raise ImportError(f"Submodule '{name}' is blocked in sandbox")
        for item in fromlist or ():
            if item == "*" or item in FORBIDDEN_FROMLIST:
                raise ImportError(f"Importing '{name}.{item}' is blocked in sandbox")
            combined = f"{name}.{item}"
            for banned in FORBIDDEN_SUBMODULES:
                if combined == banned or combined.startswith(banned + "."):
                    raise ImportError(f"Submodule '{combined}' is blocked in sandbox")
        return _real_import(name, globals, locals, fromlist, level)

    SAFE_BUILTIN_NAMES = [
        "abs", "all", "any", "bool", "bytearray", "bytes", "callable", "chr",
        "complex", "dict", "divmod", "enumerate", "filter", "float", "format",
        "frozenset", "hash", "hex", "int", "isinstance", "issubclass", "iter",
        "len", "list", "map", "max", "min", "next", "object", "oct", "ord",
        "pow", "print", "range", "repr", "reversed", "round", "set", "slice",
        "sorted", "str", "sum", "tuple", "type", "zip",
        "ArithmeticError", "AssertionError", "AttributeError", "Exception",
        "IndexError", "KeyError", "LookupError", "NotImplementedError",
        "RuntimeError", "StopIteration", "TypeError", "ValueError",
        "ZeroDivisionError",
    ]
    safe_builtins = {k: getattr(builtins, k) for k in SAFE_BUILTIN_NAMES if hasattr(builtins, k)}
    safe_builtins["__import__"] = _safe_import

    with np.load(STATE_IN, allow_pickle=False) as data:
        splats = {k: data[k].copy() for k in data.files}
    with open(SCRATCH_IN, "r", encoding="utf-8") as f:
        scratch = json.load(f)
    with open(CODE_PATH, "r", encoding="utf-8") as f:
        user_code = f.read()

    if resource is not None and MEMORY_LIMIT_MB > 0:
        limit_bytes = MEMORY_LIMIT_MB * 1024 * 1024
        for lim_attr in ("RLIMIT_AS", "RLIMIT_DATA"):
            if hasattr(resource, lim_attr):
                try:
                    lim = getattr(resource, lim_attr)
                    soft, hard = resource.getrlimit(lim)
                    target = min(limit_bytes, hard) if hard > 0 else limit_bytes
                    resource.setrlimit(lim, (target, hard))
                    break
                except (ValueError, OSError):
                    continue

    # Keep a minimal execution namespace exposing only np, splats, and scratch.
    exec_globals = {
        "__builtins__": safe_builtins,
        "np": np,
        "splats": splats,
        "scratch": scratch,
    }

    finder = _ForbiddenSubmoduleFinder()
    sys.meta_path.insert(0, finder)
    status = "ok"
    error_msg = None
    try:
        compiled = compile(user_code, "<sandbox>", "exec")
        exec(compiled, exec_globals, exec_globals)
    except Exception:
        status = "runtime_error"
        error_msg = traceback.format_exc()
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    if status == "ok":
        out_splats = exec_globals.get("splats")
        if not isinstance(out_splats, dict):
            status = "validation_error"
            error_msg = "Variable 'splats' must remain a dict of NumPy arrays"
        else:
            required = ("means", "scales", "rotations", "opacities", "colors", "background")
            missing = [k for k in required if k not in out_splats]
            if missing:
                status = "validation_error"
                error_msg = f"Missing required keys in splats: {missing}"
            else:
                try:
                    np.savez(
                        STATE_OUT,
                        means=np.asarray(out_splats["means"], dtype=np.float32),
                        scales=np.asarray(out_splats["scales"], dtype=np.float32),
                        rotations=np.asarray(out_splats["rotations"], dtype=np.float32),
                        opacities=np.asarray(out_splats["opacities"], dtype=np.float32),
                        colors=np.asarray(out_splats["colors"], dtype=np.float32),
                        background=np.asarray(out_splats["background"], dtype=np.float32),
                    )
                except Exception as exc:
                    status = "validation_error"
                    error_msg = f"Failed to serialize splats: {exc}"

        if status == "ok":
            out_scratch = exec_globals.get("scratch", {})
            try:
                with open(SCRATCH_OUT, "w", encoding="utf-8") as f:
                    json.dump(out_scratch, f)
            except Exception as exc:
                status = "validation_error"
                error_msg = f"Variable 'scratch' must remain JSON-serializable: {exc}"

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({"status": status, "error": error_msg}, f)
    """
).strip()


def _sanitize_render_tag(tag: str) -> str:
    """Restrict LLM-supplied render tags to safe filename characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(tag)).strip("_")
    return cleaned[:40] or "view"


def _scrub_host_paths(text: str | None, tmp_dir: str | None = None) -> str | None:
    """Strip local host paths and usernames before returning output/tracebacks to external APIs."""
    if text is None:
        return None
    out = text
    if tmp_dir:
        out = out.replace(tmp_dir, "<sandbox_tmp>")
    # Scrub full File paths BEFORE replacing $HOME or $CWD so leading '/' still matches.
    out = re.sub(r'File "/[^"]+/(site-packages/[^"]+)"', r'File "<venv>/\1"', out)
    out = re.sub(r'File "/[^"]+/([^"/]+\.py)"', r'File "<lib>/\1"', out)
    cwd = str(Path.cwd().resolve())
    if cwd and cwd != "/":
        out = out.replace(cwd, "<repo>")
    home = str(Path.home())
    if home and home != "/":
        out = out.replace(home, "<home>")
    return out


@dataclass(frozen=True)
class SandboxConfig:
    """Configuration controlling isolation, limits, and render budgets."""

    max_renders: int = 5
    max_exec_steps: int = 30
    timeout_seconds: float = 5.0
    max_output_chars: int = 8_000
    max_memory_mb: int = 1024
    max_splats: int = 10_000
    render_height: int = 64
    render_width: int = 64
    render_display_scale: int = 1
    allow_python: bool = True
    block_self_render: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecResult:
    """Outcome of a single sandboxed Python execution step."""

    step_index: int
    ok: bool
    status: str  # "ok" | "policy_violation" | "runtime_error" | "validation_error" | "timeout" | "step_limit"
    stdout: str
    stderr: str
    error: str | None
    duration_ms: float
    committed: bool
    diff: SplatDiffReport | None
    policy_check: PolicyCheckResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "ok": self.ok,
            "status": self.status,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
            "committed": self.committed,
            "diff": self.diff.to_dict() if self.diff else None,
            "policy_summary": self.policy_check.summary() if self.policy_check else None,
        }


def scene_sha256(scene: SplatScene2D) -> str:
    """Deterministic content hash of a 2DGS scene."""
    h = hashlib.sha256()
    h.update(scene.to_array().tobytes())
    h.update(np.asarray(scene.background, dtype=np.float32).tobytes())
    return h.hexdigest()


class SplatSandbox:
    """Reproducible, gradient-free sandbox for reading and editing a 2DGS scene.

    Guarantees:
    - Every `execute(code)` call passes static AST policy checks first.
    - Execution happens inside a fresh, isolated subprocess with restricted builtins,
      an allowlisted import hook + meta_path blocker against lazy submodule escapes
      (e.g. `scipy.optimize`), memory cap, scrubbed environment, scrubbed tracebacks,
      private temporary cwd, and hard wall-clock timeout.
    - Invalid edits (NaNs, negative scales, out-of-bounds colors/opacities, excessive
      splat counts, runtime crashes, or timeouts) are atomically rolled back so the
      sandbox always holds a valid `SplatScene2D`.
    - Visual inspection is strictly gated through `render()` and `RenderBudget`.
    """

    def __init__(
        self,
        initial_scene: SplatScene2D,
        config: SandboxConfig | None = None,
        render_dir: str | Path | None = None,
        *,
        placebo_scene: SplatScene2D | None = None,
    ) -> None:
        self._config = config or SandboxConfig()
        self._initial_scene = initial_scene.copy()
        self._scene = initial_scene.copy()
        self._placebo_scene = placebo_scene.copy() if placebo_scene is not None else None
        self._scratch: dict[str, Any] = {}
        self._budget = RenderBudget(max_renders=self._config.max_renders)
        self._step_count = 0
        self._render_dir = Path(render_dir) if render_dir is not None else None
        if self._render_dir is not None:
            self._render_dir.mkdir(parents=True, exist_ok=True)

    @property
    def config(self) -> SandboxConfig:
        return self._config

    @property
    def scene(self) -> SplatScene2D:
        return self._scene.copy()

    @property
    def initial_scene(self) -> SplatScene2D:
        return self._initial_scene.copy()

    @property
    def scratch(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._scratch))

    @property
    def budget(self) -> RenderBudget:
        return self._budget

    @property
    def step_count(self) -> int:
        return self._step_count

    def _truncate(self, text: str) -> str:
        limit = self._config.max_output_chars
        if len(text) <= limit:
            return text
        return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"

    def execute(self, code: str) -> ExecResult:
        """Validate and run one Python code snippet against the working splat tensors."""
        t0 = time.perf_counter()

        if not self._config.allow_python:
            return ExecResult(
                step_index=self._step_count,
                ok=False,
                status="python_disabled",
                stdout="",
                stderr="",
                error="Python execution is disabled in raw-text blind mode.",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                committed=False,
                diff=None,
            )

        if self._step_count >= self._config.max_exec_steps:
            return ExecResult(
                step_index=self._step_count,
                ok=False,
                status="step_limit",
                stdout="",
                stderr="",
                error=f"Execution step limit ({self._config.max_exec_steps}) exceeded.",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                committed=False,
                diff=None,
            )

        self._step_count += 1
        step_idx = self._step_count

        policy_result = validate_code(
            code,
            block_self_render=self._config.block_self_render,
        )
        if not policy_result.ok:
            return ExecResult(
                step_index=step_idx,
                ok=False,
                status="policy_violation",
                stdout="",
                stderr="",
                error=policy_result.summary(),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                committed=False,
                diff=None,
                policy_check=policy_result,
            )

        with tempfile.TemporaryDirectory(prefix="splat_sandbox_") as tmp:
            tmp_path = Path(tmp)
            worker_path = tmp_path / "worker.py"
            code_path = tmp_path / "agent_code.py"
            state_in = tmp_path / "state_in.npz"
            state_out = tmp_path / "state_out.npz"
            scratch_in = tmp_path / "scratch_in.json"
            scratch_out = tmp_path / "scratch_out.json"
            result_path = tmp_path / "result.json"

            worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")
            code_path.write_text(code, encoding="utf-8")
            np.savez(state_in, **self._scene.to_dict())
            scratch_in.write_text(json.dumps(self._scratch), encoding="utf-8")

            # Scrub environment variables (no API keys, no custom PYTHONPATH)
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONNOUSERSITE": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            }
            if "HOME" in os.environ:
                clean_env["HOME"] = str(tmp_path)

            cmd = [
                sys.executable,
                str(worker_path),
                json.dumps(sorted(ALLOWED_MODULES)),
                json.dumps(sorted(FORBIDDEN_SUBMODULES)),
                json.dumps(sorted(FORBIDDEN_NUMPY_IO_ATTRS | FORBIDDEN_ESCAPE_ATTRS)),
                str(state_in),
                str(state_out),
                str(scratch_in),
                str(scratch_out),
                str(code_path),
                str(result_path),
                str(self._config.max_memory_mb),
            ]

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_path),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=self._config.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = self._truncate(
                    _scrub_host_paths(
                        exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                        tmp,
                    )
                    or ""
                )
                stderr = self._truncate(
                    _scrub_host_paths(
                        exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                        tmp,
                    )
                    or ""
                )
                return ExecResult(
                    step_index=step_idx,
                    ok=False,
                    status="timeout",
                    stdout=stdout,
                    stderr=stderr,
                    error=f"Execution timed out after {self._config.timeout_seconds:.1f}s.",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    committed=False,
                    diff=None,
                    policy_check=policy_result,
                )

            stdout = self._truncate(_scrub_host_paths(proc.stdout, tmp) or "")
            stderr = self._truncate(_scrub_host_paths(proc.stderr, tmp) or "")
            duration_ms = (time.perf_counter() - t0) * 1000.0

            if not result_path.exists():
                return ExecResult(
                    step_index=step_idx,
                    ok=False,
                    status="runtime_error",
                    stdout=stdout,
                    stderr=stderr,
                    error=f"Sandbox worker exited unexpectedly (code {proc.returncode}).",
                    duration_ms=duration_ms,
                    committed=False,
                    diff=None,
                    policy_check=policy_result,
                )

            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if payload["status"] != "ok":
                return ExecResult(
                    step_index=step_idx,
                    ok=False,
                    status=payload["status"],
                    stdout=stdout,
                    stderr=stderr,
                    error=_scrub_host_paths(payload.get("error"), tmp),
                    duration_ms=duration_ms,
                    committed=False,
                    diff=None,
                    policy_check=policy_result,
                )

            # Validate candidate scene before committing (atomic rollback on failure)
            try:
                candidate = SplatScene2D.load_npz(state_out)
                if candidate.n_splats > self._config.max_splats:
                    raise ValueError(
                        f"Splat count {candidate.n_splats} exceeds sandbox limit {self._config.max_splats}"
                    )
                new_scratch = json.loads(scratch_out.read_text(encoding="utf-8"))
                if not isinstance(new_scratch, dict):
                    raise ValueError("scratch must remain a JSON object (dict)")
            except Exception as exc:
                return ExecResult(
                    step_index=step_idx,
                    ok=False,
                    status="validation_error",
                    stdout=stdout,
                    stderr=stderr,
                    error=_scrub_host_paths(f"Candidate state rejected (rolled back): {exc}", tmp),
                    duration_ms=duration_ms,
                    committed=False,
                    diff=None,
                    policy_check=policy_result,
                )

            diff = compute_splat_diff(self._scene, candidate)
            self._scene = candidate
            self._scratch = new_scratch
            return ExecResult(
                step_index=step_idx,
                ok=True,
                status="ok",
                stdout=stdout,
                stderr=stderr,
                error=None,
                duration_ms=duration_ms,
                committed=True,
                diff=diff,
                policy_check=policy_result,
            )

    def render(
        self,
        *,
        tag: str = "inspect",
        height: int | None = None,
        width: int | None = None,
    ) -> tuple[np.ndarray, RenderRecord]:
        """Spend one render credit to render the current working scene."""
        h = int(height or self._config.render_height)
        w = int(width or self._config.render_width)
        digest = scene_sha256(self._scene)
        safe_tag = _sanitize_render_tag(tag)

        # Consume budget BEFORE rendering so 0-render runs never invoke the renderer.
        next_index = self._budget.used + 1
        img_path_str: str | None = None
        if self._render_dir is not None:
            img_path = self._render_dir / f"render_{next_index:03d}_{safe_tag}.png"
            img_path_str = str(img_path)

        record = self._budget.consume(
            tag=safe_tag,
            height=h,
            width=w,
            n_splats=self._scene.n_splats,
            scene_sha256=digest,
            image_path=img_path_str,
        )
        render_source = self._placebo_scene if self._placebo_scene is not None else self._scene
        image = render_2dgs(render_source, height=h, width=w)
        if self._render_dir is not None and img_path_str is not None:
            arr_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr_u8, mode="RGB")
            scale = max(1, int(self._config.render_display_scale))
            if scale > 1:
                pil_img = pil_img.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)
            pil_img.save(img_path_str)
        return image, record
