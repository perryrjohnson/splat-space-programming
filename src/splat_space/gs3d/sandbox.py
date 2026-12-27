"""Isolated, gradient-free subprocess sandbox & audit logger for Multi-View 3DGS.

Shares the exact audit-hardened static AST policy (`validate_code`) and host-path scrubber
(`_scrub_host_paths`) from `splat_space.sandbox`, while adding:
- 3DGS tensor state (`means (N,3), scales (N,3), quats (N,4), opacities (N,), colors (N,3), background (3,)`)
- Read-only `cameras` metadata dict exposing agent-selectable pinhole viewpoints
- Active multi-view `render(tag=..., camera=...)` with strict camera-space Z-sorting
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from splat_space.gs3d.renderer import (
    Camera3D,
    make_agent_cameras,
    render_3dgs,
)
from splat_space.gs3d.scene import (
    SplatDiff3D,
    SplatScene3D,
    compute_splat3d_diff,
    scene3d_sha256,
)
from splat_space.sandbox.budget import RenderBudget, RenderRecord
from splat_space.sandbox.executor import _sanitize_render_tag, _scrub_host_paths
from splat_space.sandbox.logger import _detect_git_state
from splat_space.sandbox.policy import (
    ALLOWED_MODULES,
    FORBIDDEN_ESCAPE_ATTRS,
    FORBIDDEN_NUMPY_IO_ATTRS,
    FORBIDDEN_SUBMODULES,
    PolicyCheckResult,
    validate_code,
)

_WORKER_SCRIPT_3D = textwrap.dedent(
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
    CAMERAS_IN = sys.argv[8]
    CODE_PATH = sys.argv[9]
    RESULT_PATH = sys.argv[10]
    MEMORY_LIMIT_MB = int(sys.argv[11])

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
    with open(CAMERAS_IN, "r", encoding="utf-8") as f:
        cameras = json.load(f)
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

    exec_globals = {
        "__builtins__": safe_builtins,
        "np": np,
        "splats": splats,
        "scratch": scratch,
        "cameras": cameras,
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
            required = ("means", "scales", "quats", "opacities", "colors", "background")
            missing = [k for k in required if k not in out_splats]
            if missing:
                status = "validation_error"
                error_msg = f"Missing required 3D splat keys: {missing}"
            else:
                try:
                    np.savez(
                        STATE_OUT,
                        means=np.asarray(out_splats["means"], dtype=np.float32),
                        scales=np.asarray(out_splats["scales"], dtype=np.float32),
                        quats=np.asarray(out_splats["quats"], dtype=np.float32),
                        opacities=np.asarray(out_splats["opacities"], dtype=np.float32),
                        colors=np.asarray(out_splats["colors"], dtype=np.float32),
                        background=np.asarray(out_splats["background"], dtype=np.float32),
                    )
                except Exception as exc:
                    status = "validation_error"
                    error_msg = f"Failed to serialize 3D splats: {exc}"

        if status == "ok":
            out_scratch = exec_globals.get("scratch", {})
            if not isinstance(out_scratch, dict):
                status = "validation_error"
                error_msg = "Variable 'scratch' must remain a dict"
            else:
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


@dataclass(frozen=True)
class SandboxConfig3D:
    max_renders: int = 4
    max_exec_steps: int = 18
    timeout_seconds: float = 8.0
    max_output_chars: int = 4_000
    max_memory_mb: int = 1024
    max_splats: int = 1200
    render_size: int = 192
    allow_python: bool = True
    block_self_render: bool = True
    default_camera: str = "iso_se"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecResult3D:
    step_index: int
    ok: bool
    status: str
    stdout: str
    stderr: str
    error: str | None
    duration_ms: float
    committed: bool
    diff: SplatDiff3D | None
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


class SplatSandbox3D:
    """Gradient-free isolated subprocess sandbox for Multi-View 3DGS programming."""

    supports_camera_selection: bool = True

    def __init__(
        self,
        initial_scene: SplatScene3D,
        config: SandboxConfig3D | None = None,
        render_dir: str | Path | None = None,
        cameras: dict[str, Camera3D] | None = None,
    ) -> None:
        self._config = config or SandboxConfig3D()
        self._initial_scene = initial_scene.copy()
        self._scene = initial_scene.copy()
        self._scratch: dict[str, Any] = {}
        self._budget = RenderBudget(max_renders=self._config.max_renders)
        self._step_count = 0
        self._render_dir = Path(render_dir) if render_dir is not None else None
        if self._render_dir is not None:
            self._render_dir.mkdir(parents=True, exist_ok=True)
        self._cameras = cameras or make_agent_cameras(size=self._config.render_size)

    @property
    def config(self) -> SandboxConfig3D:
        return self._config

    @property
    def scene(self) -> SplatScene3D:
        return self._scene.copy()

    @property
    def initial_scene(self) -> SplatScene3D:
        return self._initial_scene.copy()

    @property
    def budget(self) -> RenderBudget:
        return self._budget

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(self._cameras.keys())

    def _truncate(self, text: str) -> str:
        limit = self._config.max_output_chars
        if len(text) <= limit:
            return text
        return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"

    def execute(self, code: str) -> ExecResult3D:
        t0 = time.perf_counter()
        if not self._config.allow_python:
            return ExecResult3D(
                step_index=self._step_count,
                ok=False,
                status="python_disabled",
                stdout="",
                stderr="",
                error="Python execution is disabled.",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                committed=False,
                diff=None,
            )
        if self._step_count >= self._config.max_exec_steps:
            return ExecResult3D(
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

        policy_result = validate_code(code, block_self_render=self._config.block_self_render)
        if not policy_result.ok:
            return ExecResult3D(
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

        with tempfile.TemporaryDirectory(prefix="splat3d_sandbox_") as tmp:
            tmp_path = Path(tmp)
            worker_path = tmp_path / "worker.py"
            code_path = tmp_path / "agent_code.py"
            state_in = tmp_path / "state_in.npz"
            state_out = tmp_path / "state_out.npz"
            scratch_in = tmp_path / "scratch_in.json"
            scratch_out = tmp_path / "scratch_out.json"
            cameras_in = tmp_path / "cameras_in.json"
            result_path = tmp_path / "result.json"

            worker_path.write_text(_WORKER_SCRIPT_3D, encoding="utf-8")
            code_path.write_text(code, encoding="utf-8")
            np.savez(state_in, **self._scene.to_dict())
            scratch_in.write_text(json.dumps(self._scratch), encoding="utf-8")
            cameras_in.write_text(
                json.dumps({k: v.to_metadata() for k, v in self._cameras.items()}),
                encoding="utf-8",
            )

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
                str(cameras_in),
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
                        exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""), tmp
                    )
                    or ""
                )
                stderr = self._truncate(
                    _scrub_host_paths(
                        exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""), tmp
                    )
                    or ""
                )
                return ExecResult3D(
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
                return ExecResult3D(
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
                return ExecResult3D(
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

            try:
                candidate = SplatScene3D.load_npz(state_out, max_splats=self._config.max_splats)
            except Exception as exc:
                return ExecResult3D(
                    step_index=step_idx,
                    ok=False,
                    status="validation_error",
                    stdout=stdout,
                    stderr=stderr,
                    error=f"Invalid 3D splat edit rolled back: {exc}",
                    duration_ms=duration_ms,
                    committed=False,
                    diff=None,
                    policy_check=policy_result,
                )

            diff = compute_splat3d_diff(self._scene, candidate)
            self._scene = candidate
            self._scratch = json.loads(scratch_out.read_text(encoding="utf-8"))
            return ExecResult3D(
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

    def render(self, *, tag: str = "view", camera: str | None = None) -> tuple[np.ndarray, RenderRecord]:
        if not camera or not str(camera).strip():
            valid = ", ".join(self._cameras.keys())
            raise ValueError(
                f"3DGS `render_scene` requires an explicit `camera` argument. Valid cameras: {valid}"
            )
        cam_name = str(camera).strip()
        if cam_name not in self._cameras:
            valid = ", ".join(self._cameras.keys())
            raise ValueError(f"Unknown camera '{cam_name}'. Valid cameras: {valid}")
        cam = self._cameras[cam_name]

        # Enforce render budget BEFORE writing any PNG to disk
        if self._budget.remaining <= 0:
            self._budget.consume(
                scene_sha256=scene3d_sha256(self._scene),
                height=cam.height,
                width=cam.width,
                n_splats=self._scene.n_splats,
                tag=f"{cam_name}:{tag}",
                image_path=None,
            )

        safe_tag = _sanitize_render_tag(f"{cam_name}_{tag}")
        img = render_3dgs(self._scene, cam)
        next_idx = self._budget.used + 1
        img_path: str | None = None
        if self._render_dir is not None:
            from PIL import Image

            dest = self._render_dir / f"render_{next_idx:03d}_{safe_tag}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8, mode="RGB").save(dest)
            img_path = str(dest)

        rec = self._budget.consume(
            scene_sha256=scene3d_sha256(self._scene),
            height=cam.height,
            width=cam.width,
            n_splats=self._scene.n_splats,
            tag=f"{cam_name}:{tag}",
            image_path=img_path,
        )
        return img, rec


class RunAuditLogger3D:
    """Immutable audit logger for 3DGS episodes (mirrors 2DGS `RunAuditLogger`)."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        experiment: str,
        scene_name: str,
        model_name: str,
        seed: int,
        sandbox_config: SandboxConfig3D,
        initial_scene: SplatScene3D,
        adapter_config: dict[str, Any] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.steps_dir = self.run_dir / "steps"
        self.renders_dir = self.run_dir / "renders"
        self.steps_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)

        self._initial_scene = initial_scene.copy()
        self._sandbox_config = sandbox_config
        self._event_counter = 0

        initial_scene.save_npz(self.run_dir / "initial_splats.npz")
        git_commit, git_dirty = _detect_git_state()
        self._manifest: dict[str, Any] = {
            "experiment": experiment,
            "scene_name": scene_name,
            "model_name": model_name,
            "seed": seed,
            "started_utc": datetime.now(UTC).isoformat(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "sandbox_config": sandbox_config.to_dict(),
            "adapter_config": adapter_config or {},
            "initial_scene_sha256": scene3d_sha256(initial_scene),
            "initial_scene_summary": initial_scene.summary(),
            "extra_metadata": extra_metadata or {},
        }
        self._write_json(self.run_dir / "manifest.json", self._manifest)

    @property
    def event_count(self) -> int:
        return self._event_counter

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def log_exec_step(self, *, code: str, result: ExecResult3D, reasoning: str | None = None) -> Path:
        self._event_counter += 1
        out = self.steps_dir / f"event_{self._event_counter:03d}_exec.json"
        self._write_json(
            out,
            {
                "event_index": self._event_counter,
                "event_type": "exec",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "reasoning": reasoning,
                "code": code,
                "result": result.to_dict(),
            },
        )
        return out

    def log_render_step(self, *, record: RenderRecord, reasoning: str | None = None) -> Path:
        self._event_counter += 1
        out = self.steps_dir / f"event_{self._event_counter:03d}_render.json"
        self._write_json(
            out,
            {
                "event_index": self._event_counter,
                "event_type": "render",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "reasoning": reasoning,
                "record": record.to_dict(),
            },
        )
        return out

    def log_final_answer(self, *, answer: str, reasoning: str | None = None) -> Path:
        self._event_counter += 1
        out = self.steps_dir / f"event_{self._event_counter:03d}_final.json"
        self._write_json(
            out,
            {
                "event_index": self._event_counter,
                "event_type": "final_answer",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "reasoning": reasoning,
                "answer": answer,
            },
        )
        return out

    def log_budget_stop(self, *, reason: str, spent_usd: float, max_cost_usd: float, scope: str = "episode") -> Path:
        self._event_counter += 1
        out = self.steps_dir / f"event_{self._event_counter:03d}_budget_stop.json"
        self._write_json(
            out,
            {
                "event_index": self._event_counter,
                "event_type": "cost_budget_stop",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "scope": scope,
                "spent_usd": round(float(spent_usd), 6),
                "max_cost_usd": round(float(max_cost_usd), 6),
                "reason": reason,
            },
        )
        return out

    def log_invalid_step(self, *, reason: str) -> Path:
        self._event_counter += 1
        out = self.steps_dir / f"event_{self._event_counter:03d}_invalid.json"
        self._write_json(
            out,
            {
                "event_index": self._event_counter,
                "event_type": "invalid_action",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "reason": reason,
            },
        )
        return out

    def finalize(
        self,
        *,
        final_scene: SplatScene3D,
        budget: RenderBudget,
        evaluation: dict[str, Any],
        final_answer: str | None = None,
    ) -> Path:
        final_scene.save_npz(self.run_dir / "final_splats.npz")
        total_diff = compute_splat3d_diff(self._initial_scene, final_scene)
        eval_payload = {
            "finished_utc": datetime.now(UTC).isoformat(),
            "final_scene_sha256": scene3d_sha256(final_scene),
            "final_scene_summary": final_scene.summary(),
            "total_splat_diff": total_diff.to_dict(),
            "render_budget": budget.to_dict(),
            "total_events": self._event_counter,
            "final_answer": final_answer,
            "evaluation": evaluation,
        }
        eval_path = self.run_dir / "evaluation.json"
        self._write_json(eval_path, eval_payload)
        return eval_path
