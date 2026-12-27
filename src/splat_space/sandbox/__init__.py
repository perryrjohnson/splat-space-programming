"""Strict, gradient-free, reproducible sandbox and audit logger for Splat-Space Programming."""

from splat_space.sandbox.budget import RenderBudget, RenderBudgetExceeded, RenderRecord
from splat_space.sandbox.executor import ExecResult, SandboxConfig, SplatSandbox
from splat_space.sandbox.logger import RunAuditLogger
from splat_space.sandbox.policy import (
    ALLOWED_MODULES,
    FORBIDDEN_BUILTINS,
    FORBIDDEN_SUBMODULES,
    PolicyCheckResult,
    PolicyViolation,
    validate_code,
)

__all__ = [
    "ALLOWED_MODULES",
    "FORBIDDEN_BUILTINS",
    "FORBIDDEN_SUBMODULES",
    "ExecResult",
    "PolicyCheckResult",
    "PolicyViolation",
    "RenderBudget",
    "RenderBudgetExceeded",
    "RenderRecord",
    "RunAuditLogger",
    "SandboxConfig",
    "SplatSandbox",
    "validate_code",
]
