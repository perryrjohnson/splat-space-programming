"""Static AST policy enforcement for the gradient-free Splat-Space sandbox.

Enforces three core scientific & security invariants before execution:
1. No gradient / ML optimizer frameworks (torch, jax, tensorflow, sklearn, scipy.optimize).
2. No filesystem, network, OS, or subprocess escape (os, sys, open, socket, urllib, etc.).
3. No bypassing the budgeted render tool by importing internal renderer/benchmark modules.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "collections",
        "copy",
        "dataclasses",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numpy",
        "random",
        "re",
        "scipy",
        "statistics",
    }
)

FORBIDDEN_SUBMODULES: frozenset[str] = frozenset(
    {
        "scipy.optimize",
        "scipy.io",
        "numpy.testing",
        "numpy.f2py",
        "numpy.distutils",
        "numpy.ctypeslib",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_NUMPY_IO_ATTRS: frozenset[str] = frozenset(
    {
        "DataSource",
        "NpzFile",
        "dump",
        "fromfile",
        "genfromtxt",
        "load",
        "loadtxt",
        "memmap",
        "npyio",
        "open",
        "open_memmap",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "tofile",
    }
)

# Private / re-exported module attributes that allow escaping allowed stdlib/numpy/scipy modules
FORBIDDEN_ESCAPE_ATTRS: frozenset[str] = frozenset(
    {
        "_io",
        "_iotools",
        "_npyio_impl",
        "_os",
        "_sys",
        "abc",
        "attrgetter",
        "builtins",
        "codecs",
        "contextlib",
        "copyreg",
        "ctypes",
        "ctypeslib",
        "distutils",
        "enum",
        "f2py",
        "format_map",
        "http",
        "importlib",
        "inspect",
        "io",
        "itemgetter",
        "keyword",
        "linecache",
        "methodcaller",
        "modules",
        "numbers",
        "operator",
        "optimize",
        "os",
        "pathlib",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "testing",
        "types",
        "urllib",
        "warnings",
    }
)

_FORMAT_ATTR_ESCAPE_RE = re.compile(r"\{[^{}]*(?:\._|\[__)")


@dataclass(frozen=True)
class PolicyViolation:
    """Single static policy violation found in agent code."""

    rule: str
    message: str
    line: int | None = None


@dataclass(frozen=True)
class PolicyCheckResult:
    """Outcome of static AST policy validation."""

    ok: bool
    violations: tuple[PolicyViolation, ...] = ()
    warnings: tuple[str, ...] = ()

    def summary(self) -> str:
        if self.ok:
            return "OK" if not self.warnings else f"OK (warnings: {'; '.join(self.warnings)})"
        return "; ".join(
            f"[line {v.line}] {v.rule}: {v.message}" if v.line else f"{v.rule}: {v.message}"
            for v in self.violations
        )


def _check_module_name(
    full_name: str,
    line: int | None,
    allowed_modules: frozenset[str],
    forbidden_submodules: frozenset[str],
    violations: list[PolicyViolation],
) -> None:
    root = full_name.split(".")[0]
    if root not in allowed_modules:
        violations.append(
            PolicyViolation(
                rule="forbidden_import",
                message=f"Import of '{full_name}' is not allowed in the sandbox",
                line=line,
            )
        )
        return
    for banned in forbidden_submodules:
        if full_name == banned or full_name.startswith(f"{banned}."):
            violations.append(
                PolicyViolation(
                    rule="forbidden_submodule",
                    message=f"Submodule '{full_name}' is blocked to prevent optimizer/IO bypass",
                    line=line,
                )
            )


def _collect_local_assigned_names(tree: ast.AST) -> set[str]:
    """Collect variable names explicitly bound by the user snippet (e.g. `vars = np.var(...)`)."""
    assigned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
        elif isinstance(node, ast.arg):
            assigned.add(node.arg)
    return assigned


def validate_code(
    code: str,
    *,
    allowed_modules: frozenset[str] = ALLOWED_MODULES,
    forbidden_submodules: frozenset[str] = FORBIDDEN_SUBMODULES,
    max_code_chars: int = 50_000,
    block_self_render: bool = False,
) -> PolicyCheckResult:
    """Parse and statically audit Python code against sandbox security & gradient-free rules."""
    if not isinstance(code, str):
        return PolicyCheckResult(
            ok=False,
            violations=(PolicyViolation("invalid_input", "Code must be a string"),),
        )
    if len(code) > max_code_chars:
        return PolicyCheckResult(
            ok=False,
            violations=(
                PolicyViolation(
                    "code_too_large",
                    f"Code length {len(code)} exceeds limit of {max_code_chars} characters",
                ),
            ),
        )

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return PolicyCheckResult(
            ok=False,
            violations=(
                PolicyViolation(
                    rule="syntax_error",
                    message=f"SyntaxError: {exc.msg}",
                    line=exc.lineno,
                ),
            ),
        )

    violations: list[PolicyViolation] = []
    warnings: list[str] = []
    seen_grid_ops: set[str] = set()
    seen_exp_ops: bool = False
    seen_e_const: bool = False
    seen_pow_ops: bool = False
    seen_var_pow: bool = False
    seen_compositing_ops: bool = False
    local_assigned = _collect_local_assigned_names(tree)

    def _is_const_exponent(exp_node: ast.AST) -> bool:
        if isinstance(exp_node, ast.Constant):
            return True
        return (
            isinstance(exp_node, ast.UnaryOp)
            and isinstance(exp_node.op, (ast.UAdd, ast.USub))
            and isinstance(exp_node.operand, ast.Constant)
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in {"meshgrid", "mgrid", "ogrid", "indices", "linspace", "arange"}:
                seen_grid_ops.add(node.attr)
            elif node.attr in {"exp", "exp2", "expm1"}:
                seen_exp_ops = True
            elif node.attr == "e":
                seen_e_const = True
            elif node.attr in {"power", "float_power"}:
                seen_pow_ops = True
            elif node.attr in {"cumprod", "accumulate", "prod"}:
                seen_compositing_ops = True
        elif isinstance(node, ast.Name):
            if node.id in {"meshgrid", "mgrid", "ogrid", "indices", "linspace", "arange"}:
                seen_grid_ops.add(node.id)
            elif node.id in {"exp", "exp2", "expm1"}:
                seen_exp_ops = True
            elif node.id in {"power", "float_power", "pow"}:
                seen_pow_ops = True
            elif node.id in {"cumprod", "accumulate", "prod"}:
                seen_compositing_ops = True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            seen_pow_ops = True
            if not _is_const_exponent(node.right):
                seen_var_pow = True
        elif isinstance(node, ast.Call):
            fn = node.func
            if (
                (isinstance(fn, ast.Attribute) and fn.attr in {"power", "float_power"})
                or (isinstance(fn, ast.Name) and fn.id in {"power", "float_power", "pow"})
            ) and len(node.args) >= 2 and not _is_const_exponent(node.args[1]):
                seen_var_pow = True
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, float)
            and abs(node.value - 2.718281828) < 0.01
        ):
            seen_e_const = True
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _FORMAT_ATTR_ESCAPE_RE.search(node.value)
        ):
            violations.append(
                PolicyViolation(
                    rule="forbidden_format_escape",
                    message="Format string private/dunder attribute traversal is blocked in the sandbox",
                    line=node.lineno,
                )
            )

        # 1. Import statements
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module_name(
                    alias.name,
                    node.lineno,
                    allowed_modules,
                    forbidden_submodules,
                    violations,
                )

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append(
                    PolicyViolation(
                        rule="forbidden_relative_import",
                        message="Relative imports are not allowed in the sandbox",
                        line=node.lineno,
                    )
                )
            elif node.module is not None:
                _check_module_name(
                    node.module,
                    node.lineno,
                    allowed_modules,
                    forbidden_submodules,
                    violations,
                )
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(
                            PolicyViolation(
                                rule="forbidden_wildcard_import",
                                message=f"Wildcard import from '{node.module}' is blocked in the sandbox",
                                line=node.lineno,
                            )
                        )
                        continue
                    if alias.name.startswith("_"):
                        violations.append(
                            PolicyViolation(
                                rule="forbidden_private_import",
                                message=f"Importing private symbol '{node.module}.{alias.name}' is blocked in the sandbox",
                                line=node.lineno,
                            )
                        )
                        continue
                    if alias.name in FORBIDDEN_NUMPY_IO_ATTRS:
                        violations.append(
                            PolicyViolation(
                                rule="forbidden_io_attr",
                                message=f"Importing IO helper '{node.module}.{alias.name}' is blocked in the sandbox",
                                line=node.lineno,
                            )
                        )
                        continue
                    if alias.name in FORBIDDEN_ESCAPE_ATTRS:
                        violations.append(
                            PolicyViolation(
                                rule="forbidden_submodule",
                                message=f"Importing '{node.module}.{alias.name}' is blocked in the sandbox",
                                line=node.lineno,
                            )
                        )
                        continue
                    combined = f"{node.module}.{alias.name}"
                    for banned in forbidden_submodules:
                        if combined == banned or combined.startswith(f"{banned}."):
                            violations.append(
                                PolicyViolation(
                                    rule="forbidden_submodule",
                                    message=f"Importing '{combined}' is blocked in the sandbox",
                                    line=node.lineno,
                                )
                            )

        # 2. Direct calls to forbidden builtins
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                violations.append(
                    PolicyViolation(
                        rule="forbidden_builtin",
                        message=f"Call to '{node.func.id}()' is not allowed in the sandbox",
                        line=node.lineno,
                    )
                )

        # 3. References to forbidden builtins or dunder names
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                violations.append(
                    PolicyViolation(
                        rule="forbidden_dunder",
                        message=f"Dunder name '{node.id}' is not allowed in the sandbox",
                        line=node.lineno,
                    )
                )
            elif (
                node.id in FORBIDDEN_BUILTINS
                and isinstance(node.ctx, ast.Load)
                and node.id not in local_assigned
            ):
                violations.append(
                    PolicyViolation(
                        rule="forbidden_name",
                        message=f"Referencing '{node.id}' is not allowed in the sandbox",
                        line=node.lineno,
                    )
                )

        # 4. Private/dunder attribute escapes (blocks collections._sys, __subclasses__, etc.),
        #    optimizer attrs, & numpy IO helpers (DataSource, dump, open, load, etc.)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                violations.append(
                    PolicyViolation(
                        rule="forbidden_dunder_attr",
                        message=f"Attribute '{node.attr}' is blocked in the sandbox",
                        line=node.lineno,
                    )
                )
            elif node.attr.startswith("_"):
                violations.append(
                    PolicyViolation(
                        rule="forbidden_private_attr",
                        message=f"Private attribute '{node.attr}' is blocked in the sandbox",
                        line=node.lineno,
                    )
                )
            elif node.attr in FORBIDDEN_NUMPY_IO_ATTRS:
                violations.append(
                    PolicyViolation(
                        rule="forbidden_io_attr",
                        message=f"File IO attribute '{node.attr}' is blocked in the sandbox",
                        line=node.lineno,
                    )
                )
            elif node.attr in FORBIDDEN_ESCAPE_ATTRS:
                violations.append(
                    PolicyViolation(
                        rule="forbidden_escape_attr",
                        message=f"Attribute '{node.attr}' is blocked to prevent sandbox/optimizer escape",
                        line=node.lineno,
                    )
                )

    effective_exp = seen_exp_ops or (seen_e_const and seen_pow_ops) or seen_var_pow
    if (seen_grid_ops and effective_exp) or (effective_exp and seen_compositing_ops):
        reason = (
            f"grid construction ({sorted(seen_grid_ops)}) combined with exponential evaluation"
            if seen_grid_ops
            else "alpha-compositing (cumprod/prod/accumulate) combined with exponential evaluation"
        )
        msg = f"Detected {reason}; possible hand-rolled pixel renderer"
        if block_self_render:
            violations.append(PolicyViolation(rule="self_render_blocked", message=msg))
        else:
            warnings.append(msg)

    return PolicyCheckResult(
        ok=len(violations) == 0,
        violations=tuple(violations),
        warnings=tuple(warnings),
    )
