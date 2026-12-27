"""Security and gradient-free policy tests for the Splat-Space AST validator."""

from __future__ import annotations

import pytest

from splat_space.sandbox.policy import validate_code


@pytest.mark.parametrize(
    "safe_code",
    [
        "x = np.mean(splats['means'], axis=0)\nprint(x)",
        "import math\nimport json\nfrom scipy.spatial import cKDTree\nprint(math.pi)",
        "from scipy import ndimage, stats\nscratch['ok'] = True",
        "mask = splats['opacities'] > 0.2\nfor k in ('means', 'scales', 'rotations', 'opacities', 'colors'):\n    splats[k] = splats[k][mask]",
    ],
)
def test_policy_allows_safe_numerical_code(safe_code: str) -> None:
    res = validate_code(safe_code)
    assert res.ok, f"Expected safe code to pass, got: {res.summary()}"
    assert res.violations == ()


@pytest.mark.parametrize(
    ("code", "expected_rule"),
    [
        # Gradient / ML optimizer frameworks
        ("import torch\n", "forbidden_import"),
        ("import jax.numpy as jnp\n", "forbidden_import"),
        ("import tensorflow as tf\n", "forbidden_import"),
        ("import sklearn\n", "forbidden_import"),
        ("import scipy.optimize\n", "forbidden_submodule"),
        ("from scipy.optimize import minimize\n", "forbidden_submodule"),
        ("from scipy import optimize\n", "forbidden_submodule"),
        # Internal renderer / benchmark / fitter bypass attempts
        ("import splat_space\n", "forbidden_import"),
        ("from splat_space.gs2d.renderer import render_2dgs\n", "forbidden_import"),
        ("from splat_space.gs2d.fitter import fit_2dgs\n", "forbidden_import"),
        # OS, filesystem, process, and network access
        ("import os\nos.listdir('.')\n", "forbidden_import"),
        ("import sys\n", "forbidden_import"),
        ("import subprocess\n", "forbidden_import"),
        ("import pathlib\n", "forbidden_import"),
        ("import socket\n", "forbidden_import"),
        ("import urllib.request\n", "forbidden_import"),
        ("import requests\n", "forbidden_import"),
        ("import importlib\n", "forbidden_import"),
        ("import ctypes\n", "forbidden_import"),
        ("import pickle\n", "forbidden_import"),
        ("from scipy.io import loadmat\n", "forbidden_submodule"),
        ("from . import secret\n", "forbidden_relative_import"),
        # Dangerous builtins
        ("open('/etc/passwd').read()\n", "forbidden_builtin"),
        ("eval('1+1')\n", "forbidden_builtin"),
        ("exec('x=1')\n", "forbidden_builtin"),
        ("__import__('os')\n", "forbidden_builtin"),
        ("getattr(np, 'load')\n", "forbidden_builtin"),
        ("globals()['__builtins__']\n", "forbidden_builtin"),
        # Python dunder sandbox escape chains
        ("x = ().__class__.__bases__[0].__subclasses__()\n", "forbidden_dunder_attr"),
        ("x = __builtins__\n", "forbidden_dunder"),
        # NumPy file IO escape
        ("np.load('/tmp/secret.npz')\n", "forbidden_io_attr"),
        ("np.save('/tmp/out.npy', splats['means'])\n", "forbidden_io_attr"),
        ("np.loadtxt('/etc/hosts')\n", "forbidden_io_attr"),
        # Syntax error
        ("def broken(:\n    pass\n", "syntax_error"),
    ],
)
def test_policy_blocks_disallowed_constructs(code: str, expected_rule: str) -> None:
    res = validate_code(code)
    assert not res.ok, f"Expected violation '{expected_rule}' for code: {code!r}"
    rules = {v.rule for v in res.violations}
    assert expected_rule in rules, f"Expected rule '{expected_rule}', got {rules}"


def test_policy_rejects_oversized_code() -> None:
    res = validate_code("x = 1\n" * 1000, max_code_chars=200)
    assert not res.ok
    assert res.violations[0].rule == "code_too_large"


def test_policy_flags_or_blocks_hand_rolled_pixel_renderer() -> None:
    self_render_code = (
        "xs = np.linspace(-1, 1, 32)\n"
        "gx, gy = np.meshgrid(xs, xs)\n"
        "g = np.exp(-0.5 * (gx**2 + gy**2))\n"
        "print(g.mean())\n"
    )
    warn_res = validate_code(self_render_code, block_self_render=False)
    assert warn_res.ok
    assert len(warn_res.warnings) == 1
    assert "hand-rolled pixel renderer" in warn_res.warnings[0]

    block_res = validate_code(self_render_code, block_self_render=True)
    assert not block_res.ok
    assert block_res.violations[0].rule == "self_render_blocked"
