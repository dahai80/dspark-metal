"""Smoke tests: the package imports and public surface is wired correctly.

Intentionally does not load any model weights. A contributor can run this
without an Apple Silicon GPU and without a multi-GB model download.
"""
from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

CLI_MODULES = [
    "dspark_mlx.cli",
    "dspark_mlx.benchmark_cli",
    "dspark_mlx.chat_cli",
]


def test_public_api_importable():
    import dspark_mlx

    expected = {
        "DSparkGenerator",
        "DSparkResult",
        "DSparkStreamEvent",
        "DSparkDraftModel",
        "LoadedTargetModel",
        "adapter_for_model_type",
        "dspark_generate",
        "dspark_generate_stream",
        "load_draft_model",
        "load_target_model",
        "longest_prefix_match",
        "sample_tokens",
    }
    assert expected.issubset(set(dspark_mlx.__all__))
    for name in expected:
        assert hasattr(dspark_mlx, name), f"missing export: {name}"


def test_all_submodules_importable():
    import dspark_mlx

    submodules = [
        f"dspark_mlx.{module.name}"
        for module in pkgutil.iter_modules(dspark_mlx.__path__)
    ]
    assert submodules, "no submodules discovered"
    for name in submodules:
        importlib.import_module(name)


def test_removed_modules_are_gone():
    import dspark_mlx

    submodule_names = {
        module.name for module in pkgutil.iter_modules(dspark_mlx.__path__)
    }
    for removed in ("custom_qwen35_model", "model_prep", "openai_server", "inspect_cli"):
        assert removed not in submodule_names, f"{removed} should have been stripped"


def test_generator_is_callable_class():
    from dspark_mlx import DSparkGenerator

    assert callable(DSparkGenerator)


def test_pyproject_entry_points_resolve():
    tomllib = pytest.importorskip("tomllib")

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    scripts = pyproject["project"]["scripts"]
    assert set(scripts) == {
        "dspark-mlx",
        "dspark-mlx-bench",
        "dspark-mlx-chat",
        "dspark-mlx-convert",
    }
    for name, target in scripts.items():
        module_name, func_name = target.split(":")
        module = importlib.import_module(module_name)
        func = getattr(module, func_name, None)
        assert callable(func), f"entry point {name} -> {target} does not resolve"


@pytest.mark.parametrize("module_name", CLI_MODULES)
def test_cli_help_runs(module_name):
    result = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


def test_cli_verify_mode_defaults_to_full_lossless():
    from dspark_mlx import chat_cli, cli

    saved_argv = sys.argv
    try:
        for module in (cli, chat_cli):
            sys.argv = [module.__name__]
            args = module.parse_args()
            assert args.verify_mode == "full"
            assert args.confidence_threshold == 0.0
    finally:
        sys.argv = saved_argv


def test_cli_stream_flags_parse():
    from dspark_mlx import chat_cli, cli

    saved_argv = sys.argv
    try:
        for module in (cli, chat_cli):
            sys.argv = [module.__name__, "--stream"]
            args = module.parse_args()
            assert args.stream is True
    finally:
        sys.argv = saved_argv
