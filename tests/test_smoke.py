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
    "dspark_metal.cli",
    "dspark_metal.benchmark_cli",
    "dspark_metal.chat_cli",
]


def test_public_api_importable():
    import dspark_metal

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
    assert expected.issubset(set(dspark_metal.__all__))
    for name in expected:
        assert hasattr(dspark_metal, name), f"missing export: {name}"


def test_all_submodules_importable():
    import dspark_metal

    submodules = [
        f"dspark_metal.{module.name}"
        for module in pkgutil.iter_modules(dspark_metal.__path__)
    ]
    assert submodules, "no submodules discovered"
    for name in submodules:
        importlib.import_module(name)


def test_removed_modules_are_gone():
    import dspark_metal

    submodule_names = {
        module.name for module in pkgutil.iter_modules(dspark_metal.__path__)
    }
    for removed in ("custom_qwen35_model", "model_prep", "openai_server", "inspect_cli"):
        assert removed not in submodule_names, f"{removed} should have been stripped"


def test_generator_is_callable_class():
    from dspark_metal import DSparkGenerator

    assert callable(DSparkGenerator)


def test_pyproject_entry_points_resolve():
    tomllib = pytest.importorskip("tomllib")

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    scripts = pyproject["project"]["scripts"]
    assert set(scripts) == {
        "dspark-metal",
        "dspark-metal-bench",
        "dspark-metal-chat",
        "dspark-metal-convert",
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
    from dspark_metal import chat_cli, cli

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
    from dspark_metal import chat_cli, cli

    saved_argv = sys.argv
    try:
        for module in (cli, chat_cli):
            sys.argv = [module.__name__, "--stream"]
            args = module.parse_args()
            assert args.stream is True
    finally:
        sys.argv = saved_argv


class _RecordingTokenizer:
    """Fake tokenizer that records chat-template kwargs (no model needed)."""

    def __init__(self, supports_thinking: bool = True):
        self.supports_thinking = supports_thinking
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        if not self.supports_thinking and "enable_thinking" in kwargs:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        self.calls.append(kwargs)
        return "templated:" + messages[-1]["content"]

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text) % 7 + 1))


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_build_prompt_threads_enable_thinking(enable_thinking):
    from dspark_metal.adapters import Qwen3TargetAdapter

    tok = _RecordingTokenizer()
    Qwen3TargetAdapter().build_prompt(tok, "hi", enable_thinking=enable_thinking)
    assert tok.calls[-1]["enable_thinking"] is enable_thinking


def test_build_prompt_defaults_thinking_off():
    from dspark_metal.adapters import Qwen3TargetAdapter

    tok = _RecordingTokenizer()
    Qwen3TargetAdapter().build_prompt(tok, "hi")
    assert tok.calls[-1]["enable_thinking"] is False


def test_build_prompt_falls_back_when_template_lacks_thinking():
    from dspark_metal.adapters import Qwen3TargetAdapter

    tok = _RecordingTokenizer(supports_thinking=False)
    out = Qwen3TargetAdapter().build_prompt(tok, "hi", enable_thinking=True)
    assert tok.calls[-1] == {"tokenize": False, "add_generation_prompt": True}
    assert out.shape[0] >= 1


def test_cli_think_flag_parses():
    import dspark_metal.cli as cli

    argv = sys.argv
    sys.argv = ["dspark-metal", "--think", "--prompt", "x"]
    try:
        args = cli.parse_args()
    finally:
        sys.argv = argv
    assert args.think is True


def test_chat_cli_quant_and_think_flags_parse():
    import dspark_metal.chat_cli as chat_cli

    argv = sys.argv
    sys.argv = ["dspark-metal-chat", "--think", "--draft-quant-bits", "8"]
    try:
        args = chat_cli.parse_args()
    finally:
        sys.argv = argv
    assert args.think is True and args.draft_quant_bits == 8
