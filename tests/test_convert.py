"""Tests for dspark_metal.convert.

Fail-path and policy tests run on tiny synthetic fixtures (no multi-GB
fabrication); tests against the real cached 4B checkpoint are marked
``integration`` so they can be deselected with ``-m "not integration"``.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from dspark_metal.convert import (
    AUDIT_FILENAME,
    CONFIG_FILENAME,
    WEIGHTS_FILENAME,
    ConversionError,
    convert_checkpoint,
    expected_tensor_shapes,
)
from dspark_metal.draft import DraftArgs, load_draft_model

SOURCE_REPO = "deepseek-ai/dspark_qwen3_4b_block7"
TARGET_REPO = "mlx-community/Qwen3-4B-bf16"

# ---------------------------------------------------------------------------
# Tiny synthetic fixtures
# ---------------------------------------------------------------------------

TINY_CONFIG = {
    "architectures": ["Qwen3DSparkModel"],
    "model_type": "qwen3",
    "hidden_size": 8,
    "num_hidden_layers": 2,
    "intermediate_size": 16,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "rms_norm_eps": 1e-6,
    "vocab_size": 32,
    "max_position_embeddings": 64,
    "rope_parameters": {"rope_theta": 12345.0, "rope_type": "default"},
    "tie_word_embeddings": False,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "block_size": 3,
    "target_layer_ids": [0, 2],
    "markov_rank": 4,
    "markov_head_type": "vanilla",
    "mask_token_id": 30,
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
    "num_anchors": 2,
    "num_target_layers": 4,
}


def make_source_dir(
    root: Path,
    config_overrides: dict | None = None,
    embed: mx.array | None = None,
    lm_head: mx.array | None = None,
) -> Path:
    config = dict(TINY_CONFIG)
    if config_overrides:
        config.update(config_overrides)
    source_dir = root / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "config.json").write_text(json.dumps(config))

    mx.random.seed(0)
    weights = {
        name: mx.random.normal(shape).astype(mx.bfloat16)
        for name, shape in expected_tensor_shapes(config).items()
    }
    if embed is not None:
        weights["embed_tokens.weight"] = embed
    if lm_head is not None:
        weights["lm_head.weight"] = lm_head
    mx.save_safetensors(str(source_dir / "model.safetensors"), weights)
    return source_dir


def make_target_dir(
    root: Path,
    embed: mx.array,
    *,
    tie_word_embeddings: bool = True,
    lm_head: mx.array | None = None,
    quantized: bool = False,
) -> Path:
    config: dict = {
        "model_type": "qwen3",
        "tie_word_embeddings": tie_word_embeddings,
        "vocab_size": TINY_CONFIG["vocab_size"],
        "hidden_size": TINY_CONFIG["hidden_size"],
    }
    if quantized:
        config["quantization"] = {"group_size": 64, "bits": 4}
    target_dir = root / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "config.json").write_text(json.dumps(config))
    weights = {"model.embed_tokens.weight": embed}
    if lm_head is not None:
        weights["lm_head.weight"] = lm_head
    mx.save_safetensors(str(target_dir / "model.safetensors"), weights)
    return target_dir


def shared_embed() -> mx.array:
    mx.random.seed(42)
    return mx.random.normal(
        (TINY_CONFIG["vocab_size"], TINY_CONFIG["hidden_size"])
    ).astype(mx.bfloat16)


# ---------------------------------------------------------------------------
# Synthetic-fixture tests
# ---------------------------------------------------------------------------


def test_emitted_config_schema(tmp_path):
    embed = shared_embed()
    source = make_source_dir(tmp_path, embed=embed, lm_head=embed)
    target = make_target_dir(tmp_path, embed)
    out = tmp_path / "out"
    convert_checkpoint(str(source), str(target), out)

    config = json.loads((out / CONFIG_FILENAME).read_text())
    dspark = config["dspark_config"]
    assert dspark["block_size"] == TINY_CONFIG["block_size"]
    assert dspark["target_layer_ids"] == TINY_CONFIG["target_layer_ids"]
    assert dspark["markov_rank"] == TINY_CONFIG["markov_rank"]
    assert dspark["markov_head_type"] == "vanilla"
    assert dspark["mask_token_id"] == TINY_CONFIG["mask_token_id"]
    assert dspark["enable_confidence_head"] is True
    assert dspark["confidence_head_with_markov"] is True
    assert dspark["num_anchors"] == TINY_CONFIG["num_anchors"]
    assert dspark["num_target_layers"] == TINY_CONFIG["num_target_layers"]
    assert dspark["reuse_target_embeddings"] is False
    # rope settings flattened from transformers 5.x nested rope_parameters.
    assert config["rope_theta"] == 12345.0
    assert config["rope_scaling"] is None
    assert config["dspark_conversion"]["schema_version"] == 1
    # DraftArgs (draft.py) parses the emitted schema.
    args = DraftArgs.from_dict(config)
    assert args.dspark_config["target_layer_ids"] == TINY_CONFIG["target_layer_ids"]
    assert args.rope_theta == 12345.0


def test_output_weights_match_expected_shapes(tmp_path):
    embed = shared_embed()
    source = make_source_dir(tmp_path, embed=embed, lm_head=embed)
    target = make_target_dir(tmp_path, embed)
    out = tmp_path / "out"
    convert_checkpoint(str(source), str(target), out)

    weights = mx.load(str(out / WEIGHTS_FILENAME))
    expected = expected_tensor_shapes(TINY_CONFIG)
    assert set(weights) == set(expected)
    for name, shape in expected.items():
        assert tuple(weights[name].shape) == shape, name
        assert weights[name].dtype == mx.bfloat16, name
    # Sanity: 2 layers x 11 tensors + 5 top-level + 2 markov + 2 confidence.
    assert len(expected) == 2 * 11 + 5 + 2 + 2


def test_audit_report_written_and_documented(tmp_path):
    embed = shared_embed()
    source = make_source_dir(tmp_path, embed=embed, lm_head=embed)
    target = make_target_dir(tmp_path, embed)
    out = tmp_path / "out"
    report = convert_checkpoint(str(source), str(target), out)

    on_disk = json.loads((out / AUDIT_FILENAME).read_text())
    assert on_disk == report
    for name in ("embed_tokens.weight", "lm_head.weight"):
        entry = report["tensors"][name]
        assert entry["comparable"] is True
        assert entry["identical"] is True
        assert entry["source_sha256"] == entry["target_sha256"]
    # lm_head compared against the tied embedding.
    assert report["tensors"]["lm_head.weight"]["target_tensor"] == (
        "model.embed_tokens.weight"
    )
    assert report["all_identical"] is True
    assert report["reuse_target_embeddings"] is False  # flag not passed


def test_audit_reports_differing_embeddings(tmp_path):
    embed = shared_embed()
    different = embed + mx.array(1.0).astype(mx.bfloat16)
    source = make_source_dir(tmp_path, embed=different, lm_head=embed)
    target = make_target_dir(tmp_path, embed)
    out = tmp_path / "out"
    report = convert_checkpoint(
        str(source), str(target), out, reuse_target_embeddings=True
    )

    assert report["tensors"]["embed_tokens.weight"]["identical"] is False
    assert report["tensors"]["embed_tokens.weight"]["max_abs_diff"] > 0
    assert report["tensors"]["lm_head.weight"]["identical"] is True
    assert report["all_identical"] is False
    # Reuse requested but not honored: copies must be materialized.
    assert report["reuse_target_embeddings"] is False
    weights = mx.load(str(out / WEIGHTS_FILENAME))
    assert "embed_tokens.weight" in weights
    assert "lm_head.weight" in weights


def test_reuse_flag_with_identical_embeddings_omits_copies(tmp_path):
    embed = shared_embed()
    source = make_source_dir(tmp_path, embed=embed, lm_head=embed)
    target = make_target_dir(tmp_path, embed)
    out = tmp_path / "out"
    report = convert_checkpoint(
        str(source), str(target), out, reuse_target_embeddings=True
    )

    assert report["reuse_target_embeddings"] is True
    weights = mx.load(str(out / WEIGHTS_FILENAME))
    assert "embed_tokens.weight" not in weights
    assert "lm_head.weight" not in weights
    config = json.loads((out / CONFIG_FILENAME).read_text())
    assert config["dspark_config"]["reuse_target_embeddings"] is True


def test_quantized_target_always_materializes_bf16_copies(tmp_path):
    embed = shared_embed()
    source = make_source_dir(tmp_path, embed=embed, lm_head=embed)
    target = make_target_dir(tmp_path, embed, quantized=True)
    out = tmp_path / "out"
    report = convert_checkpoint(
        str(source), str(target), out, reuse_target_embeddings=True
    )

    assert report["target_quantized"] is True
    assert report["reuse_target_embeddings"] is False
    for entry in report["tensors"].values():
        assert entry["comparable"] is False
        assert entry["identical"] is False
    weights = mx.load(str(out / WEIGHTS_FILENAME))
    assert weights["embed_tokens.weight"].dtype == mx.bfloat16
    assert weights["lm_head.weight"].dtype == mx.bfloat16
    config = json.loads((out / CONFIG_FILENAME).read_text())
    assert config["dspark_config"]["reuse_target_embeddings"] is False


# ---------------------------------------------------------------------------
# Load-time draft quantization (E1)
# ---------------------------------------------------------------------------

# Quantization needs group-size-divisible dims; the base TINY_CONFIG (hidden 8)
# is deliberately too small, so this variant scales every quantized axis to a
# multiple of the test group size (32).
QUANT_CONFIG_OVERRIDES = {
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "vocab_size": 64,
    "markov_rank": 32,
    "mask_token_id": 60,
}
QUANT_GROUP_SIZE = 32


def quant_embed() -> mx.array:
    mx.random.seed(7)
    return mx.random.normal(
        (QUANT_CONFIG_OVERRIDES["vocab_size"], QUANT_CONFIG_OVERRIDES["hidden_size"])
    ).astype(mx.bfloat16)


def convert_quantizable_draft(tmp_path: Path) -> Path:
    embed = quant_embed()
    source = make_source_dir(
        tmp_path, config_overrides=QUANT_CONFIG_OVERRIDES, embed=embed, lm_head=embed
    )
    target = make_target_dir(tmp_path, embed)
    out = tmp_path / "out"
    convert_checkpoint(str(source), str(target), out)
    return out


def run_tiny_forward(draft) -> None:
    """Draft forward + logits + confidence must run end to end."""
    hidden = QUANT_CONFIG_OVERRIDES["hidden_size"]
    anchors = mx.array([1], dtype=mx.uint32)
    input_ids, embeddings = draft.block_inputs(anchors)
    ctx = mx.random.normal(
        (1, 4, len(draft.target_layer_ids) * hidden)
    ).astype(mx.bfloat16)
    hidden_states = draft(embeddings, ctx)
    logits = draft.compute_logits(hidden_states)
    confidence = draft.confidence_logits(hidden_states, prev_token_ids=input_ids)
    mx.eval(logits, confidence)
    assert logits.shape == (1, draft.block_size, QUANT_CONFIG_OVERRIDES["vocab_size"])
    assert confidence.shape == (1, draft.block_size)


def test_load_time_draft_quantization_full(tmp_path):
    out = convert_quantizable_draft(tmp_path)
    draft, _ = load_draft_model(
        str(out), quantize_bits=8, quantize_group_size=QUANT_GROUP_SIZE
    )

    assert isinstance(draft.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(draft.lm_head, nn.QuantizedLinear)
    assert isinstance(draft.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert isinstance(draft.markov_head.markov_w1, nn.QuantizedEmbedding)
    assert isinstance(draft.markov_head.markov_w2, nn.QuantizedLinear)

    record = draft.draft_quantization
    assert record["bits"] == 8
    assert record["group_size"] == QUANT_GROUP_SIZE
    assert record["quantize_embeddings"] is True
    # The in-memory config records the applied quantization.
    assert draft.args.dspark_config["draft_quantization"] == record
    run_tiny_forward(draft)


def test_load_time_draft_quantization_skip_embeddings(tmp_path):
    out = convert_quantizable_draft(tmp_path)
    draft, _ = load_draft_model(
        str(out),
        quantize_bits=8,
        quantize_group_size=QUANT_GROUP_SIZE,
        quantize_embeddings=False,
    )

    # Backbone + heads quantized, vocab-sized embed/lm_head copies kept bf16
    # (reusable against the target's audited-identical tensors).
    assert isinstance(draft.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert not isinstance(draft.embed_tokens, nn.QuantizedEmbedding)
    assert not isinstance(draft.lm_head, nn.QuantizedLinear)
    assert draft.embed_tokens.weight.dtype == mx.bfloat16
    assert draft.lm_head.weight.dtype == mx.bfloat16
    assert draft.draft_quantization["quantize_embeddings"] is False
    assert draft.args.dspark_config["draft_quantization"] == draft.draft_quantization
    run_tiny_forward(draft)


def test_unquantized_load_records_no_quantization(tmp_path):
    out = convert_quantizable_draft(tmp_path)
    draft, _ = load_draft_model(str(out))
    assert draft.draft_quantization is None
    assert "draft_quantization" not in (draft.args.dspark_config or {})


def test_hard_fail_on_rnn_markov_head(tmp_path):
    embed = shared_embed()
    # Weights are irrelevant: validation must fail before touching them.
    source = make_source_dir(
        tmp_path, config_overrides={"markov_head_type": "rnn"}
    )
    target = make_target_dir(tmp_path, embed)
    with pytest.raises(ConversionError, match="vanilla"):
        convert_checkpoint(str(source), str(target), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_hard_fail_on_missing_markov_head_type(tmp_path):
    embed = shared_embed()
    config = {k: v for k, v in TINY_CONFIG.items() if k != "markov_head_type"}
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(config))
    target = make_target_dir(tmp_path, embed)
    with pytest.raises(ConversionError, match="markov_head_type"):
        convert_checkpoint(str(source_dir), str(target), tmp_path / "out")


def test_hard_fail_on_missing_dspark_fields(tmp_path):
    embed = shared_embed()
    config = {k: v for k, v in TINY_CONFIG.items() if k != "target_layer_ids"}
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(config))
    target = make_target_dir(tmp_path, embed)
    with pytest.raises(ConversionError, match="target_layer_ids"):
        convert_checkpoint(str(source_dir), str(target), tmp_path / "out")


def test_hard_fail_on_tensor_shape_mismatch(tmp_path):
    embed = shared_embed()
    source = make_source_dir(tmp_path, embed=embed, lm_head=embed)
    # Corrupt one tensor's shape.
    weights = dict(mx.load(str(source / "model.safetensors")))
    weights["fc.weight"] = weights["fc.weight"][:, :-1]
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    target = make_target_dir(tmp_path, embed)
    with pytest.raises(ConversionError, match="fc.weight"):
        convert_checkpoint(str(source), str(target), tmp_path / "out")


# ---------------------------------------------------------------------------
# Integration tests against the real cached checkpoints
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def converted_4b(tmp_path_factory):
    out = tmp_path_factory.mktemp("dspark4b") / "dspark_qwen3_4b_block7-mlx"
    report = convert_checkpoint(SOURCE_REPO, TARGET_REPO, out)
    return out, report


@pytest.mark.integration
def test_real_4b_shapes_match_source_config(converted_4b):
    from dspark_metal.draft import resolve_model_path

    out, _ = converted_4b
    source_config = json.loads(
        (resolve_model_path(SOURCE_REPO) / "config.json").read_text()
    )
    weights = mx.load(str(out / WEIGHTS_FILENAME))
    expected = expected_tensor_shapes(source_config)
    assert set(weights) == set(expected)
    for name, shape in expected.items():
        assert tuple(weights[name].shape) == shape, name
        assert weights[name].dtype == mx.bfloat16, name


@pytest.mark.integration
def test_real_4b_audit_documents_embedding_identity(converted_4b):
    out, report = converted_4b
    on_disk = json.loads((out / AUDIT_FILENAME).read_text())
    assert on_disk == report
    for name in ("embed_tokens.weight", "lm_head.weight"):
        entry = report["tensors"][name]
        assert entry["comparable"] is True
        assert isinstance(entry["identical"], bool)
        assert entry["source_sha256"] and entry["target_sha256"]
    # Documented expectation for this release: DSpark training freezes the
    # target's embed/lm_head copies, so they audit as identical.
    assert report["all_identical"] is True
    # Default run never reuses (no flag passed).
    assert report["reuse_target_embeddings"] is False


@pytest.mark.integration
def test_real_4b_roundtrip_config_and_weights(converted_4b):
    out, _ = converted_4b
    config = json.loads((out / CONFIG_FILENAME).read_text())
    dspark = config["dspark_config"]
    # target_layer_ids come from the checkpoint, never hardcoded.
    assert dspark["target_layer_ids"] == [1, 9, 17, 25, 33]
    assert dspark["block_size"] == 7
    assert dspark["markov_rank"] == 256
    assert dspark["markov_head_type"] == "vanilla"
    assert dspark["mask_token_id"] == 151669
    assert dspark["num_target_layers"] == 36
    assert config["rope_theta"] == 1000000.0

    args = DraftArgs.from_dict(config)
    assert args.dspark_config["mask_token_id"] == 151669

    weights = mx.load(str(out / WEIGHTS_FILENAME))
    fc = weights["fc.weight"]
    assert tuple(fc.shape) == (2560, 5 * 2560)
    mx.eval(fc)  # materializes without error
    # NOTE(U3): a full forward pass of the converted draft (backbone +
    # markov + confidence heads) is exercised in tests/test_draft_parity.py
    # once the MLX draft module lands in U3; until then the round-trip check
    # is weights-load + shape/dtype + config-parse.
