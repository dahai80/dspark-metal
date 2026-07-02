"""Module-level fp32 parity: MLX DSpark draft vs the PyTorch reference.

Goldens are dumped from the DeepSpec reference (torch 2.9.1, CPU, fp32,
eager attention) by ``harness/dump_golden_tensors.py``:

    cd harness && HF_HUB_OFFLINE=1 uv run python dump_golden_tensors.py

Tests that need the multi-GB converted 4B checkpoint (or the fp32 Qwen3-4B
target) are marked ``integration``; the truncated 2-layer tests carry their
weights inside the golden .npz and run anywhere the goldens exist.

Tolerance policy (plan R2 target: max abs diff < 1e-4): both sides run fp32
on bit-identical weights (bf16 checkpoint cast to fp32 is exact), so the only
remaining differences are accumulation-order divergences between MLX (Metal)
and torch (CPU eager). Those scale with tensor magnitude, so every check uses
the scale-aware bound  max|a-b| < atol + rtol * max|golden|  with
atol = rtol = 1e-5. All normalized/logit outputs also meet the plan's 1e-4
absolute target except the synthetic-ctx final hidden (1.07e-4 abs at
magnitude 13, i.e. 8e-6 relative — recorded below); pre-norm per-layer
hiddens reach magnitude ~286 where an absolute 1e-4 would be meaningless
(observed 2.2e-3 abs = 8e-6 relative). Observed maxima are documented in each
test's docstring (mlx 0.31.2 Metal vs torch 2.9.1 CPU, macOS arm64).
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from dspark_metal.draft import DraftArgs, DSparkDraftModel, load_draft_model

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDENS_DIR = REPO_ROOT / "harness" / "goldens"
CONVERTED_4B = REPO_ROOT / "models" / "dspark_qwen3_4b_block7-mlx"
MLX_TARGET_REPO = "mlx-community/Qwen3-4B-bf16"

ATOL = 1e-5
RTOL = 1e-5


def load_golden(name: str):
    path = GOLDENS_DIR / name
    if not path.exists():
        pytest.skip(f"golden {name} missing — run harness/dump_golden_tensors.py")
    return np.load(path)


def max_abs_diff(mlx_value: mx.array, golden: np.ndarray) -> float:
    return float(np.abs(np.array(mlx_value, copy=False) - golden).max())


def assert_close(mlx_value: mx.array, golden: np.ndarray, label: str) -> None:
    diff = max_abs_diff(mlx_value, golden)
    bound = ATOL + RTOL * float(np.abs(golden).max())
    assert diff < bound, f"{label}: max abs diff {diff:.3e} >= bound {bound:.3e}"


# ---------------------------------------------------------------------------
# Truncated 2-layer model (weights shipped inside the golden npz)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def truncated():
    golden = load_golden("truncated_2layer.npz")
    config = json.loads(str(golden["config_json"]))
    model = DSparkDraftModel(DraftArgs.from_dict(config))
    weights = [
        (key[len("sd.") :], mx.array(golden[key]))
        for key in golden.files
        if key.startswith("sd.")
    ]
    model.load_weights(weights)
    mx.eval(model.parameters())
    return model, golden


def test_truncated_two_round_cache_parity(truncated):
    """ctx-KV prepend + RoPE offset slicing + post-concat k_norm + cache
    append/crop protocol, against a 2-round DynamicCache reference trace.
    """
    model, golden = truncated
    block_size = model.block_size

    cache = model.make_cache()
    hidden1 = model(
        model.embed_tokens(mx.array(golden["ids1"])),
        mx.array(golden["ctx1"]),
        cache=cache,
    )
    assert_close(hidden1, golden["hidden1"], "round-1 hidden")
    # Runtime protocol: block K/V appended during forward, cropped back to the
    # committed length (5 ctx + 3 block -> keep 5).
    assert cache[0].offset == 5 + block_size
    for layer_cache in cache:
        layer_cache.trim(block_size)
    assert cache[0].offset == 5

    hidden2 = model(
        model.embed_tokens(mx.array(golden["ids2"])),
        mx.array(golden["ctx2"]),
        cache=cache,
    )
    assert_close(hidden2, golden["hidden2"], "round-2 hidden")
    for layer_cache in cache:
        layer_cache.trim(block_size)
    assert cache[0].offset == 7


def test_truncated_cacheless_offset_matches_round1(truncated):
    """The cacheless path with an explicit offset reproduces the cached run."""
    model, golden = truncated
    hidden1 = model(
        model.embed_tokens(mx.array(golden["ids1"])),
        mx.array(golden["ctx1"]),
        cache=None,
        offset=0,
    )
    assert_close(hidden1, golden["hidden1"], "cacheless round-1 hidden")


def test_truncated_markov_bias_parity(truncated):
    model, golden = truncated
    bias = model.markov_head.bias(mx.array(golden["prev_ids"]))
    assert_close(bias, golden["markov_bias"], "tiny markov bias")


def test_truncated_confidence_and_logits_parity(truncated):
    """Confidence logits + base logits on the round-2 hidden state."""
    model, golden = truncated
    cache = model.make_cache()
    model(
        model.embed_tokens(mx.array(golden["ids1"])),
        mx.array(golden["ctx1"]),
        cache=cache,
    )
    for layer_cache in cache:
        layer_cache.trim(model.block_size)
    hidden2 = model(
        model.embed_tokens(mx.array(golden["ids2"])),
        mx.array(golden["ctx2"]),
        cache=cache,
    )
    confidence = model.confidence_logits(hidden2, mx.array(golden["prev_ids"]))
    assert_close(confidence, golden["confidence_logits"], "tiny confidence")
    base_logits2 = model.compute_logits(hidden2)
    assert_close(base_logits2, golden["base_logits2"], "tiny base logits")


# ---------------------------------------------------------------------------
# Full 4B draft checkpoint (integration)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def draft_4b():
    if not CONVERTED_4B.exists():
        pytest.skip(f"converted checkpoint missing at {CONVERTED_4B}")
    model, _ = load_draft_model(str(CONVERTED_4B))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


@pytest.mark.integration
def test_backbone_parity_synthetic_ctx(draft_4b):
    """Full 4B backbone on a synthetic seeded ctx at position offset 37.

    Observed max abs diffs: noise embedding 0.0 (exact), ctx_proj 2.1e-5
    (|max| 4.3), per-layer hidden [2.1e-4, 4.1e-4, 6.7e-4, 9.8e-4, 2.2e-3]
    at |max| 286/267/205/133/233 (pre-norm, i.e. <= 8e-6 relative), final
    hidden 1.07e-4 (|max| 13.0), base logits 9.4e-5 (|max| 14.7).
    """
    model = draft_4b
    golden = load_golden("full_synthetic.npz")

    noise_embedding = model.embed_tokens(mx.array(golden["draft_ids"]))
    # Embedding lookup after identical bf16->fp32 casts must be exact.
    assert max_abs_diff(noise_embedding, golden["noise_embedding"]) == 0.0

    ctx_proj = model.hidden_norm(model.fc(mx.array(golden["ctx"])))
    assert_close(ctx_proj, golden["ctx_proj"], "ctx_proj")

    offset = int(golden["cache_len"])
    hidden = model(
        noise_embedding,
        mx.array(golden["ctx"]),
        cache=None,
        offset=offset,
    )
    assert_close(hidden, golden["hidden"], "final hidden")

    # Per-layer taps localize any divergence to a single decoder layer.
    layer_hidden = noise_embedding
    for idx, layer in enumerate(model.layers):
        layer_hidden = layer(layer_hidden, ctx_proj, cache=None, offset=offset)
        assert_close(layer_hidden, golden[f"layer_hidden_{idx}"], f"layer {idx}")

    base_logits = model.compute_logits(hidden)
    assert_close(base_logits, golden["base_logits"], "base logits")


@pytest.mark.integration
def test_markov_bias_parity(draft_4b):
    """Vanilla Markov bias W2(W1[x_prev]) on a fixed token sequence (the
    serial sampling recurrence evaluated in parallel for known tokens).

    Observed max abs diff: 0.0 (bit-exact: rank-256 matmul agrees exactly).
    """
    model = draft_4b
    golden = load_golden("full_synthetic.npz")
    bias = model.markov_head.bias(mx.array(golden["prev_ids"]))
    assert_close(bias, golden["markov_bias"], "markov bias")


@pytest.mark.integration
def test_confidence_logits_parity(draft_4b):
    """Confidence head input is the post-final-norm backbone hidden state
    concatenated with markov_w1[x_prev]; the head emits raw logits (sigmoid
    happens at threshold time in the runtime).

    Observed max abs diff: 1.3e-5.
    """
    model = draft_4b
    golden = load_golden("full_synthetic.npz")
    hidden = model(
        model.embed_tokens(mx.array(golden["draft_ids"])),
        mx.array(golden["ctx"]),
        cache=None,
        offset=int(golden["cache_len"]),
    )
    confidence = model.confidence_logits(hidden, mx.array(golden["prev_ids"]))
    assert confidence.dtype == mx.float32
    assert_close(confidence, golden["confidence_logits"], "confidence logits")


@pytest.mark.integration
def test_mask_embedding_path(draft_4b):
    """block_inputs builds [anchor, mask x (block-1)] and its embedding
    matches the reference noise embedding exactly (pure table lookups)."""
    model = draft_4b
    golden = load_golden("full_synthetic.npz")
    anchor = mx.array([int(golden["anchor_token"])])
    input_ids, embeds = model.block_inputs(anchor)
    assert input_ids.shape == (1, model.block_size)
    assert np.array_equal(np.array(input_ids), golden["draft_ids"])
    assert max_abs_diff(embeds, golden["noise_embedding"]) == 0.0


@pytest.mark.integration
def test_real_target_ctx_parity(draft_4b):
    """End-to-end tap convention: ctx from a real fp32 Qwen3-4B forward.

    Part 1 recomputes the target taps with the MLX adapter (fp32) and compares
    against the torch ctx — an off-by-one tap convention would blow up by
    orders of magnitude (tap magnitudes reach 4.7e3; the scale-aware bound is
    ~4.8e-2 abs = 1e-5 relative). Observed max abs diff: 1.8e-2 (3.7e-6
    relative).

    Part 2 feeds the *golden* ctx through the MLX draft. Observed max abs
    diffs: hidden 7.2e-5 (|max| 42.7), base logits 6.0e-5, greedy
    Markov-sampled tokens exact ([13, 576, 6722, 315, 6722, 315, 8330]),
    corrected logits 6.0e-5, confidence logits 4.9e-6.
    """
    from dspark_metal.adapters import load_target_model

    model = draft_4b
    golden = load_golden("real_target_ctx.npz")
    layer_ids = [int(i) for i in golden["target_layer_ids"]]
    assert layer_ids == model.target_layer_ids

    # Part 1: tap convention via the MLX target adapter, fp32.
    loaded = load_target_model(MLX_TARGET_REPO)
    loaded.model.set_dtype(mx.float32)
    mx.eval(loaded.model.parameters())
    cache = loaded.make_cache()
    inputs = mx.array(golden["input_ids"])
    _, target_hidden = loaded.forward_verifier_states(inputs, cache, layer_ids)
    mx.eval(target_hidden)
    assert_close(target_hidden, golden["ctx"], "target ctx taps")
    del loaded, cache, target_hidden
    mx.clear_cache()

    # Part 2: draft forward on the golden ctx (first proposal round: offset 0).
    hidden = model(
        model.embed_tokens(mx.array(golden["draft_ids"])),
        mx.array(golden["ctx"]),
        cache=None,
        offset=0,
    )
    assert_close(hidden, golden["hidden"], "draft hidden (real ctx)")
    base_logits = model.compute_logits(hidden)
    assert_close(base_logits, golden["base_logits"], "base logits (real ctx)")

    # Greedy serial Markov sampling (temperature 0): token-exact vs reference.
    prev = mx.array([int(golden["anchor_token"])])
    sampled: list[int] = []
    corrected = []
    for step in range(model.block_size):
        step_logits = base_logits[:, step, :] + model.markov_head.step_bias(prev)
        corrected.append(step_logits[:, None, :])
        token = mx.argmax(step_logits, axis=-1)
        sampled.append(int(token[0]))
        prev = token
    assert sampled == [int(t) for t in golden["sampled_tokens"][0]]
    corrected_logits = mx.concatenate(corrected, axis=1)
    assert_close(corrected_logits, golden["corrected_logits"], "corrected logits")

    confidence = model.confidence_logits(hidden, mx.array(golden["prev_ids"]))
    assert_close(confidence, golden["confidence_logits"], "confidence (real ctx)")


# ---------------------------------------------------------------------------
# Adapter tap plumbing (pure MLX, no goldens)
# ---------------------------------------------------------------------------


def test_adapter_embedding_tap_support():
    """Qwen3TargetAdapter._forward_states honors -1 = embeddings output and
    preserves the strictly-increasing concat order of extract_context_feature.
    """
    from mlx_lm.models import qwen3

    from dspark_metal.adapters import Qwen3TargetAdapter

    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=128,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    model = qwen3.Model(args)
    mx.eval(model.parameters())
    adapter = Qwen3TargetAdapter()
    inputs = mx.array([[1, 2, 3]])

    _, taps = adapter._forward_states(
        model, inputs, adapter.make_cache(model), [-1, 0]
    )
    assert taps.shape == (1, 3, 2 * args.hidden_size)

    embeddings = model.model.embed_tokens(inputs)
    assert max_abs_diff(taps[..., : args.hidden_size], np.array(embeddings)) == 0.0

    _, layer0_only = adapter._forward_states(
        model, inputs, adapter.make_cache(model), [0]
    )
    assert (
        max_abs_diff(taps[..., args.hidden_size :], np.array(layer0_only)) == 0.0
    )
