#!/usr/bin/env python
"""Dump golden tensors from the PyTorch DSpark reference (CPU, fp32).

Runs the DeepSpec reference modeling code (refs/deepspec, sys.path insert —
DeepSpec ships no pyproject) on CPU in float32 and saves .npz goldens under
harness/goldens/ for tests/test_draft_parity.py (main venv, MLX side).

Usage (inside the harness venv):

    cd harness && HF_HUB_OFFLINE=1 uv run python dump_golden_tensors.py
    # skip the ~16GB fp32 Qwen3-4B target pass:
    cd harness && HF_HUB_OFFLINE=1 uv run python dump_golden_tensors.py --skip-real-target

Goldens produced:
- truncated_2layer.npz: randomly initialized 2-layer tiny config, weights
  included; exercises ctx-KV prepend, RoPE offset slicing, post-concat k_norm,
  and the DynamicCache append/crop round protocol cheaply.
- full_synthetic.npz: real 4B draft checkpoint, synthetic seeded ctx tensor,
  fixed [anchor, mask x 6] block at position offset 37; backbone hidden
  (final + per layer), base logits U, Markov bias, confidence logits.
- real_target_ctx.npz: ctx extracted from a real fp32 Qwen3-4B forward on a
  short fixed prompt (validates the layer-tap convention end to end), plus
  the draft forward / greedy Markov sampling / confidence on that ctx.

No CUDA-only shims were needed: the reference modeling imports are CPU-clean
on torch 2.9.1 / transformers 5.10.2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "refs" / "deepspec"))

from deepspec.modeling.dspark.common import extract_context_feature  # noqa: E402
from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel  # noqa: E402

GOLDENS_DIR = Path(__file__).resolve().parent / "goldens"
DSPARK_REPO = "deepseek-ai/dspark_qwen3_4b_block7"
TARGET_REPO = "Qwen/Qwen3-4B"

SEED = 0
CTX_SEED = 1234
PREV_SEED = 4321
TINY_SEED = 7

PROMPT = (
    "The capital of France is Paris. The capital of Japan is Tokyo. "
    "The capital of Australia is"
)


def to_np(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(torch.float32).cpu().numpy()


def backbone_with_taps(
    model: Qwen3DSparkModel,
    *,
    noise_embedding: torch.Tensor,
    target_hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Replicate _forward_backbone (cacheless) while capturing per-layer taps."""
    ctx_proj = model.hidden_norm(model.fc(target_hidden_states))
    position_embeddings = model.rotary_emb(noise_embedding, position_ids)
    hidden = noise_embedding
    per_layer = []
    for layer in model.layers:
        hidden = layer(
            hidden_states=hidden,
            target_hidden_states=ctx_proj,
            attention_mask=None,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        per_layer.append(hidden)
    final = model.norm(hidden)

    # Sanity: the tap-capturing loop must agree with the reference entry point.
    reference = model._forward_backbone(
        position_ids=position_ids,
        attention_mask=None,
        noise_embedding=noise_embedding,
        target_hidden_states=target_hidden_states,
        past_key_values=None,
        use_cache=False,
    )
    max_diff = (final - reference).abs().max().item()
    assert max_diff == 0.0, f"tap loop drifted from _forward_backbone: {max_diff}"
    return final, ctx_proj, per_layer


@torch.no_grad()
def dump_full_synthetic(model: Qwen3DSparkModel) -> dict:
    cfg = model.config
    block_size = int(model.block_size)
    hidden_size = int(cfg.hidden_size)
    num_taps = len(model.target_layer_ids)

    anchor_token = 12345
    ctx_len = 11
    cache_len = 37  # committed prefix already in the (empty here) draft cache
    start = cache_len + ctx_len  # anchor position of the block

    gen = torch.Generator().manual_seed(CTX_SEED)
    ctx = torch.randn(
        1, ctx_len, num_taps * hidden_size, generator=gen, dtype=torch.float32
    )
    draft_ids = torch.tensor(
        [[anchor_token] + [int(model.mask_token_id)] * (block_size - 1)],
        dtype=torch.long,
    )
    position_ids = torch.arange(cache_len, start + block_size).unsqueeze(0)
    noise_embedding = model.embed_tokens(draft_ids)

    hidden, ctx_proj, per_layer = backbone_with_taps(
        model,
        noise_embedding=noise_embedding,
        target_hidden_states=ctx,
        position_ids=position_ids,
    )
    base_logits = model.compute_logits(hidden)

    gen_prev = torch.Generator().manual_seed(PREV_SEED)
    prev_ids = torch.cat(
        [
            torch.tensor([[anchor_token]], dtype=torch.long),
            torch.randint(
                0, int(cfg.vocab_size), (1, block_size - 1), generator=gen_prev
            ),
        ],
        dim=1,
    )
    markov_bias = model.markov_head.compute_step_bias(prev_ids, None)
    confidence_logits = model.predict_confidence_step(hidden, prev_token_ids=prev_ids)

    payload = {
        "anchor_token": np.array(anchor_token),
        "mask_token_id": np.array(int(model.mask_token_id)),
        "cache_len": np.array(cache_len),
        "start": np.array(start),
        "ctx_len": np.array(ctx_len),
        "block_size": np.array(block_size),
        "draft_ids": draft_ids.numpy(),
        "position_ids": position_ids.numpy(),
        "ctx": to_np(ctx),
        "noise_embedding": to_np(noise_embedding),
        "ctx_proj": to_np(ctx_proj),
        "hidden": to_np(hidden),
        "base_logits": to_np(base_logits),
        "prev_ids": prev_ids.numpy(),
        "markov_bias": to_np(markov_bias),
        "confidence_logits": to_np(confidence_logits),
    }
    for idx, layer_hidden in enumerate(per_layer):
        payload[f"layer_hidden_{idx}"] = to_np(layer_hidden)
    return payload


@torch.no_grad()
def dump_truncated_2layer() -> dict:
    from transformers import DynamicCache
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        attention_bias=False,
        attention_dropout=0.0,
    )
    cfg.layer_types = ["full_attention", "full_attention"]
    cfg.block_size = 3
    cfg.mask_token_id = 500
    cfg.target_layer_ids = [-1, 0]  # exercises the -1 (embeddings) tap length
    cfg.num_anchors = 2
    cfg.num_target_layers = 4
    cfg.enable_confidence_head = True
    cfg.confidence_head_with_markov = True
    cfg.markov_rank = 8
    cfg.markov_head_type = "vanilla"
    cfg._attn_implementation = "eager"

    torch.manual_seed(TINY_SEED)
    model = Qwen3DSparkModel(cfg).float().eval()

    num_taps = len(cfg.target_layer_ids)
    gen = torch.Generator().manual_seed(CTX_SEED)

    # Round 1: empty cache, prefill-like — ctx covers positions 0..4,
    # block anchored at start=5.
    ctx1 = torch.randn(1, 5, num_taps * cfg.hidden_size, generator=gen)
    ids1 = torch.tensor([[7, 500, 500]], dtype=torch.long)
    pos1 = torch.arange(0, 5 + 3).unsqueeze(0)
    cache = DynamicCache()
    hidden1 = model._forward_backbone(
        position_ids=pos1,
        attention_mask=None,
        noise_embedding=model.embed_tokens(ids1),
        target_hidden_states=ctx1,
        past_key_values=cache,
        use_cache=True,
    )
    cache.crop(5)  # runtime crops the block K/V back to the committed prefix

    # Round 2: 2 tokens committed (accepted+1), new ctx covers positions 5..6,
    # block anchored at start=7. Cache retains the rotated ctx K/V of round 1.
    ctx2 = torch.randn(1, 2, num_taps * cfg.hidden_size, generator=gen)
    ids2 = torch.tensor([[9, 500, 500]], dtype=torch.long)
    pos2 = torch.arange(5, 7 + 3).unsqueeze(0)
    hidden2 = model._forward_backbone(
        position_ids=pos2,
        attention_mask=None,
        noise_embedding=model.embed_tokens(ids2),
        target_hidden_states=ctx2,
        past_key_values=cache,
        use_cache=True,
    )
    cache.crop(7)
    assert cache.get_seq_length() == 7

    prev_ids = torch.tensor([[7, 13, 42]], dtype=torch.long)
    markov_bias = model.markov_head.compute_step_bias(prev_ids, None)
    confidence_logits = model.predict_confidence_step(
        hidden2, prev_token_ids=prev_ids
    )
    base_logits2 = model.compute_logits(hidden2)

    config_payload = {
        "model_type": "qwen3",
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "rms_norm_eps": cfg.rms_norm_eps,
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "block_size": cfg.block_size,
        "dspark_config": {
            "target_layer_ids": cfg.target_layer_ids,
            "mask_token_id": cfg.mask_token_id,
            "markov_rank": cfg.markov_rank,
            "markov_head_type": "vanilla",
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "num_anchors": cfg.num_anchors,
            "num_target_layers": cfg.num_target_layers,
        },
    }

    payload = {
        "config_json": np.array(json.dumps(config_payload)),
        "ctx1": to_np(ctx1),
        "ids1": ids1.numpy(),
        "hidden1": to_np(hidden1),
        "ctx2": to_np(ctx2),
        "ids2": ids2.numpy(),
        "hidden2": to_np(hidden2),
        "prev_ids": prev_ids.numpy(),
        "markov_bias": to_np(markov_bias),
        "confidence_logits": to_np(confidence_logits),
        "base_logits2": to_np(base_logits2),
    }
    for name, tensor in model.state_dict().items():
        payload[f"sd.{name}"] = to_np(tensor)
    return payload


@torch.no_grad()
def dump_real_target_ctx(model: Qwen3DSparkModel) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TARGET_REPO)
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    assert input_ids.shape[1] <= 64, "keep golden prompt short"

    target = (
        AutoModelForCausalLM.from_pretrained(
            TARGET_REPO,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .cpu()
        .eval()
    )
    out = target(input_ids, output_hidden_states=True)
    ctx = extract_context_feature(out.hidden_states, model.target_layer_ids)
    anchor_token = int(out.logits[0, -1].argmax())
    del target, out

    block_size = int(model.block_size)
    seq_len = int(input_ids.shape[1])
    draft_ids = torch.tensor(
        [[anchor_token] + [int(model.mask_token_id)] * (block_size - 1)],
        dtype=torch.long,
    )
    # First proposal round: draft cache empty, ctx covers positions 0..L-1,
    # block anchored at start=L (positions L .. L+block-1).
    position_ids = torch.arange(0, seq_len + block_size).unsqueeze(0)
    hidden = model._forward_backbone(
        position_ids=position_ids,
        attention_mask=None,
        noise_embedding=model.embed_tokens(draft_ids),
        target_hidden_states=ctx,
        past_key_values=None,
        use_cache=False,
    )
    base_logits = model.compute_logits(hidden)
    sampled_tokens, corrected_logits = model.sample_draft_tokens(
        base_logits,
        first_prev_token_ids=torch.tensor([anchor_token], dtype=torch.long),
        temperature=0.0,  # greedy: serial Markov loop, fully deterministic
        hidden_states=hidden,
    )
    prev_ids = torch.cat(
        [torch.tensor([[anchor_token]], dtype=torch.long), sampled_tokens[:, :-1]],
        dim=1,
    )
    confidence_logits = model.predict_confidence_step(hidden, prev_token_ids=prev_ids)

    return {
        "prompt": np.array(PROMPT),
        "input_ids": input_ids.numpy(),
        "target_layer_ids": np.array(model.target_layer_ids),
        "anchor_token": np.array(anchor_token),
        "mask_token_id": np.array(int(model.mask_token_id)),
        "block_size": np.array(block_size),
        "draft_ids": draft_ids.numpy(),
        "ctx": to_np(ctx),
        "hidden": to_np(hidden),
        "base_logits": to_np(base_logits),
        "sampled_tokens": sampled_tokens.numpy(),
        "corrected_logits": to_np(corrected_logits),
        "prev_ids": prev_ids.numpy(),
        "confidence_logits": to_np(confidence_logits),
    }


def save_npz(name: str, payload: dict) -> dict:
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLDENS_DIR / name
    np.savez_compressed(path, **payload)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    entry = {
        "sha256": sha,
        "bytes": path.stat().st_size,
        "keys": {
            key: list(np.asarray(value).shape) for key, value in payload.items()
        },
    }
    print(f"wrote {path} ({entry['bytes'] / 1e6:.1f} MB)")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-real-target",
        action="store_true",
        help="skip the fp32 Qwen3-4B target pass (real_target_ctx.npz)",
    )
    args = parser.parse_args()

    torch.manual_seed(SEED)

    manifest: dict = {
        "dspark_repo": DSPARK_REPO,
        "target_repo": TARGET_REPO,
        "seeds": {
            "global": SEED,
            "ctx": CTX_SEED,
            "prev_ids": PREV_SEED,
            "tiny_init": TINY_SEED,
        },
        "torch": torch.__version__,
        "dtype": "float32",
        "device": "cpu",
        "attn_implementation": "eager",
        "files": {},
    }

    manifest["files"]["truncated_2layer.npz"] = save_npz(
        "truncated_2layer.npz", dump_truncated_2layer()
    )

    print(f"loading {DSPARK_REPO} (fp32, cpu, eager) ...")
    model = (
        Qwen3DSparkModel.from_pretrained(
            DSPARK_REPO,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .cpu()
        .eval()
    )
    manifest["files"]["full_synthetic.npz"] = save_npz(
        "full_synthetic.npz", dump_full_synthetic(model)
    )

    if not args.skip_real_target:
        print(f"loading {TARGET_REPO} (fp32, cpu, eager; ~16GB) ...")
        manifest["files"]["real_target_ctx.npz"] = save_npz(
            "real_target_ctx.npz", dump_real_target_ctx(model)
        )

    import transformers

    manifest["transformers"] = transformers.__version__
    manifest_path = GOLDENS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
