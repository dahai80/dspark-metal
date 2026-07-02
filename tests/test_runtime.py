"""U4 decode-loop tests: rejection sampling, confidence pruning, rollback.

Unit tests run on tiny synthetic stand-ins (a fake target adapter driven by a
token->logits table and a fake draft with controllable Markov/confidence
outputs, both using real mlx_lm KVCache objects so cache-offset checks are
real). No model loads. The real-4B end-to-end checks are ``integration``.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from dspark_metal.runtime import (
    confident_prefix_length,
    dspark_generate,
    dspark_generate_stream,
)
from dspark_metal.sampling import (
    KeySequence,
    logits_to_probs,
    sample_residual,
    speculative_accept,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTED_4B = REPO_ROOT / "models" / "dspark_qwen3_4b_block7-mlx"

VOCAB = 8


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def chain_table(vocab: int = VOCAB, overrides: dict[int, int] | None = None):
    """Logits table: row t strongly favors (t+1) % vocab (or the override)."""
    rows = []
    for token in range(vocab):
        row = [0.0] * vocab
        favored = (token + 1) % vocab
        if overrides and token in overrides:
            favored = overrides[token]
        row[favored] = 5.0
        rows.append(row)
    return rows


class FakeTarget:
    """Table-driven target: logits at each position depend only on the input
    token there (a Markov chain), norm_hidden is the one-hot of the inputs so
    ``lm_head_logits`` is a table lookup. Uses real KVCache offsets."""

    def __init__(self, table, num_layers: int = 2, num_taps: int = 2):
        self.table = mx.array(table, dtype=mx.float32)
        self.vocab = self.table.shape[0]
        self.num_layers = num_layers
        self.num_taps = num_taps
        self.cache: list[KVCache] | None = None
        self.forward_lengths: list[int] = []
        self.rewind_log: list[tuple[int, list[int]]] = []

    def make_cache(self):
        self.cache = [KVCache() for _ in range(self.num_layers)]
        return self.cache

    def _advance(self, cache, length: int) -> None:
        for layer_cache in cache:
            keys = mx.zeros((1, 1, length, 1))
            layer_cache.update_and_fetch(keys, keys)

    def forward_verifier_states(self, inputs, cache, layer_ids):
        length = int(inputs.shape[1])
        self.forward_lengths.append(length)
        self._advance(cache, length)
        one_hot = mx.take(mx.eye(self.vocab, dtype=mx.float32), inputs, axis=0)
        taps = mx.concatenate([one_hot] * self.num_taps, axis=-1)
        return one_hot, taps

    def lm_head_logits(self, hidden_states):
        return hidden_states @ self.table

    def forward_with_hidden_states(self, inputs, cache, layer_ids):
        hidden, taps = self.forward_verifier_states(inputs, cache, layer_ids)
        return self.lm_head_logits(hidden), taps

    def rewind_kv_caches(self, cache, num_tokens: int) -> None:
        self.rewind_log.append(
            (num_tokens, [layer_cache.offset for layer_cache in cache])
        )
        for layer_cache in cache:
            layer_cache.trim(num_tokens)

    def cache_summary(self, cache) -> str:
        return " ".join(str(layer_cache.offset) for layer_cache in cache)

    def offsets(self) -> list[int]:
        assert self.cache is not None
        return [layer_cache.offset for layer_cache in self.cache]


class FakeMarkov:
    """step_bias(prev) = table[prev]; combined with zero base logits the
    draft's step distribution is exactly softmax(table[prev])."""

    def __init__(self, table):
        self.table = mx.array(table, dtype=mx.float32)

    def step_bias(self, prev_token_ids):
        return mx.take(self.table, prev_token_ids, axis=0)


class FakeDraft:
    def __init__(
        self,
        block_size: int = 4,
        markov_table=None,
        confidence_logits: list[float] | None = None,
        vocab: int = VOCAB,
        num_layers: int = 2,
    ):
        self.block_size = block_size
        self.vocab = vocab
        self.mask_token_id = vocab - 1
        self.target_layer_ids = [0, 1]
        self.markov_head = (
            FakeMarkov(markov_table) if markov_table is not None else None
        )
        self._confidence = confidence_logits
        self.num_layers = num_layers
        self.cache: list[KVCache] | None = None

    def make_cache(self):
        self.cache = [KVCache() for _ in range(self.num_layers)]
        return self.cache

    def block_inputs(self, anchor_tokens):
        if anchor_tokens.ndim == 1:
            anchor_tokens = anchor_tokens[:, None]
        masks = mx.full(
            (1, self.block_size - 1), self.mask_token_id, dtype=anchor_tokens.dtype
        )
        input_ids = mx.concatenate([anchor_tokens, masks], axis=1)
        return input_ids, mx.zeros((1, self.block_size, 4))

    def __call__(self, noise_embedding, target_hidden, cache=None, offset=0):
        ctx_len = int(target_hidden.shape[1])
        if cache is not None:
            for layer_cache in cache:
                keys = mx.zeros((1, 1, ctx_len + self.block_size, 1))
                layer_cache.update_and_fetch(keys, keys)
        return mx.zeros((1, self.block_size, 4))

    def compute_logits(self, hidden_states):
        return mx.zeros((1, self.block_size, self.vocab), dtype=mx.float32)

    def confidence_logits(self, hidden_states, prev_token_ids):
        if self._confidence is None:
            return None
        return mx.array([self._confidence], dtype=mx.float32)

    def offsets(self) -> list[int]:
        assert self.cache is not None
        return [layer_cache.offset for layer_cache in self.cache]


def run_stream(target, draft, prompt, **kwargs):
    kwargs.setdefault("max_new_tokens", 12)
    kwargs.setdefault("temperature", 0.0)
    kwargs.setdefault("stop_token_ids", set())
    events = list(
        dspark_generate_stream(
            target=target,
            draft=draft,
            prompt_tokens=mx.array(prompt, dtype=mx.uint32),
            layer_ids=[0, 1],
            **kwargs,
        )
    )
    final = events[-1]
    assert final.finished and final.metrics is not None
    return events, final


# ---------------------------------------------------------------------------
# sampling.py units
# ---------------------------------------------------------------------------


def test_key_sequence_is_deterministic():
    first = [key.tolist() for key in KeySequence(7).split(4)]
    second = [key.tolist() for key in KeySequence(7).split(4)]
    other = [key.tolist() for key in KeySequence(8).split(4)]
    assert first == second
    assert first != other
    assert KeySequence(None).next() is None


def test_logits_to_probs_greedy_is_one_hot():
    logits = mx.array([[0.1, 3.0, -1.0], [2.0, 1.0, 0.0]])
    probs = logits_to_probs(logits, 0.0)
    assert probs.dtype == mx.float32
    assert probs.tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    soft = logits_to_probs(logits, 1.0)
    assert mx.allclose(soft.sum(axis=-1), mx.array([1.0, 1.0])).item()


def test_confident_prefix_length_reference_semantics():
    conf = mx.array([[4.0, 4.0, -4.0, 4.0]])
    # threshold 0.0 -> full block regardless of confidences.
    assert confident_prefix_length(conf, 4, 0.0) == 4
    # first sub-threshold position wins even with confident positions after.
    assert confident_prefix_length(conf, 4, 0.5) == 2
    # no sub-threshold positions -> full block.
    assert confident_prefix_length(mx.array([[4.0] * 4]), 4, 0.5) == 4
    # first position below threshold -> empty proposal.
    assert confident_prefix_length(mx.array([[-4.0, 4.0, 4.0, 4.0]]), 4, 0.5) == 0
    # no confidence head -> full block.
    assert confident_prefix_length(None, 4, 0.9) == 4


def test_speculative_accept_all_accept_when_probs_equal():
    rows = logits_to_probs(mx.random.normal((1, 4, 5), key=mx.random.key(3)), 1.0)
    p_target = rows
    p_draft = rows[:, :3, :]
    tokens = [0, 2, 4]
    for seed in range(5):
        accepted, bonus = speculative_accept(
            tokens, p_draft, p_target, 1.0, key=mx.random.key(seed)
        )
        assert accepted == 3
        assert 0 <= bonus < 5


def test_speculative_accept_greedy_exact_match():
    # Target argmax after [anchor, x1, x2, x3] is [1, 2, 7, 4]; draft proposed
    # [1, 2, 3] -> mismatch at position 2, bonus is the target argmax there.
    target_logits = mx.array([[[0, 9, 0, 0, 0, 0, 0, 0],
                               [0, 0, 9, 0, 0, 0, 0, 0],
                               [0, 0, 0, 0, 0, 0, 0, 9],
                               [0, 0, 0, 0, 9, 0, 0, 0]]], dtype=mx.float32)
    p_target = logits_to_probs(target_logits, 0.0)
    draft_logits = mx.array([[[0, 9, 0, 0, 0, 0, 0, 0],
                              [0, 0, 9, 0, 0, 0, 0, 0],
                              [0, 0, 0, 9, 0, 0, 0, 0]]], dtype=mx.float32)
    p_draft = logits_to_probs(draft_logits, 0.0)
    accepted, bonus = speculative_accept([1, 2, 3], p_draft, p_target, 0.0)
    assert (accepted, bonus) == (2, 7)
    # All match -> bonus sampled from the last row (argmax at temp 0).
    accepted, bonus = speculative_accept([1, 2, 7], p_draft, p_target, 0.0)
    assert (accepted, bonus) == (3, 4)


def test_speculative_accept_clamps_zero_draft_prob():
    # Reference clamps draft probs at 1e-8, so p_d(x)=0 -> ratio huge -> accept.
    p_target = mx.array([[[0.3, 0.7], [0.5, 0.5]]])
    p_draft = mx.array([[[1.0, 0.0]]])
    for seed in range(5):
        accepted, _ = speculative_accept(
            [1], p_draft, p_target, 1.0, key=mx.random.key(seed)
        )
        assert accepted == 1


def test_speculative_accept_empty_proposal():
    # draft_token_count=0 degenerate path: bonus sampled from p_t at the only
    # (last) position; accepted length 0.
    p_target = mx.array([[[0.0, 0.0, 1.0, 0.0, 0.0]]])
    accepted, bonus = speculative_accept([], None, p_target, 1.0, key=mx.random.key(0))
    assert (accepted, bonus) == (0, 2)


def test_speculative_accept_statistical_single_position():
    # accept prob = min(1, p_t(x)/p_d(x)) = 0.2/0.5 = 0.4.
    p_target = mx.array([[[0.2, 0.2, 0.2, 0.2, 0.2]] * 2])
    p_draft = mx.array([[[0.5, 0.125, 0.125, 0.125, 0.125]]])
    keys = KeySequence(123)
    trials = 2000
    accepted_count = sum(
        speculative_accept([0], p_draft, p_target, 1.0, key=keys.next())[0]
        for _ in range(trials)
    )
    rate = accepted_count / trials
    assert abs(rate - 0.4) < 0.05, f"empirical accept rate {rate} != 0.4"


def test_speculative_accept_statistical_multi_position():
    # Hand-computed per-position accept probs [1.0, 0.5, 0.0]:
    #   pos0: p_t=0.5 / p_d=0.25 -> clamp 1.0; pos1: 0.2/0.4 = 0.5;
    #   pos2: p_t=0.0 -> always rejected. So n is 1 w.p. 0.5 and 2 w.p. 0.5.
    p_target = mx.array(
        [[[0.5, 0.125, 0.125, 0.125, 0.125],
          [0.2, 0.2, 0.2, 0.2, 0.2],
          [0.5, 0.5, 0.0, 0.0, 0.0],
          [0.2, 0.2, 0.2, 0.2, 0.2]]]
    )
    p_draft = mx.array(
        [[[0.25, 0.1875, 0.1875, 0.1875, 0.1875],
          [0.15, 0.4, 0.15, 0.15, 0.15],
          [0.25, 0.25, 0.5, 0.0, 0.0]]]
    )
    keys = KeySequence(7)
    trials = 1500
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for _ in range(trials):
        accepted, bonus = speculative_accept(
            [0, 1, 2], p_draft, p_target, 1.0, key=keys.next()
        )
        counts[accepted] += 1
        # Rejection at pos2 has residual clamp(p_t - p_d, 0) zero at token 2.
        if accepted == 2:
            assert bonus != 2
    assert counts[0] == 0 and counts[3] == 0
    rate = counts[2] / trials
    assert abs(rate - 0.5) < 0.06, f"P(n=2) empirical {rate} != 0.5"


def test_sample_residual_distribution_matches_analytic():
    # residual = clamp(p_t - p_d, 0) = [0.4, 0, 0, 0.1, 0] -> normalized
    # [0.8, 0, 0, 0.2, 0].
    draws = 20000
    p_target = mx.broadcast_to(
        mx.array([0.5, 0.3, 0.1, 0.1, 0.0]), (draws, 5)
    )
    p_draft = mx.broadcast_to(
        mx.array([0.1, 0.5, 0.1, 0.0, 0.3]), (draws, 5)
    )
    tokens = sample_residual(p_target, p_draft, key=mx.random.key(11))
    counts = [0] * 5
    for token in tokens.tolist():
        counts[token] += 1
    freqs = [count / draws for count in counts]
    expected = [0.8, 0.0, 0.0, 0.2, 0.0]
    for freq, exp in zip(freqs, expected):
        assert abs(freq - exp) < 0.02, f"{freqs} != {expected}"
    assert counts[1] == counts[2] == counts[4] == 0


def test_sample_residual_fallback_to_target_when_mass_zero():
    # p_t == p_d -> residual mass 0 -> fall back to sampling from p_t.
    draws = 20000
    row = mx.array([0.6, 0.25, 0.1, 0.05, 0.0])
    probs = mx.broadcast_to(row, (draws, 5))
    tokens = sample_residual(probs, probs, key=mx.random.key(5))
    counts = [0] * 5
    for token in tokens.tolist():
        counts[token] += 1
    for idx, expected in enumerate(row.tolist()):
        assert abs(counts[idx] / draws - expected) < 0.02
    assert counts[4] == 0


# ---------------------------------------------------------------------------
# Decode loop on fakes
# ---------------------------------------------------------------------------


def test_copy_draft_greedy_equals_vanilla_decode():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=table)
    events, final = run_stream(target, draft, [0], max_new_tokens=10)
    generated = final.output_tokens[1:]
    # Vanilla greedy chain from prompt token 0: 1, 2, 3, ...
    assert generated == [(i + 1) % VOCAB for i in range(10)]
    metrics = final.metrics
    assert metrics["num_output_tokens"] == 10
    # All drafts accepted: every round commits block_size + 1 = 5 tokens.
    assert metrics["accepted_draft_lengths"] == [4, 4]
    assert metrics["acceptance_lengths"] == [5, 5]
    assert metrics["avg_acceptance_length"] == 5.0


def test_copy_draft_temp1_accepts_everything_fixed_seed():
    # Draft step distribution is bit-identical to the target's -> acceptance
    # ratio exactly 1 at every position -> all drafts accepted at temp 1.
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=table)
    _, final = run_stream(
        target, draft, [0], max_new_tokens=9, temperature=1.0, seed=3
    )
    metrics = final.metrics
    assert metrics["num_output_tokens"] == 9
    assert all(count == 4 for count in metrics["accepted_draft_lengths"])
    assert all(count == 5 for count in metrics["acceptance_lengths"])


def test_rejection_trims_target_cache_exactly():
    # Adversarial draft diverges from the target whenever prev == 3.
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=chain_table(overrides={3: 0}))
    trace: list[dict] = []
    offsets_per_round: list[tuple[list[int], list[int]]] = []

    def hook(record):
        trace.append(record)
        offsets_per_round.append((target.offsets(), draft.offsets()))

    _, final = run_stream(
        target, draft, [0], max_new_tokens=8, trace_hook=hook
    )
    generated = final.output_tokens[1:]
    assert generated == [1, 2, 3, 4, 5, 6, 7, 0]

    # Round 1: anchor 1, drafted [2, 3, 0, 1]; target wants [2, 3, 4, ...]
    # -> rejection at position 2, bonus 4.
    assert trace[0]["draft_tokens"] == [2, 3, 0, 1]
    assert trace[0]["accepted_draft_tokens"] == 2
    assert trace[0]["bonus_token"] == 4
    assert trace[0]["committed_tokens"] == [2, 3, 4]
    # Greedy trace probs are the one-hot gathers: drafted [2, 3, 0, 1] vs
    # target argmaxes [2, 3, 4, 1] -> only position 2 diverges.
    assert trace[0]["target_probs_at_tokens"] == [1.0, 1.0, 0.0, 1.0]
    assert trace[0]["draft_probs_at_tokens"] == [1.0, 1.0, 1.0, 1.0]
    # Exactly one rewind: trim = proposal_len - accepted = 4 - 2 = 2, taken
    # when every layer sat at prefill(1) + verify(5) = 6.
    assert target.rewind_log == [(2, [6, 6])]
    # After round 1 the target cache holds exactly the committed tokens
    # (prompt 1 + committed 3 = 4) on every layer; the draft cache holds the
    # ctx K/V it consumed this round (the prompt, length 1).
    assert offsets_per_round[0] == ([4, 4], [1, 1])

    # Round 2: anchor 4, drafts [5, 6, 7, 0] all accepted -> no rewind; the
    # draft cache caught up to round-1's committed length via ctx K/V.
    assert trace[1]["accepted_draft_tokens"] == 4
    assert offsets_per_round[1] == ([9, 9], [4, 4])


def test_empty_proposal_degenerates_to_vanilla_step():
    # First drafted position below threshold -> empty proposal (reference
    # draft_token_count=0): one 1-token target forward, one committed token.
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(
        block_size=4,
        markov_table=table,
        confidence_logits=[-100.0, 100.0, 100.0, 100.0],
    )
    trace: list[dict] = []
    _, final = run_stream(
        target,
        draft,
        [0],
        max_new_tokens=5,
        confidence_threshold=0.5,
        trace_hook=trace.append,
    )
    metrics = final.metrics
    assert final.output_tokens[1:] == [1, 2, 3, 4, 5]
    assert metrics["proposal_lengths"] == [0] * 5
    assert metrics["acceptance_lengths"] == [1] * 5
    # One target forward per round, all of length 1 (after the prefill).
    assert target.forward_lengths == [1] + [1] * 5
    # No rollback ever needed and the cache tracks the committed length.
    assert target.rewind_log == []
    assert target.offsets() == [6, 6]
    # Draft-probs shape contract for the empty proposal: no drafted positions.
    for record in trace:
        assert record["proposal_len"] == 0
        assert record["draft_probs_at_tokens"] == []
        assert record["target_probs_at_tokens"] == []
        assert record["bonus_token"] is not None


def test_empty_proposal_temp1_runs():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(
        block_size=4, markov_table=table, confidence_logits=[-100.0] * 4
    )
    _, final = run_stream(
        target,
        draft,
        [0],
        max_new_tokens=4,
        temperature=1.0,
        confidence_threshold=0.5,
        seed=0,
    )
    assert final.metrics["num_output_tokens"] == 4
    assert final.metrics["acceptance_lengths"] == [1] * 4


def test_threshold_prunes_at_first_subthreshold_position():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(
        block_size=4,
        markov_table=table,
        confidence_logits=[10.0, 10.0, -10.0, 10.0],
    )
    _, final = run_stream(
        target, draft, [0], max_new_tokens=6, confidence_threshold=0.5
    )
    metrics = final.metrics
    assert metrics["proposal_lengths"] == [2, 2]
    assert metrics["accepted_draft_lengths"] == [2, 2]
    # Verify forwards cover [anchor, x1, x2] = 3 tokens per round.
    assert target.forward_lengths == [1, 3, 3]
    assert final.output_tokens[1:] == [1, 2, 3, 4, 5, 6]


def test_stop_token_inside_accepted_block_truncates():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=table)
    _, final = run_stream(
        target, draft, [0], max_new_tokens=10, stop_token_ids={4}
    )
    metrics = final.metrics
    # Round 1 accepts [2, 3, 4, 5] but the stop token 4 truncates at 3
    # accepted tokens and drops the bonus.
    assert final.output_tokens[1:] == [1, 2, 3, 4]
    assert metrics["acceptance_lengths"] == [3]
    assert metrics["proposal_lengths"] == [3]
    # Cache crop consistent with the truncation: prefill(1) + verify(5) = 6
    # trimmed by (proposal_len + 1) - accepted_effective = 5 - 3 = 2 -> 4,
    # which equals len(output_tokens) - 1 (the stop token is the new anchor).
    assert target.rewind_log == [(2, [6, 6])]
    assert target.offsets() == [len(final.output_tokens) - 1, len(final.output_tokens) - 1]


def test_stop_token_as_bonus_finishes():
    table = chain_table()
    target = FakeTarget(table)
    # Adversarial draft rejects at prev==3, so the stop token 4 arrives as the
    # bonus token rather than inside the accepted block.
    draft = FakeDraft(block_size=4, markov_table=chain_table(overrides={3: 0}))
    _, final = run_stream(
        target, draft, [0], max_new_tokens=10, stop_token_ids={4}
    )
    metrics = final.metrics
    assert final.output_tokens[1:] == [1, 2, 3, 4]
    assert metrics["acceptance_lengths"] == [3]
    assert metrics["accepted_draft_lengths"] == [2]


def test_first_token_stop_short_circuits():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=table)
    _, final = run_stream(
        target, draft, [0], max_new_tokens=10, stop_token_ids={1}
    )
    assert final.output_tokens == [0, 1]
    assert final.metrics["acceptance_lengths"] == []
    assert final.metrics["num_output_tokens"] == 1


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("chunk_size", [2, 3])
def test_lazy_logits_matches_full(temperature, chunk_size):
    adversarial = chain_table(overrides={3: 0, 6: 2})
    results = []
    for mode in ("full", "lazy-logits"):
        target = FakeTarget(chain_table())
        draft = FakeDraft(block_size=4, markov_table=adversarial)
        _, final = run_stream(
            target,
            draft,
            [0],
            max_new_tokens=10,
            temperature=temperature,
            seed=42,
            verify_mode=mode,
            verify_chunk_size=chunk_size,
        )
        results.append(
            (final.output_tokens, final.metrics["acceptance_lengths"])
        )
    assert results[0] == results[1]


def test_stream_events_cover_generated_tokens():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=chain_table(overrides={2: 5}))
    events, final = run_stream(
        target, draft, [0, 1], max_new_tokens=7, temperature=1.0, seed=9
    )
    streamed = [token for event in events if not event.finished for token in event.token_ids]
    assert streamed == final.output_tokens[2:]
    assert final.metrics["num_output_tokens"] == len(streamed) == 7
    assert final.token_ids == []


def test_dspark_generate_returns_final_metrics():
    table = chain_table()
    target = FakeTarget(table)
    draft = FakeDraft(block_size=4, markov_table=table)
    output_tokens, metrics = dspark_generate(
        target=target,
        draft=draft,
        prompt_tokens=mx.array([0], dtype=mx.uint32),
        max_new_tokens=6,
        temperature=0.0,
        stop_token_ids=set(),
        layer_ids=[0, 1],
    )
    assert output_tokens[1:] == [1, 2, 3, 4, 5, 6]
    assert metrics["num_output_tokens"] == 6


def test_invalid_verify_mode_and_threshold_raise():
    table = chain_table()
    with pytest.raises(ValueError, match="verify_mode"):
        run_stream(
            FakeTarget(table),
            FakeDraft(block_size=4, markov_table=table),
            [0],
            verify_mode="parallel-replay",
        )
    with pytest.raises(ValueError, match="confidence_threshold"):
        run_stream(
            FakeTarget(table),
            FakeDraft(block_size=4, markov_table=table),
            [0],
            confidence_threshold=1.5,
        )


# ---------------------------------------------------------------------------
# Real 4B end-to-end (integration)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def generator_4b():
    if not CONVERTED_4B.exists():
        pytest.skip(f"converted checkpoint missing at {CONVERTED_4B}")
    from dspark_metal.api import DSparkGenerator

    return DSparkGenerator(draft_model=str(CONVERTED_4B), seed=0)


def _distinct_ngram_ratio(tokens: list[int], n: int = 4) -> float:
    if len(tokens) < n:
        return 1.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


@pytest.mark.integration
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_integration_4b_end_to_end_128_tokens(generator_4b, temperature):
    trace: list[dict] = []
    prompt = "Explain why the sky is blue, then describe how sunsets get their colors."
    events = list(
        generator_4b.stream(
            prompt,
            max_new_tokens=128,
            temperature=temperature,
            confidence_threshold=0.0,
            seed=1234,
            trace_hook=trace.append,
        )
    )
    final = events[-1]
    assert final.finished and final.metrics is not None
    metrics = final.metrics

    generated = final.generated_tokens
    assert metrics["num_output_tokens"] == len(generated)
    assert 32 < len(generated) <= 128

    # Streamed events account for every generated token exactly once.
    streamed = [
        token for event in events if not event.finished for token in event.token_ids
    ]
    assert streamed == generated

    # No NaN anywhere: probabilities recorded by the trace hook are finite
    # and valid, and the throughput metrics are finite.
    assert trace, "trace hook was never called"
    for record in trace:
        for prob in record["draft_probs_at_tokens"] + record["target_probs_at_tokens"]:
            assert math.isfinite(prob) and 0.0 <= prob <= 1.0
        for conf in record["confidence_logits"]:
            assert math.isfinite(conf)
    assert math.isfinite(metrics["generation_tps"]) and metrics["generation_tps"] > 0

    # tau = mean committed tokens per round (accepted + bonus) > 2.
    tau = metrics["avg_acceptance_length"]
    assert tau > 2.0, f"tau {tau:.2f} <= 2 at threshold 0, temp {temperature}"
    print(
        f"\n[integration temp={temperature}] tau={tau:.2f} "
        f"gen_tps={metrics['generation_tps']:.2f} "
        f"tokens={metrics['num_output_tokens']} "
        f"rounds={len(metrics['acceptance_lengths'])}"
    )

    # Coherent-text sanity: not a degenerate repetition loop.
    assert _distinct_ngram_ratio(generated) > 0.25
    assert final.text.strip()
