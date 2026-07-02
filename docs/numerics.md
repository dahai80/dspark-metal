# Numerics: what "lossless" means on Metal

Speculative decoding's core promise is that speculation never changes the
output: every committed token is distributed exactly as if the target model
had generated it alone. This document states precisely what that promise
means in this implementation, what was measured, and where cross-platform
floating-point reality intrudes. Primary evidence:
[benchmarks/correctness-report.md](../benchmarks/correctness-report.md).

## The guarantee

**Temperature 0 (greedy).** The committed token always equals the argmax of
the target model's logits *as computed by this target on this backend*. If a
drafted token differs from the target argmax it is rejected and replaced by
the argmax; the bonus token is the argmax after the accepted prefix. Running
DSpark and running the target alone on the same machine/precision produce
the same greedy string (modulo the same-model tie behavior below).

**Temperature > 0 (sampling).** The loop implements full
Leviathan/Chen-style rejection sampling: a drafted token with draft
probability `q` and target probability `p` is accepted with probability
`min(1, p/q)`; on rejection, the replacement is drawn from the normalized
residual `max(p - q, 0)`; if all drafts are accepted, a bonus token is drawn
from the target's next-position distribution. The committed-token
distribution is mathematically identical to the target's — the draft only
affects *how fast* tokens commit (τ), never *what* distribution they come
from. This is verified two ways:

- analytic distribution tests on a toy vocabulary (acceptance and residual
  probabilities checked against closed forms), and
- τ parity against DeepSeek's reference implementation at temperature 1.0:
  4.71 vs 4.67 mean accepted length (0.82% relative difference), with
  per-position acceptance-rate curves matching within ~0.01.

Confidence-threshold pruning and STS calibration only shorten the *proposed*
block before verification; they cannot change the output distribution, only
τ. The threshold-sweep gate confirms MLX τ shifts match the reference in
direction and magnitude at thresholds 0 / 0.3 / 0.5.

## What "lossless" does not mean: bit-identity across backends

The token-exact gate against the PyTorch reference runs **both sides at
fp32**, where the result is exact: 20 prompts × 512 greedy tokens, **6,614
tokens, 0 divergences**.

At **bf16**, MLX-on-Metal and PyTorch-on-CPU/CUDA are different programs:
kernel dispatch, fusion, and reduction order differ, so accumulated rounding
differs by ~1e-3-scale amounts in the logits. Greedy decoding amplifies this
at *near-ties*: when the top two logits are within that noise, the two
backends can pick different tokens, and one flip reroutes the rest of the
generation. Measured (bf16 MLX vs fp32 reference, informational tier): 14 of
20 prompts eventually diverged, every divergence at a near-tie (top-1 gaps
0.003–0.25 in bf16 units); statistically, bf16 τ matches the reference
within 2.4%.

Consequences to be aware of:

- A bf16 DSpark run and a bf16 baseline run on the *same* Mac can also
  tie-flip relative to each other (the verify forward batches 8 positions;
  batched vs single-token matmuls reduce in different orders). At 32k tokens
  the two texts genuinely differ — e.g. they fall into different repetition
  loops. This is a property of bf16 near-ties, not a speculation error; the
  benchmark protocol therefore compares throughput, and computes τ only from
  DSpark's own accept/reject stream.
- Do not expect byte-identical outputs between this port and CUDA/CPU
  DSpark at bf16. Expect identical *distributions* and matching acceptance
  statistics; expect byte-identity only at fp32.

## Draft quantization is acceptance-lossless by construction

`--draft-quant-bits 8` quantizes only the *proposal* side. The accept /
residual math re-normalizes against the target's probabilities every round,
so a perturbed `q` can only change acceptance odds (τ), never the committed
distribution. Measured (bf16 vs q8 draft, threshold 0): greedy streams
**byte-identical on 10/10 prompts** (2,540/2,540 tokens); pooled τ −0.14% at
temp 0 and −1.54% at temp 1; at scale, τ 4.107→4.117 (8B) and 4.017→4.019
(14B) over matched windows. The same argument covers 4-bit drafts, with a
larger (still τ-only) hit.

## Implementation guardrails worth knowing

- Draft probabilities are clamped (`DRAFT_PROB_CLAMP`) before the `p/q`
  ratio, and the residual is clamped at 0 before normalization — standard
  numerical hygiene that keeps the sampler exact in the presence of bf16
  underflow.
- Temperatures below a small epsilon are treated as greedy rather than
  dividing logits by ~0.
- fp32 is used where exactness is asserted (harness gates); production
  inference runs bf16 end to end.
- Long ignore-EOS runs need `mx.set_cache_limit` (the bench CLI defaults to
  8 GB): MLX's buffer cache otherwise grows without reuse in this workload
  (every round's attention buffers have a new unique size) and can OOM Metal
  around ~30k tokens. Capping it showed no measurable throughput change.
