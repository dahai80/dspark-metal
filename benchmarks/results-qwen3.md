# dspark-metal benchmark results — Qwen3 ladder (U7)

Methodology: `benchmarks/protocol.md`. Raw run records: `benchmarks/raw/*.jsonl`
(gitignored; every table below regenerates with
`uv run dspark-metal-bench report --runs benchmarks/raw/<file>.jsonl`).

Hardware: Mac Studio, Apple M4 Max, 128 GB, macOS 26.3 · mlx 0.31.2 ·
mlx-lm 0.31.3. All runs sequential with cooldowns, `--ignore-eos`, seed 0,
verify mode `full`, confidence threshold 0.0 (sweep winner, §1), window
1024 tokens. "Cumulative ratio" = dspark tok/s ÷ baseline tok/s accumulated
over the same generated-token range (protocol definition, fixed before the
gate ran).

## Headline — cumulative ratio over the full ~32k curve, temperature 0

| config (target / draft) | baseline tok/s | dspark tok/s | tau | **ratio** | prompts |
|---|---:|---:|---:|---:|---|
| Qwen3-8B bf16 (THE GATE, R5) | 26.40 / 26.47 | 58.13 / 67.38 | 6.27 / 7.37 | **2.20x / 2.55x** | book-systems / mtbench-travel |
| Qwen3-8B bf16, temp 1.0 | 26.36 | 53.93 | 5.79 | **2.05x** | book-systems |
| Qwen3-8B 4-bit + bf16 draft (R6) | 64.39 | 74.84 | 5.99 | **1.16x** | book-systems |
| Qwen3-14B bf16 (R7) | 15.24 | 28.61 | 6.68 | **1.88x** | book-systems |
| Qwen3-4B bf16 (dev model, 2k tokens) | 53.45 | 73.59 | 4.03 | 1.38x | book-systems |

**R5 verdict: PASS on the protocol metric** — ≥2x on Qwen3-8B bf16 over the
full 32k curve at temp 0 on both prompts (2.20x / 2.55x) and at temp 1
(2.05x). **Read the repetition caveat in §6 before quoting these numbers:**
past ~8k tokens, ignore-EOS continuations degenerate into loops on which the
drafter is nearly perfect (tau → 7–8), inflating the long-range ratio. The
non-degenerate steady state (first 4–8k tokens, and the temp-1 curve before
it degenerates) is **1.4–1.6x** on 8B bf16. Both numbers are real; they
answer different questions.

## 1. Sanity + threshold mini-sweep (Qwen3-4B bf16)

2k-token sanity runs (prompt `book-systems`), dspark at threshold 0.0:

| config | tok/s | tau | ratio vs baseline |
|---|---:|---:|---:|
| baseline temp 0 | 53.45 | — | 1.00 |
| dspark temp 0 | 73.59 | 4.03 | **1.38** |
| baseline temp 1 | 53.39 | — | 1.00 |
| dspark temp 1 | 66.06 | 3.66 | 1.24 |

Timing-infrastructure sanity: baseline 53–54 tok/s is ~79% of the 4B-bf16
memory-bandwidth ceiling (~68 tok/s from 8.05 GB of weights at ~546 GB/s),
and dspark exceeds the single-token ceiling (73.6 > 68), which only
speculative decoding can do — consistent with U4's short-generation
observation (~95 tok/s over the first ~128 tokens, near-empty KV cache).

Threshold mini-sweep (1k tokens, temp 0, STS-calibrated confidences):

| threshold | tok/s | tau | note |
|---:|---:|---:|---|
| **0.0** | **72.65** | 3.88 | winner — used for the whole ladder |
| 0.3 | 72.53 | 3.88 | byte-identical generation: calibrated confidences never fell below 0.3 |
| 0.5 | 65.52 | 3.39 | pruning cuts more accepted drafts than it saves verify work |
| 1.0 | 32.98 | 1.00 | deliberate mis-set: every proposal pruned to 0 → **0.61x** (harness detects no-speedup) |

Baseline for the sweep: 53.85 tok/s. On this long-form workload at temp 0
the confidence head almost never fires below 0.3, so confidence-scheduled
pruning is inert and DSpark runs as a full block-7 speculative decoder;
STS temperatures therefore do not affect any ladder number (they only
matter at nonzero thresholds). Calibration quality itself is reported in
`calibration-report.md` (4B) and `calibration-report-8b.md` (8B: held-out
ECE 0.109 → 0.044, AUROC unchanged, tau 4.84 at temp 1 on eval prompts).

## 2. THE GATE — Qwen3-8B bf16, curves to 32k, temp 0

Prompt `book-systems`:

| tokens | baseline cum tok/s | dspark cum tok/s | cumulative ratio | dspark cum tau |
|---:|---:|---:|---:|---:|
| 1024 | 30.26 | 49.50 | 1.64 | 4.100 |
| 2048 | 30.06 | 45.86 | 1.53 | 3.866 |
| 4096 | 29.75 | 44.84 | 1.51 | 3.854 |
| 8192 | 29.20 | 46.47 | 1.59 | 4.107 |
| 16384 | 28.17 | 57.46 | 2.04 | 5.426 |
| full (31999) | 26.40 | 58.13 | **2.20** | 6.272 |

Prompt `mtbench-travel`:

| tokens | baseline cum tok/s | dspark cum tok/s | cumulative ratio | dspark cum tau |
|---:|---:|---:|---:|---:|
| 1024 | 30.35 | 37.50 | 1.24 | 3.069 |
| 2048 | 30.17 | 52.96 | 1.76 | 4.376 |
| 4096 | 29.86 | 67.30 | 2.25 | 5.657 |
| 8192 | 29.28 | 75.30 | 2.57 | 6.538 |
| 16384 | 28.23 | 74.53 | 2.64 | 7.072 |
| full (31999) | 26.47 | 67.38 | **2.55** | 7.365 |

Temp 1.0, prompt `book-systems` (clean rerun, see §6 interference note):

| tokens | baseline cum tok/s | dspark cum tok/s | cumulative ratio | dspark cum tau |
|---:|---:|---:|---:|---:|
| 1024 | 30.26 | 47.66 | 1.57 | 3.969 |
| 2048 | 30.04 | 43.71 | 1.46 | 3.703 |
| 4096 | 29.70 | 42.01 | 1.41 | 3.628 |
| 8192 | 29.15 | 40.10 | 1.38 | 3.571 |
| 16384 | 28.12 | 51.89 | 1.85 | 4.894 |
| full (31999) | 26.36 | 53.93 | **2.05** | 5.792 |

tau vs generation length (per-window, `book-systems` temp 0): 4.10 at the
first 1k window → 3.85 around 2–4k → rises to 7.4–8.0 once the continuation
degenerates (~8–12k) → 6.9 in the final window. On non-degenerate text
(temp-1 curve before ~12k) tau *declines* gently with length: 3.97 (1k) →
3.63 (4k) → 3.57 (8k) — the drafter conditioned on target hidden states
holds up well beyond its 4096-token training length, with no tau cliff out
to the point where content (not position) changes character.

Peak memory: baseline 21.4 GB; dspark 26.9 GB (target 16.4 GB + draft
2.9 GB incl. its own bf16 embed/lm_head copies + 32k KV for both models).
Per-round profile (temp 0, book-systems, 5102 rounds): draft 95.6 s
(18.7 ms/round), verify+commit 454.6 s (89.1 ms/round incl. the 8-token
target forward ≈ 35–40 ms plus sampling/sync/rollback overhead).

## 3. Qwen3-8B 4-bit target + bf16 draft (R6)

The converter materializes the draft's own bf16 embed/lm_head copies
(`reuse_target_embeddings=false`; audit: both tensors byte-identical to the
bf16 target's), so the identical draft directory drives both the bf16 and
4-bit targets with a bit-identical draft logit path.

| tokens | baseline cum tok/s | dspark cum tok/s | cumulative ratio | dspark cum tau |
|---:|---:|---:|---:|---:|
| 1024 | 93.64 | 63.70 | 0.68 | 3.465 |
| 2048 | 91.74 | 61.77 | 0.67 | 3.436 |
| 4096 | 89.04 | 62.84 | 0.71 | 3.611 |
| 8192 | 84.20 | 64.58 | 0.77 | 3.923 |
| 16384 | 76.36 | 79.19 | 1.04 | 5.255 |
| full (31999) | 64.39 | 74.84 | **1.16** | 5.991 |

**DSpark loses at short range on a 4-bit target (0.68x) and only crosses 1x
once repetition inflates tau past ~5.** A 4-bit 8B step costs ~11 ms
(93.6 tok/s); a dspark round costs ~80 ms for tau≈3.5 committed tokens
(~23 ms/token) because the bf16 draft (embed + lm_head copies alone are
2.5 GB of memory traffic per round's logit path) plus fixed round overhead
outweigh the cheap quantized target forward. Peak memory 15.2 GB vs 9.6 GB
baseline. The realistic local configuration is **not** a DSpark win in v1;
draft quantization and per-round overhead reduction (Metal kernels,
deferred per plan) are the levers.

## 4. Qwen3-14B bf16 (R7)

Clean pair (third baseline attempt — the first two were contaminated by
background daemons/video-wallpaper GPU work, see §6; the dspark leg's clean
rerun is deterministic-identical in content to its contaminated first
attempt, only timing differs):

| tokens | baseline cum tok/s | dspark cum tok/s | cumulative ratio | dspark cum tau |
|---:|---:|---:|---:|---:|
| 1024 | 16.83 | 27.05 | 1.61 | 4.129 |
| 2048 | 16.75 | 26.15 | 1.56 | 4.072 |
| 4096 | 16.64 | 24.76 | 1.49 | 4.013 |
| 8192 | 16.41 | 26.37 | 1.61 | 4.533 |
| 16384 | 16.00 | 30.37 | 1.90 | 5.786 |
| full (31999) | 15.24 | 28.61 | **1.88** | 6.683 |

Same shape as 8B: non-degenerate ratio 1.5–1.6x (tau ~4.0–4.1 in the first
6k tokens, before repetition onset at ~7k), repetition lifts the full curve
to 1.88x. The 14B full-curve number lands *below* 2x where 8B passed —
repetition onset came later in this generation (window 7 vs window 8–12 for
8B book-systems, but with lower tau in the pre-loop stretch relative to the
8B mtbench run), and the dspark round's fixed overhead is a smaller fraction
of the bigger target forward, partially offsetting. Baseline windows decay
16.8 → 13.9 tok/s; dspark peaks at 40.9 tok/s during the tau=8 plateau.
Peak memory: baseline 35.1 GB, dspark 42.7 GB. STS not fitted for 14B
(inert at threshold 0; protocol note).

## 5. Exploratory: YaRN beyond 32k (not an acceptance number)

One dspark run on Qwen3-8B bf16 with the target loaded under Qwen3's
documented YaRN config (`--rope-scaling-json '{"rope_type":"yarn",
"factor":4.0,"original_max_position_embeddings":32768}'`,
`--allow-beyond-rope`), 49,800 new tokens, temp 0, prompt `book-systems`.
The draft's RoPE is *not* YaRN-scaled (the released checkpoint was trained
at max_length 4096 without scaling), so this probes whether the
hidden-state-conditioned drafter survives a scaled-target/unscaled-draft
mismatch at extreme positions. No baseline pair was run (budget trim after
the interference reruns; exploratory only).

Result: **49,799 tokens generated cleanly** — cumulative 46.78 tok/s,
overall tau 5.87, peak 30.0 GB, no NaN, no crash. Per-window tau holds at
6.2–6.3 through the final 45k–50k windows (positions far beyond both the
native 32k range and the draft's 4k training length); throughput decays
smoothly from ~67 tok/s (repetition plateau) to ~35 tok/s at 50k purely
from KV growth. Same repetition caveat as §6 (4-gram 0.15): past-EOS
content is loop-heavy, so tau here mostly reflects repetition drafting —
the signal is the *absence of positional breakdown*, not the tau level.

## 6. Honest notes

- **Repetition inflates long-range tau (the big caveat).** No 8B/14B model
  sustains 32k tokens of novel temp-0 text under ignore-EOS: every 32k run
  eventually emits its natural ending, then loops (distinct-4-gram ratio
  0.03–0.22 over the full 32k output, vs 0.79–0.90 on 2k runs). Loops are
  trivially draftable — tau pins at ~8 (block 7 + bonus) and the dspark
  curve accelerates while the baseline (content-blind per-token cost) keeps
  decaying. The full-curve ≥2x gate numbers are therefore best read as
  "DSpark on long repetitive continuations"; the non-degenerate steady state
  is 1.4–1.6x (8B bf16: first 4–8k tokens, and temp-1 windows before
  degeneration). Both modes decode the same kind of content, the tau curve
  and 4-gram ratios make the regime visible, and the metric was fixed before
  the runs — but quoting "2.2x" without this caveat would overclaim.
  mtbench-travel degenerates almost immediately (a travel blog is ~600
  tokens of content; 4-gram 0.03–0.05 at 32k), which is why it shows the
  highest ratio.
- **temp-0 tie-flips:** at temperature 0 the dspark and baseline token
  sequences diverge at bf16 near-ties (dispatch divergence, documented in
  `correctness-report.md`), so the two 32k texts are not identical — e.g.
  they fall into different repetition loops. Throughput comparability is
  unaffected; tau is computed only from dspark's own accept/reject stream.
- **External interference, detected and rerun:** macOS
  `photoanalysisd`/`mediaanalysisd` woke overnight and corrupted the first
  temp-1 8B baseline (17.09 tok/s, windows collapsing 27→11 tok/s and
  recovering at constant context growth) and the first 14B pair. The daemons
  were suspended (SIGSTOP) and the affected legs rerun; contaminated records
  remain in the raw JSONL (tags `gate-32k-temp1`, `14b-32k`). Clean vs
  contaminated is unambiguous in the per-window curves (protocol
  "Interference QA").
- **Metal OOM at 32k, fixed with an allocator cap:** the first two 32k
  dspark temp-1 attempts aborted with Metal "Insufficient Memory". MLX's
  buffer cache grows quadratically with generation length in this workload
  (~11 GB by 5.6k tokens, both modes, both temperatures: every round's
  attention buffers have a new unique size, so freed buffers are never
  reused). All runs now set `mx.set_cache_limit(8 GB)`; a capped/uncapped
  spot-check showed no throughput change, and runs recorded before the cap
  (4B sanity, 8B temp-0 gate) are comparable. Upstreamable observation for
  mlx-lm long-context users.
- **STS temperatures are inert in these numbers** (threshold 0.0 won the
  sweep). They ship in the 4B/8B converted configs and improve held-out ECE
  (0.109 → 0.044 on 8B); they matter for threshold >0 operation. 14B was not
  calibrated (protocol note).
- **Baseline fairness:** the baseline is stock `stream_generate` including
  its incremental BPE detokenizer (µs/token); dspark timing is measured at
  the runtime event level. Both clocks start at the first (prefill) token
  and synchronize at every window boundary.

## 7. Verdict

**R5: PASS on the protocol-defined gate** — cumulative dspark ÷ baseline
tokens/sec over the full ~32k curve on Qwen3-8B bf16 at temperature 0 is
**2.20x** (`book-systems`) and **2.55x** (`mtbench-travel`), both ≥2x;
temp 1 records 2.05x. Stated with equal prominence: the non-degenerate
steady state (before ignore-EOS repetition inflates tau) is **1.4–1.6x**,
below 2x — on realistic non-repetitive long-form content dspark-metal v1 does
not yet reach 2x on 8B bf16.

Where the time goes (bottleneck breakdown, 8B bf16 temp 0, per round at
tau≈4.1 / 82.8 ms): draft forward + Markov sampling 18.7 ms, 8-token target
verify forward ≈ 33–35 ms (same weight streaming as one baseline token),
and ≈ 30 ms of per-round overhead (lm-head/probability materialization,
per-round `mx.eval` sync points, KV trims, Python loop). With that overhead
removed the same tau would give ~79 tok/s ≈ 2.6x — the deferred Metal-kernel
/ fixed-shape-compile work (plan: follow-up) is the honest path to ≥2x on
non-degenerate content, not benchmark tuning.

- **R6 (4-bit target + bf16 draft): measured, not a win** — 1.16x full
  curve, 0.68x non-degenerate; the cheap quantized target forward exposes
  the bf16 draft + round overhead. Draft quantization is the obvious
  follow-up lever.
- **R7 (14B bf16): measured** — 1.88x full curve, ~1.5–1.6x non-degenerate,
  same regime split as 8B.
- Exploratory YaRN 50k: runs cleanly, tau shows no positional breakdown to
  50k (§5).

## 8. E1 — q8 draft quantization (0–8k, the non-degenerate window)

Follow-up to §6/§7: the bf16 draft was the identified lever (its embed +
lm_head copies alone stream ~2.5 GB per round's logit path), and popfido's
independent port reported q8-draft lifts with no acceptance loss
(`docs/2026-07-02-ecosystem-analysis.md`). E1 adds load-time draft
quantization (`--draft-quant-bits 8`, group 64, whole draft incl.
`nn.QuantizedEmbedding`/`QuantizedLinear`; recorded in
`dspark_config.draft_quantization`) and measures it over **0–8k tokens**
(the honest non-degenerate regime per §6; protocol.md E1 addendum).
Baseline and bf16-draft columns are the 0–8k cumulative stats recomputed
from the stored U7 32k-run windows (same prompt/temp/seed; new runs tagged
`e1-*` in `benchmarks/raw/e1-q8.jsonl`).

**Acceptance-losslessness (checked before benchmarking).** Qwen3-4B,
10 prompts × 256 tokens, threshold 0: greedy (temp 0) token streams are
**byte-identical on all 10 prompts** (2,540/2,540 tokens) between bf16 and
q8 drafts; pooled tau −0.14 % at temp 0 and −1.54 % at temp 1 (fixed
seeds); distinct-4-gram unchanged (0.963 both). This is the designed
property: quantization perturbs draft *proposal* probabilities, but the
rejection-sampling accept/residual math keeps the output distribution
governed by the target — only tau is allowed to move, and it barely does.
The 8B/14B benchmark runs confirm it at scale (tau 4.107→4.117 on 8B,
4.017→4.019 on 14B over matched non-degenerate windows).

Three-way cumulative comparison over 0–8k, temp 0, threshold 0:

| config (target / prompt) | baseline tok/s | bf16 draft tok/s (tau, ratio) | q8 draft tok/s (tau, ratio) |
|---|---:|---:|---:|
| 8B bf16 / book-systems | 29.20 | 46.47 (4.11, 1.59x) | 49.44 (4.11, **1.69x**) |
| 8B bf16 / mtbench-travel† | 29.28 | 75.30 (6.54, 2.57x) | 79.35 (6.55, **2.71x**) |
| 8B 4-bit / book-systems | 84.20 | 64.58 (3.92, 0.77x) | 70.34 (3.93, **0.84x**) |
| 14B bf16 / book-systems‡ | 16.41 | 26.37 (4.53, 1.61x) | 23.47 (3.91, 1.43x) |
| 14B bf16 / book-systems, 0–6k matched‡ | 16.53 | 23.88 (4.02, 1.44x) | 25.12 (4.02, **1.52x**) |

† mtbench-travel degenerates almost immediately (4-gram 0.13 by 8k; §6) —
it is the repetition-inflated bound, not a steady-state number.
‡ The stored 14B bf16-draft run entered its repetition loop at window 6
(tau→8.0) while the q8 run was still writing novel content at 8k (4-gram
0.73) — temp-0 tie-flip content divergence (§6), so the 0–8k row is not
tau-comparable; the 0–6k row compares matched non-degenerate windows
(both runs pre-loop) and is the honest 14B number.

**Backbone-only q8 + target-embedding reuse** (`--draft-reuse-target-embeddings`:
q8 backbone+heads, draft's bf16 embed/lm_head rebound to the target's
audit-verified byte-identical tensors): 48.12 tok/s (tau 4.11, 1.65x) on 8B
bf16 book-systems — 2.7 % *slower* than whole-draft q8 (the shared lm_head
matmul streams bf16 instead of q8 weights) but 1.3 GB less resident memory
(peak 19.24 vs 20.56 GB). Runtime reuse plumbing did not exist before E1
(U2's `--reuse-target-embeddings` was conversion-side only and standalone
loading of such checkpoints is still unsupported); the E1 rebind lives in
`DSparkGenerator._rebind_draft_embeddings_to_target` and refuses quantized
targets and unaudited drafts.

**Verdict: q8 is free (acceptance-lossless) and always worth turning on,
but it does not lift the non-degenerate steady state to ≥2x.** 8B bf16:
1.59x → 1.69x (+6.4 % tok/s). 14B: 1.44x → 1.52x (+5.2 %). 8B 4-bit:
0.77x → 0.84x (+8.9 %) — still a loss. The arithmetic says why: the draft
forward is ~19 ms of an ~83 ms round (§7), so even a large draft-side
saving moves the round a few ms while the ~30 ms fixed per-round overhead
and the ~34 ms verify forward stand. popfido's larger q8 lift (2.07x→2.36x
on 14B) is on short-generation GSM8K-style runs where the draft is a bigger
round fraction. The path to ≥2x non-degenerate remains the §7 overhead
work (Metal kernels / fixed-shape compile), with q8 draft as a compounding
+5–9 % that is already banked.
