# DSpark draft training program: which models, what it costs, where to run it

Date: 2026-07-02. Sources: DeepSpec training pipeline read from the local clone
(`refs/deepspec/` — configs, prepare_data.sh, target-cache format), HuggingFace API
(trending + downloads, 2026-07-02), GPU market pricing (July 2026), popfido BENCHMARK.md,
our own U5/U7 measurements. All cost figures are estimates with stated assumptions;
±40% error bars are honest.

---

## 1. What the pipeline actually is (from the DeepSpec source)

Three stages, all PyTorch/CUDA, all documented in `refs/deepspec/scripts/`:

- **Stage A — regenerate answers.** Take `mlabonne/open-perfectblend` prompts (~1.4M
  conversations) and have the *target model* write every assistant answer itself
  (SGLang/vLLM servers, temp 0.7, max 4096 tokens, thinking disabled). The draft must
  learn the target's actual voice, not the dataset's.
- **Stage B — cache target hidden states.** One forward pass per sample through the
  target, writing the tapped hidden states (5 layers + last, bf16) to disk in 64GB
  shards. **This is the hidden cost driver**: ~61KB/token for a 32B target
  (~98KB/token at 70B). The full 1.4M-sample set at 32B ≈ 70-90TB — so community runs
  must subset (400-500k samples ≈ 22-27TB, which fits node-local NVMe on a rented
  8-GPU box) or use online target forwards (trades storage for ~2x training compute).
- **Stage C — train the draft.** 5-layer backbone + Markov head + confidence head,
  global batch 512, 10 epochs, lr 6e-4, bf16, 8 GPUs, L1-dominant distillation loss.
  The draft is small (0.7-6B params depending on target hidden size); with cached
  states this stage never runs the target at all.

Config-per-target under `config/dspark/`; Qwen3 and Gemma4 trainer classes exist.
A new architecture (Llama, GLM, gpt-oss) needs a trainer/modeling port — the SpecForge
DSpark trainer PR (sgl-project/SpecForge#613) is a second base to build on.

**Data subset defensibility:** DeepSeek's own README says results depend on matching
their training settings; a 500k-sample community draft will land somewhat below their
τ. Our harness measures exactly how far below — that's the certification story, and
per-position acceptance curves tell us whether more data/epochs would close the gap.

## 2. Is DSpark quantization-agnostic? (three separate questions)

1. **Can the draft be quantized?** Yes — q8 is acceptance-lossless (popfido measured
   τ 6.12→6.11; our R16 equivalence test re-verifies). DeepSeek ships V4 drafts in fp8
   natively. Train in bf16, ship bf16 + q8.
2. **Does the draft care if the TARGET is quantized?** Partially. The draft reads the
   target's hidden states; a quantized target produces slightly shifted states vs the
   bf16 ones it trained on. Evidence: 8-bit targets work fine in the wild (popfido's
   8-bit rows, ARahim's 8-bit defaults). 4-bit targets are **unmeasured** — nobody has
   published τ vs target-quantization. Our harness measures this curve in an afternoon.
   If 4-bit τ drops meaningfully, the fix is cheap and novel: re-run Stage B against the
   *quantized* target and fine-tune the draft on those states ("quant-matched drafts") —
   a few hundred dollars per model, and nobody has done it.
3. **Losslessness never breaks either way** — output correctness is a verify-step
   property; draft/target precision only moves τ (speed).
4. **Not MLX-only:** llama.cpp has an open DSpark PR (#25173), vLLM/SGLang merged
   support. A published draft checkpoint serves every runtime, not just Macs.

## 3. Model selection (HuggingFace, 2026-07-02)

Selection rule: **dense and slow enough to need help** (spec decode pays when the
target forward is expensive), **fits 128GB unified memory with its draft**, **no
existing DSpark draft**, **large real user base**. MoE models with tiny active params
are already fast — low ROI.

**Excluded, with reasons:**
- GLM-5.2 (753B MoE — doesn't fit 128GB; hot but not a local-Mac model)
- DeepSeek-V4-Flash/Pro (official DSpark already exists)
- Qwen3.6-35B-A3B / Qwen3-30B-A3B / gpt-oss-20b / GLM-4.7-Flash (31B MoE) — small
  active params, already fast locally; spec-decode ROI weak
- Qwen3-4B/8B/14B, Gemma4-12B-it (drafts exist — but see refits below)
- Ornith-1.0-9B/35B (deepreinforce-ai; explosive GGUF downloads but brand-new
  Qwen3.5-arch family — watchlist until the dust settles)

### The five specs

Assumptions for all rows: 8×H100 node at **$18-28/hr** (marketplace $2.2/GPU to
secure-cloud $3.5/GPU); 500k-sample subset (300k at 70B for NVMe fit); ~900 avg
tokens/sample; 10 epochs; 1.4x buffer for eval, reruns, and mistakes. Mac speeds:
M4 Max-class (~546GB/s), 4-bit targets unless noted.

| # | target | why | HF signal | draft size | arch work | node-hours (A+B+C, buffered) | cost | Mac before → after (est.) |
|---|---|---|---|---|---|---|---|---|
| 1 | **Qwen3.6-27B** (dense, qwen3_5) | the new flagship dense Qwen; the model the local community is moving to | 5.2M dl, 1.9k likes; nvidia NVFP4 mirror trending; coder-MTP GGUF remixes at 285k dl | ~3.2B | moderate: new qwen3_5 modeling in trainer (transformers has it) | ~36h | **$650-1,000** | ~26 tok/s → **55-65** |
| 2 | **Qwen3-32B** (dense, qwen3) | trainer-config-only change — the existing Qwen3DSparkTrainer works as-is; biggest dense Qwen3 with no draft | 4.5M dl | ~3.3B | **trivial** (new config + layer ids) | ~39h | **$700-1,100** | ~22 tok/s → **45-55** |
| 3 | **Thinking-mode refits: Qwen3-14B + 8B** (existing drafts, retrained on thinking traces) | DeepSeek trained non-thinking; thinking halves τ (6.27→3.85). Reasoning mode is how people actually run these. Init from the published draft = few epochs | 14.4M dl (8B) + 3.7M (14B) | reuse | **none** (existing configs; new data only — regen WITH thinking, longer outputs) | ~12h each | **$200-400 each** | restores ~2x in thinking mode where today it's ~1.2-1.4x |
| 4 | **Llama-3.3-70B-Instruct** (dense, llama) | the model that needs it most: ~10 tok/s at 4-bit on a Mac is barely usable; huge installed base | 750k dl, 2.9k likes | ~6.3B | moderate: llama trainer port | ~50h (300k subset; 44TB→26TB cache) | **$900-1,400** | ~10 tok/s → **20-26** |
| 5 | **gpt-oss-120b** (MoE A5.1B, gpt_oss) | the biggest local audience on 128GB Macs (fits in native MXFP4 ~63GB); cheapest run of the five | 4.1M dl, 4.9k likes | ~0.7B (hidden 2880) | moderate+: MoE arch port, MXFP4 upcast for training | ~15h | **$270-450** | ~60-80 tok/s → **90-130** (modest ceiling — already fast; flag honestly) |

**Program total: roughly $3,000-4,500 in GPU spend** for six checkpoints (both refits
counted), sequential on one node ≈ 2-3 weeks wall-clock, or ~1 week with two nodes.
Priority order is the table order: #1/#2 are the core bet (dense Qwen line, massive
audience, lowest arch risk), #3 is the cheapest differentiator (fixes a *known,
measured* weakness of DeepSeek's own checkpoints), #4 is the biggest per-user speedup,
#5 is the biggest audience at the lowest cost but the smallest relative gain.

### Watchlist (re-evaluate monthly)
- Ornith-1.0-9B/35B — if the family holds its trajectory, the 9B dense is a ~$400-700 run
- Gemma4-12B popular fine-tunes (yuxinlu1 coder at 597k dl) — refit the official
  gemma4 draft per fine-tune, ~$200-350 each
- Quant-matched variants (§2.2) of any of the above if the 4-bit τ curve says so

## 4. Where to rent

| provider | 8×H100 node | notes |
|---|---|---|
| Vast.ai marketplace | ~$15-18/hr | cheapest; verify NVMe ≥ 25TB and bandwidth before committing; interruptible risk |
| RunPod (community/secure) | ~$16-22/hr | per-second billing, decent NVMe on secure tier |
| Lambda | ~$24/hr | boring and reliable; 8×H100 nodes ship with ~24TB local NVMe — fits the cache design exactly |
| Hyperscalers (AWS/GCP/OCI) | $26-80/hr | not worth it for this |

Design the run around **node-local NVMe** (that's why the 500k/300k subsets): no
separate storage bill, cache dies with the node. Stage A can run on the same node
before Stage B/C (SGLang then torch), so one rental covers the whole pipeline.
B200s ($2.1-3/GPU) are worth a quote at rental time — Stage C is compute-bound and
they're sometimes cheaper per-FLOP than H100s now.

## 5. Why this program and not just the port (the value math)

- Today, DSpark accelerates exactly 4 community-runnable targets. The five specs above
  cover models with **~28M combined downloads** — call it tens of thousands of active
  local users. A verified 2x on the models people actually run is more community value
  than any amount of polish on the 4 existing targets.
- Nobody else is positioned to certify the results: a trained draft without τ evidence
  is a claim; our harness turns each checkpoint into a measured, reproducible artifact
  (τ per domain, acceptance curves, thinking vs non-thinking, quant sensitivity).
- The refits (#3) are the sharpest wedge: cheapest runs, zero architecture risk, and
  they fix a weakness that DeepSeek's own README admits ("fine-tune the draft again...
  especially if the target model is expected to run in thinking mode").
- Publishing: HF checkpoints under a consistent naming scheme with a PROOF-style card
  (training config, data recipe, measured τ, quant table) + GGUF conversions so
  llama.cpp users benefit, not just MLX.

## 5b. Status check (2026-07-02 /last30days + HF sweep): who's already training

The community did not sleep — within 5 days of the DeepSpec release:

- **Red Hat is industrializing DSpark training** via `vllm-project/speculators` (their official
  training/storage library): `RedHatAI/GLM-5.2-speculator.dspark-preview` (Jun 30) and
  `mgoin/Qwen3-8B-speculator.dspark` + **`.dspark-reasoning`** (Jun 28) — the reasoning variant
  is exactly our #3 refit idea, partially claimed for the vLLM/CUDA world.
- **Training infra is racing:** TorchSpec PR #129 (DSpark trainer, Jun 27) → SpecForge PR #613
  (port) → SpecForge PR #617 (Ascend NPU, Qwen3.5-4B training).
- **z-lab covered Qwen3.6-27B with DFlash** (official draft; ~8k+ combined community GGUF
  downloads; llama.cpp forks; "136 t/s coding sessions" reports) — weakens our #1's "no draft"
  premise: it's now a DSpark-vs-DFlash comparison, not a gap.
- **Vendors ship drafts with models now:** nvidia/Kimi-K2.6-DFlash, XiaomiMiMo MiMo-V2.5-Pro
  FP4-DFlash (46k dl), modal-labs, poolside. Plus wild-west uploads: pablogrant's
  Ornith-35B "UNCENSORED_DSPARK-DRAFT" (zero evidence, zero downloads).

**Still unclaimed after 5 days:** Qwen3-32B (no draft of any family), Llama-3.3-70B,
gpt-oss-120b, ALL of Apple Silicon/MLX (every effort above targets CUDA/vLLM/llama.cpp),
and certification (nobody publishes τ evidence with their checkpoints). Revised read:
the pure training race is closing fast — Red Hat will grind through popular targets; the durable
positions are (a) unclaimed targets #2/#4/#5, (b) MLX-native delivery, (c) the verification
layer, where the wild-west uploads make the need self-evident.

## 6. Execution feasibility (Claude Code)

- **Config-only runs (#2, #3):** fully orchestratable — rent node, run the three
  documented scripts with edited configs, monitor loss/τ, run eval. The risk is
  operational (node dies, OOM → lower micro-batch), not intellectual.
- **Arch ports (#1, #4, #5):** the trainer pattern is established (two reference
  implementations: DeepSpec's Qwen3/Gemma4 trainers + SpecForge PR #613); porting
  modeling + taps for llama/qwen3_5/gpt_oss is squarely in range, with the parity
  harness verifying each port against transformers before any GPU dollars burn.
- **The human parts:** paying for GPUs, HF org/naming decisions, and judgment calls
  when τ comes in low (more data? more epochs? bad layer taps?). Budget one
  human-review checkpoint per model between "port validated on tiny weights" and
  "spend $1k on the full run."
- **De-risking order:** do #2 (Qwen3-32B, config-only) first end-to-end to validate
  the whole cost model for ~$700-1,100 before attempting any arch port. If the
  32B draft lands within 10% of DeepSeek's τ band, the program thesis is proven.
