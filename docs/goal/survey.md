# Survey - techniques across the ecosystem

Milestone M1. Each entry: name, one-line mechanism, source, and where the
evidence comes from (paper text vs repo file vs my memory of the code).
Companion files written by the survey subagents:
`survey-superspear.md`, `survey-xeno.md`, `survey-forge-arch.md`.

## DeepSeek (V2 / V3 / R1 / V3.2)

Source: DeepSeek-V3 technical report (arXiv 2412.19437), Raschka's V3->V3.2 tour.

- **MLA (Multi-head Latent Attention)**: keys/values are compressed into a
  low-rank latent before caching (down-projection, cache the latent,
  up-projection at use). Cuts KV-cache traffic, which dominates long-context
  decode. Mechanism verified in the V3 report text.
- **DeepSeekMoE**: many fine-grained routed experts plus shared experts;
  auxiliary-loss-free load balancing by bias on router logits (per report).
- **MTP (Multi-token prediction)**: D sequential modules predict D extra
  tokens, sharing the embedding and the output head; the modules can be
  repurposed as a speculative-decoding draft at inference (per report).
- **Sparse attention (V3.2, DSA)**: added on top of MLA for long context
  (Raschka's technical tour, Dec 2025).
- **GRPO / RL post-training (R1)**: group-relative policy optimization -
  not an inference technique but part of the recipe (known from the R1 paper).

## MiniMax (01 / M1 / M2 / sparse attention)

Source: MiniMax-01 paper (arXiv 2501.08313) summary, the MiniMax "Why M2 ended
up as a full attention model" blog post, MiniMax sparse attention paper
(arXiv 2606.13392, 2026).

- **Lightning attention**: tile-based causal *linear* attention,
  `O(N d^2)` instead of `O(N^2 d)`, constant memory state; intra-block
  computed with the quadratic form, inter-block propagated with the linear
  recurrence (paper + emergentmind summary).
- **Hybrid layout**: one softmax layer every seven lightning layers in
  MiniMax-01 - pure linear attention did not match softmax quality (paper).
- **Reversal**: MiniMax M2 went back to full attention, citing infrastructure
  bottlenecks (their blog). Lesson: linear attention is a memory/compute win
  at long context, not automatically a quality win - any port must be
  measured on both axes.
- **Sparse attention (2026)**: block-selecting sparse attention.

## Fujitsu PHOTON

Source: "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and
Memory-Efficient Language Generation", arXiv 2512.20687v1 (Dec 2025), read
in full.

- **Vertical scanning instead of horizontal**: a hierarchy of latent streams
  at multiple resolutions (chunk lengths C_l, e.g. 2 levels of 4).
- **Bottom-up encoder**: a chunker (concat + projection) aggregates C_l
  tokens into one chunk unit, then a causal transformer *context encoder*
  runs over the (much shorter) chunk sequence.
- **Top-down decoder**: a *context converter* (1-D conv) expands the previous
  coarse latent into R_l conditioning vectors, then a *local causal decoder*
  reconstructs the C_l fine tokens, with attention strictly bounded to
  R_l + C_l - 1 positions (independent of the global length T).
- **Three losses**: next-token, recursive reconstruction (decoder output vs
  encoder input at every level), next-context (coarse states must be
  predictable from their prefix).
- **Why it wins**: global KV cache grows as sum_l T / C_<=l instead of T,
  and global KV reads amortize over chunks / C_<=l. Reported (paper Table 1):
  8.9x-10.8x less KV memory, 41x-45x more throughput, throughput-per-memory
  103x, at the price of perplexity 22.38 -> 29.91 (600M) and 19.68 -> 23.79
  (1.2B) on Wikitext. Honest reading: huge memory win, real quality cost at
  equal params - the trade-off is the point, not a free lunch.

## Common thread

DeepSeek (MLA), MiniMax (lightning), PHOTON (hierarchy) all attack the same
bottleneck from different angles: **the KV cache and its memory traffic at
decode time**. SpearVM has no KV cache at all today (MiniGPT recomputes the
whole prefix at every step), so any of these is a real step up, and they are
combinable: a hierarchy of chunks (PHOTON) whose global levels use
linear attention (MiniMax) with MLA-compressed KV (DeepSeek) is a coherent,
novel stack - and each layer of it can be measured on a char LM on CPU.
