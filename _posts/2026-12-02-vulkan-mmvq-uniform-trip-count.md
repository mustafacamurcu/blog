---
layout: post
title: "How uneven loop counts split warps in llama.cpp's Vulkan mat-vec kernel"
date: 2026-12-02 12:00:00 +0000
description: "Why some quant types ran up to 2.4× slower than CUDA in mat-vec, and a uniform loop count that fixes it."
thumbnail: /assets/img/mmvq-subgroup-split.svg
image: /assets/img/og/mmvq-subgroup-split.png
---

*llama.cpp Vulkan backend, RTX 3060. Follow-up to [the IQ1 grid-table fix]({{ site.baseurl }}{% post_url 2026-11-21-vulkan-iq1-grid-tables %}). Open as [PR #33488](https://github.com/ggml-org/llama.cpp/pull/33488).*

**TL;DR:** In llama.cpp's quantized mat-vec shader for Vulkan, each lane computed its own loop count. When a row's length isn't a multiple of the warp's stride, lanes in one warp take different unrolled paths, and the warp runs both, one after the other. Giving every lane the same count plus one guarded partial pass makes the affected kernels up to 2.1× faster and token generation 12–14% faster on three of the models I tested, with bit-identical output.

## What I noticed

While measuring [the grid-table fix]({{ site.baseurl }}{% post_url 2026-11-21-vulkan-iq1-grid-tables %}), I kept a list of shapes where Vulkan still trailed CUDA. The type with the biggest gap, IQ4_XS, was **1.3–2.4× slower than CUDA** on some FFN shapes, for example Qwen2.5 7B's gate/up projection (18944 × 3584). Other shapes, such as Llama 3.1 8B's 14336 × 4096, were fine.

## Investigation

1\. I swept model shapes and quant types to see which ones were slow. The shapes where the row length *k* is **not a multiple of the warp's stride** (32 lanes × the elements one lane handles per iteration) suffered the most.

Qwen2.5 7B's 18944 × 3584: ***k* isn't a multiple of 1024.** Slow.<br>
Llama 3.1 8B's 14336 × 4096: ***k* is a multiple of 1024.** Not slow.

2\. Looking into how `mul_mat_vecq.comp` works, I saw that each lane computes its own iteration count. When *k* doesn't divide evenly, some lanes get one more iteration than others. The loop is unrolled into a 4× block, then 2× and 1× remainders, so lanes with 4 iterations and lanes with 3 take **different code paths**. A warp executes in lockstep, so it runs both paths one after the other, with the other lanes masked off each time. Hence, we found the cause for our slowdown: **serialization within warps**.

<figure>
  <img src="{{ '/assets/img/mmvq-subgroup-split.svg' | relative_url }}" alt="Why uneven trip counts cost time">
  <figcaption>Why uneven trip counts cost time: the warp runs the 4× path and the 2× + 1× path one after the other. With one trip count, all lanes share a path and only the last partial pass is guarded.</figcaption>
</figure>

3\. To confirm it, I built a version where every lane uses the same count. It made the IQ4_XS kernel on Qwen2.5 7B's 18944 × 3584 **1.58× faster** (271 → 171 µs). But Llama 3.1 8B's down projection (4096 × 14336), which doesn't split, got slower. To find out why, I built test versions that changed one piece at a time and timed them on that shape against the code before the change:

| Version | Down projection, 4096 × 14336 (IQ4_XS kernel speedup) |
|---|---|
| Same count for all lanes, every lane runs the tail | 0.88× |
| Same, with 2× unroll instead of 4× | 0.90× |
| Master's per-lane count, every lane runs the tail | 0.81× |
| **Same count for all lanes, tail only where columns remain (final)** | **0.99×** |

Running the tail on every lane is what cost time on the down projection, and the unroll factor made no difference. With the tail limited to the lanes that still have columns left, the slowdown is gone and the split shape keeps its gain (1.56×).

## The fix

The change is +7 / −3 lines in one shader. Every lane runs the same number of full passes, and the leftover columns are one guarded partial pass at the end, run only by the lanes that still have columns left.

**Gains**

- Fixes the cause (diverging trip counts) without changing what each lane computes. Each lane still processes the same columns in the same order, so **results are bit-identical**: per-tensor dumps and 64-token greedy output match master on three models.
- No regressions beyond noise: the shapes that don't gain measure 0.99–1.01×.
- Same register count per pipeline.

**Cost**

- Shader binaries grow 9–13% (one more inlined iteration). Halving the unroll didn't change timings, so it doesn't matter in practice.
- The gain depends on the model's shapes. Models whose dimensions divide evenly see nothing.

## Results

<figure>
  <img src="{{ '/assets/img/mmvq-kernel-speedup.svg' | relative_url }}" alt="Kernel speedup per shape, PR vs master, quantized mat-vec path forced (median of 4 rounds). † k is a multiple of the warp stride here, so these two don&#x27;t split; the gain is not explained yet.">
  <figcaption>Kernel speedup per shape, PR vs master, quantized mat-vec path forced (median of 4 rounds). † k is a multiple of the warp stride here, so these two don't split; the gain is not explained yet.</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/img/mmvq-e2e.svg' | relative_url }}" alt="Token generation change per model, PR vs master, default kernel selection. Raw t/s in the addendum.">
  <figcaption>Token generation change per model, PR vs master, default kernel selection. Raw t/s in the addendum.</figcaption>
</figure>

End to end, the gains show up where the affected shapes carry most of the token time: **+12.5% on Gemma 3 12B Q3_K_M, +13.1% on Qwen2.5 7B IQ1_S and +13.6% on Gemma 3 12B IQ1_S**. The IQ4_XS models gain about 3%, which is within run-to-run noise for Qwen2.5 7B. On NVIDIA, IQ4_XS and most K-quants use this kernel only when k > 4096, so only their FFN down projection is affected. Control models stay within noise.

With the quantized path forced for every shape, Qwen2.5 7B IQ4_XS was 20% slower than the default on master; with the fix it is about 3% faster than master's default. That should make it possible to drop the k ≤ 4096 cutoff on NVIDIA, which I plan as a follow-up PR.

## Addendum: raw numbers
{: .appendix-start}

End to end (`llama-bench` tg128, `-fa 1`, mean t/s, master `e5cd6e34b` vs PR). Right half: quantized mat-vec forced for all shapes.

| Model | Master | PR | Change | Master, forced | PR, forced | Change |
|---|---|---|---|---|---|---|
| Gemma 3 12B Q3_K_M | 28.62 | 32.19 | +12.5% | 28.35 | 32.53 | +14.8% |
| Qwen2.5 7B IQ1_S | 87.53 | 99.03 | +13.1% | 89.07 | 101.71 | +14.2% |
| Gemma 3 12B IQ1_S | 52.10 | 59.18 | +13.6% | 52.31 | 60.49 | +15.6% |
| Qwen2.5 14B IQ4_XS | 28.01 | 28.88 | +3.1% | 27.86 | 28.77 | +3.3% |
| Qwen2.5 7B IQ4_XS | 50.06 | 51.91 | +3.7% | 40.17 | 51.48 | +28.1% |
| Gemma 3 12B Q4_K_M | 32.07 | 32.07 | 0.0% | 33.82 | 36.78 | +8.8% |
| Llama 3.1 8B Q4_K_M (control) | 52.23 | 52.84 | +1.2% | 58.90 | 59.98 | +1.8% |
| Llama 3.1 8B IQ4_XS (control) | 48.45 | 48.41 | −0.1% | 51.63 | 51.22 | −0.8% |
| Qwen2.5 7B Q4_K_M (control) | 55.42 | 55.62 | +0.4% | 63.66 | 63.37 | −0.5% |
| Qwen3 4B Q4_K_M (control) | 84.53 | 84.33 | −0.2% | 90.66 | 91.65 | +1.1% |
| OLMoE 1B-7B Q4_K_M (control) | 156.11 | 160.13 | +2.6% | 178.63 | 176.76 | −1.0% |

Round-to-round spread per model was 0.2–1.1%, except Llama 3.1 8B Q4_K_M (6.4%), Qwen2.5 7B IQ4_XS (7.4%) and OLMoE (5.0%).

Kernel (`test-backend-ops perf`, MUL_MAT, quantized mat-vec forced, µs per call, median of 4 rounds):

| Shape (m × k, n) | Type | Master | PR | Speedup |
|---|---|---|---|---|
| 18944 × 3584, 1 | IQ4_XS | 276.81 | 176.74 | 1.57× |
| 18944 × 3584, 1 | IQ1_S | 113.20 | 81.56 | 1.39× |
| 18944 × 3584, 1 | IQ1_M | 134.77 | 87.91 | 1.53× |
| 18944 × 3584, 4 | IQ4_XS | 439.77 | 306.93 | 1.43× |
| 18944 × 3584, 4 | IQ1_M | 392.94 | 183.53 | 2.14× |
| 15360 × 3840, 1 | IQ4_XS | 226.46 | 146.16 | 1.55× |
| 15360 × 3840, 1 | Q3_K | 198.18 | 157.81 | 1.26× |
| 21504 × 5376, 1 | Q5_K | 278.80 | 257.14 | 1.08× |
| 4096 × 14336, 1 | IQ1_S | 55.42 | 48.15 | 1.15× |
| 4096 × 14336, 1 | IQ1_M | 70.38 | 65.18 | 1.08× |

The other 13 shapes in the set, with and without the split, measure 0.99–1.01×.
