---
layout: post
title: "Doubling IQ1 token generation speed in llama.cpp's Vulkan backend"
date: 2026-11-21 12:00:00 +0000
description: "Why IQ1 token generation on llama.cpp's Vulkan backend ran at half of CUDA's speed, and the fix."
thumbnail: /assets/img/iq1-isolation.svg
image: /assets/img/og/iq1-isolation.png
---

*llama.cpp Vulkan backend, RTX 3060. Fix merged in [PR #32915](https://github.com/ggml-org/llama.cpp/pull/32915).*

**TL;DR:** On an RTX 3060, IQ1_S token generation on Vulkan ran at half the speed of CUDA. Every workgroup of the IQ1/IQ2/IQ3 mat-vec shaders copied a lookup table out of a GLSL constant array, and on NVIDIA those per-lane constant reads are serialized. Copying the table from a storage buffer instead brought Qwen2.5 7B IQ1_S level with CUDA (+109%), with even larger gains on MoE models, and no regression for other quant models.

## What I noticed

I was comparing llama.cpp's Vulkan and CUDA backends on the same RTX 3060. On common quants (Q4_0, Q4_K_M) Vulkan trailed CUDA by **a few percent to about 1.6×**, depending on the test. An especially significant slowdown was for Qwen2.5 7B IQ1_S, where **CUDA generated tokens 2.1× as fast as Vulkan.** A natural next step was to look into the heaviest parts.

## Investigation

1\. Using Qwen2.5 7B IQ1_S as the test model, I timed each op, using Vulkan's **per-op performance logger** and an Nsight Systems kernel summary for CUDA. Almost all of the extra time was spent in the **quantized matrix-vector kernel** (mul_mat_vecq.comp).

2\. I reproduced that kernel in `test-backend-ops` at real model shapes and varied the row length *k*. CUDA's time grew roughly in proportion to *k*, as you'd expect. Vulkan's was dominated by a constant of about 260 µs, paid before any of the work that grows with *k*. That pointed to a large **fixed cost per workgroup** rather than slow math.

<figure>
  <img src="{{ '/assets/img/iq1-time-vs-k.svg' | relative_url }}" alt="Kernel time against row length k for the IQ1_S mat-vec (m = 18944). CUDA scales with k; Vulkan before the fix starts high and grows slowly. Values in the addendum.">
  <figcaption>Kernel time against row length k for the IQ1_S mat-vec (m = 18944). CUDA scales with k; Vulkan before the fix starts high and grows slowly. Values in the addendum.</figcaption>
</figure>

3\. Nsight Systems GPU metrics for the same kernel showed Vulkan with half the warps in flight (20 vs 40), half the instruction issue rate (21% vs 41%) and a third of the DRAM traffic (17% vs 47%). So the kernel wasn't limited by memory bandwidth either. Its warps were stalled.

4\. The IQ1/IQ2/IQ3 shaders start every workgroup by copying a lookup table (the quantization "grid", up to 12 KB) from a GLSL constant array into shared memory. I ran two debug builds to isolate the problem:

- Stop the kernel right after the table copy: **207 µs of the 249 µs** remained. So most of the time goes to the copy, not the computation.
- Same copy, but make every lane read the same constant address: **6.7 µs**. Aha! We found the culprit. The non-uniform read is not being parallelized, the slowdown when reading consecutive memory points to a serialized read.

<figure>
  <img src="{{ '/assets/img/iq1-isolation.svg' | relative_url }}" alt="Debug builds at 18944 × 3584">
  <figcaption>Debug builds at 18944 × 3584: stopping after the table copy keeps most of the time; making the constant reads uniform removes it.</figcaption>
</figure>

## Why are these reads serialized?

On NVIDIA, constant memory is fast when all lanes of a warp read the same address. That's how constant memory is meant to be used. When they read different addresses, the reads are serialized ("LDC divergence"). In the table copy, every lane reads a different index by design. IQ1 does 96 of these divergent serialized reads per lane, and every workgroup repeats the copy.

<figure>
  <img src="{{ '/assets/img/iq1-constant-vs-storage.svg' | relative_url }}" alt="Where the time went">
  <figcaption>Where the time went: divergent constant reads during the per-workgroup table copy, before and after moving the table to a storage buffer.</figcaption>
</figure>

The history explains how it got there. An earlier PR (#10409) moved the 16-entry IQ4_NL table *out* of constant memory for exactly this reason. Later PRs reused the shared-memory pattern for 256–2048-entry tables, still sourcing the copy from constant arrays. The 8 KB IQ1 table was benchmarked at a shape with about one wave of workgroups, where the copy is paid roughly once, so the problem didn't show up.

This probably also explains why it went unnoticed: it is mainly an NVIDIA problem. In the PR review, the Vulkan maintainer saw no gain on AMD or Intel, so they don't have NVIDIA's serialized constant reads. On AMD, a constant-array read where lanes use different indexes most likely becomes an ordinary vector memory load.

## What can we do about it?

| Option | Idea | Result |
|---|---|---|
| More rows per workgroup (2×, 4×) | Fewer workgroups, so fewer copies | Up to 2.75× on some IQ1 shapes, down to **0.29×** on long rows: less parallelism |
| Cap workgroups + grid-stride loop | Each workgroup copies once, then processes several row groups | Up to 3.2× on some shapes, **0.4×** on others; needs per-GPU tuning |
| Read the grid directly from a storage buffer | Skip shared memory entirely | Slower than the copy on most single-token (n = 1) shapes, e.g. 61.6 vs 50.6 µs |
| **Copy from a storage buffer into shared memory** | Same lookups; only the copy's source changes | **1.0–5.5× on IQ1**, neutral elsewhere |

## What should we do about it?

The fix uploads all seven grid tables (29 KB) into one storage buffer once per device. The shaders copy from that buffer with coalesced loads instead of from constant arrays. Everything after the copy is unchanged.

**Gains**

- Removes the fixed cost instead of working around it. No tuning per GPU or shape required.
- Keeps the shared-memory lookup path that #10409 had already validated across NVIDIA, AMD and Intel.
- Minimal surface: the buffer is written into each descriptor set once, when the set is allocated, so the dispatch path doesn't change. Shaders that don't use the tables compile to byte-identical SPIR-V.
- Net code removal: +101 / −998 lines, and the Vulkan DLL shrinks by about 15% (41.3 MB to 35.3 MB) because the tables are no longer embedded in 396 shader variants.

**Cost**

- One extra descriptor binding on every pipeline, plus a 29 KB buffer per device. No real performance cost.

## Results

<figure>
  <img src="{{ '/assets/img/iq1-e2e.svg' | relative_url }}" alt="Token generation speedup (tg128) per model after the fix. Raw t/s in the addendum.">
  <figcaption>Token generation speedup (tg128) per model after the fix. Raw t/s in the addendum.</figcaption>
</figure>

Qwen2.5 7B IQ1_S token generation went up **109%, to within 1% of CUDA** on the same GPU. MoE models gain the most (the OLMoE quants are self-made, for speed measurement only), because each token touches many small expert matrices, and each of those launches its own workgroups with their own copies. Prompt processing and non-IQ quants stay within noise.

## Addendum: raw numbers
{: .appendix-start}

Kernel time, IQ1_S mat-vec, m = 18944 (µs per call, `test-backend-ops perf`):

|  | k = 1024 | k = 3584 | k = 8192 |
|---|---|---|---|
| Vulkan before, full kernel | 283 | 249 | 354 |
| Debug: table copy only | 205 | 207 | 259 |
| Debug: copy with uniform reads | 6.7 | 6.7 | 8.1 |
| CUDA | 34 | 74 | 205 |

End to end (`llama-bench -ngl 99 -fa 1`, tg128 t/s, mean of 2 alternating rounds):

| Model | Before | After | Change |
|---|---|---|---|
| OLMoE 1B-7B IQ1_S (MoE) | 93.4 | 335.4 | +259% |
| Qwen2.5 7B IQ1_S | 48.6 | 101.6 | +109% |
| Gemma 3 12B IQ1_S | 29.0 | 56.4 | +94% |
| Qwen2.5 7B IQ2_M | 42.8 | 60.8 | +42% |
| Llama 3.1 8B IQ2_M | 43.4 | 57.1 | +32% |
| OLMoE 1B-7B IQ3_S (MoE) | 158.6 | 194.5 | +23% |
| Llama 3.1 8B IQ3_M | 52.0 | 52.9 | +1.7% |
| Llama 3.1 8B Q4_K_M (control) | 56.5 | 56.9 | +0.7% |

CUDA on the same GPU, Qwen2.5 7B IQ1_S: 101.1 t/s. Run-to-run noise is about ±3% (control model). The OLMoE IQ quants were made from the Q4_K_M release with an importance matrix, for speed measurements only.
