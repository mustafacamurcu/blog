---
layout: post
title: "Brains Are a Memory Problem"
date: 2026-03-15 12:00:00 +0000
description: "The brain kernel was memory-bound at 6% of bandwidth. Vector loads, interleaved weights, slot-ordered threads and f16 storage make it 15× faster."
thumbnail: /assets/img/v2-04-layout.svg
image: /assets/img/og/v2-04-layout.png
---

*arithmetic intensity · memory-bound kernels · vectorized loads · structure of arrays · coalescing · thread-to-data mapping · f16 storage*

## The Brain Kernel

At 16,000 agents a tick takes 1,108 µs on the GPU, and 818 µs of it is `think`. It runs one thread per agent, and each thread evaluates that agent's brain, a small fully connected network with 15 inputs, 16 hidden neurons and 2 outputs. That's 290 weights, 1,160 bytes per brain, stored one brain after another.

```wgsl
let b = a.brain * BRAIN;
for (var k = 0u; k < H; k++) {
  var acc = brains[b + IN * H + k];                        // bias
  for (var m = 0u; m < IN; m++) { acc += brains[b + k * IN + m] * x[m]; }
  h[k] = tanh(acc);
}
```

## Bandwidth, Not Math

The brain does one multiply and one add per weight, 580 floating-point operations for 1,160 bytes, so 0.5 operations per byte. The RTX 3060 does 12.7 TFLOPS against 360 GB/s of memory bandwidth, about 35 operations per byte. This kernel is far on the memory side of that line, and its speed is set by how fast the weights come in, not by the math.

So I measured how fast they come in. 16,000 brains are 18.6 MB, and reading them in 818 µs is 23 GB/s, 6% of what the card can do. The math isn't the problem, and the bandwidth isn't used. The problem is how the loads are shaped.

[The first post]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}) in this series already found one cause. A warp of 32 threads runs 32 agents, and since compaction moves agents but not their brains, those 32 brains are scattered across the buffer. Each load instruction of the warp touches 32 unrelated places. But even with brains in perfect order, a warp reading 32 brains laid out one after another loads 4 bytes from each of 32 addresses 1,160 bytes apart. That's 32 different cache lines for 128 useful bytes, on every load.

I tried three changes, one at a time, and measured each on its own.

## Vector Loads

The weights are now stored in groups of 4 as `vec4f` "genes", and each hidden neuron is 4 dot products of a gene with 4 inputs. The 15 inputs are padded to 16 with a zero, so a brain is 77 genes, 1,232 bytes.

```wgsl
for (var c = 0u; c < 4u; c++) {
  let k = 4u * q + c;
  v[c] = tanh(bias[c] + dot(gload(sl, 4u * k), x[0]) + dot(gload(sl, 4u * k + 1u), x[1])
                      + dot(gload(sl, 4u * k + 2u), x[2]) + dot(gload(sl, 4u * k + 3u), x[3]));
}
```

With nothing else changed, `think` goes from 818 to 208 µs. One load now moves 16 bytes where it moved 4, so the kernel issues a quarter of the load instructions for the same bytes. The warp still touches 32 scattered cache lines per load, but uses 4× more of each.

## Interleaving the Brains

A warp runs its 32 threads in lockstep, so all of them want the same gene at the same time, gene 0 of 32 brains, then gene 1, and so on. If gene `w` of every brain is stored together, at `w * capacity + slot`, the warp's 32 loads can be one contiguous block of 512 bytes.

```wgsl
fn gw(slot: u32, w: u32) -> u32 { if (SOA) { return w * P.cap + slot; } return slot * GW + w; }
```

That only works if the 32 threads handle 32 consecutive slots, and they don't. Children take whatever slot the free list hands them, so thread `i`'s agent can own any slot. With the brains interleaved and the threads still in agent order, `think` got slower, 208 to 247 µs. The 32 loads still go to 32 random places, and now one thread's genes are 256 KB apart instead of side by side, so it doesn't reuse a cache line either.

<figure>
  <img src="{{ '/assets/img/v2-04-layout.svg' | relative_url }}" alt="Which genes 8 threads read at the same time. Only interleaving with threads in slot order makes them one block.">
  <figcaption>Which genes 8 threads read at the same time. Only interleaving with threads in slot order makes them one block.</figcaption>
</figure>

## Slot Order

The fix is to change which thread runs which brain. Thread `j` now handles brain slot `j` and looks up the agent that owns it. The `sense` kernel already runs per agent, so it writes an owner table, `owner[agent.brain] = i`. A free slot keeps a stale entry from its last owner, and the brain kernel rejects it by checking that the agent still owns slot `j`.

```wgsl
fn thinkSlots(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  if (j >= P.cap) { return; }
  let i = lists[owner() + j];
  // a free slot's entry is stale: it points at an agent that has another brain now
  if (i >= st(ST_N) || agents[i].brain != j) { return; }
  thinkAgent(i);
}
```

With that, `think` takes 82 µs. It reads 19.7 MB of genes at 241 GB/s, 67% of the card's bandwidth. The owner table isn't free. Writing it makes `sense` 29 µs slower at 16,000 agents (186 to 215 µs, measured by taking the write out), against the 126 µs it saves in `think`.

The agent reads are now the scattered ones, since thread `j`'s agent can be anywhere in the agent array. But an agent is 48 bytes and its senses 44, against 1,232 bytes of genes, so it's the right side to give up.

## Half-Precision Genes

If the kernel is limited by bytes, fewer bytes per weight should help directly. With WebGPU's `shader-f16` feature, a gene can be a `vec4<f16>`, 8 bytes instead of 16. The kernel converts each gene to f32 as it loads it, so the arithmetic stays in f32 and only the storage changes. A brain is now 616 bytes, and `think` takes 53 µs.

That's 1.5× faster for half the bytes, not 2×. The genes are read at 185 GB/s, 51% of the bandwidth. With half as many gene bytes, the rest of what each thread reads and writes (the agent, 48 bytes each way, its 44 bytes of senses, the owner entry) is a bigger share of the total.

f16 has an 11-bit mantissa, about 3 significant digits. That's enough for weights that start within ±0.7 and mutate by steps with a standard deviation of 0.2.

## Correctness

- The same world run for 500 ticks with brains one after another in agent order, interleaved in agent order, and interleaved in slot order ends identical, every word of every agent, with f32 genes and with f16 genes. Each thread does the same arithmetic in the same order whichever way the brains are stored, so this is exact.
- For 4,000 agents, the turn and speed after one `think` match a CPU forward pass that decodes the same f16 genes, to within 1e-5.
- The earlier checks still pass, including the one that a child gets an exact gene-by-gene copy of its parent's brain when mutation is off.

## Performance

<figure>
  <img src="{{ '/assets/img/v2-04-think.svg' | relative_url }}" alt="The brain kernel after each change, 16,000 agents, spread scenario.">
  <figcaption>The brain kernel after each change, 16,000 agents, spread scenario.</figcaption>
</figure>

| brain kernel, 16,000 agents | `think` | genes read at | ticks/s |
|---|---|---|---|
| scalar, one brain after another | 818 µs | 23 GB/s | 901 |
| vec4 genes | 208 µs | 95 GB/s | 1,872 |
| vec4, interleaved, agent order | 247 µs | 80 GB/s | 1,734 |
| vec4, interleaved, slot order | 82 µs | 241 GB/s | 2,441 |
| f16, interleaved, slot order | **53 µs** | 185 GB/s | **2,638** |

The brain kernel is 15× faster, and a tick at 16,000 agents runs 2.9× faster, from 901 to 2,638 ticks per second.

With the brain this cheap, I made it twice as wide, 32 hidden neurons instead of 16 (1,224 bytes in f16). The wider brain takes 77 µs at 255 GB/s and runs at 2,488 ticks per second, still 2.8× faster than the narrow brain did before. At 1,000 agents it's 9% slower than before. There are too few threads to keep the memory busy, so the time is set by how long one thread takes, and the wide brain takes 3× as long per thread (21.5 against 7.2 µs).

## Next

At 16,000 agents the brain is now 77 of the 400 µs of a tick, and `sense` is 223. In contested, `sense` is 5.2 ms of a 5.4 ms tick. Next, we go back to the neighbor search and the warp divergence suspected in [the grid post]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}).

---

← [Previous: Closest First with a Distance Histogram]({{ site.baseurl }}{% post_url 2026-02-15-life-sim-03-feed %})<br>
[Next: Neighbor Search in Grid Order]({{ site.baseurl }}{% post_url 2026-04-19-life-sim-05-order %}) →
