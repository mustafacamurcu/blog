---
layout: post
title: "40 Times Faster"
date: 2026-09-13 12:00:00 +0000
description: "How a WebGPU life sim got 38× faster, and the techniques behind each step."
thumbnail: /assets/img/v2-10-staircase.svg
image: /assets/img/og/v2-10-staircase.png
---

*prefix scan · counting sort · histograms · memory coalescing · warp divergence · same-address atomics · async readback · quantization*

Over this series I took a WebGPU life sim from 110 to 4,149 ticks per second at 16,000 agents, 38× faster, while making every agent's brain twice as wide. With 64,000 agents fighting over food, it went from 24 to 191 ticks per second. Everything ran on an RTX 3060 in Chrome.

<figure>
  <img src="{{ '/assets/img/v2-10-staircase.svg' | relative_url }}" alt="Ticks per second at 16,000 agents with food spread out, after each change in the series. Blue steps are speedups. Orange steps are features added along the way, each of which made a tick do more work. The numbers come from each post's own table.">
  <figcaption>Ticks per second at 16,000 agents with food spread out, after each change in the series. Blue steps are speedups. Orange steps are features added along the way, each of which made a tick do more work. The numbers come from each post's own table.</figcaption>
</figure>

Each tick, every agent senses its neighbors and the food around it, runs a small neural network, moves, eats, and may reproduce or die. None of that is unusual GPU work. The speedups came from a handful of standard techniques, and this post walks through them, what each one fixed and what it bought.

## Turn Serial Work into a Scan

Births and deaths change the population every tick, so the agent array has to be compacted and new agents given free slots. The first version did this with one thread walking the whole array, 7.7 ms at 16,000 agents. [A parallel prefix scan]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}) gives every surviving agent its new position at once, and the same scan hands out free slots without atomics. Compaction dropped to 34 µs, **230×** faster.

The same post kept the population count on the GPU. Instead of reading it back to size the next dispatch, each kernel launches with an indirect dispatch whose size the GPU wrote itself. That removed a CPU round trip from every tick and took the sim from 290 to 897 ticks per second, **3.1×**.

## Avoid Unnecessary Work

`sense` started out checking every pair of agents. [A uniform grid built with a counting sort]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}) puts agents into cells, so each agent only looks at nearby cells. `sense` went from 4.5 ms to 190 µs, **24×**.

The cell size came from convenience, 64 units. But an agent only feels neighbors within 40 units, so most of a 3 × 3 block of 64-unit cells is wasted checks. [Smaller cells]({{ site.baseurl }}{% post_url 2026-07-19-life-sim-08-cells %}) fit the search circle more tightly, at the cost of more cells to scan, which needed a multi-level reduce-then-scan. 8-unit cells made contested at 64,000 agents **1.75×** faster.

## Approximate When Exact Isn't Needed

When several agents reach the same food, the closest should eat first. Ranking every claimant exactly took 4.8 ms in contested. [A distance histogram per food spot]({{ site.baseurl }}{% post_url 2026-02-15-life-sim-03-feed %}) answers the only question that matters, how much food the closer claimants take. Each claim is one `atomicAdd` into a 1-unit distance bin, and each claimant then sums the bins closer than its own. Eating dropped to 21 µs, **229×**, and the result became deterministic.

## Lay Data Out for the Warp

`think` reads every agent's weights each tick, so it's a memory problem, not a math problem. [Loading the weights as vec4]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}) made it **3.9×** faster. Interleaving the weights by slot and ordering threads by slot, so that a warp reads one contiguous block, gave another **2.5×**, from 6% to 67% of the card's bandwidth.

`sense` had the same problem in a different shape. Threads ran in array order, so neighbors in a warp walked unrelated cells and diverged. [Running threads in grid order]({{ site.baseurl }}{% post_url 2026-04-19-life-sim-05-order %}) puts a warp's agents in the same cells, **2.8×** faster in contested, and reading each row of cells as one range gave another **1.4×**.

## Avoid Contention

Every small kernel began with an `atomicLoad` of the same word, the population count. On this GPU, thousands of atomic loads of one address serialize. [Loading the word once per workgroup]({{ site.baseurl }}{% post_url 2026-05-17-life-sim-06-state %}) and sharing it through workgroup memory made the small kernels **2×** faster and the whole tick 22% faster.

## Keep the GPU Busy

The sim reads stats back to show them live. Waiting for each readback left the GPU idle between frames. [A ring of staging buffers]({{ site.baseurl }}{% post_url 2026-06-14-life-sim-07-readback %}) lets the next frame start while the last one's results are still on their way, 3,595 ticks per second instead of 1,827, **2×**.

## Move Fewer Bytes

Once `think` was near the card's bandwidth, the only way to go faster was to read less. [f16 weights]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}) made it **1.5×** faster, and [int8 weights]({{ site.baseurl }}{% post_url 2026-08-16-life-sim-09-int8 %}), multiplied four at a time with `dot4I8Packed`, gave another **1.6×** at 64,000 agents.

## Wins

<figure>
  <img src="{{ '/assets/img/v2-10-breakdown.svg' | relative_url }}" alt="Where a tick's time goes at 16,000 agents with food spread out, in the first and last versions. The first was almost all compaction on one thread. In the last, `sense` is the largest part, and the whole tick fits in 241 µs.">
  <figcaption>Where a tick's time goes at 16,000 agents with food spread out, in the first and last versions. The first was almost all compaction on one thread. In the last, `sense` is the largest part, and the whole tick fits in 241 µs.</figcaption>
</figure>

| change | before | after | speedup |
|---|---|---|---|
| prefix scan compaction | 7.7 ms | 34 µs | 230× |
| population on the GPU | 290 ticks/s | 897 ticks/s | 3.1× |
| uniform grid (`sense`) | 4.5 ms | 190 µs | 24× |
| distance histogram (eating, contested) | 4.8 ms | 21 µs | 229× |
| vec4 weights (`think`) | 818 µs | 208 µs | 3.9× |
| slot-interleaved weights (`think`) | 208 µs | 82 µs | 2.5× |
| f16 weights (`think`) | 82 µs | 53 µs | 1.5× |
| grid-order threads (`sense`, contested) | 5.3 ms | 1.9 ms | 2.8× |
| state word per workgroup (small kernels) | | | 2× |
| staging-buffer ring | 1,827 ticks/s | 3,595 ticks/s | 2× |
| 8-unit cells (contested, 64k) | 109 ticks/s | 191 ticks/s | 1.75× |
| int8 weights (`think`, 64k) | 304 µs | 195 µs | 1.6× |

At 16,000 agents with food spread out, the sim went from 110 to 4,149 ticks per second, **38×**. At 64,000 agents in contested, from 24 to 191, **8×**.
