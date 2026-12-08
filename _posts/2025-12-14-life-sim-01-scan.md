---
layout: post
title: "Stream Compaction with a Prefix Scan"
date: 2025-12-14 12:00:00 +0000
description: "Stream compaction with a Blelloch prefix scan replaces a one-thread loop and runs 230× faster at 16,000 agents, with a free list that needs no atomics."
thumbnail: /assets/img/v2-01-post-01-contested.png
image: /assets/img/v2-01-post-01-contested.png
---

*stream compaction · exclusive prefix scan (Blelloch) · multi-level scan · atomic races · indirect dispatch · GPU-resident state · timestamp queries*

## Life Sim

I am building a world where agents with tiny brains look for food, eat, have children and die. Each brain is a small fully connected neural network that turns what the agent senses (food in 8 directions, its own speed and energy) into a turn and a throttle. There is no training. Brains change only through mutation when a child is born, and the ones that find enough food leave more children. I want all of it on the GPU, with as many agents and as many ticks per second as I can get.

It's written in WebGPU (for the simplicity of JS based visuals), with the simulation in WGSL compute kernels. Each tick runs a chain of kernels with one thread per agent (`sense`, `think`, `feed`, `eat`, and the bookkeeping this post is about). All the state stays in GPU buffers and the renderer draws straight from them, so the CPU only records command buffers.

I am using this toy project to practice GPU techniques commonly used today. Life Sim is a good playground because there's irregular memory access, many threads fighting over the same data, a working set that changes size every tick, and a neighbor search. Many areas GPU kernels struggle parallelizing naively. I will write a series of posts, each one focusing on a few techniques. I will also include how I spotted the need for the given technique and what the benchmarks look like before and after it is applied.

<figure>
  <img src="{{ '/assets/img/v2-01-post-01-contested.png' | relative_url }}" alt="4,000 agents around four clusters of food. Agents turn orange as they eat more.">
  <figcaption>4,000 agents around four clusters of food. Agents turn orange as they eat more.</figcaption>
</figure>

## Measurements

All numbers are from an RTX 3060 in Chrome (D3D12). The benchmark page runs 64 ticks per submit with the population pinned, and reads per-kernel GPU time from timestamp queries. There are three scenarios. In spread, agents and food are placed evenly. In crowd, agents are packed into a few dense clusters. In contested, many agents surround a few food spots. Each runs at 1,000, 4,000 and 16,000 agents.

## The Cycle of Life and Death

Agents die when they run out of energy and multiply when they have enough, so every tick some agents disappear and some appear, anywhere in the array. In the initial naive implementation, a kernel with a single thread walks through the entire array, keeping a rolling count of how many died and multiplied in this tick, and then copying each agent to where they should go in the next double-buffered array. It never leaves the GPU, but it costs 0.4 to 0.5 µs per agent, and 7.7 ms per tick at 16,000 agents. This is serial work, and slow. A parallelized prefix scan and stream compaction should be much faster.

## Blelloch Scan

The goal of our `reap` kernel is to find where each agent should land in the dense array for the next tick. An Exclusive Scan is the perfect solution. Survivor `i` goes to `scan.x[i]`, so survivors keep their order and leave no holes. The child of agent `i` goes to `S + scan.y[i]`, where `S` is the total number of survivors, so children come after all survivors. The agent array is double-buffered, read from one buffer and written to the other.

<figure>
  <img src="{{ '/assets/img/v2-01-compaction.svg' | relative_url }}" alt="Compaction with an exclusive scan. Every write position is known before anyone writes.">
  <figcaption>Compaction with an exclusive scan. Every write position is known before anyone writes.</figcaption>
</figure>

Inside a workgroup, the scan is Blelloch's work-efficient version in shared memory. Each of 256 threads loads one value. The up-sweep adds pairs, then pairs of pairs, until the last slot holds the block total. The down-sweep clears that slot and pushes partial sums back down the tree. Each sweep is 8 steps with a barrier between them, about 2 × 256 additions in total, the same order of work as the serial loop.

```wgsl
// up-sweep: partial sums up a binary tree
var off = 1u;
for (var d = 128u; d > 0u; d = d >> 1u) {
  workgroupBarrier();
  if (t < d) {
    let l = off * (2u * t + 1u) - 1u;
    let r = off * (2u * t + 2u) - 1u;
    tree[r] = tree[r] + tree[l];
  }
  off = off << 1u;
}
workgroupBarrier();
if (t == 0u) { tree[255u] = vec2u(0u); }
// down-sweep: turn the tree into an exclusive scan
for (var d = 1u; d < 256u; d = d << 1u) {
  off = off >> 1u;
  workgroupBarrier();
  if (t < d) {
    let l = off * (2u * t + 1u) - 1u;
    let r = off * (2u * t + 2u) - 1u;
    let x = tree[l];
    tree[l] = tree[r];
    tree[r] = tree[r] + x;
  }
}
```

A workgroup only sees its own shared memory, so larger inputs are scanned in levels. Level 0 scans blocks of 256 agents and writes each block's total to level 1. Level 1 scans those totals the same way, and so on until one value is left, which is (S, B). Two levels cover 65,536 agents and three cover 16 million.

## The free list without atomics

Brains live in a separate array, and each agent stores the index of its brain. A brain is 968 bytes, so compaction moves only the small agent structs and leaves the brains where they are. When an agent dies, its brain slot is free and a future child should reuse it. A free list keeps track of those slots. Each dying agent appends its slot to the list, which raises the question of where in the list it writes. An atomic counter is one answer, but a multi-step atomic like we would need here is not thread-safe. It races with the children taking slots in the same kernel. The exclusive scan already counts how many agents before each one died, so every dying agent knows its exact position in the list and writes there without atomics.

```wgsl
let f = fate(a);
let ex = prefix(i);                       // (survivors before i, children before i)
let total = scan[TOP];                    // (S, B)
if (f.x == 0u) {
  lists[st(ST_FREE) + (i - ex.x)] = a.brain;   // push, no atomic
  return;
}
let child = f.y == 1u && total.x + ex.y < P.cap;
next[ex.x] = a;
if (child) { lists[P.cap + ex.y] = ex.x; }    // birth reads its parent from here
```

## Keeping the CPU out

A tick is now `sense, think, feed, eat, scan (2 levels), reap, finalize, birth`. The population size lives in a GPU state buffer. `finalize` is a single thread that reads the scan totals and writes the new population size, the new free-list length, and the indirect arguments for the next dispatches. Every per-agent dispatch is a `dispatchWorkgroupsIndirect` and the draw is a `drawIndirect`, so the CPU records thousands of ticks without knowing how many agents exist.

WebGPU doesn't let a buffer be the indirect-argument buffer of a dispatch and a writable storage binding of that same dispatch. So `finalize` gets its own bind group with the indirect buffer, and no other kernel binds it.

## Correctness

- The scan matches a CPU prefix sum at 13 sizes from 1 to 1,048,576, picked for the edges. These include 256, 257, 65,536 and 65,537, where a third level starts.
- One tick of compaction in each scenario keeps survivors in order with their data unchanged, puts children after them, and with mutation off gives each child an exact copy of its parent's brain.
- Over 5,000 ticks, checked every 250 ticks, the live slots plus the free list contain every slot exactly once.
- The scan version and the one-thread version give identical worlds after 3,000 ticks, word for word.

## Performance

| spread | 1,000 agents | 4,000 agents | 16,000 agents |
|---|---|---|---|
| Compaction, `scan` + `reap` | **15 µs** | **19 µs** | **34 µs** |
| Compaction, one thread | 361 µs | 1,641 µs | 7,708 µs |
| Ticks/s, scan | **2,431** | **2,307** | **897** |
| Ticks/s, one thread | 1,299 | 462 | 110 |
| Ticks/s, CPU readback | 297 | 286 | 290 |

The scan is 24× faster than the serial loop at 1,000 agents and 230× faster at 16,000, and it grows very little with the population. `scan`, `reap`, `finalize` and `birth` together take 21, 30 and 44 µs per tick at 1,000, 4,000 and 16,000 agents.

The brain kernel got slower too, going from 293 to 597 µs while doing the same math. The cause is how a warp reads its brains. With a fixed population, agent i used brain i, so the 32 threads of a warp read 32 neighbouring brains, and their loads land on neighbouring memory. Now agents keep their brain slot while compaction moves them around the array. After a few thousand ticks of deaths and births, the 32 agents in a warp point at brains scattered across the whole buffer. A single load instruction in the warp then touches 32 unrelated memory locations instead of a few contiguous ones. To isolate this, I ran the brain kernel on a fresh world where every agent still has brain i, which took 374 µs. Then I gave the same agents the same brains in shuffled slots and changed nothing else, which took 587 µs. That's about 210 µs from where the brains sit in memory alone. We will improve that in [a later post]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}).

## Next

Every agent still checks every food spot. Next, we will sort agents and food into a grid with a counting sort, built from the same scan, so each agent only looks at its neighbourhood.

---

[Next: Uniform Grid with a Counting Sort]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}) →
