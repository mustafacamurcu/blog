---
layout: post
title: "Neighbor Search in Grid Order"
date: 2026-04-19 12:00:00 +0000
description: "Running the neighbor search in grid order removes warp divergence, and reading rows of cells as ranges does the rest. Sensing is 3.9× faster in the contested case."
thumbnail: /assets/img/v2-05-order.svg
image: /assets/img/og/v2-05-order.png
---

*warp divergence · thread-to-data mapping · sorted iteration order · range merging · uniform control flow*

## Crowds

With [the brain fixed]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}), `sense` is the biggest kernel. At 16,000 agents it's 223 of 400 µs per tick with food spread out, and over 5 ms of a 5.4 ms tick in contested, where most agents sit in 4 dense clusters around the food. At 64,000 agents in contested, `sense` takes 44 ms and the simulation runs at 24 ticks per second.

[The grid post]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}) left a guess about contested. The grid only made sensing 11% faster there, even though it skips about 3 of every 4 checks. The `sense` kernel runs one thread per agent in array order, and the array isn't sorted by position, so the 32 threads of a warp are 32 agents from anywhere in the world. Each walks its own cells with its own lengths, the warp waits for its longest walk, and its loads go to 32 different places. In contested the walks are long (a cluster of thousands of agents fits in one 3 × 3 block) and the lengths vary a lot between a warp's agents, one sitting in a cluster and the next one at the edge.

## Threads in Grid Order

If the guess is right, giving a warp neighboring agents should fix it. The counting sort already puts agents in cell order, in a 16-byte record with the agent's index. Thread `k` now handles the `k`-th record instead of agent `k`. The threads of a warp are then agents from the same cell, or the next one over. They walk the same cells, the same number of times, and read the same records at the same moment, so a load serves the whole warp.

```wgsl
let k0 = gid.x;
if (k0 >= st(ST_N)) { return; }
let i = lists[aSorted() + 4u * k0 + 2u];   // the k-th agent in cell order
let a = agents[i];
```

The senses are still written to the agent's own index, so nothing after the `sense` kernel changes. Reading `agents[i]` is now scattered, but it's one 48-byte load per thread against thousands of neighbor records.

This is the only change, and it isolates the guess. In contested at 16,000 agents, `sense` goes from 5,272 to 1,850 µs, 2.8× faster. With food spread out it goes from 223 to 156 µs. The guess was right, and divergence was most of the cost in contested.

## Rows as Ranges

The cells are numbered row by row, so in the sorted array the 3 cells of one row of a 3 × 3 block are next to each other. Cells (3, 4), (4, 4) and (5, 4) are one range. The search can read 5 ranges for food and 3 for agents instead of 25 cells and 9 cells, with a second range only where a row wraps around the edge of the world.

```wgsl
// the sorted-array ranges of cells cx0..cx1 of one row: (a0, a1) and, if it wraps, (b0, b1)
fn rowRanges(row: u32, cx0: i32, cx1: i32, starts: u32) -> vec4u {
  let G = i32(GRID);
  let r = starts + row * GRID;
  if (cx1 - cx0 + 1 >= G) { return vec4u(lists[r], lists[r + GRID], 0u, 0u); }
  let x0 = u32((cx0 % G + G) % G);
  let x1 = u32((cx1 % G + G) % G);
  if (x0 <= x1) { return vec4u(lists[r + x0], lists[r + x1 + 1u], 0u, 0u); }
  return vec4u(lists[r + x0], lists[r + GRID], lists[r], lists[r + x1 + 1u]);
}
```

It checks exactly the same agents and food as before. What changes is the loop structure. There are 8 loops instead of 34, fewer start and end loads, and longer runs of records read one after another.

<figure>
  <img src="{{ '/assets/img/v2-05-order.svg' | relative_url }}" alt="Left, in array order the threads of a warp search 4 different blocks. Right, in grid order they search the same one. Bottom, a row of 3 cells is one range of the sorted array.">
  <figcaption>Left, in array order the threads of a warp search 4 different blocks. Right, in grid order they search the same one. Bottom, a row of 3 cells is one range of the sorted array.</figcaption>
</figure>

I also tried exact spans, where each agent reads only the cells its own search radius reaches rather than the whole 5 × 5 or 3 × 3 block. It checks fewer neighbors, but agents in the same cell now get different ranges, so the threads of a warp diverge again. It came out slower than rows in every scenario at 16,000 agents.

## Correctness

- For each scenario, with 4,000 agents after 300 ticks, all 6 combinations (array or grid order, with cells, rows or exact spans) give the same senses as the all-pairs kernel, every value of every agent, and the same food claims. The order in which a thread visits its neighbors doesn't matter, because every comparison breaks ties by index.
- The earlier checks still pass, including two runs from the same seed ending identical.

## Performance

`sense` time per tick, each step against the one before. Warm-up is 2,048 ticks up to 16,000 agents and 512 at 64,000.

| `sense` | spread, 16k | crowd, 16k | contested, 1k | contested, 16k |
|---|---|---|---|---|
| array order, cell by cell | 223 µs | 208 µs | 1,190 µs | 5,272 µs |
| grid order, cell by cell | 156 µs | 146 µs | 739 µs | 1,850 µs |
| grid order, exact spans | 156 µs | 161 µs | 532 µs | 1,988 µs |
| grid order, rows | **150 µs** | **152 µs** | **451 µs** | **1,336 µs** |

In contested at 16,000 agents, going from array order to grid order gives 2.8×, and rows give another 1.4×, 3.9× together. With food spread out both are smaller, because the threads of a warp walk short ranges either way.

| ticks/s | spread, 16k | contested, 16k | spread, 64k | crowd, 64k | contested, 64k |
|---|---|---|---|---|---|
| array order | 2,460 | 188 | 459 | 472 | 24 |
| grid order, rows | **3,059** | **658** | **795** | **763** | **110** |

At 64,000 agents in contested, `sense` goes from 44.3 ms to 9.2 ms per tick, 4.8× faster, and the tick rate goes from 24 to 110 per second. In spread and crowd the gain is 1.7× and 1.6×, because the tick at 64,000 agents is now spread over many kernels. `sense` takes 669 µs, `think` 288 µs, and `countAgents`, `scatterAgents`, `eatHist`, `scan` and `reap` about 50 µs each.

## Next

Those 50 µs kernels barely do anything. Counting agents per cell is one `atomicAdd` per agent, and it still takes as long as a `scan`. Next, we will find out why every small kernel got slower as the population grew.

---

← [Previous: Brains Are a Memory Problem]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %})<br>
[Next: One Word Read 16,000 Times]({{ site.baseurl }}{% post_url 2026-05-17-life-sim-06-state %}) →
