---
layout: post
title: "Uniform Grid with a Counting Sort"
date: 2026-01-18 12:00:00 +0000
description: "A counting sort builds a uniform grid every tick, so the neighbor search reads only nearby cells. Sensing is 24× faster at 16,000 agents."
thumbnail: /assets/img/v2-02-countsort.svg
image: /assets/img/og/v2-02-countsort.png
---

*uniform grid · counting sort · atomic rank · single-workgroup scan · contiguous neighbor ranges · warp divergence*

## Sensing Everything

Until now every agent checks every food spot, 2,048 checks per agent per tick. I also want agents to sense each other (how crowded it is, and where the nearest neighbor is), which turns sensing into all pairs. At 16,000 agents that's 256 million checks per tick. The timestamps show what it costs. With all pairs, the `sense` kernel takes 4.5 ms per tick at 16,000 agents, and the simulation runs at 185 ticks per second.

Almost all of those checks are wasted. An agent sees food up to 120 units away and feels other agents up to 40 units away, in a world 2,048 units wide. If agents and food were sorted by position, each agent could look at its own neighborhood only. A uniform grid does exactly that.

## Counting Sort

The world is split into 32 × 32 cells of 64 units. The goal is an array where the agents of each cell sit next to each other, plus the index where each cell starts. On a CPU you would push each agent onto its cell's list. A GPU has no dynamic allocation, and thousands of threads would fight over the same lists. A counting sort builds the grid in three kernels instead.

- **Count.** Each agent adds 1 to its cell's counter with `atomicAdd`. The atomic returns the count before the add, which is a unique position for this agent inside its cell. We keep it as the agent's rank.
- **Scan.** An exclusive scan of the 1,024 counts gives each cell's start. It's the same Blelloch scan as in [the previous post]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}), but 1,024 values fit in one workgroup. Each of 256 threads sums 4 cells, the 256 sums are scanned in shared memory, and each thread walks its 4 cells again to write the starts. The same kernel zeroes the counters for the next tick.
- **Scatter.** Agent `i` writes its position and index to `sorted[start[cell] + rank]`. The rank already says where, so there's no second atomic.

<figure>
  <img src="{{ '/assets/img/v2-02-countsort.svg' | relative_url }}" alt="A counting sort of 8 agents into 4 cells. The rank each agent gets from the count tells it where to go in its cell's range, so the scatter needs no atomics.">
  <figcaption>A counting sort of 8 agents into 4 cells. The rank each agent gets from the count tells it where to go in its cell's range, so the scatter needs no atomics.</figcaption>
</figure>

```wgsl
fn countAgents(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= st(ST_N)) { return; }
  agents[i].rank = atomicAdd(&atoms[ACOUNT + cellOf(agents[i].pos)], 1u);
}

fn scatterAgents(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= st(ST_N)) { return; }
  let a = agents[i];
  let k = aSorted() + 4u * (lists[aStart() + cellOf(a.pos)] + a.rank);
  lists[k] = bitcast<u32>(a.pos.x);
  lists[k + 1u] = bitcast<u32>(a.pos.y);
  lists[k + 2u] = i;
}
```

Unlike the [free list]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}) in the previous post, this atomic is safe. Each thread does one `atomicAdd` and only uses the value it returns, so there's no second step for another thread to slip in between.

The sorted copy is 16 bytes per agent (x, y and the agent's index) instead of the 48-byte agent struct, because the neighbor loop reads it many times per tick. Food doesn't move, so its grid is built the same way once, when the world is created.

## Searching the Neighborhood

Sensing now reads only nearby cells. For food, it reads the 5 × 5 cells around the agent. Any point in the middle cell is at least two cells (128 units) from the edge of that block, so nothing within 120 units is missed. For other agents, the 3 × 3 cells are enough (64 units, more than the 40 needed). Each cell is one contiguous range of the sorted array, so the inner loop is a short walk through memory.

```wgsl
for (var dy = -2; dy <= 2; dy++) {
  for (var dx = -2; dx <= 2; dx++) {
    let cc = u32((c.x + dx + G) % G) + u32((c.y + dy + G) % G) * GRID;
    let end = lists[fStart() + cc + 1u];
    for (var k = lists[fStart() + cc]; k < end; k++) {
      let r = fSorted() + 4u * k;
      seeFood(a, vec2f(bitcast<f32>(lists[r]), bitcast<f32>(lists[r + 1u])), lists[r + 2u], &s);
    }
  }
}
```

<figure>
  <img src="{{ '/assets/img/v2-02-post-03-cells.png' | relative_url }}" alt="The selected agent (white) with its search cells, the 5 × 5 block (blue) for food and the inner 3 × 3 (orange) for other agents. Its rays only ever see food inside the blue block.">
  <figcaption>The selected agent (white) with its search cells, the 5 × 5 block (blue) for food and the inner 3 × 3 (orange) for other agents. Its rays only ever see food inside the blue block.</figcaption>
</figure>

## Correctness

These run on 4,000 agents after 300 ticks, in each scenario.

- On the same state, the grid kernel and the all-pairs kernel give exactly the same values for all 11 senses of every agent, and the same food claims. Exactly, not within a tolerance, because both loops break ties between equally near spots by the lower index.
- The counting sort puts every agent in the sorted array once, inside its own cell's range, with its own position, and the last cell ends at the population size.
- The senses match a plain double-precision CPU version that checks every pair, with 0 values different in all three scenarios.

## Performance

The baseline is the same code with the grid turned off, so `sense` runs all pairs with the same senses. Each run warms up for 2,048 ticks first.

<figure>
  <img src="{{ '/assets/img/v2-02-sense.svg' | relative_url }}" alt="Time of the sense kernel per tick. Solid lines are the grid, dashed lines are all pairs. Spread and crowd sit almost on top of each other.">
  <figcaption>Time of the sense kernel per tick. Solid lines are the grid, dashed lines are all pairs. Spread and crowd sit almost on top of each other.</figcaption>
</figure>

| scenario | agents | `sense`, all pairs | `sense`, grid | ticks/s, all pairs | ticks/s, grid |
|---|---|---|---|---|---|
| spread | 1,000 | 596 µs | **57 µs** | 1,558 | **7,895** |
| spread | 4,000 | 1,357 µs | **79 µs** | 683 | **4,968** |
| spread | 16,000 | 4,497 µs | **190 µs** | 185 | **891** |
| crowd | 16,000 | 4,537 µs | **189 µs** | 185 | **900** |
| contested | 1,000 | 915 µs | 1,025 µs | 1,045 | 943 |
| contested | 4,000 | 1,723 µs | 1,433 µs | 544 | 645 |
| contested | 16,000 | 5,192 µs | 4,628 µs | 164 | 185 |

With food spread out, sensing is 10× faster at 1,000 agents and 24× faster at 16,000, and a tick at 16,000 agents runs 4.8× faster. Building the grid (count, scan and scatter together) costs 13 µs per tick at 1,000 agents and 34 µs at 16,000. Crowd starts with agents packed in clusters, but they spread out after the food, so after the warm-up it matches spread. The grid also makes 64,000 agents practical, at 160 ticks per second.

At 16,000 agents the tick is now mostly the brain kernel, 833 of 1,120 µs. We will get to that in [a later post]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}).

## Where the Grid Doesn't Help

In contested, all 2,048 food spots sit in 4 tight clusters. Every agent near a cluster has the whole cluster in its 5 × 5 block, and at 16,000 agents a cluster of about 4,000 agents fits inside one 3 × 3 block. The grid still skips the other clusters, about 3 of every 4 checks, but sensing takes only 11% less time at 16,000 agents, and 12% more at 1,000.

<figure>
  <img src="{{ '/assets/img/v2-02-post-03-contested-cells.png' | relative_url }}" alt="Contested at 16,000 agents, zoomed in. A whole cluster fits in the selected agent's 3 × 3 block, so it checks thousands of neighbors.">
  <figcaption>Contested at 16,000 agents, zoomed in. A whole cluster fits in the selected agent's 3 × 3 block, so it checks thousands of neighbors.</figcaption>
</figure>

My guess is warp divergence. With all pairs, the 32 threads of a warp read the same food spot at the same time, so one load serves all of them. With the grid, the threads of a warp are agents in array order, not grid order. Each one walks different cells with different lengths, their loads go to different addresses, and the warp waits for its longest walk. We will test this in [a later post]({{ site.baseurl }}{% post_url 2026-04-19-life-sim-05-order %}).

## Next

In contested, thousands of agents compete for the same few food spots. Next, we will decide who eats first, closest first, without paying for an exact ranking.

---

← [Previous: Stream Compaction with a Prefix Scan]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %})<br>
[Next: Closest First with a Distance Histogram]({{ site.baseurl }}{% post_url 2026-02-15-life-sim-03-feed %}) →
