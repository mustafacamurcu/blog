---
layout: post
title: "Closest First with a Distance Histogram"
date: 2026-02-15 12:00:00 +0000
description: "Ranking claimants with a per-spot distance histogram instead of an exact count. Closest first and deterministic, in 21 µs instead of 4.8 ms."
thumbnail: /assets/img/v2-03-histogram.svg
image: /assets/img/og/v2-03-histogram.png
---

*atomic histogram · packed 16-bit counters · rank without sorting · read pass then write pass · compare-and-swap · determinism*

## Sharing a Food Spot

Every agent that has a food spot within reach (8 units) claims the nearest one, and every claimant wants the same bite per tick (0.5). So far a spot splits what it has equally between its claimants. Each claim is one `atomicAdd` on the spot's counter, and one thread per spot divides the food by the count. It costs 17 µs per tick at 16,000 agents. But a crowd around a spot all get a little, and nobody gets ahead by getting there first.

The rule I want is closest first. With 1.75 food left and 4 claimants that each want 0.5, the 3 closest get 0.5 each and the farthest gets 0.25. Because everyone wants the same amount, an agent doesn't need to know who the other claimants are, only how many of them are closer. With `k` closer claimants it gets `clamp(food - k * 0.5, 0, 0.5)`. The whole problem is computing `k` for every claimant in parallel.

## Ranking Exactly

The direct way is to count. Every claimant is within 8 units of its spot, so all of them sit in the 3 × 3 grid cells around the spot, and the grid from [the previous post]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}) lists those agents. Each claimant walks those cells and counts the agents that claimed the same spot and are closer, breaking ties by the lower index.

```wgsl
for (var s = lists[aStart() + cell]; s < end; s++) {
  let o = lists[aSorted() + 4u * s + 2u];
  if (o == i || agents[o].claim != c) { continue; }
  let d = bitcast<f32>(agents[o].rank);
  if (d < myD || (d == myD && o < i)) { k++; }
}
```

It gives the right order, and with food spread out it's affordable, 163 µs at 16,000 agents. In contested it takes 4,814 µs, as long as the `sense` kernel, and the tick rate drops from 186 to 102 ticks per second. The cause is the same as in [contested sensing]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}). Thousands of agents sit in the 3 × 3 cells around a busy spot, and every claimant walks all of them to find the handful that claimed the same spot. I counted the claimants per spot on the contested world at 4,000 agents, and no spot had more than 9. The work per claimant scales with the crowd, while the answer depends only on those few.

## Compare-and-Swap

The cheap alternative is to let each claimant take its bite straight from the spot. Food is a float, so the take is a compare-and-swap loop on the spot's amount as a `u32`. It never gives out more than there is, and with so few claimants per spot, few swaps fail and need another try. It costs 19 µs, the same as the equal split.

```wgsl
var old = atomicLoad(&atoms[CLAIMS + c]);
loop {
  let amount = bitcast<f32>(old);
  let take = min(BITE, amount);
  if (take <= 0.0) { break; }
  let r = atomicCompareExchangeWeak(&atoms[CLAIMS + c], old, bitcast<u32>(amount - take));
  if (r.exchanged) { give = take; break; }
  old = r.old_value;
}
```

The problem is the order. Whoever's atomic lands first eats first, and that depends on how the GPU schedules warps, not on distance. I placed 4 agents in a row next to a single spot with the farthest one first in the array. CAS gave the farthest agent a full bite and the closest one only 0.25. It also breaks determinism. I ran two simulations from the same seed for 2,000 ticks of contested, and 90% of the words in the agent array differed between them (43,370 of 48,000). Repeating the pair gave a different count each time.

## A Histogram per Spot

The rank doesn't have to be exact. The 8 units of reach are split into 8 bins of 1 unit, and each spot keeps a counter per bin. With 16-bit counters packed two per word, a spot's histogram is 4 words. Claiming is still one `atomicAdd` per claimant, on the right half of the right word.

```wgsl
let bin = min(u32(dist), BINS - 1u);
atomicAdd(&atoms[HIST + 4u * a.claim + bin / 2u], 1u << (16u * (bin % 2u)));
```

Eating runs in a separate dispatch after all the claims. A claimant reads its spot's 4 words, unpacks the 8 counters, and sums the bins closer than its own. That sum is `k`. The food left after them is split equally between the claimants in its own bin. This kernel only reads the food, so every claimant of a spot sees the same amount. A last kernel with one thread per spot subtracts what was eaten and clears the histogram.

```wgsl
let n = histCounts(c);                  // 4 atomic loads, 8 counters
var before = 0u;
for (var b = 0u; b < bin; b++) { before += n[b]; }
let left = clamp(food[c].amount - f32(before) * BITE, 0.0, f32(n[bin]) * BITE);
give = left / f32(n[bin]);
```

<figure>
  <img src="{{ '/assets/img/v2-03-histogram.svg' | relative_url }}" alt="One spot with 1.25 food and 4 claimants. B and C fall in the same bin, so they split what's left after A equally. D gets nothing.">
  <figcaption>One spot with 1.25 food and 4 claimants. B and C fall in the same bin, so they split what's left after A equally. D gets nothing.</figcaption>
</figure>

Splitting a bin equally is what keeps it deterministic. Ranking inside a bin by the value the `atomicAdd` returns would need no extra memory, but that value depends on which thread got there first, which is the same problem CAS has. An equal split needs no order at all. The price is resolution. Two agents 0.9 units apart can land in the same bin and get the same amount, so the order is closest first to within 1 unit.

The counters are 16 bits rather than 8 because of the packing. With 4 counters per word, a 256th claimant in one bin would carry into the next bin's counter. A 16-bit counter can't overflow below 65,536 agents. No spot comes close to 256 today, but a counter that silently corrupts its neighbor only shows up as a wrong number much later.

## Correctness

- In the 4-agent row with 1.75 food, exact and histogram both give 0.5, 0.5, 0.5 and 0.25, regardless of array order. With 2 of the 4 in the same bin and 1.25 food, exact gives 0.5, 0.5, 0.25, 0 and the histogram gives 0.5, 0.375, 0.375, 0.
- In contested at 4,000 agents after 300 ticks, every claimant's share matches a CPU version of the same rule (about 2,200 claimants on 1,200 spots), and no spot gives out more food than it has.
- Two runs from the same seed, 2,000 ticks of contested each, end with identical agent arrays for equal, exact and histogram.

The last check covers more than eating. The counting sort uses atomics too, so the order of agents inside a cell changes from run to run, but the senses come out the same because the loops break ties by index. The other atomics only count, and a count comes out the same in any order. So the simulation stays deterministic as long as no atomic's order affects a result, and CAS was the one that did.

## Performance

Time per tick of the eating kernels (the per-agent eat plus the per-spot kernels), after the usual 2,048-tick warm-up.

| method | spread, 4k | contested, 4k | spread, 16k | contested, 16k | ticks/s, contested, 16k |
|---|---|---|---|---|---|
| equal split | 9 µs | 9 µs | 17 µs | 17 µs | 186 |
| compare-and-swap | 11 µs | 11 µs | 18 µs | 19 µs | 188 |
| exact rank | 46 µs | 1,023 µs | 165 µs | 4,815 µs | 102 |
| histogram | **10 µs** | **11 µs** | **20 µs** | **21 µs** | **186** |

The histogram gives closest first for 1 to 4 µs more than the equal split, and contested costs only 5% more than spread. Exact ranking gives the same order to within a bin, but costs 8× as much at 16,000 agents in spread and 229× as much in contested, where the histogram brings eating from 4.8 ms to 21 µs and the tick rate back from 102 to 186 ticks per second.

## Next

At 16,000 agents the tick is now mostly the brain kernel, 816 of 1,110 µs in spread. Next, we will look at why it's slow, and it turns out to be a memory problem more than a math problem.

---

← [Previous: Uniform Grid with a Counting Sort]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %})<br>
[Next: Brains Are a Memory Problem]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}) →
