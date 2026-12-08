---
layout: post
title: "One Word Read 16,000 Times"
date: 2026-05-17 12:00:00 +0000
description: "Every thread did an atomic load of the same word. Loading it once per workgroup gives 22% more ticks per second."
thumbnail: /assets/img/v2-06-state.svg
image: /assets/img/og/v2-06-state.png
---

*same-address atomics · atomic serialization · workgroup-memory broadcast · launch overhead · per-kernel scaling*

## Small Kernels That Aren't Small

At 64,000 agents in spread, the tick is spread over many kernels. `sense` takes 669 µs and `think` 288 µs, and `countAgents`, `scatterAgents`, `eatHist`, `scan` and `reap` about 50 µs each. Those five barely do anything. Counting agents per cell is one `atomicAdd` per agent. Scattering them is a load and three stores. For scale, `finalize`, a kernel with a single thread, takes 2 µs.

The clue came from a new kernel. I added a 128 × 128 scent field to the world, so agents can smell food beyond the 120 units they can see. Food adds scent to the field, and once per tick a kernel spreads it, each cell mixing in a little of its 4 neighbors, and fades it. Each of its 16,384 threads reads 5 floats and writes 1, about 200 KB in total, under a microsecond at the card's bandwidth. A kernel that small should cost a few µs, mostly launch overhead. It took 24.6 µs.

The field kernel had one thing in common with the small agent kernels. Every thread reads the same word. The field kernel reads the tick counter, and the per-agent kernels read the population count, because each one starts by checking whether its index is past the population.

```wgsl
fn st(k: u32) -> u32 { return atomicLoad(&atoms[k]); }

let i = gid.x;
if (i >= st(ST_N)) { return; }
```

The population lives in a GPU buffer, next to the counters that other kernels update with atomics. In WGSL a buffer of `atomic<u32>` can only be read with `atomicLoad`, so every thread does one atomic load of the same address, in 6 kernels per tick. `scan` and `birth` also read the tick counter for their random numbers. Atomics on one address are handled one at a time, so 16,000 of them queue behind each other. A plain load from the same address would be one transaction for the whole warp.

Each thread of the small kernels does only a few loads and stores, but the kernels took 15 to 18 µs at 16,000 agents and about 50 µs at 64,000, growing with the number of agents rather than staying near launch cost.

## Load Once, Share in Workgroup Memory

The first 8 threads of each workgroup load the 8 state words into workgroup memory. After a barrier, every thread reads them from there.

```wgsl
var<workgroup> wState: array<u32, 8>;
fn loadState(li: u32) {
  if (li < 8u) { wState[li] = atomicLoad(&atoms[li]); }
  workgroupBarrier();
}
fn ws(k: u32) -> u32 { return wState[k]; }

fn countAgents(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  loadState(li);
  let i = gid.x;
  if (i >= ws(ST_N)) { return; }
  agents[i].rank = atomicAdd(&atoms[ACOUNT + cellOf(agents[i].pos)], 1u);
}
```

That's one atomic load per word per workgroup of 64 threads instead of one per thread, 64× fewer on the shared address. The barrier has to come before the early return, so every thread of the workgroup reaches it. `scan` does the same with its one word. With this, the field kernel drops from 24.6 µs to about 4.

## Correctness

- The same world run for 1,000 ticks with the state words loaded by every thread and once per workgroup comes out identical, every word of every agent.
- The earlier checks still pass.

## Performance

The numbers in this post include the field kernel, so the baseline is slightly below the previous post's.

<figure>
  <img src="{{ '/assets/img/v2-06-state.svg' | relative_url }}" alt="GPU time of each kernel with the state words loaded by every thread and once per workgroup, 16,000 agents, spread scenario.">
  <figcaption>GPU time of each kernel with the state words loaded by every thread and once per workgroup, 16,000 agents, spread scenario.</figcaption>
</figure>

| kernel, spread | 16k, every thread | 16k, once per workgroup | 64k, every thread | 64k, once per workgroup |
|---|---|---|---|---|
| `countAgents` | 15.4 µs | **8.2 µs** | 49.1 µs | **25.6 µs** |
| `scatterAgents` | 15.4 µs | **7.2 µs** | 53.2 µs | **23.6 µs** |
| `eatHist` | 16.4 µs | **8.2 µs** | 48.1 µs | **16.4 µs** |
| `scan` | 18.4 µs | **9.2 µs** | 46.1 µs | **13.3 µs** |
| `reap` | 16.4 µs | **9.2 µs** | 52.2 µs | **26.6 µs** |

The small kernels take about half the time. `think` and `sense` each save about 8 µs, the same queue, but a smaller share of a bigger kernel. At 64,000 agents `scan` went from 46 to 13 µs. `countAgents`, `scatterAgents` and `reap` still take about 25 µs, because they do an atomic or a scattered write per agent, but on many different addresses, which don't queue the same way.

| ticks/s | spread, 16k | crowd, 16k | contested, 16k | spread, 64k | crowd, 64k | contested, 64k |
|---|---|---|---|---|---|---|
| every thread | 2,977 | 3,005 | 642 | 803 | 739 | 108 |
| once per workgroup | **3,621** | **3,699** | **671** | **924** | **837** | **110** |

That's 22% more ticks per second at 16,000 agents with food spread out, and 15% at 64,000. In contested the tick is almost all `sense`, so it barely moves.

This cost was there since the population moved to the GPU in [the first post]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}). No kernel was very slow, every kernel was a bit slow, and the per-kernel timings didn't single any of them out.

## Next

Since [the first post]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}), the CPU has never read anything back, so the viewer can't show what is happening in the world. Next, we will show live stats in the viewer, which means reading from the GPU every frame, without making the GPU wait.

---

← [Previous: Neighbor Search in Grid Order]({{ site.baseurl }}{% post_url 2026-04-19-life-sim-05-order %})<br>
[Next: Reading Back Without Stalling]({{ site.baseurl }}{% post_url 2026-06-14-life-sim-07-readback %}) →
