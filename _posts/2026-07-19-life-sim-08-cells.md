---
layout: post
title: "Choosing the Cell Size"
date: 2026-07-19 12:00:00 +0000
description: "Sweeping the grid cell size, with a multi-level scan for up to 262,144 cells. 8-unit cells are 1.75× faster in the contested case at 64,000 agents."
thumbnail: /assets/img/v2-08-cells.svg
image: /assets/img/og/v2-08-cells.png
---

*uniform grid tuning · search radius in cells · multi-level scan · reduce-then-scan · parameter sweeps*

## Why the Cells Were 64 Units

Since [the grid post]({{ site.baseurl }}{% post_url 2026-01-18-life-sim-02-grid %}), the grid has had 32 × 32 cells of 64 units. The size came from two conveniences. A 5 × 5 block of 64-unit cells covers what an agent sees (120 units) and a 3 × 3 block covers its neighbors (40 units). And 1,024 cells fit one workgroup's scan, 256 threads with 4 cells each.

Contested at 64,000 agents is now the slowest case by far, 109 ticks per second, and `sense` takes 9.5 ms of each tick. 16,000 agents sit around each food cluster, so every agent's 3 × 3 block holds thousands of others. But a 3 × 3 block of 64-unit cells is 192 × 192 units, and an agent only feels neighbors within 40 units, a circle with 14% of that area. Most of the checks in the most expensive kernel are for agents too far away to count. Smaller cells fit the circle more tightly, at the cost of more cells to count, scan and walk.

## Any Cell Size

Three parts of the code only worked with 64-unit cells, and each had to change before I could try other sizes.

- **The search blocks.** An agent now searches the cells within its radius rounded up to whole cells, on each side. That's 2 cells for 120 units at 64-unit cells and 15 at 8-unit cells. With [rows read as ranges]({{ site.baseurl }}{% post_url 2026-04-19-life-sim-05-order %}), it's 31 ranges for food and 11 for neighbors at 8-unit cells, instead of 5 and 3.
- **The cell scan.** One workgroup can't scan 65,536 cells. It's now the same multi-level idea as the [compaction scan]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}), in up to 3 dispatches.
- **The memory layout.** The per-cell counts moved to the end of the buffer they share, so nothing else moves when the grid changes size.

```wgsl
const RF: i32 = i32(ceil(120.0 / CELL));   // food search reach, in cells
const RA: i32 = i32(ceil(40.0 / CELL));    // neighbor search reach, in cells
```

## Scanning More Cells

The cell scan is a reduce-then-scan in 3 kernels. `cellBlocks` gives each workgroup of 256 threads 1,024 cells, 4 per thread. It scans them and leaves the block's total. `cellTop` is one workgroup that scans the block totals, up to 256 of them, into block offsets. `cellAdd` adds each cell's block offset to its start. That covers up to 256 × 1,024 = 262,144 cells, and with 1,024 cells or fewer `cellBlocks` alone is still the whole scan.

```wgsl
fn cellBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let c0 = wid.x * 1024u + 4u * t;
  var n: array<u32, 4>;
  for (var k = 0u; k < 4u; k++) {
    let c = c0 + k;
    n[k] = 0u;
    if (c < CELLS) {
      n[k] = atomicLoad(&atoms[ACOUNT + c]);
      atomicStore(&atoms[ACOUNT + c], 0u);         // ready for next tick's count
    }
  }
  var run = wgExclusive(t, n[0] + n[1] + n[2] + n[3]);
  for (var k = 0u; k < 4u; k++) {
    if (c0 + k < CELLS) { lists[aStart() + c0 + k] = run; }
    run += n[k];
  }
  if (t == 255u) { scan[wid.x] = vec2u(run, 0u); }  // this block's total, for cellTop
}

fn cellAdd(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x + 1024u;                             // the first block needs nothing
  if (c < CELLS) { lists[aStart() + c] += scan[c / 1024u].y; }
}
```

A single-pass scan, where each block waits for the one before it to publish its total (decoupled look-back), would save two launches. WebGPU doesn't promise that a waiting workgroup lets the one it waits for run, so it would need a fallback anyway. At 65,536 cells the 3-dispatch version costs 13 µs, so it wasn't worth it.

## Correctness

- With cells of 64, 32, 16 and 4 units (32 × 32 to 512 × 512 cells), in spread and contested, the counting sort puts every agent once in its own cell's range.
- At each of those sizes, the senses match the all-pairs kernel exactly, every value of every agent, and so do the food claims.
- With 8-unit cells, all the earlier checks pass as they are.

## Performance

I measured cells of 64, 32, 16, 8 and 4 units at 16,000 and 64,000 agents.

<figure>
  <img src="{{ '/assets/img/v2-08-cells.svg' | relative_url }}" alt="Ticks per second at 64,000 agents by cell size, as a multiple of 64-unit cells. The numbers are the same as in the table below.">
  <figcaption>Ticks per second at 64,000 agents by cell size, as a multiple of 64-unit cells. The numbers are the same as in the table below.</figcaption>
</figure>

| ticks/s | spread, 16k | crowd, 16k | contested, 16k | spread, 64k | crowd, 64k | contested, 64k |
|---|---|---|---|---|---|---|
| 64-unit cells | 3,525 | 3,598 | 663 | 909 | 830 | 109 |
| 32-unit cells | 3,638 | 3,621 | 724 | 1,027 | 940 | 122 |
| 16-unit cells | **3,873** | **3,914** | 823 | 1,155 | 1,139 | 155 |
| 8-unit cells | 3,735 | 3,736 | **919** | **1,194** | **1,174** | 191 |
| 4-unit cells | 2,985 | 3,030 | 917 | 1,011 | 1,011 | **196** |

Smaller cells cut the wasted checks. At 8-unit cells the neighbor search covers 11 × 11 cells, 88 × 88 units instead of 192 × 192. But they add more ranges to walk and more cells to count and scan, so the best size depends on the load. At 16,000 agents, 16-unit cells are a little faster with food spread out and 8-unit cells are faster in contested. At 64,000 agents, 8-unit cells are the fastest with food spread out and in crowd, 1.3× and 1.4× faster than 64-unit cells, and 1.75× in contested, where `sense` goes from 9.5 to 5.1 ms. 8-unit cells are the new default.

The grid itself stays cheap. At 8-unit cells, scanning 65,536 cells takes 13 µs, and counting, scanning and scattering together take 27 µs. That's 10% of a tick at 16,000 agents with food spread out (against 18 µs, 7%, with 1,024 cells), and 57 µs, 7% of the tick, at 64,000.

Going further stops paying. With 4-unit cells, 512 × 512 = 262,144 cells, the scan takes 33 µs and the whole grid 51 µs at 16,000 agents, 16% of the tick. Searching 61 rows of cells for food costs more than the tighter fit saves. Contested at 64,000 agents gains another 3% (196 against 191 ticks per second), but spread loses 20% at 16,000 agents and 15% at 64,000.

## Next

With the grid tuned, `think` is the largest kernel after `sense` at 64,000 agents with food spread out, 304 µs per tick. [Its weights]({{ site.baseurl }}{% post_url 2026-03-15-life-sim-04-brains %}) are already f16 and read near the card's bandwidth. Next, we will make them smaller again, 8 bits per weight.

---

← [Previous: Reading Back Without Stalling]({{ site.baseurl }}{% post_url 2026-06-14-life-sim-07-readback %})<br>
[Next: 8-Bit Brains]({{ site.baseurl }}{% post_url 2026-08-16-life-sim-09-int8 %}) →
