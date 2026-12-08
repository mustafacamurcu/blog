---
layout: post
title: "Reading Back Without Stalling"
date: 2026-06-14 12:00:00 +0000
description: "Live stats from the GPU every frame. Waiting for the readback halves the tick rate, and a ring of staging buffers keeps it."
thumbnail: /assets/img/v2-07-readback.svg
image: /assets/img/og/v2-07-readback.png
---

*GPU readback · mapAsync · staging buffer ring · CPU-GPU pipelining · fixed-point reduction · packed atomicMax · same-address atomics*

## Live Stats

Since [the first post]({{ site.baseurl }}{% post_url 2025-12-14-life-sim-01-scan %}), the CPU never reads anything back. It records command buffers, and the GPU runs the ticks and draws the agents straight from its own buffers. That's what keeps the tick rate high, and it also means the viewer knows nothing about the world. I want three numbers on screen while it runs, the mean energy, the highest generation and the oldest agent. That needs a kernel to compute them, and a way to get 32 bytes back to the CPU every frame.

## The Stats Kernel

The kernel runs at the end of every tick, one thread per agent. The direct version has every agent do an `atomicAdd` of its energy into one word and an `atomicMax` of its generation and age into two others.

```wgsl
if (live) {
  let a = next[i];
  e = u32(max(a.energy, 0.0) * 256.0);                  // fixed point, so the sum doesn't depend on order
  g = a.gen;
  o = (min(a.age, 0xffffu) << 16u) | (0xffffu - i);     // oldest first, then the lowest index
  atomicAdd(&atoms[STATS], e);
  atomicMax(&atoms[STATS + 1u], g);
  atomicMax(&atoms[STATS + 2u], o);
}
```

Two details make the result exact and repeatable. Energy is summed in fixed point (energy × 256, rounded down), because a float sum done by atomics in any order gives a different rounding each run. The oldest agent is one 32-bit key, age in the high half and 65,535 minus the index in the low half, so a single `atomicMax` finds the oldest agent and, among equals, the lowest index. No second pass is needed to find who it was.

After [the previous post]({{ site.baseurl }}{% post_url 2026-05-17-life-sim-06-state %}), I expected this to queue. 16,000 threads hit the same 3 words, the pattern that made every atomic load of the population count wait in line. So I also wrote the usual fix. Each workgroup reduces its 64 values in workgroup memory in 6 steps, and one thread does the 3 atomics.

| stats kernel | 16k | 64k |
|---|---|---|
| one atomic per agent | 5.1 µs | 14.3 µs |
| reduce per workgroup first | 6.1 µs | 15.4 µs |

The reduction didn't help. Both take the same time to within the timer's resolution of about 1 µs. So 16,000 `atomicAdd`s to one word don't queue the way 16,000 `atomicLoad`s of one word did. My guess is that the compiler combines the atomics of a warp into one before they leave it, which it can do when no thread uses the returned value, as here. A load's result is what every thread needs, so it can't be combined that way. I kept the simpler version. The stats cost 3% of a tick at 16,000 agents (3,621 to 3,525 ticks per second).

## Waiting for the Readback

To show the stats, the CPU copies the 32 bytes into a buffer it can map, and maps it. Mapping resolves only after the GPU has finished all the work submitted before the copy. The obvious loop records a frame of ticks, submits it with the copy, waits for the map, reads the numbers, and records the next frame.

I measured it the way the viewer runs, one submit per animation frame (60 per second) with a readback after each.

| ticks per frame | no readback | wait for it |
|---|---|---|
| 16 | 901 | 899 |
| 64 | 3,589 | 1,827 |

At 16 ticks per frame the wait costs nothing. At 64 it halves the tick rate. The difference is the length of a frame's GPU work. 16 ticks take about 4.5 ms, so the GPU finishes well inside the 16.7 ms frame, and waiting for the result changes nothing. 64 ticks take about 18 ms, more than a frame. Without a readback the next frame's work is already queued when the GPU finishes, so it never idles. Waiting for the map empties that queue every frame. The GPU then sits idle while the result travels back, the CPU reads it, records the next frame and submits it.

## A Ring of Staging Buffers

The fix is to never wait. Each frame copies the stats into one of 3 staging buffers, asks for it to be mapped, and carries on recording. When the map resolves, a callback reads the numbers and frees the buffer. If all 3 are still in flight, that frame skips its read.

```js
const ring = [0, 1, 2].map(() => ({ buf: device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), busy: false }));

function readStats(sim) {
  const r = ring.find((x) => !x.busy);
  if (!r) return;                                  // all in flight: skip this frame's read
  r.busy = true;
  const enc = device.createCommandEncoder();
  sim.copyStats(enc, r.buf);
  device.queue.submit([enc.finish()]);
  r.buf.mapAsync(GPUMapMode.READ).then(() => {     // not awaited
    show(parseStats(new Uint32Array(r.buf.getMappedRange().slice(0))));
    r.buf.unmap(); r.busy = false;
  });
}
```

A frame's stats now arrive a frame or two late, which nobody watching can tell. In exchange the GPU always has the next frame queued. The ring needs more than one buffer because a buffer can't be copied into while it's mapped or waiting to be.

## Correctness

- Both stats kernels match a CPU pass over the agents exactly.
- At 64 ticks per frame, the ring delivered 95 of 96 reads. One frame found all 3 buffers in flight and skipped its read.

## Performance

<figure>
  <img src="{{ '/assets/img/v2-07-readback.svg' | relative_url }}" alt="The GPU timeline at 64 ticks per frame. Waiting for each readback leaves the GPU idle until the next animation frame, so a frame of work runs every other frame. With the ring, the next frame is already queued and the GPU never idles.">
  <figcaption>The GPU timeline at 64 ticks per frame. Waiting for each readback leaves the GPU idle until the next animation frame, so a frame of work runs every other frame. With the ring, the next frame is already queued and the GPU never idles.</figcaption>
</figure>

| ticks per frame | no readback | wait for it | ring of 3 |
|---|---|---|---|
| 16 | 901 | 899 | **901** |
| 64 | 3,589 | 1,827 | **3,595** |

With the ring, the stats are on screen and the tick rate is the same as with no readback at all, 3,595 ticks per second instead of 1,827.

## Next

With the stats running, the slowest case left is contested at 64,000 agents. Sensing is over 9 ms of the tick there, with 16,000 agents around each food cluster each checking thousands of neighbors to find the few within 40 units. Next, we will look at the cell size.

---

← [Previous: One Word Read 16,000 Times]({{ site.baseurl }}{% post_url 2026-05-17-life-sim-06-state %})<br>
[Next: Choosing the Cell Size]({{ site.baseurl }}{% post_url 2026-07-19-life-sim-08-cells %}) →
