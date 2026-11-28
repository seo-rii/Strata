# Time to a confirmed token on Core Ultra 7 356H

The follow-up isolates the Korean and Python windows with identical expert payload, times the proposal separately, and compares CPU module clocks and memory-controller traffic after actual NPU work and a matched idle interval. [CPU and memory study](cpu-memory.md).

The previous 512-slot study measured a 19.2 ms standalone NPU candidate block and 2.16 output tokens/s, against 3.07 tokens/s for GPU DFlash2. This follow-up times the whole path through the target verifier on the same 356H, Intel AI Boost and RTX 5070 Laptop. In each arm the target uses Strata's GPU, CPU expert pool and SSD-backed expert pack. Only the draft backbone moves between GPU and NPU. [Earlier measurements](fusion.md).

## Where the slow run spent its time

One fresh pair reproduced a 23.1% throughput loss with the previous expert reader. Both arms produced 60 tokens. The 512-slot arm took an extra 92.6 ms per output token. Target verification accounted for 74.3 ms of the difference and the draft stage for 17.7 ms. The original 29.9% runs predate these timers, so the following breakdown describes the reproduced slowdown.

Shrinking the ring had saved about 6.4 ms per block in standalone replay. The 512-slot drafter made 17 block calls to produce 60 tokens in this pair. At that call rate, carrying the replay saving straight into generation would save only about 1.8 ms per output token. Under serving load the synchronous Level Zero block calls themselves averaged 53.3 ms per call (15.1 ms per output token), including launch and waiting for completion.

| Mean milliseconds per actual output token | GPU draft | NPU draft, 512 slots |
| --- | ---: | ---: |
| Engine decode through DONE | 308.3 | 400.9 |
| Through the last token flush, per output token | 308.3 | 399.5 |
| Target verification | 307.1 | 381.5 |
| ↳ Synchronous expert prefetch | 237.2 | 270.6 |
| ↳ CPU expert pool execution | 59.9 | 101.1 |
| ↳ Waiting for the target GPU to reach a host dispatch point | 8.6 | 8.0 |
| Draft stage | 1.15 | 18.83 |
| ↳ NPU five-layer block | — | 15.11 |
| Draft finish stream wait, within the draft stage | 0.89 | 0.29 |

In this NPU run the host spent 0.15 ms/token submitting committed target-tap downloads and 0.03 ms waiting. Embedding downloads took 0.09 ms to submit and 0.01 ms to wait. Hidden-row uploads took 0.06 ms to submit. The CUDA event durations for those three transfers were 0.15, 0.04 and 0.01 ms/token respectively. The host and CUDA clocks cover overlapping work. GPU drafting keeps those tensors in GPU memory. Both arms use the same GPU vocabulary head and selector. The final CUDA wait also covers outstanding GPU work.

Across all five requests, the GPU arm verified 91 target rows and the NPU arm 75. Windows returned 50.48 and 42.06 GB respectively in the traced expert reads. On the Korean and Python requests even the per-window tuples of target rows, emitted tokens and logical expert bytes matched across arms. The Korean request read 8.03 GB in both arms, but its synchronous prefetch took 198 vs 416 ms/token and its CPU expert pool took 40 vs 72 ms/token. Python read 9.78 GB in both arms. Both processes used ten participating CPU threads. Attributing the longer waits or pool execution to a particular CPU power state or an SSD-internal event would require hardware counters from that run. [Per-request and per-window data](token-path-results.json).

## Change to the Windows expert reader

During decode the target repeatedly requests cold experts while it verifies a proposal. On this machine both backends selected unbuffered reads for the 25.15 GB packed `experts.bin`. The SSD reported 512-byte logical sectors and 4 KiB physical sectors. The previous path submitted groups of up to 16 experts per worker, read merged extents into temporary storage and copied each expert into its stage buffer. Large groups could start several workers. The new path submits an eligible decode layer as one set of overlapped reads, one per cold expert, directly into its final aligned stage buffers. The existing completion checks run before the buffers are published. Ineligible layouts and failed direct reads use the existing reader. The resident budget, GPU cache, expert routing and draft policy are the same. Set `STRATA_PACKED_STAGE_IO=0` to select the previous path.

The next table pools two traced processes per cell, in opposite device orders (120 output tokens per cell). All columns use milliseconds per actual output token except the final column. Both worker columns include concurrent worker intervals on the previous path.

| Path | Target verify | ↳ Expert prefetch wait | ↳ CPU experts | ↳ Target GPU wait | Draft | Worker I/O | Worker copy/check | Direct batches / all batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU DFlash2, previous reader | 346.07 | 268.05 | 67.21 | 9.07 | 1.32 | 355.62 | 54.19 | 0 / 4156 |
| NPU 512, previous reader | 335.87 | 250.54 | 75.85 | 7.77 | 15.51 | 318.00 | 49.92 | 0 / 3508 |
| GPU DFlash2, direct to stage | 256.82 | 198.97 | 47.83 | 8.51 | 1.12 | 197.75 | 0.01 | 2400 / 2400 |
| NPU 512, direct to stage | 232.55 | 181.35 | 42.41 | 7.53 | 14.41 | 180.28 | 0.01 | 2112 / 2112 |

In reverse order with the previous reader, GPU and 512-slot NPU delivered 2.59 and 3.30 tokens/s respectively. This pair and the clean runs below show how sensitive the original percentage was to the host run. The published trace retains the timings and routing counts for each request and the read timings for each verification window.

## Generation with tracing disabled

Each main cell below has four fresh processes (240 output tokens). Within each block of four runs every main configuration appeared once, and across blocks each occupied each order position once. Three additional full-ring controls used the same 512-token service limit. The JSON preserves execution order. Pooled throughput divides the total number of output tokens by total engine-reported decode time. Prompt + decode includes engine-reported prefill. Startup and graph loading precede READY.

| Draft and expert reader | Decode tok/s by repetition | Pooled decode tok/s | Prompt + decode tok/s | Accepted / offered |
| --- | --- | ---: | ---: | ---: |
| GPU DFlash2, previous reader | 2.75, 3.22, 2.62, 3.15 | 2.913 | 1.955 | 140 / 264 |
| NPU 512, previous reader | 3.22, 3.44, 2.17, 3.60 | 2.985 | 1.951 | 151 / 214 |
| GPU DFlash2, direct to stage | 3.31, 3.75, 4.03, 3.83 | 3.711 | 2.324 | 140 / 264 |
| NPU 512, direct to stage | 3.69, 2.85, 3.68, 3.44 | 3.376 | 2.097 | 151 / 215 |
| NPU 2064, previous reader (control) | 3.77, 3.48, 3.54 | 3.594 | 2.242 | 114 / 159 |

The direct reader changed pooled NPU throughput by +13.1% and pooled GPU throughput by +27.4%. With the new reader on both arms, 512-slot NPU vs GPU was -9.0% by decode and -9.8% including prefill. The four within-block decode differences were +11.3%, -24.0%, -8.6%, -10.3%. These are local measurements on five short requests.

With the previous reader the NPU finished 2.4% ahead of the GPU in this balanced series. In both arms each request had the same set of observed output sequences before and after the reader change. GPU and NPU produced different sequences on the continuation. The raw results include token IDs and accepted/offered counts for each request.

On the Korean and Python subset, which matched on output tokens, window shapes and cold expert payload in all four traced configurations, the clean optimized runs produced 3.978 tokens/s on GPU and 3.323 on NPU (-16.5%, 96 tokens per arm). The five-request result also captures different proposal acceptance and resulting target work.

## Reproduction and timer boundaries

The Windows file-source test compared all synthetic expert bytes, including unsorted and duplicate expert IDs, under each reader setting. The direct-path trace confirmed that the two distinct cold blobs went into their final buffers. On the seeded hardware parity case the GPU matched 6/7 reference proposal IDs and the 512-slot NPU matched 7/7. Both passed the parity test.

Use engine revision `2886b3f`. The measured Windows executable has SHA-256 `5602c6bde51e344d4693a8d16680d19eabfa15168899c44a84c3187a0af414a2`. The NPU driver was 32.0.100.5540, graph compiler 8.3 and NVIDIA driver 616.92. Each fresh process served the same five greedy requests, 12 output tokens each, including continuation and rewind. The original Q4_0 draft pack was expanded to FP16 in both NPU graphs. The target model was Coder IQ1_M. The graph cache was populated before the runs. The server used context 512, prefill 64, speculation 6, confidence 0.35, 658 effective GPU expert slots and 1 GiB of resident experts. All arms used the same target files, profile, vocabulary and fallback setting. [Scenario](scenario.json) and [shared arguments and environment](fusion.md#reproducing-the-comparison).

For a diagnostic run set all three variables below. Run the existing `serve_test.py` with a fresh log and its JSON output. Choose GPU drafting by default or add `--draft-device npu --draft-npu-model PATH_TO_FUSED_512`. Use the same executable for both expert-reader settings. Unset all three timing variables for the throughput comparison.

```powershell
$env:STRATA_TOKEN_PATH = '1'
$env:STRATA_TOKEN_PATH_READS = '1'
$env:STRATA_DECODE_TIMING = '1'
python docs/benchmarks/dflash2-npu-356h/token_path.py result.json engine.log --out joined.json
```

- Each window starts its `gap_ms` clock at the previous token flush (or decode start). A single target window can confirm multiple tokens. The sum of gaps ends at the last token flush. The engine sends DONE after its final context bookkeeping.
- Target verify wall time covers `ver.run` and acceptance. Within it the dispatch thread can wait for expert prefetch, run CPU experts and wait for the target GPU. The table shows selected components. The request-level dispatch averages printed by the engine have 0.01 ms precision.
- `read_io_ms` spans batch submission through completed OS reads on one worker. `read_scatter_ms` spans the following checks and copies. Worker durations can overlap each other. `expert_wait_ms` is the exposed wall time at the calling thread. Bytes are logical expert payload or actual bytes returned by Windows, as labeled. Physical NAND traffic is outside the scope of the Windows byte count.
- Draft CUDA events use the existing stream synchronization points. The NPU runs through Level Zero. Its context and block timers include the synchronous host calls. The final context update can occur after the last token flush. On NPU, the elapsed CUDA stream span across a whole proposal includes time the CUDA stream sits idle. The draft finish wait and individual transfer events give the intervals relevant to synchronization.
