# DFlash2 proposals, CPU clocks and memory traffic on the 356H

The previous study found 3.978 vs 3.323 output tokens/s on the Korean and Python requests with GPU and 512-slot NPU drafting. This follow-up used the same two requests, in the same order, including the first proposal of a freshly started server. They are the first two entries in the original five-request scenario. Each emits 12 tokens. We kept the Coder IQ1_M target, FP16 fused NPU graph, draft vocabulary, confidence, speculative width, context limit, packed expert reader and memory budgets from that comparison. [Previous result and engine arguments](token-path.md).

With ordinary serving and all diagnostics off, warming the first NPU block before READY raised decode throughput from 3.365 to 3.772 tokens/s (+12.1%). GPU DFlash2 reached 3.850 in the same counterbalanced series. The warmed NPU difference was -2.0% for decode and -3.8% with prompt processing included. The historical 16.5% run predates the hardware counters. The new runs measure the mechanism and its variability on this machine.

A second series tested file mapping with one executable. The warmed NPU reached 4.030 tokens/s with mapped graph images and 3.757 with private copies (+7.3%). GPU DFlash2 reached 3.245 tokens/s in this series, with individual runs from 2.70 to 3.79. The +24.2% NPU lead applies to this three-run comparison. The change in GPU throughput between series limits how precisely either margin can predict another run.

## Time on the proposal path

All costs below are wall milliseconds per **output token**. The target columns on the right are contained within target verification. Each cell pools two traced processes (48 output tokens). The pilot used a median sampling interval around 16 ms. The second series used the higher-rate sampler. Phase attribution uses the engine clock in either series.

| Series and draft | Decode | Candidate launch to result | Target verify | ↳ Cold expert wait | ↳ CPU experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot, GPU | 248.5 | 1.0 | 247.2 | 185.4 | 52.1 |
| Pilot, NPU, original | 276.9 | 22.7 | 253.5 | 192.6 | 51.3 |
| Pilot, NPU, warmed | 271.4 | 12.5 | 258.2 | 195.2 | 53.2 |
| Pilot, NPU, queue turbo | 277.0 | 16.5 | 259.8 | 195.5 | 54.1 |
| Pilot, NPU, warmed + queue turbo | 459.8 | 9.1 | 448.8 | 240.1 | 195.8 |
| Repeat, GPU | 354.3 | 0.9 | 353.2 | 303.9 | 39.9 |
| Repeat, NPU, original | 301.8 | 23.9 | 277.2 | 198.2 | 68.7 |
| Repeat, NPU, warmed | 291.5 | 12.5 | 278.3 | 201.7 | 66.5 |
| Repeat, NPU, warmed + turbo per block | 401.0 | 10.0 | 390.2 | 323.3 | 56.8 |

In the pilot, original NPU minus GPU was +28.4 ms/token end to end, +21.7 in candidate generation, and +6.3 in verification. The first cold block calls took 257.4 and 258.8 ms in the two NPU processes. The warmed first calls took 30.6 and 31.1 ms. After the first call the median was 31.8 ms without warm-up and 30.6 ms with it.

In the repeat, original NPU minus GPU was -52.5 ms/token end to end, +22.9 in candidate generation, and -75.9 in verification. The first cold block calls took 273.5 and 296.7 ms in the two NPU processes. The warmed first calls took 30.5 and 30.4 ms. After the first call the median was 32.8 ms without warm-up and 30.2 ms with it.

In the archived study the clean 3.978 vs 3.323 tok/s rates correspond to 49.6 extra ms/token. Its separate instrumented pair of runs per arm already showed an NPU increase of 19.2 ms/token in the draft stage and 16.6 ms/token in verification. Those were different processes from the clean speed runs. In every verification trace in the new comparison, the six Korean windows fetched 8.027 GB of cold expert payload and the four Python windows fetched 9.782 GB.

The scratch block before READY took a median of 57.0 ms in the clean warmed runs. This moves work ahead of the first proposal; the first confirmed token is produced by a target window before any candidate block.

Detailed standard-queue measurements put 0.08 ms/call in graph submission and 30.24 ms/call in waiting for completion. The fence includes scheduling and device work. Separate DPU instruction time would require an on-device task trace.

The graph stages run synchronously on the Intel NPU. Target verification starts after the GPU head and selector finish. The elapsed block time includes submission, execution and the Level Zero fence. The candidate interval also includes the context projection, transfers, head and selector. Target verification includes synchronous cold expert reads, CPU expert work and GPU waits. Each emitted token carries a share of these costs. The first target window in each request has no preceding proposal.

## Does the previous block change target performance?

The intervention used the real NPU graph, GPU head and target verifier. We captured the eight sets of block embeddings and NPU output rows for the two requests. A separate benchmark build loaded them before serving. On each proposal it checked the position and input embeddings byte for byte. One condition ran the five NPU layers and the other slept. Both sent the same recorded hidden rows to the real GPU head. The graph, allocations, NPU context processing, transfers, model weights and verifier stayed resident in both conditions.

Each control assigned four block positions to computation and four to sleep. A second fresh process used the complementary assignment. The test waited until the end of a common time budget in both conditions and placed active computation near the end using a previously measured block duration. This allows a comparison of the *next* target window with identical work and similar time since the preceding token. The added delay is specific to this intervention. All generation speeds below come from ordinary serving without the fixture.

Four complementary pairs of fresh processes gave 32 active/idle comparisons matched by request and target-window index. Both conditions produced the same tokens and verified the same row counts and cold expert bytes for every matched window. All eight control processes used a warmed block and the standard NPU queue. Actual mean holds were 80.53 ms (compute) and 80.54 ms (sleep). The median interval from the end of actual computation to the end of the hold was 0.16 ms. The active-span and matched idle-span rows use the same duration and position within the hold when both endpoints fit.

| Interval | Mean ms | IA module GHz | Package reads, GB/s | Package writes, GB/s |
| --- | ---: | ---: | ---: | ---: |
| Actual graph execution including its fence | 30.1 | 2.641 | 38.03 | 5.17 |
| Matched segment of idle hold | 30.1 | 2.490 | 9.43 | 2.45 |
| First 50 ms of verify after active | 50.0 | 3.821 | 16.34 | 8.79 |
| First 50 ms of verify after idle | 50.0 | 3.837 | 17.59 | 9.06 |
| Whole verify after active | 768.9 | 3.877 | 16.45 | 8.28 |
| Whole verify after idle | 725.4 | 3.916 | 17.46 | 8.59 |
| Verify interior after active | 708.9 | 3.879 | 16.35 | 8.19 |
| Verify interior after idle | 665.4 | 3.922 | 17.43 | 8.54 |

The mean following-window difference was +43.4 ms (+6.0%). The four paired-process estimates, each averaging over the same eight windows, were +6.2, -14.9, +152.1, +30.4 ms. Across all 32 individual matched windows the median difference was +6.8 ms and 18 had a positive difference. Mean synchronous expert waits were 535.0 ms after active and 522.5 ms after idle. This intervention estimates the combined carry-over from block execution at a matched delay. The clock and bandwidth columns are observations under that intervention. They cannot assign independent causal coefficients to clock speed, memory-controller traffic or other package activity.

## Generation with instrumentation off

Each of the four configurations occupied each of the four positions once in four blocks of fresh processes. Each row covers 96 output tokens. The service saw 14/22 accepted/offered candidates per process and identical output IDs in all arms.

| Draft configuration | Clean runs, decode tok/s | Pooled decode tok/s | Prompt + decode tok/s | Median launch to READY, s | Median launch to first token, s |
| --- | --- | ---: | ---: | ---: | ---: |
| GPU DFlash2 | 4.29, 3.86, 3.52, 3.81 | 3.850 | 2.242 | 11.54 | 14.33 |
| NPU, original | 2.79, 3.25, 3.70, 3.96 | 3.365 | 2.029 | 20.32 | 23.48 |
| NPU, warm before READY | 3.79, 3.64, 3.64, 4.04 | 3.772 | 2.157 | 19.89 | 23.15 |
| NPU, warmed + turbo during each block | 2.16, 3.54, 3.89, 3.96 | 3.184 | 1.960 | 19.45 | 22.50 |

The warm-up runs the already initialized fused block once on scratch buffers before requests arrive. The first measured request therefore pays a smaller first-proposal cost. The local result measures these short requests, including server startup separately above. The turbo experiment creates a turbo-hinted immediate list only for the block and releases it after the fence. This includes the queue setup and release overhead during regular inference.

### File-backed native graph cache

A separate three-by-three order rotation compared the Windows cache changes using one executable. Each arm produced 72 tokens. The warmed NPU could read the same native graph image from a file mapping while keeping its address valid until graph destruction. The private-buffer arm retained a separately allocated aligned copy. Both used the standard queue.

| Draft configuration | Clean runs, decode tok/s | Pooled decode tok/s | Prompt + decode tok/s | Median launch to READY, s | Median launch to first token, s |
| --- | --- | ---: | ---: | ---: | ---: |
| GPU DFlash2 | 2.70, 3.79, 3.45 | 3.245 | 2.046 | 9.76 | 12.55 |
| NPU, warmed + private cache | 3.74, 3.87, 3.66 | 3.757 | 2.181 | 17.80 | 20.99 |
| NPU, warmed + mapped cache | 3.90, 3.83, 4.41 | 4.030 | 2.311 | 18.36 | 21.14 |

At READY, median private committed memory for the NPU process changed from 13.58 to 12.68 GiB. Working sets were 3.57 and 3.57 GiB respectively, sampled at the first observation after READY. Mapped vs private decode was +7.3% and mapped vs its same-series GPU was +24.2%. The two mapped blobs totaled 968,192,016 bytes.

Both cache paths reproduced the captured hidden rows byte for byte for all eight real proposals on the local NPU. The hardware parity program passed on GPU, warm NPU, warm mapped NPU and warm scoped-turbo NPU. A two-token generation also completed through the local launcher with its default warm profile and with the mapped profile.

## Measuring clocks and memory traffic

On Windows the public Intel PMT interface exposed the Panther Lake Punit endpoint with GUID `0x03086000`. A separate process sampled it through a read-only handle. Each record contains the midpoint and duration of the device read on the same Windows QPC clock as the engine. Containers 258 and 259 count memory-controller writes and reads in 32-byte units. Containers 4–7 report eight IA module clock ratios in 100 MHz units. The reported clock averages the modules returning a nonzero ratio and weights each interval by duration. It measures the hardware module clocks, including periods when the expert pool is waiting. The file includes all eight ratios and the reporting fraction. [Intel PTL field definitions](https://github.com/intel/Intel-PMT/blob/6359a3503e67d30947745b0349805a5e0602ef7e/xml/PTL/0/ptl_aggregator.xml) and [Intel's Windows PMT read interface](https://github.com/intel/compute-runtime/blob/eb4e971b04de7537fea735faa6ee4cdfb160640d/level_zero/sysman/source/shared/windows/pmt/sysman_pmt_helper.h).

The sampler interpolates cumulative counters at phase boundaries. For clock ratios it integrates the linearly interpolated samples. Read and write rates cover the whole SoC, including other clients and DMA. Short intervals can fall between samples, especially on the GPU proposal path. Per-window sample counts and a verifier interval trimmed by 30 ms at each end are included for checking boundary sensitivity. The test does not hold CPU ratios or memory-controller speeds fixed independently.

The higher-rate runs also measured the CPU and memory traffic within the verifier. Rates below pool phase durations across two runs of each configuration. Per-layer prefetch and CPU samples use interpolated endpoints; some individual calls are shorter than a sampling period. The whole-verifier and trimmed-verifier results have substantially longer observation windows.

| Configuration and phase | Mean ms per call | IA module GHz | Package reads, GB/s | Package writes, GB/s |
| --- | ---: | ---: | ---: | ---: |
| gpu, verify | 671.1 | 3.880 | 15.55 | 7.36 |
| gpu, expert read | 9.9 | 3.875 | 14.57 | 8.31 |
| gpu, expert pool | 3.5 | 3.899 | 18.00 | 4.98 |
| warm, block | 30.4 | 2.974 | 35.69 | 5.50 |
| warm, verify | 579.5 | 3.899 | 14.40 | 8.10 |
| warm, expert read | 9.5 | 3.902 | 13.52 | 8.55 |
| warm, expert pool | 2.0 | 3.890 | 17.75 | 6.43 |
| mapped, block | 31.0 | 2.954 | 37.63 | 5.48 |
| mapped, verify | 672.9 | 3.887 | 14.57 | 7.26 |
| mapped, expert read | 9.6 | 3.906 | 14.21 | 8.42 |
| mapped, expert pool | 3.9 | 3.842 | 15.00 | 4.54 |

As a units check, 12 memory copies of 128 MiB requested 1.61 GB each way. Package counters advanced by 3.28 GB read and 2.24 GB written during the copy. In the adjacent 201 ms idle reference they advanced by 3.72 and 1.29 GB. Other system clients contributed traffic during this experiment.

[Run-level calculations](cpu-memory-results.json) and [trimmed engine traces, raw PMT samples and all output token IDs](cpu-memory-runs.zip). The archive contains copies of the samples immediately outside each request so phase boundaries can be interpolated again.

## Reproduction

Use the build and argument list in the preceding report. The primary four-way comparison used revision `e976d32`. The mapped-cache comparison and high-resolution matched controls used `262cf7d`. The results JSON records the executable hashes, including the earlier pilot build. For the standard engine set `STRATA_TOKEN_PATH=1` and `STRATA_DECODE_TIMING=1` only in diagnostic runs. `STRATA_TOKEN_PHASE_DETAIL=1` also times synchronous expert prefetch, CPU pool execution, NPU submission and its completion fence.

```powershell
$bench = 'docs/benchmarks/dflash2-npu-356h'
python -c "import json,pathlib; p=pathlib.Path('$bench/scenario.json'); s=json.loads(p.read_text()); s['requests']=s['requests'][:2]; pathlib.Path('pair.json').write_text(json.dumps(s))"
$env:STRATA_TOKEN_PATH = '1'
$env:STRATA_DECODE_TIMING = '1'
python "$bench/pmt_phase.py" --out samples.csv -- python terminal/tools/dflash2/serve_test.py --exe $engine --arm GPU --scenario pair.json --out serve.json --log engine.log -- @engineArgs
python "$bench/join_phases.py" join serve.json engine.log samples.csv joined.json
```

To build the control executable, configure the engine with `STRATA_NPU_BLOCK_CONTROL=ON` as well as the NPU backend. Capture a real pass with `STRATA_DF2_NPU_TRACE` pointing at a new directory. Use the measured block durations from a warmed pass of the same scenario to make the fixture. Set `STRATA_BENCH_NPU_CONTROL` to the fixture and `STRATA_BENCH_NPU_MASK` to a schedule such as `10100101`. Run its complement with the same setup. Restore the standard build for timing. The sampler requires the Windows Intel PMT driver and the matching Panther Lake Punit GUID.

```powershell
python "$bench/join_phases.py" fixture capture warm-engine.log capture/fixture.txt
```
