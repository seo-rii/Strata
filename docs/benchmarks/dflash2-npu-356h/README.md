# Intel Core Ultra 7 356H and RTX 5070 Laptop GPU

The follow-up experiment profiles the candidate block, fuses five layers, specializes attention to a 512-token service and measures packed two-bit weights. [Fused graph, precision and generation results](fusion.md).

Measured on November 28, 2026 with the fork's CUDA engine 0.1.70, Windows build 26300.9711, Intel AI Boost driver 32.0.100.5540, graph compiler 8.3, CUDA 13.4 and NVIDIA driver 616.92. The machine had 31.4 GiB of usable RAM and the GPU reported 8,151 MiB. The target was the installed Flash-Next Coder IQ1_M.

## End-to-end decode

Each run used the same five native serve requests in order, with a 12-token limit each. They cover Korean, Python, a JSON tool call, a follow-up to that JSON answer, and regenerating the original JSON. Entries use the engine's emitted token count divided by total decode time, excluding prefill, warm-up and compilation. The first six runs were GPU, FP16, INT4, INT4, FP16, GPU. The groups had identical GPU expert slots and a 1 GiB resident expert RAM budget. [Scenario](scenario.json) and [per-request tokens and timing](results.json).

| Drafter | Run 1, tok/s | Run 2, tok/s | Pooled tok/s | Accepted / offered per run | Drafter VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU DFlash2 | 3.44 | 3.13 | 3.28 | 35 / 66 | 625 MiB |
| NPU FP16 | 3.38 | 3.35 | 3.36 | 38 / 53 | 285 MiB |
| NPU INT4 | 2.34 | 1.93 | 2.11 | 38 / 53 | 285 MiB |

FP16 freed 340 MiB. Its pooled throughput was 2.6% above GPU DFlash2 and fell within the spread of the two GPU runs. The 10% improvement threshold was not reached. INT4 reduced the distributed graph size from about 957 MiB to 270 MiB. It was slower on this driver. The NPU path remains opt-in.

The ordinary GPU MTP path at `--spec 4` produced 3.48 tok/s in one run, with 34 of 63 proposals accepted. The same requested cache setting produced 612 actual GPU slots with MTP and 658 with DFlash2. Increasing the DFlash2 cache from 658 to 861 actual slots (1.27 to 1.67 GiB) gave 1.70 tok/s on NPU FP16 and 2.29 tok/s on NPU INT4 in one run each. Available VRAM was close to exhaustion. Windows paging and available system memory varied between runs. These short runs characterize this laptop and this pack.

## Correctness and state

- The initial 24-token native smoke request produced the same 24 IDs on the GPU and NPU with 10 of 19 draft tokens accepted.
- Both NPU precisions produced identical emitted tokens for all five fixed-cache requests on both repetitions. GPU and NPU outputs matched on Korean, Python, JSON and regeneration. They first differed on token two of the continued conversation, after the target reused 31 of 39 prompt tokens.
- With both neural drafting and suffix lookup disabled, the continued target-only request selected token 4566 at that point. Feeding the same 40-token prefix as a fresh one-token target request selected 264. These match the two values emitted by GPU DFlash2 and NPU DFlash2 respectively. The target can therefore give both answers under different execution histories. The precise source of the difference in the original continued run remains undetermined.
- Replaying real, committed JSON inputs gave minimum normalized-row cosine 0.999835 for FP16 and 0.999839 for INT4 against the FP32 reference. The per-element RMSE was 0.05189 and 0.05323 respectively. The ring regression tested wraparound, per-row window expiration, partial commit, repeated rejection and reset. It required bitwise equality after retry and for equivalent histories.
- On one seeded 64-row case with a synthetic 4,096-token Q8 head, the actual GPU selector agreed with the FP32 reference on 6/7 tokens for GPU drafting and 7/7 for both NPU exports. The NPU FP16 and INT4 top-16 sets overlapped the GPU sets on 103/112 and 104/112 IDs. Maximum absolute confidence errors against the reference were approximately 0.268, 0.028 and 0.112 for GPU, FP16 and INT4.
- The INT4 server completed a 2,073-token prompt that crossed the ring boundary, emitting four tokens and accepting two of five draft tokens. A forced EOS stopped after one token. A STOP command cancelled a request after one emitted token and the same server successfully handled the following request. A sampled request was rejected and the next greedy request succeeded.
- The Terminal's launch plan selected the supplied pack and reported zero download bytes. The Python HTTP server used the generated FP16 config and returned HTTP 200 for a greedy chat completion with three emitted tokens. An initial start hit the Windows page-lock limit. The successful HTTP smoke used a 0.25 GiB resident expert budget and requested 384 GPU cache slots.
- A separate CUDA build with the NPU option disabled passed the same standalone GPU parity case. It selected the same six of seven reference tokens as the GPU arm of the NPU-enabled build.
- CUDA plus Intel NPU was exercised on hardware. The SYCL adapter was implemented in source. A Linux SYCL build and Intel GPU target run were not verified on this host.

## Time spent in the drafter

A standalone case with the same input buffers and Q8 head took 1.40 ms per round on the GPU, 32.28 ms on NPU FP16 and 46.55 ms on NPU INT4 over 30 warmed repetitions. Each round committed one row, computed the full draft block and ran the GPU head. No target verifier or candidate trace was active. Summed first-build times for the six graphs were 53.78 s for FP16 and 123.75 s for INT4. Observed restores of all six took 5.03 s and 1.65 s respectively. These are graph creation times, excluding other model loading.

A separate 24-token GPU profiling run recorded 14 verifier windows, 1.71 emitted tokens per window and 13 DFlash2 calls. The DFlash2 wall time was 4.677 ms per call. Profiling changes execution and this run used the engine's automatic RAM parameters. The following entries summarize selected engine counters. Some labels aggregate the same kernel across multiple layers.

| GPU profile counter | ms per round |
| --- | ---: |
| Verify window ring wait | 22.475 |
| Verify window expert pool | 1348.714 |
| Verify window host and commit | 0.158 and 0.637 |
| DFlash2 GPU stage stamps, total | 4.221 |
| Context projection and ring-write counters (`gemm:fc`, `df2_kv_ring`) | 0.261 and 0.101 |
| Block attention and output projection | 0.192 and 0.420 |
| MLP gate/up projection and down projection | 0.439 and 0.276 |
| Vocabulary head, top-k and selector hidden projection | 1.055, 0.050 and 0.011 |

## Reproduction settings

The main DFlash2 arms used `--spec 6 --draft-conf 0.35 --draft-fallback none --max-context 512 --prefill 64 --expert-cache 512 --resident-budget-gib 1 --pcie-frac 0.4 --adapt-every 0`. All used the repository's `expert-profile-coder.bin` and `draft_vocab.bin`. The environment included `STRATA_PREFILL_WARM=0`, `STRATA_ADAPT_FETCH=0`, `STRATA_PREFILL_CPU_SHARE=0` and `STRATA_ARENA_RAM_WAIT_S=0`. The original tuned selq4 pack hash was `4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c`. Use the model, vocabulary and profile hashes in the results file when comparing another system.

Run the engine through `terminal/tools/dflash2/serve_test.py --exe ENGINE --arm ARM --scenario scenario.json --out result.json --log engine.log -- <engine arguments>`. Export both precisions from the same pack. Generate the standalone parity case with 64 context rows, 4,096 head rows and seed 356. [Build and replay instructions](../../INTEL_NPU_DFLASH2.md).
