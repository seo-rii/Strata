# Fused DFlash2 on Core Ultra 7 356H

The Intel NPU ran the five DFlash2 candidate layers in one Level Zero graph. The RTX 5070 Laptop ran the same Coder target, vocabulary head, selector and verifier in every arm. The GPU baseline also ran the draft backbone on the RTX. Measurements were taken on November 28, 2026 with Intel AI Boost driver 32.0.100.5540 and graph compiler 8.3.

The follow-up measured transfers, target verification and cold expert reads through token confirmation, then repeated the GPU and NPU generation comparison after changing the Windows reader. [Token path measurements](token-path.md).

## Candidate block

The input came from a real target trace with 20 committed rows. Each measurement restored the same eight input embeddings before executing the block. Each pass discarded six warm-up iterations and timed 50 iterations. The paired passes ran A, B, B, A. Model loading, driver compilation and target inference were outside these timings.

| Paired experiment | First pass, median ms | Second pass, median ms |
| --- | ---: | ---: |
| Five graphs, 2,064 slots | 27.286 | 27.774 |
| One graph, 2,064 slots | 25.661 | 26.023 |
| One graph, 2,064 slots, second experiment | 25.707 | 25.622 |
| One graph, 512 slots, second experiment | 19.426 | 19.024 |

Fusion reduced the mean of the two block medians by 6.1%. Specializing the fused graph to the service's maximum context reduced it by another 25.1% in the second experiment. The full and 512-slot fused graphs produced byte-identical hidden rows on this trace. Their minimum row cosine against the original pack in FP32 PyTorch was 0.999820. The existing split FP16 path scored 0.999835.

For a 512-token service the fixed attention score width drops from 2,072 to 520, including the eight proposal rows. Each fused invocation takes ten FP16 committed K/V planes. Their total input extent drops from 40.31 MiB to 10.00 MiB. These sizes describe graph inputs. The amount physically moved depends on the compiler. An export with 512 slots checks the engine's maximum context at startup. Full exports retain the original 2,048-token sliding window.

### Where the device spends time

A separate Level Zero task trace instrumented layer 0 of the original split graph, with the same 20 committed rows. The driver returned 7,529 tasks spanning 8.093 ms. Within that span at least one DMA task was active for 7.292 ms, a DPU compute task for 1.312 ms and a software task for 0.468 ms. For each category, overlapping intervals were counted once. Different categories can overlap. The trace does not distinguish DRAM traffic from on-chip copies or measure the uninstrumented layer's latency.

| Layer-0 operations | At least one task active, ms | At least one DMA active, ms |
| --- | ---: | ---: |
| MLP gate, up and down projections | 2.290 | 2.275 |
| Attention Q × K and softmax probabilities × V matmuls | 1.772 | 1.752 |
| Query, key, value and output projections | 1.276 | 1.261 |

The attention dimension experiment isolates the cost of masked context slots. MLP projections still process the same weights after this optimization. The trace stores the task name, engine enum (DPU 1, software 2, DMA 3), start and duration in nanoseconds. [Driver task trace](layer0-tasks.tsv.gz).

## Generation measurements

Each fresh engine process served the same five greedy requests with a limit of twelve output tokens per request, including a follow-up and a rewind. Every arm used the same original drafter pack, draft vocabulary, expert profile, confidence 0.35, speculative width 6, maximum context 512, prefill 64, 658 actual expert slots and 1 GiB of resident experts. The engine ran one request at a time. The first series used build `6187810` and the context-capacity series used `170dc8c`. Each series remeasured its own GPU baseline. [Request token IDs](scenario.json).

Throughput divides the number of actual output tokens by the sum of the engine's decode times. The prompt-plus-decode column also includes engine-reported prefill. Startup and compilation precede READY and are excluded. [Per-request tokens, timing, acceptance and device diagnostics](fusion-results.json).

| Series | Draft backbone | Decode tok/s by run | Pooled decode tok/s | Prompt + decode tok/s | Accepted / offered, total |
| --- | --- | --- | ---: | ---: | --- |
| F | GPU DFlash2 | 2.39, 3.29, 3.75 | 3.03 | 1.93 | 105 / 198 |
| F | NPU split FP16 | 2.38, 2.65, 3.48 | 2.77 | 1.80 | 114 / 159 |
| F | NPU fused FP16, 2064 | 3.70, 2.40, 3.61 | 3.12 | 1.95 | 114 / 159 |
| S | GPU DFlash2 | 3.02, 2.79, 3.49 | 3.07 | 1.99 | 105 / 198 |
| S | NPU fused FP16, 2064 | 2.85 | 2.85 | 1.82 | 37 / 56 |
| S | NPU fused FP16, 512 | 1.92, 2.02, 2.67 | 2.16 | 1.40 | 113 / 162 |

Full-ring fusion was +2.8% versus the GPU in series F. Its per-run range overlapped the GPU range. The 512-slot specialization was -29.9% versus the GPU in series S. Shortening the NPU block did not yield a consistent generation speedup. The GPU and NPU FP16 arms produced identical token IDs for four requests. Their follow-up diverged at output token two. Split and fused FP16 produced the same final tokens throughout both series.

The target remained expensive. The engine counted 81,142 MB of logical expert file reads across a representative NPU run and 89,535 MB across its GPU counterpart, including prefill. Windows can satisfy those reads from the OS cache. The device profile measures candidate work only, so it cannot explain the full decode difference or assign it to SSD latency.

## Precision and proposal quality

The installed target's two GGUF shards report `general.file_type = 31` (MOSTLY_IQ1_M). Counting all 1,224 tensor headers found zero `IQ1_M` tensor types. The input embedding uses IQ4_XS, the output head uses Q6_K and layer 1's expert gate uses IQ2_S. The independent 603M-parameter DFlash2 pack stores projection matrices in Q4_0. The FP16 export expands those existing values. INT4 retains the original four-bit matrix codes and group scales. Both paths keep the selector from the original pack on the GPU. [Drafter provenance and hash](../../../terminal/data/dflash2-tuned/NOTICE.md).

The INT2 experiment fits four signed levels (-3, -1, +1, +3) with one FP16 scale per 32 coefficients. It packs four unsigned level indices into each byte. In a separate W1 control each coefficient took its sign times the group's mean absolute weight. Both experiments quantized all backbone Q4_0 matrices, including the context projection. Norms, convolution bases, target and GPU selector retained their original weights. The W1 control expanded the levels into FP16. The groupwise W1 method has a different codebook from GGUF IQ1_M.

On driver 8.3 a matrix microbenchmark used activations of shape 8 × 2,560 and a 2,560 × 2,560 matrix. A rank-three U2 constant yielded non-finite results. Storing the matrix as a rank-two U2 constant, converting it to FP16 and then grouping the coefficients produced the same result as the expanded FP16 reference. Both compiled binaries were **byte-identical**, 13,240,832 bytes, SHA-256 `c1b2ee8f662c2031cba8955551a0d638fc082151dedc8eb2bf425b43773c69a9`. The canonical U1 test graph failed to compile on this driver. A CPU check of the original U1 and U2 IR matched their expanded reference using the corresponding bit order. The compiled-image result applies to the tested matmul pattern and driver.

| 512-slot draft representation | Graph weights, MiB | Compiled blobs, MiB | Real-trace minimum cosine | Accepted / offered, total | Pooled decode tok/s |
| --- | ---: | ---: | ---: | --- | ---: |
| Original Q4_0 expanded to FP16 | 956.6 | 923.3 | 0.99982 | 113 / 162 | 2.16 |
| Original Q4_0 packed INT4 | 269.3 | 515.3 | 0.99986 | 35 / 60 | 3.00 |
| Requantized, packed INT2 | 149.8 | 971.7 | 0.38438 | 36 / 74 | 2.65 |
| Two-bit levels expanded to FP16 | 956.6 | 971.7 | 0.38430 | 18 / 37 | 2.75 |
| One-bit levels expanded to FP16 | 956.6 | 971.7 | 0.01747 | 0 / 51 | 1.62 |

FP16 had three serve passes and packed INT2 had two. INT4 and each expanded low-bit control had one pass. All passes used the same five requests. Lowering the backbone precision sharply reduced proposal agreement. On a separate seeded case with 64 context rows and a Q8 head, the 512-slot FP16 graph matched all seven reference tokens, GPU DFlash2 matched six, and both packed INT2 and the W1 control matched zero. The low-bit models missed the original parity threshold. These five prompts do not establish model-wide acceptance or final-answer quality.

The bounded model passed hardware replay at its final slot, partial commit, repeated block, rewind and reset. The full fused model also passed wrap-around and expiry tests against PyTorch. Starting a 512-slot model with a 513-token maximum, committing past its end and replaying an out-of-range block each produced an explicit error.

Warmed candidate medians in two opposite-order passes were 19.45 and 18.24 ms (fused-512), 31.04 and 30.98 ms (fused-512-int4), 16.75 and 16.81 ms (fused-512-u2). Each pass used 50 samples.

## Reproducing the comparison

Export the original DF2P pack from the fork and build with `STRATA_ENABLE_NPU_DRAFTER=ON`. Use the same engine executable for both arms of a comparison.

```powershell
python terminal/tools/dflash2/export_npu.py drafter.pack df2-full --layout fused
python terminal/tools/dflash2/export_npu.py drafter.pack df2-512 --layout fused --context-capacity 512
python terminal/tools/dflash2/export_npu.py drafter.pack df2-w2 --layout fused --context-capacity 512 --weights int2
python docs/benchmarks/dflash2-npu-356h/requantize.py drafter.pack df2-w1-fp16 --bits 1
build-npu/strata-npu-replay df2-512 drafter.pack trace/trace.txt --bench-block 50
```

For generation use `terminal/tools/dflash2/serve_test.py` with this directory's `scenario.json`. Set `STRATA_PREFILL_WARM`, `STRATA_ADAPT_FETCH`, `STRATA_ARENA_RAM_WAIT_S` and `STRATA_PREFILL_CPU_SHARE` to zero. Pass these common engine arguments, substituting the installed target GGUF and pack paths. The GPU run uses the default GPU drafter. To test an NPU export, append `--draft-device npu --draft-npu-model DIRECTORY`. [Build instructions](../../INTEL_NPU_DFLASH2.md).

```text
--native FIRST_TARGET_SHARD --pack TARGET_PACK --max-context 512 --expert-cache 512
--expert-profile terminal/data/expert-profile-coder.bin --spec 6 --prefill 64 --draft dflash2
--draft-model drafter.pack --mtp-draft-vocab terminal/data/draft_vocab.bin --draft-fallback none
--draft-conf 0.35 --adapt-every 0 --resident-budget-gib 1 --pcie-frac 0.4
```
