# Intel NPU drafting for Flash-Next

This opt-in backend runs the DFlash2 context projection and five draft layers on Intel AI Boost. The target GPU embeds the anchor and masks, runs the vocabulary head and selector, and verifies the proposals. Select one GPU, one request at a time, and greedy decoding. The original MTP layer remains a separate draft source.

The 356H and RTX 5070 Laptop GPU tests measured a 340 MiB reduction in drafter VRAM. FP16 was within the range of the GPU decode runs. [Measurements and parity results](benchmarks/dflash2-npu-356h/README.md).

On the same machine a five-layer fused graph reduced isolated candidate latency. Matching the graph's attention capacity to a 512-token service reduced it further. Whole-engine throughput also depends on target verification. [Matched generation runs and device timings](benchmarks/dflash2-npu-356h/fusion.md).

## Build and export

The C++ runtime calls the Intel graph extension through the system Level Zero loader. Install the Intel NPU driver and the usual Strata toolchain for the target GPU. The exporter uses Python 3.11+ and NumPy. Building, exporting and serving require no OpenVINO SDK or runtime. The direct-driver design draws on [inferzero's NPU experiment](https://github.com/rizagp/inferzero/blob/ebd3bb5fbe5229814b7816304ed61419de1ef67f/docs/npu-experiment.md).

Run these commands from the fork in a Visual Studio developer PowerShell with CUDA and Ninja available. Set the CUDA architecture to the one for your target. The example uses the RTX 5070 Laptop GPU.

```powershell
git clone https://github.com/oneapi-src/level-zero.git ../level-zero
git -C ../level-zero checkout 13f2277cea022b6a39dc31b44e70afe58ff67686
git clone https://github.com/intel/level-zero-npu-extensions.git ../level-zero-npu-extensions
git -C ../level-zero-npu-extensions checkout 2452755fff34f5dbb03b6e503fa62ee9d3dad370
cmake -G Ninja -S engine -B build-npu -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 `
  -DSTRATA_ENABLE_NPU_DRAFTER=ON `
  "-DSTRATA_LEVEL_ZERO_INCLUDE=$((Resolve-Path ../level-zero/include).Path)" `
  "-DSTRATA_NPU_GRAPH_INCLUDE=$((Resolve-Path ../level-zero-npu-extensions).Path)"
cmake --build build-npu --target strata strata-npu-replay dflash2_parity
python -m pip install numpy
python terminal/tools/dflash2/export_npu.py drafter.pack df2-fp16
python terminal/tools/dflash2/export_npu.py drafter.pack df2-int4 --weights int4
python terminal/tools/dflash2/export_npu.py drafter.pack df2-fused --layout fused
python terminal/tools/dflash2/export_npu.py drafter.pack df2-512 --layout fused --context-capacity 512
python terminal/tools/dflash2/export_npu.py drafter.pack df2-512-int2 --layout fused --context-capacity 512 --weights int2
```

The default export writes separate graphs for the context projection and each of the five candidate layers. The fused layout writes two XML/BIN pairs. All five candidate layers share one graph and keep their intermediate hidden rows on the NPU. Select either directory with the same engine flag. Both layouts record the DF2P SHA-256 in the manifest. Use the same pack for export and for inference. INT4 retains the Q4_0 matrix codes with group scales and requires a Q4_0 backbone. The GPU reads the selector from the original pack. SYCL requires its regular bf16-selector pack and a separate export made from that pack.

## Run

The experimental INT2 export requantizes the drafter's Q4_0 projection matrices to four signed levels per 32 weights. It stores four codes per byte and a FP16 group scale. The Intel driver compiles the U2 constants and FP16 arithmetic. On the 356H the exported weights were 150 MiB and the compiled graph cache was 972 MiB. The GPU selector keeps the original pack. Use this option to test the size and acceptance trade-off.

For a service configured with `--max-context 512`, the 512-slot export reduces the number of padded keys and values in attention. Every visible token fits within those slots. Startup checks the requested context limit. Use the full 2,064-slot export for longer sessions and sliding-window decoding.

Add these options to a working, single-GPU Flash-Next native engine command. Supply the same draft vocabulary and confidence as your GPU baseline.

```text
--spec 6 --draft dflash2 --draft-model drafter.pack --mtp-draft-vocab draft_vocab.bin
--draft-conf 0.35 --draft-fallback none --draft-device npu --draft-offload backbone --draft-npu-model df2-fp16
```

Startup prints `NPU backbone + GPU head/selector` and reports compile or restore time for each graph. Each machine creates its own `.cache` in the export directory when writable. The cache key includes the IR, weights, compiler, device UUID and driver version. Keep the XML/BIN files and manifest together when moving the model.

The Terminal from this branch supports the same choice. Select the local build with `components add-build` before using `launch`. This command makes it the selected engine on that PC. A packaged Terminal from another revision may have different flags.

```powershell
python terminal/strata.py components add-build build-npu --backend cuda
python terminal/strata.py launch --model-path <gguf-folder> --drafting dflash2 `
  --draft-device npu --draft-offload backbone --draft-npu-model df2-fp16 --parallel 1 `
  --set "draft-model=$((Resolve-Path drafter.pack).Path)"
```

Send API requests with `temperature: 0`. A sampled request receives an error and the server can accept the next greedy request. Device or model initialization errors stop startup. A device error during a request ends the engine with an error. Restart it before the next request. Select `--draft-device gpu` to clear the saved NPU path.

## State and data movement

The context graph consumes up to eight committed rows of five target taps. The NPU driver allocates ten persistent host-accessible K/V planes, totaling 40.31 MiB. Each committed row contributes 50 KiB of FP32 taps from the GPU. After projection, the host writes 20 KiB of new FP16 K/V into those planes per row. Block execution reads the same buffers. Its temporary K/V is private to that block. Strata transfers 80 KiB of anchor/mask embeddings and 80 KiB of normalized rows per block. These byte counts describe Strata's explicit transfers. Driver-internal traffic was not measured.

Absolute row tags implement the 2,048-token sliding window over 2,064 slots. On rewind, tags at or beyond the shared prefix are invalidated. A resumed conversation whose old rows were evicted starts drafting with the surviving context. Target checkpoints, accepted tokens and rollback remain under the existing verifier. The command list synchronizes at graph boundaries. Cancellation takes effect at an engine window boundary.

## Reproduce and compare

For a fused graph, `STRATA_DF2_NPU_WARM_BLOCK=1` executes one scratch block before serving. On Windows, `STRATA_DF2_NPU_MAPPED_CACHE=1` opens cached native images through a read-only file mapping and keeps that mapping alive until graph destruction. `STRATA_DF2_NPU_TURBO=block` requests the Intel turbo queue hint during block execution. A value of `1` requests it for the lifetime of the queue. The hint and its effect depend on the driver and available package power. [Matched 356H performance and hardware counters](benchmarks/dflash2-npu-356h/cpu-memory.md).

To measure time through token confirmation, enable `STRATA_TOKEN_PATH=1`, `STRATA_DECODE_TIMING=1` and, on Windows, `STRATA_TOKEN_PATH_READS=1` during a serve request. The engine logs transfer times, target verification and cold expert reads. Eligible unbuffered Windows decode reads go straight into their final expert buffers by default. `STRATA_PACKED_STAGE_IO=0` selects the previous reader for comparison. [356H measurements and trace reader](benchmarks/dflash2-npu-356h/token-path.md).

`STRATA_DF2_NPU_TRACE` names a new directory. Set it during a greedy request to capture the committed taps, block embeddings, and normalized outputs. Then unset it before replay. The optional Python comparison needs PyTorch, NumPy, safetensors, and the checkout's GGUF Python reader.

```powershell
$env:STRATA_DF2_NPU_TRACE = "$PWD/trace"
# Run the engine with the NPU options above.
Remove-Item Env:STRATA_DF2_NPU_TRACE
build-npu/strata-npu-replay df2-fp16 drafter.pack trace/trace.txt
build-npu/strata-npu-replay df2-fused drafter.pack trace/trace.txt --bench-block 50
python terminal/tools/dflash2/compare_npu.py drafter.pack trace/trace.txt
python terminal/tools/dflash2/check_npu_ring.py build-npu/strata-npu-replay.exe df2-fp16 drafter.pack
```

The trace stores little-endian FP32 tensors. Its commands are `commit <position> <count> <taps-file>`, `block <position> <embeddings-file> <output-file>` and `rewind <prefix>`. Replaying writes each output file. A live capture also writes the corresponding `*-expected.f32`. The ring check covers repeated proposals, partial commits, wrapping, expiration and reset.

To compare GPU and NPU backbones with the very same taps, anchor, mask and head, generate one standalone case. It includes the PyTorch reference rows and selector output. Both engine runs use the original GPU head and selector implementation.

```powershell
python terminal/tools/dflash2/mk_parity_case.py --pack drafter.pack case.bin 64 4096 356
build-npu/dflash2_parity drafter.pack case.bin 12
build-npu/dflash2_parity drafter.pack case.bin 12 df2-fp16
build-npu/dflash2_parity drafter.pack case.bin 12 df2-int4
```

For the top-16 candidates, set `STRATA_DF2_CANDIDATES` to a different TSV file for each device. Each line contains the absolute position, anchor ID, candidate row, selected token, selector confidence and 16 vocabulary IDs. `STRATA_SPEC_TRACE` records the verifier's accepted prefix in serve mode. Leave both unset when measuring speed.
