# DFlash2 acceptance experiment

Build, export and replay the Intel NPU backend using the [Intel NPU drafting guide](../../../docs/INTEL_NPU_DFLASH2.md).

Research tooling, not shipped with the app. It measures how many tokens per round the incoai DFlash2 drafter for
Qwen3.8-Flash-Next would accept on Strata's quantized target. The measurement is offline, from hidden states the
engine dumps. It is for developers who want to repeat or extend the experiment.

Pass `--work-dir` to `run_eval.py`. For the optional upstream model comparison, set
`STRATA_DF2_WORK_DIR` and `STRATA_DF2_REFERENCE_MODEL`. The remote lab harness
reads `STRATA_DF2_SSH_HOST` and `STRATA_DF2_REMOTE_DIR` and uses the same local
work directory. Its legacy runner expects the lab's engine and pack layout.
The NPU replay and parity tools take their files and directories on the command line.

## Engine variables

Both are off unless set.

| Variable | Effect |
| --- | --- |
| `STRATA_TAP_FILE=<file>` | Writes `pos, token, taps` records. `Verifier::record_window` copies each verified row's completed layer output (the mean of the 4 hyper-connection streams, the quantity the drafter was trained on) and `Verifier::run` appends it. |
| `STRATA_TAP_LAYERS` | Layers to tap, default `5,15,25,35,45`. Used with `STRATA_TAP_FILE`. |
| `STRATA_SPEC_T_CYCLE=1,2,...,8` | CLI bench only. The verify window size cycles; the report line `window cost (ms/round)` gives the cost of each width. |

## Scripts

| Script | Purpose |
| --- | --- |
| `mk_prompts.py` | Builds chat-template prompt ids with the server's own tokenizer and template. |
| `orch.py <prompt> <max_new> [gen,genf,genfm,tap]` | Drives `run_one.ps1` on the test box: free generation (ids and MTP statistics), the same text with MTP only, and the teacher-forced tap dump with oracle drafts (`--spec 8 --spec-oracle --spec-follow`, a 2-token prompt, because a native pack never starts the speculative loop from a 1-token prompt). |
| `dflash2_ref.py` | Plain-torch port of z-lab's `DFlash2DraftModel`, with the target's embedding and head dequantized from the GGUF. `test_port.py` checks it against the original. |
| `run_eval.py` | Walks the tap file with a few block sizes. |
| `run_all2.py` | Evaluates every position, resumable: per-anchor correctness and the selector's confidences. |
| `analyze2.py`, `final_tables.py` | Moved to [history/tools/dflash2](../../../docs/history/tools/README.md): policies, and speed estimates from the measured window costs. They read result files that only exist in `C:\dflash2-work` on the original PC. |
