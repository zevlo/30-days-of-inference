# Day 06: FP8 KV-Cache Compression on Ampere (2026-12-08)

- **Goal:** Test `--kv-cache-dtype fp8` on the 6 GB RTX A2000 (`sm_86`, Ampere) in `vllm:v0.34.0` to observe attention backend selection, measure KV-cache capacity gains at `--max-model-len 8192`, test whether FP8 unlocks Day 5's blocked `4096`-context CUDA Graph setup, and benchmark decode speed vs. BF16.
- **What I did:**
  - Paused ArgoCD `selfHeal` on both `root` and `vllm`, then patched `deploy/vllm` to `--kv-cache-dtype fp8` and `--max-model-len 8192` under `--enforce-eager` at `--gpu-memory-utilization 0.90`.
  - Captured startup logs (`startup-fp8-eager.txt`), verified output coherence via `curl`, and ran `scripts/day04_batch_curve.py` (`run-fp8-eager.txt`).
  - Tested combining `--kv-cache-dtype fp8` with CUDA Graphs (`--compilation-config '{"cudagraph_capture_sizes": [1, 2, 4]}'`) at `--max-model-len 4096` for both `0.90` and `0.95` GPU memory utilization; both hit `ValueError: No available memory for the cache blocks` (`startup-fp8-cudagraphs-oom.txt`).
  - Re-enabled ArgoCD `selfHeal` on `vllm` and `root` and verified clean rollback to the BF16 `--enforce-eager` baseline (`FLASH_ATTN`, `8,570` KV tokens).
- **Numbers / Result:**

### Startup and Memory Comparison (`phi-4-mini-instruct-awq4`, RTX A2000 6 GB)

| Metric | BF16 Eager (Day 05) | FP8 Eager (Day 06) | FP8 + CUDA Graphs `[1, 2, 4]` |
| :--- | ---: | ---: | ---: |
| Attention Backend | `FLASH_ATTN` (`bfloat16`) | `FLASHINFER` (`float8_e4m3fn` KV) | `FLASHINFER` (`float8_e4m3fn` KV) |
| GPU Mem Util | 0.90 (`5.10 GiB`) | 0.90 (`5.10 GiB`) | 0.90 / 0.95 (`5.10` / `5.38 GiB`) |
| Max Model Len | 4,096 | 8,192 (LongRoPE active) | 4,096 (OOM: 0 KV blocks) |
| Model Weights | 2.73 GiB | 2.73 GiB | 2.73 GiB |
| Transient Activations Kept | 0.58 GiB (`0.12 GiB` peak) | 0.57 GiB (`0.40 GiB` peak) | 1.16 GiB (`1.16 GiB` peak) |
| Usable KV Cache | 1.06 GiB (136 blocks / 8,570 tok) | 0.69 GiB (176 blocks / 11,176 tok) | 0.00 GiB (0 blocks; Torch cap 4.98 GiB) |
| Engine Init Time | 13.46 s | 13.22 s | Failed after `18.67 s` compile + `1 s` capture |

### Eager Mode Latency and Throughput (`scripts/day04_batch_curve.py`, `max_tokens=120`)

| Conc | BF16 TTFT p50 | FP8 TTFT p50 | BF16 ITL p50 | FP8 ITL p50 | BF16 User tok/s | FP8 User tok/s | BF16 Sys tok/s | FP8 Sys tok/s | BF16 KV% | FP8 KV% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 207.5 ms | 141.2 ms | 32.4 ms | 33.7 ms | 30.9 | 29.7 | 29.5 | 28.9 | 2.2% | 1.7% |
| 2 | 135.5 ms | 144.9 ms | 33.4 ms | 34.3 ms | 29.9 | 29.2 | 58.4 | 56.8 | 4.4% | 3.4% |
| 4 | 160.3 ms | 170.3 ms | 33.6 ms | 35.7 ms | 29.8 | 28.0 | 115.2 | 108.4 | 8.9% | 6.9% |
| 8 | 2204.8 ms | 2331.1 ms | 33.9 ms | 34.6 ms | 29.5 | 28.9 | 115.2 | 112.6 | 8.9% | 6.9% |

  - **Backend behavior on `sm_86`:** Enabling `--kv-cache-dtype fp8` disqualified `FLASH_ATTN` on Ampere and switched vLLM to `FLASHINFER` (`prefill=bfloat16`, `decode=bfloat16`, `decode_backend=flashinfer-native`, `kv_cache_dtype=torch.float8_e4m3fn`).
  - **Net KV capacity:** Each block halved in size (~`4.0 MB` vs. ~`8.0 MB`), but FlashInfer + `8192`-context warmup raised peak allocation (`0.40 GiB` vs. `0.12 GiB`) and cut usable KV VRAM from `1.06 GiB` to `0.69 GiB`. Net token capacity still grew **+30.4%** (`8,570` to `11,176` tokens), dropping peak `KV%` at `C=4/8` from `8.9%` to `6.9%` (`-22.5%`) and fitting `max-model-len=8192` (`1.36x` concurrency).
  - **Decode speed impact:** Under eager mode, FP8 on-the-fly dequantization slowed ITL by only **2% to 6%** (`32.4` to `33.7 ms` at `C=1`; `115.2` to `108.4`-`112.6 sys tok/s` at `C=4/8`) because CPU kernel-launch overhead already dominates eager decode.
  - **6 GB VRAM ceiling with CUDA Graphs:** Combining `FLASHINFER` (FP8) with CUDA Graphs `[1, 2, 4]` (`1.16 GiB` transient activations + `0.03 GiB` graphs) pushed Torch's reservation cap to `4.98 GiB`, leaving **0 KV cache blocks** even at `--gpu-memory-utilization 0.95` (`5.38 GiB`).
- **Takeaway:** `--kv-cache-dtype fp8` works on Ampere (`sm_86`) via `FLASHINFER` with `float8_e4m3fn` storage and `bfloat16` compute, unlocking `max-model-len=8192` (`+30.4%` net KV tokens) at only a ~2% to 6% eager decode penalty. However, FlashInfer's extra workspace overhead means FP8 KV cache does not rescue `4096` context under CUDA Graphs on a 6 GB GPU; native FP8 throughput gains wait for Ada (`sm_89`) on GCP L4 in Week 4.

## Raw Logs

- [startup-fp8-eager.txt](./startup-fp8-eager.txt)
- [run-fp8-eager.txt](./run-fp8-eager.txt)
- [startup-fp8-cudagraphs-oom.txt](./startup-fp8-cudagraphs-oom.txt)

## Grafana FP8 KV-Cache Telemetry

![vLLM FP8 KV-Cache Grafana](./fp8-kv.png)
