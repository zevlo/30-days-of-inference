# Day 05: CUDA Graphs vs. Eager Mode (2026-12-07)

- **Goal:** Measure the VRAM, KV-cache capacity, startup time, and decode speed (ITL and tokens/sec) trade-off between `--enforce-eager` and constrained CUDA Graphs (`--compilation-config '{"cudagraph_capture_sizes": [1, 2, 4]}'`) on the 6 GB RTX A2000 (`phi-4-mini-instruct`).
- **What I did:**
  - Debugged a real homelab GPU scheduling outage first: an unattended host `apt` upgrade bumped `nvidia-driver-595-open` userspace libraries to `595.112.07` while the running kernel module stayed at `595.99.02`, killing `nvidia-persistenced` and putting `nvidia-device-plugin` into `CrashLoopBackOff` (`0` allocatable GPUs). Rebooted `dell` to align kernel and userspace (`595.112.07`).
  - Captured the `--enforce-eager` baseline (`startup-eager.txt`, `run-eager.txt`) using `scripts/day04_batch_curve.py`.
  - Paused ArgoCD `selfHeal` on both `root` (App-of-Apps) and `vllm`, then removed `--enforce-eager` with `--compilation-config '{"cudagraph_capture_sizes": [1, 2, 4]}'`.
  - Hit a real VRAM ceiling at `--max-model-len 4096` (even at `--gpu-memory-utilization 0.95`, only `0.43 GiB` remained vs. `0.51 GiB` required; max estimated length `3,456`). Lowered `--max-model-len` to `2048` at `0.90` utilization, captured `startup-cudagraphs.txt`, ran `scripts/day04_batch_curve.py` (`run-cudagraphs.txt`), saved the Grafana vLLM screenshot (`cudagraphs.png`), and restored ArgoCD `selfHeal`.
- **Numbers / Result:**

### Startup and Memory Comparison (`--gpu-memory-utilization 0.90`)

| Metric | Eager (`--enforce-eager`) | CUDA Graphs (`[1, 2, 4]`) | Delta |
| :--- | ---: | ---: | ---: |
| Max Model Len | 4,096 | 2,048 (`4,096` OOM: needed 0.51 GiB) | -50% |
| Model Weights | 2.73 GiB | 2.73 GiB | 0 GiB |
| CUDAGraph Memory | 0.00 GiB | 0.03 GiB (6 graphs in 1 s) | +0.03 GiB |
| Transient Activations Kept | 0.58 GiB (`0.12 GiB` peak) | 1.16 GiB (`1.16 GiB` peak) | +0.58 GiB |
| Usable KV Cache | 1.06 GiB (136 blocks / 8,570 tok) | 0.44 GiB (56 blocks / 3,475 tok) | -59% |
| Engine Init Time | 13.46 s | 33.67 s (`18.45 s` `torch.compile`) | 2.50x slower |

### Latency and Throughput (`scripts/day04_batch_curve.py`, `max_tokens=120`)

| Conc | Eager TTFT p50 | CG TTFT p50 | Eager ITL p50 | CG ITL p50 | Eager User tok/s | CG User tok/s | Eager Sys tok/s | CG Sys tok/s | Eager KV% | CG KV% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 207.5 ms | 81.0 ms | 32.4 ms | 12.9 ms | 30.9 | 77.6 | 29.5 | 74.2 | 2.2% | 5.5% |
| 2 | 135.5 ms | 91.7 ms | 33.4 ms | 13.1 ms | 29.9 | 76.2 | 58.4 | 144.3 | 4.4% | 10.9% |
| 4 | 160.3 ms | 116.2 ms | 33.6 ms | 14.1 ms | 29.8 | 70.9 | 115.2 | 266.4 | 8.9% | 21.8% |
| 8 | 2204.8 ms | 1001.3 ms | 33.9 ms | 13.9 ms | 29.5 | 72.1 | 115.2 | 273.3 | 8.9% | 21.8% |

  - **Speedup:** Enabling `torch.compile` + `FULL_AND_PIECEWISE` CUDA graphs cut single-user ITL **2.51x** (`32.4 ms` to `12.9 ms`, jumping from `30.9` to `77.6 tok/s`) and lifted peak system throughput **2.37x** (`115.2` to `273.3 tok/s`), cutting `C=8` tail TTFT more than in half (`4278.5 ms` to `1864.8 ms`).
  - **Grafana confirmation:** Latency histograms roughly halved compared to Day 04 (`E2E p50 ~ 1.8 s`, `p95 ~ 4.5 s`; `TTFT p50 ~ 0.08 s`, `p95 ~ 2.2 s`; `ITL p50 ~ 17 ms`, `p95 ~ 24 ms`). Because bursts finished in `1.62 s` to `3.51 s`, KV% and Queue gauges slipped between `15 s` Prometheus scrapes.
- **Takeaway:** Under `--enforce-eager`, decode on the RTX A2000 was CPU kernel-launch bound at ~30 tok/s, not GPU bandwidth bound. Enabling `torch.compile` + CUDA graphs `[1, 2, 4]` delivered a massive **2.5x** decode speedup while the graphs themselves cost only `0.03 GiB`, but higher transient activation memory (`1.16 GiB` vs. `0.58 GiB`) cut usable KV cache by **59%** (`8,570` to `3,475` tokens), blocking `max-model-len=4096` on 6 GB VRAM without KV-cache compression.

## Grafana CUDA Graphs Telemetry

![vLLM CUDA Graphs Grafana](./cudagraphs.png)
