# 30 Days of Inference Labs

Hands-on engineering lab notebook covering **AI Infrastructure and Inference Platform Engineering**: Kubernetes GPU operations, vLLM serving and tuning, latency and throughput benchmarking, and ephemeral cloud GPU deployments on GCP with Terraform and Helm.

## Environments

| Environment | Hardware | Purpose |
| :--- | :--- | :--- |
| **Local Homelab (`k3s`)** | NVIDIA RTX A2000 (6 GB, Ampere `sm_86`) | Daily serving experiments, DCGM and Prometheus metrics, GPU time-slicing, Kueue, and Python benchmark dev ($0/hr). |
| **Cloud (GCP)** | Ephemeral Spot NVIDIA L4 (24 GB, Ada `sm_89`) | Terraform and Helm GKE/K8s cluster provisioning, GPU autoscaling, native FP8 quantization, and real $/1M token benchmarks. |

## Daily Log Index

| Day | Date | Title | Key Takeaway |
| :--- | :--- | :--- | :--- |
| [Day 01](./days/day-01/README.md) | 2026-12-03 | Baseline Health, Streaming, and Metrics Check | 1-minute Grafana rate averages hide burst speed (13 vs. 26 tok/s) and 15s scrapes miss short GPU spikes; client timing is needed. |
| [Day 02](./days/day-02/README.md) | 2026-12-04 | Python Streaming Timer for TTFT, ITL, and Token Speed | Client ITL (~33.5 ms, ~30 tok/s) matches server `/metrics`; ~20 ms port-forward TTFT overhead; shorter outputs lower E2E tok/s. |
| [Day 03](./days/day-03/README.md) | 2026-12-05 | Prefix Caching on Shared System Prompts | Reusing a ~2k-token prefix cut TTFT 6.12x (763.2 ms to 124.7 ms) at a 78.8% cache hit rate; decode ITL stayed flat (~33 ms). |
| [Day 04](./days/day-04/README.md) | 2026-12-06 | Concurrent Batching Curve and Queue Depth | Batching 1 to 4 scaled throughput 3.95x (29.2 to 115.4 tok/s) with flat ITL (~33.6 ms); at 8, `--max-num-seqs 4` spiked tail TTFT 27x (4.37 s) at only 8.9% KV. |
| [Day 05](./days/day-05/README.md) | 2026-12-07 | CUDA Graphs vs. Eager Mode | Removing `--enforce-eager` (`[1, 2, 4]`) sped up decode 2.51x (30.9 to 77.6 tok/s; 273.3 sys tok/s), but activation memory cut KV cache 59% (8,570 to 3,475 tokens), blocking 4096 context on 6 GB. |
| [Day 06](./days/day-06/README.md) | 2026-12-08 | FP8 KV-Cache Compression on Ampere | `--kv-cache-dtype fp8` switched `sm_86` to `FLASHINFER`, growing KV capacity +30.4% (8,570 to 11,176 tok, fitting 8192) at ~2-6% eager ITL cost; FlashInfer + CUDA Graphs hit 0 KV blocks even at 0.95 util. |
| [Day 07](./days/day-07/README.md) | 2026-12-09 | Controlled GPU OOM Crash and Cold-Start Drill | Forced 6x `CrashLoopBackOff` with DCGM VRAM sawtooth (`~3.7 GiB -> 0`, clean XID/ECC); no-PVC cold start added `25.66 s` download (`8.6x` model load, `51 s -> 78 s` app ready, `60 s -> 81 s` K8s `Ready`); caught ArgoCD SSA `emptyDir` conflict. |
| [Day 08](./days/day-08/README.md) | 2026-12-10 | GPU Time-Slicing and VRAM Isolation Test | Time-slicing (`replicas: 2`) split FP16 compute 50/50 (`28.08` -> `13.07+13.08 TFLOPS`, `6.9%` overhead), but `3.5 GiB` in pod A OOMed pod B (`1.95 GiB` free), proving zero VRAM isolation; reverted to 1 exclusive GPU. |
| [Day 09](./days/day-09/README.md) | 2026-12-11 | Deploy Kueue and Configure Local GPU Queues | Deployed Kueue `0.21.1` (`v1beta2`) via ArgoCD + `cert-manager` on `k3s-w2` (`Synced`/`Healthy`, `vllm` untouched) with `rtx-a2000` flavor and `StrictFIFO` `local-gpu-cq` (`1` GPU); smoke-test job admitted in `0s` and ran on `dell` (`8s`). |
| [Day 10](./days/day-10/README.md) | 2026-12-15 | GPU Job Queueing and StrictFIFO Test Under Kueue | Queued 2 1-GPU jobs cleanly on 1 RTX A2000 (`0s` vs. `44s` wait, `0` pending pods, `27.21` / `26.78 TFLOPS`); proved `StrictFIFO` blocked a `100m` CPU job (`27s` wait) behind a waiting GPU job despite `5` free CPUs; restored `vllm` cleanly. |
| [Day 11](./days/day-11/README.md) | 2026-12-16 | Prometheus Alert Rules for GPU and vLLM Health | Deployed 5 GitOps `PrometheusRule` alerts (`interval: 15s`) via ArgoCD; proved `VllmHighRequestQueue` lifecycle (`pending` at `8 -> 4`, `firing` + Alertmanager `active` after `1m`, auto-resolved); VRAM stayed flat (`71.5% -> 71.6%`) while KV cache hit `77.0%`, proving GPU VRAM alerts alone miss inference saturation. |
| [Day 12](./days/day-12/README.md) | 2026-12-23 | Second 4-Bit Model Swap, Benchmark, and PVC Cache Cleanup | Swapped in `Qwen/Qwen3-4B-AWQ` (`2.50 GiB`, Marlin W4A16): `+13.5%` more KV cache (`9,728` vs. `8,570` tok), `-9.8%` TTFT (`107.4` vs. `119.1 ms`), and `118.9` vs. `113.8 sys tok/s` at `C=8`; reclaimed `2.7G` from shared `hub/blobs/` via `huggingface_hub.scan_cache_dir()` after rollback. |

## 4-Week Lab Plan

| Week | Days | Environment | Focus |
| :--- | :--- | :--- | :--- |
| **Week 1** | Days 1 to 7 | Local A2000 | Baseline health and metrics, Python SSE timer (TTFT/ITL), prefix caching, concurrent batching, CUDA graphs vs. eager mode, KV-cache FP8, OOM and cold-start drills. |
| **Week 2** | Days 8 to 14 | Local A2000 | GPU time-slicing, Kueue job queueing, Prometheus GPU alerts, quantized model swaps, reusable Python benchmark CLI. |
| **Week 3** | Days 15 to 21 | GCP (Terraform) | Ephemeral 1-GPU GKE/K8s cluster via Terraform, Helm GPU Operator + DCGM + Prometheus/Grafana, `nvidia-smi` verification, clean `terraform destroy`. |
| **Week 4** | Days 22 to 30 | GCP (Terraform) | vLLM via Helm on L4, live Grafana health charts, KEDA/HPA autoscaling on `vllm:num_requests_waiting`, BF16 vs. FP8 + prefix caching benchmark, Go vs. Rust decision. |

## Repository Layout

```text
30-days-of-inference/
├── README.md              # Overview, environments, and daily log index
├── days/
│   └── day-01/
│       ├── README.md      # Day 01 notes (auto-renders on GitHub)
│       └── baseline.png   # Day 01 Grafana screenshot
├── scripts/               # Reusable Python, Go, or Rust benchmark tools
└── terraform/             # Ephemeral GCP Terraform + Helm configs (Weeks 3 to 4)
```

## Milestone Progress

- [x] **Week 1 (Days 1 to 7):** Local RTX A2000 vLLM tuning and baseline benchmarks
- [ ] **Week 2 (Days 8 to 14):** Local Kubernetes GPU ops (Time-Slicing, Kueue, alerts) and benchmark CLI
- [ ] **Week 3 (Days 15 to 21):** Ephemeral GCP 1-GPU cluster via Terraform and Helm
- [ ] **Week 4 (Days 22 to 30):** Cloud vLLM autoscaling and BF16 vs. FP8 cost/latency benchmark
