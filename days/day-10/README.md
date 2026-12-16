# Day 10: GPU Job Queueing and StrictFIFO Test Under Kueue (2026-12-15)

- **Goal:** Submit two competing 1-GPU jobs against the single RTX A2000 under Kueue (`local-gpu-cq` / `gpu-lq`) to verify clean admission queueing with zero `Pending` pod churn, prove `StrictFIFO` head-of-line blocking with a 3-job mix, and cleanly restore `vllm` and ArgoCD `selfHeal`.
- **What I did:**
  - Paused ArgoCD `selfHeal` on `root` and `vllm` and scaled `deploy/vllm` to `0` so `dell`'s single `nvidia.com/gpu: 1` slot was free for Kueue-managed batch jobs (confirming first that leaving standalone `vllm` running caused `gpu-job-1` to sit `Pending` at the Kubernetes scheduler and triggered a `x655 over 11s` `WaitingForQuota` event burst on `gpu-job-2`).
  - **Test 1 (2-job GPU contention):** Submitted `gpu-job-1` and `gpu-job-2` (2s apart) into namespace `gpu-jobs` (`kueue.x-k8s.io/queue-name: gpu-lq`, `suspend: true`, `runtimeClassName: nvidia-cdi`, cached `vllm/vllm-openai:v0.34.0`), each running a ~40s FP16 `4096x4096` PyTorch `torch.matmul` loop on `1` GPU (`1` CPU, `2Gi` RAM). Captured mid-flight queue state (`queue-midflight.txt`) and sequential completion logs (`queue-completion.txt`).
  - **Test 2 (`StrictFIFO` head-of-line blocking):** Submitted `fifo-gpu-1` (1 GPU, 25s), `fifo-gpu-2` (1 GPU, 10s), and `fifo-cpu-3` (0 GPUs, `100m` CPU / `64Mi` RAM, `busybox:1.37`) 2s apart against `local-gpu-cq` (`6` CPU / `24Gi` RAM / `1` GPU, `StrictFIFO`) and recorded mid-flight blocking and post-release admission (`strictfifo-proof.txt`).
  - Deleted all temporary jobs in `gpu-jobs`, verified `local-gpu-cq` and `gpu-lq` returned to `0` pending / `0` admitted, re-enabled ArgoCD `selfHeal` on `root` and `vllm`, and confirmed `deploy/vllm` rolled back to `1/1 Running` (`Synced` / `Healthy`).
- **Numbers / Result:**

### Test 1: 2 Competing 1-GPU Jobs (`local-gpu-cq`, `1` GPU Quota)

| Job | Mid-Flight State | Queue Wait | Run Window (UTC) | Duration | Throughput (FP16) | GPU UUID |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| **`gpu-job-1`** | `SUSPEND=false`, `1/1 Running` on `dell` | `0s` | `04:22:29.917Z` -> `04:23:10.352Z` | `40.23s` (`7,963` iters) | `27.21 TFLOPS` | `GPU-e830f4bb-...` |
| **`gpu-job-2`** | `SUSPEND=true`, `0` pods (`WaitingForQuota`) | `44s` | `04:23:16.233Z` -> `04:23:56.693Z` | `40.28s` (`7,847` iters) | `26.78 TFLOPS` | `GPU-e830f4bb-...` |

### Test 2: 3-Job `StrictFIFO` Head-of-Line Blocking (`6` CPU / `24Gi` / `1` GPU)

| Job | Resource Request | Mid-Flight State (`04:24:26Z`) | Queue Wait | Run Window (UTC) |
| :--- | :--- | :--- | ---: | :--- |
| **`fifo-gpu-1`** | `1` GPU, `1` CPU, `2Gi` | `Admitted=True`, `1/1 Running` on `dell` | `1s` | `04:24:16.768Z` -> `04:24:41.973Z` |
| **`fifo-gpu-2`** | `1` GPU, `1` CPU, `2Gi` | `Admitted=False`, `SUSPEND=true` (`0` pods, `WaitingForQuota`) | `29s` | `04:24:47.060Z` -> `04:24:57.276Z` |
| **`fifo-cpu-3`** | `0` GPU, `100m` CPU, `64Mi` | Unadmitted, `SUSPEND=true` (`0` pods, blocked behind `fifo-gpu-2`) | `27s` | `04:24:45Z` -> `04:24:48Z` |

  - **Clean admission handoff:** `gpu-job-2` stayed suspended with zero pods created and only `2` `WaitingForQuota` events (`insufficient unused quota for nvidia.com/gpu in flavor rtx-a2000, 1 more needed`), then started `5.9s` after `gpu-job-1` exited and ran at full solo speed (`26.78` vs. `27.21 TFLOPS`, compared to `13.07 TFLOPS` under Day 8 time-slicing).
  - **`StrictFIFO` enforcement:** Even with `5` CPUs and `22Gi` RAM unused, `fifo-cpu-3` was never even evaluated (`0` `WaitingForQuota` events) while `fifo-gpu-2` sat blocked at the head of `local-gpu-cq` (`PENDING WORKLOADS: 2`). The exact second `fifo-gpu-1` released the GPU, both `fifo-gpu-2` and `fifo-cpu-3` were admitted together and ran concurrently on `dell`.
  - **Cluster recovery:** `local-gpu-cq` and `gpu-lq` returned to `0` pending / `0` admitted; ArgoCD `root` and `vllm` both returned `selfHeal=true` (`Synced` / `Healthy`); `deploy/vllm` recovered to `1/1 Running` in `61s`.

- **Takeaway:** Kueue eliminates `Pending` GPU pod churn and preserves full exclusive GPU throughput (~27 TFLOPS with full VRAM isolation) by keeping waiting jobs suspended at the `Workload` layer until quota frees up. Two operational lessons stand out: (1) Kueue only tracks quota for workloads it manages, so unmanaged GPU deployments like `vllm` must either be accounted for or scaled down before batch jobs run, and (2) `StrictFIFO` protects waiting GPU jobs from starvation by holding smaller CPU jobs behind them until the head GPU job admits.

## Raw Logs

- [queue-midflight.txt](./queue-midflight.txt)
- [queue-completion.txt](./queue-completion.txt)
- [strictfifo-proof.txt](./strictfifo-proof.txt)
