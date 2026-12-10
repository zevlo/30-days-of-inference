# Day 08: GPU Time-Slicing and VRAM Isolation Test (2026-12-10)

- **Goal:** Enable NVIDIA GPU Operator time-slicing (`replicas: 2`) on `dell` (RTX A2000 6 GB), schedule two GPU pods onto the single card concurrently, measure shared compute throughput, and verify the lack of hardware VRAM isolation before cleanly reverting to 1 exclusive GPU.
- **What I did:**
  - Recorded `dell`'s baseline capacity (`1` `nvidia.com/gpu`), paused ArgoCD `selfHeal` on `root`, `gpu-operator`, and `vllm`, and scaled `deploy/vllm` to `0` so the test pods had all `5.51 GiB` of free VRAM.
  - Created `cm/time-slicing-config` (`replicas: 2`) in namespace `gpu-operator` and patched `ClusterPolicy` (`spec.devicePlugin.config`) to apply it cluster-wide, raising `dell` to `2` allocatable `nvidia.com/gpu` slots (`nvidia.com/gpu.replicas=2`).
  - Deployed two lightweight GPU pods (`gpu-slice-a` and `gpu-slice-b`) in namespace `gpu-share-test` reusing the cached `vllm/vllm-openai:v0.34.0` image (`runtimeClassName: nvidia-cdi`), and confirmed via `nvidia-smi` that both scheduled onto the same physical GPU (`GPU-e830f4bb-4d2d-08bd-f008-788430e946d8`, `6138 MiB`).
  - Benchmarked `400` iterations of `4096x4096` FP16 PyTorch matrix multiplication (`torch.matmul`) solo in `gpu-slice-a` vs. concurrently in both `gpu-slice-a` and `gpu-slice-b` (`shared-compute.txt`).
  - Tested cross-pod memory contention (`vram-oom-proof.txt`): held `3.50 GiB` of FP16 tensors in `gpu-slice-a` while `gpu-slice-b` queried `torch.cuda.mem_get_info()` and attempted a `3.00 GiB` allocation.
  - Deleted `ns/gpu-share-test`, reset `ClusterPolicy`'s `spec.devicePlugin.config` to `{"name":"","default":""}`, deleted `cm/time-slicing-config`, confirmed `dell` reverted to `capacity=1` / `allocatable=1` (`replicas_label=1`), and re-enabled ArgoCD `selfHeal` so `vllm` returned `1/1 Ready`.
- **Numbers / Result:**

### Solo vs. Concurrent FP16 Compute (`400` x `4096x4096` `torch.matmul`)

| Run Mode | Pod | Wall Time | Per-Pod Throughput | Combined Throughput | vs. Solo |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Solo** | `gpu-slice-a` | `1.958 s` | `28.08 TFLOPS` | `28.08 TFLOPS` | `1.00x` |
| **Concurrent (2 slices)** | `gpu-slice-a` | `4.205 s` | `13.07 TFLOPS` | `26.15 TFLOPS` | `0.931x` (`-6.9%` overhead) |
| **Concurrent (2 slices)** | `gpu-slice-b` | `4.205 s` | `13.08 TFLOPS` | `26.15 TFLOPS` | `2.15x` per-pod latency |

  - **Node capacity transition (`node-capacity.txt`):** `dell` moved cleanly from `capacity=1 allocatable=1` -> `capacity=2 allocatable=2 replicas_label=2` -> `capacity=1 allocatable=1 replicas_label=1`. Note: reading the node immediately after `nvidia-device-plugin-daemonset` finished rolling out still showed `2` for a few seconds until kubelet refreshed status back to `1`.
  - **Shared compute fairness (`shared-compute.txt`):** Both pods finished in identical wall time (`4.205 s` vs. `4.205 s`; `13.07` vs. `13.08 TFLOPS`), showing a clean 50/50 time-sliced split with `6.9%` context-switching overhead compared to the `28.08 TFLOPS` solo run.
  - **Zero VRAM isolation (`vram-oom-proof.txt`):** While `gpu-slice-a` held `3.50 GiB` (reporting `2.05 GiB` free / `5.66 GiB` total), `gpu-slice-b` immediately saw only `1.95 GiB` free (`98.00 MiB` used by its own CUDA context, `0 bytes` allocated by PyTorch) and failed with `CUDA out of memory. Tried to allocate 3.00 GiB`.
- **Takeaway:** NVIDIA GPU Operator time-slicing makes Kubernetes oversubscribe a single physical GPU cleanly and splits compute fairly (~50/50 with `6.9%` overhead), but provides zero VRAM or fault isolation. On a 6 GB RTX A2000 where `vllm` already reserves `90%` (`~5.09 GiB`) of VRAM, keeping `dell` at `1` exclusive GPU (and queueing competing jobs with Kueue instead) is much safer than leaving time-slicing enabled permanently.

## Raw Logs

- [node-capacity.txt](./node-capacity.txt)
- [shared-compute.txt](./shared-compute.txt)
- [vram-oom-proof.txt](./vram-oom-proof.txt)
