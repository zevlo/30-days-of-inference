# Day 09: Deploy Kueue and Configure Local GPU Queues (2026-12-11)

- **Goal:** Permanently deploy Kueue (`v0.21.1`) via ArgoCD in `homelab-gitops`, configure a local RTX A2000 `ResourceFlavor`, `ClusterQueue`, and `LocalQueue`, and verify end-to-end job admission with a non-disruptive smoke test while leaving `vllm` untouched.
- **What I did:**
  - Added two wave-ordered ArgoCD apps in `homelab-gitops` (commit `cbb13f8`): wave-1 `apps/kueue.yaml` deploying the OCI Helm chart (`registry.k8s.io/kueue/charts`, `kueue` `0.21.1`) with `enableCertManager: true`, worker-only `nodeSelector` (`node-role.kubernetes.io/worker: worker`), `ServerSideApply=true`, `RespectIgnoreDifferences=true`, and `caBundle` `ignoreDifferences` for webhooks, `APIService`, and CRDs; and wave-2 `apps/kueue-config.yaml` syncing raw `kueue.x-k8s.io/v1beta2` manifests from `kueue-config/`.
  - Defined `Namespace` `gpu-jobs`, `ResourceFlavor` `rtx-a2000` (`nvidia.com/gpu.product: NVIDIA-RTX-A2000`), `ClusterQueue` `local-gpu-cq` (`StrictFIFO`, `6` CPU, `24Gi` memory, `1` `nvidia.com/gpu`), and `LocalQueue` `gpu-lq` in `gpu-jobs`.
  - Pushed `homelab-gitops`, refreshed ArgoCD `root`, confirmed both apps reached `Synced` and `Healthy`, verified all three `cert-manager` certificates and `kueue-controller-manager` on `k3s-w2`, and confirmed `vllm` stayed untouched (`kueue-deploy.txt`, `kueue-queues.txt`).
  - Submitted a CPU-only smoke-test `Job` (`kueue-smoke-test`, `busybox:1.37`, `100m` CPU / `64Mi` RAM, `suspend: true`) labeled `kueue.x-k8s.io/queue-name: gpu-lq`, recorded `Workload` admission and `nodeSelector` injection (`smoke-workload.txt`), and deleted the temporary job.
- **Numbers / Result:**

| Component | Observed State | Details |
| :--- | :--- | :--- |
| **ArgoCD Apps** | `Synced` / `Healthy` | Both `kueue` (wave `1`) and `kueue-config` (wave `2`), zero `caBundle` diff |
| **Kueue Controller** | `1/1 Running` (`0` restarts) | `kueue-controller-manager-7bbcf84444-jq7gk` scheduled on `k3s-w2` (off `dell`) |
| **Webhook Certs** | `3/3 Ready=True` | `kueue-metrics-cert`, `kueue-serving-cert`, `kueue-visibility-server-cert` via `cert-manager` |
| **Queues (`v1beta2`)** | `Active: True` (`Ready`) | `rtx-a2000` -> `local-gpu-cq` (`StrictFIFO`, `6` CPU / `24Gi` / `1` GPU) <- `gpu-lq` (`gpu-jobs`) |
| **Smoke-Test Job** | `Complete` (`1/1`, `8s`) | `Workload` `job-kueue-smoke-test-8e763` admitted in `0s`; injected `nvidia.com/gpu.product=NVIDIA-RTX-A2000` -> ran on `dell` |
| **vLLM Serving Pod** | `1/1 Running` (`0` restarts) | `vllm-c46f4dd7b-zqrhx` (`17h` age) completely untouched on `dell` |

- **Takeaway:** Kueue `0.21.1` (`v1beta2` API) integrates cleanly with ArgoCD + `cert-manager` when `ServerSideApply=true`, `RespectIgnoreDifferences=true`, and `caBundle` `ignoreDifferences` are set. Because `manageJobsWithoutQueueName` defaults to `false`, always-on serving (`vllm`) keeps running unaffected while opted-in `gpu-jobs` workloads get automatic quota admission and `ResourceFlavor` `nodeSelector` injection onto `dell`, ready for Day 10's 2-job GPU contention test.

## Raw Logs

- [kueue-deploy.txt](./kueue-deploy.txt)
- [kueue-queues.txt](./kueue-queues.txt)
- [smoke-workload.txt](./smoke-workload.txt)
