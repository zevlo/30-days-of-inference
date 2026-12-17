# Day 11: Prometheus Alert Rules for GPU and vLLM Health (2026-12-16)

- **Goal:** Deploy permanent GitOps `PrometheusRule` alerts for GPU hardware health and vLLM serving saturation through ArgoCD, verify all rules evaluate cleanly against live metrics, and prove end-to-end firing (`inactive -> pending -> firing` -> Alertmanager -> auto-resolve) on `vllm:num_requests_waiting`.
- **What I did:**
  - Verified Prometheus `ruleSelector` (`release: kube-prometheus-stack`, `ruleNamespaceSelector: {}`) and recorded idle baselines on the RTX A2000 (`71.5%` VRAM used, `33 C` GPU temp, `0%` KV cache, `0` waiting requests, `0` pod restarts).
  - Committed and pushed two `PrometheusRule` manifests (`interval: 15s`) in `homelab-gitops` (`7b28c16`) so ArgoCD synced them natively without pausing `selfHeal`:
    - `gpu/prometheusrule.yaml` (`gpu-operator/gpu-health-alerts` via `gpu-observability`): `GPUHighVRAMUsage`, `GPUHighTemperature`, and `GPUWorkloadRepeatedRestarts`.
    - `vllm/prometheusrule.yaml` (`vllm/vllm-inference-alerts` via `vllm`): `VllmHighRequestQueue` and `VllmHighKVCacheUsage`.
  - Confirmed both ArgoCD apps reached `Synced` / `Healthy` (`selfHeal: true`) and all 5 rules loaded in Prometheus with `health=ok` and `state=inactive`.
  - Sent a sustained wave of 12 concurrent requests (`max_tokens=1600`, `ignore_eos=true`) to `vllm` (`--max-num-seqs 4`) while polling Prometheus `/api/v1/alerts` and Alertmanager `/api/v2/alerts` every 15s (`alerts-firing.txt`), then verified clean auto-resolution back to `inactive` and `0` active alerts.
- **Numbers / Result:**

### Deployed Alert Rules (`interval: 15s`, All `health=ok`)

| Rule | Group | Threshold (`for`) | Idle Baseline | 15m Peak Under Load | Fired? |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`VllmHighRequestQueue`** | `vllm-serving-health` | `waiting > 3` (`1m`) | `0` | `8` (`8 -> 4 -> 0`) | Yes (expected) |
| **`VllmHighKVCacheUsage`** | `vllm-serving-health` | `kv_cache > 85%` (`2m`) | `0.0%` | `77.0%` (`0` preemptions) | No |
| **`GPUHighVRAMUsage`** | `gpu-hardware-health` | `fb_used > 92%` (`2m`) | `71.5%` | `71.6%` | No |
| **`GPUHighTemperature`** | `gpu-hardware-health` | `temp > 80 C` (`2m`) | `33 C` | `71 C` | No |
| **`GPUWorkloadRepeatedRestarts`** | `gpu-hardware-health` | `restarts >= 2 / 15m` (`1m`) | `0` | `0` | No |

### End-to-End Alert Lifecycle (`VllmHighRequestQueue`)

| Timestamp (Local) | Prometheus State | Waiting Queue | Alertmanager State |
| :--- | :--- | ---: | :--- |
| `20:52:00` to `20:52:30` | `pending` | `8` | `[]` (held by `for: 1m`) |
| `20:52:45` | `pending` | `4` | `[]` |
| `20:53:00` to `20:53:31` | `firing` | `4` | `active` (`vLLM request queue backing up (phi-4-mini-instruct)`) |
| `20:53:46` onward | `inactive` (`[]`) | `0` | `[]` (auto-resolved) |

- **Takeaway:** Under load that drove vLLM's KV cache from `0%` to `77.0%` and backed up 8 waiting requests, hardware VRAM (`DCGM_FI_DEV_FB_USED`) barely moved (`71.5%` -> `71.6%`) because vLLM pre-allocates its KV pool at startup (`--gpu-memory-utilization 0.90`). GPU hardware alerts alone cannot detect inference saturation; you need engine-level queue depth (`vllm:num_requests_waiting`) and KV-cache usage alerts paired with a `for:` debounce window so real sustained backlogs fire cleanly in Alertmanager without paging on short bursts.

## Raw Logs

- [alerts-firing.txt](./alerts-firing.txt)

## Grafana vLLM Queue & KV Cache Telemetry

![vLLM Inference Engineering Queue Alert Telemetry](./vllm-queue-alert.png)
