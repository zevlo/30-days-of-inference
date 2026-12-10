# Day 07: Controlled GPU OOM Crash and Cold-Start Drill (2026-12-09)

- **Goal:** Trigger a controlled GPU VRAM OOM crash on the 6 GB RTX A2000, inspect Kubernetes `CrashLoopBackOff` and DCGM hardware telemetry during failure, and time `0 -> 1` scale-to-zero cold starts with vs. without the `vllm-hf-cache` PVC.
- **What I did:**
  - Paused ArgoCD `selfHeal` on both `root` and `vllm`, then patched `deploy/vllm` to `--gpu-memory-utilization 0.98`, `--max-model-len 65536`, and `--max-num-batched-tokens 65536` (`vllm-84c7f46cf7-zx5k9`) to force GPU VRAM exhaustion during engine warmup.
  - Observed `CrashLoopBackOff` across `6` container restarts (`11` `BackOff` events, `14` failed startup probes) and captured the DCGM VRAM sawtooth in Grafana (`oom-sawtooth.png`).
  - Scaled `deploy/vllm` to `0`, restored baseline flags (`--gpu-memory-utilization 0.90`, `--max-model-len 4096`, `--enforce-eager`), and timed a `0 -> 1` warm-cache cold start using the `vllm-hf-cache` PVC (`vllm-c46f4dd7b-dt5zh`, `startup-warm-pvc.txt`).
  - Scaled back to `0`, swapped volume `hf-cache` temporarily to an `emptyDir: {}` (keeping `vllm-hf-cache` untouched), and timed a true `0 -> 1` cold start downloading `2.69 GiB` fresh from Hugging Face Hub (`vllm-f46f85b48-g2lzz`, `startup-cold-nopvc.txt`).
  - Re-enabled ArgoCD `selfHeal` on `vllm` and `root`, caught and resolved a Kubernetes Server-Side Apply (SSA) volume-type conflict (`emptyDir` vs. `persistentVolumeClaim`), saved `k8s-events.txt`, and verified clean `Synced` / `Healthy` recovery on `vllm-hf-cache`.
- **Numbers / Result:**

### Scale-to-Zero Cold-Start Breakdown (`phi-4-mini-instruct-awq4`, `0 -> Ready`)

| Stage | Warm PVC (`dt5zh`) | Cold No-PVC (`g2lzz`) | Delta |
| :--- | ---: | ---: | ---: |
| Scale `0 -> 1` / Container Started | `04:13:12Z` | `04:23:58Z` (`59Z` start) | - |
| HF Hub Weight Download (`2.69 GiB`) | `0.00 s` | `25.66 s` (`~107.3 MiB/s`) | `+25.66 s` |
| Available Host RAM at Checkpoint Load | `5.87 GiB` | `3.00 GiB` (page cache) | `-2.87 GiB` |
| Safetensors Disk -> VRAM Read | `0.46 s` (`2.23it/s`) | `0.44 s` (`2.28it/s`) | `-0.02 s` |
| Total Model Loading (`model_runner.py`) | `3.36 s` | `28.88 s` | `+25.52 s` (8.60x) |
| Engine Init (`core.py`) | `13.17 s` | `13.12 s` | `-0.05 s` |
| `Application startup complete` | `51 s` (`04:14:03Z`) | `78 s` (`04:25:16Z`) | `+27 s` (1.53x) |
| `startupProbe` Tick Delay (`10s` period) | `+9 s` (missed by `1 s`) | `+3 s` (`04:25:19Z` tick) | `-6 s` |
| **Total `0 -> Ready` (`WARM_SEC` / `COLD_SEC`)** | **`60 s`** | **`81 s`** | **`+21 s` (1.35x)** |

  - **OOM crash-loop telemetry (`vllm-84c7f46cf7-zx5k9`):** Between `04:06:13Z` and `04:12:43Z`, the pod looped through `6` container starts and `11` `BackOff` events. DCGM captured a clean VRAM sawtooth peaking near `~3.7 GiB` before dropping to `0 MiB` on each failure, with `Power Draw` spiking `~14 W -> ~52 W`, `Temperature` rising `33 C -> 42 C`, and `SM/Mem Clocks` pulsing to `~6000 MHz`. Both `Last XID Error` and `ECC Errors` stayed empty (`No data`), confirming a software VRAM OOM rather than a hardware GPU fault.
  - **Cold-start bottleneck split:** Even with a warm local PVC and pre-pulled container image, vLLM took `51 s` to reach `Application startup complete` (`~34 s` Python/vLLM bootstrap + `3.36 s` model load + `13.17 s` engine init), and `startupProbe`'s `10 s` polling period added up to `+9 s` of dead time when startup finished `1 s` after a failed probe. Removing the local PVC added `25.66 s` of HF Hub network download (`8.60x` slower model loading, `+27 s` total app startup).
  - **ArgoCD SSA field-ownership gotcha:** Because `apps/vllm.yaml` enables `ServerSideApply=true`, patching `volumes[0]` to `emptyDir` left `kubectl-patch` as the field owner of `emptyDir`. When ArgoCD re-applied `persistentVolumeClaim: vllm-hf-cache`, Kubernetes rejected the merge (`Forbidden: may not specify more than 1 volume type`) until `volumes[0]` was patched back to remove `emptyDir`.
- **Takeaway:** Local model caching (`vllm-hf-cache`) eliminates the `25.66 s` (`8.6x` model-load) network penalty, leaving Python/vLLM bootstrap (`~34 s`), engine warmup (`~13 s`), and coarse `startupProbe` intervals (`periodSeconds: 10`, up to `9 s` wasted) as the remaining cold-start floor on `dell`. For GPU failure debugging, DCGM's VRAM sawtooth plus clean `XID`/`ECC` panels separate software VRAM OOM crash loops from hardware GPU faults, and Server-Side Apply in ArgoCD requires reverting mutually exclusive fields (like `emptyDir` vs. `persistentVolumeClaim`) cleanly rather than relying on `selfHeal` alone.

## Raw Logs

- [k8s-events.txt](./k8s-events.txt)
- [startup-warm-pvc.txt](./startup-warm-pvc.txt)
- [startup-cold-nopvc.txt](./startup-cold-nopvc.txt)

## Grafana DCGM OOM Sawtooth Telemetry

![NVIDIA DCGM RTX A2000 OOM Sawtooth](./oom-sawtooth.png)
