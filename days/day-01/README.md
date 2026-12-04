# Day 01: Baseline Health, Streaming, and Metrics Check (2026-12-03)

- **Goal:** Verify live vLLM serving, Prometheus `/metrics`, and Grafana dashboards on the local RTX A2000 (`k3s`).
- **What I did:** Port-forwarded `svc/vllm:8000`, sent normal and streaming prompts to `phi-4-mini-instruct`, checked live logs and `/metrics`, and saved the vLLM Grafana chart to `./baseline.png`.
- **Numbers / Result:**
  - **Idle VRAM:** 4.09 GiB / 6.0 GiB (`4,185 / 6,138 MiB`)
  - **Peak GPU / Mem Copy Util:** Mem Copy Util peaked at ~42% (DCGM `GPU Util` read 0% on 15s scrapes)
  - **Peak Temp / Power:** 50 °C / ~58 W (idle 34 °C / 14.5 W)
  - **Active Generation Speed:** 25.0 to 26.3 tok/s (ITL p50 ~37 ms, p95 ~49 ms)
  - **TTFT:** p50 ~175 ms, p95 ~240 ms
- **Takeaway:** Grafana averages short bursts over a full minute, so the throughput chart showed about 13 tokens per second even though vLLM ran at 26 tokens per second. Also, 15-second GPU checks can miss brief single-user spikes. To measure true speed, I need a client timing script.

## Grafana Baseline

![vLLM Inference Engineering Baseline](./baseline.png)
