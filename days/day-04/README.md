# Day 04: Concurrent Batching Curve and Queue Depth (2026-12-06)

- **Goal:** Map TTFT, ITL, per-user vs. system throughput, KV cache usage, and queue behavior across 1, 2, 4, and 8 concurrent requests on `phi-4-mini-instruct` (`--max-num-seqs 4`).
- **What I did:** Built `scripts/day04_batch_curve.py` using `asyncio` and `AsyncOpenAI` with unique prompts per request (`max_tokens=120`) plus a 250 ms `/metrics` sampler, ran concurrency levels `1, 2, 4, 8` (`run-batch-curve.txt`), and captured the Grafana vLLM dashboard (`batch-curve.png`).
- **Numbers / Result:**

| Conc | TTFT p50 | TTFT max | ITL p50 | User tok/s | Sys tok/s | Wall (s) | Peak Run | Peak Wait | Peak KV% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 121.2 ms | 121.2 ms | 33.5 ms | 29.8 | 29.2 | 4.11 | 1 | 0 | 2.2% |
| 2 | 139.1 ms | 153.9 ms | 33.6 ms | 29.7 | 57.9 | 4.15 | 2 | 0 | 4.4% |
| 4 | 160.0 ms | 161.6 ms | 33.6 ms | 29.8 | 115.4 | 4.16 | 4 | 0 | 8.9% |
| 8 | 2251.8 ms | 4366.3 ms | 34.5 ms | 29.0 | 113.8 | 8.44 | 4 | 0 | 8.9% |

  - **Batching speedup (`C=1` to `C=4`):** System throughput scaled **3.95x** (`29.2` to `115.4 tok/s`) while per-user decode speed stayed flat (`33.5` to `33.6 ms` ITL, `29.8 tok/s`).
  - **Queueing knee (`C=4` to `C=8`):** Hitting `--max-num-seqs 4` plateaued throughput at `113.8 tok/s`, doubled wall time (`4.16 s` to `8.44 s`), and spiked `TTFT max` **27.0x** (`161.6 ms` to `4366.3 ms`), while KV cache peaked at only `8.9%`.
  - **Grafana confirmation:** Histogram panels captured the queueing knee (`TTFT p50 ~ 0.15 s`, `p95 ~ 4.5 s`; `E2E p50 ~ 4.2 s`, `p95 ~ 9 s`). The 1-minute throughput rate averaged the short burst down to `~42 tok/s`, and Prometheus's scrape landed during `C=2` (`Running = 2`, `KV = 4.4%`).
- **Takeaway:** Decode on the RTX A2000 is strongly memory-bandwidth bound, so continuous batching up to 4 concurrent sequences yields near-linear 3.95x throughput with zero per-user decode penalty; at 8 concurrent requests, `--max-num-seqs 4` becomes the bottleneck long before KV cache (`8.9%`) fills up, turning excess concurrency directly into tail TTFT.

## Grafana Batching and Queue Telemetry

![vLLM Batching Curve Grafana](./batch-curve.png)
