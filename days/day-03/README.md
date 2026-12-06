# Day 03: Prefix Caching on Shared System Prompts (2026-12-05)

- **Goal:** Measure TTFT speedup and `prefix_cache_hit_rate` across 5 requests sharing a ~2,000-token system prompt on `phi-4-mini-instruct`.
- **What I did:** Built `scripts/day03_prefix_cache.py` with a unique `RUN_ID` per run and `/metrics` counter deltas, ran 5 sequential requests (`run-prefix-cache.txt`, 1 cold miss + 4 warm hits), and captured the Grafana vLLM dashboard (`prefix-cache.png`).
- **Numbers / Result:**
  - **Prompt size:** `2,013` to `2,016` input tokens (`~1,984` shared prefix tokens + ~29 to 32 unique question/tail tokens, `max_tokens=80`)
  - **Request #1 (cold miss) TTFT:** `763.2 ms` (`ITL 32.1 ms`, `3.30 s` total)
  - **Requests #2 to #5 (warm hit) TTFT:** `124.7 ms` median (`121.8` to `128.3 ms`, **6.12x faster**)
  - **Warm ITL avg:** `32.7` to `33.2 ms` (unchanged vs. cold)
  - **`/metrics` prefix cache hit rate:** `78.8%` (`7,936` hits / `10,069` queries, matching `4 x 1,984` cached tokens across `124` 16-token blocks)
- **Takeaway:** Automatic Prefix Caching cut TTFT by 6.12x (`763.2 ms` down to `124.7 ms`) by skipping redundant prefill compute on the shared KV blocks, while decode ITL stayed flat (~33 ms) because prefix caching only accelerates prefill.

## Grafana Prefix Cache Telemetry

![vLLM Prefix Caching Grafana](./prefix-cache.png)
