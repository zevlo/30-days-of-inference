# Day 02: Python Streaming Timer for TTFT, ITL, and Token Speed (2026-12-04)

- **Goal:** Build a client-side Python streaming timer to measure exact TTFT, ITL, and decode vs. end-to-end tok/s on `phi-4-mini-instruct`.
- **What I did:** Created `scripts/day02_stream_timer.py` using `openai` SSE streaming + `time.perf_counter()` + `include_usage`, ran 1 warmup + 5 distinct prompts at `max_tokens=200` and `max_tokens=50`, and cross-checked against vLLM pod logs and `/metrics`.
- **Numbers / Result:**
  - **200 tokens (`run-200tok.txt`):** TTFT p50 `119.1 ms`, ITL avg `33.6 ms` (p50 `33.3 ms`, p95 `38.1 to 44.5 ms`), Decode `29.79 tok/s`, E2E `29.41 tok/s`
  - **50 tokens (`run-50tok.txt`):** TTFT p50 `124.1 ms`, ITL avg `32.9 ms` (p50 `33.2 ms`, p95 `36.0 to 38.3 ms`), Decode `30.40 tok/s`, E2E `28.82 tok/s`
  - **Server `/metrics` (cumulative mean across 35 requests):** TTFT `98.9 ms`, ITL `33.5 ms` (`29.86 tok/s`)
- **Takeaway:** Client-side ITL (`33.5 ms` / `~30 tok/s`) matches vLLM server `/metrics` almost identically, while the ~20 ms TTFT gap reflects `kubectl port-forward` + HTTP overhead. Shorter 50-token answers show lower E2E speed because TTFT takes a larger share of total time.
