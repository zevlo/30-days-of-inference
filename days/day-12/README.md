# Day 12: Second 4-Bit Model Swap, Head-to-Head Benchmark, and PVC Cache Cleanup (2026-12-23)

- **Goal:** Swap a second 4-bit quantized model (`Qwen/Qwen3-4B-AWQ`, `2.48 GiB`, ungated) onto the 6 GB RTX A2000 under the same vLLM flags as `phi-4-mini-instruct`, compare VRAM footprint, KV cache capacity, TTFT, ITL, and concurrent throughput, then roll back and reclaim unused model cache on the `vllm-hf-cache` PVC.
- **What I did:**
  - Recorded baseline `vllm-hf-cache` PVC usage (`2.8G` in `/root/.cache/huggingface/hub/blobs`, `6.2M` in `models--ByteMaster01--phi-4-mini-instruct-awq4`, `73%` host disk used).
  - Paused ArgoCD automated sync (`syncPolicy.automated: null`) on `root` and `vllm` after catching an App-of-Apps race where `selfHeal: false` alone let `root` immediately reconcile both apps back to `selfHeal: true`.
  - Patched `deploy/vllm` to serve `Qwen/Qwen3-4B-AWQ` (`--served-model-name qwen3-4b`, keeping `--gpu-memory-utilization 0.90`, `--max-model-len 4096`, `--max-num-seqs 4`, `--enforce-eager`, and `--enable-prefix-caching` unchanged); rollout completed in `1m 55s` including the fresh `2.48 GiB` download (`qwen3-startup.txt`).
  - Reused `scripts/day02_stream_timer.py` (`qwen3-stream.txt`) and `scripts/day04_batch_curve.py` (`qwen3-batch.txt`) with `MODEL="qwen3-4b"` for an apples-to-apples comparison against Days 2 and 4 baselines.
  - Logged dual-model PVC usage (`hub/blobs` grew `2.8G -> 5.3G`, disk `73% -> 76%`), restored `automated: {prune: true, selfHeal: true}` on `vllm` and `root` to roll back to `phi-4-mini-instruct`, and removed `Qwen/Qwen3-4B-AWQ` using `huggingface_hub.scan_cache_dir().delete_revisions()`, cleanly reclaiming `2.7G` (`pvc-cleanup.txt`).
- **Numbers / Result:**

### Head-to-Head Model Comparison (`vllm:v0.34.0`, Eager Mode, `0.90` Util, `max-model-len 4096`, `max-num-seqs 4`)

| Metric | `phi-4-mini-instruct` (3.8B AWQ4) | `Qwen/Qwen3-4B-AWQ` (4.0B AWQ4) | Delta |
| :--- | ---: | ---: | :--- |
| Quantization / Kernel | `compressed-tensors` (`bfloat16`) | `auto_awq` / `MarlinLinearKernel` (`float16`) | Marlin W4A16 |
| Weights in VRAM | `2.73 GiB` | `2.50 GiB` | `-0.23 GiB` (`-8.4%`) |
| Available KV Cache | `2.16 GiB` (`8,570` tok, `2.09x`) | `2.36 GiB` (`9,728` tok, `2.38x`) | `+1,158` tok (`+13.5%`) |
| Single-Stream TTFT p50 (`200 tok`) | `119.1 ms` | `107.4 ms` | `-11.7 ms` (`-9.8%`) |
| Single-Stream ITL p50 / Decode | `33.3 ms` / `29.79 tok/s` | `32.3 ms` / `30.8 tok/s` (Runs 1 to 4)* | `~3%` faster |
| `C=4` System Throughput / KV% | `115.4 tok/s` / `8.9%` | `117.0 tok/s` / `7.9%` | `+1.4%` tok/s, `-1.0%` KV |
| `C=8` Tail TTFT max / System tok/s | `4,366.3 ms` / `113.8 tok/s` | `4,170.1 ms` / `118.9 tok/s` | `-196.2 ms` tail TTFT, `+4.5%` tok/s |

*\*Run 5 of `qwen3-stream.txt` hit a one-off ~7s stall (`ITL avg 67.8 ms` while `ITL p50` stayed `32.4 ms`), pulling the 5-run mean to `27.70 tok/s` while steady-state decode ran `30.7 to 31.3 tok/s`.*

### `vllm-hf-cache` PVC Cleanup Accounting

| Stage | `/root/.cache/huggingface/hub/blobs` | Repo Metadata Dirs | Host Disk Used |
| :--- | ---: | :--- | ---: |
| Before swap (`phi-4-mini` only) | `2.8G` | `phi-4-mini` (`6.2M`) | `68G` (`73%`) |
| Both models cached | `5.3G` | `phi-4-mini` (`6.2M`), `Qwen3-4B` (`4.4M`) | `70G` (`76%`) |
| After `scan_cache_dir().delete_revisions()` | `2.8G` (`-2.7G` freed) | `phi-4-mini` (`6.2M`) | `68G` (`73%`) |

- **Takeaway:** Despite having slightly more parameters (4.0B vs. 3.8B), `Qwen/Qwen3-4B-AWQ` used `0.23 GiB` less VRAM (`2.50` vs. `2.73 GiB`), unlocked `+13.5%` more KV cache capacity (`9,728` vs. `8,570` tokens), and beat `phi-4-mini-instruct` on TTFT (`-9.8%`), steady-state ITL (`32.3` vs. `33.3 ms`), and `C=8` system throughput (`118.9` vs. `113.8 tok/s`) via vLLM's `MarlinLinearKernel`. Two ops lessons stood out: (1) on an App-of-Apps ArgoCD setup where `root` manages itself, pause `syncPolicy.automated: null` rather than `selfHeal: false` alone to prevent instant self-revert, and (2) `huggingface_hub` stores model weights in a shared `hub/blobs/` tree, so deleting only `models--<org>--<repo>` strands multi-GB orphaned blobs; always clean up through `huggingface_hub.scan_cache_dir().delete_revisions()`.

## Raw Logs

- [qwen3-startup.txt](./qwen3-startup.txt)
- [qwen3-stream.txt](./qwen3-stream.txt)
- [qwen3-batch.txt](./qwen3-batch.txt)
- [pvc-cleanup.txt](./pvc-cleanup.txt)
