import statistics
import time
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="vllm-local",
)

MODEL = "phi-4-mini-instruct"

PROMPTS = [
    "Explain how virtual memory paging works in three short paragraphs.",
    "Describe the difference between TCP and UDP for live video streaming.",
    "Summarize why GPU memory bandwidth matters for large language model decode.",
    "Write a concise guide on how Kubernetes ReadinessProbes protect rolling deploys.",
    "Compare synchronous and asynchronous I/O in Python for network clients.",
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_timed_request(prompt: str, max_tokens: int = 200) -> dict:
    t_start = time.perf_counter()
    t_first = None
    t_prev = None
    t_last = None
    chunk_gaps_ms: list[float] = []
    text_chunks = 0
    usage = None

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.2,
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            else:
                chunk_gaps_ms.append((now - t_prev) * 1000.0)
            t_prev = now
            t_last = now
            text_chunks += 1

    t_end = t_last if t_last is not None else time.perf_counter()
    prompt_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else text_chunks

    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else 0.0
    decode_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
    total_s = t_end - t_start

    itl_avg_ms = (
        (decode_s * 1000.0) / (output_tokens - 1)
        if output_tokens > 1 and decode_s > 0
        else 0.0
    )
    decode_tok_s = (
        (output_tokens - 1) / decode_s
        if output_tokens > 1 and decode_s > 0
        else 0.0
    )
    e2e_tok_s = output_tokens / total_s if total_s > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "ttft_ms": ttft_ms,
        "itl_avg_ms": itl_avg_ms,
        "itl_p50_ms": statistics.median(chunk_gaps_ms) if chunk_gaps_ms else 0.0,
        "itl_p95_ms": percentile(chunk_gaps_ms, 95),
        "decode_tok_s": decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "total_s": total_s,
    }


def main() -> None:
    print("Running 1 warmup request...")
    warm = run_timed_request("Say hello in one sentence.", max_tokens=32)
    print(f"Warmup done: TTFT={warm['ttft_ms']:.1f} ms, out={warm['output_tokens']} tok\n")

    results = []
    header = (
        f"{'Run':<4} {'In':>4} {'Out':>4} {'TTFT(ms)':>9} "
        f"{'ITL avg':>8} {'ITL p50':>8} {'ITL p95':>8} "
        f"{'Decode tok/s':>13} {'E2E tok/s':>10}"
    )
    print(header)
    print("-" * len(header))

    for i, prompt in enumerate(PROMPTS, start=1):
        r = run_timed_request(prompt, max_tokens=200)
        results.append(r)
        print(
            f"{i:<4} {r['prompt_tokens']:>4} {r['output_tokens']:>4} "
            f"{r['ttft_ms']:>9.1f} {r['itl_avg_ms']:>8.1f} {r['itl_p50_ms']:>8.1f} "
            f"{r['itl_p95_ms']:>8.1f} {r['decode_tok_s']:>13.2f} {r['e2e_tok_s']:>10.2f}"
        )

    print("\nSummary across 5 runs:")
    print(f"  TTFT p50:         {statistics.median(r['ttft_ms'] for r in results):.1f} ms")
    print(f"  ITL avg (mean):   {statistics.mean(r['itl_avg_ms'] for r in results):.1f} ms")
    print(f"  Decode speed avg: {statistics.mean(r['decode_tok_s'] for r in results):.2f} tok/s")
    print(f"  E2E speed avg:    {statistics.mean(r['e2e_tok_s'] for r in results):.2f} tok/s")


if __name__ == "__main__":
    main()
