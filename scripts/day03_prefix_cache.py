import statistics
import time
import urllib.request
import uuid
from openai import OpenAI

BASE_URL = "http://localhost:8000"
MODEL = "phi-4-mini-instruct"

client = OpenAI(
    base_url=f"{BASE_URL}/v1",
    api_key="vllm-local",
)

# ~1,500 tokens of realistic system context.
# A unique run_id at the start forces Request #1 to be a cold cache miss
# even if you run the script multiple times.
RUN_ID = uuid.uuid4().hex[:8]
SHARED_BLOCK = (
    "You are an SRE and AI inference platform advisor reviewing Kubernetes GPU cluster "
    "operations, vLLM serving metrics, PagedAttention block allocation, KV cache memory "
    "budgets, Prometheus scraping intervals, and latency SLOs for production LLM endpoints. "
    "Always answer concisely using plain operational language and concrete numbers. "
) * 32
SYSTEM_PROMPT = f"[Session {RUN_ID}]\n{SHARED_BLOCK}"

QUESTIONS = [
    "What is the main difference between prefill and decode in one paragraph?",
    "Why does KV cache memory grow with both sequence length and batch size?",
    "How does PagedAttention reduce GPU memory waste compared to contiguous allocation?",
    "Why can a 15-second Prometheus scrape miss short GPU utilization spikes?",
    "When does prefix caching help TTFT the most, and when does it not help?",
]


def read_prefix_cache_counters() -> tuple[float, float]:
    """Return (queries_total, hits_total) from vLLM /metrics."""
    queries = 0.0
    hits = 0.0
    with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5) as resp:
        for raw_line in resp.read().decode("utf-8").splitlines():
            if raw_line.startswith("vllm:prefix_cache_queries_total"):
                queries += float(raw_line.split()[-1])
            elif raw_line.startswith("vllm:prefix_cache_hits_total"):
                hits += float(raw_line.split()[-1])
    return queries, hits


def run_request(question: str, max_tokens: int = 80) -> dict:
    t_start = time.perf_counter()
    t_first = None
    t_prev = None
    t_last = None
    chunk_gaps_ms: list[float] = []
    usage = None

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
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

    t_end = t_last if t_last is not None else time.perf_counter()
    prompt_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else 0.0
    decode_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
    itl_avg_ms = (
        (decode_s * 1000.0) / (output_tokens - 1)
        if output_tokens > 1 and decode_s > 0
        else 0.0
    )

    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "ttft_ms": ttft_ms,
        "itl_avg_ms": itl_avg_ms,
        "total_s": t_end - t_start,
    }


def main() -> None:
    q_before, h_before = read_prefix_cache_counters()
    print(f"Run ID: {RUN_ID}")
    print(f"Metrics before -> queries: {q_before:.0f}, hits: {h_before:.0f}\n")

    header = f"{'Req':<4} {'Role':<12} {'In':>5} {'Out':>4} {'TTFT(ms)':>10} {'ITL(ms)':>9} {'Total(s)':>9}"
    print(header)
    print("-" * len(header))

    results = []
    for idx, question in enumerate(QUESTIONS, start=1):
        role = "Cold (miss)" if idx == 1 else "Warm (hit)"
        r = run_request(question, max_tokens=80)
        results.append(r)
        print(
            f"{idx:<4} {role:<12} {r['prompt_tokens']:>5} {r['output_tokens']:>4} "
            f"{r['ttft_ms']:>10.1f} {r['itl_avg_ms']:>9.1f} {r['total_s']:>9.2f}"
        )

    q_after, h_after = read_prefix_cache_counters()
    delta_q = q_after - q_before
    delta_h = h_after - h_before
    hit_rate = (delta_h / delta_q * 100.0) if delta_q > 0 else 0.0

    warm_ttft_med = statistics.median(r["ttft_ms"] for r in results[1:])
    cold_ttft = results[0]["ttft_ms"]
    speedup = (cold_ttft / warm_ttft_med) if warm_ttft_med > 0 else 0.0

    print("\nSummary:")
    print(f"  Request #1 TTFT (cold):         {cold_ttft:.1f} ms")
    print(f"  Requests #2-#5 TTFT (median):   {warm_ttft_med:.1f} ms ({speedup:.2f}x faster)")
    print(f"  Prefix cache queries (delta):   {delta_q:.0f} tokens")
    print(f"  Prefix cache hits (delta):      {delta_h:.0f} tokens")
    print(f"  Prefix cache hit rate (run):    {hit_rate:.1f}%")


if __name__ == "__main__":
    main()
