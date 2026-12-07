import asyncio
import statistics
import time
import urllib.request
import uuid
from openai import AsyncOpenAI

BASE_URL = "http://localhost:8000"
MODEL = "phi-4-mini-instruct"
CONCURRENCY_LEVELS = [1, 2, 4, 8]
MAX_TOKENS = 120

TOPICS = [
    "continuous batching in LLM inference servers",
    "why decode is memory-bandwidth bound on GPUs",
    "how PagedAttention reduces KV cache fragmentation",
    "the tradeoff between TTFT and system throughput",
    "how Kubernetes schedules pods onto GPU nodes",
    "why queue depth is a better autoscaling signal than CPU",
    "how 4-bit weight quantization saves GPU VRAM",
    "why tail latency (p95 and p99) matters more than averages",
]


def read_vllm_gauges() -> tuple[float, float, float]:
    """Read (running, waiting, kv_cache_pct) from vLLM /metrics."""
    running = 0.0
    waiting = 0.0
    kv_pct = 0.0
    try:
        with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=2) as resp:
            for line in resp.read().decode("utf-8").splitlines():
                if line.startswith("vllm:num_requests_running"):
                    running = float(line.split()[-1])
                elif line.startswith("vllm:num_requests_waiting"):
                    waiting = float(line.split()[-1])
                elif line.startswith(("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")):
                    kv_pct = float(line.split()[-1]) * 100.0
    except Exception:
        pass
    return running, waiting, kv_pct


async def sample_metrics(stop_event: asyncio.Event, peaks: dict) -> None:
    """Poll /metrics every 250 ms until the batch finishes."""
    while not stop_event.is_set():
        running, waiting, kv_pct = await asyncio.to_thread(read_vllm_gauges)
        peaks["running"] = max(peaks["running"], running)
        peaks["waiting"] = max(peaks["waiting"], waiting)
        peaks["kv_pct"] = max(peaks["kv_pct"], kv_pct)
        await asyncio.sleep(0.25)


async def send_one(client: AsyncOpenAI, req_id: str, topic: str) -> dict:
    """Send one streaming chat request and measure TTFT, ITL, and tokens."""
    prompt = (
        f"[Request {req_id}] Explain {topic} in plain language for an "
        f"infrastructure engineer. Give three concrete operational points."
    )
    t_start = time.perf_counter()
    t_first = None
    t_last = None
    usage = None

    stream = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS,
        temperature=0.2,
        stream=True,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        if chunk.choices[0].delta.content:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now

    t_end = t_last if t_last is not None else time.perf_counter()
    out_tokens = usage.completion_tokens if usage else 0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else 0.0
    decode_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
    itl_ms = (decode_s * 1000.0) / (out_tokens - 1) if out_tokens > 1 and decode_s > 0 else 0.0
    req_tps = (out_tokens - 1) / decode_s if out_tokens > 1 and decode_s > 0 else 0.0

    return {
        "out_tokens": out_tokens,
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms,
        "req_tps": req_tps,
        "total_s": t_end - t_start,
    }


async def run_level(client: AsyncOpenAI, concurrency: int) -> dict:
    """Launch `concurrency` requests at the same time and collect stats."""
    run_tag = uuid.uuid4().hex[:6]
    peaks = {"running": 0.0, "waiting": 0.0, "kv_pct": 0.0}
    stop_event = asyncio.Event()
    sampler = asyncio.create_task(sample_metrics(stop_event, peaks))

    t_batch_start = time.perf_counter()
    tasks = [
        send_one(client, f"{run_tag}-c{concurrency}-{i}", TOPICS[i % len(TOPICS)])
        for i in range(concurrency)
    ]
    results = await asyncio.gather(*tasks)
    batch_wall_s = time.perf_counter() - t_batch_start

    stop_event.set()
    await sampler

    total_out_tokens = sum(r["out_tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "ttft_p50_ms": statistics.median(r["ttft_ms"] for r in results),
        "ttft_max_ms": max(r["ttft_ms"] for r in results),
        "itl_p50_ms": statistics.median(r["itl_ms"] for r in results),
        "req_tps_p50": statistics.median(r["req_tps"] for r in results),
        "sys_tps": total_out_tokens / batch_wall_s if batch_wall_s > 0 else 0.0,
        "wall_s": batch_wall_s,
        "peak_run": peaks["running"],
        "peak_wait": peaks["waiting"],
        "peak_kv_pct": peaks["kv_pct"],
    }


async def main() -> None:
    client = AsyncOpenAI(base_url=f"{BASE_URL}/v1", api_key="vllm-local")

    # Warm up connection pool with a tiny 1-token request
    await send_one(client, "warmup", "ping")
    await asyncio.sleep(1.0)

    header = (
        f"{'Conc':>4} {'TTFT p50':>10} {'TTFT max':>10} {'ITL p50':>9} "
        f"{'User tok/s':>11} {'Sys tok/s':>10} {'Wall(s)':>8} "
        f"{'Run':>4} {'Wait':>5} {'KV%':>6}"
    )
    print(header)
    print("-" * len(header))

    for c in CONCURRENCY_LEVELS:
        row = await run_level(client, c)
        print(
            f"{row['concurrency']:>4} "
            f"{row['ttft_p50_ms']:>8.1f}ms "
            f"{row['ttft_max_ms']:>8.1f}ms "
            f"{row['itl_p50_ms']:>7.1f}ms "
            f"{row['req_tps_p50']:>11.1f} "
            f"{row['sys_tps']:>10.1f} "
            f"{row['wall_s']:>8.2f} "
            f"{row['peak_run']:>4.0f} "
            f"{row['peak_wait']:>5.0f} "
            f"{row['peak_kv_pct']:>5.1f}%"
        )
        await asyncio.sleep(2.0)

    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
