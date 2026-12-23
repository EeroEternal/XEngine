#!/usr/bin/env python3
"""OpenAI 兼容接口的吞吐/延迟基准：流式 SSE，测 Output TPS、TTFT、TPOT、P99 ITL。

用法：
  python3 bench.py --base-url http://127.0.0.1:8000 --model qwen38 \
      --concurrency 1 8 32 --max-tokens 128 --rounds 2 [--token XXX]

指标口径：
  Output TPS = 全部请求 completion_tokens 之和 / 全部请求的墙钟时间
  TTFT       = 从发出请求到收到第一个 content token
  TPOT       = (结束时间 - TTFT) / (completion_tokens - 1)
  P99 ITL    = 相邻 token 到达间隔的 99 分位
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

PROMPT = (
    "请仔细阅读下面这段关于分布式推理引擎的说明，并在读完后用一句话总结它的核心思想。\n"
    "系统由调度器、键值缓存管理器和多个张量并行工作进程组成。调度器负责把用户请求切分成"
    "若干个批次，键值缓存管理器按页为单位分配显存，工作进程之间通过高速互联交换激活值。"
    "为了降低首字延迟，系统采用分块预填充；为了提高吞吐，系统采用连续批处理并复用前缀缓存。"
) * 6


def stream_one(base_url, model, token, max_tokens, prompt, results, idx):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    ttft = None
    times = []
    ntok = 0
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    # xengine 把思考内容放在 reasoning_content，vLLM 用 content；
                    # 同一条 SSE 事件只代表一个 token，因此两个字段取其一即可。
                    piece = delta.get("content") or delta.get("reasoning_content")
                    if not piece:
                        continue
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    times.append(now)
                    ntok += 1
        t1 = time.perf_counter()
        itls = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
        results[idx] = {
            "ok": True,
            "wall": t1 - t0,
            "ttft_ms": (ttft or 0) * 1000.0,
            "tokens": ntok,
            "itls": itls,
        }
    except Exception as exc:  # noqa: BLE001
        results[idx] = {"ok": False, "error": repr(exc)}


def run_round(base_url, model, token, concurrency, max_tokens, prompt):
    results = [None] * concurrency
    threads = [
        threading.Thread(target=stream_one, args=(base_url, model, token, max_tokens, prompt, results, i))
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ok = [r for r in results if r and r["ok"]]
    failed = [r for r in results if r and not r["ok"]]
    if not ok:
        return {"concurrency": concurrency, "failed": len(failed), "error": failed[0]["error"] if failed else "no result"}

    total_tokens = sum(r["tokens"] for r in ok)
    itls = [x for r in ok for x in r["itls"]]
    tpots = []
    for r in ok:
        if r["tokens"] > 1:
            tpots.append((r["wall"] * 1000.0 - r["ttft_ms"]) / (r["tokens"] - 1))

    itls_sorted = sorted(itls)
    p99 = itls_sorted[min(len(itls_sorted) - 1, int(len(itls_sorted) * 0.99))] if itls_sorted else 0.0

    return {
        "concurrency": concurrency,
        "ok": len(ok),
        "failed": len(failed),
        "out_tps": total_tokens / wall,
        "per_user_tps": (total_tokens / wall) / concurrency,
        "ttft_ms_median": statistics.median(r["ttft_ms"] for r in ok),
        "tpot_ms_mean": statistics.fmean(tpots) if tpots else 0.0,
        "p99_itl_ms": p99,
        "total_tokens": total_tokens,
        "wall_s": wall,
        "avg_out_tokens": total_tokens / len(ok),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    print(f"# label={args.label} model={args.model} max_tokens={args.max_tokens} rounds={args.rounds}")
    print("| conc | out_tps | per_user | ttft_med_ms | tpot_mean_ms | p99_itl_ms | ok/fail |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    all_rows = []
    for c in args.concurrency:
        # 丢弃第一轮（预热），取后续轮次均值
        runs = []
        for i in range(args.rounds + 1):
            row = run_round(args.base_url, args.model, args.token, c, args.max_tokens, PROMPT)
            if i == 0:
                print(f"# warmup c={c}: out_tps={row.get('out_tps', 0):.1f} ttft={row.get('ttft_ms_median', 0):.0f}ms", file=sys.stderr)
                continue
            runs.append(row)
        good = [r for r in runs if "out_tps" in r]
        if not good:
            print(f"| {c} | ERROR | | | | | |")
            continue
        row = {k: statistics.fmean(r[k] for r in good) for k in ("out_tps", "per_user_tps", "ttft_ms_median", "tpot_ms_mean", "p99_itl_ms")}
        row["concurrency"] = c
        row["ok_fail"] = f"{good[0]['ok']}/{good[0]['failed']}"
        all_rows.append(row)
        print(f"| {c} | {row['out_tps']:.1f} | {row['per_user_tps']:.1f} | {row['ttft_ms_median']:.0f} | {row['tpot_ms_mean']:.2f} | {row['p99_itl_ms']:.1f} | {row['ok_fail']} |")

    if all_rows:
        print("\nJSON " + json.dumps({"label": args.label, "rows": all_rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
