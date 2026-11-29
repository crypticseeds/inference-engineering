# Qwen3-8B in BF16, FP8 and AWQ INT4 on Modal L40S GPUs, 2026-11-28

The Week 6 quantization comparison. Qwen's own BF16, FP8 and AWQ (INT4 weight) checkpoints, each served by vLLM on its own L40S, measured for quality, memory and throughput.

**FP8 matched BF16 on quality and had the highest throughput ceiling: 158 req/s against 132 for BF16 and 137 for AWQ, measured from 1 to 1,000 concurrent requests. AWQ lost a statistically significant 2 points of GSM8K accuracy and 5% in WikiText perplexity. It was the fastest variant at low load, but no faster than BF16 once the batch filled.** FP8 is the better default here; AWQ is a memory and single-stream-latency lever, not a throughput one. Above 250 concurrent, every variant hit vLLM's 256-request batch limit and the rest of the load only queued.

![vLLM server metrics for the three variants during the 1 to 1,000 concurrent sweep](grafana-l40s-quant-full-sweep.png)

The earlier 1 to 250 sweep is in [`grafana-l40s-quant-sweep.png`](grafana-l40s-quant-sweep.png).

## Setup

| Item | Value |
|---|---|
| Checkpoints | `Qwen/Qwen3-8B` @ `b968826` (BF16), `Qwen/Qwen3-8B-FP8` @ `220b46e` (block-wise FP8 weights and activations), `Qwen/Qwen3-8B-AWQ` @ `4da05a8` (4-bit AWQ weights, 16-bit activations) |
| Engine | vLLM 0.21.0, [`vllm_qwen3_8b.py`](../../deploy/modal/vllm_qwen3_8b.py) with `GPU_PROFILE=L40S` and `MODEL_VARIANT=bf16\|fp8\|awq` |
| Engine limits | 8,192-token context, 256 running requests, CUDA graphs, 90% GPU memory, prefix caching on, KV cache in BF16 for every variant, served as `qwen3-8b` |
| Kernels | FP8: block FP8 W8A8 (vLLM logged no tuned config for the L40S: "Performance might be sub-optimal"). AWQ: `awq_marlin` |
| GPU | One NVIDIA L40S (48 GB, Ada) per variant, pinned to us-east |
| Quality client | lm-evaluation-harness 0.4.13 `local-completions` against `/v1/completions` from a Modal CPU container ([`lm_eval_modal.py`](../lm_eval_modal.py)) |
| Throughput client | GuideLLM 0.8.1 `quant-concurrency-full` plan from a 16-CPU Modal container in us-east ([`guidellm_modal.py`](../guidellm_modal.py)): the Week 5 H100 stages, 1, 10, 50, 100, 250, 500 and 1,000 concurrent, 60 s each, 72 prompt / 16 output tokens, after a 10 s pause once `/health` passes. Runs 2 and 3 used the `quant-concurrency` plan, which stops at 250 |
| Server metrics | Prometheus scraping each engine every 5 s, [variants dashboard](../../observability/quant-grafana.json) |

## Quality

Full GSM8K test set (1,319 questions, 5-shot, greedy) and WikiText-2 document-level perplexity (62 documents, rolling 2,047-token windows).

| | BF16 | FP8 | AWQ INT4 |
|---|---:|---:|---:|
| GSM8K exact match, strict | 87.6% ± 0.9 | 88.0% ± 0.9 | **85.6% ± 1.0** |
| GSM8K exact match, flexible extract | 88.1% | 88.1% | 86.1% |
| Change vs BF16 (strict), paired test | | +0.4 pt, p = 0.58 | **−2.0 pt, p = 0.017** |
| WikiText word perplexity | 13.48 | 13.53 (+0.3%) | **14.15 (+5.0%)** |
| WikiText bits per byte | 0.7019 | 0.7027 (+0.1%) | 0.7149 (+1.9%) |

Every variant answered the same questions, so the comparison is paired (McNemar). FP8 and BF16 disagreed on 53 questions, 29 to 24 in FP8's favour: no detectable difference. AWQ and BF16 disagreed on 119, 73 to 46 in BF16's favour: a real loss. The roadmap's rule of thumb is to keep 16-bit or FP8 as the default when INT4 costs more than 1 to 2% on the quality proxy. AWQ costs 2.3% relative on GSM8K and 5% on perplexity.

## Memory

From each engine's startup log.

| | BF16 | FP8 | AWQ INT4 |
|---|---:|---:|---:|
| Weights in GPU memory | 15.27 GiB | 8.80 GiB | 5.71 GiB |
| KV cache capacity | 166,720 tokens | 213,232 tokens (+28%) | 235,856 tokens (+41%) |
| Full 8,192-token requests that fit | 20.4 | 26.0 | 28.8 |

The KV cache stayed in BF16 in every variant, so the extra capacity comes from smaller weights only.

## Throughput and latency

Client results from run 4, the full 1 to 1,000 concurrent sweep recorded in Grafana. Every value is BF16 / FP8 / AWQ. Every stage completed with zero request errors and zero preemptions. GuideLLM's p95 dispatch delay stayed under 25 ms up to 500 concurrent and reached 72 to 333 ms at 1,000, small next to the 5 to 6 s TTFT there; the server's queue of over 700 requests confirms the load arrived.

| Concurrent | Req/s | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | Inter-token p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.6 / 3.1 / 6.6 | 49 / 38 / 25 | 51 / 40 / 27 | 55 / 43 / 28 | 21.7 / 18.7 / 8.2 |
| 10 | 21.5 / 30.9 / 49.6 | 101 / 69 / 61 | 110 / 81 / 74 | 116 / 83 / 82 | 24.0 / 16.7 / 9.2 |
| 50 | 78.5 / 102.2 / 112.2 | 137 / 148 / 212 | 193 / 271 / 278 | 203 / 306 / 307 | 32.5 / 20.4 / 14.8 |
| 100 | 102.3 / 120.4 / 119.5 | 339 / 412 / 442 | 483 / 515 / 589 | 529 / 545 / 609 | 41.1 / 28.2 / 26.7 |
| 250 | 131.9 / 137.3 / 137.0 | 621 / 904 / 499 | 796 / 1,292 / 791 | 807 / 1,366 / 1,173 | 85.0 / 61.0 / 86.3 |
| 500 | 131.7 / 157.8 / 137.0 | 2,225 / 1,862 / 2,142 | 2,389 / 2,005 / 2,319 | 2,417 / 2,047 / 2,349 | 106.7 / 88.6 / 101.9 |
| 1,000 | 131.2 / 157.8 / 136.6 | 5,987 / 4,994 / 5,723 | 6,331 / 5,370 / 6,092 | 6,476 / 8,518 / 6,300 | 108.1 / 89.3 / 103.2 |

Server-side values from vLLM's own metrics over each stage. They contain no network time.

| Concurrent | Server TTFT mean (ms) | Queue time mean (ms) | Inter-token mean (ms) | Peak running | Peak queued | KV cache peak |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33 / 26 / 18 | 0 / 0 / 0 | 21.7 / 18.7 / 8.2 | 1 / 1 / 1 | 0 / 0 / 0 | 0.1 / 0.0 / 0.0% |
| 10 | 83 / 57 / 50 | 0 / 0 / 0 | 24.0 / 16.7 / 9.4 | 10 / 10 / 10 | 0 / 0 / 0 | 0.6 / 0.4 / 0.3% |
| 50 | 120 / 139 / 165 | 0 / 1 / 1 | 32.4 / 21.9 / 17.1 | 48 / 50 / 50 | 0 / 2 / 0 | 2.6 / 1.9 / 1.7% |
| 100 | 290 / 332 / 360 | 16 / 36 / 37 | 42.3 / 29.0 / 28.6 | 100 / 100 / 100 | 12 / 48 / 18 | 5.4 / 4.4 / 3.7% |
| 250 | 495 / 787 / 427 | 93 / 252 / 63 | 90.7 / 57.5 / 88.0 | 250 / 250 / 248 | 25 / 124 / 136 | 12.6 / 9.9 / 8.9% |
| 500 | 2,055 / 1,709 / 1,988 | 1,641 / 1,376 / 1,590 | 108.3 / 91.6 / 105.1 | 256 / 256 / 251 | 244 / 241 / 243 | 13.2 / 10.2 / 9.2% |
| 1,000 | 5,719 / 4,761 / 5,463 | 5,309 / 4,373 / 5,022 | 109.9 / 91.9 / 105.1 | 256 / 256 / 256 | 736 / 738 / 717 | 13.3 / 10.2 / 9.0% |

### What the numbers show

1. **At low load, fewer weight bytes means faster tokens.** Decode at one request is memory-bandwidth-bound. Reading 16.4 GB (15.3 GiB) of BF16 weights at the L40S's 864 GB/s takes at least 19 ms per token; BF16 measured 21.7 ms. AWQ reads 6.1 GB (5.7 GiB), a 7 ms floor, and measured 8.2 ms, 2.6 times faster than BF16, so it served 2.3 to 2.5 times the requests at concurrency 1.
2. **FP8 decode is slower than its bytes suggest.** At 9.4 GB (8.8 GiB), FP8's floor is about 11 ms per token, but it measured 18.7 ms. vLLM had no tuned block-FP8 kernel configuration for the L40S and warned that performance might be sub-optimal. Its throughput is likely understated.
3. **At high load, FP8 wins and AWQ's advantage disappears.** With about 250 requests in the batch, the matrix multiplies become compute-bound. FP8 does them on FP8 tensor cores; AWQ dequantizes 4-bit weights to 16-bit and computes in 16-bit, so its ceiling ends up near BF16's (137 vs 132 req/s) while FP8 reaches 158 req/s.
4. **Past 250 concurrent, the batch limit decides, not the GPU.** vLLM runs at most 256 requests at once in this configuration. At 500 and 1,000 concurrent, every variant held 256 running, queued the rest (over 700 at 1,000), and served no more requests per second than at its ceiling. Queue time made up about 90% of the time to first token: at 1,000 concurrent, BF16 averaged 5.3 s queued of 5.7 s. The only thing added load bought was latency.
5. **Memory was not the limit for this workload.** KV cache peaked at 13% even for BF16 with 256 requests running, because each request holds only 88 tokens. The extra KV cache capacity of FP8 (+28%) and AWQ (+41%) would only pay off with a higher batch limit or longer contexts, which this sweep does not test.

### Run-to-run spread

The sweep ran four times. The first run had the GPUs unpinned; its BF16 GPU landed outside us-east and added about 220 ms to every client TTFT, so its throughput is excluded. The launcher now pins the GPU region (`compute_region="us-east"`). Modal does not allow pinning the cloud provider, so the pinned runs used different clouds in us-east (BF16 on OCI then AWS; FP8 and AWQ on AWS; AWQ on OCI in run 4; the other clouds in runs 3 and 4 were not recorded). Runs 2 and 3 stopped at 250 concurrent; run 4 is the full sweep above.

| Concurrent | BF16 req/s, run 2 / 3 / 4 | FP8 req/s, run 2 / 3 / 4 | AWQ req/s, run 2 / 3 / 4 |
|---:|---:|---:|---:|
| 1 | 2.7 / 2.6 / 2.6 | 3.1 / 3.2 / 3.1 | 6.6 / 5.9 / 6.6 |
| 50 | 76.9 / 78.4 / 78.5 | 96.9 / 108.8 / 102.2 | 105.4 / 112.4 / 112.2 |
| 250 | 129.3 / 132.4 / 131.9 | 141.0 / 159.8 / 137.3 | 134.7 / 135.3 / 137.0 |
| 500 | - / - / 131.7 | - / - / 157.8 | - / - / 137.0 |
| 1,000 | - / - / 131.2 | - / - / 157.8 | - / - / 136.6 |

Differences under about 10% between variants are within run-to-run variation. AWQ's lead at concurrency 1 (2.3 to 2.5 times BF16) holds in all three pinned runs. FP8's lead at exactly 250 concurrent does not: 9% and 21% over BF16 in runs 2 and 3, but 4% in run 4. FP8's higher ceiling does hold: in run 4 it reached 158 req/s at 500 and 1,000 concurrent against 132 for BF16, 20% more, so 250 sits just below where FP8 saturates.

## Issues hit and how they were resolved

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| 1 | Planned FP8 on the usual A10 | The A10 (Ampere) has no FP8 tensor cores; vLLM would run FP8 weight-only | Moved Week 6 to the L40S (Ada), the cheapest Modal GPU with FP8 compute | Check the GPU's native datatypes before choosing it for a quantization test |
| 2 | Three variants could not be served at once | One Modal app name for every variant | `MODEL_VARIANT` selects the checkpoint and adds a suffix to the app name | Make the variant part of the deployment identity |
| 3 | `hc run --env` failed to start the servers | `hc run` has no `--env` flag | Prefix the command with `env GPU_PROFILE=... MODEL_VARIANT=...` | |
| 4 | lm-eval exited before sending a request: `No module named 'transformers'` | The `lm-eval[api]` extra does not install `transformers`, which `local-completions` needs for its tokenizer | Added `transformers==5.22.2` to the client image | Smoke-test new tooling with `--limit 5` before a full run; it cost one restart instead of three full runs |
| 5 | BF16 TTFT at concurrency 1 was 258 ms against about 40 ms for FP8 and AWQ, while its inter-token latency matched the bandwidth floor | `@app.server` does not pin the GPU region; that BF16 GPU ran outside us-east, so every first token paid a long network round trip | `compute_region="us-east"` in the launcher, a startup log line with the cloud and region, and a rerun. BF16 TTFT at concurrency 1 fell to 40 ms | A latency gap with normal inter-token latency points at the network, not the engine. Log placement on every run |
| 6 | Asked to pin the cloud too, so client and GPUs share one network | Modal rejects `cloud="aws"` on both `@app.server` and the client function: `Pinning cloud aws not supported` | Kept region-only pinning and measured the effect instead: at most 10 to 17 ms of TTFT at concurrency 1, smaller than run-to-run variation | When a control is unavailable, measure the size of the uncontrolled effect and report it |
| 7 | Run-to-run throughput varied by up to about 10% | Separate containers, hosts and clouds per run | Three runs; the write-up reports the spread and only claims differences that hold in both pinned runs | One run per variant is not enough to rank variants that are within 10% |
| 8 | The existing dashboard would merge the three variants into one vLLM line | Its queries `sum()` across every vLLM target | New `quant-grafana.json` with `sum by (variant)` and a `variant` label on each scrape target | Put the comparison dimension in a Prometheus label, not in the job name |
| 9 | Grafana showed no FP8 data at first | FP8's container took about 7.5 minutes to become healthy (others about 3), and its client waited for `/health`, so its whole sweep ran about 5 minutes after the others | Nothing to fix; Prometheus `up` history confirmed every FP8 stage was scraped | Check `up` and stage timestamps before assuming a scrape failure |
| 10 | Server request rate read 0 from Prometheus | `vllm:request_success_total` has one series per finish reason; the query read only the first | `sum(increase(...))` | Sum labelled counters before reading them |
| 11 | vLLM warned the FP8 kernels might be sub-optimal | No tuned block-FP8 configuration for the L40S in vLLM 0.21 | Recorded as a caveat; FP8 decode (18.7 ms per token) sits well above its 11 ms bandwidth floor | Read the startup log for kernel warnings before trusting a throughput comparison |
| 12 | Raw reports were 325 MB and contained the endpoint hostnames | GuideLLM records every request; lm-eval records the base URL | Replaced hostnames with `MODAL_HOST`, gzipped files over 1 MB (123 MB total), moved the smoke-test outputs out of the repo | |
| 13 | Runs 2 and 3 stopped at 250 concurrent, while the roadmap asks for the same sweep as Week 5, which went to 1,000 | The sweep was shortened during planning to save GPU time, and the change from the roadmap was not stated clearly when it was agreed | Added the `quant-concurrency-full` plan with the Week 5 stages and 16-CPU client, plus a 10 s pause after `/health` so a cold GPU settles before warm-up, and reran all three variants (run 4) | Compare a plan against the curriculum's exact wording before agreeing to it, and name every deviation. The extra stages changed a conclusion: FP8's ceiling shows at 500, not at 250 |
| 14 | The first download of run 4 left 24 report files under 1 KB | `modal volume get` in the sandbox hit the network proxy partway through and left empty files behind | Re-ran it outside the sandbox with `--force`, then checked file sizes before using them | Check the size of downloaded files, not only the exit code |

## Caveats

- One L40S per variant, one container each, four throughput runs (only run 4 above 250 concurrent) and one quality run per variant.
- At 1,000 concurrent, the client dispatched requests late (p95 72 to 333 ms). That is small next to the 5 to 6 s TTFT there, but treat the 1,000 row as close to the client's limit.
- The 256-request batch limit caps every variant above 250 concurrent. A higher `--max-num-seqs` would test whether FP8 and AWQ's extra KV cache capacity turns into throughput.
- The FP8 kernels ran with vLLM's default block-FP8 configuration for this GPU. A tuned configuration could change the FP8 throughput numbers.
- The throughput workload is short (72 prompt, 16 output tokens). It does not test long-context memory pressure, where AWQ and FP8's larger KV caches would matter.
- GSM8K and WikiText are proxies. They show whether quantization changed the model's behavior, not whether it matters for a particular application.
- lm-eval sent raw completions, not chat-formatted prompts, so thinking mode did not engage. The scores are not comparable to Qwen's published chat-mode results.
- Total GPU time across the four runs was about 3.4 L40S-hours, of which run 4 used about 0.9.

## Reproduce

```bash
GPU_PROFILE=L40S MODEL_VARIANT=fp8 modal serve deploy/modal/vllm_qwen3_8b.py      # one terminal per variant
modal run benchmarks/guidellm_modal.py --plan quant-concurrency-full --target https://<host> --stem <stem>/fp8/guidellm
modal run benchmarks/lm_eval_modal.py --target https://<host> --stem <stem>/fp8/lm-eval
```

For the dashboard, start the stack with `PROMETHEUS_CONFIG="$(./render-prometheus-quant.sh <bf16-host> <fp8-host> <awq-host>)" docker compose up -d` from `observability/` and open `/d/quant-live`.

## Raw data

[`raw/`](raw/) holds, per variant, the GuideLLM reports for each run (`guidellm/` unpinned, `guidellm-pinned/` run 2, `guidellm-grafana/` run 3, `guidellm-full/` run 4), the lm-eval results and per-sample logs (`lm-eval/`), and the server-side numbers per stage: [`prometheus-stage-metrics-full.json`](raw/prometheus-stage-metrics-full.json) for run 4 (the tables above) and [`prometheus-stage-metrics.json`](raw/prometheus-stage-metrics.json) for run 3. Large files are gzip-compressed. Endpoint hostnames are replaced by `MODAL_HOST`.
