# Week 7 Wednesday: speculative decoding on an L40S

Roadmap session: "Enable speculative decoding and benchmark inter-token latency at both low and high QPS. Finding your own crossover point is the session." Week 7 deliverable: a speculative decoding variant benchmarked, including negative results.

Success: a table of inter-token latency and throughput, with and without speculation, at every request rate; the acceptance rate at each rate; and the request rate where the speedup crosses 1.0x, or a clear statement that it did not cross within the tested range.

## Decisions

Agreed 2026-11-29.

| Decision | Choice | Why |
|---|---|---|
| GPU | One Modal L40S per server, `compute_region="us-east"` | Week 6 BF16 baseline carries over (21.7 ms per token at one request) |
| Target | `Qwen/Qwen3-8B` BF16 @ `b968826`, vLLM 0.21.0, `GPU_PROFILE=L40S` (CUDA graphs, 256 running requests, 8,192 context) | Same as Week 6 |
| Speculator | `RedHatAI/Qwen3-8B-speculator.eagle3` @ `08610ff` (1.02B parameters), `"method": "eagle3"` | Trained for exactly `Qwen/Qwen3-8B`; newer than a plain draft model |
| Draft length | `num_speculative_tokens` 3 for the full sweep; 1 and 5 at the lowest and highest rates only | 3 is the model card's recommendation; the spot checks show whether the best length moves with load |
| Workload | MT-Bench, `philschmid/mt-bench` @ `bd19d60` (80 first-turn questions) | The speculator was trained on ShareGPT and UltraChat, so those would overstate acceptance |
| Requests | `/v1/chat/completions` with the Qwen3 chat template; thinking off on the server via `--default-chat-template-kwargs '{"enable_thinking": false}'` | The speculator was trained with thinking off |
| Output | Natural length, capped at 512 tokens | Realistic text keeps the acceptance rate meaningful |
| Sampling | Greedy, temperature 0 | Deterministic, and enables the output-equality check |
| Prefix caching | Off on both servers, this run only | 80 prompts repeat during long stages; cache hits would distort time to first token |
| Client | vLLM 0.21.0 `vllm bench serve` from a Modal CPU container in us-east | Loads MT-Bench directly; same client family as the vLLM blog post |
| Rates | 0.5, 1, 2, 4, 8, 16 req/s, then one unlimited-rate stage | Doubling sweep; the upper points are expected to pass saturation, which is the slowdown side of the crossover |

## Changes

1. **Launcher** `deploy/modal/vllm_qwen3_8b.py`:
   - `SPECULATIVE_TOKENS` env var (default 0 = off). When set, add `--speculative-config` with the speculator, its pinned revision and `num_speculative_tokens`, and suffix the app name (`-eagle3-k3`) so servers run side by side.
   - `CHAT_BENCH=1` env var: thinking off and prefix caching off. Unset, the launcher behaves exactly as in Weeks 4 to 6.
2. **Client** `benchmarks/specdec_modal.py`, modelled on `prefix_modal.py`: one `vllm bench serve` stage per rate, prompts per stage `max(80, 60 x rate)` (unlimited stage: 480), seed fixed, `--save-result` per stage to the results Volume.
3. **Equality check**: 20 MT-Bench prompts at concurrency 1, greedy, against both servers; compare the texts.

## Steps and checks

1. **Confirm the tools before spending GPU time.** Check `vllm bench serve --help` in the 0.21 image for the chat backend, Hugging Face dataset revision, output length and temperature flags. If the dataset revision cannot be pinned, load `question.jsonl` at `bd19d60` as a custom dataset instead.
2. **Serve both** (plain and EAGLE-3 k=3). Check: `/health` 200; the startup log shows the speculative config and that the speculator loaded on 0.21 (its card names vLLM 0.11); a chat request returns no `<think>` block.
3. **Find the metric names.** Check: a `/metrics` scrape of the EAGLE-3 server lists the speculative decoding counters (drafts, draft tokens, accepted tokens). Record the exact names; the 0.21 docs do not list them.
4. **Equality check.** Check: each server reproduces its own greedy output exactly on a repeat. Differences between the plain and EAGLE-3 servers are reported, not hidden. The live check found 6 of 20 answers identical across servers but 20 of 20 within each server: BF16 verification of 4 tokens at once rounds differently from 1-token decoding and flips near-ties, which vLLM's docs list as a known source of variation.
5. **Main sweep**, both servers in parallel, 10 s pause after `/health`. Check: zero request errors; acceptance rate recorded per stage from the counters.
6. **Spot checks**: stop the plain server, serve k=1 and k=5, run the 0.5 and 16 req/s stages on each. Check: same as step 5.
7. **Write-up** in `benchmarks/<date>-modal-l40s-spec-decode/` with raw reports (hostnames replaced by `MODAL_HOST`, large files gzipped), an issues table, and why MT-Bench replaced ShareGPT. Check: per-rate table of inter-token latency p50 and p95, time to first token, output tokens per second, acceptance rate and speedup; the crossover stated.

## Metrics: which latency number to trust

- **Time per output token (TPOT)** is the primary per-token latency: decode time divided by generated tokens, per request. On the server it is `vllm:request_time_per_output_token_seconds`; on the client, `vllm bench serve`'s TPOT.
- **Inter-token latency (ITL) misleads under speculation.** vLLM records `vllm:inter_token_latency_seconds` once per engine step per request, and the client's ITL is the gap between streamed chunks. A step or chunk that carries several accepted tokens makes both look slower. In the live check, client ITL rose from 21.5 to 26.0 ms while TPOT fell from 21.6 to 11.5 ms.
- vLLM's latency histogram buckets jump from 10 to 25 ms, so the dashboard shows exact means (sum / count); percentile panels are labelled as bucket-interpolated.

## Dashboard

`observability/specdec-grafana.json` (uid `specdec-live`), generated from the vLLM 0.21 source metric names; panel types follow vLLM's official dashboards. Prometheus config from `observability/render-prometheus-specdec.sh variant=host ...`. Verified offline (metric names, PromQL parse, Grafana import) and live with the smoke run.

## Live check, 2026-11-29

Baseline and EAGLE-3 k=3, MT-Bench, about 0.54 L40S-hours ($1.89 on the Modal bill). TPOT 21.6 vs 11.5 ms one at a time (1.9x), 26.3 vs 13.3 ms at 4 req/s; acceptance length 2.3 (card: 2.1 to 2.5 at k=3); per-position acceptance 66%, 42%, 23%; zero errors and preemptions; about a third of answers hit the 512-token cap on both servers. The client image needed `vllm[bench]` for Hugging Face datasets.

Estimated GPU time: about 20 to 25 minutes per server for the main sweep (two in parallel), plus about 15 minutes each for the k=1 and k=5 servers. About 1 to 1.3 L40S-hours in total.
