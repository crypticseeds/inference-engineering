"""Generate the Grafana dashboards in this directory. Run from anywhere:

    python3 observability/build_dashboards.py

Writes grafana.json (one vLLM server), engines-grafana.json (vLLM vs SGLang),
quant-grafana.json (vLLM variants) and specdec-grafana.json (speculative decoding).
Edit this file, not the JSON: Grafana's best practices recommend generating
dashboards from code so they stay consistent.

Metric names and semantics come from the engine source at the versions we run:
vLLM 0.21.0 (vllm/v1/metrics/loggers.py, vllm/v1/metrics/stats.py,
vllm/v1/spec_decode/metrics.py) and SGLang 0.5.9
(python/sglang/srt/metrics/collector.py). Panel types follow the engines' official
dashboards. Two rules hold everywhere:

- Per-token latency is a per-token metric. vLLM records inter_token_latency once
  per engine step per request, however many tokens the step emitted, so it is
  shown only as "engine step time"; per-token latency uses
  vllm:request_time_per_output_token_seconds. SGLang divides each interval by
  the tokens it emitted, so its inter_token_latency is already per token.
- Latency headline numbers are exact means (sum / count). vLLM's histogram
  buckets are coarse in the range we measure (inter-token: 10 then 25 ms;
  time to first token: 0.1 then 0.25 s), so percentile panels say they are
  bucket-interpolated.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = {"type": "prometheus", "uid": "prometheus"}
TAG = "inference-engineering"
R = "$__rate_interval"
G = "$__range"


class Dashboard:
    def __init__(self, palette: dict[str, str]):
        self.palette = palette
        self.panels: list[dict] = []
        self.y = 0
        self.next_id = 1
        self.collapsed_row: dict | None = None

    # ---------------------------------------------------------------- layout
    def row(self, title: str, collapsed: bool = False) -> None:
        """Start a section. A collapsed row holds its panels until clicked open (optional sections)."""
        row = {"type": "row", "title": title, "id": self.next_id, "collapsed": collapsed,
               "gridPos": {"h": 1, "w": 24, "x": 0, "y": self.y}, "panels": []}
        self.panels.append(row)
        self.collapsed_row = row if collapsed else None
        self.next_id += 1
        self.y += 1
        self.inner_y = self.y  # panels inside a collapsed row stack from here when opened

    def line(self, height: int, *items: tuple[dict, int]) -> None:
        """Place panels left to right on one line; widths must sum to 24."""
        assert sum(w for _, w in items) == 24, [p["title"] for p, _ in items]
        x = 0
        y = self.inner_y if self.collapsed_row else self.y
        for panel, w in items:
            panel.update(id=self.next_id, datasource=DS, gridPos={"h": height, "w": w, "x": x, "y": y})
            self.next_id += 1
            (self.collapsed_row["panels"] if self.collapsed_row else self.panels).append(panel)
            x += w
        if self.collapsed_row:
            self.inner_y += height
        else:
            self.y += height

    def overrides(self) -> list[dict]:
        return [{"matcher": {"id": "byRegexp", "options": f"^{name}( .*)?$"},
                 "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}
                for name, color in self.palette.items()]

    # ---------------------------------------------------------------- panels
    def text(self, title: str, markdown: str) -> dict:
        return {"type": "text", "title": title, "options": {"mode": "markdown", "content": markdown}}

    def stat(self, title, desc, targets, unit, decimals=None, thresholds=None, orientation="vertical"):
        defaults = {"unit": unit, "color": {"mode": "fixed", "fixedColor": "text"},
                    "thresholds": thresholds or {"mode": "absolute", "steps": [{"color": "text", "value": None}]}}
        if decimals is not None:
            defaults["decimals"] = decimals
        return {"type": "stat", "title": title, "description": desc,
                "targets": _targets(targets, instant=True),
                "fieldConfig": {"defaults": defaults, "overrides": self.overrides()},
                "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                            "textMode": "value_and_name", "colorMode": "value", "graphMode": "none",
                            "justifyMode": "auto", "orientation": orientation, "wideLayout": True}}

    def gauge(self, title, desc, targets, unit, lo, hi, steps):
        return {"type": "gauge", "title": title, "description": desc,
                "targets": _targets(targets, instant=True),
                "fieldConfig": {"defaults": {"unit": unit, "min": lo, "max": hi, "decimals": 1,
                                             "thresholds": {"mode": "absolute", "steps": steps}},
                                "overrides": []},
                "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                            "showThresholdLabels": False, "showThresholdMarkers": True}}

    def ts(self, title, desc, targets, unit, lo=None, hi=None, dashed=None):
        defaults = {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 0, "showPoints": "never",
                                             "spanNulls": False, "stacking": {"mode": "none"}}}
        if lo is not None:
            defaults["min"] = lo
        if hi is not None:
            defaults["max"] = hi
        overrides = self.overrides()
        if dashed:
            overrides.append({"matcher": {"id": "byRegexp", "options": f".* ({dashed})$"},
                              "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [8, 6]}}]})
        return {"type": "timeseries", "title": title, "description": desc,
                "targets": _targets(targets),
                "fieldConfig": {"defaults": defaults, "overrides": overrides},
                "options": {"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["mean", "max"]},
                            "tooltip": {"mode": "multi", "sort": "desc"}}}

    def bargauge(self, title, desc, targets, unit, lo, hi, decimals=2, names="top"):
        return {"type": "bargauge", "title": title, "description": desc,
                "targets": _targets(targets, instant=True),
                "fieldConfig": {"defaults": {"unit": unit, "min": lo, "max": hi, "decimals": decimals,
                                             "color": {"mode": "fixed", "fixedColor": "text"},
                                             "thresholds": {"mode": "absolute", "steps": [{"color": "text", "value": None}]}},
                                "overrides": self.overrides()},
                "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                            "orientation": "horizontal", "displayMode": "basic", "showUnfilled": True,
                            "valueMode": "color", "namePlacement": names, "sizing": "auto",
                            "text": {"titleSize": 13, "valueSize": 18}}}

    def heatmap(self, title, desc, expr, unit):
        return {"type": "heatmap", "title": title, "description": desc,
                "targets": [_target(expr, "{{le}}", fmt="heatmap")],
                "fieldConfig": {"defaults": {}, "overrides": []},
                "options": {"calculate": False, "yAxis": {"unit": unit, "axisPlacement": "left"},
                            "rowsFrame": {"layout": "auto"}, "cellGap": 1,
                            "color": {"mode": "scheme", "scheme": "Oranges", "steps": 64, "exponent": 0.5},
                            "tooltip": {"mode": "single", "yHistogram": True}, "legend": {"show": True},
                            "filterValues": {"le": 1e-9}}}

    def config_table(self, title, desc, expr, columns: dict[str, str], capacity: bool):
        """Instant table of an info metric's labels, e.g. vllm:cache_config_info."""
        transformations = [
            {"id": "convertFieldType", "options": {"conversions": [
                {"targetField": "num_gpu_blocks", "destinationType": "number"},
                {"targetField": "block_size", "destinationType": "number"}]}},
        ]
        if capacity:
            transformations.append({"id": "calculateField", "options": {
                "mode": "binary", "alias": "KV capacity (tokens)", "replaceFields": False,
                "binary": {"left": {"matcher": {"id": "byName", "options": "num_gpu_blocks"}},
                           "operator": "*",
                           "right": {"matcher": {"id": "byName", "options": "block_size"}}}}})
            columns = {**columns, "KV capacity (tokens)": "KV capacity (tokens)"}
        transformations.append({"id": "organize", "options": {
            "includeByName": {name: True for name in columns},
            "renameByName": columns,
            "indexByName": {name: i for i, name in enumerate(columns)}}})
        return {"type": "table", "title": title, "description": desc,
                "targets": [_target(expr, "", instant=True, fmt="table")],
                "transformations": transformations,
                "fieldConfig": {"defaults": {"custom": {"align": "auto", "cellOptions": {"type": "auto"}}},
                                "overrides": []},
                "options": {"showHeader": True, "cellHeight": "sm"}}

    # ---------------------------------------------------------------- output
    def write(self, filename, uid, title, description, tags, variables, time_from="now-30m"):
        dashboard = {
            "uid": uid, "title": title, "description": description,
            "tags": [TAG, *tags], "timezone": "utc", "schemaVersion": 41, "version": 1,
            "editable": True, "graphTooltip": 1, "refresh": "10s",
            "time": {"from": time_from, "to": "now"},
            "links": [{"title": "Inference dashboards", "type": "dashboards", "tags": [TAG],
                       "asDropdown": True, "includeVars": False, "keepTime": True}],
            "templating": {"list": variables},
            "annotations": {"list": []},
            "panels": self.panels,
        }
        path = HERE / filename
        path.write_text(json.dumps(dashboard, indent=2) + "\n")
        flat = self.panels + [c for p in self.panels for c in p.get("panels", [])]
        print(f"wrote {path.name}: {sum(p['type'] not in ('row', 'text') for p in flat)} panels")


def either(first: str, second: str) -> str:
    """first + second, treating a missing second series as 0 (counters appear on first use)."""
    return f"{first} + ({second} or 0 * {first})"


def _target(expr, legend, instant=False, fmt="time_series", ref="A"):
    return {"refId": ref, "expr": expr, "legendFormat": legend, "instant": instant,
            "range": not instant, "format": fmt, "datasource": DS}


def _targets(pairs, instant=False):
    return [_target(e, l, instant=instant, ref=chr(65 + i)) for i, (e, l) in enumerate(pairs)]


def query_variable(name, label, query, include_all=True, multi=True):
    return {"name": name, "label": label, "type": "query", "datasource": DS,
            "query": {"query": query, "refId": name}, "definition": query,
            "refresh": 2, "multi": multi, "includeAll": include_all, "allValue": ".*",
            "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "sort": 1}


# -------------------------------------------------------------------- PromQL
class Q:
    """PromQL for one engine's metrics, filtered by `sel` and grouped by `by`."""

    def __init__(self, sel: str, by: str):
        self.sel = sel
        self.by = by
        self.title = {"model_name": "Model", "variant": "Variant", "job": "Engine"}[by]
        self.legend = "{{" + by + "}}"

    def rate(self, metric, w=R, extra=""):
        sel = self.sel[:-1] + extra + "}" if extra else self.sel
        return f"sum by ({self.by}) (rate({metric}{sel}[{w}]))"

    def increase(self, metric, w=G, extra="", by_extra=""):
        sel = self.sel[:-1] + extra + "}" if extra else self.sel
        by = f"{self.by}, {by_extra}" if by_extra else self.by
        return f"round(sum by ({by}) (increase({metric}{sel}[{w}])))"

    def ratio(self, num, den, w=R):
        return f"{self.rate(num, w)} / {self.rate(den, w)}"

    def mean(self, histogram, w=R):
        return self.ratio(f"{histogram}_sum", f"{histogram}_count", w)

    def quantile(self, q, histogram, w=R):
        return f"histogram_quantile({q}, sum by (le, {self.by}) (rate({histogram}_bucket{self.sel}[{w}])))"

    def gauge(self, metric, agg="sum"):
        return f"{agg} by ({self.by}) ({metric}{self.sel})"

    def heatmap(self, histogram):
        return f"sum by (le) (increase({histogram}_bucket{self.sel}[{R}]))"


V = {  # vLLM 0.21 metric names
    "tpot": "vllm:request_time_per_output_token_seconds",
    "ttft": "vllm:time_to_first_token_seconds",
    "e2e": "vllm:e2e_request_latency_seconds",
    "queue": "vllm:request_queue_time_seconds",
    "step": "vllm:inter_token_latency_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "decode": "vllm:request_decode_time_seconds",
    "iter": "vllm:iteration_tokens_total",
    "acc": "vllm:spec_decode_num_accepted_tokens_total",
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "drafts": "vllm:spec_decode_num_drafts_total",
}
CACHE_COLUMNS = {"block_size": "Block size", "num_gpu_blocks": "GPU blocks", "cache_dtype": "KV dtype",
                 "gpu_memory_utilization": "GPU memory share", "enable_prefix_caching": "Prefix caching"}

TPOT_DESC = ("Per-token latency users feel: each request's decode time divided by its generated tokens "
             "(vllm:request_time_per_output_token_seconds, sum / count). Correct with or without "
             "speculative decoding.")
STEP_DESC = ("vllm:inter_token_latency_seconds is recorded once per engine step per request, however many "
             "tokens the step emitted (vllm/v1/metrics/stats.py). Equal to per-token latency without "
             "speculation; with speculation it measures step time and rises even when tokens arrive faster.")
TTFT_DESC = ("Arrival to first token, including queue time. Mean from sum / count; p95 is interpolated "
             "inside vLLM's buckets (0.1, 0.25, 0.5, 0.75, 1 s).")
GOOD_BAD = {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "red", "value": 1}]}
KV_STEPS = [{"color": "green", "value": None}, {"color": "orange", "value": 0.8}, {"color": "red", "value": 0.95}]


def finish_reasons(d: Dashboard, targets, bars: bool, title: str = "Finish reasons") -> dict:
    """Bars compare series; Grafana hides the name of a lone bar, so one series uses a stat."""
    desc = ("Requests by finish reason over the selected range; reasons that did not occur are hidden. "
            "stop: the model ended its answer; length: hit max_tokens; abort: cancelled.")
    if bars:
        return d.bargauge(title, desc, targets, "none", 0, None, 0, "left")
    return d.stat(title, desc, targets, "none", 0, orientation="horizontal")


def vllm_sections(d: Dashboard, q: Q, config_desc: str, spec: str | None, speedup_base: str | None = None):
    """The shared vLLM layout: golden signals, latency, decode internals, saturation, workload.

    spec: None (no speculative row), "full" (spec run) or "collapsed-hint" (row kept, panels empty
    unless --speculative-config is set). speedup_base: variant whose TPOT is the 1.0x reference.
    """
    d.row("Golden signals: selected time range")
    speed = []
    if speedup_base:
        base = (f'scalar(sum(rate({V["tpot"]}_sum{{job="vllm", {q.by}="{speedup_base}"}}[{G}])) / '
                f'sum(rate({V["tpot"]}_count{{job="vllm", {q.by}="{speedup_base}"}}[{G}])))')
        speed = [(d.stat("Per-token speedup vs " + speedup_base,
                         f"{speedup_base} mean time per output token divided by each variant's, over the selected "
                         "range. Above 1 is faster. Needs the reference server running in the same range.",
                         [(f"{base} / ({q.mean(V['tpot'], G)})", q.legend)], "x", 2,
                         {"mode": "absolute", "steps": [{"color": "red", "value": None},
                                                        {"color": "text", "value": 0.98},
                                                        {"color": "green", "value": 1.02}]}), 6)]
    traffic = [
        (d.stat("Requests / s", "Traffic: completed requests per second over the selected range "
                "(vllm:request_success_total, all finish reasons).",
                [(q.rate("vllm:request_success_total", G), q.legend)], "reqps", 2), 6),
        (d.stat("Output tokens / s", "Traffic: generated tokens per second over the selected range "
                "(vllm:generation_tokens_total).",
                [(q.rate("vllm:generation_tokens_total", G), q.legend)], "none", 0), 6),
        (d.stat("Time per output token (mean)", "Latency. " + TPOT_DESC,
                [(q.mean(V["tpot"], G), q.legend)], "s", 1), 6),
    ]
    if speed:
        d.line(4, *traffic, *speed)
    else:
        d.line(4, *traffic, (d.stat("End-to-end latency (mean)", "Latency: arrival to last token per request "
                                    "(vllm:e2e_request_latency_seconds, sum / count).",
                                    [(q.mean(V["e2e"], G), q.legend)], "s", 2), 6))
    d.line(5,
           (d.stat("Time to first token (mean)", "Latency. " + TTFT_DESC,
                   [(q.mean(V["ttft"], G), q.legend)], "s", 1), 6),
           (d.gauge("KV cache usage (peak)", "Saturation: highest fraction of the KV cache pool in use over the "
                    "selected range (vllm:kv_cache_usage_perc). Near 1 means preemptions.",
                    [(f"max by ({q.by}) (max_over_time(vllm:kv_cache_usage_perc{q.sel}[{G}]))", q.legend)],
                    "percentunit", 0, 1, KV_STEPS), 6),
           (d.stat("Waiting requests (peak)", "Saturation: most requests queued at once over the selected "
                   "range (vllm:num_requests_waiting). Sustained queueing means the server is past capacity.",
                   [(f"max by ({q.by}) (max_over_time(vllm:num_requests_waiting{q.sel}[{G}]))", q.legend)],
                   "none", 0, {"mode": "absolute", "steps": [{"color": "green", "value": None},
                                                             {"color": "orange", "value": 1}]}), 6),
           (d.stat("Errors: preemptions + aborts", "Errors: requests preempted (vllm:num_preemptions_total) plus "
                   "requests aborted (finished_reason=abort) over the selected range. Should be 0; the Preemptions "
                   "panel and Finish reasons break it down.",
                   [(either(q.increase("vllm:num_preemptions_total"),
                            q.increase("vllm:request_success_total", extra=', finished_reason="abort"')), q.legend)],
                   "none", 0, GOOD_BAD), 6))

    d.row("Latency")
    d.line(8,
           (d.ts("Time per output token (mean)", TPOT_DESC, [(q.mean(V["tpot"]), q.legend)], "s", 0), 12),
           (d.ts("Time to first token: mean and p95", TTFT_DESC + " Solid: mean. Dashed: p95.",
                 [(q.mean(V["ttft"]), q.legend[:-2] + "}} mean"),
                  (q.quantile(0.95, V["ttft"]), q.legend[:-2] + "}} p95")], "s", 0, dashed="p95"), 12))
    d.line(8,
           (d.ts("End-to-end latency: mean and p95", "Arrival to last token (vllm:e2e_request_latency_seconds). "
                 "Solid: mean. Dashed: p95, bucket-interpolated.",
                 [(q.mean(V["e2e"]), q.legend[:-2] + "}} mean"),
                  (q.quantile(0.95, V["e2e"]), q.legend[:-2] + "}} p95")], "s", 0, dashed="p95"), 8),
           (d.ts("Queue time (mean)", "Arrival to first scheduling (vllm:request_queue_time_seconds, sum / count). "
                 "Rising queue time means the server is past its capacity. Mean only: the smallest bucket is 0.3 s.",
                 [(q.mean(V["queue"]), q.legend)], "s", 0), 8),
           (d.ts("Engine step time per request (mean)", STEP_DESC, [(q.mean(V["step"]), q.legend)], "s", 0), 8))

    d.row("Throughput, prefill and decode")
    d.line(8,
           (d.ts("Prompt vs generated tokens / s", "Solid: generated tokens per second (decode work). Dashed: "
                 "prompt tokens per second (prefill work).",
                 [(q.rate("vllm:generation_tokens_total"), q.legend[:-2] + "}} generated"),
                  (q.rate("vllm:prompt_tokens_total"), q.legend[:-2] + "}} prompt")], "short", 0, dashed="prompt"), 12),
           (d.ts("Prefill vs decode time per request (mean)", "Solid: decode phase per request (first to last "
                 "token). Dashed: prefill phase (scheduled to first token). From vllm:request_decode_time_seconds "
                 "and vllm:request_prefill_time_seconds.",
                 [(q.mean(V["decode"]), q.legend[:-2] + "}} decode"),
                  (q.mean(V["prefill"]), q.legend[:-2] + "}} prefill")], "s", 0, dashed="prefill"), 12))
    d.line(8,
           (d.heatmap("Tokens per engine step", "Distribution of tokens processed per engine step "
                      "(vllm:iteration_tokens_total), all selected series. Small steps are decode-only batches; "
                      "large steps include prefill chunks.", q.heatmap(V["iter"]), "short"), 12),
           (d.ts("Mean tokens per engine step", "Mean of vllm:iteration_tokens_total: batch size in tokens.",
                 [(q.mean(V["iter"]), q.legend)], "short", 0), 12))

    d.row("Saturation and KV cache")
    d.line(8,
           (d.ts("Running and waiting requests", "Solid: requests in the running batch (engine limit "
                 "--max-num-seqs). Dashed: requests waiting to be scheduled.",
                 [(q.gauge("vllm:num_requests_running"), q.legend[:-2] + "}} running"),
                  (q.gauge("vllm:num_requests_waiting"), q.legend[:-2] + "}} waiting")], "none", 0,
                 dashed="waiting"), 6),
           (d.ts("KV cache usage", "Fraction of the KV cache pool in use (vllm:kv_cache_usage_perc). Pools differ "
                 "in size between servers: see the engine configuration table.",
                 [(q.gauge("vllm:kv_cache_usage_perc", "max"), q.legend)], "percentunit", 0, 1), 6),
           (d.ts("Preemptions / s", "Requests evicted from the running batch under KV cache pressure "
                 "(vllm:num_preemptions_total). Any sustained value means the cache is too small for the load.",
                 [(q.rate("vllm:num_preemptions_total"), q.legend)], "short", 0), 6),
           (d.ts("Prefix cache hit rate", "Cached prompt tokens / queried prompt tokens (vllm:prefix_cache_hits_total "
                 "/ vllm:prefix_cache_queries_total). Empty or 0 when prefix caching is off.",
                 [(q.ratio("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"), q.legend)],
                 "percentunit", 0, 1), 6))

    if spec:
        d.row("Speculative decoding" if spec == "full" else
              "Speculative decoding (click to open; empty unless --speculative-config is set)",
              collapsed=spec != "full")
        acc_rate = q.ratio(V["acc"], V["drafted"])
        acc_len = f"1 + {q.ratio(V['acc'], V['drafts'])}"
        if spec == "full":
            d.line(5,
                   (d.gauge("Draft acceptance rate (selected range)", "Accepted / drafted tokens over the selected "
                            "range.", [(q.ratio(V["acc"], V["drafted"], G), q.legend)], "percentunit", 0, 1,
                            [{"color": "red", "value": None}, {"color": "orange", "value": 0.3},
                             {"color": "green", "value": 0.5}]), 12),
                   (d.stat("Mean acceptance length (selected range)", "1 + accepted / drafts over the selected range.",
                           [(f"1 + {q.ratio(V['acc'], V['drafts'], G)}", q.legend)], "none", 2), 12))

        d.line(8,
               (d.ts("Draft acceptance rate", "Accepted / drafted tokens (formula from "
                     "vllm/v1/spec_decode/metrics.py).", [(acc_rate, q.legend)], "percentunit", 0, 1), 8),
               (d.ts("Mean acceptance length", "Tokens emitted per verification step (1 + accepted / drafts, "
                     "including the bonus token). Upper bound is draft length + 1.",
                     [(acc_len, q.legend)], "none", 1), 8),
               (d.ts("Drafted vs accepted tokens / s", "Solid: accepted draft tokens per second. Dashed: drafted "
                     "tokens per second. The gap is compute spent on rejected drafts.",
                     [(q.rate(V["acc"]), q.legend[:-2] + "}} accepted"),
                      (q.rate(V["drafted"]), q.legend[:-2] + "}} drafted")], "short", 0, dashed="drafted"), 8))
        d.line(8,
               (d.bargauge("Acceptance rate by draft position", "Share of drafts whose token at each position was "
                           "accepted, over the selected range (vllm:spec_decode_num_accepted_tokens_per_pos_total / "
                           "drafts). pos 0 is the first drafted token; later positions are accepted less often.",
                           [((f"sum by ({q.by}, position) (increase(vllm:spec_decode_num_accepted_tokens_per_pos_total"
                              f"{q.sel}[{G}])) / on ({q.by}) group_left sum by ({q.by}) (increase({V['drafts']}"
                              f"{q.sel}[{G}]))"), q.legend[:-2] + "}} pos {{position}}")], "percentunit", 0, 1), 12),
               (d.ts("Rejected draft tokens / s", "Drafted minus accepted tokens per second: verification work "
                     "that produced no output.",
                     [(f"{q.rate(V['drafted'])} - {q.rate(V['acc'])}", q.legend)], "short", 0), 12))
    d.row("Workload and configuration")
    d.line(8,
           (d.heatmap("Prompt length per request", "Prompt tokens per request (vllm:request_prompt_tokens).",
                      q.heatmap("vllm:request_prompt_tokens"), "short"), 8),
           (d.heatmap("Generated length per request", "Generated tokens per request "
                      "(vllm:request_generation_tokens). A band at the max_tokens cap means answers were cut off.",
                      q.heatmap("vllm:request_generation_tokens"), "short"), 8),
           (finish_reasons(d, [(q.increase("vllm:request_success_total", by_extra="finished_reason") + " > 0",
                                q.legend[:-2] + "}} {{finished_reason}}")], bars=q.by != "model_name"), 8))
    # vllm:cache_config_info carries no model_name label; variant labels come from Prometheus.
    info_sel, info_cols = (('{job="vllm"}', CACHE_COLUMNS) if q.by == "model_name"
                           else (q.sel, {q.by: q.title, **CACHE_COLUMNS}))
    d.line(6, (d.config_table("Engine configuration", config_desc,
                              f"last_over_time(vllm:cache_config_info{info_sel}[{G}])",
                              info_cols, capacity=True), 24))


# -------------------------------------------------------------------- dashboards
def vllm_server():
    d = Dashboard({"qwen3-8b": "#3987e5"})
    q = Q('{job="vllm", model_name=~"$model_name"}', "model_name")
    d.line(3, (d.text("About", (
        "One vLLM 0.21 server (Prometheus job `vllm`), scraped every 5 s. Top row: the four golden signals over "
        "the selected time range. **Per-token latency is time per output token**, not the engine step time. "
        "Means are exact; percentiles are interpolated inside vLLM's histogram buckets. Hover the (i) on any "
        "panel for its metric and caveats. Generated by `observability/build_dashboards.py`.")), 24))
    vllm_sections(d, q, "vLLM KV cache configuration (vllm:cache_config_info labels). KV capacity = GPU blocks x "
                  "block size, the tokens of context the server can hold at once.", spec="collapsed-hint")
    d.write("grafana.json", "b281712d-8bff-41ef-9f3f-71ad43c05e9b", "vLLM server",
            "One vLLM server: golden signals, latency, prefill and decode, saturation, workload.",
            ["vllm"], [query_variable("model_name", "Model", 'label_values(vllm:num_requests_running{job="vllm"}, model_name)')])


def quant():
    d = Dashboard({"bf16": "#3987e5", "fp8": "#d95926", "awq": "#2a9d5c"})
    q = Q('{job="vllm", variant=~"$variant"}', "variant")
    d.line(3, (d.text("About", (
        "Week 6: vLLM 0.21 serving the same model as BF16, FP8 and AWQ, one server per `variant` label. "
        "Compare like for like: the same load hits every variant. **KV capacity** in the configuration table "
        "is where quantization frees memory. Per-token latency is time per output token. Generated by "
        "`observability/build_dashboards.py`.")), 24))
    vllm_sections(d, q, "KV cache configuration per variant (vllm:cache_config_info labels). KV capacity = GPU "
                  "blocks x block size: smaller weights leave more memory for the KV cache.",
                  spec=None, speedup_base="bf16")
    d.write("quant-grafana.json", "quant-live", "vLLM quantization variants live",
            "vLLM BF16, FP8 and AWQ variants split by the variant label in the Prometheus config.",
            ["vllm", "quantization"],
            [query_variable("variant", "Variant", 'label_values(vllm:num_requests_running{job="vllm"}, variant)')])


def specdec():
    d = Dashboard({"baseline": "#3987e5", "eagle3-k3": "#d95926", "eagle3-k1": "#2a9d5c", "eagle3-k5": "#9b59d0"})
    q = Q('{job="vllm", variant=~"$variant"}', "variant")
    d.line(3, (d.text("About", (
        "Week 7: vLLM 0.21 with and without an EAGLE-3 speculator, one server per `variant` label. "
        "**Use time per output token, not engine step time**: a step that emits several accepted tokens looks "
        "slower per step but is faster per token. Generated by `observability/build_dashboards.py`.")), 24))
    vllm_sections(d, q, "KV cache configuration per variant (vllm:cache_config_info labels). The speculator's "
                  "weights and KV cache take memory, so the EAGLE-3 server holds fewer tokens.",
                  spec="full", speedup_base="baseline")
    d.write("specdec-grafana.json", "specdec-live", "vLLM speculative decoding live",
            "vLLM 0.21 baseline and EAGLE-3 servers split by the variant label in the Prometheus config.",
            ["vllm", "speculative-decoding"],
            [query_variable("variant", "Variant", 'label_values(vllm:num_requests_running{job="vllm"}, variant)')])


def engines():
    d = Dashboard({"vllm": "#3987e5", "sglang": "#d95926"})
    v = Q('{job="vllm"}', "job")
    s = Q('{job="sglang"}', "job")
    d.line(3, (d.text("About", (
        "vLLM 0.21 and SGLang 0.5.9 serving the same model, one line per engine (Prometheus `job`). Panels pair "
        "the closest equivalent metrics; each description names both. **Per-token latency**: vLLM time per output "
        "token vs SGLang inter-token latency, which SGLang records per token. SGLang's prompt and output length "
        "histograms need `--collect-tokens-histogram`, so workload panels are vLLM only. Generated by "
        "`observability/build_dashboards.py`.")), 24))

    d.row("Golden signals: selected time range")
    d.line(4,
           (d.stat("Requests / s", "Traffic over the selected range. vLLM: vllm:request_success_total. "
                   "SGLang: sglang:num_requests_total.",
                   [(v.rate("vllm:request_success_total", G), "vllm"), (s.rate("sglang:num_requests_total", G), "sglang")],
                   "reqps", 2), 6),
           (d.stat("Output tokens / s", "Traffic: generated tokens per second over the selected range "
                   "(vllm:generation_tokens_total, sglang:generation_tokens_total).",
                   [(v.rate("vllm:generation_tokens_total", G), "vllm"), (s.rate("sglang:generation_tokens_total", G), "sglang")],
                   "none", 0), 6),
           (d.stat("Per-token latency (mean)", "Latency per generated token. vLLM: request time per output token "
                   "(sum / count). SGLang: inter-token latency, which SGLang records per token (interval divided "
                   "by tokens emitted).",
                   [(v.mean(V["tpot"], G), "vllm"), (s.mean("sglang:inter_token_latency_seconds", G), "sglang")],
                   "s", 1), 6),
           (d.stat("End-to-end latency (mean)", "Latency: arrival to last token, sum / count "
                   "(vllm:e2e_request_latency_seconds, sglang:e2e_request_latency_seconds).",
                   [(v.mean(V["e2e"], G), "vllm"), (s.mean("sglang:e2e_request_latency_seconds", G), "sglang")],
                   "s", 2), 6))
    d.line(5,
           (d.stat("Time to first token (mean)", "Latency: arrival to first token, sum / count "
                   "(vllm:time_to_first_token_seconds, sglang:time_to_first_token_seconds).",
                   [(v.mean(V["ttft"], G), "vllm"), (s.mean("sglang:time_to_first_token_seconds", G), "sglang")],
                   "s", 1), 6),
           (d.gauge("KV cache usage (peak)", "Saturation: highest KV cache use over the selected range. vLLM: "
                    "vllm:kv_cache_usage_perc. SGLang: sglang:token_usage (used / total KV tokens).",
                    [(f"max by (job) (max_over_time(vllm:kv_cache_usage_perc{v.sel}[{G}]))", "vllm"),
                     (f"max by (job) (max_over_time(sglang:token_usage{s.sel}[{G}]))", "sglang")],
                    "percentunit", 0, 1, KV_STEPS), 6),
           (d.stat("Queued requests (peak)", "Saturation: most requests waiting at once over the selected range "
                   "(vllm:num_requests_waiting, sglang:num_queue_reqs).",
                   [(f"max by (job) (max_over_time(vllm:num_requests_waiting{v.sel}[{G}]))", "vllm"),
                    (f"max by (job) (max_over_time(sglang:num_queue_reqs{s.sel}[{G}]))", "sglang")],
                   "none", 0, {"mode": "absolute", "steps": [{"color": "green", "value": None},
                                                             {"color": "orange", "value": 1}]}), 6),
           (d.stat("Errors: preemptions + aborts", "Errors over the selected range. vLLM: preemptions plus "
                   "finished_reason=abort. SGLang: retractions (sglang:num_retractions sum) plus "
                   "sglang:num_aborted_requests_total. Should be 0.",
                   [(either(v.increase("vllm:num_preemptions_total"),
                            v.increase("vllm:request_success_total", extra=', finished_reason="abort"')), "vllm"),
                    (either(s.increase("sglang:num_retractions_sum"), s.increase("sglang:num_aborted_requests_total")),
                     "sglang")], "none", 0, GOOD_BAD), 6))

    d.row("Latency")
    d.line(8,
           (d.ts("Per-token latency (mean)", "vLLM: request time per output token. SGLang: inter-token latency "
                 "(per token by construction). Both sum / count.",
                 [(v.mean(V["tpot"]), "vllm"), (s.mean("sglang:inter_token_latency_seconds"), "sglang")], "s", 0), 12),
           (d.ts("Time to first token: mean and p95", "Solid: mean. Dashed: p95, interpolated inside each "
                 "engine's buckets (vLLM 0.1, 0.25, 0.5 s; SGLang 0.1, 0.2, 0.4 s).",
                 [(v.mean(V["ttft"]), "vllm mean"), (s.mean("sglang:time_to_first_token_seconds"), "sglang mean"),
                  (v.quantile(0.95, V["ttft"]), "vllm p95"),
                  (s.quantile(0.95, "sglang:time_to_first_token_seconds"), "sglang p95")], "s", 0, dashed="p95"), 12))
    d.line(8,
           (d.ts("End-to-end latency: mean and p95", "Arrival to last token. Solid: mean. Dashed: p95.",
                 [(v.mean(V["e2e"]), "vllm mean"), (s.mean("sglang:e2e_request_latency_seconds"), "sglang mean"),
                  (v.quantile(0.95, V["e2e"]), "vllm p95"),
                  (s.quantile(0.95, "sglang:e2e_request_latency_seconds"), "sglang p95")], "s", 0, dashed="p95"), 8),
           (d.ts("Queue time (mean)", "Arrival to scheduling, sum / count (vllm:request_queue_time_seconds, "
                 "sglang:queue_time_seconds).",
                 [(v.mean(V["queue"]), "vllm"), (s.mean("sglang:queue_time_seconds"), "sglang")], "s", 0), 8),
           (d.ts("Per-token latency p95", "p95 of per-token latency. SGLang's buckets are 2 ms apart up to 40 ms, "
                 "so its p95 is precise; vLLM's request TPOT buckets jump from 10 to 25 ms, so its p95 is "
                 "interpolated.",
                 [(v.quantile(0.95, V["tpot"]), "vllm"),
                  (s.quantile(0.95, "sglang:inter_token_latency_seconds"), "sglang")], "s", 0), 8))

    d.row("Throughput")
    d.line(8,
           (d.ts("Requests / s", "Completed requests per second.",
                 [(v.rate("vllm:request_success_total"), "vllm"), (s.rate("sglang:num_requests_total"), "sglang")],
                 "reqps", 0), 8),
           (d.ts("Output tokens / s", "Generated tokens per second (decode work).",
                 [(v.rate("vllm:generation_tokens_total"), "vllm"), (s.rate("sglang:generation_tokens_total"), "sglang")],
                 "short", 0), 8),
           (d.ts("Prompt tokens / s", "Prompt tokens per second (prefill work).",
                 [(v.rate("vllm:prompt_tokens_total"), "vllm"), (s.rate("sglang:prompt_tokens_total"), "sglang")],
                 "short", 0), 8))

    d.row("Saturation and cache")
    d.line(8,
           (d.ts("Running and queued requests", "Solid: requests in the running batch (vllm:num_requests_running, "
                 "sglang:num_running_reqs). Dashed: queued (vllm:num_requests_waiting, sglang:num_queue_reqs).",
                 [(v.gauge("vllm:num_requests_running"), "vllm running"), (s.gauge("sglang:num_running_reqs"), "sglang running"),
                  (v.gauge("vllm:num_requests_waiting"), "vllm queued"), (s.gauge("sglang:num_queue_reqs"), "sglang queued")],
                 "none", 0, dashed="queued"), 6),
           (d.ts("KV cache usage", "vLLM: vllm:kv_cache_usage_perc. SGLang: sglang:token_usage.",
                 [(v.gauge("vllm:kv_cache_usage_perc", "max"), "vllm"), (s.gauge("sglang:token_usage", "max"), "sglang")],
                 "percentunit", 0, 1), 6),
           (d.ts("Preemptions / retractions per s", "Requests evicted under memory pressure. vLLM: "
                 "vllm:num_preemptions_total. SGLang: sum of the sglang:num_retractions histogram.",
                 [(v.rate("vllm:num_preemptions_total"), "vllm"), (s.rate("sglang:num_retractions_sum"), "sglang")],
                 "short", 0), 6),
           (d.ts("Prefix cache hit rate", "Share of prompt tokens served from cache. vLLM: prefix cache hits / "
                 "queries. SGLang: cached prompt tokens / prompt tokens (sglang:cached_tokens_total / "
                 "sglang:prompt_tokens_total).",
                 [(v.ratio("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"), "vllm"),
                  (s.ratio("sglang:cached_tokens_total", "sglang:prompt_tokens_total"), "sglang")],
                 "percentunit", 0, 1), 6))
    d.line(5,
           (d.stat("SGLang KV capacity", "Tokens of context SGLang's KV pool holds (sglang:max_total_num_tokens).",
                   [(f"max by (job) (max_over_time(sglang:max_total_num_tokens{s.sel}[{G}]))", "sglang")], "none", 0), 6),
           (d.config_table("vLLM KV cache configuration", "vllm:cache_config_info labels. KV capacity = GPU blocks "
                           "x block size, comparable with SGLang's max_total_num_tokens.",
                           f"last_over_time(vllm:cache_config_info{v.sel}[{G}])", {"job": "Engine", **CACHE_COLUMNS},
                           capacity=True), 18))

    d.row("Workload (vLLM)")
    d.line(8,
           (d.heatmap("vLLM prompt length per request", "vllm:request_prompt_tokens. SGLang's equivalent "
                      "(sglang:prompt_tokens_histogram) needs --collect-tokens-histogram.",
                      v.heatmap("vllm:request_prompt_tokens"), "short"), 8),
           (d.heatmap("vLLM generated length per request", "vllm:request_generation_tokens.",
                      v.heatmap("vllm:request_generation_tokens"), "short"), 8),
           (finish_reasons(d, [(v.increase("vllm:request_success_total", by_extra="finished_reason") + " > 0",
                                "vllm {{finished_reason}}")], bars=False, title="vLLM finish reasons"), 8))
    d.write("engines-grafana.json", "engines-live", "vLLM vs SGLang live",
            "vLLM and SGLang serving the same model, one line per engine.", ["vllm", "sglang"], [],
            time_from="now-15m")


if __name__ == "__main__":
    vllm_server()
    engines()
    quant()
    specdec()
