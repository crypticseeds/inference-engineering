#!/usr/bin/env bash
# shellcheck disable=SC2317 # cleanup and its helpers run from the EXIT trap
# Week 7 speculative decoding comparison with a hard GPU time cap: serve the plain
# and EAGLE-3 k=3 servers, run the equality check twice and the rate sweep on both,
# stop every app, then download the reports. Apps are stopped on success, failure
# or timeout. Run `modal run benchmarks/specdec_modal.py::prefetch` first.
# Usage: run_specdec_sweep.sh <stem> <local-dir> <baseline-url> <eagle3-url>
set -uo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <stem> <local-dir> <baseline-url> <eagle3-url>" >&2
  exit 2
fi
cd "$(dirname "$0")/.." || exit 1
stem=$1 out=$2 baseline_url=$3 eagle_url=$4
# Seconds from `modal serve` to forced shutdown. Two L40S in a broad region cost
# about $4.60 an hour, so 38 minutes is about $2.90.
cap=${GPU_CAP_SECONDS:-2280}
logs=$(mktemp -d "${TMPDIR:-/tmp}/specdec-logs.XXXXXX")
export COMPUTE_REGION=us GPU_PROFILE=L40S CHAT_BENCH=1
apps="inference-engineering-qwen3-8b inference-engineering-qwen3-8b-eagle3-k3 inference-engineering-specdec-bench"

running_apps() {
  modal app list --json | python3 -c '
import json, sys
names = set(sys.argv[1].split())
for app in json.load(sys.stdin):
    if app["description"] in names and app["state"] != "stopped":
        print(app["app_id"])' "$apps"
}

cleanup() {
  trap '' INT TERM
  echo "== stopping apps $(date -u +%T)"
  for pid in $(jobs -p); do
    pkill -P "$pid" 2>/dev/null
    kill "$pid" 2>/dev/null
  done
  for id in $(running_apps); do modal app stop --yes "$id"; done
  sleep 10
  left=$(running_apps)
  if [[ -n "$left" ]]; then
    echo "WARNING: still running, stop by hand: $left"
  else
    echo "all apps stopped $(date -u +%T)"
  fi
  mkdir -p "$out"
  modal volume get --force inference-engineering-benchmark-results "$stem" "$out"
  echo "server logs: $logs"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

client() { # variant url plan stem-suffix
  modal run benchmarks/specdec_modal.py::main --plan "$3" --target "$2" --stem "$stem/$1$4"
}

run_variant() { # variant url
  client "$1" "$2" equality "" && client "$1" "$2" equality -repeat && client "$1" "$2" sweep ""
}

echo "== serving $(date -u +%T), cap ${cap}s"
SPECULATIVE_TOKENS=0 modal serve deploy/modal/vllm_qwen3_8b.py >"$logs/serve-baseline.log" 2>&1 &
SPECULATIVE_TOKENS=3 modal serve deploy/modal/vllm_qwen3_8b.py >"$logs/serve-eagle3-k3.log" 2>&1 &
(sleep "$cap" && echo "== time cap reached" && kill -TERM $$) &

run_variant baseline "$baseline_url" >"$logs/client-baseline.log" 2>&1 &
baseline_pid=$!
run_variant eagle3-k3 "$eagle_url" >"$logs/client-eagle3-k3.log" 2>&1 &
eagle_pid=$!
echo "client logs: $logs"

result=0
wait "$baseline_pid" || result=1
echo "== baseline done (failed so far: $result) $(date -u +%T)"
wait "$eagle_pid" || result=1
echo "== eagle3-k3 done (failed: $result) $(date -u +%T)"
exit "$result"
