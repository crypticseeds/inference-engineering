#!/usr/bin/env bash
# Write a Prometheus config for the Week 7 speculative decoding run
# (specdec-grafana.json) into a private file outside the repo and print its path.
# Each argument is variant=host, e.g. baseline=https://...modal.direct
# eagle3-k3=https://...modal.direct. The variant label splits every panel.
# Usage: export PROMETHEUS_CONFIG="$(./render-prometheus-specdec.sh baseline=<host> eagle3-k3=<host>)"
# Every scrape keeps the GPUs awake: run `docker compose down` when the session ends.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <variant>=<host> [<variant>=<host> ...]" >&2
  exit 2
fi

umask 022
out="$(mktemp -d "${TMPDIR:-/tmp}/prometheus.XXXXXX")/prometheus.yaml"
{
  cat <<'EOF'
global:
  scrape_interval: 5s
  evaluation_interval: 30s

scrape_configs:
  - job_name: vllm # deploy/modal/vllm_qwen3_8b.py
    scheme: https
    metrics_path: /metrics
    static_configs:
EOF
  for pair in "$@"; do
    variant="${pair%%=*}"
    host="${pair#*=}"
    host="${host#https://}"
    host="${host%/}"
    if [[ -z "$variant" || -z "$host" || "$variant" == "$pair" ]]; then
      echo "bad argument: $pair (want variant=host)" >&2
      exit 2
    fi
    printf '      - targets: ["%s:443"]\n        labels:\n          variant: %s\n' "$host" "$variant"
  done
} > "$out"
echo "$out"
