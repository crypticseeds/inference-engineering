"""Week 7 speculative decoding benchmark: MT-Bench at fixed request rates, from a Modal CPU container.

    modal run benchmarks/specdec_modal.py::prefetch   # once, on CPU, before any GPU starts
    modal run benchmarks/specdec_modal.py::main --plan smoke --target https://<host> --stem <stem>/<variant>

benchmarks/run_specdec_sweep.sh runs the whole comparison with a GPU time cap.

vLLM 0.21.0 `vllm bench serve` sends MT-Bench first-turn questions to
/v1/chat/completions. The server applies the Qwen3 chat template with thinking
off (launcher CHAT_BENCH=1), so the client skips its own template. Greedy
decoding, natural answer length capped at 512 tokens, Poisson arrivals.

Plans:
- equality: 20 prompts one at a time, with per-request text, to check that greedy
  output is identical with and without speculation
- smoke: equality plus two short loaded stages, to verify the dashboard
- sweep: 0.5, 1, 2, 4, 8, 16 req/s, then unlimited rate
- spot: 0.5 and 16 req/s only, for the k=1 and k=5 speculator checks

Reports go to the inference-engineering-benchmark-results Volume under <stem>/:

    modal volume get inference-engineering-benchmark-results <stem> <local-dir>

Reports record the target URL. Replace it with MODAL_HOST before committing.
"""

import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

MODEL_NAME = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SERVED_MODEL_NAME = "qwen3-8b"
# Must match the speculator pinned in deploy/modal/vllm_qwen3_8b.py.
SPECULATOR = "RedHatAI/Qwen3-8B-speculator.eagle3"
SPECULATOR_REVISION = "08610ffa01dd9f16731fe8f627b85905b6aa51c4"
RESULTS_DIR = "/results"
READY_TIMEOUT_SECONDS = 15 * 60
SETTLE_SECONDS = 10
# The engine downloaded this revision into the shared cache Volume; loading the
# tokenizer from it pins the revision for the client.
TOKENIZER = "/root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/" + MODEL_REVISION
# vllm bench loads MT-Bench with load_dataset() and no revision option, so the
# client checks the dataset is still at the pinned commit before sending anything.
DATASET = "philschmid/mt-bench"
DATASET_REVISION = "bd19d60b9afe5201563a1008f58959322187d924"
OUTPUT_CAP = 512
SEED = 42


def rate_stage(rate: float) -> tuple[str, str, int, int | None, bool]:
    # About 60 s of arrivals, and at least one pass over the 80 questions.
    return (f"{rate:g}rps", f"{rate:g}", max(80, int(60 * rate)), None, False)


EQUALITY = ("equality-c1", "inf", 20, 1, True)
# (report name, request rate, prompts, max concurrency, save per-request detail)
PLANS = {
    "equality": [EQUALITY],
    "smoke": [EQUALITY, rate_stage(1), rate_stage(4)],
    "sweep": [rate_stage(r) for r in (0.5, 1, 2, 4, 8, 16)] + [("unlimited", "inf", 480, None, False)],
    "spot": [rate_stage(0.5), rate_stage(16)],
}

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    # The bench extra adds `datasets`, which vllm bench needs for Hugging Face datasets.
    .uv_pip_install("vllm[bench]==0.21.0")
)
results = modal.Volume.from_name("inference-engineering-benchmark-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("inference-engineering-huggingface-cache", create_if_missing=True)
app = modal.App("inference-engineering-specdec-bench")


# CPU only: fills the shared cache Volume so no GPU is billed during downloads.
@app.function(image=image, timeout=30 * 60, volumes={"/root/.cache/huggingface": hf_cache})
def prefetch():
    from huggingface_hub import snapshot_download

    for repo, revision in ((MODEL_NAME, MODEL_REVISION), (SPECULATOR, SPECULATOR_REVISION)):
        print(snapshot_download(repo, revision=revision), flush=True)
    print(snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION), flush=True)
    hf_cache.commit()


# Same broad region as the GPU endpoints (launcher COMPUTE_REGION=us).
@app.function(
    image=image,
    region="us",
    cpu=4,
    memory=8192,
    timeout=60 * 60,
    volumes={RESULTS_DIR: results, "/root/.cache/huggingface": hf_cache},
)
def run_plan(plan: str, target: str, out_dir: str) -> list[str]:
    from huggingface_hub import HfApi

    sha = HfApi().dataset_info(DATASET).sha
    if sha != DATASET_REVISION:
        raise RuntimeError(f"{DATASET} is at {sha}, expected {DATASET_REVISION}")
    wait_until_healthy(target)
    time.sleep(SETTLE_SECONDS)
    Path(RESULTS_DIR, out_dir).mkdir(parents=True, exist_ok=True)
    written = []
    for name, rate, prompts, concurrency, detailed in PLANS[plan]:
        command = [
            "vllm", "bench", "serve",
            "--backend", "openai-chat", "--endpoint", "/v1/chat/completions", "--base-url", target,
            "--model", MODEL_NAME, "--tokenizer", TOKENIZER, "--served-model-name", SERVED_MODEL_NAME,
            "--dataset-name", "hf", "--dataset-path", DATASET, "--skip-chat-template",
            "--hf-output-len", str(OUTPUT_CAP), "--num-prompts", str(prompts), "--seed", str(SEED),
            "--temperature", "0", "--request-rate", rate,
            "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99",
            "--save-result", "--result-dir", f"{RESULTS_DIR}/{out_dir}", "--result-filename", f"{name}.json",
        ]
        if concurrency is not None:
            command += ["--max-concurrency", str(concurrency)]
        if detailed:
            command.append("--save-detailed")
        print(f"== {name}", flush=True)
        subprocess.run(command, check=True)
        results.commit()
        written.append(f"{out_dir}/{name}.json")
    return written


def wait_until_healthy(target: str) -> None:
    # Keep GPU cold starts out of the measured stages.
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{target}/health", timeout=30):
                print("Endpoint healthy", flush=True)
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(5)
    raise TimeoutError(f"{target}/health did not return 200 within {READY_TIMEOUT_SECONDS} s")


@app.local_entrypoint()
def main(plan: str, target: str, stem: str):
    if plan not in PLANS:
        raise SystemExit(f"--plan must be one of {sorted(PLANS)}")
    for path in run_plan.remote(plan, target.rstrip("/"), stem):
        print("wrote", path)
