"""Raycluster-specific configuration.

All cluster infrastructure settings live here. Imported by runner scripts.
"""

# Cluster infrastructure
CLUSTER_VM = "10.0.50.65"
CLUSTER_VM_HOST = "gho-vm-2.lab.supportvectors.ai"
CLUSTER_USER = "achidamb"
SSH_KEY = "~/.ssh/id_ed25519"

# Inference API
INFERENCE_HOST = "10.0.10.66"
INFERENCE_PORT = 8123
INFERENCE_BASE_URL = f"http://{INFERENCE_HOST}:{INFERENCE_PORT}/v1"

# Model identifiers.
#
# MODEL_NAME: the API id we send in chat-completions requests. The vLLM
# endpoint at INFERENCE_BASE_URL has historically served different
# underlying weights under this id (Qwen3.5-27B at one point, OpenAI
# gpt-oss-120b at another). DO NOT trust MODEL_NAME alone — call
# verify_served_model() at run start and stamp served_model_metadata()
# into result.json so each run is self-describing.
#
# MODEL_TAG: stable directory name. Kept as "qwen3.5-27b" for backwards
# compatibility with existing runs/ tree even though the cluster may now
# serve gpt-oss-120b. The actual served model is recorded per-run in
# result.json["served_model_id"].
MODEL_NAME = "openai/gpt-oss-120b"
MODEL_TAG = "qwen3.5-27b"
# Legacy alias kept for backwards compatibility with existing runner imports.
# Prefer reading served_model_metadata() at runtime — that is authoritative.
MODEL_FULL_NAME = MODEL_NAME

# Model behavior
# Reasoning model with thinking disabled via extra_body.chat_template_kwargs.
# With thinking disabled, responses come cleanly in the content field.
DISABLE_THINKING = True  # Passes enable_thinking=false to suppress CoT in output
MAX_TOKENS_QA = 512  # HotpotQA, HoVer, PUPA, IFBench (matches GEPA paper)
MAX_TOKENS_MATH = 4096  # AIME, LiveBench — needs to show work (matches GEPA paper)
MAX_TOKENS_REFLECT = 4096  # Reflection LM for prompt generation (increased from 2048 — ISO prompts are longer)

# Benchmark → max_tokens mapping
BENCHMARK_MAX_TOKENS = {
    "hotpotqa": MAX_TOKENS_QA,
    "hover": MAX_TOKENS_QA,
    "pupa": MAX_TOKENS_QA,
    "ifbench": MAX_TOKENS_QA,
    "livebench": MAX_TOKENS_MATH,
    "aime": MAX_TOKENS_MATH,
}

# Experiment settings
INFRA_TAG = "raycluster"
BENCHMARKS = ["hotpotqa", "hover", "pupa", "ifbench", "livebench"]
SEEDS = [42, 123, 456, 789, 1024]

# Parallelism — vLLM handles concurrent requests via continuous batching.
# KV cache usage is ~1.3% at 6 concurrent requests, so 16 workers is safe.
# Math benchmarks (4096 tokens) need fewer workers to avoid timeouts under load.
PARALLEL_WORKERS = 16
BENCHMARK_PARALLEL_WORKERS = {
    "hotpotqa": 16,
    "hover": 16,
    "pupa": 16,
    "ifbench": 16,
    "livebench": 8,  # 4096 max_tokens — increased from 4 (KV at 0.3%, safe headroom)
    "aime": 12,      # 4096 max_tokens — increased from 4 (KV at 0.3%, safe headroom)
}

# Hyperparameters (match GEPA paper)
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20

# Paths (on cluster)
CLUSTER_PROJECT_DIR = "~/projects/gepa-mutations"
CLUSTER_RUNS_DIR = f"{CLUSTER_PROJECT_DIR}/runs/{MODEL_TAG}"


# ---------------------------------------------------------------------------
# Served-model verification
# ---------------------------------------------------------------------------
#
# The vLLM endpoint may be serving a different model than MODEL_NAME claims.
# These helpers query /v1/models at runtime so each run can verify what is
# actually loaded and stamp the answer into its result.json.

import json as _json
import urllib.request as _urlreq
import urllib.error as _urlerr


class ServedModelMismatch(RuntimeError):
    """Raised when the served model id doesn't match what we expect."""


def query_served_model(base_url: str = INFERENCE_BASE_URL, timeout: float = 10.0) -> dict:
    """Query /v1/models on the inference endpoint, return the first model dict.

    Returns a dict with at least 'id' and (when vLLM exposes it) 'max_model_len'.
    Raises if the endpoint is unreachable or returns no models.
    """
    url = base_url.rstrip("/") + "/models"
    with _urlreq.urlopen(url, timeout=timeout) as resp:
        body = _json.loads(resp.read().decode("utf-8"))
    data = body.get("data") or []
    if not data:
        raise ServedModelMismatch(f"No models reported at {url}")
    return data[0]


def verify_served_model(
    expected_id: str = MODEL_NAME,
    base_url: str = INFERENCE_BASE_URL,
    strict: bool = True,
) -> dict:
    """Confirm the served model matches expected_id.

    Returns the model dict on success. On mismatch:
      - strict=True (default): raises ServedModelMismatch
      - strict=False: returns the dict anyway (caller can warn + continue)
    """
    info = query_served_model(base_url=base_url)
    served_id = info.get("id")
    if served_id != expected_id:
        msg = (
            f"Served model {served_id!r} does not match expected {expected_id!r} "
            f"at {base_url}. Either update MODEL_NAME in scripts/raycluster/config.py, "
            f"or pass strict=False if a swap is intentional."
        )
        if strict:
            raise ServedModelMismatch(msg)
        import sys as _sys
        print(f"WARNING: {msg}", file=_sys.stderr)
    return info


def served_model_metadata(base_url: str = INFERENCE_BASE_URL) -> dict:
    """Return a dict to stamp into result.json so each run is self-describing.

    Captures: served_model_id, served_model_max_len, inference_base_url,
    and a stamped_at timestamp. Falls back to {"served_model_id": "unknown",
    "served_model_error": "<reason>"} if the endpoint can't be reached so
    the field is always present.
    """
    import datetime as _dt

    out = {
        "inference_base_url": base_url,
        "served_model_stamped_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    try:
        info = query_served_model(base_url=base_url)
        out["served_model_id"] = info.get("id", "unknown")
        if "max_model_len" in info:
            out["served_model_max_len"] = info["max_model_len"]
    except (_urlerr.URLError, ServedModelMismatch, OSError, ValueError) as exc:
        out["served_model_id"] = "unknown"
        out["served_model_error"] = str(exc)
    return out
