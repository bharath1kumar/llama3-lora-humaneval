#!/usr/bin/env python3
"""Speculative decoding — Llama 3.2 1B draft + 3B target, measure speedup."""
import json, os, time, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")
# Load HF token from a .env at the repo root if present.
_repo_root = Path(__file__).resolve().parent.parent
_env = _repo_root / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        if "=" in _line and not _line.startswith("#"):
            k, _, v = _line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())
os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
DRAFT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
TARGET_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
OUT = Path("results/experiments/speculative_decoding.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

MAX_NEW_TOKENS = 128
WARMUP_RUNS = 2
TIMED_RUNS = 5
GAMMA = 5

PROMPTS = [
    "def fibonacci(n):\n    \"\"\"Return nth Fibonacci number.\"\"\"\n",
    "def is_palindrome(s: str) -> bool:\n    \"\"\"Check if string is palindrome.\"\"\"\n",
    "def merge_sorted_lists(a, b):\n    \"\"\"Merge two sorted lists.\"\"\"\n",
    "def binary_search(arr, target):\n    \"\"\"Binary search returning index or -1.\"\"\"\n",
    "def flatten(nested):\n    \"\"\"Flatten a nested list.\"\"\"\n",
]

print("Loading tokenizer...", flush=True)
tok = AutoTokenizer.from_pretrained(TARGET_MODEL)
tok.pad_token = tok.eos_token

print("Loading target model (3B)...", flush=True)
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
target = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
)
target.eval()
peak_target_gb = torch.cuda.max_memory_allocated() / 1e9
print(f"  Target loaded: {peak_target_gb:.2f}GB peak", flush=True)

print("Loading draft model (1B)...", flush=True)
draft = None
peak_both_gb = peak_target_gb
try:
    draft = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    draft.eval()
    peak_both_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  Both loaded: {peak_both_gb:.2f}GB peak", flush=True)
except Exception as e:
    print(f"  Draft model unavailable ({e}). Will measure AR baseline only.", flush=True)

results = {
    "draft_model": DRAFT_MODEL,
    "target_model": TARGET_MODEL,
    "gamma": GAMMA,
    "max_new_tokens": MAX_NEW_TOKENS,
    "peak_target_only_gb": round(peak_target_gb, 2),
    "peak_both_models_gb": round(peak_both_gb, 2),
    "draft_available": draft is not None,
    "prompt_results": [],
}

ar_tps_all = []
sd_tps_all = []
speedups = []

for i, prompt in enumerate(PROMPTS):
    print(f"\n  Prompt {i+1}/{len(PROMPTS)}: {prompt[:40]}...", flush=True)
    enc = tok(prompt, return_tensors="pt").to("cuda")
    input_len = enc["input_ids"].shape[1]

    # Autoregressive baseline
    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = target.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, temperature=1.0,
                                 pad_token_id=tok.eos_token_id)
    ar_latencies = []
    ar_tokens_list = []
    for _ in range(TIMED_RUNS):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = target.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, temperature=1.0,
                                   pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        ar_latencies.append(time.time() - t0)
        ar_tokens_list.append(out.shape[1] - input_len)

    avg_ar_lat = sum(ar_latencies) / len(ar_latencies)
    ar_tps = (sum(ar_tokens_list) / len(ar_tokens_list)) / avg_ar_lat
    ar_tps_all.append(ar_tps)
    print(f"    AR: {avg_ar_lat:.3f}s | {ar_tps:.1f} tok/s", flush=True)

    # Speculative decoding
    avg_sd_lat = sd_tps = speedup = est_accept = None
    sd_status = "skipped: draft model unavailable"

    if draft is not None:
        try:
            for _ in range(WARMUP_RUNS):
                with torch.no_grad():
                    _ = target.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                                         do_sample=False, temperature=1.0,
                                         assistant_model=draft,
                                         pad_token_id=tok.eos_token_id)
            sd_latencies = []
            sd_tokens_list = []
            for _ in range(TIMED_RUNS):
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    out = target.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                                           do_sample=False, temperature=1.0,
                                           assistant_model=draft,
                                           pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize()
                sd_latencies.append(time.time() - t0)
                sd_tokens_list.append(out.shape[1] - input_len)

            avg_sd_lat = sum(sd_latencies) / len(sd_latencies)
            sd_tps = (sum(sd_tokens_list) / len(sd_tokens_list)) / avg_sd_lat
            speedup = avg_ar_lat / avg_sd_lat
            est_accept = max(0.0, (speedup * (1 + GAMMA) - 1) / GAMMA)
            sd_tps_all.append(sd_tps)
            speedups.append(speedup)
            print(f"    SD: {avg_sd_lat:.3f}s | {sd_tps:.1f} tok/s | speedup={speedup:.2f}x | est_accept≈{est_accept:.2f}", flush=True)
            sd_status = "ok"
        except Exception as e:
            print(f"    SD FAILED: {e}", flush=True)
            sd_status = f"failed: {str(e)[:100]}"

    results["prompt_results"].append({
        "prompt": prompt[:60],
        "ar_latency_s": round(avg_ar_lat, 3),
        "ar_tps": round(ar_tps, 1),
        "sd_latency_s": round(avg_sd_lat, 3) if avg_sd_lat else None,
        "sd_tps": round(sd_tps, 1) if sd_tps else None,
        "speedup": round(speedup, 3) if speedup else None,
        "est_accept_rate": round(est_accept, 3) if est_accept is not None else None,
        "sd_status": sd_status,
    })

results["avg_ar_tps"] = round(sum(ar_tps_all) / len(ar_tps_all), 1) if ar_tps_all else None
results["avg_sd_tps"] = round(sum(sd_tps_all) / len(sd_tps_all), 1) if sd_tps_all else None
results["avg_speedup"] = round(sum(speedups) / len(speedups), 3) if speedups else None
results["avg_accept_rate"] = None
if speedups:
    accepts = [r["est_accept_rate"] for r in results["prompt_results"] if r.get("est_accept_rate") is not None]
    results["avg_accept_rate"] = round(sum(accepts) / len(accepts), 3) if accepts else None
results["note"] = (
    "Standard speculative decoding using transformers assistant_model API. "
    "SSD (Kumar et al. 2026) would improve further by running draft in parallel "
    "with verification via Saguaro cache."
)

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps({k: v for k, v in results.items() if k != "prompt_results"}, indent=2))
