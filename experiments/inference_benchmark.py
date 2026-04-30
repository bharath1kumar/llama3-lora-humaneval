#!/usr/bin/env python3
"""Inference benchmarking — merge LoRA checkpoints, benchmark batch sizes 1/4/8."""
import json, os, time, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
# Load HF token from a .env at the repo root if present.
_repo_root = Path(__file__).resolve().parent.parent
_env = _repo_root / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        if "=" in _line and not _line.startswith("#"):
            k, _, v = _line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())
os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
MERGED_DIR = Path("results/experiments/merged_models")
MERGED_DIR.mkdir(parents=True, exist_ok=True)
OUT = Path("results/experiments/inference_benchmark.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

BATCH_SIZES = [1, 4, 8]
GEN_TOKENS = 128
WARMUP_RUNS = 2
TIMED_RUNS = 5

# Best two LoRA checkpoints from the sweep
CHECKPOINTS = [
    {
        "name": "base_model",
        "adapter_path": None,
        "description": "Llama 3.2 3B Instruct (no fine-tuning)",
    },
    {
        "name": "lora_r96_best",
        "adapter_path": "results/humaneval_runs/final-20260428T125025Z-g3-0017/checkpoints/checkpoint-500",
        "description": "LoRA r96 best (pass@1=0.4939)",
    },
    {
        "name": "lora_r64_best",
        "adapter_path": "results/humaneval_runs/targeted-20260428T171654Z-g1-0004/checkpoints/checkpoint-500",
        "description": "LoRA r64 runner-up (pass@1=0.4878)",
    },
]

PROMPTS = [
    "def fibonacci(n):\n    \"\"\"Return nth Fibonacci number.\"\"\"\n",
    "def is_palindrome(s: str) -> bool:\n    \"\"\"Check if string is palindrome.\"\"\"\n",
    "def merge_sorted_lists(a, b):\n    \"\"\"Merge two sorted lists.\"\"\"\n",
    "def binary_search(arr, target):\n    \"\"\"Binary search returning index or -1.\"\"\"\n",
    "def flatten(nested):\n    \"\"\"Flatten a nested list.\"\"\"\n",
    "def count_words(text: str) -> dict:\n    \"\"\"Count word frequencies.\"\"\"\n",
    "def reverse_words(sentence: str) -> str:\n    \"\"\"Reverse words in sentence.\"\"\"\n",
    "def gcd(a: int, b: int) -> int:\n    \"\"\"Greatest common divisor.\"\"\"\n",
]

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token
tok.padding_side = "left"

results = []

for ckpt_spec in CHECKPOINTS:
    name = ckpt_spec["name"]
    adapter_path = ckpt_spec["adapter_path"]
    print(f"\n=== {name} ===", flush=True)

    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Load or merge model
        merged_path = MERGED_DIR / name
        if adapter_path and merged_path.exists() and (merged_path / "config.json").exists():
            print(f"  Loading pre-merged model from {merged_path}", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(merged_path), torch_dtype=torch.bfloat16, device_map="cuda"
            )
        elif adapter_path:
            print(f"  Merging LoRA adapter...", flush=True)
            base = AutoModelForCausalLM.from_pretrained(
                MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
            )
            peft_model = PeftModel.from_pretrained(base, adapter_path)
            model = peft_model.merge_and_unload()
            print(f"  Saving merged model to {merged_path}", flush=True)
            model.save_pretrained(str(merged_path))
            tok.save_pretrained(str(merged_path))
        else:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
            )

        model.eval()
        peak_load_gb = torch.cuda.max_memory_allocated() / 1e9

        ckpt_results = {"model": name, "description": ckpt_spec["description"],
                        "peak_load_gb": round(peak_load_gb, 2), "batch_results": []}

        for bs in BATCH_SIZES:
            print(f"  Batch size {bs}...", flush=True)
            # Prepare batch of prompts
            prompt_batch = (PROMPTS * ((bs // len(PROMPTS)) + 1))[:bs]
            enc = tok(prompt_batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=128).to("cuda")
            prompt_tokens = enc["input_ids"].shape[1]

            # Warmup
            for _ in range(WARMUP_RUNS):
                with torch.no_grad():
                    _ = model.generate(**enc, max_new_tokens=GEN_TOKENS,
                                       do_sample=False, temperature=1.0,
                                       pad_token_id=tok.eos_token_id)

            # Timed runs
            latencies = []
            torch.cuda.synchronize()
            for _ in range(TIMED_RUNS):
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=GEN_TOKENS,
                                         do_sample=False, temperature=1.0,
                                         pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize()
                latencies.append(time.time() - t0)

            avg_lat = sum(latencies) / len(latencies)
            total_new_tokens = bs * GEN_TOKENS
            tps = total_new_tokens / avg_lat

            batch_entry = {
                "batch_size": bs,
                "avg_latency_s": round(avg_lat, 3),
                "tokens_per_sec": round(tps, 1),
                "total_tokens": total_new_tokens,
                "prompt_tokens": prompt_tokens,
            }
            ckpt_results["batch_results"].append(batch_entry)
            print(f"    bs={bs}: {avg_lat:.3f}s | {tps:.1f} tok/s", flush=True)

        ckpt_results["status"] = "ok"
        results.append(ckpt_results)

    except Exception as e:
        results.append({"model": name, "status": "failed", "error": str(e)[:300]})
        print(f"  FAILED: {e}", flush=True)

    if 'model' in dir():
        del model
    torch.cuda.empty_cache()

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps(results, indent=2))
