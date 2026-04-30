#!/usr/bin/env python3
"""Full fine-tuning baseline — proves why LoRA is necessary (OOM or memory)."""
import json, os, time, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.optim import AdamW

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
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
OUT = Path("results/experiments/full_finetune_baseline.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

result = {"method": "full_finetune", "trainable_pct": 100.0, "oom": False,
          "gpu": int(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))}

try:
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token

    print("Loading model in BF16 for full FT...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")

    # Make all parameters trainable
    for p in model.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    result["trainable_params"] = trainable
    result["total_params"] = total
    result["trainable_pct"] = 100.0

    # 100 samples
    texts = ["def add(a, b):\n    return a + b"] * 100
    enc = tok(texts[:10], return_tensors="pt", padding=True, truncation=True, max_length=128)
    enc = {k: v.cuda() for k, v in enc.items()}
    enc["labels"] = enc["input_ids"].clone()

    opt = AdamW(model.parameters(), lr=1e-5)
    torch.cuda.reset_peak_memory_stats()
    model.train()

    times = []
    for step in range(10):
        t0 = time.time()
        out = model(**enc)
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        times.append(time.time() - t0)
        print(f"  step {step+1}/10 loss={loss.item():.4f} t={times[-1]:.2f}s", flush=True)

    peak_bytes = torch.cuda.max_memory_allocated()
    result["peak_memory_gb"] = round(peak_bytes / 1e9, 2)
    result["time_per_step_s"] = round(sum(times) / len(times), 2)
    result["oom"] = False
    print(f"Peak memory: {result['peak_memory_gb']:.2f} GB", flush=True)

except torch.cuda.OutOfMemoryError as e:
    peak_bytes = torch.cuda.max_memory_allocated()
    result["peak_memory_gb"] = round(peak_bytes / 1e9, 2)
    result["oom"] = True
    result["oom_message"] = str(e)
    print(f"OOM at {result['peak_memory_gb']:.2f} GB: {e}", flush=True)

OUT.write_text(json.dumps(result, indent=2))
print("Saved:", OUT)
print(json.dumps(result, indent=2))
