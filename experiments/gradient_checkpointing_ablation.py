#!/usr/bin/env python3
"""Gradient checkpointing ablation — memory vs speed tradeoff."""
import json, os, time, torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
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
OUT = Path("results/experiments/gradient_checkpointing_ablation.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

TRAIN_STEPS = 20
BATCH_SIZE = 2

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token

ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
ds = ds.select(range(64))

def preprocess(ex):
    text = ex.get("solution", ex.get("answer", ""))
    enc = tok(text, truncation=True, max_length=1024, padding="max_length")
    enc["labels"] = enc["input_ids"].copy()
    return enc

ds = ds.map(preprocess, remove_columns=ds.column_names)
ds.set_format("torch")

results = []

for gc_enabled in [False, True]:
    label = "on" if gc_enabled else "off"
    print(f"\n=== Gradient checkpointing={label} ===", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    lora_cfg = LoraConfig(r=96, lora_alpha=96, lora_dropout=0.05,
                          target_modules=["q_proj","k_proj","v_proj","o_proj"],
                          bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)

    if gc_enabled:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model.train()
    opt = AdamW(model.parameters(), lr=5e-5)

    # Prepare batch
    batch_ids = torch.stack([ds[i]["input_ids"] for i in range(BATCH_SIZE)]).cuda()
    batch_labels = torch.stack([ds[i]["labels"] for i in range(BATCH_SIZE)]).cuda()

    step_times = []
    for step in range(TRAIN_STEPS):
        torch.cuda.synchronize()
        t0 = time.time()
        out = model(input_ids=batch_ids, labels=batch_labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        step_times.append(time.time() - t0)
        if step % 5 == 0:
            print(f"  step {step}: {step_times[-1]:.3f}s loss={out.loss.item():.4f}", flush=True)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    entry = {
        "gradient_checkpointing": label,
        "step_time_s": round(sum(step_times[2:]) / max(len(step_times[2:]), 1), 3),
        "peak_memory_gb": round(peak_gb, 2),
    }
    results.append(entry)
    print(f"  Result: {entry}", flush=True)

    del model
    torch.cuda.empty_cache()

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps(results, indent=2))
