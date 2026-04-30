#!/usr/bin/env python3
"""FlashAttention ablation — eager vs SDPA vs FlashAttention-2."""
import json, os, time, torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
GPU = int(os.environ.get("CUDA_VISIBLE_DEVICES", "2"))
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
OUT = Path("results/experiments/attention_ablation.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

IMPLEMENTATIONS = ["eager", "sdpa", "flash_attention_2"]
TRAIN_STEPS = 50  # enough for steady-state measurement
DATASET_SIZE = 512

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token

ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
ds = ds.select(range(DATASET_SIZE))

def preprocess(ex):
    text = ex["solution"] if ex.get("solution") else ex.get("answer", "")
    enc = tok(text, truncation=True, max_length=1024, padding="max_length")
    enc["labels"] = enc["input_ids"].copy()
    return enc

ds = ds.map(preprocess, remove_columns=ds.column_names)
ds.set_format("torch")

results = []

for attn_impl in IMPLEMENTATIONS:
    print(f"\n=== Testing {attn_impl} ===", flush=True)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl, device_map="cuda"
        )

        lora_cfg = LoraConfig(r=96, lora_alpha=96, lora_dropout=0.05,
                              target_modules=["q_proj","k_proj","v_proj","o_proj"],
                              bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_cfg)
        model.train()

        args = TrainingArguments(
            output_dir=f"/tmp/task3_{attn_impl}",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            max_steps=TRAIN_STEPS,
            bf16=True, logging_steps=10,
            report_to="none", dataloader_num_workers=0,
        )

        t0 = time.time()
        trainer = Trainer(model=model, args=args, train_dataset=ds)
        train_result = trainer.train()
        elapsed = time.time() - t0

        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        step_time = elapsed / TRAIN_STEPS

        entry = {
            "attention": attn_impl,
            "step_time_s": round(step_time, 3),
            "peak_memory_gb": round(peak_gb, 2),
            "train_time_minutes": round(elapsed / 60, 2),
            "status": "ok"
        }
        print(f"  {attn_impl}: {step_time:.3f}s/step, {peak_gb:.2f}GB peak", flush=True)
    except Exception as e:
        entry = {"attention": attn_impl, "status": "failed", "error": str(e)[:200]}
        print(f"  {attn_impl} FAILED: {e}", flush=True)

    results.append(entry)
    del model
    torch.cuda.empty_cache()

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps(results, indent=2))
