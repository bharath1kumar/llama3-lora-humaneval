#!/usr/bin/env python3
"""torch.compile ablation — compilation overhead vs steady-state speedup."""
import json, os, time, torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
GPU = int(os.environ.get("CUDA_VISIBLE_DEVICES", "3"))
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
OUT = Path("results/experiments/torch_compile_ablation.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

COMPILE_MODES = [None, "default", "reduce-overhead"]
TRAIN_STEPS = 30
DATASET_SIZE = 256

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token

ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
ds = ds.select(range(DATASET_SIZE))

def preprocess(ex):
    text = ex.get("solution", ex.get("answer", ""))
    enc = tok(text, truncation=True, max_length=1024, padding="max_length")
    enc["labels"] = enc["input_ids"].copy()
    return enc

ds = ds.map(preprocess, remove_columns=ds.column_names)
ds.set_format("torch")

results = []

for compile_mode in COMPILE_MODES:
    mode_name = compile_mode if compile_mode else "none"
    print(f"\n=== Testing compile_mode={mode_name} ===", flush=True)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        lora_cfg = LoraConfig(r=96, lora_alpha=96, lora_dropout=0.05,
                              target_modules=["q_proj","k_proj","v_proj","o_proj"],
                              bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_cfg)

        if compile_mode:
            print(f"  Compiling with mode={compile_mode}...", flush=True)
            model = torch.compile(model, mode=compile_mode)

        # Manual training loop to capture per-step timing
        from torch.optim import AdamW
        opt = AdamW(model.parameters(), lr=5e-5)
        model.train()

        enc = {k: v.cuda() for k, v in ds[:2].items() if k != "labels"}
        labels = ds[:2]["labels"].cuda()

        step_times = []
        for step in range(TRAIN_STEPS):
            torch.cuda.synchronize()
            t0 = time.time()
            out = model(**enc, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            torch.cuda.synchronize()
            step_times.append(time.time() - t0)
            if step % 5 == 0:
                print(f"    step {step}: {step_times[-1]:.3f}s", flush=True)

        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        entry = {
            "compile_mode": mode_name,
            "first_step_time_s": round(step_times[0], 3),
            "steady_state_step_time_s": round(sum(step_times[5:]) / max(len(step_times[5:]), 1), 3),
            "peak_memory_gb": round(peak_gb, 2),
            "status": "ok"
        }
        print(f"  first={step_times[0]:.3f}s steady={entry['steady_state_step_time_s']:.3f}s peak={peak_gb:.2f}GB", flush=True)

    except Exception as e:
        entry = {"compile_mode": mode_name, "status": "failed", "error": str(e)[:300]}
        print(f"  FAILED: {e}", flush=True)

    results.append(entry)
    del model
    torch.cuda.empty_cache()

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps(results, indent=2))
