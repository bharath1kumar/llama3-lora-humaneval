#!/usr/bin/env python3
"""DataLoader tuning sweep — I/O time as % of total step time."""
import json, os, time, torch
from pathlib import Path
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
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
OUT = Path("results/experiments/dataloader_sweep.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    {"num_workers": 0, "pin_memory": False, "prefetch_factor": None},
    {"num_workers": 2, "pin_memory": True, "prefetch_factor": None},
    {"num_workers": 4, "pin_memory": True, "prefetch_factor": None},
    {"num_workers": 4, "pin_memory": True, "prefetch_factor": 4},
    {"num_workers": 8, "pin_memory": True, "prefetch_factor": None},
    {"num_workers": 8, "pin_memory": True, "prefetch_factor": 8},
]
TRAIN_STEPS = 20

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token

raw = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
raw = raw.select(range(2000))

def preprocess(ex):
    text = ex.get("solution", ex.get("answer", ""))
    enc = tok(text, truncation=True, max_length=1024, padding="max_length")
    enc["labels"] = enc["input_ids"].copy()
    return enc

ds = raw.map(preprocess, remove_columns=raw.column_names)
ds.set_format("torch")

# Load model once
print("Loading model...", flush=True)
torch.cuda.empty_cache()
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
lora_cfg = LoraConfig(r=96, lora_alpha=96, lora_dropout=0.05,
                      target_modules=["q_proj","k_proj","v_proj","o_proj"],
                      bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, lora_cfg)
model.train()
opt = AdamW(model.parameters(), lr=5e-5)

results = []

for cfg in CONFIGS:
    nw = cfg["num_workers"]
    pm = cfg["pin_memory"]
    pf = cfg["prefetch_factor"]
    label = f"nw={nw} pm={pm} pf={pf}"
    print(f"\n=== {label} ===", flush=True)

    dl_kwargs = {"batch_size": 2, "num_workers": nw, "pin_memory": pm, "drop_last": True}
    if nw > 0 and pf:
        dl_kwargs["prefetch_factor"] = pf
    loader = DataLoader(ds, **dl_kwargs)

    step_times = []
    io_times = []

    it = iter(loader)
    for step in range(TRAIN_STEPS):
        # Measure data loading time
        t_io = time.time()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        torch.cuda.synchronize()
        io_t = time.time() - t_io

        # Measure compute time
        t_compute = time.time()
        input_ids = batch["input_ids"].cuda(non_blocking=pm)
        labels = batch["labels"].cuda(non_blocking=pm)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        compute_t = time.time() - t_compute

        total_t = io_t + compute_t
        step_times.append(total_t)
        io_times.append(io_t)
        if step % 5 == 0:
            print(f"  step {step}: total={total_t:.3f}s io={io_t:.3f}s ({io_t/total_t*100:.1f}%)", flush=True)

    avg_step = sum(step_times[2:]) / max(len(step_times[2:]), 1)
    avg_io = sum(io_times[2:]) / max(len(io_times[2:]), 1)
    entry = {
        "num_workers": nw, "pin_memory": pm, "prefetch_factor": pf,
        "avg_step_time_s": round(avg_step, 3),
        "io_pct": round(avg_io / avg_step * 100, 1) if avg_step > 0 else 0,
    }
    results.append(entry)
    print(f"  Result: {entry}", flush=True)

del model
torch.cuda.empty_cache()

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps(results, indent=2))
