#!/usr/bin/env python3
"""Training profiling + kernel timing for the best LoRA r96 config."""
import json, os, time, torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from torch.profiler import profile, record_function, ProfilerActivity, schedule

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")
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
PROFILE_DIR = Path("results/experiments/training_profiles/lora_r96")
PROFILE_DIR.mkdir(parents=True, exist_ok=True)
OUT = Path("results/experiments/training_profile.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

WARMUP_STEPS = 3
PROFILE_STEPS = 30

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

results = {}

for config_name, use_lora in [("lora_r96", True), ("full_finetune", False)]:
    print(f"\n=== Profiling {config_name} ===", flush=True)
    out_dir = Path(f"results/experiments/training_profiles/{config_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")

        if use_lora:
            lora_cfg = LoraConfig(r=96, lora_alpha=96, lora_dropout=0.05,
                                  target_modules=["q_proj","k_proj","v_proj","o_proj"],
                                  bias="none", task_type="CAUSAL_LM")
            model = get_peft_model(model, lora_cfg)
        else:
            for p in model.parameters():
                p.requires_grad = True

        model.train()
        opt = AdamW(model.parameters(), lr=5e-5)

        batch_ids = torch.stack([ds[i]["input_ids"] for i in range(2)]).cuda()
        batch_labels = torch.stack([ds[i]["labels"] for i in range(2)]).cuda()

        # Warmup
        for _ in range(WARMUP_STEPS):
            out = model(input_ids=batch_ids, labels=batch_labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad()

        torch.cuda.reset_peak_memory_stats()

        # Profile
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True, profile_memory=True, with_stack=False,
            schedule=schedule(wait=1, warmup=2, active=PROFILE_STEPS, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out_dir)),
        ) as prof:
            for step in range(WARMUP_STEPS + PROFILE_STEPS):
                with record_function("train_step"):
                    out_m = model(input_ids=batch_ids, labels=batch_labels)
                    out_m.loss.backward()
                    opt.step()
                    opt.zero_grad()
                prof.step()
                if step % 5 == 0:
                    print(f"  profiling step {step}", flush=True)

        # Export chrome trace (tensorboard handler may have already saved it)
        trace_path = out_dir / "chrome_trace.json"
        try:
            prof.export_chrome_trace(str(trace_path))
        except Exception:
            # tensorboard_trace_handler already exported the trace; use that path
            existing = sorted(out_dir.glob("*.pt.trace.json"))
            if existing:
                trace_path = existing[-1]

        # Top kernels by CUDA time
        key_avgs = prof.key_averages()
        # PyTorch 2.9+: cuda_time_total → device_time_total
        def dev_time(ev):
            return getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)

        top_kernels = sorted(key_avgs, key=dev_time, reverse=True)[:20]
        total_cuda = sum(dev_time(k) for k in key_avgs)

        kernel_table = []
        for k in top_kernels:
            dt = dev_time(k)
            kernel_table.append({
                "name": k.key[:80],
                "cuda_time_ms": round(dt / 1000, 2),
                "cuda_pct": round(dt / total_cuda * 100, 1) if total_cuda > 0 else 0,
                "cpu_time_ms": round(k.cpu_time_total / 1000, 2),
            })

        # Save kernel table
        kernel_path = out_dir / "kernel_table.txt"
        kernel_path.write_text(
            f"Top 20 kernels by CUDA time — {config_name}\n" +
            "\n".join(f"  {k['cuda_pct']:5.1f}%  {k['cuda_time_ms']:8.2f}ms  {k['name']}" for k in kernel_table)
        )

        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        results[config_name] = {
            "peak_memory_gb": round(peak_gb, 2),
            "top_5_kernels": kernel_table[:5],
            "chrome_trace": str(trace_path),
            "kernel_table": str(kernel_path),
            "status": "ok"
        }
        print(f"  Peak: {peak_gb:.2f}GB | Top kernel: {kernel_table[0]['name']} ({kernel_table[0]['cuda_pct']:.1f}%)", flush=True)

    except torch.cuda.OutOfMemoryError as e:
        results[config_name] = {"status": "oom", "error": str(e)[:200]}
        print(f"  OOM: {e}", flush=True)
    except Exception as e:
        results[config_name] = {"status": "failed", "error": str(e)[:200]}
        print(f"  Error: {e}", flush=True)

    if 'model' in dir():
        del model
    torch.cuda.empty_cache()

OUT.write_text(json.dumps(results, indent=2))
print("\nSaved:", OUT)
print(json.dumps(results, indent=2))
