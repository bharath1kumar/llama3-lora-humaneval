#!/usr/bin/env python3
"""LoRA/QLoRA fine-tune Llama 3.2 3B and score on HumanEval.

Run with `python train.py --config configs/<x>.yaml`. Any CLI flag overrides
the matching field in the YAML.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import concurrent.futures
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer


MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
TRAIN_DATASET = "ise-uiuc/Magicoder-OSS-Instruct-75K"
HUMANEVAL_DATASET = "openai/openai_humaneval"


@dataclass
class RunSummary:
    run_id: str
    status: str
    pass_at_1: float
    passed: int
    total: int
    train_seconds: float
    eval_seconds: float
    total_seconds: float
    peak_vram_mb: float
    num_steps: int
    tokens_seen: int
    run_dir: str
    error: str | None = None


class TimeLimitCallback(TrainerCallback):
    def __init__(self, max_train_seconds: float | None):
        self.max_train_seconds = max_train_seconds
        self.started_at: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.max_train_seconds is None or self.started_at is None:
            return control
        if time.time() - self.started_at >= self.max_train_seconds:
            control.should_training_stop = True
        return control


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# Tiny YAML reader — flat key:value only, no nested mappings or lists.
def load_yaml_config(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        body = line.split("#", 1)[0].rstrip()
        if not body or body.lstrip() != body or ":" not in body:
            continue
        key, _, value = body.partition(":")
        key, value = key.strip(), value.strip()
        if value == "" or value.lower() in ("null", "none"):
            out[key] = None
        elif value.lower() == "true":
            out[key] = True
        elif value.lower() == "false":
            out[key] = False
        elif (value[:1], value[-1:]) in (('"', '"'), ("'", "'")):
            out[key] = value[1:-1]
        else:
            try:
                out[key] = float(value) if "." in value or "e" in value.lower() else int(value)
            except ValueError:
                out[key] = value
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--cache-dir", default=os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface"))
    p.add_argument("--runs-dir", default="results/humaneval_runs")
    p.add_argument("--ledger", default="results/humaneval_runs/ledger.jsonl")
    p.add_argument("--results-tsv", default="results/humaneval_runs/results.tsv")

    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--method", choices=["lora", "qlora"], default="qlora")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--max-train-seconds", type=float, default=900.0)
    p.add_argument("--dataset-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--scheduler", default="cosine", choices=["linear", "cosine", "constant", "constant_with_warmup"])
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--optim", default="paged_adamw_8bit")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--eval-subset", type=int, default=16)
    p.add_argument("--eval-timeout", type=float, default=10.0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--prompt-style", choices=["body", "continuation", "instruct"], default="body")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")

    # YAML defaults are applied first, then anything on the CLI overrides them.
    cli = sys.argv[1:]
    if "--config" in cli:
        cfg_path = cli[cli.index("--config") + 1]
        for k, v in load_yaml_config(cfg_path).items():
            p.set_defaults(**{k: v})
    return p.parse_args()


def distributed_state() -> tuple[int, int, bool, bool]:
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = local_rank >= 0
    is_main = local_rank in (-1, 0)
    if is_distributed:
        torch.cuda.set_device(local_rank)
    return local_rank, world_size, is_distributed, is_main


def stable_config_hash(args: argparse.Namespace) -> str:
    ignored = {"run_id", "runs_dir", "ledger", "results_tsv", "quiet"}
    payload = {k: v for k, v in vars(args).items() if k not in ignored}
    raw = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(raw).hexdigest()[:10]


def make_run_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", args.run_id).strip("-")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{stable_config_hash(args)}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_info() -> dict[str, Any]:
    def run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ""

    return {
        "commit": run(["git", "rev-parse", "--short", "HEAD"]),
        "branch": run(["git", "branch", "--show-current"]),
        "dirty": bool(run(["git", "status", "--porcelain"])),
    }


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def append_tsv(path: Path, row: RunSummary, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("run_id\tpass_at_1\tmemory_gb\tstatus\tdescription\n", encoding="utf-8")
    memory_gb = row.peak_vram_mb / 1024
    line = f"{row.run_id}\t{row.pass_at_1:.6f}\t{memory_gb:.1f}\t{row.status}\t{description}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


def format_example(example: dict[str, Any]) -> dict[str, str]:
    problem = example.get("problem") or example.get("instruction") or ""
    solution = example.get("solution") or example.get("response") or ""
    return {"text": f"### Instruction:\n{problem}\n\n### Solution:\n{solution}\n"}


def load_training_dataset(args: argparse.Namespace, is_main: bool) -> Dataset:
    if is_main:
        print(f"Loading {TRAIN_DATASET}...")
    ds = load_dataset(TRAIN_DATASET, cache_dir=args.cache_dir, split="train")
    ds = ds.shuffle(seed=args.seed)
    if args.dataset_size and args.dataset_size > 0:
        ds = ds.select(range(min(args.dataset_size, len(ds))))
    ds = ds.map(format_example, remove_columns=[c for c in ds.column_names if c != "text"])
    if is_main:
        print(f"Training samples: {len(ds)}")
    return ds


def build_model_and_tokenizer(args: argparse.Namespace, local_rank: int, world_size: int, is_distributed: bool):
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.cache_dir, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    common_kwargs = {"cache_dir": args.cache_dir, "token": token}
    if args.method == "qlora":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        device_map = {"": local_rank} if is_distributed else "auto"
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_config,
            device_map=device_map,
            **common_kwargs,
        )
    elif is_distributed:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, **common_kwargs)
        model.to(f"cuda:{local_rank}")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16 if args.bf16 else torch.float16,
            device_map="auto",
            **common_kwargs,
        )

    model.config.pad_token_id = tokenizer.pad_token_id
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha or args.rank * 2,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


def make_sft_config(args: argparse.Namespace, run_dir: Path, local_rank: int, is_distributed: bool) -> SFTConfig:
    return SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps and args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=args.scheduler,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=args.bf16,
        max_grad_norm=1.0,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        dataset_text_field="text",
        max_length=args.max_length,
        packing=args.packing,
        optim=args.optim,
        gradient_checkpointing=args.gradient_checkpointing,
        ddp_find_unused_parameters=False if is_distributed else None,
        local_rank=local_rank if is_distributed else -1,
        seed=args.seed,
        data_seed=args.seed,
    )


def humaneval_prompt(problem: dict[str, Any], style: str) -> str:
    if style == "continuation":
        return problem["prompt"]
    if style == "instruct":
        return (
            "Write a correct Python solution for this HumanEval task. "
            "Return code only.\n\n"
            f"{problem['prompt']}"
        )
    return f"Complete the following Python function. Return ONLY the function body.\n\n{problem['prompt']}"


def extract_code(text: str, prompt: str, problem: dict[str, Any]) -> str:
    code = text[len(prompt):] if text.startswith(prompt) else text
    code = code.replace("\r\n", "\n")

    if "```" in code:
        blocks = re.findall(r"```(?:python)?\n?(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            code = blocks[0]
        else:
            code = code.replace("```python", "").replace("```", "")

    entry = problem["entry_point"]
    def_match = re.search(rf"def\s+{re.escape(entry)}\s*\([^)]*\)\s*:\s*\n(?P<body>.*)", code, re.DOTALL)
    if def_match:
        code = def_match.group("body")

    stop_patterns = [
        "\n###",
        "\n```",
        "\nif __name__",
        "\nprint(",
        "\n# Example",
        "\n# Test",
    ]
    for stop in stop_patterns:
        idx = code.find(stop)
        if idx != -1:
            code = code[:idx]

    lines = code.split("\n")
    cleaned: list[str] = []
    seen_code = False
    for line in lines:
        if not seen_code and not line.strip():
            continue
        seen_code = seen_code or bool(line.strip())
        if seen_code and line and not line[0].isspace() and cleaned:
            break
        cleaned.append(line.rstrip())
    return "\n".join(cleaned).rstrip() + "\n"


def check_correctness(problem: dict[str, Any], completion: str, timeout: float) -> tuple[bool, str | None]:
    program = (
        problem["prompt"] + completion + "\n"
        + problem["test"] + f"\ncheck({problem['entry_point']})\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(program)
        tmpfile = f.name
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES",)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        result = subprocess.run(
            [sys.executable, tmpfile],
            capture_output=True, text=True, timeout=timeout, env=env,
        )
        if result.returncode == 0:
            return True, None
        stderr = (result.stderr or "").strip()[:400]
        return False, stderr or "nonzero_exit"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)
    finally:
        Path(tmpfile).unlink(missing_ok=True)


def evaluate_humaneval(args: argparse.Namespace, model, tokenizer, run_dir: Path) -> dict[str, Any]:
    dataset = load_dataset(HUMANEVAL_DATASET, split="test", cache_dir=args.cache_dir)
    total_eval = min(args.eval_subset, len(dataset)) if args.eval_subset else len(dataset)
    indices = list(range(len(dataset)))[:total_eval]
    completions_path = run_dir / "humaneval_completions.jsonl"

    # Phase 1: generate all completions on GPU (sequential — GPU is single device)
    device = torch.device("cuda", torch.cuda.current_device())
    model.eval()
    problems, prompts, completions = [], [], []
    for idx in indices:
        problem = dataset[idx]
        prompt = humaneval_prompt(problem, args.prompt_style)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        completion = extract_code(decoded, prompt, problem)
        problems.append(problem)
        prompts.append(prompt)
        completions.append(completion)

    # Phase 2: evaluate all completions in parallel (CPU subprocesses)
    eval_workers = min(total_eval, 16)   # cap at 16 parallel subprocesses
    def _eval_one(args_tuple):
        problem, completion = args_tuple
        return check_correctness(problem, completion, timeout=args.eval_timeout)

    with concurrent.futures.ThreadPoolExecutor(max_workers=eval_workers) as pool:
        results = list(pool.map(_eval_one, zip(problems, completions)))

    rows = []
    passed = 0
    for pos, (problem, prompt, completion, (ok, error)) in enumerate(
        zip(problems, prompts, completions, results), start=1
    ):
        passed += int(ok)
        row = {
            "task_id": problem["task_id"],
            "passed": ok,
            "error": error,
            "prompt": prompt,
            "completion": completion,
        }
        rows.append(row)
        append_jsonl(completions_path, row)
        print(f"  [{pos:3d}/{total_eval:3d}] {problem['task_id']}: {'PASS' if ok else 'FAIL'}")

    return {
        "pass_at_1": passed / total_eval if total_eval else 0.0,
        "passed": passed,
        "total": total_eval,
        "completions_path": str(completions_path),
    }


def print_stable_summary(summary: RunSummary) -> None:
    print("---")
    print(f"status:            {summary.status}")
    print(f"pass_at_1:         {summary.pass_at_1:.6f}")
    print(f"passed:            {summary.passed}")
    print(f"total:             {summary.total}")
    print(f"training_seconds:  {summary.train_seconds:.1f}")
    print(f"eval_seconds:      {summary.eval_seconds:.1f}")
    print(f"total_seconds:     {summary.total_seconds:.1f}")
    print(f"peak_vram_mb:      {summary.peak_vram_mb:.1f}")
    print(f"num_steps:         {summary.num_steps}")
    print(f"tokens_seen:       {summary.tokens_seen}")
    print(f"run_dir:           {summary.run_dir}")
    if summary.error:
        print(f"error:             {summary.error}")


def main() -> int:
    load_env()
    args = parse_args()
    set_seed(args.seed)
    local_rank, world_size, is_distributed, is_main = distributed_state()

    run_id = make_run_id(args)
    run_dir = Path(args.runs_dir) / run_id
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")

    started_at = time.time()
    torch.cuda.reset_peak_memory_stats()
    status = "ok"
    error = None
    train_seconds = 0.0
    eval_seconds = 0.0
    steps = 0
    eval_result = {"pass_at_1": 0.0, "passed": 0, "total": 0}

    try:
        if is_main:
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
            print("=" * 80)
            print(f"Run:       {run_id}")
            print(f"Model:     {args.model_id}")
            print(f"Method:    {args.method} rank={args.rank} alpha={args.lora_alpha or args.rank * 2}")
            print(f"GPUs:      {world_size} ({gpu_name})")
            print(f"Run dir:   {run_dir}")
            print("=" * 80)

        model, tokenizer = build_model_and_tokenizer(args, local_rank, world_size, is_distributed)
        if is_main:
            model.print_trainable_parameters()
        train_dataset = None if args.skip_train else load_training_dataset(args, is_main)

        if not args.skip_train:
            sft_config = make_sft_config(args, run_dir, local_rank, is_distributed)
            trainer = SFTTrainer(
                model=model,
                args=sft_config,
                train_dataset=train_dataset,
                processing_class=tokenizer,
                callbacks=[TimeLimitCallback(args.max_train_seconds)],
            )
            resume_path = str(run_dir / "checkpoints") if args.resume and (run_dir / "checkpoints").exists() else None
            t0 = time.time()
            train_output = trainer.train(resume_from_checkpoint=resume_path)
            train_seconds = time.time() - t0
            steps = int(trainer.state.global_step)
            model = trainer.model
            if is_main and args.save_model:
                final_dir = run_dir / "final"
                trainer.save_model(str(final_dir))
                tokenizer.save_pretrained(str(final_dir))
            del trainer

        if is_distributed:
            torch.distributed.barrier()
            if not is_main:
                torch.distributed.destroy_process_group()
                return 0
            torch.distributed.destroy_process_group()

        if is_main and not args.skip_eval:
            if args.save_model and (run_dir / "final").exists():
                del model
                torch.cuda.empty_cache()
                if args.method == "qlora":
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                    base_model = AutoModelForCausalLM.from_pretrained(
                        args.model_id,
                        cache_dir=args.cache_dir,
                        token=os.environ.get("HF_TOKEN"),
                        quantization_config=bnb_config,
                        device_map="auto",
                    )
                else:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        args.model_id,
                        cache_dir=args.cache_dir,
                        token=os.environ.get("HF_TOKEN"),
                        dtype=torch.bfloat16 if args.bf16 else torch.float16,
                        device_map="auto",
                    )
                model = PeftModel.from_pretrained(base_model, str(run_dir / "final"))
            t0 = time.time()
            eval_result = evaluate_humaneval(args, model, tokenizer, run_dir)
            eval_seconds = time.time() - t0
    except BaseException as exc:
        status = "crash"
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        if is_main:
            (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    if is_main:
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0.0
        tokens_seen = steps * args.batch_size * args.grad_accum * args.max_length * world_size
        summary = RunSummary(
            run_id=run_id,
            status=status,
            pass_at_1=round(float(eval_result["pass_at_1"]), 6),
            passed=int(eval_result["passed"]),
            total=int(eval_result["total"]),
            train_seconds=round(train_seconds, 1),
            eval_seconds=round(eval_seconds, 1),
            total_seconds=round(time.time() - started_at, 1),
            peak_vram_mb=round(peak_vram_mb, 1),
            num_steps=steps,
            tokens_seen=tokens_seen,
            run_dir=str(run_dir),
            error=error,
        )
        row = {
            "summary": asdict(summary),
            "config": vars(args),
            "git": git_info(),
            "host": socket.gethostname(),
            "world_size": world_size,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "summary.json").write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
        append_jsonl(Path(args.ledger), row)
        desc = f"{args.method} r{args.rank} lr{args.lr:g} bs{args.batch_size} ga{args.grad_accum} len{args.max_length} {args.scheduler} {args.prompt_style}"
        append_tsv(Path(args.results_tsv), summary, desc)
        print_stable_summary(summary)
    return 1 if status == "crash" else 0


if __name__ == "__main__":
    raise SystemExit(main())
