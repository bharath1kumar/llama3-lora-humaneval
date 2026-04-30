# llama3-lora-humaneval

LoRA / QLoRA fine-tunes of [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
on [Magicoder OSS-Instruct](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K),
scored on [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval).

One training script (`train.py`) plus a directory of YAML configs. Each YAML
under `configs/` is one of the sweep points we ran. To try a new variant,
copy one and change the knob you care about.

## Layout

```
configs/                YAML templates — one per representative experiment
train.py                Training + HumanEval evaluation entry point
experiments/            Standalone systems / perf experiments (FA, compile, GC, …)
results/humaneval_runs/ Per-run config.json + summary.json from prior trials
results/experiments/    Outputs of the systems experiments (jsons + plots)
logs/experiments/       Captured stdout from systems experiments
```

## Setup

```bash
uv sync
echo 'HF_TOKEN=hf_xxx' > .env       # required for gated Llama 3.2 weights
```

## Training

Pick a config and run:

```bash
# 1-minute smoke test
uv run python train.py --config configs/smoke.yaml

# Single-GPU LoRA r=96 — best config we found
CUDA_VISIBLE_DEVICES=0 uv run python train.py --config configs/lora_r96.yaml

# Multi-GPU
torchrun --nproc_per_node=8 train.py --config configs/lora_r96.yaml
```

Any field in the YAML can be overridden on the CLI:

```bash
uv run python train.py --config configs/lora_r96.yaml --lr 1e-4 --rank 128
```

## Configs

31 templates in `configs/`. Ablation templates inherit from the best run
(`lora_r96.yaml`) and change only the factor named in the filename.

**Utility**

| File                | Steps | HumanEval | Notes                              |
|---------------------|------:|----------:|------------------------------------|
| `smoke.yaml`        | 1     | 1         | end-to-end pipeline check          |
| `fast_eval.yaml`    | 150   | 16        | proxy template — use for sweeps    |
| `full_eval.yaml`    | 500   | 164       | full HumanEval re-score template   |

**Method × rank baselines** (full 164-problem eval)

| File                | Method | Rank | LR    | Notes                              |
|---------------------|--------|-----:|------:|------------------------------------|
| `lora_r64.yaml`     | lora   | 64   | 5e-5  | runner-up — pass@1 = 0.4878        |
| `lora_r96.yaml`     | lora   | 96   | 5e-5  | **best — pass@1 = 0.4939**         |
| `lora_r128.yaml`    | lora   | 128  | 1e-4  | high-rank with longer context      |
| `lora_r192.yaml`    | lora   | 192  | 5e-5  | rank-saturated; no gain over r=96  |
| `qlora_r16.yaml`    | qlora  | 16   | 1e-4  | tiny 4-bit adapter (low VRAM)      |
| `qlora_r64.yaml`    | qlora  | 64   | 5e-5  | best 4-bit — pass@1 = 0.4512       |
| `qlora_r128.yaml`   | qlora  | 128  | 1e-4  | high-rank 4-bit                    |

**Ablations** — fast-eval-style (150 steps, 16 problems). Vary one factor:

| Factor          | Files                                                                 |
|-----------------|----------------------------------------------------------------------|
| Learning rate   | `lr_3e-5.yaml`, `lr_1e-4.yaml`, `lr_2e-4.yaml`, `lr_3e-4.yaml`, `lr_5e-4.yaml` |
| LR scheduler    | `scheduler_linear.yaml`, `scheduler_constant_warmup.yaml`            |
| Prompt format   | `prompt_instruct.yaml`, `prompt_body.yaml`                           |
| Target modules  | `targets_attn_plus_mlp.yaml`, `targets_qvo.yaml`                     |
| Sequence length | `length_768.yaml`, `length_1280.yaml`, `length_1536.yaml`            |
| LoRA dropout    | `dropout_0.05.yaml`, `dropout_0.10.yaml`                             |
| Warmup ratio    | `warmup_0.03.yaml`, `warmup_0.10.yaml`                               |
| Weight decay    | `weight_decay_0.01.yaml`                                             |
| Batch shape     | `batch_4_ga_4.yaml`, `batch_8_ga_2.yaml`                             |

## Results so far

* 349 runs logged in `results/humaneval_runs/` (`config.json` + `summary.json` per run).
* `results/humaneval_runs/results.tsv` is the consolidated leaderboard.
* `results/humaneval_runs/ledger.jsonl` is the append-only event log.
* Best confirmed pass@1: **0.4939** with LoRA r=96, α=96, lr=5e-5 (config: `configs/lora_r96.yaml`).

## Systems experiments

`experiments/` contains standalone scripts that explore systems-level knobs on
the same model and dataset. Each writes its results under `results/experiments/`:

* `attention_ablation.py` — eager vs SDPA vs FlashAttention-2 step time
* `torch_compile_ablation.py` — `torch.compile` modes vs steady-state speed
* `gradient_checkpointing_ablation.py` — memory ↔ throughput trade-off
* `dataloader_sweep.py` — `num_workers` / `pin_memory` / `prefetch_factor` sweep
* `inference_benchmark.py` — merged model throughput at batch sizes 1 / 4 / 8
* `speculative_decoding.py` — Llama 3.2 1B draft + 3B target
* `training_profile.py` — torch.profiler trace + top-kernel breakdown
* `full_finetune_baseline.py` — full FT memory baseline (typically OOMs)
* `ddp_scaling_analysis.py` — single → multi-GPU scaling estimate
* `generate_plots.py` — produces all PNGs in `results/experiments/plots/`

Run any of them as a plain Python script, e.g.:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python experiments/attention_ablation.py
```
