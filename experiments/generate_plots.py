#!/usr/bin/env python3
"""Render all the plots used in the writeup, off the saved JSON results."""
import json, math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = Path("results/experiments")
RUNS_DIR = Path("results/humaneval_runs")
PLOTS_DIR = Path("results/experiments/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

def load_json(path):
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except:
            return None
    return None

def load_summary(run_dir):
    p = Path(run_dir) / "summary.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except:
            return None
    return None

# Collect all confirm-level run data
print("Collecting run data...", flush=True)

run_data = []
for run in RUNS_DIR.iterdir():
    s = load_summary(run)
    if s is None:
        continue
    cfg = s.get("config", {})
    summary = s.get("summary", {})
    pa1 = summary.get("pass_at_1")
    if pa1 is None or summary.get("status") != "ok":
        continue

    train_s = summary.get("train_seconds", 0)
    peak_vram = summary.get("peak_vram_mb", 0)

    run_data.append({
        "run_id": run.name,
        "pass_at_1": pa1,
        "method": cfg.get("method", ""),
        "rank": cfg.get("rank", 0),
        "lr": cfg.get("lr", 0),
        "max_steps": cfg.get("max_steps", 0),
        "dataset_size": cfg.get("dataset_size", 0),
        "lora_dropout": cfg.get("lora_dropout", 0),
        "warmup_ratio": cfg.get("warmup_ratio", 0),
        "max_length": cfg.get("max_length", 0),
        "train_seconds": train_s,
        "peak_vram_mb": peak_vram,
    })

print(f"  Loaded {len(run_data)} runs", flush=True)

# Plot 1: Pareto curve — pass@1 vs training time
print("Plot 1: Pareto curve...", flush=True)

confirm_runs = [r for r in run_data if r["max_steps"] >= 450]
print(f"  Confirm runs: {len(confirm_runs)}")

if confirm_runs:
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"lora": "#2196F3", "qlora": "#FF5722", "full": "#4CAF50"}
    markers = {64: "o", 96: "s", 128: "^", 4: "D", 8: "v", 16: "P", 32: "h"}

    for r in confirm_runs:
        method = r["method"]
        rank = r["rank"]
        c = colors.get(method, "#9C27B0")
        m = markers.get(rank, "o")
        t = r["train_seconds"] / 60
        ax.scatter(t, r["pass_at_1"], c=c, marker=m, s=60, alpha=0.6, zorder=3)

    # Highlight the best run
    best_run = max(confirm_runs, key=lambda x: x["pass_at_1"])
    t_best = best_run["train_seconds"] / 60
    ax.scatter(t_best, best_run["pass_at_1"], c="gold", marker="*", s=300,
               zorder=5, edgecolors="black", linewidths=0.8, label=f"Best r{best_run['rank']} ({best_run['pass_at_1']:.3f})")

    # Legend for methods
    patches = [mpatches.Patch(color=v, label=k) for k, v in colors.items() if k in {r["method"] for r in confirm_runs}]
    ax.legend(handles=patches + [plt.Line2D([0],[0], marker="*", color="gold", linestyle="None",
              markersize=12, label=f"Best ({best_run['pass_at_1']:.3f})")],
              fontsize=9, loc="lower right")

    ax.set_xlabel("Training Time (minutes)")
    ax.set_ylabel("HumanEval pass@1")
    ax.set_title("Pareto: pass@1 vs Training Time (Confirm Runs)")
    ax.grid(True, alpha=0.3)
    ax.axhline(best_run["pass_at_1"], color="gold", linestyle="--", alpha=0.4)

    out_path = PLOTS_DIR / "pareto_quality_vs_time.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)
else:
    print("  No confirm runs found, skipping", flush=True)

# Plot 2: Rank analysis — memory vs rank and pass@1 vs rank
print("Plot 2: Rank analysis...", flush=True)

lora_confirms = [r for r in confirm_runs if r["method"] == "lora"] if confirm_runs else []

if lora_confirms:
    # Best pass@1 per rank (over all confirms)
    from collections import defaultdict
    rank_results = defaultdict(list)
    for r in lora_confirms:
        rank_results[r["rank"]].append(r)

    ranks = sorted(rank_results.keys())
    best_pa1 = [max(rank_results[rk], key=lambda x: x["pass_at_1"])["pass_at_1"] for rk in ranks]
    avg_vram = [np.mean([x["peak_vram_mb"] / 1024 for x in rank_results[rk] if x["peak_vram_mb"] > 0]) for rk in ranks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(ranks, best_pa1, "b-o", linewidth=2, markersize=8)
    for rk, pa in zip(ranks, best_pa1):
        ax1.annotate(f"{pa:.3f}", (rk, pa), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9)
    ax1.set_xlabel("LoRA Rank")
    ax1.set_ylabel("Best HumanEval pass@1")
    ax1.set_title("pass@1 vs LoRA Rank")
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(ranks)

    ax2.plot(ranks, avg_vram, "r-o", linewidth=2, markersize=8)
    for rk, v in zip(ranks, avg_vram):
        ax2.annotate(f"{v:.1f}GB", (rk, v), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9)
    ax2.set_xlabel("LoRA Rank")
    ax2.set_ylabel("Peak VRAM (GB)")
    ax2.set_title("Peak VRAM vs LoRA Rank")
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(ranks)

    fig.tight_layout()
    out_path = PLOTS_DIR / "rank_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)
else:
    print("  Not enough confirm runs, skipping", flush=True)

# Plot 3: Trainable params vs pass@1
print("Plot 3: Params vs quality...", flush=True)

def lora_params(rank, d_model=4096, n_layers=28, n_modules=4):
    """Approximate LoRA trainable params: 2 * rank * d_model * n_layers * n_modules."""
    return 2 * rank * d_model * n_layers * n_modules

if lora_confirms:
    fig, ax = plt.subplots(figsize=(7, 5))
    for rk in ranks:
        runs = rank_results[rk]
        params = lora_params(rk)
        pa1s = [r["pass_at_1"] for r in runs]
        ax.scatter([params / 1e6] * len(pa1s), pa1s, s=50, alpha=0.5, label=f"r={rk}")

    ax.set_xlabel("Trainable Parameters (M)")
    ax.set_ylabel("HumanEval pass@1")
    ax.set_title("pass@1 vs Trainable Parameters")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    out_path = PLOTS_DIR / "params_vs_quality.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)

# Plot 4: Optimization ablation bar chart
print("Plot 4: Optimization ablation...", flush=True)

attn_results = load_json(RESULTS_DIR / "attention_ablation.json")
compile_results = load_json(RESULTS_DIR / "torch_compile_ablation.json")
gc_results = load_json(RESULTS_DIR / "gradient_checkpointing_ablation.json")

ablation_entries = []

if attn_results:
    for entry in attn_results:
        if entry.get("status") == "ok":
            ablation_entries.append({
                "label": f"FA: {entry['attention']}",
                "step_time_s": entry.get("step_time_s", 0),
                "group": "FlashAttn",
            })

if compile_results:
    for entry in compile_results:
        if entry.get("status") == "ok":
            ablation_entries.append({
                "label": f"compile: {entry['compile_mode']}",
                "step_time_s": entry.get("steady_state_step_time_s", 0),
                "group": "torch.compile",
            })

if gc_results:
    for entry in gc_results:
        ablation_entries.append({
            "label": f"GC: {entry['gradient_checkpointing']}",
            "step_time_s": entry.get("step_time_s", 0),
            "group": "Grad Ckpt",
        })

if ablation_entries:
    fig, ax = plt.subplots(figsize=(10, 5))
    group_colors = {"FlashAttn": "#2196F3", "torch.compile": "#FF9800", "Grad Ckpt": "#4CAF50"}
    labels = [e["label"] for e in ablation_entries]
    times = [e["step_time_s"] for e in ablation_entries]
    colors_bar = [group_colors.get(e["group"], "#9C27B0") for e in ablation_entries]
    x = np.arange(len(labels))
    bars = ax.bar(x, times, color=colors_bar, edgecolor="black", linewidth=0.5)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{t:.3f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Step Time (s)")
    ax.set_title("Training Optimization Ablation — Step Time")
    patches = [mpatches.Patch(color=v, label=k) for k, v in group_colors.items()
               if k in {e["group"] for e in ablation_entries}]
    ax.legend(handles=patches, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    out_path = PLOTS_DIR / "optimization_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)
else:
    print("  No optimization results yet, creating placeholder chart...", flush=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, "Results pending\n(tasks 3-5 still running)",
            ha="center", va="center", transform=ax.transAxes, fontsize=14, color="gray")
    ax.set_title("Training Optimization Ablation (Pending)")
    ax.set_visible(True)
    out_path = PLOTS_DIR / "optimization_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved placeholder {out_path}", flush=True)

# Plot 5: DataLoader I/O % vs num_workers
print("Plot 5: DataLoader chart...", flush=True)

dataloader_results = load_json(RESULTS_DIR / "dataloader_sweep.json")

if dataloader_results:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    labels = [f"nw={e['num_workers']}\npm={e['pin_memory']}\npf={e['prefetch_factor']}" for e in dataloader_results]
    io_pcts = [e.get("io_pct", 0) for e in dataloader_results]
    step_times = [e.get("avg_step_time_s", 0) for e in dataloader_results]
    x = np.arange(len(labels))

    ax1.bar(x, io_pcts, color="#2196F3", edgecolor="black", linewidth=0.5)
    for i, v in enumerate(io_pcts):
        ax1.text(i, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.set_ylabel("I/O Time (%)")
    ax1.set_title("DataLoader: I/O % of Step Time")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(x, step_times, color="#FF9800", edgecolor="black", linewidth=0.5)
    for i, v in enumerate(step_times):
        ax2.text(i, v + 0.003, f"{v:.3f}s", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylabel("Avg Step Time (s)")
    ax2.set_title("DataLoader: Total Step Time")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = PLOTS_DIR / "dataloader_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)
else:
    print("  No dataloader results yet, skipping", flush=True)

# Plot 6: Inference tokens/sec at different batch sizes
print("Plot 6: Inference benchmark...", flush=True)

inference_results = load_json(RESULTS_DIR / "inference_benchmark.json")

if inference_results:
    models = [e["model"] for e in inference_results if e.get("status") == "ok"]
    bs_list = [1, 4, 8]

    tps_by_model = {}
    for e in inference_results:
        if e.get("status") != "ok":
            continue
        tps_by_model[e["model"]] = {}
        for br in e.get("batch_results", []):
            tps_by_model[e["model"]][br["batch_size"]] = br["tokens_per_sec"]

    if tps_by_model:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(bs_list))
        width = 0.8 / max(len(tps_by_model), 1)
        cmap = plt.cm.Set2

        for i, (model_name, tps_dict) in enumerate(tps_by_model.items()):
            tps_vals = [tps_dict.get(bs, 0) for bs in bs_list]
            offset = (i - len(tps_by_model) / 2 + 0.5) * width
            bars = ax.bar(x + offset, tps_vals, width * 0.9,
                          label=model_name.replace("_", " "), color=cmap(i / len(tps_by_model)),
                          edgecolor="black", linewidth=0.5)
            for bar, v in zip(bars, tps_vals):
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f"{v:.0f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([f"Batch {bs}" for bs in bs_list])
        ax.set_ylabel("Tokens per Second")
        ax.set_title("Inference Throughput vs Batch Size")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        out_path = PLOTS_DIR / "inference_benchmark.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"  Saved {out_path}", flush=True)
else:
    print("  No inference benchmark results yet, skipping", flush=True)

# Plot 7: Full ablation table
print("\nPlot 7: Full ablation table...", flush=True)
print("=" * 100)
print(f"{'Run ID':<45} {'method':<8} {'rank':<6} {'lr':<8} {'pass@1':<8} {'VRAM(MB)':<10} {'train(s)':<10}")
print("-" * 100)
sorted_runs = sorted(run_data, key=lambda x: x["pass_at_1"], reverse=True)
for r in sorted_runs[:30]:
    print(f"{r['run_id']:<45} {r['method']:<8} {r['rank']:<6} {r['lr']:<8.0e} "
          f"{r['pass_at_1']:<8.4f} {r['peak_vram_mb']:<10.0f} {r['train_seconds']:<10.0f}")
print("=" * 100)

# Plot 8: LR sweep per rank
print("\nPlot 8: LR sweep analysis...", flush=True)

if lora_confirms:
    lrs_used = sorted(set(r["lr"] for r in lora_confirms))
    ranks_for_lr = sorted(set(r["rank"] for r in lora_confirms))

    # Filter to most common LRs
    if len(lrs_used) >= 2:
        fig, ax = plt.subplots(figsize=(8, 5))
        cmap2 = plt.cm.tab10

        for i, rk in enumerate(ranks_for_lr):
            rank_lrs = sorted(set(r["lr"] for r in lora_confirms if r["rank"] == rk))
            best_by_lr = {}
            for lr in rank_lrs:
                runs = [r for r in lora_confirms if r["rank"] == rk and r["lr"] == lr]
                if runs:
                    best_by_lr[lr] = max(r["pass_at_1"] for r in runs)

            if len(best_by_lr) >= 2:
                sorted_lr = sorted(best_by_lr.keys())
                ax.plot([math.log10(lr) for lr in sorted_lr],
                        [best_by_lr[lr] for lr in sorted_lr],
                        "o-", label=f"r={rk}", color=cmap2(i / max(len(ranks_for_lr), 1)),
                        linewidth=1.5, markersize=7)

        ax.set_xlabel("log₁₀(learning rate)")
        ax.set_ylabel("Best HumanEval pass@1")
        ax.set_title("Best pass@1 vs Learning Rate by Rank")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        out_path = PLOTS_DIR / "lr_sweep_by_rank.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"  Saved {out_path}", flush=True)

# Summary
print("\n=== Plot generation complete ===")
saved = list(PLOTS_DIR.glob("*.png"))
print(f"Plots saved to {PLOTS_DIR}:")
for p in saved:
    print(f"  {p.name}")
