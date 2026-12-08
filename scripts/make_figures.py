#!/usr/bin/env python3
"""Aggregate experiment summaries and generate publication-ready tables & figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]


def collect_summaries(runs_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*/summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        test = d.get("test", {})
        rows.append(
            {
                "run_name": d.get("run_name", p.parent.name),
                "role": d.get("role", ""),
                "mode": d.get("mode", ""),
                "model": d.get("model", ""),
                "dataset": d.get("dataset", ""),
                "seed": d.get("seed", 42),
                "acc": test.get("acc", np.nan),
                "f1": test.get("f1", np.nan),
                "auc": test.get("auc", np.nan),
                "train_seconds": d.get("train_seconds", np.nan),
                "peak_vram_gb": d.get("peak_vram_gb", np.nan),
            }
        )
    return pd.DataFrame(rows)


def plot_ablation(df: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    order = ["sft", "vanilla_kd", "ma_kd", "fa_kd", "ra_kd", "frma_kd"]
    labels = ["SFT\n(No KD)", "Vanilla\nKD", "+MA-RKD", "+FA", "+RA", "FRMA-KD\n(Full)"]
    sub = df[(df["dataset"] == dataset) & (df["role"] == "student_06b")]
    if sub.empty:
        return
    agg = sub.groupby("mode")[["acc", "f1"]].mean()
    present = [(m, lbl) for m, lbl in zip(order, labels) if m in agg.index]
    if len(present) < 2:
        return

    xs = np.arange(len(present))
    accs = [agg.loc[m, "acc"] for m, _ in present]
    f1s = [agg.loc[m, "f1"] for m, _ in present]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    w = 0.35
    ax.bar(xs - w / 2, accs, w, label="Accuracy (%)", color="#2E6F95")
    ax.bar(xs + w / 2, f1s, w, label="F1-Score (%)", color="#E07A5F")
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(i - w / 2, a + 0.3, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, f + 0.3, f"{f:.2f}", ha="center", va="bottom", fontsize=8)

    t_sub = df[(df["dataset"] == dataset) & (df["role"] == "teacher")]
    if not t_sub.empty:
        t_acc = t_sub["acc"].mean()
        ax.axhline(t_acc, linestyle="--", color="#3D405B", linewidth=1.2, label=f"Teacher 8B Acc ({t_acc:.2f}%)")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"Ablation Study on {dataset.upper()} (Qwen3-0.6B Student)")
    ax.set_ylim(max(50, min(accs + f1s) - 5), min(102, max(accs + f1s) + 5))
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / f"ablation_{dataset}.png", dpi=300)
    fig.savefig(out_dir / f"ablation_{dataset}.pdf")
    plt.close(fig)


def plot_tsne(runs_dir: Path, dataset: str, seed: int, out_dir: Path) -> None:
    panels = [
        ("Student-SFT (0.6B)", runs_dir / f"student_qwen3_06b_sft_{dataset}_s{seed}" / "test_features.npz"),
        ("FRMA-KD (0.6B, Ours)", runs_dir / f"student_qwen3_06b_frma_kd_{dataset}_s{seed}" / "test_features.npz"),
        ("Teacher LS-C (8B)", runs_dir / f"teacher_qwen3_8b_{dataset}_s{seed}" / "test_features.npz"),
    ]
    existing = [(title, p) for title, p in panels if p.exists()]
    if len(existing) < 2:
        return

    fig, axes = plt.subplots(1, len(existing), figsize=(4.5 * len(existing), 4.0), dpi=300)
    if len(existing) == 1:
        axes = [axes]

    for ax, (title, p) in zip(axes, existing):
        data = np.load(p)
        feats = data["hidden"].astype(np.float32)
        labels = data["labels"]
        emb = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(feats)
        for cls, name, color in ((0, "Cover", "#3B82F6"), (1, "Stego", "#EF4444")):
            m = labels == cls
            ax.scatter(emb[m, 0], emb[m, 1], s=14, alpha=0.75, label=name, c=color, edgecolors="none")
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=8.5, loc="best")

    fig.suptitle(f"t-SNE Feature Space Comparison on {dataset.upper()}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / f"tsne_{dataset}.png", dpi=300)
    fig.savefig(out_dir / f"tsne_{dataset}.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate results and generate paper figures.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "outputs" / "runs")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    df = collect_summaries(args.runs_dir)
    if df.empty:
        print("No summary.json files found yet.")
        return

    df.to_csv(args.figures_dir / "all_results.csv", index=False)
    pivot = df.pivot_table(index=["role", "mode"], columns="dataset", values="acc", aggfunc="mean")
    print("\n=== Mean Accuracy (%) Summary ===")
    print(pivot.round(2).to_string())

    for ds in ("imdb_adg", "algo_mix", "twitter_ac"):
        plot_ablation(df, ds, args.figures_dir)
        plot_tsne(args.runs_dir, ds, args.seed, args.figures_dir)

    print(f"\nSaved summary CSV and figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
