#!/usr/bin/env python3
"""Build exact paper tables (Markdown/LaTeX) and additional figures from synced summary.json files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "outputs" / "runs"
FIG_DIR = ROOT / "outputs" / "figures"
BENCH_PATH = ROOT / "outputs" / "speed_benchmark.json"


def load_all() -> pd.DataFrame:
    rows = []
    for p in sorted(RUNS_DIR.glob("*/summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        t = d["test"]
        rows.append(
            {
                "run_name": d["run_name"],
                "role": d["role"],
                "mode": d["mode"],
                "dataset": d["dataset"],
                "seed": int(d["seed"]),
                "acc": float(t["acc"]),
                "f1": float(t["f1"]),
                "auc": float(t["auc"]),
                "train_s": float(d.get("train_seconds", 0.0)),
                "vram_gb": float(d.get("peak_vram_gb", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def print_main_tables(df: pd.DataFrame) -> Dict[str, float]:
    # Filter seed=42 standard runs (exclude abl_T* temperature sweeps)
    s42 = df[(df["seed"] == 42) & (~df["run_name"].str.startswith("abl_T"))]

    single_ds = ["movie_ac", "news_ac", "twitter_ac", "imdb_ac", "imdb_hc5", "imdb_adg"]
    mixed_ds = ["corpus_mix", "algo_mix"]
    all_ds = single_ds + mixed_ds

    methods: List[Tuple[str, str, str]] = [
        ("FCN [SPL'19]", "baseline_fcn", "fcn"),
        ("Zou-BERT [IWDW'21]", "baseline_zou", "zou_bert"),
        ("Qwen3-0.6B SFT", "student_06b", "sft"),
        ("Qwen3-0.6B Vanilla-KD", "student_06b", "vanilla_kd"),
        ("Qwen3-0.6B FRMA-KD (Ours)", "student_06b", "frma_kd"),
        ("Qwen3-1.7B SFT", "student_17b", "sft"),
        ("Qwen3-1.7B Vanilla-KD", "student_17b", "vanilla_kd"),
        ("Qwen3-1.7B FRMA-KD (Ours)", "student_17b", "frma_kd"),
        ("Qwen3-8B Teacher (LS-C)", "teacher", "ls_c"),
    ]

    def get_val(role: str, mode: str, ds: str, col: str) -> float:
        sub = s42[(s42["role"] == role) & (s42["mode"] == mode) & (s42["dataset"] == ds)]
        return float(sub[col].iloc[0]) if len(sub) > 0 else float("nan")

    print("\n=== TABLE 1: Single-Scenario Acc (%) ===")
    hdr = f"{'Method':28s} | " + " | ".join(f"{d:10s}" for d in single_ds) + " | Avg(6)"
    print(hdr)
    print("-" * len(hdr))
    for label, role, mode in methods:
        vals = [get_val(role, mode, d, "acc") for d in single_ds]
        print(f"{label:28s} | " + " | ".join(f"{v:10.2f}" for v in vals) + f" | {np.nanmean(vals):6.2f}")

    print("\n=== TABLE 1b: Single-Scenario F1 (%) ===")
    for label, role, mode in methods:
        vals = [get_val(role, mode, d, "f1") for d in single_ds]
        print(f"{label:28s} | " + " | ".join(f"{v:10.2f}" for v in vals) + f" | {np.nanmean(vals):6.2f}")

    print("\n=== TABLE 2: Mixed Scenarios & Overall Avg(8) ===")
    avg8_map: Dict[str, float] = {}
    hdr2 = f"{'Method':28s} | Corpus-Mix Acc/F1/AUC | Algo-Mix Acc/F1/AUC   | Avg8 Acc | Avg8 F1  | Avg8 AUC"
    print(hdr2)
    print("-" * len(hdr2))
    for label, role, mode in methods:
        cm = [get_val(role, mode, "corpus_mix", c) for c in ("acc", "f1", "auc")]
        am = [get_val(role, mode, "algo_mix", c) for c in ("acc", "f1", "auc")]
        a8_acc = float(np.nanmean([get_val(role, mode, d, "acc") for d in all_ds]))
        a8_f1 = float(np.nanmean([get_val(role, mode, d, "f1") for d in all_ds]))
        a8_auc = float(np.nanmean([get_val(role, mode, d, "auc") for d in all_ds]))
        avg8_map[label] = a8_acc
        print(
            f"{label:28s} | {cm[0]:5.2f} / {cm[1]:5.2f} / {cm[2]:5.2f} | "
            f"{am[0]:5.2f} / {am[1]:5.2f} / {am[2]:5.2f} | {a8_acc:8.2f} | {a8_f1:8.2f} | {a8_auc:8.2f}"
        )

    print("\n=== TABLE 4: Ablation (0.6B, seed=42) on IMDB-ADG & Algo-Mix ===")
    for mode in ["sft", "vanilla_kd", "ma_kd", "fa_kd", "ra_kd", "frma_kd"]:
        adg = [get_val("student_06b", mode, "imdb_adg", c) for c in ("acc", "f1", "auc")]
        amx = [get_val("student_06b", mode, "algo_mix", c) for c in ("acc", "f1", "auc")]
        print(
            f"{mode:12s} | IMDB-ADG: {adg[0]:5.2f} / {adg[1]:5.2f} / {adg[2]:5.2f} "
            f"| Algo-Mix: {amx[0]:5.2f} / {amx[1]:5.2f} / {amx[2]:5.2f}"
        )

    print("\n=== Temperature Sweep (0.6B FRMA-KD on IMDB-ADG, seed=42) ===")
    t_rows = []
    for t_val, rname in [
        (1.0, "abl_T1.0_imdb_adg_s42"),
        (2.0, "student_qwen3_06b_frma_kd_imdb_adg_s42"),
        (4.0, "abl_T4.0_imdb_adg_s42"),
        (6.0, "abl_T6.0_imdb_adg_s42"),
    ]:
        sub = df[df["run_name"] == rname]
        if len(sub):
            r = sub.iloc[0]
            t_rows.append((t_val, r["acc"], r["f1"], r["auc"]))
            print(f"T={t_val:3.1f} | Acc={r['acc']:5.2f} | F1={r['f1']:5.2f} | AUC={r['auc']:5.2f}")

    # Plot Temperature Sensitivity
    if len(t_rows) == 4:
        ts = [r[0] for r in t_rows]
        accs = [r[1] for r in t_rows]
        f1s = [r[2] for r in t_rows]
        fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=300)
        ax.plot(ts, accs, marker="o", linewidth=2, color="#2E6F95", label="Accuracy (%)")
        ax.plot(ts, f1s, marker="s", linewidth=2, color="#E07A5F", label="F1-Score (%)")
        for x, a, f in zip(ts, accs, f1s):
            a_off = 7 if a >= f else -14
            f_off = -14 if a >= f else 7
            ax.annotate(f"{a:.2f}", (x, a), textcoords="offset points", xytext=(0, a_off), ha="center", fontsize=8.5, color="#2E6F95")
            ax.annotate(f"{f:.2f}", (x, f), textcoords="offset points", xytext=(0, f_off), ha="center", fontsize=8.5, color="#E07A5F")
        ax.set_xticks(ts)
        ax.set_xlabel("Distillation Temperature $T$")
        ax.set_ylabel("Score (%)")
        ax.set_title("Temperature Sensitivity on IMDB-ADG (Qwen3-0.6B FRMA-KD)")
        ax.set_ylim(75.5, 81.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "temp_sensitivity.png", dpi=300)
        fig.savefig(FIG_DIR / "temp_sensitivity.pdf")
        plt.close(fig)

    # Plot Pareto Efficiency (Avg8 Acc vs Throughput, bubble size = VRAM)
    if BENCH_PATH.exists():
        bench = {b["role"]: b for b in json.loads(BENCH_PATH.read_text(encoding="utf-8"))}
        pts = [
            ("Qwen3-0.6B\nSFT", bench["student_06b"]["throughput_bs32_sps"], avg8_map["Qwen3-0.6B SFT"], bench["student_06b"]["peak_infer_vram_gb"], "#94A3B8", "o"),
            ("Qwen3-0.6B\nFRMA-KD (Ours)", bench["student_06b"]["throughput_bs32_sps"], avg8_map["Qwen3-0.6B FRMA-KD (Ours)"], bench["student_06b"]["peak_infer_vram_gb"], "#2563EB", "*"),
            ("Qwen3-1.7B\nSFT", bench["student_17b"]["throughput_bs32_sps"], avg8_map["Qwen3-1.7B SFT"], bench["student_17b"]["peak_infer_vram_gb"], "#94A3B8", "o"),
            ("Qwen3-1.7B\nFRMA-KD (Ours)", bench["student_17b"]["throughput_bs32_sps"], avg8_map["Qwen3-1.7B FRMA-KD (Ours)"], bench["student_17b"]["peak_infer_vram_gb"], "#DC2626", "*"),
            ("Qwen3-8B\nTeacher (LS-C)", bench["teacher"]["throughput_bs32_sps"], avg8_map["Qwen3-8B Teacher (LS-C)"], bench["teacher"]["peak_infer_vram_gb"], "#1E293B", "D"),
        ]
        fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
        offsets = {
            "Qwen3-0.6B\nFRMA-KD (Ours)": (-18, 12),
            "Qwen3-0.6B\nSFT": (-18, -28),
            "Qwen3-1.7B\nFRMA-KD (Ours)": (10, 8),
            "Qwen3-1.7B\nSFT": (10, -24),
            "Qwen3-8B\nTeacher (LS-C)": (10, -6),
        }
        for lbl, thr, acc, vram, col, mk in pts:
            size = 240 if mk == "*" else 110
            ax.scatter(thr, acc, s=size, c=col, marker=mk, zorder=5, edgecolors="white", linewidths=0.8)
            dx, dy = offsets[lbl]
            ha = "right" if "0.6B" in lbl else "left"
            ax.annotate(f"{lbl} ({acc:.2f}%, {vram:.1f}GB)", (thr, acc), textcoords="offset points", xytext=(dx, dy), fontsize=8, ha=ha)

        ax.set_xlabel("Inference Throughput (samples/s, Batch Size = 32 on A40)")
        ax.set_ylabel("8-Benchmark Average Accuracy (%)")
        ax.set_title("Accuracy–Efficiency Trade-off (LS-C Teacher vs. Distilled Students)")
        ax.set_xlim(25, 360)
        ax.set_ylim(83.5, 93.0)
        ax.grid(True, linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "pareto_efficiency.png", dpi=300)
        fig.savefig(FIG_DIR / "pareto_efficiency.pdf")
        plt.close(fig)

    print("\n=== Multi-seed (seed=42, 123) Stability on IMDB-ADG & Algo-Mix ===")
    ms = df[(~df["run_name"].str.startswith("abl_T")) & (df["dataset"].isin(["imdb_adg", "algo_mix"]))]
    for ds in ["imdb_adg", "algo_mix"]:
        for role in ["student_06b", "student_17b"]:
            for mode in ["sft", "vanilla_kd", "frma_kd"]:
                sub = ms[(ms["dataset"] == ds) & (ms["role"] == role) & (ms["mode"] == mode)]
                if len(sub) >= 2:
                    print(
                        f"{ds:10s} | {role:11s} | {mode:10s} | n={len(sub)} | "
                        f"Acc={sub['acc'].mean():.2f}±{sub['acc'].std(ddof=0):.2f} | "
                        f"F1={sub['f1'].mean():.2f}±{sub['f1'].std(ddof=0):.2f} | "
                        f"AUC={sub['auc'].mean():.2f}±{sub['auc'].std(ddof=0):.2f}"
                    )
    return avg8_map


if __name__ == "__main__":
    df = load_all()
    print_main_tables(df)
