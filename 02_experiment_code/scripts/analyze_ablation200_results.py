#!/usr/bin/env python3
"""Generate ablation-200 analysis tables/plots/docs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

SUBSETS = ["test_s", "test_l", "test_c_struct_no_f5"]
METHODS = [
    "ours_best_p1_gc_c2_v1_tcheck",
    "ours_best_p1_gc_c2_v1",
    "ours_sft_nomem_gc_v3",
    "ours_sft_safety_nomem_gc_v3_planner_only",
    "ours_sft_nomem_nogrounding",
]

DISPLAY = {
    "ours_best_p1_gc_c2_v1_tcheck": "Ours (Best, tcheck)",
    "ours_best_p1_gc_c2_v1": "Ours (Best)",
    "ours_sft_nomem_gc_v3": "w/o C2 (C1)",
    "ours_sft_safety_nomem_gc_v3_planner_only": "Planner only",
    "ours_sft_nomem_nogrounding": "w/o Grounding",
}

SUBSET_TITLE = {
    "test_s": "test_s",
    "test_l": "test_l",
    "test_c_struct_no_f5": "test_c_struct_no_f5",
}


@dataclass
class Stat:
    msr: float
    tcr: float
    parse: float
    latency: float
    total: int
    missing: float
    nofly: float
    fmt: float
    fallback_used: float
    fallback_rescued: int


def load_stat(path: Path) -> Stat:
    with path.open("r", encoding="utf-8") as f:
        d = json.load(f)
    vb = d.get("violation_rate_breakdown", {}) or {}
    hf = d.get("hybrid_fallback", {}) or {}
    return Stat(
        msr=float(d.get("mission_success_rate", 0.0) or 0.0),
        tcr=float(d.get("avg_target_coverage_rate", 0.0) or 0.0),
        parse=float(d.get("command_parse_rate", 0.0) or 0.0),
        latency=float(d.get("avg_latency_s", 0.0) or 0.0),
        total=int(d.get("total", 0) or 0),
        missing=float(vb.get("MISSING_TARGET", 0.0) or 0.0),
        nofly=float(vb.get("NO_FLY_ZONE_VIOLATION", 0.0) or 0.0),
        fmt=float(vb.get("FORMAT", 0.0) or 0.0),
        fallback_used=float(hf.get("used_rate", 0.0) or 0.0),
        fallback_rescued=int(hf.get("rescued_count", 0) or 0),
    )


def plot_delta(stats: Dict[str, Dict[str, Stat]], out_png: Path) -> None:
    best = "ours_best_p1_gc_c2_v1_tcheck"
    methods = [m for m in METHODS if m != best]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    y = np.arange(len(methods))
    h = 0.22
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    for i, subset in enumerate(SUBSETS):
        dmsr = [stats[subset][m].msr - stats[subset][best].msr for m in methods]
        dtcr = [stats[subset][m].tcr - stats[subset][best].tcr for m in methods]
        axes[0].barh(y + (i - 1) * h, dmsr, height=h, color=colors[i], label=SUBSET_TITLE[subset])
        axes[1].barh(y + (i - 1) * h, dtcr, height=h, color=colors[i], label=SUBSET_TITLE[subset])

    labels = [DISPLAY[m] for m in methods]
    for ax, title in zip(axes, ["Delta MSR vs Ours(Best)", "Delta TCR vs Ours(Best)"]):
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_title(title)

    axes[0].set_xlabel("Delta MSR")
    axes[1].set_xlabel("Delta TCR")
    axes[1].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def write_csv(stats: Dict[str, Dict[str, Stat]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "subset",
            "method",
            "MSR",
            "TCR",
            "Parse",
            "avg_latency_s",
            "MISSING_TARGET_rate",
            "NO_FLY_rate",
            "FORMAT_rate",
            "fallback_used_rate",
            "fallback_rescued_count",
            "N",
        ])
        for subset in SUBSETS:
            for method in METHODS:
                s = stats[subset][method]
                w.writerow(
                    [
                        subset,
                        method,
                        f"{s.msr:.4f}",
                        f"{s.tcr:.4f}",
                        f"{s.parse:.4f}",
                        f"{s.latency:.2f}",
                        f"{s.missing:.4f}",
                        f"{s.nofly:.4f}",
                        f"{s.fmt:.4f}",
                        f"{s.fallback_used:.4f}",
                        s.fallback_rescued,
                        s.total,
                    ]
                )


def md_table_for_subset(subset: str, stats: Dict[str, Dict[str, Stat]]) -> str:
    lines = [
        "| method | MSR | TCR | Parse | Latency(s) | Missing | NoFly | fallback_used | rescued |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        s = stats[subset][m]
        lines.append(
            f"| {m} | {s.msr:.4f} | {s.tcr:.4f} | {s.parse:.4f} | {s.latency:.2f} | {s.missing:.4f} | {s.nofly:.4f} | {s.fallback_used:.4f} | {s.fallback_rescued} |"
        )
    return "\n".join(lines)


def write_doc(stats: Dict[str, Dict[str, Stat]], out_md: Path, plot_path: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    best = "ours_best_p1_gc_c2_v1_tcheck"

    # average metrics
    def avg(key: str, method: str) -> float:
        vals = [getattr(stats[s][method], key) for s in SUBSETS]
        return sum(vals) / len(vals)

    lines: List[str] = []
    lines.append("# Ablation200 结果分析")
    lines.append("")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## 关键结论")
    lines.append("")
    lines.append("- 最优方法是 `ours_best_p1_gc_c2_v1_tcheck`（与 `ours_best_p1_gc_c2_v1` 在本轮三子集结果一致）。")
    lines.append("- 去掉 grounding（`ours_sft_nomem_nogrounding`）后，三个子集 MSR 均明显下降，说明 grounding 是核心机制。")
    lines.append("- 用 C2 替代 C1（`ours_sft_nomem_gc_v3` -> best）在 `test_c_struct_no_f5` 提升最大，说明 C2 对约束场景收益最明显。")
    lines.append("- planner-only 速度更快，但在 `test_c_struct_no_f5` 明显低于 best，属于速度/效果权衡。")
    lines.append("")
    lines.append("## Delta 图（相对 Ours Best）")
    lines.append("")
    lines.append(f"![ablation delta](../{plot_path.as_posix()})")
    lines.append("")

    lines.append("## 各子集详细结果")
    lines.append("")
    for subset in SUBSETS:
        lines.append(f"### {subset}")
        lines.append("")
        lines.append(md_table_for_subset(subset, stats))
        lines.append("")

    lines.append("## 平均指标（跨 test_s / test_l / test_c_struct_no_f5）")
    lines.append("")
    lines.append("| method | avg_MSR | avg_TCR | avg_Parse | avg_latency_s |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in METHODS:
        lines.append(
            f"| {m} | {avg('msr', m):.4f} | {avg('tcr', m):.4f} | {avg('parse', m):.4f} | {avg('latency', m):.2f} |"
        )
    lines.append("")

    lines.append("## 解释")
    lines.append("")
    lines.append("- `ours_best_p1_gc_c2_v1_tcheck` 与 `ours_best_p1_gc_c2_v1` 一致：本轮样本中 internal target check 未带来可观测增益（但不代表所有分布都一致）。")
    lines.append("- `ours_sft_nomem_gc_v3` 主要损失来自 `MISSING_TARGET` 与 `NO_FLY` 上升，尤其在 test_c_struct_no_f5。")
    lines.append("- `ours_sft_nomem_nogrounding` 在三子集上 `MISSING_TARGET` 率显著升高，是性能下降主因。")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run_dir",
        default="output_eval_paper_auto_20260208/ablation/run_ablation200_v1",
        help="ablation run dir",
    )
    ap.add_argument(
        "--out_md",
        default="doc/ablation200_结果分析_20260209.md",
    )
    ap.add_argument(
        "--out_csv",
        default="doc/ablation200_结果分析_20260209.csv",
    )
    ap.add_argument(
        "--out_plot",
        default="image/ablation200_delta_vs_best_20260209.png",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    stats: Dict[str, Dict[str, Stat]] = {s: {} for s in SUBSETS}
    for subset in SUBSETS:
        for method in METHODS:
            path = run_dir / "e2e" / subset / method / "summary.json"
            if not path.exists():
                raise FileNotFoundError(f"missing summary: {path}")
            stats[subset][method] = load_stat(path)

    out_plot = Path(args.out_plot)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)

    plot_delta(stats, out_plot)
    write_csv(stats, out_csv)
    write_doc(stats, out_md, out_plot)

    print("[OK] wrote:")
    print(f"  - {out_md}")
    print(f"  - {out_csv}")
    print(f"  - {out_plot}")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    main()
