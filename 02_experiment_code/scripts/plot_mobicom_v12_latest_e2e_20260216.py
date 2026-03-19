#!/usr/bin/env python3
"""Regenerate end-to-end comparison figure for main2_mobicom_polished (12)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "doc" / "figures"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
        }
    )


def plot_bar_msr() -> Path:
    # Latest values from doc/最新结果总汇_简单368_复杂400_session50_20260216.md
    rows = [
        ("Ours", 0.9402, 0.6684),
        ("AutoTAMP", 0.5652, 0.3238),
        ("ISR-LLM", 0.5217, 0.2694),
        ("LLM-Planner", 0.5136, 0.3446),
        ("VLPA*", 0.5109, 0.3549),
        ("VLA", 0.4022, 0.2617),
        ("MapGPT", 0.3995, 0.2513),
        ("LLMFP", 0.1902, 0.1036),
        ("Reflexion", 0.0815, 0.1088),
    ]

    x = np.arange(len(rows))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(
        x - width / 2,
        [r[1] for r in rows],
        width=width,
        label="Test-S (Simple)",
        color="#4C78A8",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.bar(
        x + width / 2,
        [r[2] for r in rows],
        width=width,
        label="Test-C (Complex)",
        color="#F28E2B",
        edgecolor="black",
        linewidth=0.4,
    )

    ax.set_ylabel("MSR")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()

    out = OUT_DIR / "bar_msr_comparison.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _set_style()
    out = plot_bar_msr()
    print(f"saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
