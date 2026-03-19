#!/usr/bin/env python3
"""Generate the four evaluation figures used in main2_mobicom_polished (5).tex."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "doc" / "figures"

FULL_E2E_INDEX = ROOT / "output_eval_paper_auto_20260208" / "full_e2e" / "run_full200_v1" / "index.json"
ABLATION_INDEX = ROOT / "output_eval_paper_auto_20260208" / "ablation" / "run_ablation200_v1" / "index.json"
ABLATION_CTRL_INDEX = (
    ROOT
    / "output_eval_ablation_controlled_20260210"
    / "run_ablation_controlled200_v2_g0"
    / "index.json"
)
TEMP_DIR = ROOT / "output_eval_param_sweeps_20260211" / "temp50"
TAU_DIR = ROOT / "output_eval_param_sweeps_tauhit50_off_20260213" / "tauhit50_off"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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
    data = _load_json(FULL_E2E_INDEX)

    method_order = [
        ("Ours", "ours_best_p1_gc_c2_v1_tcheck"),
        ("AutoTAMP", "autotamp_style"),
        ("ISR-LLM", "isr_llm_pddl"),
        ("LLMFP", "llmfp"),
        ("LLM-Planner", "llm_planner"),
        ("VLPA*", "uav_vlpa_star"),
        ("Reflexion", "reflexion"),
        ("MapGPT", "mapgpt"),
        ("VLA", "uav_vla"),
    ]

    split_info = [
        ("test_s", "Test-S", "#4C78A8"),
        ("test_l", "Test-L", "#59A14F"),
        ("test_c_struct_no_f5", "Test-C", "#F28E2B"),
    ]

    x = np.arange(len(method_order))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.2, 3.8))

    for idx, (subset_key, subset_name, color) in enumerate(split_info):
        vals = [
            data["e2e"][subset_key][method_key]["summary"]["mission_success_rate"]
            for _, method_key in method_order
        ]
        ax.bar(x + (idx - 1) * width, vals, width=width, label=subset_name, color=color, edgecolor="black", linewidth=0.4)

    ax.set_ylabel("MSR")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in method_order], rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()

    out = OUT_DIR / "bar_msr_comparison.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bar_ablation() -> Path:
    main_data = _load_json(ABLATION_INDEX)
    ctrl_data = _load_json(ABLATION_CTRL_INDEX)

    variants = [
        ("Full", "ctrl", "ours_best_p1_gc_c2_v1_tcheck"),
        ("Direct-Gen (C2)", "ctrl", "ours_direct_gen_c2"),
        ("No Grounding", "main", "ours_sft_nomem_nogrounding"),
        ("Planner-Only", "main", "ours_sft_safety_nomem_gc_v3_planner_only"),
        ("SFT only (C1)", "ctrl", "ours_best_p1_gc_c1_v1_tcheck"),
        ("No DPO, no mem", "main", "ours_sft_nomem_gc_v3"),
    ]

    test_s_vals = []
    test_c_vals = []

    for _, source, key in variants:
        src = ctrl_data if source == "ctrl" else main_data
        test_s_vals.append(src["e2e"]["test_s"][key]["summary"]["mission_success_rate"])
        test_c_vals.append(src["e2e"]["test_c_struct_no_f5"][key]["summary"]["mission_success_rate"])

    x = np.arange(len(variants))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.bar(x - width / 2, test_s_vals, width=width, label="Test-S", color="#4C78A8", edgecolor="black", linewidth=0.4)
    ax.bar(x + width / 2, test_c_vals, width=width, label="Test-C", color="#F28E2B", edgecolor="black", linewidth=0.4)

    ax.set_ylabel("MSR")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _, _ in variants], rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()

    out = OUT_DIR / "bar_ablation.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_line_temperature() -> Path:
    run_dirs = sorted(TEMP_DIR.glob("run_temp*_s42"))

    temps = []
    msr_s = []
    msr_l = []
    msr_c = []
    base_key = "ours_best_p1_gc_c2_v1_tcheck"

    for run_dir in run_dirs:
        index = _load_json(run_dir / "index.json")
        temp_str = run_dir.name.split("run_temp", 1)[1].split("_s42", 1)[0].replace("p", ".")
        temp_val = float(temp_str)
        temps.append(temp_val)
        msr_s.append(index["e2e"]["test_s"][base_key]["summary"]["mission_success_rate"])
        msr_l.append(index["e2e"]["test_l"][base_key]["summary"]["mission_success_rate"])
        msr_c.append(index["e2e"]["test_c_struct_no_f5"][base_key]["summary"]["mission_success_rate"])

    order = np.argsort(temps)
    temps = np.array(temps)[order]
    msr_s = np.array(msr_s)[order]
    msr_l = np.array(msr_l)[order]
    msr_c = np.array(msr_c)[order]

    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    ax.plot(temps, msr_s, marker="o", color="#4C78A8", linewidth=1.8, label="Test-S")
    ax.plot(temps, msr_l, marker="s", color="#59A14F", linewidth=1.8, label="Test-L")
    ax.plot(temps, msr_c, marker="^", color="#F28E2B", linewidth=1.8, label="Test-C")

    ax.set_xlabel("Temperature")
    ax.set_ylabel("MSR")
    ax.set_ylim(0.58, 1.01)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()

    out = OUT_DIR / "line_temperature_sensitivity.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_tau_tradeoff() -> Path:
    run_dirs = sorted(TAU_DIR.glob("run_tauhit*_strictoff_s42"))
    rows = []

    for run_dir in run_dirs:
        tau_str = run_dir.name.split("run_tauhit", 1)[1].split("_strictoff_s42", 1)[0].replace("p", ".")
        tau = float(tau_str)
        index = _load_json(run_dir / "index.json")
        base_key = next(iter(index["sessions"].keys()))
        sm = index["sessions"][base_key]["summary"]
        rows.append((tau, sm["session_success_rate"], sm["avg_turn_success_rate"], sm["avg_llm_calls"]))

    rows.sort(key=lambda x: x[0])
    taus = [r[0] for r in rows]
    session_sr = [r[1] for r in rows]
    turn_sr = [r[2] for r in rows]
    calls = [r[3] for r in rows]

    x = np.arange(len(taus))
    fig, ax1 = plt.subplots(figsize=(4.2, 3.4))
    ax2 = ax1.twinx()

    bars = ax2.bar(x, calls, width=0.36, color="#B9C8D9", alpha=0.8, edgecolor="black", linewidth=0.4, label="Avg Calls")
    l1 = ax1.plot(x, session_sr, marker="o", linewidth=1.8, color="#D65F5F", label="Session SR")
    l2 = ax1.plot(x, turn_sr, marker="s", linestyle="--", linewidth=1.8, color="#4C78A8", label="Turn SR")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t:.2f}" for t in taus])
    ax1.set_xlabel(r"$\tau_{\mathrm{hit}}$")
    ax1.set_ylabel("Success Rate")
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.set_ylabel("Avg LLM Calls")
    ax2.set_ylim(0.0, 5.0)

    handles = [l1[0], l2[0], bars]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper right", frameon=False)
    fig.tight_layout()

    out = OUT_DIR / "tradeoff_tau_hit.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _set_style()
    outputs = [
        plot_bar_msr(),
        plot_bar_ablation(),
        plot_line_temperature(),
        plot_tau_tradeoff(),
    ]
    for path in outputs:
        print(f"saved: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
