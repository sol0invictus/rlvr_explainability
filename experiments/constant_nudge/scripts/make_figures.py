"""Generate 5 publication-grade vector PDF figures for v5 (TMLR-style) main_short.tex.

All numbers reflect verified experiment JSONs in experiments/constant_nudge/results/,
including Stock Qwen2.5-7B MATH-500 (N=500), Stock OLMo-3-7B MATH-500 (N=500),
3-seed replications, Wave 2 controls, Tier 1 robustness, and Wave 4 mechanistic checks
(cond_only static regeneration, sequential layer-wise extraction, 2-shot baselines,
and matched-norm unrelated WikiText-2 SFT null).

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/make_figures.py
"""

import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIG_DIR = "experiments/constant_nudge/paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_INDIGO = "#3730a3"
C_TEAL = "#0f766e"
C_TEAL_L = "#14b8a6"
C_SKY = "#0284c7"
C_EMERALD = "#15803d"
C_AMBER = "#b45309"
C_CORAL = "#be123c"
C_SLATE = "#64748b"
C_LIGHT = "#cbd5e1"
C_PURPLE = "#7e22ce"
C_PINK = "#db2777"


def wilson_err(p_pct, n):
    """Return asymmetric (low, high) 95% Wilson CI half-widths in percentage points."""
    p = p_pct / 100.0
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return (p_pct - lo, hi - p_pct)


def fig1_static_energy_and_convergence():
    """Fig 1: (a) Unified all-layer unweighted R^2_res across 12 setups (RLVR, task SFT, WikiText-2 SFT);
              (b) Cross-run quartile alignment contrasting task-aligned SFT vs. unrelated WikiText-2 SFT."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2), gridspec_kw={"width_ratios": [1.26, 1.0]})

    # Unified all-layer unweighted R^2_res (mean_{l=0..L-1} R^2_resid(l)) measured on response tokens
    labels = [
        "Qwen2.5-7B (stock 0-SFT)\nMATH-500 RLVR (r8)",
        "Qwen3-4B (SFT)\nWikiText-2 SFT null (r8)",
        "Qwen3-4B (SFT)\ncountdown RLVR (r8)",
        "Qwen3-4B (SFT)\nshortest_path RLVR (r8)",
        "Qwen3-4B (SFT)\nsyllogism RLVR (r8)",
        "Qwen3-4B (SFT)\nMATH-500 task SFT (r8)",
        "OLMo-3-7B (stock 0-SFT)\nMATH-500 RLVR (r8)",
        "Qwen3-4B (SFT)\nbasic_arith (Full-FT)",
        "Qwen3-4B (SFT)\nleg_counting task SFT (r8)",
        "Qwen3-4B (SFT)\nleg_counting RLVR (r8)",
        "SmolLM3-3B (stock)\nleg_counting RLVR (r8)",
        "Qwen3-4B (SFT)\nMATH-500 RLVR (r8)",
        "Qwen3-4B-Inst (stock)\nleg_counting RLVR (r8)",
    ]
    unw_vals = [19.8, 19.2, 18.9, 18.5, 15.1, 14.3, 14.0, 13.7, 12.3, 11.7, 11.3, 11.0, 8.1]
    rand_vals = [1.6, 0.7, 0.1, 0.1, 0.1, 0.02, 1.0, 0.02, 0.7, 0.7, 3.3, 0.02, 0.01]
    notes = [
        "19.8% (mod 83.6%)",
        "19.2% (mod 91.0%, 0 lift)",
        "18.9% (mod 78.2%)",
        "18.5% (mod 89.4%)",
        "15.1% (mod 71.4%)",
        "14.3% (mod 91.5%, SFT)",
        "14.0% (mod 54.7%)",
        "13.7% (mod 71.1%)",
        "12.3% (mod 84.3%, SFT)",
        "11.7% (mod 77.2%)",
        "11.3% (mod 48.3%)",
        "11.0% (mod 76.6%)",
        "8.1% (mod 66.7%, sparse)",
    ]
    cols = [
        C_SKY, C_CORAL, C_TEAL, C_TEAL, C_TEAL, C_PURPLE,
        C_SKY, C_INDIGO, C_PURPLE, C_TEAL, C_TEAL, C_TEAL, C_AMBER,
    ]

    y = np.arange(len(labels))
    h = 0.40
    ax1.barh(y - h / 2, unw_vals, height=h, color=cols, edgecolor="none")
    ax1.barh(y + h / 2, [max(0.35, v) for v in rand_vals], height=h, color=C_LIGHT, edgecolor="#94a3b8", linewidth=0.5)
    for i, (lv, txt) in enumerate(zip(unw_vals, notes)):
        ax1.text(lv + 0.55, i - h / 2, txt, va="center", fontsize=6.9, fontweight="bold", color=cols[i])

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.1)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"All-layer unweighted residual static fraction $R^2_{\mathrm{res,unw}}$ (%)")
    ax1.set_xlim(0, 33.5)
    ax1.set_title("(a) Static residual fraction (RLVR, task SFT, WikiText-2 SFT)")
    legend_handles = [
        Patch(facecolor=C_TEAL, label="RLVR LoRA (3B–4B)"),
        Patch(facecolor=C_SKY, label="RLVR LoRA (7B, zero SFT)"),
        Patch(facecolor=C_INDIGO, label="RLVR Full-FT (4B)"),
        Patch(facecolor=C_PURPLE, label="Task-aligned SFT null"),
        Patch(facecolor=C_CORAL, label="Unrelated WikiText-2 SFT"),
        Patch(facecolor=C_AMBER, label="Sparse-fact Instruct RLVR"),
        Patch(facecolor=C_LIGHT, edgecolor="#94a3b8", label="Norm-matched random null"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5)

    qs = np.arange(4)
    q_labels = ["q0\n(early)", "q1\n(low-mid)", "q2\n(up-mid)", "q3\n(late)"]
    series = [
        ("Task SFT vs. GRPO (leg)", [0.151, 0.347, 0.700, 0.761], C_PURPLE, "P", "-", 2.2),
        ("Task SFT vs. GRPO (MATH-500)", [0.372, 0.448, 0.737, 0.647], C_PINK, "h", "-", 2.2),
        ("Bias-RL (92K) vs. Full-FT [arith]", [0.246, 0.327, 0.583, 0.612], C_TEAL, "o", "-", 1.9),
        ("Full-FT (arith) vs. LoRA (leg)", [0.126, 0.228, 0.562, 0.626], C_INDIGO, "s", "-", 1.8),
        ("Bias-RL (92K) vs. LoRA (leg)", [0.204, 0.138, 0.441, 0.544], C_SKY, "^", "-", 1.8),
        ("RL (leg) vs. (Stock − SFT) diff", [0.013, 0.054, 0.276, 0.447], C_AMBER, "D", "--", 1.6),
        ("WikiText-2 SFT vs. GRPO (MATH)", [0.005, 0.168, 0.060, -0.150], "#dc2626", "x", ":", 2.0),
        ("WikiText-2 SFT vs. GRPO (leg)", [0.239, -0.122, -0.150, -0.329], C_CORAL, "v", "-.", 2.0),
    ]
    for name, vals, col, mk, ls, lw in series:
        ax2.plot(qs, vals, marker=mk, linestyle=ls, linewidth=lw, markersize=5.0, color=col, label=name)
    ax2.axhline(0.0, color="#334155", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(qs)
    ax2.set_xticklabels(q_labels)
    ax2.set_ylim(-0.42, 0.90)
    ax2.set_ylabel(r"Layer-quartile cosine $\cos(\bar{\delta}^{(1)}_\ell, \bar{\delta}^{(2)}_\ell)$")
    ax2.set_title("(b) Static direction alignment: task-aligned vs. WikiText-2")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout(w_pad=2.0)
    out = f"{FIG_DIR}/fig1_static_energy_and_convergence.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig2_causal_interventions():
    """Fig 2: 4-panel causal interventions: two zero-SFT 7B families head-to-head + Qwen3-4B MATH + Full-FT arith."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))

    # (a) Stock Qwen2.5-7B (zero custom SFT) Competition MATH-500 (N=500)
    ax = axes[0, 0]
    q7_lbls = [
        "Base (stock 7.6B)", "Rand 28v", "Base+28v (naive)", "2-shot prompt",
        "Base+seq_resid (1×)", "Static ModBias", "Bias-RL (100K)", "Full−rand",
        "Full LoRA (r8)", "Full−28v", "cond_only",
    ]
    q7_vals = [41.2, 40.2, 44.4, 50.2, 53.2, 57.8, 60.6, 61.2, 62.2, 63.0, 63.0]
    q7_cols = [C_SLATE, C_LIGHT, C_TEAL_L, "#94a3b8", C_EMERALD, "#0d9488", C_TEAL, "#64748b", C_INDIGO, C_AMBER, "#6366f1"]
    q7_err = np.array([wilson_err(v, 500) for v in q7_vals]).T
    y = np.arange(len(q7_lbls))
    ax.barh(y, q7_vals, xerr=q7_err, color=q7_cols, height=0.68, ecolor="#334155", capsize=1.8, error_kw={"lw": 0.85})
    ax.axvline(41.2, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(q7_vals):
        ax.text(v + q7_err[1, i] + 0.8, i, f"{v:.1f}%", va="center", fontsize=7.3, fontweight="bold" if i in (4, 5, 6, 8, 10) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(q7_lbls, fontsize=7.7)
    ax.set_xlim(0, 82); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(a) Stock Qwen2.5-7B MATH-500 (N=500, zero SFT)")

    # (b) Stock OLMo-3-7B (zero custom SFT) Competition MATH-500 (N=500) — sharp cross-family contrast!
    ax = axes[0, 1]
    o3_lbls = [
        "Base (stock 7.3B)", "Rand 32v", "Base+seq_resid (1×)", "2-shot prompt",
        "Static ModBias", "Base+32v (naive)", "Bias-RL (131K)", "Full−32v",
        "cond_only", "Full−rand", "Full LoRA (r8)",
    ]
    o3_vals = [42.2, 38.6, 42.8, 43.0, 44.8, 45.2, 45.6, 53.0, 56.0, 56.4, 58.2]
    o3_cols = [C_SLATE, C_LIGHT, C_EMERALD, "#94a3b8", "#0d9488", C_TEAL_L, C_TEAL, C_AMBER, "#6366f1", "#64748b", C_INDIGO]
    o3_err = np.array([wilson_err(v, 500) for v in o3_vals]).T
    y = np.arange(len(o3_lbls))
    ax.barh(y, o3_vals, xerr=o3_err, color=o3_cols, height=0.68, ecolor="#334155", capsize=1.8, error_kw={"lw": 0.85})
    ax.axvline(42.2, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(o3_vals):
        ax.text(v + o3_err[1, i] + 0.8, i, f"{v:.1f}%", va="center", fontsize=7.3, fontweight="bold" if i in (4, 6, 8, 10) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(o3_lbls, fontsize=7.7)
    ax.set_xlim(0, 76); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(b) Stock OLMo-3-7B MATH-500 (N=500, zero SFT)")

    # (c) Qwen3-4B SFT Competition MATH-500 (N=500, seed 43)
    ax = axes[1, 0]
    m_lbls = [
        "Base (SFT 4B)", "Rand 36v", "2-shot prompt", "Base+36v (naive)",
        "Full−36v", "cond_only", "Bias-RL (92K)", "Static ModBias",
        "Base+seq_resid (1×)", "Full−rand", "Full LoRA (r8)",
    ]
    m_vals = [53.0, 53.0, 61.8, 63.4, 64.8, 65.4, 65.4, 66.0, 66.2, 66.6, 67.4]
    m_cols = [C_SLATE, C_LIGHT, "#94a3b8", C_TEAL_L, C_AMBER, "#6366f1", C_TEAL, "#0d9488", C_EMERALD, "#64748b", C_INDIGO]
    m_err = np.array([wilson_err(v, 500) for v in m_vals]).T
    y = np.arange(len(m_lbls))
    ax.barh(y, m_vals, xerr=m_err, color=m_cols, height=0.68, ecolor="#334155", capsize=1.8, error_kw={"lw": 0.85})
    ax.axvline(53.0, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(m_vals):
        ax.text(v + m_err[1, i] + 0.8, i, f"{v:.1f}%", va="center", fontsize=7.3, fontweight="bold" if i in (5, 7, 8, 10) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(m_lbls, fontsize=7.7)
    ax.set_xlim(0, 84); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(c) Qwen3-4B SFT MATH-500 (N=500, s43; 3s ModBias 62.1%)")

    # (d) 4B Full-FT basic_arithmetic (N=200) — distinct non-LoRA pattern (layer shift both sufficient & necessary)
    ax = axes[1, 1]
    a_lbls = [
        "Rand 36v", "Base (SFT 4B)", "Static ModBias", "2-shot prompt",
        "Full-FT−36v", "Base+36v (1×)", "Bias-RL (92K, 3s)", "cond_only",
        "Full-FT−rand", "Full-FT (4.02B)",
    ]
    a_vals = [54.5, 63.0, 69.5, 70.5, 73.0, 83.0, 86.7, 89.0, 92.0, 94.0]
    a_cols = [C_CORAL, C_SLATE, "#0d9488", "#94a3b8", C_AMBER, C_TEAL_L, C_TEAL, "#6366f1", "#64748b", C_INDIGO]
    a_err = np.array([wilson_err(v, 200) for v in a_vals]).T
    y = np.arange(len(a_lbls))
    ax.barh(y, a_vals, xerr=a_err, color=a_cols, height=0.68, ecolor="#334155", capsize=1.8, error_kw={"lw": 0.85})
    ax.axvline(63.0, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(a_vals):
        ax.text(v + a_err[1, i] + 1.0, i, f"{v:.1f}%", va="center", fontsize=7.3, fontweight="bold" if i in (2, 4, 5, 8, 9) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(a_lbls, fontsize=7.7)
    ax.set_xlim(0, 112); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(d) 4B Full-FT basic_arithmetic (N=200; distinct Full-FT regime)")

    plt.tight_layout(h_pad=2.2, w_pad=2.4)
    out = f"{FIG_DIR}/fig2_causal_interventions.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig3_temporal_and_dynamics():
    """Fig 3: (a) Prefill vs mid-CoT mirror contrast; (b) leg_counting dynamics with BOTH resid & ModBias."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1))

    cats = ["prefill\nonly", "prefill +\nfirst 4", "first 4\ngen", "after 32\ngen", "decode\nonly", "all\ntokens"]
    x = np.arange(len(cats))
    w = 0.20
    tasks = [
        ("SFT Qwen3-4B arith (Base+36v)", [0.620, 0.650, 0.595, 0.790, 0.805, 0.830], 0.630, 0.830, C_INDIGO),
        ("SFT Qwen3-4B leg (ModBias)", [0.420, 0.385, 0.360, 0.610, 0.630, 0.635], 0.395, 0.635, C_TEAL),
        ("SFT Qwen3-4B MATH (ModBias)", [0.560, 0.550, 0.540, 0.650, 0.650, 0.655], 0.525, 0.655, C_CORAL),
        ("Stock Qwen2.5-7B MATH (ModBias)", [0.550, 0.535, 0.445, 0.425, 0.460, 0.610], 0.415, 0.610, C_SKY),
    ]
    for i, (name, raw, base, full, col) in enumerate(tasks):
        pcts = [((v - base) / (full - base)) * 100.0 for v in raw]
        offset = (i - 1.5) * w
        ax1.bar(x + offset, pcts, width=w, color=col, label=name)
        for j, p in enumerate(pcts):
            if (i == 3 and j in (0, 1, 3, 4)) or (i == 2 and j in (0, 3)) or (i == 0 and j == 3):
                ax1.text(j + offset, p + (2.5 if p >= 0 else -8.0), f"{p:.0f}%", ha="center", fontsize=6.4, fontweight="bold", color=col)
    ax1.axhline(0, color="#334155", linewidth=1.0)
    ax1.set_xticks(x); ax1.set_xticklabels(cats)
    ax1.set_ylim(-24, 122)
    ax1.set_ylabel("% of static steering gain recovered")
    ax1.set_title("(a) Prefill (raw base) vs. mid-CoT (SFT base) temporal contrast")
    ax1.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: strictly consistent single-intervention curves from exp_b_dynamics_pos
    steps = [50, 100, 150, 200, 250]
    full_acc = [0.645, 0.685, 0.790, 0.785, 0.790]
    cos150 = [0.553, 0.907, 1.000, 0.900, 0.870]
    res_r2 = [0.0084, 0.2757, 0.3357, 0.3697, 0.2954]
    ax2.plot(steps, full_acc, "-o", color=C_INDIGO, lw=2.2, label="Full LoRA accuracy (N=200)")
    ax2.plot([50, 150, 250], [0.460, 0.610, 0.630], "-^", color="#0d9488", lw=2.2, markersize=5.8, label="ModBias static acc (46→61→63%)")
    ax2.plot([50, 150, 250], [0.425, 0.525, 0.625], "--s", color=C_SKY, lw=2.2, markersize=5.5, label="Base+36v static acc (42.5→52.5→62.5%)")
    ax2.plot(steps, res_r2, "-v", color=C_AMBER, lw=1.8, markersize=4.5, label=r"Pooled $R^2_{\mathrm{res}}$ (33× step 50→100)")
    ax2.plot(steps, cos150, ":D", color=C_PURPLE, lw=1.7, markersize=4.3, label=r"$\cos(\bar{\delta}_t, \bar{\delta}_{150})$")
    ax2.set_xticks(steps); ax2.set_xlabel("GRPO training step")
    ax2.set_ylim(0, 1.08); ax2.set_ylabel("Accuracy / $R^2$ / Cosine")
    ax2.set_title("(b) Training dynamics on leg_counting (Qwen3-4B SFT, s43)")
    ax2.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout(w_pad=2.2)
    out = f"{FIG_DIR}/fig3_temporal_and_dynamics.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig4_bias_rl_and_parity():
    """Fig 4: (a) Bias-Only GRPO trajectories (7 runs incl. Qwen2.5-7B & OLMo-3-7B); (b) Post-hoc static (1x) vs Bias-RL."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    steps = [0, 50, 100, 150, 200, 250]
    runs = [
        ("Stock Qwen3-Inst leg (92K vs LoRA 96%)", [76.5, 90.0, 82.5, 92.0, 98.5, None], 96.0, C_PURPLE, "P"),
        ("Qwen3 SFT arith (92K vs Full-FT 94%)", [62.5, 69.0, 79.0, 87.0, 81.0, 87.0], 94.0, C_INDIGO, "o"),
        ("Qwen3 SFT MATH-500 (92K vs 67.4%)", [53.0, None, None, 65.4, None, None], 67.4, C_CORAL, "s"),
        ("Stock Qwen2.5-7B MATH (100K vs 62.2%)", [41.2, 58.8, 60.6, None, None, None], 62.2, C_SKY, "v"),
        ("Qwen3 SFT leg (92K vs LoRA 79.5%)", [40.0, 50.5, 53.5, 62.5, 63.5, 64.5], 79.5, C_TEAL, "^"),
        ("Stock OLMo-3-7B MATH (131K vs 58.2%)", [42.2, 43.0, 45.6, None, None, None], 58.2, C_EMERALD, "X"),
        ("Stock SmolLM3 leg (73K vs LoRA 100%)", [29.5, 35.0, 39.5, 42.5, 43.5, 38.0], 100.0, C_AMBER, "D"),
    ]
    for name, vals, ref, col, mk in runs:
        xs = [s for s, v in zip(steps, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax1.plot(xs, ys, marker=mk, color=col, lw=2.0, markersize=5.0, label=name)
        ax1.axhline(ref, color=col, linestyle=":", linewidth=1.0, alpha=0.45)
    ax1.set_xticks(steps); ax1.set_xlabel("Bias-Only GRPO step")
    ax1.set_ylim(2, 105); ax1.set_ylabel("Held-out accuracy (%)")
    ax1.set_title("(a) From-scratch Bias-Only GRPO vs. weight-update RL (dotted)")
    ax1.legend(loc="lower right", ncol=2, fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: 7-pair comparison — strictly 1x scale, zero label overlaps via clean leader lines!
    pts = [
        ("SmolLM3 (stock)\nleg_counting", 43.0, 6.8, 43.5, 6.8, C_AMBER, (54, 38.5), "left"),
        ("Stock OLMo-3-7B\nMATH-500 (N=500)", 44.8, 4.4, 45.6, 4.4, C_EMERALD, (36.5, 54.5), "left"),
        ("Stock Qwen2.5-7B\nMATH-500 (N=500)", 57.8, 4.3, 60.6, 4.3, C_SKY, (36.5, 68.5), "left"),
        ("Qwen3 SFT\nMATH-500 (3s)", 62.1, 3.4, 65.5, 0.3, C_CORAL, (74, 52.5), "left"),
        ("Qwen3 SFT\nleg_counting (3s)", 63.5, 10.5, 74.7, 8.8, C_TEAL, (36.5, 84.0), "left"),
        ("Qwen3 SFT arith\n(Full-FT 36v, 3s Bias)", 83.0, 5.2, 86.7, 2.5, C_INDIGO, (72, 71.0), "left"),
        ("Stock Qwen3-Inst\nleg (sparse fact)", 81.0, 5.4, 98.5, 1.9, C_PURPLE, (44, 96.5), "left"),
    ]
    grid_x = np.linspace(35, 102, 50)
    ax2.plot(grid_x, grid_x, "--", color="#64748b", lw=1.3, label=r"$y = x$ (post-hoc = bias-RL)")
    ax2.fill_between(grid_x, grid_x - 4.0, grid_x + 4.0, color="#cbd5e1", alpha=0.22)
    for lbl, x, xe, y, ye, col, (tx, ty), ha in pts:
        ax2.errorbar([x], [y], xerr=[[xe], [xe]], yerr=[[ye], [ye]], fmt="o", color=col, ecolor=col,
                     elinewidth=1.1, capsize=2.6, markersize=6.0, zorder=5)
        ax2.annotate(
            f"{lbl}\n({x:.1f}% vs. {y:.1f}%)",
            xy=(x, y), xytext=(tx, ty), ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.75, shrinkA=2, shrinkB=5),
            fontsize=6.5, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.85),
        )
    ax2.set_xlim(35, 103); ax2.set_ylim(34, 104)
    ax2.set_xlabel("Post-hoc extracted static shift accuracy at 1× scale (%)")
    ax2.set_ylabel("From-scratch Bias-Only GRPO accuracy (%)")
    ax2.set_title("(b) Post-hoc mean (1×) vs. Bias-Only GRPO across 7 setups")
    ax2.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.2)
    out = f"{FIG_DIR}/fig4_bias_rl_and_parity.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig5_regeneration_and_sequential():
    """Fig 5: (a) Norm ratio vs Full RL showing Base+Lv overshoot, ModBias undershoot, Base+seq_resid 1.00x,
                  and cond_only static regeneration;
              (b) Signed cosine alignment vs Full RL showing cond_only regeneration (+0.90 to +0.996)
                  vs Full-Lv over-subtraction sign inversion (-0.76 to -0.89)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1))

    qs = np.arange(4)
    q_labels = ["q0\n(early)", "q1\n(low-mid)", "q2\n(up-mid)", "q3\n(late)"]

    # Panel A: Stock Qwen2.5-7B MATH-500 (solid) + Qwen3-4B MATH-500 (dashed)
    ax1.plot(qs, [1.261, 1.444, 1.395, 2.105], "-o", color=C_CORAL, lw=2.2, label="Base + Lv (Qwen2.5-7B, overshoot)")
    ax1.plot(qs, [1.272, 1.253, 1.605, 2.151], "--o", color=C_AMBER, lw=1.7, alpha=0.85, label="Base + Lv (Qwen3-4B MATH)")
    ax1.plot(qs, [0.992, 0.998, 1.000, 1.000], "-s", color=C_EMERALD, lw=2.5, markersize=5.5, label="Base + seq_resid (Qwen2.5-7B, 1.00×)")
    ax1.plot(qs, [0.275, 0.484, 0.780, 0.875], "-^", color=C_INDIGO, lw=2.3, markersize=6.0, label="cond_only (Qwen2.5-7B, regenerates)")
    ax1.plot(qs, [0.900, 0.659, 0.432, 0.428], "-D", color=C_TEAL, lw=2.0, markersize=5.0, label="Base + ModBias (Qwen2.5-7B)")
    ax1.axhline(1.0, color="#1e293b", linestyle=":", lw=1.2)
    ax1.axhspan(1.0, 2.40, color="#fee2e2", alpha=0.18)
    ax1.annotate("cond_only regenerates\n0.28× → 0.88× in depth", xy=(3, 0.875), xytext=(1.55, 0.16),
                 arrowprops=dict(arrowstyle="->", color=C_INDIGO, lw=1.2), fontsize=7.3, fontweight="bold", color=C_INDIGO)
    ax1.set_xticks(qs); ax1.set_xticklabels(q_labels)
    ax1.set_ylim(0.05, 2.42)
    ax1.set_ylabel(r"Mean shift norm ratio $\|\bar{h}_{\mathrm{int}}-\bar{h}_{\mathrm{base}}\| / \|\bar{h}_{\mathrm{RL}}-\bar{h}_{\mathrm{base}}\|$")
    ax1.set_title("(a) Mean shift magnitude: overshoot, exact 1×, & regeneration")
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Signed cosine alignment with Full RL's mean shift across all 4 quartiles
    ax2.plot(qs, [0.994, 0.999, 1.000, 1.000], "-s", color=C_EMERALD, lw=2.4, markersize=5.2, label="Base + seq_resid (Qwen2.5-7B, cos=0.998)")
    ax2.plot(qs, [0.468, 0.805, 0.966, 0.996], "-^", color=C_INDIGO, lw=2.3, markersize=5.8, label="cond_only (Qwen2.5-7B, q3 cos=+0.996)")
    ax2.plot(qs, [0.725, 0.859, 0.960, 0.980], "--^", color=C_PURPLE, lw=1.8, markersize=5.0, label="cond_only (Qwen3-4B leg, q3 cos=+0.980)")
    ax2.plot(qs, [-0.344, 0.710, 0.989, 0.989], ":^", color=C_SKY, lw=1.9, markersize=5.0, label="cond_only (OLMo-3-7B, q3 cos=+0.989)")
    ax2.plot(qs, [-0.253, -0.182, -0.327, -0.841], "-v", color=C_CORAL, lw=2.3, markersize=5.8, label="Full − Lv (Qwen2.5-7B, q3 cos=−0.841)")
    ax2.plot(qs, [-0.256, -0.369, -0.718, -0.894], "--v", color=C_AMBER, lw=1.8, markersize=5.0, label="Full − Lv (Full-FT arith, q3 cos=−0.894)")
    ax2.axhline(0.0, color="#1e293b", linestyle="-", lw=1.0, alpha=0.65)
    ax2.axhspan(-1.05, 0.0, color="#fee2e2", alpha=0.16)
    ax2.text(2.38, -0.14, "Full − Lv over-subtracts &\ninverts upper-layer sign", fontsize=7.0, fontweight="bold", color=C_CORAL, ha="center", va="top")
    ax2.set_xticks(qs); ax2.set_xticklabels(q_labels)
    ax2.set_ylim(-1.05, 1.12)
    ax2.set_ylabel(r"Signed cosine $\cos(\bar{\delta}_{\mathrm{int},\ell}, \bar{\delta}_{\mathrm{RL},\ell})$")
    ax2.set_title("(b) Direction: cond_only regenerates (+1), Full − Lv inverts (−1)")
    ax2.legend(loc="lower left", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout(w_pad=2.2)
    out = f"{FIG_DIR}/fig5_gradient_coherence_theory.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    fig1_static_energy_and_convergence()
    fig2_causal_interventions()
    fig3_temporal_and_dynamics()
    fig4_bias_rl_and_parity()
    fig5_regeneration_and_sequential()
    print("ALL 5 FIGURES GENERATED.")
