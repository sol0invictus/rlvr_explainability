"""Generate 5 publication-grade vector PDF figures for v4 main_short.tex.

All numbers reflect verified experiment JSONs in experiments/constant_nudge/results/,
including Stock Qwen2.5-7B MATH-500 (N=500), 3-seed replications, and Wave 2 controls
(Full-rand, Stock-SFT, double-counting check, SmolLM3 prompting, and matched SFT LoRA null).

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/make_figures.py
"""

import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = "experiments/constant_nudge/paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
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
C_AMBER = "#b45309"
C_CORAL = "#be123c"
C_SLATE = "#64748b"
C_LIGHT = "#cbd5e1"
C_PURPLE = "#7e22ce"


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
    """Fig 1: (a) resid R^2_const across 11 setups incl. Qwen2.5-7B & both matched SFT nulls; (b) quartile alignment."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), gridspec_kw={"width_ratios": [1.24, 1.0]})

    labels = [
        "Qwen3-4B (SFT)\nMATH-500 SFT null (r8)",
        "SmolLM3-3B (stock)\nleg_counting (r8)",
        "Qwen3-4B (SFT)\ncountdown (r8)",
        "Qwen3-4B (SFT)\nleg_counting SFT null (r8)",
        "Qwen3-4B (SFT)\nbasic_arith (Full-FT)",
        "Qwen3-4B (SFT)\nshortest_path (r8)",
        "Qwen3-4B (SFT)\nleg_counting (r8, 3s)",
        "Qwen2.5-7B (stock)\nMATH-500 (r8)",
        "Qwen3-4B (SFT)\nsyllogism (r8)",
        "Qwen3-4B (SFT)\nMATH-500 (r8, 3s)",
        "Qwen3-4B-Inst (stock)\nleg_counting (r8)",
    ]
    learned  = [0.8048, 0.6364, 0.4180, 0.3424, 0.3337, 0.3130, 0.2258, 0.1897, 0.1460, 0.1218, 0.0140]
    sd_err   = [0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.1211, 0.0,    0.0,    0.0459, 0.0]
    random_c = [0.0002, 0.0327, 0.0010, 0.0070, 0.0002, 0.0010, 0.0070, 0.0086, 0.0010, 0.0002, 0.0001]
    notes    = ["80.5% (unw 14.3%, SFT)", "63.6% (q-avg 24.1%)", "41.8%", "34.2% (unw 12.3%, SFT)", "33.4%", "31.3%",
                "22.6% ± 12.1%", "19.0% (unw 19.8%)", "14.6%", "12.2% ± 4.6%", "1.4% (sparse)"]
    cols = [C_PURPLE, C_TEAL, C_TEAL, C_PURPLE, C_TEAL, C_TEAL, C_TEAL, "#0284c7", C_TEAL, C_TEAL, C_AMBER]

    y = np.arange(len(labels))
    h = 0.38
    ax1.barh(y - h/2, [v * 100 for v in learned], xerr=[e * 100 for e in sd_err], height=h, color=cols,
             ecolor="#1e293b", capsize=2.0, error_kw={"lw": 0.9}, label="Trained update (±1 SD if 3s)")
    ax1.barh(y + h/2, [max(0.4, v * 100) for v in random_c], height=h, color=C_LIGHT, edgecolor="#94a3b8", linewidth=0.5, label="Norm-matched random null")
    for i, (lv, ev, txt) in enumerate(zip(learned, sd_err, notes)):
        ax1.text((lv + ev) * 100 + 1.3, i - h/2, txt, va="center", fontsize=7.1, fontweight="bold", color=cols[i])

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Pooled residual-stream static fraction $R^2_{\mathrm{res}}$ (%)")
    ax1.set_xlim(0, 114)
    ax1.set_title("(a) Static residual fraction (RLVR, matched SFT nulls, random null)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)

    qs = np.arange(4)
    q_labels = ["q0\n(early)", "q1\n(low-mid)", "q2\n(up-mid)", "q3\n(late)"]
    series = [
        ("Matched SFT vs. GRPO (leg)", [0.151, 0.347, 0.700, 0.761], C_PURPLE, "P", "-", 2.2),
        ("Matched SFT vs. GRPO (MATH-500)", [0.372, 0.448, 0.737, 0.647], "#db2777", "h", "-", 2.2),
        ("Bias-RL (92K) vs. Full-FT [arith]", [0.246, 0.327, 0.583, 0.612], C_TEAL, "o", "-", 1.9),
        ("Full-FT (arith) vs. LoRA (leg)", [0.126, 0.228, 0.562, 0.626], C_INDIGO, "s", "-", 1.8),
        ("Bias-RL (92K) vs. LoRA (leg)", [0.204, 0.138, 0.441, 0.544], "#0284c7", "^", "-", 1.8),
        ("RL (leg) vs. (Stock − SFT) diff", [0.013, 0.054, 0.276, 0.447], C_AMBER, "D", "--", 1.7),
        ("Bias-RL (92K) vs. LoRA (MATH)", [0.084, 0.172, 0.085, 0.197], C_CORAL, "v", ":", 1.8),
    ]
    for name, vals, col, mk, ls, lw in series:
        ax2.plot(qs, vals, marker=mk, linestyle=ls, linewidth=lw, markersize=5.0, color=col, label=name)
    ax2.axhline(0.0, color="#475569", linewidth=0.9, alpha=0.6)
    ax2.set_xticks(qs)
    ax2.set_xticklabels(q_labels)
    ax2.set_ylim(-0.04, 0.90)
    ax2.set_ylabel(r"Layer-quartile cosine $\cos(\bar{\delta}^{(1)}_\ell, \bar{\delta}^{(2)}_\ell)$")
    ax2.set_title("(b) Cross-run residual-shift alignment (all quartiles)")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(w_pad=2.0)
    out = f"{FIG_DIR}/fig1_static_energy_and_convergence.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig2_causal_interventions():
    """Fig 2: 4-panel causal interventions showing mutual redundancy + Full-rand control."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))

    # (a) Stock Qwen2.5-7B (zero custom SFT) Competition MATH-500 (N=500)
    ax = axes[0, 0]
    q7_lbls = ["Base (stock 7.6B)", "Rand 28v", "Base+28v", "Static ModBias", "Bias-RL (100K)", "Full−rand", "Full LoRA (r8)", "Full−28v", "cond_only"]
    q7_vals = [41.2, 40.2, 44.4, 57.8, 60.6, 61.2, 62.2, 63.0, 63.0]
    q7_cols = [C_SLATE, C_LIGHT, C_TEAL_L, "#0d9488", C_TEAL, "#94a3b8", C_INDIGO, C_AMBER, "#6366f1"]
    q7_err = np.array([wilson_err(v, 500) for v in q7_vals]).T
    y = np.arange(len(q7_lbls))
    ax.barh(y, q7_vals, xerr=q7_err, color=q7_cols, height=0.66, ecolor="#334155", capsize=2.0, error_kw={"lw": 0.9})
    ax.axvline(41.2, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(q7_vals):
        ax.text(v + q7_err[1, i] + 0.8, i, f"{v:.1f}%", va="center", fontsize=7.6, fontweight="bold" if i in (3, 4, 6, 8) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(q7_lbls, fontsize=8.0)
    ax.set_xlim(0, 80); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(a) Stock Qwen2.5-7B MATH-500 (N=500, zero SFT)")

    # (b) Qwen3-4B SFT Competition MATH-500 (N=500, seed 43)
    ax = axes[0, 1]
    m_lbls = ["Base (SFT 4B)", "Rand 36v", "Base+36v", "Full−36v", "cond_only", "Bias-RL (92K)", "Static ModBias", "Full−rand", "Full LoRA (r8)"]
    m_vals = [53.0, 53.0, 63.4, 64.8, 65.4, 65.4, 66.0, 66.6, 67.4]
    m_cols = [C_SLATE, C_LIGHT, C_TEAL_L, C_AMBER, "#6366f1", C_TEAL, "#0d9488", "#94a3b8", C_INDIGO]
    m_err = np.array([wilson_err(v, 500) for v in m_vals]).T
    y = np.arange(len(m_lbls))
    ax.barh(y, m_vals, xerr=m_err, color=m_cols, height=0.66, ecolor="#334155", capsize=2.0, error_kw={"lw": 0.9})
    ax.axvline(53.0, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(m_vals):
        ax.text(v + m_err[1, i] + 0.8, i, f"{v:.1f}%", va="center", fontsize=7.6, fontweight="bold" if i in (4, 5, 6, 8) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(m_lbls, fontsize=8.0)
    ax.set_xlim(0, 84); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(b) Qwen3-4B SFT MATH-500 (N=500, s43; 3s ModBias 62.1%)")

    # (c) 4B Full-FT basic_arithmetic (N=200) — includes Full-rand (92.0%) and cond_only (89.0%)!
    ax = axes[1, 0]
    a_lbls = ["Rand 36v", "Base (SFT 4B)", "Cross: cnt 36v", "Full-FT−36v", "Base+36v (1×)", "Bias-RL (92K)", "cond_only", "Full-FT−rand", "Full-FT (4.02B)"]
    a_vals = [54.5, 63.0, 71.0, 73.0, 83.0, 87.0, 89.0, 92.0, 94.0]
    a_cols = [C_CORAL, C_SLATE, "#0284c7", C_AMBER, C_TEAL_L, C_TEAL, "#6366f1", "#94a3b8", C_INDIGO]
    a_err = np.array([wilson_err(v, 200) for v in a_vals]).T
    y = np.arange(len(a_lbls))
    ax.barh(y, a_vals, xerr=a_err, color=a_cols, height=0.66, ecolor="#334155", capsize=2.0, error_kw={"lw": 0.9})
    ax.axvline(63.0, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(a_vals):
        ax.text(v + a_err[1, i] + 1.0, i, f"{v:.1f}%", va="center", fontsize=7.6, fontweight="bold" if i in (3, 4, 6, 7, 8) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(a_lbls, fontsize=8.0)
    ax.set_xlim(0, 112); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(c) 4B Full-FT basic_arithmetic (N=200; Full−rand 92% vs −36v 73%)")

    # (d) Stock Qwen3-4B-Instruct-2507 (leg_counting, N=200): sparse-error case study
    ax = axes[1, 1]
    s_lbls = ["Base (Inst 4B)", "Rand 36v", "Base+36v", "Static ModBias", "Full−36v", "cond_only", "Full LoRA (r8)", "Bias-RL (92K)"]
    s_vals = [76.5, 78.5, 81.0, 81.0, 93.5, 95.0, 96.0, 98.5]
    s_cols = [C_SLATE, C_LIGHT, C_TEAL_L, "#0d9488", C_AMBER, "#6366f1", C_INDIGO, C_TEAL]
    s_err = np.array([wilson_err(v, 200) for v in s_vals]).T
    y = np.arange(len(s_lbls))
    ax.barh(y, s_vals, xerr=s_err, color=s_cols, height=0.66, ecolor="#334155", capsize=2.0, error_kw={"lw": 0.9})
    ax.axvline(76.5, color="#334155", linestyle=":", linewidth=1.1)
    for i, v in enumerate(s_vals):
        ax.text(v + s_err[1, i] + 0.9, i, f"{v:.1f}%", va="center", fontsize=7.6, fontweight="bold" if i in (3, 5, 6, 7) else "normal")
    ax.set_yticks(y); ax.set_yticklabels(s_lbls, fontsize=8.0)
    ax.set_xlim(50, 110); ax.set_xlabel("Accuracy (%, with 95% Wilson CI)")
    ax.set_title("(d) Stock Qwen3-4B-Inst leg_counting (N=200; sparse fact)")

    plt.tight_layout(h_pad=2.2, w_pad=2.4)
    out = f"{FIG_DIR}/fig2_causal_interventions.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig3_temporal_and_dynamics():
    """Fig 3: (a) Prefill vs mid-CoT mirror contrast (3 SFT Qwen3-4B tasks vs Stock Qwen2.5-7B); (b) leg_counting dynamics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1))

    cats = ["prefill\nonly", "prefill +\nfirst 4", "first 4\ngen", "after 32\ngen", "decode\nonly", "all\ntokens"]
    x = np.arange(len(cats))
    w = 0.20
    tasks = [
        ("SFT Qwen3-4B arith (Full-FT)", [0.620, 0.650, 0.595, 0.790, 0.805, 0.830], 0.630, 0.830, C_INDIGO),
        ("SFT Qwen3-4B leg (LoRA r8)", [0.420, 0.385, 0.360, 0.610, 0.630, 0.635], 0.395, 0.635, C_TEAL),
        ("SFT Qwen3-4B MATH-500 (N=200)", [0.560, 0.550, 0.540, 0.650, 0.650, 0.655], 0.525, 0.655, C_CORAL),
        ("Stock Qwen2.5-7B MATH (0 SFT!)", [0.550, 0.535, 0.445, 0.425, 0.460, 0.610], 0.415, 0.610, "#0284c7"),
    ]
    for i, (name, raw, base, full, col) in enumerate(tasks):
        pcts = [((v - base) / (full - base)) * 100.0 for v in raw]
        offset = (i - 1.5) * w
        ax1.bar(x + offset, pcts, width=w, color=col, label=name)
        for j, p in enumerate(pcts):
            if (i == 3 and j in (0, 1, 3, 4)) or (i == 2 and j in (0, 3)) or (i == 0 and j == 3):
                ax1.text(j + offset, p + (2.5 if p >= 0 else -8.0), f"{p:.0f}%", ha="center", fontsize=6.5, fontweight="bold", color=col)
    ax1.axhline(0, color="#334155", linewidth=1.0)
    ax1.set_xticks(x); ax1.set_xticklabels(cats)
    ax1.set_ylim(-24, 120)
    ax1.set_ylabel("% of static steering gain recovered")
    ax1.set_title("(a) Prefill (raw base) vs. mid-CoT (SFT base) temporal contrast")
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.94)

    steps = [50, 100, 150, 200, 250]
    full_acc = [0.645, 0.685, 0.790, 0.785, 0.790]
    cos150 = [0.553, 0.907, 1.000, 0.900, 0.870]
    res_r2 = [0.0084, 0.2757, 0.3357, 0.3697, 0.2954]
    ax2.plot(steps, full_acc, "-o", color=C_INDIGO, lw=2.2, label="Full LoRA accuracy (N=200)")
    ax2.plot([50, 150, 250], [0.425, 0.525, 0.625], "-s", color=C_TEAL, lw=2.4, markersize=6, label="36-vec static steering acc")
    ax2.plot(steps, res_r2, "-^", color=C_AMBER, lw=2.0, label=r"Residual $R^2_{\mathrm{res}}$ (33× step 50→100)")
    ax2.plot(steps, cos150, "--D", color=C_PURPLE, lw=1.8, markersize=4.5, label=r"$\cos(\bar{\delta}_t, \bar{\delta}_{150})$")
    ax2.annotate("+10 pts after\naccuracy plateau", xy=(250, 0.625), xytext=(178, 0.45),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2), fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax2.set_xticks(steps); ax2.set_xlabel("GRPO training step")
    ax2.set_ylim(0, 1.06); ax2.set_ylabel("Accuracy / $R^2$ / Cosine")
    ax2.set_title("(b) Training dynamics on leg_counting (Qwen3-4B SFT, s43)")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.2)
    out = f"{FIG_DIR}/fig3_temporal_and_dynamics.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig4_bias_rl_and_parity():
    """Fig 4: (a) Bias-Only GRPO trajectories (6 runs incl. Qwen2.5-7B); (b) Post-hoc static (1x) vs Bias-RL."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    steps = [0, 50, 100, 150, 200, 250]
    runs = [
        ("Stock Qwen3-Inst leg (92K vs LoRA 96%)", [76.5, 90.0, 82.5, 92.0, 98.5, None], 96.0, C_PURPLE, "P"),
        ("Qwen3 SFT arith (92K vs 4B Full-FT 94%)", [62.5, 69.0, 79.0, 87.0, 81.0, 87.0], 94.0, C_INDIGO, "o"),
        ("Qwen3 SFT MATH-500 N=500 (92K vs 67.4%)", [53.0, None, None, 65.4, None, None], 67.4, C_CORAL, "s"),
        ("Stock Qwen2.5-7B MATH-500 (100K vs 62.2%)", [41.2, 58.8, 60.6, None, None, None], 62.2, "#0284c7", "v"),
        ("Qwen3 SFT leg (92K vs LoRA 79.5%)", [40.0, 50.5, 53.5, 62.5, 63.5, 64.5], 79.5, C_TEAL, "^"),
        ("Stock SmolLM3 leg (73K vs LoRA 100%)", [29.5, 35.0, 39.5, 42.5, 43.5, 38.0], 100.0, C_AMBER, "D"),
    ]
    for name, vals, ref, col, mk in runs:
        xs = [s for s, v in zip(steps, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax1.plot(xs, ys, marker=mk, color=col, lw=2.0, markersize=5.0, label=name)
        ax1.axhline(ref, color=col, linestyle=":", linewidth=1.0, alpha=0.50)
    ax1.set_xticks(steps); ax1.set_xlabel("Bias-Only GRPO step")
    ax1.set_ylim(2, 105); ax1.set_ylabel("Held-out accuracy (%)")
    ax1.set_title("(a) From-scratch Bias-Only GRPO vs. weight-update RL (dotted)")
    ax1.legend(loc="lower right", ncol=2, fontsize=6.1, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: 6-pair comparison — strictly 1x scale, zero label overlaps via clean leader lines!
    pts = [
        ("SmolLM3 (stock)\nleg_counting", 43.0, 6.8, 43.5, 6.8, C_AMBER, (54, 41), "left"),
        ("Stock Qwen2.5-7B\nMATH-500 (N=500)", 57.8, 4.3, 60.6, 4.3, "#0284c7", (37, 56), "left"),
        ("Qwen3 SFT\nMATH-500 (3s)", 62.1, 3.4, 65.5, 0.3, C_CORAL, (74, 53), "left"),
        ("Qwen3 SFT\nleg_counting (3s)", 63.5, 10.5, 74.7, 8.8, C_TEAL, (37, 82), "left"),
        ("Qwen3 SFT arith\n(1×, 3s Bias)", 83.0, 5.2, 86.7, 2.5, C_INDIGO, (76, 73), "left"),
        ("Stock Qwen3-Inst\nleg (sparse fact)", 81.0, 5.4, 98.5, 1.9, C_PURPLE, (44, 96), "left"),
    ]
    grid_x = np.linspace(35, 102, 50)
    ax2.plot(grid_x, grid_x, "--", color="#64748b", lw=1.3, label=r"$y = x$ (post-hoc = bias-RL)")
    ax2.fill_between(grid_x, grid_x - 4.0, grid_x + 4.0, color="#cbd5e1", alpha=0.22)
    for lbl, x, xe, y, ye, col, (tx, ty), ha in pts:
        ax2.errorbar([x], [y], xerr=[[xe], [xe]], yerr=[[ye], [ye]], fmt="o", color=col, ecolor=col,
                     elinewidth=1.1, capsize=2.8, markersize=6.2, zorder=5)
        ax2.annotate(
            f"{lbl}\n({x:.1f}% vs. {y:.1f}%)",
            xy=(x, y), xytext=(tx, ty), ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.75, shrinkA=2, shrinkB=5),
            fontsize=6.8, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        )
    ax2.set_xlim(35, 103); ax2.set_ylim(35, 104)
    ax2.set_xlabel("Post-hoc extracted static shift accuracy at 1× scale (%)")
    ax2.set_ylabel("From-scratch Bias-Only GRPO accuracy (%)")
    ax2.set_title("(b) Post-hoc mean (1×) vs. Bias-Only GRPO across 6 setups")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.2)
    out = f"{FIG_DIR}/fig4_bias_rl_and_parity.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def fig5_double_counting_and_gradients():
    """Fig 5: (a) Double-counting diagnostic (ctrl3: Base+resid_steer vs Base+ModBias); (b) Step-0 gradient coherence incl. SFT_pos."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.9))

    qs = np.arange(4)
    q_labels = ["q0\n(L0–8)", "q1\n(L9–17)", "q2\n(L18–26)", "q3\n(L27–35)"]
    ax1.plot(qs, [1.231, 1.198, 1.382, 2.254], "-o", color=C_CORAL, lw=2.2, label="Base + resid_steer (leg_counting)")
    ax1.plot(qs, [1.272, 1.253, 1.605, 2.151], "--s", color=C_AMBER, lw=2.1, label="Base + resid_steer (MATH-500)")
    ax1.plot(qs, [0.715, 0.552, 0.407, 0.357], "-^", color=C_TEAL, lw=2.2, label="Base + ModBias (leg_counting)")
    ax1.plot(qs, [0.850, 0.721, 0.549, 0.567], "--D", color=C_INDIGO, lw=2.1, label="Base + ModBias (MATH-500)")
    ax1.axhline(1.0, color="#1e293b", linestyle=":", lw=1.3, label="Exact match to Full RL (1.0×)")
    ax1.axhspan(1.0, 2.45, color="#fee2e2", alpha=0.22)
    ax1.text(2.45, 2.28, "Upstream double-counting\novershoot (up to 2.25×)", fontsize=7.4, fontweight="bold", color=C_CORAL, ha="center")
    ax1.set_xticks(qs); ax1.set_xticklabels(q_labels)
    ax1.set_ylim(0.2, 2.55)
    ax1.set_ylabel(r"Mean shift norm ratio $\|\bar{h}_{\mathrm{steered}}-\bar{h}_{\mathrm{base}}\| / \|\bar{h}_{\mathrm{RL}}-\bar{h}_{\mathrm{base}}\|$")
    ax1.set_title("(a) Why ModBias beats resid_steer: upstream double-counting")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    x = np.arange(2)
    w = 0.24
    shuf = [0.00014, 0.00005]
    grpo = [0.00124, 0.00118]
    sft = [0.00248, 0.00200]
    ax2.bar(x - w, [v * 1e3 for v in shuf], width=w, color=C_LIGHT, edgecolor="#64748b", label="Shuffled advantage (null)")
    ax2.bar(x, [v * 1e3 for v in grpo], width=w, color=C_TEAL, label="True GRPO (step 0)")
    ax2.bar(x + w, [v * 1e3 for v in sft], width=w, color=C_PURPLE, label="Positive-only SFT (step 0)")
    ax2.text(0, grpo[0]*1e3 + 0.07, "8.9× null", ha="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax2.text(1, grpo[1]*1e3 + 0.07, "23.6× null", ha="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax2.text(0 + w, sft[0]*1e3 + 0.07, "17.7×", ha="center", fontsize=7.8, fontweight="bold", color=C_PURPLE)
    ax2.text(1 + w, sft[1]*1e3 + 0.07, "40.0×", ha="center", fontsize=7.8, fontweight="bold", color=C_PURPLE)
    ax2.set_xticks(x); ax2.set_xticklabels(["basic_arithmetic\n(step 0, 40 trajs)", "leg_counting\n(step 0, 40 trajs)"])
    ax2.set_ylabel(r"Step-0 residual-gradient static fraction ($\times 10^{-3}$)")
    ax2.set_ylim(0, 2.95)
    ax2.set_title("(b) Step-0 gradient coherence: GRPO vs. positive-only SFT")
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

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
    fig5_double_counting_and_gradients()
    print("ALL 5 FIGURES GENERATED.")
