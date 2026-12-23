"""
Generates 4 publication-grade vector PDF figures for Writable Engram Preprint v2.0.
Paper body remains strictly black-and-white; figures use a restrained academic palette
(steel blue, muted teal, muted brick, neutral gray).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "cm",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

# Restrained academic palette (no neon, no gradients)
BLUE = "#2B5B84"       # Writable Engram primary
BLUE_LT = "#6E98BA"    # Secondary positive / partial
TEAL = "#2F7D6D"       # Retention / locality
BRICK = "#A63A3A"      # Outlier / failure highlight
GRAY = "#B8BFC7"       # Baseline / Standard FT
GRAY_LT = "#E2E6EA"    # Frozen blocks / base model
INK = "#1A1A1A"
WHT = "#FFFFFF"


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 3.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc=WHT, ec=INK, lw=0.95, ls="-", title_color=INK, fs=8.3):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3)
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                    fontsize=7.2, color="#333333", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_color, zorder=4)

    def arrow(x1, y1, x2, y2, color=INK, lw=1.05, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)

    ax.text(2.0, 38.8, "(a) Inference Path (100% Frozen Transformer Backbone, CoT-Free)",
            fontsize=8.5, fontweight="bold", color=INK, ha="left")

    box(2.0, 26.5, 16.5, 8.6, "Input Prompt", '"The capital of\nZorvax\'s country is"', fc=WHT, ec="#444444")
    box(22.5, 26.5, 15.5, 8.6, "Frozen Layers\n0 .. 11", "Qwen2.5-3B (bf16)", fc=GRAY_LT, ec="#555555")
    box(42.0, 26.5, 16.0, 8.6, "Hook @ Layer 12", r"$\mathbf{h}_{\mathrm{post}} = \mathbf{h}_p + \mathrm{clamp}(\mathbf{e})$", fc="#EAF1F7", ec=BLUE, lw=1.4, title_color=BLUE)
    box(62.0, 26.5, 16.0, 8.6, "Frozen Layers\n13 .. 35", "Multi-Hop Circuit", fc=GRAY_LT, ec="#555555")
    box(82.0, 26.5, 15.5, 8.6, "Greedy Output", '"Paris"\n(0-Shot, No CoT)', fc="#E6F2EF", ec=TEAL, lw=1.3, title_color=TEAL)

    arrow(18.7, 30.8, 22.3, 30.8)
    arrow(38.2, 30.8, 41.8, 30.8)
    arrow(58.2, 30.8, 61.8, 30.8)
    arrow(78.2, 30.8, 81.8, 30.8)

    ax.text(2.0, 18.8, "(b) External RAM-Resident Conditional Memory (O(1) Lookup)",
            fontsize=8.5, fontweight="bold", color=BLUE, ha="left")

    ram_rect = Rectangle((2.0, 2.2), 59.0, 14.2, facecolor="#F5F8FB", edgecolor=BLUE, linewidth=1.0, linestyle="--", zorder=1)
    ax.add_patch(ram_rect)

    box(4.5, 5.2, 16.0, 8.2, "Relation Router", '"Zorvax::country"\n(No Soft Aliasing)', fc=WHT, ec=BLUE, fs=8.0)
    box(23.5, 5.2, 15.0, 8.2, "4-Head BLAKE2b", r"$i_h(k)\ \mathrm{mod}\ 4096$", fc=WHT, ec=BLUE, fs=8.0)
    box(41.5, 5.2, 17.0, 8.2, "RAM Hash Table M", "float32 Master Copy\n0.0% Forgetting", fc="#EAF1F7", ec=BLUE, lw=1.3, title_color=BLUE, fs=8.0)

    arrow(10.2, 26.3, 10.2, 13.6, color=BLUE, lw=1.0, ls="--")
    ax.text(10.9, 20.6, "entity + rel", fontsize=7.0, color=BLUE, ha="left")

    arrow(20.7, 9.3, 23.3, 9.3, color=BLUE)
    arrow(38.7, 9.3, 41.3, 9.3, color=BLUE)

    arrow(50.0, 13.6, 50.0, 26.3, color=BLUE, lw=1.4)
    ax.text(50.9, 20.6, r"$O(1)$ read $\mathbf{e}(k)$", fontsize=7.2, color=BLUE, fontweight="bold", ha="left")

    box(65.0, 3.0, 32.5, 12.6, "Closed-Form + 0-48-Step Write",
        "Zero Backbone Backpropagation\n"
        r"$\mathbf{e}_0 = \mathbf{h}_{\mathrm{tgt}} - \bar{\mathbf{h}}_{\mathrm{ent}}$  |  $\mathcal{L}_{\cos} + 0.05\,\mathcal{L}_{\mathrm{MSE}} + 0.10\,\mathcal{L}_{\mathrm{LM}}$" + "\n"
        "0.52s (0-st) | 2.55s (8-st, 88% MH) on T4",
        fc="#FDF6F6", ec=BRICK, lw=1.0, ls="--", title_color=BRICK, fs=7.8)

    arrow(64.8, 9.3, 58.7, 9.3, color=BRICK, lw=1.05, ls="--")
    ax.text(62.0, 10.9, "update", fontsize=6.6, color=BRICK, ha="center")

    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_synthetic():
    fig, ax = plt.subplots(figsize=(6.8, 3.35))

    metrics = ["Old Direct\n(400 facts)", "Old Multi-Hop\n(400 facts)", "New Direct\n(50 facts)", "New 0-Shot Hop\n(50 facts)"]
    base_vals = [100.0, 100.0, 2.0, 4.0]
    ft_vals = [22.2, 16.8, 54.0, 6.0]
    eng_vals = [100.0, 100.0, 100.0, 88.0]

    x = np.arange(len(metrics))
    w = 0.25

    b1 = ax.bar(x - w, base_vals, w, label="Base Model", color=GRAY_LT, edgecolor="#555555", linewidth=0.7)
    b2 = ax.bar(x, ft_vals, w, label="Standard Fine-Tune", color=BRICK, edgecolor="#5A1E1E", linewidth=0.7, alpha=0.88)
    b3 = ax.bar(x + w, eng_vals, w, label="Writable Engram (Ours)", color=BLUE, edgecolor="#16324A", linewidth=0.7)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.0f}%" if h in (0, 2, 4, 6, 54, 88, 100) else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, lbl,
                    ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold" if bars is b3 else "normal")

    ax.set_ylabel("Accuracy (%)", fontsize=9.0)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylim(0, 115)
    ax.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3)
    ax.set_title("Exp 2: Synthetic Zero-Shot Multi-Hop & Forgetting (0.00% Hash Collision)", fontsize=9.3, fontweight="bold", pad=22)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_synthetic.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_qwen_mquake():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.5))

    labels_a = ["0.5B\nBase", "0.5B v1\n(L4)", "0.5B v2\n(L1 clamp)", "0.5B v3\n(L3 Latent)", "3B Exp 4\n(L12/36)"]
    vals_a = [0, 20, 20, 40, 100]
    counts_a = ["0/5", "1/5", "1/5", "2/5", "5/5"]
    colors_a = [GRAY_LT, GRAY, GRAY, BLUE_LT, BLUE]

    bars1 = ax1.bar(labels_a, vals_a, width=0.58, color=colors_a, edgecolor="#222222", linewidth=0.7)
    for bar, c in zip(bars1, counts_a):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.5, c, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Zero-Shot Multi-Hop (%)", fontsize=8.8)
    ax1.set_title("(a) Frozen Qwen2.5 Ablation & Scale-Up", fontsize=9.1, fontweight="bold", pad=8)
    ax1.tick_params(axis="x", labelsize=7.7)
    ax1.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax1.set_axisbelow(True)

    labels_b = ["Base\nMulti-Hop", "Direct\nEdited", "0-Shot\nMulti-Hop", "Hop-2\nRetention", "Locality\n(N=20)"]
    vals_b = [0.0, 96.0, 76.0, 100.0, 100.0]
    counts_b = ["0/50", "48/50", "38/50", "50/50", "20/20"]
    colors_b = [GRAY_LT, BLUE_LT, BLUE, TEAL, TEAL]

    bars2 = ax2.bar(labels_b, vals_b, width=0.58, color=colors_b, edgecolor="#222222", linewidth=0.7)
    for bar, v, c in zip(bars2, vals_b, counts_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%\n({c})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.8)
    ax2.set_title("(b) MQuAKE-CF-3k (Qwen2.5-3B, N=50)", fontsize=9.1, fontweight="bold", pad=8)
    ax2.tick_params(axis="x", labelsize=7.7)
    ax2.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax2.set_axisbelow(True)

    ax2.text(0.50, 0.96, "12 MH Fails: 4 Prior Override  |  8 Bridge Drift  |  0 Hallucinations",
             transform=ax2.transAxes, fontsize=6.7, color="#222222", va="top", ha="center",
             bbox=dict(boxstyle="square,pad=0.25", facecolor="#F7F7F7", edgecolor="#888888", lw=0.6))

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT_DIR, "fig3_qwen_mquake.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_norm_outlier():
    fig, ax = plt.subplots(figsize=(6.8, 2.65))

    labels = [
        'Context Template (pos > 0)\n"The country is France"',
        'Normal Entity Token (pos > 0)\n"in France / of Japan"',
        'Isolated 1-Token Prompt (pos = 0)\n" France" [Attention Sink]',
    ]
    values = [39.9, 56.9, 3720.07]
    annotations = ["38.02 – 41.79", "51.79 – 62.06", "3720.07 (~65× outlier)"]
    colors = [TEAL, BLUE_LT, BRICK]

    y = np.arange(len(labels))
    bars = ax.barh(y, values, height=0.52, color=colors, edgecolor="#222222", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xlim(10, 24000)

    for bar, ann in zip(bars, annotations):
        w = bar.get_width()
        ax.text(w * 1.18, bar.get_y() + bar.get_height() / 2, ann,
                va="center", ha="left", fontsize=7.9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel(r"L2 Norm $\|\mathbf{h}^{(12)}\|_2$ at Layer 12/36 (log scale)", fontsize=8.6)
    ax.set_title("Qwen2.5-3B Position-0 Attention-Sink Outlier Diagnosis", fontsize=9.2, fontweight="bold", pad=8)
    ax.xaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_norm_outlier.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig5_ablation_router():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.55))

    # Panel (a): 5-Variant Ablation Study on Qwen2.5-3B
    variants = ["Full\n(Ours)", "No Rel.\nKeying", "No Latent\nAlign", "No LM\nLoss", "Random\nVector"]
    dir_c = [100, 0, 100, 20, 0]
    lang_c = [100, 100, 100, 60, 0]
    mh_c = [100, 0, 40, 60, 0]

    x = np.arange(len(variants))
    w = 0.25
    b1 = ax1.bar(x - w, dir_c, w, label="Dir Country", color=BLUE_LT, edgecolor="#222222", linewidth=0.6)
    b2 = ax1.bar(x, lang_c, w, label="Conflict Lang", color=TEAL, edgecolor="#222222", linewidth=0.6)
    b3 = ax1.bar(x + w, mh_c, w, label="0-Shot MH", color=BLUE, edgecolor="#16324A", linewidth=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{int(h//20)}/5",
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold" if bars is b3 else "normal")

    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Accuracy (%)", fontsize=8.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, fontsize=7.5)
    ax1.set_title("(a) 5-Variant Ablation (Qwen2.5-3B, L12/36)", fontsize=9.0, fontweight="bold", pad=24)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3)
    ax1.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax1.set_axisbelow(True)

    # Panel (b): 2-Stage Auto-Router on MQuAKE-CF (N=50, Colab T4)
    stages = ["Entity\nExtract", "Hop-1 +\nbge Rel", "Exact Key\nMatch", "Auto-Routed\n0-Shot MH", "T4 Oracle\n0-Shot MH"]
    vals_b = [96.0, 60.0, 60.0, 48.0, 80.0]
    counts_b = ["48/50", "30/50", "30/50", "24/50", "40/50"]
    cols_b = [TEAL, BRICK, BRICK, BLUE_LT, BLUE]

    bars2 = ax2.bar(stages, vals_b, width=0.56, color=cols_b, edgecolor="#222222", linewidth=0.7)
    for bar, v, c in zip(bars2, vals_b, counts_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%\n({c})",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.6)
    ax2.set_title("(b) 2-Stage Auto-Router vs. T4 Oracle (MQuAKE N=50)", fontsize=8.9, fontweight="bold", pad=10)
    ax2.tick_params(axis="x", labelsize=7.4)
    ax2.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT_DIR, "fig5_ablation_router.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig6_closedform_multilayer():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.45))

    # Panel (a): Closed-Form Init Speed-Accuracy Trade-Off Curve (MQuAKE-CF N=50, Colab T4)
    labels = ["CF 0-st\n(0.52s)", "CF+4-st\n(1.54s)", "CF+8-st\n(2.55s)", "Rand+48-st\n(12.36s)"]
    x = np.arange(len(labels))
    mh_vals = [66.0, 86.0, 88.0, 80.0]
    dir_vals = [24.0, 66.0, 78.0, 96.0]

    ax1.plot(x, mh_vals, marker="o", linewidth=2.0, markersize=6.5, color=BLUE, label="0-Shot Multi-Hop")
    ax1.plot(x, dir_vals, marker="s", linewidth=1.8, markersize=5.8, linestyle="--", color=TEAL, label="Direct Edited")

    for xi, ym, yd in zip(x, mh_vals, dir_vals):
        off_m = 4.2 if xi != 3 else -8.5
        off_d = -7.0 if xi == 0 else (-8.5 if xi != 3 else 4.2)
        ax1.text(xi, ym + off_m, f"{ym:.0f}%", ha="center", va="bottom" if off_m > 0 else "top",
                 fontsize=7.3, fontweight="bold", color=BLUE)
        ax1.text(xi, yd + off_d, f"{yd:.0f}%", ha="center", va="bottom" if off_d > 0 else "top",
                 fontsize=7.2, color=TEAL)

    ax1.annotate("4.8x faster\n+8.0 pp MH", xy=(2, 88.0), xytext=(1.25, 99.0),
                 fontsize=6.9, fontweight="bold", color=BLUE, ha="center",
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(6, 114)
    ax1.set_ylabel("Accuracy (%)", fontsize=8.6)
    ax1.set_title("(a) Closed-Form Init Speed-Accuracy Curve (T4)", fontsize=8.9, fontweight="bold", pad=22)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    ax1.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax1.set_axisbelow(True)

    # Panel (b): Multi-Layer vs Single-Layer Failure Mode Shift (MQuAKE-CF N=50)
    configs = ["Single L12\n(CF+8-st)", "Single L12\n(Rand 48-st)", "Multi L10+12+14\n(24-st)"]
    po_vals = [1, 3, 0]
    bd_vals = [5, 7, 12]
    xc = np.arange(len(configs))
    w = 0.30

    b1 = ax2.bar(xc - w / 2, po_vals, w, label="Prior Override", color=BRICK, edgecolor="#5A1E1E", linewidth=0.7)
    b2 = ax2.bar(xc + w / 2, bd_vals, w, label="Granularity / Bridge Drift", color=BLUE_LT, edgecolor="#222222", linewidth=0.7)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{int(h)}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(xc)
    ax2.set_xticklabels(configs, fontsize=7.7)
    ax2.set_ylim(0, 15.2)
    ax2.set_ylabel("Failure Count (out of 50)", fontsize=8.6)
    ax2.set_title("(b) Multi-Hop Failure Shift: Single vs. Multi-Layer", fontsize=8.9, fontweight="bold", pad=22)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    ax2.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT_DIR, "fig6_closedform_multilayer.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig7_head2head():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): 0-Shot Multi-Hop vs Locality Retention across Baselines & Writable Engram
    methods = ["RAG-1\n(Oracle)", "RAG-50\n(All 50)", "Online\nLoRA", "Engram\nCF 0-st", "Engram\nCF+8-st", "Engram\n48-st"]
    mh_vals = [64.0, 24.0, 14.0, 66.0, 88.0, 80.0]
    loc_vals = [100.0, 65.0, 25.0, 100.0, 100.0, 100.0]
    x = np.arange(len(methods))
    w = 0.34

    b1 = ax1.bar(x - w / 2, mh_vals, w, label="0-Shot Multi-Hop (%)", color=BLUE, edgecolor="#16324A", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, loc_vals, w, label="Locality Retention (%)", color=TEAL, edgecolor="#18473D", linewidth=0.7)

    for bars, is_bold in ((b1, True), (b2, False)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%",
                     ha="center", va="bottom", fontsize=6.8, fontweight="bold" if is_bold else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Accuracy (%)", fontsize=8.6)
    ax1.set_title("(a) Head-to-Head Multi-Hop & Locality (MQuAKE N=50)", fontsize=8.9, fontweight="bold", pad=22)
    ax1.legend(frameon=False, fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    ax1.yaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax1.set_axisbelow(True)

    # Panel (b): Inference Latency (ms) & Prompt Token Overhead
    lat_labels = ["Engram\nCF+8-st", "Frozen\nBase", "RAG-1\n(Oracle)", "Online\nLoRA*", "RAG-50\n(All 50)"]
    lats = [294.5, 321.3, 431.3, 912.7, 1987.8]
    tok_ann = ["295 ms\n(18.7 tok)", "321 ms\n(18.7 tok)", "431 ms\n(33.6 tok)", "913 ms\n(18.7 tok)", "1988 ms\n(668.7 tok)"]
    cols = [BLUE, GRAY_LT, BLUE_LT, GRAY, BRICK]
    y = np.arange(len(lat_labels))

    bars2 = ax2.barh(y, lats, height=0.56, color=cols, edgecolor="#222222", linewidth=0.7)
    for bar, ann in zip(bars2, tok_ann):
        bw = bar.get_width()
        ax2.text(bw + 45, bar.get_y() + bar.get_height() / 2, ann,
                 va="center", ha="left", fontsize=6.8, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(lat_labels, fontsize=7.6)
    ax2.set_xlim(0, 2780)
    ax2.set_xlabel("Avg Greedy Decode Latency (ms, T4)", fontsize=8.4)
    ax2.set_title("(b) Inference Latency & Prompt Tokens", fontsize=8.9, fontweight="bold", pad=22)
    ax2.xaxis.grid(True, linestyle=":", color="#AAAAAA", linewidth=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT_DIR, "fig7_head2head_baselines.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_synthetic()
    make_fig3_qwen_mquake()
    make_fig4_norm_outlier()
    make_fig5_ablation_router()
    make_fig6_closedform_multilayer()
    make_fig7_head2head()
    print("Generated 7 colored academic vector PDF figures in:", OUT_DIR)
