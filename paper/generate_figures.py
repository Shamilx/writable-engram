"""
Generates 4 publication-grade vector PDF figures for Writable Engram Preprint v2.0.
Uses strictly verified experimental numbers from Exp 1-5.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "cm",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

ACCENT = "#1E3A5F"      # muted academic navy for Writable Engram
ACCENT_LIGHT = "#5C7A99"
GRAY_DARK = "#555555"
GRAY_MID = "#999999"
GRAY_LIGHT = "#D9D9D9"
BG_BOX = "#F5F7FA"
BORDER_DARK = "#222222"


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 3.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="white", ec=BORDER_DARK, lw=1.0, ls="-", title_color="#111111", fs=8.8):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
        )
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                    fontsize=7.3, color="#333333", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_color, zorder=4)

    def arrow(x1, y1, x2, y2, color=BORDER_DARK, lw=1.1, ls="-", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=color, linewidth=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", zorder=5
        )
        ax.add_patch(arr)

    # Top label: Inference Path (100% Frozen Backbone)
    ax.text(2.0, 39.2, "A. Inference Path (100% Frozen Transformer Backbone, CoT-Free)",
            fontsize=8.6, fontweight="bold", color="#222222", ha="left")

    # Main horizontal Transformer spine
    box(2.0, 26.5, 16.5, 8.6, "Input Prompt", '"The capital of\nZorvax\'s country is"', fc="#FFFFFF", fs=8.3)
    box(22.5, 26.5, 15.5, 8.6, "Frozen Layers\n0 .. 11", "Qwen2.5-3B (bf16)", fc="#F2F2F2", ec="#555555", fs=8.3)
    box(42.0, 26.5, 16.0, 8.6, "Hook @ Layer 12", r"$\mathbf{h}_{\mathrm{post}} = \mathbf{h}_p + \mathrm{clamp}(\mathbf{e})$", fc="#EBF1F6", ec=ACCENT, lw=1.4, title_color=ACCENT, fs=8.3)
    box(62.0, 26.5, 16.0, 8.6, "Frozen Layers\n13 .. 35", "Multi-Hop Circuit", fc="#F2F2F2", ec="#555555", fs=8.3)
    box(82.0, 26.5, 15.5, 8.6, "Greedy Output", '"Paris"\n(0-Shot, No CoT)', fc="#EBF1F6", ec=ACCENT, lw=1.2, title_color=ACCENT, fs=8.3)

    arrow(18.8, 30.8, 22.2, 30.8)
    arrow(38.3, 30.8, 41.7, 30.8)
    arrow(58.3, 30.8, 61.7, 30.8)
    arrow(78.3, 30.8, 81.7, 30.8)

    # Bottom label: External CPU RAM Memory
    ax.text(2.0, 18.8, "B. External RAM-Resident Conditional Memory (O(1) Lookup)",
            fontsize=8.6, fontweight="bold", color=ACCENT, ha="left")

    # Dashed enclosure for External RAM
    ram_rect = FancyBboxPatch(
        (2.0, 2.2), 59.0, 14.2,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor=BG_BOX, edgecolor=ACCENT, linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(ram_rect)

    box(4.5, 5.2, 16.0, 8.2, "Relation Router", '"Zorvax::country"\n(No Soft Aliasing)', fc="white", ec=ACCENT, fs=8.1)
    box(23.5, 5.2, 15.0, 8.2, "4-Head BLAKE2b", r"$i_h(k)\ \mathrm{mod}\ 4096$", fc="white", ec=ACCENT, fs=8.1)
    box(41.5, 5.2, 17.0, 8.2, "RAM Hash Table M", "float32 Master Copy\n0.0% Forgetting", fc="#FFFFFF", ec=ACCENT, lw=1.3, title_color=ACCENT, fs=8.1)

    arrow(10.2, 26.2, 10.2, 13.8, color=ACCENT, lw=1.0, ls="--")
    ax.text(10.8, 20.6, "entity + rel", fontsize=6.9, color=ACCENT, ha="left")

    arrow(20.8, 9.3, 23.2, 9.3, color=ACCENT)
    arrow(38.8, 9.3, 41.2, 9.3, color=ACCENT)

    # Read arrow up into Hook @ Layer 12
    arrow(50.0, 13.8, 50.0, 26.1, color=ACCENT, lw=1.4)
    ax.text(50.9, 20.6, r"$O(1)$ read $\mathbf{e}(k)$", fontsize=7.2, color=ACCENT, fontweight="bold", ha="left")

    # Right bottom: Localized Write Objective box
    box(65.0, 3.0, 32.5, 12.6, "Localized 48-Step Write",
        "Zero Backbone Backpropagation\n"
        r"$\mathcal{L} = \mathcal{L}_{\cos}(\mathbf{h}_{\mathrm{post}}, \mathbf{h}_{\mathrm{tgt}}) + 0.05\,\mathcal{L}_{\mathrm{MSE}} + 0.10\,\mathcal{L}_{\mathrm{LM}}$" + "\n"
        "Avg: 4.92 s/fact (RTX 4070) | Active buckets only",
        fc="#FFFFFF", ec="#444444", lw=1.0, ls="--", fs=8.0)

    arrow(65.0, 9.3, 58.9, 9.3, color="#444444", lw=1.1, ls="--")
    ax.text(62.0, 10.9, "update", fontsize=6.6, color="#444444", ha="center")

    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_synthetic():
    fig, ax = plt.subplots(figsize=(6.8, 3.45))

    metrics = ["Old Direct\n(400 facts)", "Old Multi-Hop\n(400 facts)", "New Direct\n(50 facts)", "New 0-Shot Hop\n(50 facts)"]
    base_vals = [100.0, 100.0, 2.0, 4.0]
    ft_vals = [22.2, 16.8, 54.0, 6.0]
    eng_vals = [100.0, 100.0, 100.0, 88.0]

    x = np.arange(len(metrics))
    w = 0.25

    b1 = ax.bar(x - w, base_vals, w, label="Base Model", color=GRAY_LIGHT, edgecolor="#555555", linewidth=0.6)
    b2 = ax.bar(x, ft_vals, w, label="Standard Fine-Tune", color=GRAY_MID, edgecolor="#333333", linewidth=0.6)
    b3 = ax.bar(x + w, eng_vals, w, label="Writable Engram (Ours)", color=ACCENT, edgecolor="#111111", linewidth=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%" if h in (0, 2, 4, 6, 54, 88, 100) else f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold" if bars is b3 else "normal")

    ax.set_ylabel("Accuracy (%)", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#999999")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3)
    ax.set_title("Exp 2: Synthetic Zero-Shot Multi-Hop & Forgetting (0.00% Hash Collision)", fontsize=9.5, fontweight="bold", pad=22)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_synthetic.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_qwen_mquake():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55))

    # Panel (a): Qwen2.5 Zero-Shot Multi-Hop Progression
    labels_a = ["0.5B\nBase", "0.5B v1\n(L4)", "0.5B v2\n(L1 clamp)", "0.5B v3\n(L3 Latent)", "3B Exp 4\n(L12/36)"]
    vals_a = [0, 20, 20, 40, 100]
    counts_a = ["0/5", "1/5", "1/5", "2/5", "5/5"]
    colors_a = [GRAY_LIGHT, GRAY_MID, GRAY_MID, ACCENT_LIGHT, ACCENT]

    bars1 = ax1.bar(labels_a, vals_a, width=0.58, color=colors_a, edgecolor="#222222", linewidth=0.7)
    for bar, c in zip(bars1, counts_a):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.5, c, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Zero-Shot Multi-Hop (%)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Frozen Qwen2.5 Ablation & Scale-Up", fontsize=9.2, fontweight="bold", pad=8)
    ax1.tick_params(axis="x", labelsize=7.7)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color="#999999")
    ax1.set_axisbelow(True)

    # Panel (b): Official MQuAKE-CF-3k (N=50)
    labels_b = ["Base\nMulti-Hop", "Direct\nEdited", "0-Shot\nMulti-Hop", "Hop-2\nRetention", "Locality\n(N=20)"]
    vals_b = [0.0, 96.0, 76.0, 100.0, 100.0]
    counts_b = ["0/50", "48/50", "38/50", "50/50", "20/20"]
    colors_b = [GRAY_LIGHT, ACCENT_LIGHT, ACCENT, "#2E5A88", "#2E5A88"]

    bars2 = ax2.bar(labels_b, vals_b, width=0.58, color=colors_b, edgecolor="#222222", linewidth=0.7)
    for bar, v, c in zip(bars2, vals_b, counts_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%\n({c})", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) MQuAKE-CF-3k (Qwen2.5-3B, N=50)", fontsize=9.2, fontweight="bold", pad=8)
    ax2.tick_params(axis="x", labelsize=7.7)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color="#999999")
    ax2.set_axisbelow(True)

    # Clean failure taxonomy note inside panel (b)
    ax2.text(0.50, 0.96, "12 MH Fails: 4 Prior Override  |  8 Bridge Drift  |  0 Hallucinations",
             transform=ax2.transAxes, fontsize=6.7, color="#333333", va="top", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F5F5F5", edgecolor="#BBBBBB", lw=0.6))

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT_DIR, "fig3_qwen_mquake.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_norm_outlier():
    fig, ax = plt.subplots(figsize=(6.8, 2.7))

    labels = [
        'Context Template (pos > 0)\n"The country is France"',
        'Normal Entity Token (pos > 0)\n"in France / of Japan"',
        'Isolated 1-Token Prompt (pos = 0)\n" France" [Attention Sink]',
    ]
    # Use verified midpoint for ranges, annotate exact verified ranges
    values = [39.9, 56.9, 3720.07]
    annotations = ["38.02 – 41.79", "51.79 – 62.06", "3720.07 (~65× outlier)"]
    colors = [ACCENT, ACCENT_LIGHT, "#8C2D2D"]

    y = np.arange(len(labels))
    bars = ax.barh(y, values, height=0.52, color=colors, edgecolor="#222222", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xlim(10, 22000)

    for bar, ann in zip(bars, annotations):
        w = bar.get_width()
        ax.text(w * 1.18, bar.get_y() + bar.get_height() / 2, ann,
                va="center", ha="left", fontsize=7.9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel(r"L2 Norm $\|\mathbf{h}^{(12)}\|_2$ at Layer 12/36 (log scale)", fontsize=8.6, fontweight="bold")
    ax.set_title("Qwen2.5-3B Position-0 Attention-Sink Outlier Diagnosis", fontsize=9.3, fontweight="bold", pad=8)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, color="#999999")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_norm_outlier.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_synthetic()
    make_fig3_qwen_mquake()
    make_fig4_norm_outlier()
    print("Generated 4 vector PDF figures in:", OUT_DIR)
