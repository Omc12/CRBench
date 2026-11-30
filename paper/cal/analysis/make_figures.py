#!/usr/bin/env python3
"""Render the CAL letter's figures from cal_numbers.json.

    python paper/cal/analysis/make_figures.py

Figures are saved at their printed size (IEEEtran compsoc: column 3.50in,
text 7.17in), so the point sizes below are the point sizes a reader sees.
"""
from __future__ import annotations

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(os.path.dirname(HERE), "figures")
D = json.load(open(os.path.join(HERE, "cal_numbers.json"), encoding="utf-8"))
# SnapKV capture ablation (analyze_ablation.py): captures copied instead of kept as views.
A = json.load(open(os.path.join(HERE, "ablation_numbers.json"), encoding="utf-8"))


def fixed_cells(model, budget=4):
    cells = A[model]["copied"]["cells"]
    return sorted((int(k.split("@")[1]), v) for k, v in cells.items()
                  if k.startswith(f"{budget}@"))

COLW, TEXTW = 3.50, 7.17
MODELS = ["Gemma 4 E2B", "Gemma 4 E4B", "Qwen2.5 7B"]
METHODS = ["KIVI", "Low-Rank", "SnapKV", "StreamingLLM", "KV-Merge"]
# Categorical slots in fixed order (validated: CVD dE >= 9, normal dE >= 22).
COLOR = {"KIVI": "#2a78d6", "Low-Rank": "#1baf7a", "SnapKV": "#eb6834",
         "StreamingLLM": "#eda100", "KV-Merge": "#6250d6"}
MARKER = {"KIVI": "o", "Low-Rank": "D", "SnapKV": "s", "StreamingLLM": "^", "KV-Merge": "v"}
MODEL_MARKER = {"Gemma 4 E2B": "o", "Gemma 4 E4B": "s", "Qwen2.5 7B": "^"}
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#dcdcdc"
DENSE = "#4d4d4d"


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Palatino Linotype", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote figures/" + name)


def ctx_label(L):
    return f"{L // 1024}K"


# ---------------------------------------------------------------------------
# Fig. 1: identical 4-bit budget, very different accuracy (with 95% CIs)
# ---------------------------------------------------------------------------
def fig_budget():
    fig, ax = plt.subplots(figsize=(COLW, 2.3))
    fig.subplots_adjust(left=0.205, right=0.985, top=0.80, bottom=0.17)
    off = {m: (2 - i) * 0.15 for i, m in enumerate(METHODS)}
    for yi, model in enumerate(MODELS):
        y0 = len(MODELS) - 1 - yi
        cells = D["models"][model]["cells"]
        dense = cells["Dense"]["acc"]
        ax.plot([dense, dense], [y0 - 0.38, y0 + 0.38], color=DENSE, lw=1.0,
                linestyle=(0, (3, 2)), zorder=1)
        for m in METHODS:
            c = cells[f"{m}@4"]
            y = y0 + off[m]
            lo, hi = c["acc_ci"]
            ax.plot([lo, hi], [y, y], color=COLOR[m], lw=1.2, alpha=0.55, zorder=2,
                    solid_capstyle="round")
            ax.scatter([c["acc"]], [y], marker=MARKER[m], s=20, color=COLOR[m],
                       edgecolor="white", linewidth=0.5, zorder=3)
        sp = D["pooled"]["spread4"][model]
        ax.text(101, y0 + 0.30, rf"{sp['ratio']:.1f}$\times$", ha="right", va="center",
                fontsize=8, color=MUTED)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(list(reversed(MODELS)))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, 2.5)
    ax.set_xlim(0, 101)
    ax.set_xlabel("Task accuracy, 4 discriminating tasks (%)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], marker=MARKER[m], linestyle="", markersize=4.5,
                      markerfacecolor=COLOR[m], markeredgecolor="white",
                      markeredgewidth=0.4, label=m) for m in METHODS]
    handles.append(Line2D([], [], color=DENSE, lw=1.0, linestyle=(0, (3, 2)),
                          label="Dense (same queries)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.56, 1.0),
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1, labelspacing=0.25)
    save(fig, "fig1_budget")


# ---------------------------------------------------------------------------
# Fig. 2: where the metadata comes from
# ---------------------------------------------------------------------------
def fig_metadata():
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.75))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.86, bottom=0.25, wspace=0.42)

    # (a) KIVI: overhead set by group size; measured point at G=64.
    ax = axes[0]
    Gs = [16, 32, 64, 128, 256]
    for b, ls in ((4, "-"), (8, (0, (3, 1.5)))):
        share = [100 * (32 / G) / (b + 32 / G) for G in Gs]
        ax.plot(Gs, share, color=COLOR["KIVI"], lw=1.2, linestyle=ls)
        ax.text(Gs[0] * 1.08, share[0] + 2.2, f"{b}-bit", fontsize=8, color=INK)
    meas = [D["models"][m]["cells"][f"KIVI@{b}"]["meta_share"] for m in MODELS for b in (4, 8)]
    ax.scatter([64] * len(meas), meas, s=14, color=COLOR["KIVI"], edgecolor="white",
               linewidth=0.5, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Gs)
    ax.set_xticklabels([str(g) for g in Gs])
    ax.minorticks_off()
    ax.set_xlabel("KIVI group size $G$")
    ax.set_ylabel("Metadata share (%)")
    ax.set_ylim(0, 52)
    ax.set_title("(a) Scales & zeros", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)

    # (b) Low-Rank basis amortised over context; eviction index ~constant.
    ax = axes[1]
    model = "Gemma 4 E4B"
    bc = D["models"][model]["by_context"]
    Ls = sorted(int(L) for L in bc["Dense"])
    lr = D["lowrank_basis_by_context"][model]
    ax.plot(Ls, [lr[str(L)] for L in Ls], color=COLOR["Low-Rank"], marker=MARKER["Low-Rank"],
            markersize=3.5, lw=1.2)
    ev = D["models"][model]["cells"]["SnapKV@4"]["meta_share"]
    ax.plot(Ls, [ev] * len(Ls), color=COLOR["SnapKV"], marker=MARKER["SnapKV"],
            markersize=3.5, lw=1.2)
    ax.text(Ls[-1], lr[str(Ls[0])] * 0.62, "SVD basis", ha="right", fontsize=8, color=INK)
    ax.text(Ls[0], ev + 1.3, "token index", ha="left", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([ctx_label(L) for L in Ls])
    ax.minorticks_off()
    ax.set_xlabel("Context length (E4B)")
    ax.set_ylim(0, None)
    ax.set_title("(b) Basis & indices", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    save(fig, "fig2_metadata")


# ---------------------------------------------------------------------------
# Fig. 3: the SnapKV case study is a capacity cliff
# ---------------------------------------------------------------------------
def fig_capacity():
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.12),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.12]))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.70, bottom=0.20, wspace=0.34)
    cap_gib = D["pooled"]["capacity"]["gpu_mib"] / 1024

    # (a) TTFT vs dense across context, E4B, 4-bit
    ax = axes[0]
    model = "Gemma 4 E4B"
    bc = D["models"][model]["by_context"]
    Ls = sorted(int(L) for L in bc["Dense"])
    for m in METHODS:
        ys = [bc[f"{m}@4"][str(L)]["ttft_x"] for L in Ls]
        ax.plot(Ls, ys, color=COLOR[m], marker=MARKER[m], markersize=3.5, lw=1.1,
                label=m, zorder=3 if m == "SnapKV" else 2)
    fx = fixed_cells(model)
    ax.plot([L for L, _ in fx], [c["ttft_x"] for _, c in fx], color=COLOR["SnapKV"],
            marker=MARKER["SnapKV"], markersize=3.5, lw=1.1, markerfacecolor="white",
            linestyle=(0, (2, 1.2)), zorder=4)
    ax.axhline(1, color=DENSE, lw=0.8, linestyle=(0, (3, 2)))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([ctx_label(L) for L in Ls])
    ax.minorticks_off()
    ax.set_yticks([1, 3, 10, 30])
    ax.set_yticklabels(["1", "3", "10", "30"])
    ax.set_ylim(0.8, 60)
    ax.set_xlabel("Context length")
    ax.set_ylabel(r"TTFT / dense TTFT ($\times$)")
    ax.set_title("(a) Gemma 4 E4B, 4-bit budget", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)

    # (b) absolute device allocation of SnapKV and dense vs the card
    ax = axes[1]
    for model in MODELS:
        mo = D["models"][model]
        bc = mo["by_context"]
        Ls = sorted(int(L) for L in bc["Dense"])
        w = mo["weights_mib"]
        ax.plot(Ls, [bc["SnapKV@4"][str(L)]["abs_peak_mib"] / 1024 for L in Ls],
                color=COLOR["SnapKV"], marker=MODEL_MARKER[model], markersize=3.5, lw=1.1)
        ax.plot(Ls, [(w + bc["Dense"][str(L)]["peak_above_w_mib"]) / 1024 for L in Ls],
                color=DENSE, marker=MODEL_MARKER[model], markersize=3.0, lw=0.9,
                markerfacecolor="white", linestyle=(0, (3, 2)))
        if model in A:
            fx = fixed_cells(model)
            ax.plot([L for L, _ in fx], [c["abs_peak_gib"] for _, c in fx],
                    color=COLOR["SnapKV"], marker=MODEL_MARKER[model], markersize=3.5,
                    lw=1.1, markerfacecolor="white", linestyle=(0, (2, 1.2)))
    ax.axhline(cap_gib, color=INK, lw=0.8)
    ax.text(2048, cap_gib + 0.25, "12 GiB card", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    Lall = [2048, 8192, 32768, 131072]
    ax.set_xticks(Lall)
    ax.set_xticklabels([ctx_label(L) for L in Lall])
    ax.minorticks_off()
    ax.set_ylim(4.5, 15.5)
    ax.set_xlabel("Context length")
    ax.set_ylabel("Peak allocation (GiB)")
    ax.set_title("(b) SnapKV peak vs the card", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)

    # (c) every (model, method, budget, context) group
    ax = axes[2]
    for g in D["pooled"]["capacity"]["groups"]:
        m = g["cell"].split("@")[0]
        ax.scatter(g["abs_peak_mib"] / 1024, g["ttft_x"], marker=MODEL_MARKER[g["model"]],
                   s=13, color=COLOR[m], edgecolor="white", linewidth=0.4,
                   alpha=0.9, zorder=3)
    ax.axvline(cap_gib, color=INK, lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([1, 3, 10, 30])
    ax.set_yticklabels(["1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_ylim(0.8, 60)
    ax.set_xlabel("Peak allocation incl. weights (GiB)")
    ax.set_ylabel(r"TTFT / dense ($\times$)")
    ax.set_title("(c) All 150 method-context groups", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)

    h1 = [Line2D([], [], color=COLOR[m], marker=MARKER[m], markersize=3.5, lw=1.1, label=m)
          for m in METHODS]
    h2 = [Line2D([], [], color=MUTED, marker=MODEL_MARKER[mo], markersize=3.5, lw=0,
                 label=mo) for mo in MODELS]
    h3 = [Line2D([], [], color=COLOR["SnapKV"], marker="s", markersize=3.5, lw=1.1,
                 markerfacecolor="white", linestyle=(0, (2, 1.2)), label="SnapKV, captures copied"),
          Line2D([], [], color=DENSE, lw=0.9, linestyle=(0, (3, 2)), label="Dense")]
    fig.legend(handles=h1 + h3 + h2, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02),
               handletextpad=0.2, columnspacing=0.7)
    save(fig, "fig3_capacity")


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    style()
    fig_budget()
    fig_metadata()
    fig_capacity()


if __name__ == "__main__":
    main()
