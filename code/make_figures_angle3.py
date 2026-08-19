# -*- coding: utf-8 -*-
from __future__ import print_function
"""
Generate 6 figures for Angle 3.

Outputs to ../figures/angle3/ :
  fig1_trajectories.png   sample deviation curves (Joyce, sigma=0.5)
  fig2_collapse_rate.png  bar chart by writer x strategy at mid sigma
  fig3_event_dur.png      bar chart of mean_dur by writer x strategy
  fig4_effect_size.png    Hedges' g heatmap (writer x metric, thr-vs-none)
  fig5_sigma_sweep.png    collapse_rate vs sigma, 3 lines
  fig6_indicators.png     per-writer 4 indicators + collapse_rate, side-by-side

Python 2.7 compatible (matplotlib 1.5.2, numpy 1.9.3).
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "angle3")
TRAJ = os.path.join(DATA, "trajectories")
OUT = os.path.join(os.path.dirname(HERE), "..", "figures", "angle3")
if not os.path.exists(OUT):
    os.makedirs(OUT)

STRATEGY_COLOR = {"none": "#888888", "threshold": "#cc4444", "learned": "#3366aa"}
STRATEGY_LABEL = {"none": "None (baseline)",
                  "threshold": "Threshold (K*3, D*2)",
                  "learned": "Learned (AR1 + Threshold)"}
EPS_COLLAPSE = 0.5
EPS_RECOVER = 0.25


def load_first_traj(writer, sigma, strategy, seed=0):
    tag = "{0}_s{1}_strat-{2}_seed{3}".format(writer, sigma, strategy, seed)
    path = os.path.join(TRAJ, "{0}.npz".format(tag))
    if not os.path.exists(path):
        return None
    return np.load(path)


# ---------------- fig 1: sample trajectories ----------------
def fig1_trajectories():
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    writers = ["Joyce", "Woolf", "Proust"]
    sigma = 0.5
    for row, w in enumerate(writers):
        for col, strat in enumerate(["none", "threshold", "learned"]):
            ax = axes[row, col]
            d = load_first_traj(w, sigma, strat, seed=0)
            if d is None:
                ax.text(0.5, 0.5, "missing", ha="center", va="center")
                continue
            t = np.arange(len(d["dev"])) * 0.01   # 1 step = 0.01s
            ax.plot(t, d["dev"], color=STRATEGY_COLOR[strat], lw=0.8)
            ax.axhline(EPS_COLLAPSE, color="#cc0000", ls="--", lw=0.8,
                       label="eps=0.5" if (row == 0 and col == 0) else None)
            ax.axhline(EPS_RECOVER, color="#cc8800", ls=":", lw=0.7,
                       label="eps_rec=0.25" if (row == 0 and col == 0) else None)
            # mark trigger times
            rl = d["recovery_log"]
            if strat != "none" and len(rl) > 0:
                enters = rl[rl[:, 0] >= 0]
                if enters.shape[0] > 0:
                    ax.scatter(enters[:, 0] * 0.01, enters[:, 1],
                               s=4, color="black", alpha=0.6, zorder=3,
                               label="recovery trigger" if (row == 2 and col == 0) else None)
            ax.set_title("{0} / {1}".format(w, strat), fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, t[-1])
            ax.set_ylim(0, max(1.5, d["dev"].max() * 1.1))
            if row == 2:
                ax.set_xlabel("time (s)")
            if col == 0:
                ax.set_ylabel("||T - T_core||_2")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Fig 1: Deviation trajectories at sigma=0.5 (seed 0)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, "fig1_trajectories.png"), dpi=140)
    plt.close(fig)


# ---------------- fig 2: collapse rate bar ----------------
def fig2_collapse_rate():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    sub = df[df["sigma"] == 0.5]
    writers = ["Joyce", "Woolf", "Proust"]
    strategies = ["none", "threshold", "learned"]
    x = np.arange(len(writers))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, strat in enumerate(strategies):
        means = [sub[(sub["writer"] == w) & (sub["strategy"] == strat)]
                 ["collapse_rate"].mean() for w in writers]
        sems = [sub[(sub["writer"] == w) & (sub["strategy"] == strat)]
                ["collapse_rate"].std() / np.sqrt(5) for w in writers]
        ax.bar(x + (i - 1) * width, means, width, yerr=sems,
               color=STRATEGY_COLOR[strat], label=STRATEGY_LABEL[strat],
               capsize=3, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(writers)
    ax.set_ylabel("collapse rate (fraction of steps with ||T-T_core|| > 0.5)")
    ax.set_title("Fig 2: Collapse rate at moderate perturbation (sigma=0.5, n=5)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_collapse_rate.png"), dpi=140)
    plt.close(fig)


# ---------------- fig 3: mean event duration ----------------
def fig3_event_dur():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    sub = df[df["sigma"] == 0.5]
    writers = ["Joyce", "Woolf", "Proust"]
    strategies = ["none", "threshold", "learned"]
    x = np.arange(len(writers))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, strat in enumerate(strategies):
        means = [sub[(sub["writer"] == w) & (sub["strategy"] == strat)]
                 ["mean_dur"].mean() for w in writers]
        sems = [sub[(sub["writer"] == w) & (sub["strategy"] == strat)]
                ["mean_dur"].std() / np.sqrt(5) for w in writers]
        ax.bar(x + (i - 1) * width, means, width, yerr=sems,
               color=STRATEGY_COLOR[strat], label=STRATEGY_LABEL[strat],
               capsize=3, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(writers)
    ax.set_ylabel("mean collapse duration (ODE steps)")
    ax.set_title("Fig 3: Mean collapse duration at sigma=0.5 (n=5)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_event_dur.png"), dpi=140)
    plt.close(fig)


# ---------------- fig 4: effect size heatmap ----------------
def fig4_effect_size():
    stats = pd.read_csv(os.path.join(DATA, "stats.csv"))
    sub = stats[stats["sigma"] == 0.5]
    metrics = ["collapse_rate", "max_dev", "n_events", "mean_dur", "max_dur"]
    writers = ["Joyce", "Woolf", "Proust"]
    M = np.zeros((len(writers), len(metrics)))
    for i, w in enumerate(writers):
        for j, m in enumerate(metrics):
            v = sub[(sub["writer"] == w) & (sub["metric"] == m)]
            if len(v) > 0:
                M[i, j] = float(v["thr_vs_none_g"].iloc[0])
    fig, ax = plt.subplots(figsize=(8, 4))
    vmax = max(1.0, np.abs(M).max())
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=20, ha="right")
    ax.set_yticks(range(len(writers)))
    ax.set_yticklabels(writers)
    for i in range(len(writers)):
        for j in range(len(metrics)):
            ax.text(j, i, "{0:+.2f}".format(M[i, j]),
                    ha="center", va="center", fontsize=9,
                    color="white" if abs(M[i, j]) > vmax * 0.5 else "black")
    ax.set_title("Fig 4: Hedges' g (threshold vs none, sigma=0.5)\n"
                 "negative = threshold reduces metric")
    fig.colorbar(im, ax=ax, label="Hedges' g")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_effect_size.png"), dpi=140)
    plt.close(fig)


# ---------------- fig 5: sigma sweep ----------------
def fig5_sigma_sweep():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    writers = ["Joyce", "Woolf", "Proust"]
    strategies = ["none", "threshold", "learned"]
    sigmas = sorted(df["sigma"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, ylabel, ylim in [
        (axes[0], "collapse_rate", "collapse rate", (0, 1.05)),
        (axes[1], "max_dev", "max deviation", (0, 2.5)),
    ]:
        for strat in strategies:
            ys = []
            for w in writers:
                row = []
                for s in sigmas:
                    v = df[(df["writer"] == w) & (df["sigma"] == s) &
                           (df["strategy"] == strat)][metric]
                    row.append(v.mean())
                ys.append(row)
            for i, w in enumerate(writers):
                ax.plot(sigmas, ys[i],
                        marker="o",
                        color=STRATEGY_COLOR[strat],
                        ls="-" if strat != "none" else "--",
                        alpha=0.85 if i == 0 else 0.55,
                        lw=1.6 if i == 0 else 1.1)
        # Build legend handles
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color=STRATEGY_COLOR[s], ls="--" if s == "none" else "-",
                   lw=1.6, label=STRATEGY_LABEL[s])
            for s in strategies
        ]
        ax.set_xscale("log")
        ax.set_xticks(sigmas)
        ax.set_xticklabels([str(s) for s in sigmas])
        ax.set_xlabel("Wiener noise sigma (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)
        ax.set_title(ylabel)
        ax.legend(handles=handles, fontsize=8, loc="best")
    fig.suptitle("Fig 5: Strategy comparison across noise levels (mean of 3 writers)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, "fig5_sigma_sweep.png"), dpi=140)
    plt.close(fig)


# ---------------- fig 6: per-writer indicators ----------------
def fig6_indicators():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    sub = df[df["sigma"] == 0.5]
    writers = ["Joyce", "Woolf", "Proust"]
    strategies = ["none", "threshold", "learned"]
    metrics = ["consistency", "stability", "coherence", "accuracy", "collapse_rate"]
    n_metrics = len(metrics)
    n_strats = len(strategies)
    x = np.arange(n_metrics)
    width = 0.25
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    for ax, w in zip(axes, writers):
        for i, strat in enumerate(strategies):
            means = [sub[(sub["writer"] == w) & (sub["strategy"] == strat)]
                     [m].mean() for m in metrics]
            sems = [sub[(sub["writer"] == w) & (sub["strategy"] == strat)]
                    [m].std() / np.sqrt(5) for m in metrics]
            ax.bar(x + (i - 1) * width, means, width, yerr=sems,
                   color=STRATEGY_COLOR[strat], label=STRATEGY_LABEL[strat],
                   capsize=2, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20, ha="right", fontsize=9)
        ax.set_title(w)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("indicator value")
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Fig 6: 4 indicators + collapse rate by writer and strategy (sigma=0.5)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, "fig6_indicators.png"), dpi=140)
    plt.close(fig)


def main():
    print("Generating figures...")
    fig1_trajectories()
    print("  fig1_trajectories.png")
    fig2_collapse_rate()
    print("  fig2_collapse_rate.png")
    fig3_event_dur()
    print("  fig3_event_dur.png")
    fig4_effect_size()
    print("  fig4_effect_size.png")
    fig5_sigma_sweep()
    print("  fig5_sigma_sweep.png")
    fig6_indicators()
    print("  fig6_indicators.png")
    print("Done.")


if __name__ == "__main__":
    main()
