#!/usr/bin/env python3
"""Figures for the README: accuracy vs number of findings, and the confusion matrix."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, ACC, WARM, MUTED = "#0d1b2a", "#0f6b6b", "#b4530a", "#6b7c8f"


def curve_chart(m, path):
    ks = [1, 2, 3, 5, 8, 12, 20]
    new1 = [m["by_findings"][str(k)]["top1"] * 100 for k in ks]
    new3 = [m["by_findings"][str(k)]["top3"] * 100 for k in ks]
    old1 = [m["v1"]["by_findings"][str(k)]["top1"] * 100 for k in ks]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    ax.plot(ks, new3, "o-", color="#7fb3b3", lw=2, label="new, top-3")
    ax.plot(ks, new1, "o-", color=ACC, lw=2.6, label="new, top-1")
    ax.plot(ks, old1, "s--", color=WARM, lw=1.8, label="v1 logistic, top-1")
    ax.fill_between(ks, old1, new1, color=ACC, alpha=.09)
    for k, o, n in zip(ks[:5], old1[:5], new1[:5]):
        if n - o > 1:
            ax.annotate(f"+{n-o:.1f}", xy=(k, (n + o) / 2), fontsize=8.5, color=ACC,
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.8))
    ax.set_xlabel("number of findings available")
    ax.set_ylabel("correct (%)")
    ax.set_title("Held-out test split, by how much of the picture is known", color=INK)
    ax.set_ylim(0, 102)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.grid(alpha=.25)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.annotate("synthetic data: real-world accuracy will be lower",
                xy=(1, 4), fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    print("wrote", path)


def confusion_chart(path, cm, names, top=20):
    keep = np.argsort(-cm.sum(1))[:top]
    sub = cm[np.ix_(keep, keep)].astype(float)
    sub = sub / np.clip(sub.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(8.8, 7.4), dpi=160)
    im = ax.imshow(sub, cmap="BuGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(keep)), [names[i] for i in keep], rotation=90, fontsize=7)
    ax.set_yticks(range(len(keep)), [names[i] for i in keep], fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix, {top} most common conditions (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout()
    fig.savefig(path)
    print("wrote", path)


if __name__ == "__main__":
    m = json.load(open("reports/metrics.json"))
    curve_chart(m, "reports/accuracy_by_findings.png")
    cm = np.load("reports/confusion_matrix.npy")
    order = [c["name"] for c in json.load(open("data/feature_names.json"))["conditions"]]
    confusion_chart("reports/confusion_matrix.png", cm, order)
