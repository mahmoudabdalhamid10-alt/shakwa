#!/usr/bin/env python3
"""Figures for the README: accuracy vs number of findings, and the confusion matrix."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def curve_chart(metrics, path):
    c = metrics["by_findings"]
    ks = sorted(int(k) for k in c)
    top1 = [c[str(k)]["top1"] * 100 for k in ks]
    top3 = [c[str(k)]["top3"] * 100 for k in ks]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.plot(ks, top3, "o-", color="#7fb3b3", lw=2, label="top-3")
    ax.plot(ks, top1, "o-", color="#0f6b6b", lw=2.4, label="top-1")
    ax.axhline(metrics["full"]["top1"] * 100, ls=":", color="#c2410c", lw=1.4,
               label="all findings known")
    ax.set_xlabel("number of findings available")
    ax.set_ylabel("correct (%)")
    ax.set_title("Accuracy on the held-out test split, by how much is known")
    ax.set_ylim(0, 102)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, loc="lower right")
    ax.annotate("synthetic data: real-world accuracy will be lower",
                xy=(1, 6), fontsize=8, color="#5b6b7c")
    fig.tight_layout()
    fig.savefig(path)
    print("wrote", path)


def confusion_chart(path, cm, names, top=20):
    keep = np.argsort(-cm.sum(1))[:top]
    sub = cm[np.ix_(keep, keep)].astype(float)
    sub = sub / np.clip(sub.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=150)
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
    names = [c["name"] for c in json.load(open("artifacts/model_meta.json"))["conditions"]]
    confusion_chart("reports/confusion_matrix.png", cm, names)
