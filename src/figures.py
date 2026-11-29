"""Wykresy do sprawozdania (results/*.png) na podstawie plików CSV z results/."""
import math

import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
LANG = {"en": "angielski (Sherlock Holmes)", "pl": "polski (Lalka)"}


def perplexity_fig():
    df = pd.read_csv(RESULTS / "perplexity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, lang in zip(axes, ("en", "pl")):
        d = df[df.language == lang]
        for method, color, label in (("laplace", ORANGE, "Laplace"), ("kn", BLUE, "Kneser-Ney"), ("mle", AQUA, "MLE")):
            m = d[d.method == method].sort_values("n")
            fin = m[m.perplexity.apply(math.isfinite)]
            ax.plot(fin.n, fin.perplexity, color=color, lw=2, marker="o", ms=6, label=label)
            for _, r in m[~m.perplexity.apply(math.isfinite)].iterrows():
                ax.annotate(f"MLE = ∞\n({r.zero_prob_pct:.0f}% tok. P=0)", (r.n, 1e4 * 0.55), ha="center", fontsize=8, color=INK2)
            if len(fin):
                last = fin.iloc[-1]
                ax.annotate(label, (last.n, last.perplexity), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(40, 1e4)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.7, 4.8)
        ax.set_xlabel("n")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(LANG[lang], fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("perplexity (skala log.)")
    axes[1].legend(frameon=False, loc="center right", fontsize=8)
    fig.suptitle("Perplexity na ostatnich 10% tekstu (trening: pierwsze 90%)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "perplexity.png", dpi=160)


def copied_fig():
    df = pd.read_csv(RESULTS / "level3_copied.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for lang, color in (("en", BLUE), ("pl", ORANGE)):
        d = df[(df.language == lang) & (df.n == 3)].sort_values("train_fraction")
        ax.plot(d.train_fraction, 100 * d.copied_5grams_train_mean10, color=color, lw=2, marker="o", ms=6, label=LANG[lang])
        last = d.iloc[-1]
        ax.annotate(lang.upper(), (last.train_fraction, 100 * last.copied_5grams_train_mean10), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_xticks([10, 50, 80, 100])
    ax.set_xlabel("część książki użyta do treningu [%]")
    ax.set_ylabel("skopiowane 5-gramy [%]")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("MLE, n = 3: 5-gramy wygenerowanego tekstu obecne w danych treningowych\n"
                 "(średnia z 10 próbek po 100 słów)", fontsize=10, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "copied_vs_fraction.png", dpi=160)


if __name__ == "__main__":
    perplexity_fig()
    copied_fig()
