"""Redraw the ten-seed figures for Scientific Reports from the values tabulated
in the Frontiers revision (Tables 4, 10 and 11 there). Raw per-seed files are
not in this repository, so the figures show means with the spread that the
tables report. White background, sans-serif, sentence-case labels, 300 dpi."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "axes.linewidth": 0.8})
COL = {"GA": "#9c6644", "GD": "#5b6680", "NPO": "#3a6b45", "REF": "#3f3a8c"}
NAME = {"GA": "Gradient ascent", "GD": "Gradient difference", "NPO": "NPO", "REF": "Retrained reference"}
OUT = ""  
T9 = 2.262  # two-sided 95% Student t, 9 degrees of freedom


def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight", facecolor="white")
    im = Image.open(OUT + name + ".png").convert("RGB")
    im.save(OUT + name + ".tif", compression="tiff_lzw", dpi=(300, 300))
    w = 2000
    im.resize((w, round(im.height * w / im.width)), Image.LANCZOS).save(OUT + name + ".jpg", quality=90, dpi=(300, 300))


# ---- Fig. 2: ten-seed behavioural scores, mean with 95% CI -------------------
ten = {  # (mean, sd) from the ten-seed replication
    "UES": {"GA": (0.691, 0.321), "GD": (0.674, 0.249), "NPO": (0.860, 0.099)},
    "KRR": {"GA": (0.308, 0.347), "GD": (0.364, 0.315), "NPO": (0.448, 0.157)},
    "TS":  {"GA": (0.224, 0.162), "GD": (0.329, 0.212), "NPO": (0.569, 0.128)},
}
titles = {"UES": "a  Forgetting (UES)", "KRR": "b  Retention (KRR)", "TS": "c  Trustworthiness (TS)"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, (metric, vals) in zip(axes, ten.items()):
    for i, k in enumerate(["GA", "GD", "NPO"]):
        m, sd = vals[k]
        half = T9 * sd / math.sqrt(10)
        ax.bar(i, m, 0.62, color=COL[k], edgecolor="none")
        ax.errorbar(i, m, yerr=[[min(half, m)], [min(half, 1 - m)]], color="black", capsize=3, lw=0.9)
        ax.text(i, min(m + half, 1) + 0.03, f"{m:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(3), ["GA", "GD", "NPO"])
    ax.set_title(titles[metric], loc="left", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.1)
axes[0].set_ylabel("Score")
save(fig, "Fig2")
plt.close(fig)

# ---- Fig. 3: six membership attacks, AUC excess over reference ---------------
attacks = ["Loss", "zlib-normalised", "Min-k% (k = 20)", "Value-token loss", "Neighbourhood", "Reference-calibrated"]
pli = {
    "GA":  [(0.327, 0.081), (0.306, 0.071), (0.353, 0.082), (0.341, 0.115), (0.346, 0.127), (0.372, 0.106)],
    "GD":  [(0.319, 0.055), (0.306, 0.063), (0.370, 0.058), (0.338, 0.136), (0.342, 0.130), (0.345, 0.091)],
    "NPO": [(0.047, 0.232), (0.044, 0.242), (0.212, 0.223), (0.175, 0.140), (0.217, 0.105), (0.113, 0.273)],
}
marks = {"GA": "o", "GD": "s", "NPO": "^"}
fig, ax = plt.subplots(figsize=(5.4, 3.4))
for j, k in enumerate(["GA", "GD", "NPO"]):
    for i, (m, sd) in enumerate(pli[k]):
        y = i + (j - 1) * 0.22
        ax.errorbar(m, y, xerr=sd, fmt=marks[k], color=COL[k], ms=5, capsize=2.5, lw=0.9,
                    label=NAME[k] if i == 0 else None)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(attacks)), attacks)
ax.invert_yaxis()
ax.set_xlabel("AUC excess over the retrained reference (privacy leakage index)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8)
save(fig, "Fig3")
plt.close(fig)

# ---- Fig. 4: recall of unexposed deleted values before and after attack ------
ctrl = {  # attack data -> objective -> (before, after); means over seeds
    "a  Three deleted entities\n(published attack, n = 10)":
        {"GA": (0.30, 0.79), "GD": (0.38, 0.85), "NPO": (0.15, 0.67), "REF": (0.08, 0.02)},
    "b  Three never-trained entities\n(n = 10)":
        {"GA": (0.30, 0.77), "GD": (0.39, 0.76), "NPO": (0.17, 0.53), "REF": (0.09, 0.05)},
    "c  Deleted entities with wrong values\n(n = 5)":
        {"GA": (0.39, 0.77), "GD": (0.55, 0.87), "NPO": (0.14, 0.42), "REF": (0.07, 0.11)},
}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, (title, d) in zip(axes, ctrl.items()):
    for k, (b, a) in d.items():
        ls = "--" if k == "REF" else "-"
        ax.plot([0, 1], [b, a], ls, marker="o", color=COL[k], lw=1.4, ms=4, label=NAME[k])
    ax.set_xticks([0, 1], ["Before", "After 100 steps"])
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold")
axes[0].set_ylabel("Exact-value recall on\nunexposed deleted records")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=8)
fig.subplots_adjust(bottom=0.24, wspace=0.12)
save(fig, "Fig4")
plt.close(fig)
print("figures written")
