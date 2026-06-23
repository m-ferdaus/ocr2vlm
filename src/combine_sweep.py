#!/usr/bin/env python
"""Exp C figure: conflict-rate sweep -- overall accuracy and accuracy on the
conflicting subset, vs the narrative-photo conflict rate (mean over both domains)."""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "out"
MODELS = ["Early", "Intermediate", "Late/Evidential"]
SHORT = {"Early": "Early", "Intermediate": "Intermed.", "Late/Evidential": "Late/Evid."}
STY = {"Early": ("o", "-"), "Intermediate": ("s", "--"), "Late/Evidential": ("^", "-.")}
GREY = {"Early": "0.62", "Intermediate": "0.38", "Late/Evidential": "0.0"}

conf = json.load(open(glob.glob(str(OUT / "expC_conflict_*.json"))[0]))
grid = conf["grid"]; doms = list(conf["domains"].keys())
def avg(rate, m, metric):
    vals = [conf["domains"][d][f"{rate:.2f}"][m][metric]["mean"] for d in doms]
    vals = [v for v in vals if v == v]                          # drop NaN (rate 0 conflict subset)
    return np.mean(vals) if vals else np.nan

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight"})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))

# (a) overall accuracy vs conflict rate
for m in MODELS:
    ax[0].plot([100 * r for r in grid], [avg(r, m, "full_acc") for r in grid],
               marker=STY[m][0], ls=STY[m][1], color=GREY[m], ms=4, label=SHORT[m])
ax[0].set_xlabel("narrative$-$photo conflict rate (%)"); ax[0].set_ylabel("overall test accuracy")
ax[0].set_title("(a) Overall accuracy vs. conflict"); ax[0].legend(fontsize=6.8, loc="lower left")

# (b) accuracy on the conflicting subset vs conflict rate (rate>0)
rg = [r for r in grid if r > 0]
for m in MODELS:
    ax[1].plot([100 * r for r in rg], [avg(r, m, "acc_on_conflict") for r in rg],
               marker=STY[m][0], ls=STY[m][1], color=GREY[m], ms=4, label=SHORT[m])
ax[1].set_xlabel("narrative$-$photo conflict rate (%)"); ax[1].set_ylabel("accuracy on conflicting claims")
ax[1].set_title("(b) Accuracy on conflicting claims"); ax[1].legend(fontsize=6.8, loc="upper left")

fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_sweep.{ext}")
print("wrote", OUT / "fig_sweep.pdf")

print("\n== conflict sweep (mean over domains) ==")
print("rate:        " + " ".join(f"{100*r:4.0f}%" for r in grid))
for metric in ["full_acc", "acc_on_conflict"]:
    print(f"-- {metric} --")
    for m in MODELS:
        print(f"  {m:16s} " + " ".join(f"{avg(r,m,metric):5.3f}" for r in grid))
