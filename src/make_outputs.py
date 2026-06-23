#!/usr/bin/env python
"""Two-domain results.json -> publication figure (2x3) + combined LaTeX table."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / "out"
R = json.load(open(OUT / "results.json"))
DOMS = list(R["domains"].keys())
DOM_LABEL = {"vehicle": "Auto claims", "property": "Property claims"}
MODELS = ["Early", "Intermediate", "Late/Evidential"]
SHORT = {"Early": "Early", "Intermediate": "Intermed.", "Late/Evidential": "Late/Evid."}
STY = {"Early": ("o", "-"), "Intermediate": ("s", "--"), "Late/Evidential": ("^", "-.")}
GREY = {"Early": "0.62", "Intermediate": "0.38", "Late/Evidential": "0.0"}
def A(dom): return R["domains"][dom]["agg"]
def mean(dom, m, k): return A(dom)[m][k]["mean"]
def std(dom, m, k):  return A(dom)[m][k]["std"]

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
nrows = len(DOMS)
fig, ax = plt.subplots(nrows, 3, figsize=(11, 3.15 * nrows), squeeze=False)
w = 0.26

for r, dom in enumerate(DOMS):
    curves = R["domains"][dom]["curves"]
    # (a) calibration: ECE raw vs temperature-scaled, per model
    xm = np.arange(len(MODELS))
    raw = [mean(dom, m, "full_ece") for m in MODELS]
    cal = [mean(dom, m, "full_ece_cal") for m in MODELS]
    ax[r, 0].bar(xm - w/2, raw, w, color="0.7", edgecolor="k", lw=0.5, label="raw")
    ax[r, 0].bar(xm + w/2, cal, w, color="0.15", edgecolor="k", lw=0.5, label="temp-scaled")
    ax[r, 0].set_xticks(xm); ax[r, 0].set_xticklabels([SHORT[m] for m in MODELS], fontsize=7)
    ax[r, 0].set_ylabel("ECE  (lower better)"); ax[r, 0].legend(fontsize=6.5, loc="upper left")
    ax[r, 0].set_title(f"({chr(97+3*r)}) {DOM_LABEL[dom]}: calibration")

    # (b) missing-modality robustness (accuracy)
    scen = ["full_acc", "no_img_acc", "no_txt_acc", "no_tab_acc"]
    labs = ["full", "$-$photo", "$-$doc", "$-$tab."]
    xb = np.arange(len(scen))
    for j, m in enumerate(MODELS):
        ax[r, 1].bar(xb + (j - 1) * w, [mean(dom, m, s) for s in scen], w,
                     yerr=[std(dom, m, s) for s in scen], capsize=2,
                     color=GREY[m], edgecolor="k", lw=0.5, label=SHORT[m], error_kw=dict(lw=0.7))
    ax[r, 1].set_xticks(xb); ax[r, 1].set_xticklabels(labs, fontsize=8)
    ax[r, 1].set_ylabel("test accuracy"); ax[r, 1].set_ylim(0.45, 1.0)
    ax[r, 1].legend(fontsize=6.5, loc="lower left", ncol=1)
    ax[r, 1].set_title(f"({chr(98+3*r)}) {DOM_LABEL[dom]}: missing modality")

    # (c) risk-coverage
    for m in MODELS:
        rc = curves[m]["rc"]
        ax[r, 2].plot(rc["cov"], rc["acc"], marker=STY[m][0], ls=STY[m][1], color=GREY[m], ms=3, label=SHORT[m])
    ax[r, 2].set_xlabel("coverage"); ax[r, 2].set_ylabel("selective accuracy")
    ax[r, 2].legend(fontsize=6.5, loc="lower left")
    ax[r, 2].set_title(f"({chr(99+3*r)}) {DOM_LABEL[dom]}: abstention")

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_empirical.{ext}")
print("wrote", OUT / "fig_empirical.pdf")

# ---- combined LaTeX table -------------------------------------------------
def ms(dom, m, k, d=3): return f"{mean(dom,m,k):.{d}f}\\,$\\pm$\\,{std(dom,m,k):.{d}f}"
DOM_HDR = {"vehicle": "Auto claims", "property": "Property claims"}
def cer(dom): return R["domains"][dom]["cer"]["mean"]
def clean_delta(dom):  # mean |OCR - clean| full accuracy over paradigms
    ac = R["domains"][dom]["agg"]; cl = R["domains"][dom]["agg_clean"]
    return float(np.mean([abs(ac[m]["full_acc"]["mean"] - cl[m]["full_acc"]["mean"]) for m in MODELS]))
blocks = []
for dom in DOMS:
    n = R["domains"][dom]["meta"]["n_total"]
    rows = [f"\\multicolumn{{7}}{{l}}{{\\textit{{{DOM_HDR[dom]}}}~({n} photos; OCR mean CER {cer(dom)*100:.1f}\\%)}} \\\\[1pt]"]
    for m in MODELS:
        rows.append(f"\\quad {m} & {ms(dom,m,'full_acc')} & {ms(dom,m,'full_ece')} & {ms(dom,m,'full_ece_cal')} & "
                    f"{ms(dom,m,'worst_missing')} & {ms(dom,m,'acc_on_conflict')} & {ms(dom,m,'sel_acc@0.8')} \\\\")
    blocks.append("\n".join(rows))
body = "\n\\midrule\n".join(blocks)
abl = max(clean_delta("vehicle"), clean_delta("property")) if set(DOMS) == {"vehicle", "property"} else 0.0
tex = r"""\begin{table*}[!t]
\centering
\setlength{\tabcolsep}{5pt}
\caption{Empirical comparison of the three fusion paradigms on \emph{two} real
insurance image domains, each coupled with a \emph{document} modality (a
First-Notice-of-Loss form rendered from the loss narrative, degraded, and read back
by an OCR engine) and tabular policy/loss fields, conditioned on the real
image-derived severity, with $\sim$20\%% of narratives in conflict with the photo.
Frozen ResNet-18/MiniLM encoders, identical MLP capacity; mean $\pm$ s.d.\ over five
seeds. \textbf{Acc.}\ and \textbf{ECE} are at full modality (\textbf{ECE$_{\text{ts}}$}
after temperature scaling fit on validation); \textbf{worst} is the lowest accuracy
under any single dropped modality (photo, document, or tabular);
\textbf{Acc$_{\text{conf}}$} is accuracy on the conflicting-evidence subset;
\textbf{Sel@.8} is selective accuracy at 80\%% coverage. Substituting clean text for
the OCR'd document shifts accuracy by at most %.3f on average, so parsing is not the
bottleneck; the paradigms separate on robustness, conflict handling, and calibration.}
\label{tab:empirical}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l c c c c c c}
\toprule
\textbf{Fusion paradigm} & \textbf{Acc.}$\uparrow$ & \textbf{ECE}$\downarrow$ & \textbf{ECE$_{\text{ts}}$}$\downarrow$ & \textbf{worst}$\uparrow$ & \textbf{Acc$_{\text{conf}}$}$\uparrow$ & \textbf{Sel@.8}$\uparrow$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table*}""" % (abl, body)
open(OUT / "table_empirical.tex", "w").write(tex)
print("wrote", OUT / "table_empirical.tex")

# ---- console summary ------------------------------------------------------
for dom in DOMS:
    print(f"\n== {dom} ==")
    for m in MODELS:
        print(f"  {m:16s} acc={mean(dom,m,'full_acc'):.3f} ECE {mean(dom,m,'full_ece'):.3f}->"
              f"{mean(dom,m,'full_ece_cal'):.3f} worst={mean(dom,m,'worst_missing'):.3f} "
              f"conf={mean(dom,m,'acc_on_conflict'):.3f} sel@.8={mean(dom,m,'sel_acc@0.8'):.3f}")
