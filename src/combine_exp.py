#!/usr/bin/env python
"""Combine Exp A (OCR spectrum) + Exp B (encoders) results into a figure + table."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "out"
MODELS = ["Early", "Intermediate", "Late/Evidential"]
SHORT = {"Early": "Early", "Intermediate": "Intermed.", "Late/Evidential": "Late/Evid."}
GREY = {"Early": "0.62", "Intermediate": "0.38", "Late/Evidential": "0.0"}
DOMS = ["vehicle", "property"]

def load(prefix, keys):
    out = {}
    for k in keys:
        f = OUT / f"{prefix}_{k}.json"
        if f.exists(): out[k] = json.load(open(f))
    return out

ENG_LABEL = {"easyocr": "EasyOCR\n(CNN)", "doctr": "docTR\n(deep)", "gotocr": "GOT-OCR2\n(VLM)"}
ENC_LABEL = {"resnet": "ResNet-18", "clip": "CLIP-L", "siglip": "SigLIP", "dino": "DINOv2"}

expA = load("expA", ["easyocr", "doctr", "gotocr"])
expB = load("expB", ["resnet", "clip", "siglip", "dino"])

def A_cer(eng):  return np.mean([expA[eng]["domains"][d]["cer"]["mean"] for d in DOMS])
def A_acc(eng, model): return np.mean([expA[eng]["domains"][d]["agg"][model]["full_acc"]["mean"] for d in DOMS])
def B(enc, dom, model, metric): return expB[enc]["domains"][dom]["agg"][model][metric]["mean"]

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight"})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))

# (a) Exp A: OCR engine spectrum -- CER (bars) vs downstream accuracy (lines)
engs = [e for e in ["easyocr", "doctr", "gotocr"] if e in expA]
if engs:
    engs = sorted(engs, key=A_cer, reverse=True)            # high CER -> low CER (the spectrum)
    x = np.arange(len(engs))
    ax[0].bar(x, [A_cer(e) * 100 for e in engs], 0.5, color="0.8", edgecolor="k", lw=0.5, label="CER (%)")
    ax[0].set_ylabel("OCR CER (%)"); ax[0].set_ylim(0, max(6, max(A_cer(e)*100 for e in engs) * 1.3))
    ax[0].set_xticks(x); ax[0].set_xticklabels([ENG_LABEL.get(e, e) for e in engs], fontsize=7.5)
    ax2 = ax[0].twinx()
    for m in MODELS:
        ax2.plot(x, [A_acc(e, m) for e in engs], marker="o", ms=4, color=GREY[m], label=SHORT[m])
    ax2.set_ylabel("downstream accuracy"); ax2.set_ylim(0.5, 1.0); ax2.grid(False)
    ax[0].set_title("(a) OCR$\\rightarrow$VLM parsing spectrum")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=6.3, loc="lower left", ncol=2)

# (b) Exp B: encoders -- conflict accuracy per paradigm (auto domain)
encs = [e for e in ["resnet", "clip", "siglip", "dino"] if e in expB]
if encs:
    xb = np.arange(len(encs)); w = 0.26
    for j, m in enumerate(MODELS):
        ax[1].bar(xb + (j - 1) * w, [B(e, "vehicle", m, "acc_on_conflict") for e in encs], w,
                  yerr=[expB[e]["domains"]["vehicle"]["agg"][m]["acc_on_conflict"]["std"] for e in encs],
                  capsize=2, color=GREY[m], edgecolor="k", lw=0.5, label=SHORT[m], error_kw=dict(lw=0.7))
    ax[1].set_xticks(xb); ax[1].set_xticklabels([ENC_LABEL.get(e, e) for e in encs], fontsize=8)
    ax[1].set_ylabel("accuracy on conflicting claims"); ax[1].set_ylim(0, 1.0)
    ax[1].set_title("(b) Encoder robustness (auto domain)")
    ax[1].legend(fontsize=6.5, loc="upper left")

fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_exp.{ext}")
print("wrote", OUT / "fig_exp.pdf")

# ---- LaTeX table ----------------------------------------------------------
def ms(v, s, d=3): return f"{v:.{d}f}\\,$\\pm$\\,{s:.{d}f}"
rowsA = []
for e in engs:
    cer = A_cer(e) * 100
    accs = " & ".join(f"{A_acc(e, m):.3f}" for m in MODELS)
    rowsA.append(f"\\quad {ENG_LABEL.get(e,e).replace(chr(10),' ')} & {cer:.1f} & {accs} \\\\")
rowsB = []
for e in encs:
    d = "vehicle"
    cells = " & ".join(f"{B(e,d,m,'full_acc'):.3f}/{B(e,d,m,'acc_on_conflict'):.3f}" for m in MODELS)
    rowsB.append(f"\\quad {ENC_LABEL.get(e,e)} & & {cells} \\\\")

cer_lo, cer_hi = min(A_cer(e) for e in engs) * 100, max(A_cer(e) for e in engs) * 100
acc_spread = max(abs(A_acc(e, m) - A_acc(f, m)) for m in MODELS for e in engs for f in engs)
tex = r"""\begin{table}[!t]
\centering\setlength{\tabcolsep}{4pt}
\caption{\textbf{Top (Exp.~A): OCR parsing spectrum.} Mean CER (over both domains)
and downstream full-modality accuracy of each fusion paradigm when the document is
read by three engines spanning CER __CERLO__--__CERHI__\%. Across this range the
decision accuracy moves by at most __ACCSPREAD__, so parsing quality is not the
binding factor. \textbf{Bottom (Exp.~B): foundation encoders.} Full accuracy /
accuracy-on-conflict (auto domain) when ResNet-18 is replaced by CLIP, SigLIP, or
DINOv2 (MPNet text). Stronger encoders raise absolute accuracy but do not change the
ordering: late/evidential fusion stays best on conflicting evidence.}
\label{tab:exp}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{l c c c c}
\toprule
\multicolumn{5}{l}{\textit{Exp.~A -- OCR engine} \quad (CER, then accuracy per paradigm)} \\
\textbf{Engine} & \textbf{CER\%} & \textbf{Early} & \textbf{Interm.} & \textbf{Late/Ev.} \\
\midrule
__ROWSA__
\midrule
\multicolumn{5}{l}{\textit{Exp.~B -- image encoder} \quad (full acc.\,/\,conflict acc., auto)} \\
\textbf{Encoder} & & \textbf{Early} & \textbf{Interm.} & \textbf{Late/Ev.} \\
\midrule
__ROWSB__
\bottomrule
\end{tabular}}
\end{table}"""
tex = (tex.replace("__ROWSA__", "\n".join(rowsA)).replace("__ROWSB__", "\n".join(rowsB))
          .replace("__CERLO__", f"{cer_lo:.1f}").replace("__CERHI__", f"{cer_hi:.1f}")
          .replace("__ACCSPREAD__", f"{acc_spread:.3f}"))
open(OUT / "table_exp.tex", "w").write(tex)
print("wrote", OUT / "table_exp.tex")

# ---- console summary ------------------------------------------------------
print("\n== Exp A (OCR spectrum) ==")
for e in engs:
    print(f"  {e:8s} CER={A_cer(e)*100:4.1f}%  " + " ".join(f"{m.split('/')[0]}={A_acc(e,m):.3f}" for m in MODELS))
print("== Exp B (encoders, auto domain: full/conflict) ==")
for e in encs:
    print(f"  {e:8s} " + " ".join(f"{m.split('/')[0]}={B(e,'vehicle',m,'full_acc'):.3f}/{B(e,'vehicle',m,'acc_on_conflict'):.3f}" for m in MODELS))
