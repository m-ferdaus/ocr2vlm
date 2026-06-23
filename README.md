# From OCR to Vision-Language Models: Trustworthy Multimodal Document AI in Insurance

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and data for the empirical study in the survey **“From OCR to Vision-Language
Models: A Survey of Trustworthy Multimodal Document AI in Insurance”** (submitted to
*Information Fusion*, Elsevier).

The survey reframes document AI in insurance as a **multimodal information-fusion**
problem and argues that page-level transcription (parsing) is largely solved, while
**calibrated, robust, and auditable fusion** for downstream decisions is not. This
repository contains a small, fully reproducible study that supports that claim end to
end — from a document image, through OCR, to a fused claim decision.

---

## Key findings

* **Parsing is not the bottleneck.** Reading the same claim form with three OCR engines
  spanning a 29× character-error-rate range (docTR 0.4% → EasyOCR 4.5% → GOT-OCR 2.0
  11.6%) changes the downstream decision accuracy by **≤ 1.5 points**.
* **The fusion paradigm decides the trust properties.** Across two real insurance image
  domains, **late/evidential fusion** is the most robust to missing modalities, the best
  on conflicting evidence, and the best at conflict-aware abstention.
* **The ordering is encoder-agnostic.** Replacing ResNet-18 with CLIP, SigLIP, or DINOv2
  raises absolute accuracy but leaves the paradigm ordering unchanged.
* **It holds under stress.** As the narrative–photo conflict rate rises from 0 → 40%,
  late/evidential fusion degrades the least and its lead widens.

<p align="center">
  <img src="results/figures/fig_empirical.png" width="85%"><br>
  <em>Three fusion paradigms on two real insurance image domains (auto + property).</em>
</p>

---

## What the study does

Each synthetic “claim” couples three modalities and is fused to predict loss severity:

| Modality | Source |
| --- | --- |
| **Photograph** | a real damage image (auto or property), encoded with a frozen vision model |
| **Document** | a First-Notice-of-Loss form rendered from the loss narrative, **scan-degraded, and read back by a real OCR engine**, then embedded |
| **Tabular** | structured policy/loss fields generated from the (real, image-derived) severity |

Three fusion heads of identical capacity are compared: **early** (concatenation),
**intermediate** (attention), and **late/evidential** (per-modality Dirichlet heads
combined by Dempster’s rule). Metrics: accuracy, expected calibration error (raw and
temperature-scaled), missing-modality robustness, accuracy on conflicting claims, and
selective accuracy.

| Experiment | Script | Question |
| --- | --- | --- |
| Main study | `src/run_study.py` | how do the three paradigms compare on the full pipeline? |
| **A** – OCR spectrum | `src/exp_ocr.py` | does the OCR engine (EasyOCR / docTR / GOT-OCR 2.0) change the decision? |
| **B** – Encoders | `src/exp_enc.py` | do the trade-offs hold with CLIP / SigLIP / DINOv2 + MPNet? |
| **C** – Stress sweeps | `src/exp_sweep.py` | how does each paradigm behave as conflict / scan degradation grows? |

---

## Repository structure

```
insurance-document-fusion/
├── src/                      # all Python (paths are resolved relative to each script)
│   ├── run_study.py          # main study: encode → fuse → evaluate (3 paradigms)
│   ├── forms.py              # FNOL-form renderer, scan degradation, OCR wrapper, CER
│   ├── exp_ocr.py            # Exp A: OCR→VLM parsing spectrum
│   ├── exp_enc.py            # Exp B: foundation-model encoders
│   ├── exp_sweep.py          # Exp C: conflict-rate / degradation sweeps
│   ├── make_outputs.py       # main-study figure + table
│   ├── combine_exp.py        # Exp A/B figure + table
│   ├── combine_sweep.py      # Exp C figure
│   ├── prefetch.py           # download main-study assets (run where there is internet)
│   ├── prefetch_exp.py       # download Exp A/B models
│   └── smoke_test.py         # CPU sanity check of the fusion heads / losses
├── slurm/experiment.sbatch   # SLURM template (one GPU per job)
├── scripts/reproduce_figures.sh
├── results/                  # released metrics (JSON) + figures (no GPU needed to re-plot)
├── data/
│   ├── README.md             # datasets + the constructed-modality recipe
│   └── samples/              # example rendered FNOL forms (clean + degraded) + a claims CSV
├── requirements.txt
├── LICENSE
└── CITATION.cff
```

---

## Installation

```bash
git clone <your-fork-url> insurance-document-fusion
cd insurance-document-fusion
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# GPU (recommended) — install the CUDA build of PyTorch first:
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# CPU-only alternative:
# pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Tested with Python 3.10–3.12, PyTorch 2.6, transformers 5.12 on an NVIDIA H100.

---

## Quickstart

```bash
# 1. Download the image datasets + models (needs internet; caches under src/)
python src/prefetch.py        # main study (car-damage dataset, ResNet-18, MiniLM)
python src/prefetch_exp.py    # experiment models (GOT-OCR 2.0, CLIP, SigLIP, DINOv2, MPNet)

# 2. Run the main study and build its figure + table
python src/run_study.py --device cuda --seeds 5
python src/make_outputs.py

# 3. Robustness experiments
python src/exp_ocr.py   --engines easyocr doctr gotocr           # Exp A
python src/exp_enc.py   --img resnet clip siglip dino --text mpnet  # Exp B
python src/exp_sweep.py --sweep conflict                          # Exp C
python src/combine_exp.py && python src/combine_sweep.py          # figures
```

Outputs (JSON metrics + figures/tables) are written to `src/out/`.

### Reproduce the paper figures without a GPU

```bash
bash scripts/reproduce_figures.sh   # re-plots from the released results/ JSONs
```

### On an HPC cluster (SLURM)

Models must be cached on a node with internet first (run the `prefetch` scripts on the
login node); compute nodes then run offline. One GPU per job:

```bash
sbatch slurm/experiment.sbatch src/run_study.py --device cuda
sbatch slurm/experiment.sbatch src/exp_ocr.py --engines gotocr
```

---

## Datasets

The **photographs** are public Hugging Face datasets, fetched automatically by the code:

* Auto claims — [`SaiVaibhavS/comprehensive-car-damage`](https://huggingface.co/datasets/SaiVaibhavS/comprehensive-car-damage) (2,300 images)
* Property claims — [`Andresckamilo/building-damage-assessment-ingv`](https://huggingface.co/datasets/Andresckamilo/building-damage-assessment-ingv) (638 images)

The **document** and **tabular** modalities are generated deterministically (fixed seed)
from the real, image-derived severity; see [`data/README.md`](data/README.md). Example
rendered forms and a preview of the constructed claims are in
[`data/samples/`](data/samples/). The image datasets are redistributed only by reference,
under their original licenses on the Hugging Face Hub.

<p align="center">
  <img src="data/samples/fnol_severe_degraded.png" width="38%">
  &nbsp;&nbsp;
  <img src="results/figures/fig_sweep.png" width="55%"><br>
  <em>Left: a scan-degraded FNOL form (the document modality). Right: the conflict-rate sweep.</em>
</p>

---

## Citation

If you use this code or data, please cite the paper:

```bibtex
@article{masum2026ocr2vlm,
  title   = {From {OCR} to Vision-Language Models: A Survey of Trustworthy
             Multimodal Document {AI} in Insurance},
  author  = {Masum, Maidul Hasan and Ferdaus, Md Meftahul and
             Showmik, Shakib Sahariar and Alam, A K M Shafin and
             Ahmed, Iftekhar Uddin},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## License

Released under the [MIT License](LICENSE). The third-party image datasets and pretrained
models retain their own licenses.

## Acknowledgements

Built with [PyTorch](https://pytorch.org/), [Hugging Face Transformers/Datasets](https://huggingface.co/),
[EasyOCR](https://github.com/JaidedAI/EasyOCR), and [docTR](https://github.com/mindee/doctr).
Correspondence: **Md Meftahul Ferdaus** — `mferdaus@uno.edu`.
