# Data

Each claim in the study couples three modalities. Only the **photograph** is real;
the **document** and **tabular** streams are generated deterministically (fixed seed)
from the real, image-derived severity. This keeps the study fully reproducible while
exercising the trustworthy-fusion properties (missing modality, conflict, calibration)
that real claims demand.

## 1. Photographs (real, downloaded automatically)

| Domain | Hugging Face dataset | Images | Severity label |
| --- | --- | --- | --- |
| Auto | [`SaiVaibhavS/comprehensive-car-damage`](https://huggingface.co/datasets/SaiVaibhavS/comprehensive-car-damage) | 2,300 | 6 classes → {minor, moderate, severe} |
| Property | [`Andresckamilo/building-damage-assessment-ingv`](https://huggingface.co/datasets/Andresckamilo/building-damage-assessment-ingv) | 638 | {slight, medium, very heavy} → {minor, moderate, severe} |

These are pulled by the `datasets` library when you run the code (`src/prefetch.py`
and `src/prefetch_exp.py`). They are **not redistributed here** and remain under their
original licenses on the Hugging Face Hub.

## 2. Document modality (constructed, then really parsed)

For each claim, a loss **narrative** is generated conditioned on the real severity, laid
out as a **First-Notice-of-Loss (FNOL) form** image, **degraded** like a phone scan
(downsampling, blur, sensor noise, rotation, JPEG), and read back by a real OCR engine
(EasyOCR / docTR / GOT-OCR 2.0). The recovered text is the fused document modality, and
its character error rate measures parsing fidelity. See `src/forms.py`.

In ~20% of claims the narrative deliberately **contradicts** the photograph and tabular
evidence, to probe conflict handling.

## 3. Tabular modality (constructed)

Nine policy/loss fields generated from the severity (estimated repair cost, impact/extent,
damaged-part count, deployment flags, drivability/habitability) plus deliberately
uninformative nuisance fields (vehicle/building age, prior claims, policy tenure). See
`build_constructed()` in `src/run_study.py`.

## Samples

[`samples/`](samples/) contains:

* `fnol_{minor,moderate,severe}_clean.png` — rendered FNOL forms.
* `fnol_{minor,moderate,severe}_degraded.png` — the same forms after scan degradation
  (what the OCR engine actually reads).
* `sample_claims.csv` — a preview of ten constructed claims (severity, conflict flag,
  narrative, and the nine tabular fields).

To regenerate the full constructed dataset, just run the pipeline — it is deterministic
given the fixed seed in `src/run_study.py`.
