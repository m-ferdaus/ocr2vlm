#!/usr/bin/env python
"""Pre-download all assets on the LOGIN node (compute nodes have no internet).

Downloads into a shared cache under empirical/ so the offline H100 job can read
them with HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1.

Assets:
  - SaiVaibhavS/comprehensive-car-damage  (2,300 real car-damage photos, 6 classes)
  - torchvision ResNet-18 ImageNet weights (frozen image encoder)
  - sentence-transformers/all-MiniLM-L6-v2 (frozen narrative encoder)
"""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
HF_HOME = BASE / "hf_cache"
TORCH_HOME = BASE / "torch_cache"
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
HF_HOME.mkdir(parents=True, exist_ok=True)
TORCH_HOME.mkdir(parents=True, exist_ok=True)

DATASET = "SaiVaibhavS/comprehensive-car-damage"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    print(">> Downloading image dataset:", DATASET)
    from datasets import load_dataset
    ds = load_dataset(DATASET, split="train")
    print("   rows:", ds.num_rows, "| features:", list(ds.features))
    print("   labels:", ds.features["label"].names)

    print(">> Downloading ResNet-18 ImageNet weights")
    import torchvision
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    _ = torchvision.models.resnet18(weights=w)  # triggers checkpoint download
    print("   resnet18 weights cached under", TORCH_HOME)

    print(">> Downloading text encoder:", TEXT_MODEL)
    from transformers import AutoTokenizer, AutoModel
    AutoTokenizer.from_pretrained(TEXT_MODEL)
    AutoModel.from_pretrained(TEXT_MODEL)
    print("   text encoder cached under", HF_HOME)

    print("ALL ASSETS PREFETCHED OK")

if __name__ == "__main__":
    main()
