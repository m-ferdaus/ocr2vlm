#!/usr/bin/env python
"""Prefetch Exp A/B models on the LOGIN node (compute nodes are offline)."""
import os
from pathlib import Path
BASE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
os.environ["HF_HUB_DISABLE_XET"] = "1"

HF_MODELS = {
    "GOT-OCR2 (VLM reader)":   ("stepfun-ai/GOT-OCR-2.0-hf", "got"),
    "CLIP ViT-L/14":           ("openai/clip-vit-large-patch14", "clip"),
    "SigLIP so400m":           ("google/siglip-so400m-patch14-384", "siglip"),
    "DINOv2-large":            ("facebook/dinov2-large", "dino"),
    "MPNet text encoder":      ("sentence-transformers/all-mpnet-base-v2", "text"),
}

def fetch(repo, kind):
    from transformers import AutoProcessor, AutoModel, AutoTokenizer, AutoImageProcessor
    if kind == "got":
        from transformers import GotOcr2ForConditionalGeneration
        AutoProcessor.from_pretrained(repo)
        GotOcr2ForConditionalGeneration.from_pretrained(repo)
    elif kind == "clip":
        from transformers import CLIPModel, CLIPProcessor
        CLIPProcessor.from_pretrained(repo); CLIPModel.from_pretrained(repo)
    elif kind == "siglip":
        from transformers import SiglipModel
        AutoProcessor.from_pretrained(repo); SiglipModel.from_pretrained(repo)
    elif kind == "dino":
        AutoImageProcessor.from_pretrained(repo); AutoModel.from_pretrained(repo)
    elif kind == "text":
        AutoTokenizer.from_pretrained(repo); AutoModel.from_pretrained(repo)

if __name__ == "__main__":
    for name, (repo, kind) in HF_MODELS.items():
        try:
            print(f">> fetching {name} ({repo}) ...", flush=True)
            fetch(repo, kind)
            print(f"   OK {name}", flush=True)
        except Exception as e:
            print(f"   FAIL {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    print("PREFETCH_EXP_DONE", flush=True)
