#!/usr/bin/env python
"""Exp B: foundation-model encoders. Replace frozen ResNet-18 with CLIP/SigLIP/
DINOv2 and MiniLM with MPNet, then re-run the three fusion paradigms on both
domains. Reuses the fusion core from run_study.py."""
import json, argparse
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
import run_study as R

CACHE, OUT = R.CACHE, R.OUT
IMG_ENCODERS = {
    "clip":   "openai/clip-vit-large-patch14",
    "siglip": "google/siglip-so400m-patch14-384",
    "dino":   "facebook/dinov2-large",
}

def load_extractor(kind, device):
    repo = IMG_ENCODERS[kind]
    from transformers import AutoImageProcessor
    if kind == "clip":
        from transformers import CLIPModel, CLIPImageProcessor
        proc = CLIPImageProcessor.from_pretrained(repo)
        m = CLIPModel.from_pretrained(repo).eval().to(device).vision_model      # pooled CLS, a tensor
    elif kind == "siglip":
        from transformers import SiglipVisionModel
        proc = AutoImageProcessor.from_pretrained(repo); m = SiglipVisionModel.from_pretrained(repo).eval().to(device)
    else:
        from transformers import AutoModel
        proc = AutoImageProcessor.from_pretrained(repo); m = AutoModel.from_pretrained(repo).eval().to(device)
    def ext(pils):
        inp = proc(images=pils, return_tensors="pt").to(device)
        with torch.no_grad():
            out = m(pixel_values=inp["pixel_values"])
            emb = getattr(out, "pooler_output", None)
            if emb is None:
                emb = out.last_hidden_state.mean(dim=1)
            return emb.float().cpu().numpy()
    return ext

def image_feats(domain, kind, device):
    if kind == "resnet":                       # baseline: reuse cached ResNet-18 features
        img, sev, loc = R.get_image_features(domain, device)
        return img, sev, loc
    cache_f = CACHE / f"img_{kind}_{domain}.npz"
    cfg = R.DOMAINS[domain]
    from datasets import load_dataset
    ds = load_dataset(cfg["dataset"], split="train"); names = ds.features[cfg["label_field"]].names
    sev = np.array([cfg["sev"](names[l]) for l in ds[cfg["label_field"]]])
    loc = None if cfg["loc"] is None else np.array([cfg["loc"](names[l]) for l in ds[cfg["label_field"]]])
    if cache_f.exists():
        return np.load(cache_f)["feats"], sev, loc
    ext = load_extractor(kind, device)
    feats, B, N = [], 48, ds.num_rows
    for i in range(0, N, B):
        pics = [im.convert("RGB") for im in ds[i:i + B]["image"]]
        feats.append(ext(pics)); print(f"  [{domain}/{kind}] {min(i+B,N)}/{N}", end="\r")
    feats = np.concatenate(feats).astype(np.float32)
    np.savez(cache_f, feats=feats); print(f"\n  [{domain}/{kind}] feats {feats.shape}")
    return feats, sev, loc

def mpnet_encode(texts, device):
    from transformers import AutoTokenizer, AutoModel
    repo = "sentence-transformers/all-mpnet-base-v2"
    tok = AutoTokenizer.from_pretrained(repo); m = AutoModel.from_pretrained(repo).eval().to(device)
    out, B = [], 128
    for i in range(0, len(texts), B):
        enc = tok(texts[i:i + B], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        with torch.no_grad():
            h = m(**enc).last_hidden_state; mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(F.normalize(emb, dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", nargs="+", required=True)
    ap.add_argument("--text", default="mpnet")
    ap.add_argument("--domains", nargs="+", default=["vehicle", "property"])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); device = torch.device(args.device); seeds = list(range(args.seeds))
    print(f"== Exp B | device {device} | img={args.img} text={args.text} ==")
    for kind in args.img:
        res = {"meta": {"img_encoder": kind, "text_encoder": args.text, "seeds": seeds}, "domains": {}}
        for dom in args.domains:
            img, sev, loc = image_feats(dom, kind, device)
            rng = np.random.default_rng(R.SEED)
            texts, tab, conflict, narr = R.build_constructed(dom, sev, loc, rng)
            txt = mpnet_encode(texts, device) if args.text == "mpnet" else R.minilm_encode(texts, device)
            prepared = dict(img=img, severity=sev, conflict=conflict, tab=tab, txt_clean=txt, txt_ocr=txt)
            per = {n: [] for n in R.MODEL_NAMES}; info = None
            for sd in seeds:
                sm, _, info = R.run_seed(prepared, sd, device, args.epochs, "clean")
                for n in R.MODEL_NAMES: per[n].append(sm[n])
            agg = R._aggregate(per)
            res["domains"][dom] = {"agg": agg, "meta": {"n_total": int(len(sev)), "n_test": info["n_test"],
                                                        "img_dim": int(img.shape[1])}}
            print(f"[{kind}/{dom}] " + " ".join(
                f"{n.split('/')[0]}: acc={agg[n]['full_acc']['mean']:.3f} worst={agg[n]['worst_missing']['mean']:.3f} "
                f"conf={agg[n]['acc_on_conflict']['mean']:.3f}" for n in R.MODEL_NAMES))
        json.dump(res, open(OUT / f"expB_{kind}.json", "w"), indent=2, default=R._json_default)
        print("saved", OUT / f"expB_{kind}.json")

if __name__ == "__main__":
    main()
