#!/usr/bin/env python
"""Exp A: OCR->VLM parsing spectrum. Parse the rendered/degraded FNOL forms with
three engines spanning the paper's arc -- EasyOCR (CNN), docTR (modern deep OCR),
GOT-OCR 2.0 (document VLM) -- then run the three fusion paradigms on the resulting
document modality. Reports CER per engine and downstream metrics. The image/tabular
modalities and the text encoder (MiniLM) are held fixed, so only OCR quality varies."""
import json, argparse
from pathlib import Path
import numpy as np, torch
import run_study as R, forms

CACHE, OUT = R.CACHE, R.OUT
SURNAMES = ["Smith", "Jones", "Khan", "Garcia", "Lee", "Patel"]

def make_reader(engine, device):
    if engine == "easyocr":
        ocr = forms.OCR(gpu=(device.type == "cuda"))
        return lambda img: ocr.read(img)
    if engine == "doctr":
        from doctr.models import ocr_predictor
        pred = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True)
        if device.type == "cuda":
            try: pred = pred.cuda()
            except Exception: pass
        def rd(img):
            res = pred([np.asarray(img)])
            return res.render()
        return rd
    if engine == "gotocr":
        from transformers import AutoProcessor, GotOcr2ForConditionalGeneration
        repo = "stepfun-ai/GOT-OCR-2.0-hf"
        proc = AutoProcessor.from_pretrained(repo)
        model = GotOcr2ForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).eval().to(device)
        def rd(img):
            inp = proc(img, return_tensors="pt").to(device)
            if "pixel_values" in inp: inp["pixel_values"] = inp["pixel_values"].half()
            with torch.no_grad():
                gen = model.generate(**inp, do_sample=False, tokenizer=proc.tokenizer,
                                     stop_strings="<|im_end|>", max_new_tokens=512)
            return proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return rd
    raise ValueError(engine)

def ocr_texts_for(domain, engine, texts, narr, device):
    cache_f = CACHE / f"ocrtext_{engine}_{domain}.npz"
    if cache_f.exists():
        d = np.load(cache_f, allow_pickle=True)
        return list(d["ocr"]), d["cer"]
    reader = make_reader(engine, device)
    rng = np.random.default_rng(R.SEED + 7); sev_word = ["minor", "moderate", "severe"]
    ocr_texts, cers = [], []
    for i in range(len(texts)):
        narrative = texts[i].split(": ", 1)[-1]
        im, ref = forms.render_form(
            narrative, f"AB-{rng.integers(10000,99999)}",
            f"2026-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}",
            f"{chr(rng.integers(65,91))}. {SURNAMES[rng.integers(0,len(SURNAMES))]}",
            sev_word[narr[i]], rng)
        deg = forms.degrade(im, rng)
        try: hyp = reader(deg)
        except Exception as e: hyp = ""; print(f"  ocr err @{i}: {str(e)[:80]}")
        ocr_texts.append(hyp); cers.append(forms.cer(ref, hyp))
        if i % 200 == 0: print(f"  [{engine}/{domain}] {i}/{len(texts)}", end="\r")
    cer = np.array(cers, dtype=np.float32)
    np.savez(cache_f, ocr=np.array(ocr_texts, dtype=object), cer=cer)
    print(f"\n  [{engine}/{domain}] mean CER={cer.mean():.3f}")
    return ocr_texts, cer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", required=True)
    ap.add_argument("--domains", nargs="+", default=["vehicle", "property"])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); device = torch.device(args.device); seeds = list(range(args.seeds))
    print(f"== Exp A | device {device} | engines={args.engines} ==")
    for engine in args.engines:
        res = {"meta": {"engine": engine, "seeds": seeds}, "domains": {}}
        for dom in args.domains:
            img, sev, loc = R.get_image_features(dom, device)            # cached ResNet-18 + severity
            rng = np.random.default_rng(R.SEED)
            texts, tab, conflict, narr = R.build_constructed(dom, sev, loc, rng)
            ocr_texts, cer = ocr_texts_for(dom, engine, texts, narr, device)
            txt = R.minilm_encode(ocr_texts, device)                    # fixed text encoder
            prepared = dict(img=img, severity=sev, conflict=conflict, tab=tab, txt_clean=txt, txt_ocr=txt)
            per = {n: [] for n in R.MODEL_NAMES}; info = None
            for sd in seeds:
                sm, _, info = R.run_seed(prepared, sd, device, args.epochs, "ocr")
                for n in R.MODEL_NAMES: per[n].append(sm[n])
            agg = R._aggregate(per)
            res["domains"][dom] = {"cer": {"mean": float(cer.mean()), "std": float(cer.std())},
                                   "agg": agg, "meta": {"n_total": int(len(sev)), "n_test": info["n_test"]}}
            print(f"[{engine}/{dom}] CER={cer.mean():.3f} | " + " ".join(
                f"{n.split('/')[0]}: acc={agg[n]['full_acc']['mean']:.3f} ece={agg[n]['full_ece']['mean']:.3f} "
                f"conf={agg[n]['acc_on_conflict']['mean']:.3f}" for n in R.MODEL_NAMES))
        json.dump(res, open(OUT / f"expA_{engine}.json", "w"), indent=2, default=R._json_default)
        print("saved", OUT / f"expA_{engine}.json")

if __name__ == "__main__":
    main()
