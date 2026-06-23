#!/usr/bin/env python
"""Exp C: stress sweeps. (i) conflict-rate sweep -- vary the fraction of claims
whose narrative contradicts the photo; (ii) degradation sweep -- vary scan-degradation
severity (hence OCR CER). Reports per-paradigm accuracy across each axis."""
import json, argparse
import numpy as np, torch
import run_study as R, forms

SURNAMES = ["Smith", "Jones", "Khan", "Garcia", "Lee", "Patel"]

def fuse(prepared, device, seeds, epochs, text_source):
    per = {n: [] for n in R.MODEL_NAMES}; info = None
    for sd in seeds:
        sm, _, info = R.run_seed(prepared, sd, device, epochs, text_source)
        for n in R.MODEL_NAMES: per[n].append(sm[n])
    return R._aggregate(per)

def conflict_sweep(domains, device, seeds, epochs, grid):
    res = {"sweep": "conflict", "grid": grid, "domains": {}}
    for dom in domains:
        img, sev, loc = R.get_image_features(dom, device)
        per_rate = {}
        for rate in grid:
            R.CONFLICT_RATE = rate                              # build_constructed reads this global
            rng = np.random.default_rng(R.SEED)
            texts, tab, conflict, narr = R.build_constructed(dom, sev, loc, rng)
            txt = R.minilm_encode(texts, device)                # clean text -> isolates conflict effect
            prepared = dict(img=img, severity=sev, conflict=conflict, tab=tab, txt_clean=txt, txt_ocr=txt)
            agg = fuse(prepared, device, seeds, epochs, "clean")
            per_rate[f"{rate:.2f}"] = agg
            print(f"[conflict {dom} r={rate:.2f}] " + " ".join(
                f"{n.split('/')[0]}: acc={agg[n]['full_acc']['mean']:.3f} "
                f"conf={agg[n]['acc_on_conflict']['mean']:.3f}" for n in R.MODEL_NAMES))
        res["domains"][dom] = per_rate
    R.CONFLICT_RATE = 0.20
    out = R.OUT / f"expC_conflict_{'_'.join(domains)}.json"
    json.dump(res, open(out, "w"), indent=2, default=R._json_default); print("saved", out)

def degrade_sweep(domains, device, seeds, epochs, grid):
    res = {"sweep": "degrade", "grid": grid, "domains": {}}
    reader = forms.OCR(gpu=(device.type == "cuda"))
    for dom in domains:
        img, sev, loc = R.get_image_features(dom, device)
        rng0 = np.random.default_rng(R.SEED)
        texts, tab, conflict, narr = R.build_constructed(dom, sev, loc, rng0)   # fixed conflict (0.20)
        per_lv = {}
        for lv in grid:
            cache = R.CACHE / f"ocrlevel_{dom}_{lv:.2f}.npz"
            if cache.exists():
                d = np.load(cache, allow_pickle=True); ocr_texts = list(d["ocr"]); cer = d["cer"]
            else:
                rng = np.random.default_rng(R.SEED + 7); sw = ["minor", "moderate", "severe"]
                ocr_texts, cers = [], []
                for i in range(len(texts)):
                    nar = texts[i].split(": ", 1)[-1]
                    im, ref = forms.render_form(
                        nar, f"AB-{rng.integers(10000,99999)}",
                        f"2026-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}",
                        f"{chr(rng.integers(65,91))}. {SURNAMES[rng.integers(0,len(SURNAMES))]}",
                        sw[narr[i]], rng)
                    deg = forms.degrade(im, rng, level=lv)
                    hyp = reader.read(deg); ocr_texts.append(hyp); cers.append(forms.cer(ref, hyp))
                    if i % 300 == 0: print(f"  [degrade {dom} lv={lv:.2f}] {i}/{len(texts)}", end="\r")
                cer = np.array(cers, dtype=np.float32)
                np.savez(cache, ocr=np.array(ocr_texts, dtype=object), cer=cer)
                print(f"\n  [degrade {dom} lv={lv:.2f}] CER={cer.mean():.3f}")
            txt = R.minilm_encode(ocr_texts, device)
            prepared = dict(img=img, severity=sev, conflict=conflict, tab=tab, txt_clean=txt, txt_ocr=txt)
            agg = fuse(prepared, device, seeds, epochs, "ocr")
            per_lv[f"{lv:.2f}"] = {"cer": float(np.mean(cer)), "agg": agg}
            print(f"[degrade {dom} lv={lv:.2f}] CER={float(np.mean(cer)):.3f} | " + " ".join(
                f"{n.split('/')[0]}: acc={agg[n]['full_acc']['mean']:.3f}" for n in R.MODEL_NAMES))
        res["domains"][dom] = per_lv
    out = R.OUT / f"expC_degrade_{'_'.join(domains)}.json"
    json.dump(res, open(out, "w"), indent=2, default=R._json_default); print("saved", out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["conflict", "degrade"], required=True)
    ap.add_argument("--domains", nargs="+", default=["vehicle", "property"])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); device = torch.device(args.device); seeds = list(range(args.seeds))
    print(f"== Exp C | {args.sweep} | device {device} | domains {args.domains} ==")
    if args.sweep == "conflict":
        conflict_sweep(args.domains, device, seeds, args.epochs, [0.0, 0.1, 0.2, 0.3, 0.4])
    else:
        degrade_sweep(args.domains, device, seeds, args.epochs, [0.0, 0.25, 0.5, 0.75, 1.0])

if __name__ == "__main__":
    main()
