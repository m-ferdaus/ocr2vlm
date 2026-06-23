#!/usr/bin/env python
"""Empirical illustration for the survey: three fusion paradigms on constructed
tri-modal insurance-claim proxies, across TWO real image domains.

Paradigms (mirroring Fig. 3 / Table 6 of the paper):
  (1) EARLY        - feature concatenation + MLP                  (implicit-early proxy)
  (2) INTERMEDIATE - per-modality encoders + attention fusion     (Eq. 1)
  (3) LATE/EVID.   - per-modality evidential heads + Dempster's
                     rule of combination (Sensoy 2018; Han 2021)  (late/evidential)

Metrics: accuracy, Expected Calibration Error (ECE) -- raw AND after temperature
scaling fit on validation (Guo 2017) -- missing-modality robustness (drop a
modality at inference), and conflict-aware abstention (risk-coverage).

Domains (real photos; narrative + tabular constructed, conditioned on the real
image-derived severity, with a controllable narrative/photo conflict rate):
  vehicle  - SaiVaibhavS/comprehensive-car-damage          (2,300 auto photos)
  property - Andresckamilo/building-damage-assessment-ingv (914 building photos)
"""
import os, json, argparse, math
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(BASE / "torch_cache"))
CACHE = BASE / "cache"; CACHE.mkdir(exist_ok=True)
OUT = BASE / "out"; OUT.mkdir(exist_ok=True)

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 20260621
K = 3                      # severity classes
CONFLICT_RATE = 0.20       # fraction of claims whose narrative contradicts the photo
N_BINS = 15

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------- domain config
VEHICLE_TPL = {
    0: ["Minor cosmetic damage to the {p}; light scratches and a small dent. Vehicle remains drivable.",
        "Superficial scuffing on the {p}, paint transfer only. No structural concern; driveable.",
        "Slight dent and scratches to the {p}; cosmetic, repair is minor."],
    1: ["Moderate damage to the {p}; panel deformation and a cracked lamp. Repair required before use.",
        "Noticeable impact damage on the {p}, bumper partly detached and light broken.",
        "The {p} shows moderate denting and misalignment; functional repair needed."],
    2: ["Severe structural damage; the {p} is crushed and the frame is compromised. Vehicle not drivable.",
        "Heavy impact: {p} caved in, airbags deployed, extensive structural damage.",
        "Major collision damage to the {p}; crumpled body, vehicle inoperable, total-loss candidate."],
}
PROPERTY_TPL = {
    0: ["Minor damage to the {p}; hairline cracks and surface marks. Structure sound and habitable.",
        "Superficial damage to the {p}, cosmetic only. Building remains safe to occupy.",
        "Slight cracking on the {p}; minor repair, no structural concern."],
    1: ["Moderate damage to the {p}; visible cracking and partial deformation. Repairs required.",
        "Noticeable structural damage to the {p}, partial failure and displacement.",
        "The {p} shows moderate structural damage; remediation needed before reoccupation."],
    2: ["Severe structural damage; the {p} has partially collapsed and the building is unsafe to enter.",
        "Catastrophic damage: the {p} has failed, building condemned, evacuation in place.",
        "Major structural failure of the {p}; building inoperable, total-loss candidate."],
}
CLAIMANTS = ["Insured reports", "Adjuster notes", "FNOL states", "Claimant describes", "Report indicates"]

DOMAINS = {
    "vehicle": dict(
        dataset="SaiVaibhavS/comprehensive-car-damage", label_field="label",
        sev=lambda n: 0 if "Normal" in n else (1 if "Breakage" in n else 2),
        loc=lambda n: 0 if n.startswith("F_") else 1,
        parts=["front bumper", "rear bumper"], templates=VEHICLE_TPL),
    "property": dict(
        dataset="Andresckamilo/building-damage-assessment-ingv", label_field="category",
        sev=lambda n: {"slight damage": 0, "medium severe damage": 1, "very heavy damage": 2}[n],
        loc=None, parts=["roof", "exterior wall", "facade", "load-bearing wall"],
        templates=PROPERTY_TPL),
}

# ----------------------------------------------------------------------------- utils
def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def ece_curve(conf, pred, y, n_bins=N_BINS):
    conf = np.asarray(conf); pred = np.asarray(pred); y = np.asarray(y)
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, centers, accs, confs, counts = 0.0, [], [], [], []
    N = len(conf)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi); c = m.sum()
        centers.append((lo + hi) / 2)
        if c > 0:
            a = correct[m].mean(); cf = conf[m].mean()
            ece += (c / N) * abs(a - cf)
            accs.append(a); confs.append(cf); counts.append(int(c))
        else:
            accs.append(np.nan); confs.append(np.nan); counts.append(0)
    return float(ece), dict(centers=centers, acc=accs, conf=confs, count=counts)

def risk_coverage(conf, pred, y, grid=None):
    conf = np.asarray(conf); correct = (np.asarray(pred) == np.asarray(y)).astype(float)
    order = np.argsort(-conf); correct_sorted = correct[order]
    if grid is None: grid = np.linspace(0.1, 1.0, 19)
    covs, accs, N = [], [], len(conf)
    for cov in grid:
        k = max(1, int(round(cov * N)))
        covs.append(k / N); accs.append(float(correct_sorted[:k].mean()))
    return covs, accs

# ----------------------------------------------------------------- 1. image features
def get_image_features(domain, device):
    cfg = DOMAINS[domain]
    cache_f = CACHE / f"image_feats_{domain}.npz"
    if cache_f.exists():
        d = np.load(cache_f, allow_pickle=True)
        loc = d["location"]; loc = None if loc.dtype == object and loc.size and loc[0] is None else loc
        return d["feats"], d["severity"], (None if str(loc) == "None" else d["location"])
    print(f">> [{domain}] extracting ResNet-18 features from real photos ...")
    import torchvision
    from torchvision.models import ResNet18_Weights
    from datasets import load_dataset
    w = ResNet18_Weights.IMAGENET1K_V1
    tf = w.transforms()
    net = torchvision.models.resnet18(weights=w); net.fc = nn.Identity(); net.eval().to(device)
    ds = load_dataset(cfg["dataset"], split="train")
    names = ds.features[cfg["label_field"]].names
    feats, sevs, locs = [], [], []
    B, N = 64, ds.num_rows
    with torch.no_grad():
        for i in range(0, N, B):
            rows = ds[i:i + B]
            imgs = [tf(im.convert("RGB")) for im in rows["image"]]
            x = torch.stack(imgs).to(device)
            feats.append(net(x).cpu().numpy())
            for lab in rows[cfg["label_field"]]:
                sevs.append(cfg["sev"](names[lab]))
                locs.append(cfg["loc"](names[lab]) if cfg["loc"] else -1)
            print(f"   [{domain}] images {min(i+B,N)}/{N}", end="\r")
    feats = np.concatenate(feats).astype(np.float32)
    sevs = np.array(sevs); locs = np.array(locs)
    location = None if cfg["loc"] is None else locs
    np.savez(cache_f, feats=feats, severity=sevs,
             location=(np.array([None], dtype=object) if location is None else locs))
    print(f"\n   [{domain}] feats {feats.shape}, severity dist {np.bincount(sevs).tolist()}")
    return feats, sevs, location

# ------------------------------------------------ 2. constructed narrative + tabular
def build_constructed(domain, severity, location, rng):
    cfg = DOMAINS[domain]; parts, TPL = cfg["parts"], cfg["templates"]
    N = len(severity)
    if location is None:
        location = rng.integers(0, len(parts), N)
    conflict = rng.random(N) < CONFLICT_RATE
    narr_sev = severity.copy()
    for i in np.where(conflict)[0]:
        narr_sev[i] = rng.choice([s for s in (0, 1, 2) if s != severity[i]])
    texts = [f"{rng.choice(CLAIMANTS)}: {rng.choice(TPL[narr_sev[i]]).format(p=parts[location[i]])}"
             for i in range(N)]
    s = severity.astype(float)
    est_cost   = rng.normal(1500 * (s + 1), 700) + rng.normal(0, 300, N)
    extent     = np.clip(rng.normal(15 + 18 * s, 8), 0, None)
    parts_cnt  = np.clip(rng.poisson(1 + 2.0 * s), 0, None)
    flag_a     = (rng.random(N) < (0.03 + 0.45 * s / 2)).astype(float)
    flag_b     = (rng.random(N) < (0.05 + 0.55 * s / 2)).astype(float)
    usable     = (rng.random(N) < (0.95 - 0.45 * s / 2)).astype(float)
    age        = rng.normal(7, 4, N)                  # nuisance
    prior      = rng.poisson(0.6, N).astype(float)    # nuisance
    tenure     = rng.normal(5, 3, N)                  # nuisance
    tab = np.stack([est_cost, extent, parts_cnt, flag_a, flag_b, usable, age, prior, tenure], 1).astype(np.float32)
    return texts, tab, conflict, narr_sev

def minilm_encode(texts, device):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    mdl = AutoModel.from_pretrained(TEXT_MODEL).eval().to(device)
    feats, B = [], 128
    with torch.no_grad():
        for i in range(0, len(texts), B):
            enc = tok(texts[i:i + B], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            out = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            feats.append(F.normalize(emb, dim=1).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)

# ----------------------------------- 3. parsing front-end: render -> OCR -> embed
def get_text_modalities(domain, texts, narr_sev, device):
    """Clean-text embeddings, OCR'd-document embeddings, and per-claim CER.
    The OCR'd document is a rendered+degraded FNOL form read by EasyOCR -- this is
    the parsing layer feeding the 'document' modality."""
    cache_f = CACHE / f"text_{domain}.npz"
    if cache_f.exists():
        d = np.load(cache_f)
        return d["clean"], d["ocr"], d["cer"]
    import forms
    rng = np.random.default_rng(SEED + 7)
    sev_word = ["minor", "moderate", "severe"]
    ocr = forms.OCR(gpu=(device.type == "cuda"))
    ocr_texts, cers = [], []
    N = len(texts)
    for i in range(N):
        narrative = texts[i].split(": ", 1)[-1]
        img, ref = forms.render_form(narrative, f"AB-{rng.integers(10000,99999)}",
                                     f"2026-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}",
                                     f"{chr(rng.integers(65,91))}. {['Smith','Jones','Khan','Garcia','Lee','Patel'][rng.integers(0,6)]}",
                                     sev_word[narr_sev[i]], rng)
        deg = forms.degrade(img, rng)
        hyp = ocr.read(deg)
        ocr_texts.append(hyp); cers.append(forms.cer(ref, hyp))
        if i % 200 == 0: print(f"   [{domain}] OCR {i}/{N}", end="\r")
    clean = minilm_encode(texts, device)
    ocr_f = minilm_encode(ocr_texts, device)
    cer = np.array(cers, dtype=np.float32)
    np.savez(cache_f, clean=clean, ocr=ocr_f, cer=cer)
    print(f"\n   [{domain}] OCR done; mean CER={cer.mean():.3f}")
    return clean, ocr_f, cer

def prepare_domain(domain, device):
    """Heavy, seed-independent work done ONCE per domain: image features,
    constructed narrative/tabular, and the render->OCR->embed document modality."""
    img, severity, location = get_image_features(domain, device)
    rng = np.random.default_rng(SEED)                      # fixed data across model seeds
    texts, tab, conflict, narr_sev = build_constructed(domain, severity, location, rng)
    clean, ocr_f, cer = get_text_modalities(domain, texts, narr_sev, device)
    return dict(img=img, severity=severity, conflict=conflict, tab=tab,
                txt_clean=clean, txt_ocr=ocr_f, cer=cer)

# ---------------------------------------------------------------------- 3. models
MODALITIES = ["img", "txt", "tab"]
MODEL_NAMES = ["Early", "Intermediate", "Late/Evidential"]
AVAIL = {"full": set(MODALITIES), "no_img": {"txt", "tab"},
         "no_txt": {"img", "tab"}, "no_tab": {"img", "txt"}}

class EarlyFusion(nn.Module):
    def __init__(self, dims, h=128, k=K, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sum(dims.values()), h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, k))
    def forward(self, x, avail):
        parts = [x[m] if m in avail else torch.zeros_like(x[m]) for m in MODALITIES]
        return self.net(torch.cat(parts, 1))

class IntermediateAttention(nn.Module):
    def __init__(self, dims, h=128, k=K, p=0.3):
        super().__init__()
        self.enc = nn.ModuleDict({m: nn.Sequential(nn.Linear(dims[m], h), nn.ReLU()) for m in MODALITIES})
        self.att = nn.Linear(h, 1)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(h, k))
    def forward(self, x, avail):
        hs, sc = [], []
        for m in MODALITIES:
            h = self.enc[m](x[m]); hs.append(h)
            s = self.att(torch.tanh(h))
            sc.append(s if m in avail else torch.full_like(s, -1e9))
        H = torch.stack(hs, 1)
        a = torch.softmax(torch.cat(sc, 1), 1).unsqueeze(-1)
        return self.head((a * H).sum(1))

class EvidentialHead(nn.Module):
    def __init__(self, d, h=128, k=K, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, k))
    def forward(self, x): return F.softplus(self.net(x))

class LateEvidential(nn.Module):
    def __init__(self, dims, h=128, k=K, p=0.3):
        super().__init__()
        self.heads = nn.ModuleDict({m: EvidentialHead(dims[m], h, k, p) for m in MODALITIES})
        self.k = k
    def alpha_per_mod(self, x, avail):
        return {m: self.heads[m](x[m]) + 1.0 for m in MODALITIES if m in avail}
    def ds_combine(self, alphas):
        K = self.k; eps = 1e-7
        a_list = list(alphas.values()); a = a_list[0]
        for a2 in a_list[1:]:
            S1 = a.sum(1, keepdim=True); S2 = a2.sum(1, keepdim=True)
            b1 = (a - 1) / S1; b2 = (a2 - 1) / S2
            u1 = K / S1; u2 = K / S2
            bb = b1.sum(1, keepdim=True) * b2.sum(1, keepdim=True)
            C = (bb - (b1 * b2).sum(1, keepdim=True)).clamp(0, 1 - eps)
            scale = 1.0 / (1.0 - C)
            b = scale * (b1 * b2 + b1 * u2 + b2 * u1)
            u = (scale * (u1 * u2)).clamp(min=eps)
            a = b * (K / u) + 1.0
        return a
    def forward(self, x, avail):
        per = self.alpha_per_mod(x, avail)
        return per, self.ds_combine(per)

def edl_loss(alpha, y_onehot, t, anneal=10.0):
    S = alpha.sum(1, keepdim=True)
    ce = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(1)
    at = y_onehot + (1 - y_onehot) * alpha
    Kc = alpha.shape[1]; Sat = at.sum(1, keepdim=True)
    kl = (torch.lgamma(Sat.squeeze(1)) - torch.lgamma(at).sum(1) - math.lgamma(Kc)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(Sat))).sum(1))
    return (ce + min(1.0, t / anneal) * kl).mean()

# ----------------------------------------------------- score extraction + temp scale
def to_dev(d, device): return {k: torch.tensor(v, device=device) for k, v in d.items()}

def scores(model, X, avail, ev):
    """Return raw scores: logits (softmax models) or fused Dirichlet alpha (evidential)."""
    model.eval()
    with torch.no_grad():
        if ev:
            _, fused = model(X, avail); return fused
        return model(X, avail)

def probs_from_scores(sc, ev, T=1.0):
    """Temperature-scaled predictive probabilities. T=1 => raw."""
    if ev:                                   # evidential: shrink evidence by T
        a = 1.0 + (sc - 1.0) / T
        p = a / a.sum(1, keepdim=True)
    else:
        p = torch.softmax(sc / T, 1)
    return p.cpu().numpy()

def fit_temperature(val_scores, y_val, ev, device):
    yv = torch.tensor(y_val, device=device)
    best_T, best_nll = 1.0, float("inf")
    for T in torch.linspace(0.3, 6.0, 58).tolist():
        if ev:
            a = 1.0 + (val_scores - 1.0) / T
            logp = torch.log((a / a.sum(1, keepdim=True)).clamp_min(1e-9))
        else:
            logp = F.log_softmax(val_scores / T, 1)
        nll = F.nll_loss(logp, yv).item()
        if nll < best_nll: best_nll, best_T = nll, T
    return best_T

# -------------------------------------------------------------------- train
def softmax_eval(model, X, y):
    p = probs_from_scores(scores(model, X, set(MODALITIES), False), False)
    return p.argmax(1)

def evid_eval_pred(model, X):
    p = probs_from_scores(scores(model, X, set(MODALITIES), True), True)
    return p.argmax(1)

def train_softmax(model, Xtr, ytr, Xva, yva, device, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    yt = torch.tensor(ytr, device=device); best, best_state = -1, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(Xtr, set(MODALITIES)), yt).backward(); opt.step()
        if ep % 5 == 0 or ep == epochs - 1:
            acc = (softmax_eval(model, Xva, yva) == yva).mean()
            if acc >= best: best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); return model

def train_evidential(model, Xtr, ytr, Xva, yva, device, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    yoh = F.one_hot(torch.tensor(ytr, device=device), K).float(); best, best_state = -1, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        per, fused = model(Xtr, set(MODALITIES))
        loss = edl_loss(fused, yoh, ep) + sum(edl_loss(a, yoh, ep) for a in per.values())
        loss.backward(); opt.step()
        if ep % 5 == 0 or ep == epochs - 1:
            acc = (evid_eval_pred(model, Xva) == yva).mean()
            if acc >= best: best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); return model

# ------------------------------------------------------------------------- run
def run_seed(prepared, seed, device, epochs, text_source):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    severity, conflict = prepared["severity"], prepared["conflict"]
    feats = {"img": prepared["img"], "txt": prepared["txt_" + text_source], "tab": prepared["tab"]}
    dims = {m: feats[m].shape[1] for m in MODALITIES}

    idx = np.arange(len(severity))
    tr, te = train_test_split(idx, test_size=0.30, stratify=severity, random_state=seed)
    va, te = train_test_split(te, test_size=0.50, stratify=severity[te], random_state=seed)
    scalers = {m: StandardScaler().fit(feats[m][tr]) for m in MODALITIES}
    pack = lambda ids: {m: scalers[m].transform(feats[m][ids]).astype(np.float32) for m in MODALITIES}
    Xtr, Xva, Xte = (to_dev(pack(s), device) for s in (tr, va, te))
    ytr, yva, yte = severity[tr], severity[va], severity[te]
    conf_te = conflict[te]

    set_seed(seed); early = train_softmax(EarlyFusion(dims).to(device), Xtr, ytr, Xva, yva, device, epochs)
    set_seed(seed); inter = train_softmax(IntermediateAttention(dims).to(device), Xtr, ytr, Xva, yva, device, epochs)
    set_seed(seed); late  = train_evidential(LateEvidential(dims).to(device), Xtr, ytr, Xva, yva, device, epochs)

    metrics, curves = {}, {}
    for name, model, ev in [("Early", early, False), ("Intermediate", inter, False), ("Late/Evidential", late, True)]:
        T = fit_temperature(scores(model, Xva, set(MODALITIES), ev), yva, ev, device)   # calibrate on val
        m = {"temperature": float(T)}
        full_pred = full_conf = None; sacc = {}
        for scn in ["full", "no_img", "no_txt", "no_tab"]:
            sc = scores(model, Xte, AVAIL[scn], ev)
            p_raw = probs_from_scores(sc, ev, 1.0)
            p_cal = probs_from_scores(sc, ev, T)
            pred = p_raw.argmax(1); sacc[scn] = float((pred == yte).mean())
            m[f"{scn}_acc"] = sacc[scn]
            m[f"{scn}_ece"], curve = ece_curve(p_raw.max(1), pred, yte)
            m[f"{scn}_ece_cal"], curve_cal = ece_curve(p_cal.max(1), pred, yte)
            if scn == "full":
                full_pred, full_conf = pred, p_raw.max(1)
                cov, sa = risk_coverage(full_conf, pred, yte)
                curves[name] = {"reliability": curve, "reliability_cal": curve_cal, "rc": {"cov": cov, "acc": sa}}
        miss = [sacc["no_img"], sacc["no_txt"], sacc["no_tab"]]
        m["worst_missing"] = float(min(miss))
        m["robust_drop"] = float(sacc["full"] - np.mean(miss))
        m["ece_miss_cal"] = float(np.mean([m[f"{s}_ece_cal"] for s in ("no_img", "no_txt", "no_tab")]))
        m["acc_on_conflict"] = float((full_pred[conf_te] == yte[conf_te]).mean())
        m["acc_on_clean"] = float((full_pred[~conf_te] == yte[~conf_te]).mean())
        _, sa80 = risk_coverage(full_conf, full_pred, yte, grid=np.array([0.8]))
        m["sel_acc@0.8"] = float(sa80[0])
        if ev:
            _, fused = model(Xte, set(MODALITIES)); u = (model.k / fused.sum(1)).detach().cpu().numpy()
            m["u_conflict"] = float(u[conf_te].mean()); m["u_clean"] = float(u[~conf_te].mean())
        metrics[name] = m
    return metrics, curves, {"n_test": int(len(te)), "conflict_rate": float(conflict.mean())}

def _json_default(o):
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))

def _aggregate(per_seed):
    return {n: {k: {"mean": float(np.mean([s[k] for s in per_seed[n]])),
                    "std": float(np.std([s[k] for s in per_seed[n]]))} for k in per_seed[n][0]}
            for n in MODEL_NAMES}

def run_domain(domain, device, epochs, seeds):
    prep = prepare_domain(domain, device)
    print(f"== [{domain}] images {prep['img'].shape} | severity {np.bincount(prep['severity']).tolist()} "
          f"| mean CER {prep['cer'].mean():.3f} ==")
    res = {}
    for ts in ("ocr", "clean"):                            # ocr = main; clean = parsing-error ablation
        per_seed = {n: [] for n in MODEL_NAMES}; curves0 = info = None
        for i, sd in enumerate(seeds):
            sm, sc, inf = run_seed(prep, sd, device, epochs, ts)
            if i == 0: curves0, info = sc, inf
            for n in MODEL_NAMES: per_seed[n].append(sm[n])
            if ts == "ocr":
                print(f"[{domain}/{ts} seed {sd}] " + " | ".join(
                    f"{n.split('/')[0]}: acc={sm[n]['full_acc']:.3f} ece={sm[n]['full_ece']:.3f}->"
                    f"{sm[n]['full_ece_cal']:.3f} worst={sm[n]['worst_missing']:.3f} "
                    f"conf={sm[n]['acc_on_conflict']:.3f}" for n in MODEL_NAMES))
        res["agg" if ts == "ocr" else "agg_clean"] = _aggregate(per_seed)
        if ts == "ocr": res["curves"], info0 = curves0, info
    res["cer"] = {"mean": float(prep["cer"].mean()), "std": float(prep["cer"].std())}
    res["meta"] = {"dataset": DOMAINS[domain]["dataset"], "n_total": int(len(prep["severity"])),
                   "n_test": info0["n_test"], "severity_dist": np.bincount(prep["severity"]).tolist(),
                   "conflict_rate": info0["conflict_rate"]}
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--domains", nargs="+", default=["vehicle", "property"])
    args = ap.parse_args()
    device = torch.device(args.device)
    print(f"== device {device} | torch {torch.__version__} | cuda {torch.cuda.is_available()} ==")
    if device.type == "cuda": print("   GPU:", torch.cuda.get_device_name(0))
    seeds = list(range(args.seeds))
    out = {"meta": {"text_model": TEXT_MODEL, "image_encoder": "resnet18-imagenet",
                    "seeds": seeds, "epochs": args.epochs, "severity_classes": ["minor", "moderate", "severe"]},
           "domains": {}}
    for dom in args.domains:
        out["domains"][dom] = run_domain(dom, device, args.epochs, seeds)
    json.dump(out, open(OUT / "results.json", "w"), indent=2, default=_json_default)
    print("\n==== aggregate (mean over %d seeds) ====" % len(seeds))
    for dom in args.domains:
        D = out["domains"][dom]
        print(f"\n# domain: {dom}  ({D['meta']['n_total']} claims; OCR mean CER {D['cer']['mean']:.3f})")
        agg, aggc = D["agg"], D["agg_clean"]
        for n in MODEL_NAMES:
            a, ac = agg[n], aggc[n]
            print(f"  {n:16s} acc={a['full_acc']['mean']:.3f} ECE {a['full_ece']['mean']:.3f}->"
                  f"{a['full_ece_cal']['mean']:.3f}(cal) worst={a['worst_missing']['mean']:.3f} "
                  f"conf={a['acc_on_conflict']['mean']:.3f} sel@.8={a['sel_acc@0.8']['mean']:.3f} "
                  f"| clean-text acc={ac['full_acc']['mean']:.3f} (OCR-clean d={a['full_acc']['mean']-ac['full_acc']['mean']:+.3f})")
    print("\nSaved", OUT / "results.json")

if __name__ == "__main__":
    main()
