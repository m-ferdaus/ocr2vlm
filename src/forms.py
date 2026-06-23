"""Render FNOL-style claim forms, degrade them like scans, and OCR them.

This is the parsing front-end: a claim's loss narrative + a few fields are laid
out as a First-Notice-of-Loss form image, degraded (downscale, blur, noise,
rotation, JPEG), then read back with a real OCR engine (EasyOCR: CRAFT detector
+ CRNN recognizer). The recovered text is the 'document' modality fused
downstream, and character error rate (CER) measures parsing fidelity.
"""
import io, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib.font_manager as fm

_FONT_PATH = fm.findfont("DejaVu Sans")
_FONT_BOLD = fm.findfont("DejaVu Sans:bold")

def _font(sz, bold=False):
    return ImageFont.truetype(_FONT_BOLD if bold else _FONT_PATH, sz)

def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines

def render_form(narrative, policy_no, date_str, claimant, severity_word, rng):
    """Return (PIL image, reference_text) for a FNOL form."""
    W, H = 1000, 720
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ref = []
    d.rectangle([20, 20, W - 20, H - 20], outline="black", width=2)
    # header
    d.text((40, 38), "FIRST NOTICE OF LOSS", font=_font(34, bold=True), fill="black")
    ref.append("FIRST NOTICE OF LOSS")
    d.line([40, 90, W - 40, 90], fill="black", width=1)
    y = 110
    rows = [("Policy No.", policy_no), ("Date of loss", date_str), ("Claimant", claimant),
            ("Reported severity", severity_word)]
    for k, v in rows:
        d.text((40, y), f"{k}:", font=_font(22, bold=True), fill="black")
        d.text((300, y), v, font=_font(22), fill="black")
        ref.append(f"{k}: {v}")
        y += 42
    y += 10
    d.text((40, y), "Loss description:", font=_font(22, bold=True), fill="black")
    ref.append("Loss description:")
    y += 40
    for line in _wrap(d, narrative, _font(22), W - 90):
        d.text((50, y), line, font=_font(22), fill="black")
        ref.append(line); y += 34
    return img, " ".join(ref)

def degrade(img, rng, level=None):
    """Simulate a phone-photographed / faxed scan. If ``level`` (0=light .. 1=heavy)
    is given, degradation severity is set deterministically by it (for the CER sweep);
    otherwise the original random profile is used."""
    W, H = img.size
    if level is None:
        rot, s = rng.uniform(-1.6, 1.6), rng.uniform(0.5, 0.62)
        blur, noise, q = rng.uniform(0.5, 1.0), rng.uniform(6, 14), int(rng.uniform(30, 55))
    else:
        rot = rng.uniform(-1, 1) * (0.3 + 2.0 * level)
        s = 0.85 - 0.45 * level                                # downscale: 0.85 (light) -> 0.40 (heavy)
        blur = 0.2 + 1.4 * level
        noise = 3 + 18 * level
        q = int(75 - 50 * level)                               # JPEG quality: 75 -> 25
    img = img.rotate(rot, expand=False, fillcolor="white")
    img = img.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BILINEAR).resize((W, H), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(max(0.01, blur)))
    a = np.asarray(img).astype(np.float32)
    a += rng.normal(0, max(0.1, noise), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=max(5, min(95, q)))
    return Image.open(buf).convert("RGB")

_norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()

def cer(ref, hyp):
    """Character error rate (Levenshtein / len(ref)) on normalised text."""
    r, h = _norm(ref), _norm(hyp)
    if not r: return 0.0
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return dp[len(h)] / len(r)

class OCR:
    def __init__(self, gpu=True):
        import easyocr
        self.reader = easyocr.Reader(['en'], gpu=gpu, verbose=False, download_enabled=False)
    def read(self, pil_img):
        out = self.reader.readtext(np.asarray(pil_img), detail=0, paragraph=True)
        return " ".join(out)
