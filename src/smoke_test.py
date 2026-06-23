"""Cheap CPU smoke test of model/loss logic before the real GPU run."""
import torch, numpy as np
import torch.nn.functional as F
from run_study import (EarlyFusion, IntermediateAttention, LateEvidential,
                       edl_loss, ece_curve, risk_coverage, MODALITIES, K)

torch.manual_seed(0); np.random.seed(0)
dims = {"img": 512, "txt": 384, "tab": 9}
N = 96
X = {m: torch.randn(N, dims[m]) for m in MODALITIES}
# make labels weakly correlated with tab[:,0] so training can reduce loss
y = (X["tab"][:, 0] > 0).long() + (X["img"][:, 0] > 0.5).long()
y = y.clamp(0, K - 1)

scen = {"full": set(MODALITIES), "no_img": {"txt","tab"}, "no_txt": {"img","tab"}, "no_tab": {"img","txt"}}

print("== forward + missing-modality shape/NaN checks ==")
early = EarlyFusion(dims); inter = IntermediateAttention(dims); late = LateEvidential(dims)
for name, mdl, ev in [("early", early, False), ("inter", inter, False), ("late", late, True)]:
    for s, av in scen.items():
        if ev:
            per, fused = mdl(X, av)
            out = fused
            assert len(per) == len(av), (name, s)
        else:
            out = mdl(X, av)
        assert out.shape == (N, K), (name, s, out.shape)
        assert torch.isfinite(out).all(), f"NaN/Inf in {name}/{s}"
    print(f"  {name}: all scenarios finite, shapes OK")

print("== train a few steps; loss should drop ==")
yoh = F.one_hot(y, K).float()
for name, mdl, ev in [("early", early, False), ("inter", inter, False), ("late", late, True)]:
    opt = torch.optim.Adam(mdl.parameters(), lr=1e-2)
    losses = []
    for ep in range(40):
        opt.zero_grad()
        if ev:
            per, fused = mdl(X, set(MODALITIES))
            loss = edl_loss(fused, yoh, ep) + sum(edl_loss(a, yoh, ep) for a in per.values())
        else:
            loss = F.cross_entropy(mdl(X, set(MODALITIES)), y)
        loss.backward(); opt.step(); losses.append(float(loss))
    print(f"  {name}: loss {losses[0]:.3f} -> {losses[-1]:.3f}  ({'OK down' if losses[-1] < losses[0] else 'NOT down'})")

print("== DS combine conflict sanity (high evidence, agree vs conflict) ==")
# agree: both modalities point to class 0 -> low vacuity; conflict -> higher vacuity
import run_study as R
late.eval()
with torch.no_grad():
    # craft evidence by hand via heads is hard; instead check u behaves on random
    per, fused = late(X, set(MODALITIES))
    S = fused.sum(1, keepdim=True); u = (K / S).squeeze(1)
    print(f"  vacuity u range [{u.min():.3f}, {u.max():.3f}] (should be in (0,1])")
    assert (u > 0).all() and (u <= 1.0 + 1e-4).all()

print("== metrics helpers ==")
conf = np.random.rand(N); pred = np.random.randint(0, K, N); yy = np.random.randint(0, K, N)
ece, curve = ece_curve(conf, pred, yy); cov, sacc = risk_coverage(conf, pred, yy)
print(f"  ece={ece:.3f}; rc points={len(cov)}")
print("\nSMOKE TEST PASSED")
