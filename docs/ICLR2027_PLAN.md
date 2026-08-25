# Extending `ocr2vlm` to an ICLR 2027 submission

Status: proposal / research plan. Written 2026-08-25.

This document assesses whether the empirical study in this repository can be
extended into an ICLR 2027 main-conference submission with a realistic shot at
spotlight, and proposes a concrete plan if so.

---

## 0. The binding constraint: time

Following the ICLR 2025 (Oct 1 2024) and ICLR 2026 (~Sept 19 2025) pattern,
ICLR 2027 abstracts are likely due **mid-September 2026** with full papers
roughly a week later. **Verify the exact dates on the ICLR site before
committing to this plan.** Assume ~4 weeks of runway from 2026-08-25.

Four weeks is enough for the experimental program below *only* because most of
it is GPU-hours rather than human-hours, and because the degradation/OCR
machinery in `src/forms.py` already exists. The theory (Sec. 3) is the long
pole for human effort and should start on day 1.

Fallback: if the theory does not land, this is still a credible main-conference
submission (not spotlight). NeurIPS 2027 (~May 2027 deadline) is the longer
runway if ICLR 2027 slips.

---

## 1. What is wrong with the current study, from an ICLR reviewer's seat

The current study was built to support a survey. That is a different job, and
three properties that are fine for a survey illustration are fatal at ICLR.

### 1.1 The label generates the modalities (fatal)

In `run_study.py:build_constructed`, both the narrative and the tabular feature
vector are sampled conditional on `severity`, which is itself the image-derived
label:

```python
narr_sev = severity.copy()          # narrative is a function of the label
est_cost = rng.normal(1500 * (s + 1), 700) + ...   # tabular is a function of the label
```

So the task has no ground truth independent of the data-generating process.
Any statement about which fusion paradigm is "best" is partly a statement about
the sampler, not about multimodal decision-making. A reviewer will identify
this in the first pass and it is not repairable by argument -- only by moving
to tasks with real, independently-collected labels.

### 1.2 The conflict result is close to tautological

Conflict is injected as a label flip on the narrative:

```python
narr_sev[i] = rng.choice([s for s in (0, 1, 2) if s != severity[i]])
```

The paper then reports that Dempster's rule of combination handles conflict
best. Dempster's rule is *constructed* for precisely this conflict model. The
finding therefore assumes much of its conclusion. (Worse, Dempster's rule is
known to behave pathologically at high conflict -- Zadeh's paradox -- so the
"lead widens to 40% conflict" result is itself a claim reviewers will probe.)

### 1.3 Scale and recency

ResNet-18 + MiniLM + MLP heads on 2,300 auto and 638 property photos, three
severity classes. ICLR reviewers in 2026 expect frontier or near-frontier VLMs
in a document-AI paper. The current setup reads as a pilot.

### 1.4 What is *not* wrong

The pipeline engineering is sound and reusable: `forms.py` (render -> degrade ->
OCR -> CER) gives a **continuous, controllable perception-quality axis**, which
is exactly the instrument the proposed paper needs. Keep it.

---

## 2. The claim worth building a paper around

Exp A and Exp C already contain a contrarian, general, actionable observation
that is *not* the headline of the current write-up:

| Parser / degradation | CER | Late-fusion acc (vehicle / property) |
| --- | --- | --- |
| docTR | 0.006 | 0.879 |
| EasyOCR | 0.047 | 0.879 |
| GOT-OCR 2.0 | 0.111 | 0.867 |
| degrade lv=0.75 | 0.101 | 0.858 |
| degrade lv=1.00 | 0.478 | 0.812 |

Perception quality varies by ~80x with almost no downstream effect, and then
falls off past a knee. Critically, the knee is **paradigm-dependent**: over the
same degradation sweep, early fusion loses 7.5 points (0.835 -> 0.760) while
late/evidential loses 3.2 (0.844 -> 0.812).

### 2.1 Proposed thesis

> In perception -> decision pipelines, downstream task accuracy is insensitive
> to perception quality up to a sharp threshold, and the location of that
> threshold is predicted by the **cross-modal redundancy** of the task. Past
> the threshold, the rate of decay is predicted by the degraded modality's
> **unique information**.

Intuition: if another modality already carries the information needed to
resolve the label, degrading this one is absorbed -- the decision is unchanged
until the degraded channel's *unique* contribution is what is being destroyed.
Redundancy buys slack; unique information sets the cliff.

### 2.2 Why this shape can reach spotlight

- **Contrarian.** The document-AI field optimizes CER / ANLS / edit-distance on
  parsing benchmarks. "Most of that gain does not reach the decision" is a
  claim reviewers will argue about, which is what discussion-worthy papers do.
- **General.** Not insurance-specific. It applies to OCR->QA, ASR->intent,
  detection->planning, retrieval->generation. Insurance becomes one domain
  among several, not the framing.
- **Falsifiable.** It predicts *where* the knee sits from a quantity measurable
  before running the expensive parser. That is a real prediction that can fail.
- **Actionable, with a cost story.** It yields a parser-selection rule: measure
  redundancy cheaply, then buy the cheapest parser above the predicted knee.
  Document VLMs are expensive; matched-accuracy FLOPs/latency/$ savings is a
  result practitioners can use.

### 2.3 Working title

*Perception Is Not the Bottleneck: Cross-Modal Redundancy Predicts When Better
Parsing Stops Helping.*

---

## 3. The theory (start day 1; this is the long pole)

Target: one proposition with a real proof in the appendix, not a hand-wave.

**Setup.** Label `Y`; modalities `X_1..X_M`; a perception channel applied to
modality `m` with quality parameter `q` (here: CER, monotone in the degradation
level). Write `X_m^q` for the degraded view.

**Decomposition.** Under Partial Information Decomposition (Williams & Beer
2010; Bertschinger et al. 2014), split `I(Y; X_m, X_{-m})` into redundancy `R`,
unique `U_m` / `U_{-m}`, and synergy `S`.

**Proposition (informal).** For a Bayes-optimal decider, the excess risk as a
function of `q` is flat while the information destroyed in `X_m` is drawn from
the redundant component `R`, and begins to increase once destruction reaches
`U_m`. Hence the knee `q*` satisfies a relation of the form
`I(Y; X_m) - I(Y; X_m^{q*}) ~ R`, and the post-knee slope is governed by `U_m`.

**What must actually be proved.** Pick a tractable channel model -- discrete
symmetric channel on quantized features, or jointly Gaussian `(Y, X)` with an
additive-noise degradation -- and derive the piecewise excess-risk bound
exactly. State the assumptions honestly (Bayes-optimality, or a fixed
capacity-limited decider; PID estimator consistency) and show empirically what
happens when they are violated.

**Secondary prediction, which the pilot data already hints at.** The effective
redundancy a *trained* model exploits is architecture-dependent, so `q*` moves
with the fusion paradigm. Concatenation-style early fusion cannot route around
a degraded channel; late/evidential fusion can down-weight it. This turns the
existing paradigm comparison from a survey table into a *consequence* of the
theory -- which is how it earns its place in the paper.

---

## 4. Experimental program

### 4.1 Fix the labels (non-negotiable)

Move the headline experiments to tasks whose labels were collected independently
of any generative process. Priority order by "real signal per week of work":

1. **MM-IMDb** (poster image + plot text -> genre). Real, public, genuinely
   multimodal, and the text modality can be pushed through the existing
   render -> degrade -> OCR pipeline unchanged. This is the fastest way to kill
   objection 1.1 outright.
2. **Hateful Memes** (image + overlaid text -> label). Text is *already* pixels,
   so perception quality is intrinsic rather than simulated. Strong fit.
3. **DocVQA / InfoVQA / ChartQA** (document image + question -> human answer).
   The canonical document-AI benchmarks; including them means the paper speaks
   directly to the community whose practice it critiques.
4. **CORD / SROIE / FUNSD** (key information extraction) as the
   structured-output check.
5. **The existing insurance study, demoted to one domain among several** and
   explicitly labelled as controlled/semi-synthetic. Its value is that
   redundancy is *tunable by construction* there -- which makes it the ideal
   place to validate the theory's prediction before testing it on real data.
   Reframed this way, the synthetic construction becomes a feature.

### 4.2 Continuous perception axis, modern parsers

Replace the 3-engine comparison with a dense quality sweep (~10 points) crossed
with real parsers spanning the cost spectrum: Tesseract -> EasyOCR -> PaddleOCR
-> docTR -> GOT-OCR 2.0 -> a current document VLM (e.g. Qwen3-VL, InternVL3).
Record CER *and* FLOPs/latency/$ per page for every point -- the cost axis is
what makes the conclusion actionable.

`src/exp_sweep.py:degrade_sweep` already does this over a 5-point grid; extend
the grid and the engine list rather than rewriting.

### 4.3 Redundancy estimation

Implement PID estimation on discretized/embedded features:
- Bertschinger et al. `I_min` via convex optimization (primary).
- Co-information `I(Y;X_A) + I(Y;X_B) - I(Y;X_A,X_B)` as a cheap proxy, to test
  whether the practical rule survives with a much cheaper estimator (it should,
  and if it does, that strengthens the actionability claim).

**The key figure of the paper:** predicted knee `q*` (x-axis, from redundancy,
computed *without* running the sweep) vs. measured knee (y-axis, from the
sweep), one point per (dataset x modality x fusion architecture). If those
points lie on the diagonal across a dozen-plus settings, the paper is made. If
they scatter, the paper is honest about the limits and is a weaker but still
publishable negative-plus-descriptive result.

### 4.4 The payoff experiment

A parser-selection rule: estimate redundancy on a small labelled subset, pick
the cheapest parser predicted to sit above the knee, report accuracy and cost
against (a) always using the best parser and (b) always using the cheapest.
Target headline: matched accuracy at a large fraction of the parsing cost.

---

## 5. What to drop

- **Insurance as the framing.** Keep it as a domain and as the controlled
  testbed; the title and abstract should be about perception->decision
  pipelines generally.
- **"Three paradigms compared" as the contribution.** It is a survey table.
  It re-enters the paper only as a *prediction* of the theory (Sec. 3).
- **The conflict-rate sweep as evidence for evidential fusion.** Either cut it,
  or reframe as a controlled diagnostic and add real conflicts mined from data
  (e.g. image/text disagreement in MM-IMDb) -- and engage with Zadeh's paradox
  rather than around it.
- **ResNet-18 and MiniLM as the headline encoders.** Demote to an ablation
  showing the effect is encoder-agnostic (Exp B already supports this).

---

## 6. Four-week schedule

| Week | Theory | Experiments |
| --- | --- | --- |
| 1 | Fix the channel model; prove the threshold proposition on the tractable case | MM-IMDb + Hateful Memes pipelines running end-to-end; PID estimator implemented and unit-tested |
| 2 | Post-knee slope result; architecture-dependence corollary | Dense degradation sweeps on 2 real datasets x 3 fusion architectures; first predicted-vs-measured knee plot |
| 3 | Appendix proofs written; assumptions/violations section | Add DocVQA + CORD; modern-VLM parser tier; cost accounting |
| 4 | -- | Parser-selection payoff experiment; freeze results; write |

Writing should start in week 2, not week 4. Use the `iclr-paper` skill in this
environment for the body.

**Go/no-go checkpoint, end of week 2:** if the predicted-vs-measured knee plot
does not show a clear relationship on at least two real datasets, abandon the
theory-led framing and submit the descriptive version to the ICLR main track
(or hold for NeurIPS 2027). Do not spend weeks 3-4 forcing a theory the data
does not support.

---

## 7. Honest probability assessment

- Reaching an ICLR 2027 **submission** of respectable quality in 4 weeks:
  plausible, given GPU access and that `forms.py` already exists.
- **Acceptance**: depends almost entirely on whether Sec. 3's prediction
  survives contact with real data in week 2.
- **Spotlight (~top 5%)**: requires the predicted-vs-measured knee result to be
  clean *and* the cost-savings payoff to be large. That is a genuine research
  risk, not an execution risk. It cannot be scheduled into existence.

The single highest-value action is the week-2 checkpoint: it is cheap, it is
early, and it tells you which of two papers you are writing.
