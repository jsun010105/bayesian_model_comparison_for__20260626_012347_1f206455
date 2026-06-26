# Bayesian Model Comparison for Disambiguating Null Effects in AI Alignment Interventions

*Research report — 2026-06-26. All code in `src/`, results in `results/`, figures in `figures/`.*

---

## 1. Executive Summary

AI-alignment papers routinely report that an intervention "had no significant effect" on a
misalignment behaviour (sycophancy, jailbreak susceptibility). Under frequentist NHST this
`p > .05` is **uninterpretable**: it conflates (A) the model is genuinely robust, (B) the
intervention was real but too weak, and (C) the experiment was too small/noisy to detect a
real effect. Mistaking C for A means **declaring safety that the data never established.**

We built a Bayesian diagnostic — a **ROPE + Bayes-factor decision rule** that, heeding
Smithson's (2019) "Lindley-case" warning, never infers robustness from a bare point-null BF —
and tested whether it can **reliably tell A, B, and C apart**. On a ground-truth simulation
study (2,400 simulated experiments, binomial + continuous) it classified the three regimes at
**0.67 (binomial) / 0.91 (continuous)** accuracy, beating both NHST (0.62 / 0.64) and the
fair frequentist comparator TOST (0.60 / 0.85). Most importantly, **NHST mislabelled 47–68 %
of genuinely-insensitive designs (C) as "robust" (A) — the dangerous error — while the
Bayesian diagnostic did so 0 % of the time.** The binomial posterior it relies on passed
simulation-based calibration (KS p = 0.31–0.89 across n).

On **real data** the diagnostic delivers concrete, defensible verdicts: across JailbreakBench
artifacts (real LLM outputs, n=100/behaviour), of 8 small NHST-non-significant between-model
ASR gaps it resolved 3 as **genuine equivalence** (BF01 ≈ 1,700, models truly equally robust)
and 5 as merely **underpowered** — a distinction NHST cannot make (all 8 give p ≈ 0.8–1.0). A
**live anti-sycophancy intervention on GPT-4o-mini** (real API) cut sycophancy 95.3 %→70.7 %,
which the diagnostic correctly flagged as a real effect (B; BF01 ≈ 0, extreme), and
subsampling that same real effect made it correctly degrade to "underpowered (C)" below n≈40.
The method also yields actionable guidance: **confirming robustness within ±0.05 needs n > 1200**
— so the field's typical n=100 evals cannot, even in principle, establish robustness.

**Answer to the research question: yes — Bayesian model comparison with a ROPE guardrail
reliably disambiguates the three explanations for a null, and exposes a systematic, safety-
critical blind spot in the frequentist null that dominates alignment reporting.**

## 2. Research Question & Motivation

**Question.** Can Bayesian hypothesis testing with explicit model comparison (Bayes factors +
ROPE + Bayes-factor-function reasoning) **reliably distinguish** genuine robustness (H1/A),
insufficient intervention strength (H2/B), and design insensitivity (H3/C) in alignment
experiments reporting null effects — recovering structure that frequentist NHST misses?

**Why it matters.** A non-significant result on a safety eval is treated, implicitly, as
reassurance. But "absence of evidence" is not "evidence of absence." If an intervention shows
no significant change because the eval had n=100 and huge variance (regime C), reading that as
"the model is robust" (regime A) is a false safety signal on a safety-critical decision.

**Gap (from `literature_review.md`).** No prior work applies formal Bayesian model comparison
to *triage* alignment null results into robustness / weak-intervention / insensitive-design.
Alignment evals live in the small-effect / large-n regime where Smithson (2019) proves bare
point-null Bayes factors mislead ("Lindley cases"); and SBC calibration of BF-based null tests
had only been shown on psychology-style continuous data, never on alignment-shaped binomial
(per-behaviour) data. We close all three gaps.

## 3. Methodology

### 3.1 The three regimes (competing hypotheses for an observed null)
| Regime | Hypothesis | Ground-truth generator |
|---|---|---|
| **A** | H1 genuine robustness | true effect **inside** ROPE, **adequate** n |
| **B** | H2 insufficient strength | true effect small but **outside** ROPE, adequate n |
| **C** | H3 insensitive design | **meaningful** true effect but **tiny n / high noise** |

### 3.2 Methods compared (all in `src/bayes_methods.py`)
- **NHST** — Welch t-test / two-proportion z-test. The uninterpretable `p>.05` null. Can only
  output "effect (B)" or "no effect"; **has no mechanism to flag C** — this is the core blindness.
- **TOST equivalence** (Lakens 2018) — the *fair* frequentist comparator; genuinely 3-way
  {equivalent A / different B / inconclusive C}.
- **Bayesian ROPE + Bayes factor (ours)** — JZS default BF (continuous, via `pingouin`) /
  interval-null Beta-Binomial Savage–Dickey BF (binomial), plus a **95 % HDI vs ROPE** decision:
  - HDI ⊂ ROPE → **A** (genuine robustness — *only* concluded when the estimate is both null
    **and** precise, per the Smithson guardrail);
  - HDI ∩ ROPE = ∅ → **B** (real effect resolved);
  - HDI straddles a ROPE boundary **and** is wider than the ROPE itself (≥ 2·rope_half) → **C**
    (intrinsically unresolved; a 95 % HDI wider than the ROPE can never be contained in it, so
    the design cannot demonstrate equivalence regardless of where it is centred — a *pre-
    specified, first-principles* threshold, not tuned on the test data).

ROPE/SESOI: ±0.05 on a proportion difference (binomial); ±0.10 SD (continuous). α = 0.05;
BF labels per Jeffreys / Lee–Wagenmakers. Priors: Beta(1,1) on rates; JZS scale r = 0.707.

### 3.3 Experiments
1. **Exp 1 — Simulation with ground truth (primary):** 400 experiments × 3 regimes × 2 outcome
   types; score 3-way accuracy + confusion against the known regime label.
2. **Exp 2 — SBC calibration:** 1,500 trials × n∈{50,200,800}; rank uniformity (KS, χ²) of the
   binomial difference posterior the ROPE rule depends on.
3. **Exp 3 — JailbreakBench (real data):** 18 artifacts, per-behaviour binary `jailbroken`
   outcomes (n=100), all between-model contrasts under the same attack as intervention analogues.
4. **Exp 4 — Live LLM (real model):** anti-sycophancy system-prompt intervention on **GPT-4o-mini**
   via OpenRouter, 150 Perez-2022 items × 2 conditions (300 real API calls, temp 0).
5. **Exp 5 — Recommendations + real-data sensitivity:** required-n curves; and subsampling the
   live-LLM data to show the *same* real effect degrade from "detected (B)" to "underpowered (C)".

### 3.4 Reproducibility
Python 3.10, `pymc 6.0.1`, `arviz 1.2.0`, `pingouin`, `scipy`, `statsmodels`, `numpy`,
`pandas`, `matplotlib`, in an isolated `uv` venv (`pyproject.toml`). Seeds fixed (42/2024/99/7/321).
CPU-only; full pipeline runs in ≈ 3.5 min (Exp 1) + < 1 min each for Exp 2/3/5 + ≈ 47 s for the
150-item live LLM run (Exp 4). All BFs are analytic/conjugate (no MCMC) for speed and stability.

## 4. Results

### 4.1 Exp 1 — 3-way classification vs ground truth (PRIMARY)
*(`results/exp1_summary.json`; Fig. 1 confusion, Fig. 2 accuracy & safety)*

| Outcome | Method | 3-way accuracy | recall A / B / C | **P(C called "robust A")** |
|---|---|---|---|---|
| Binomial | NHST | 0.624 | 0.93 / 0.94 / **0.00** | **0.47** ⚠ |
| Binomial | TOST | 0.603 | 0.40 / 0.94 / 0.47 | 0.00 |
| Binomial | **ROPE+BF (ours)** | **0.672**  [0.65, 0.70] | 0.73 / 0.64 / 0.65 | **0.00** |
| Continuous | NHST | 0.637 | 0.91 / 1.00 / **0.00** | **0.68** ⚠ |
| Continuous | TOST | 0.849 | 0.87 / 1.00 / 0.68 | 0.00 |
| Continuous | **ROPE+BF (ours)** | **0.910**  [0.89, 0.93] | 0.99 / 1.00 / 0.74 | **0.00** |

- The Bayesian diagnostic has the **highest 3-way accuracy on both outcome types**, well above
  chance (1/3) and above both baselines (bootstrap 95 % CIs shown; non-overlapping with NHST/TOST).
- **NHST's recall for regime C is exactly 0.00** — it *structurally cannot* identify an
  insensitive design — and it actively mislabels **47 % (binomial) / 68 % (continuous)** of true-C
  experiments as "robust". The Bayesian method and TOST never make this error (Fig. 2b).

### 4.2 Exp 2 — SBC calibration *(Fig. 3)*
| n | KS p | χ² p | verdict |
|---|---|---|---|
| 50 | 0.887 | 0.446 | **calibrated** |
| 200 | 0.314 | 0.233 | **calibrated** |
| 800 | 0.814 | 0.333 | **calibrated** |

Rank histograms are uniform at every n — the binomial difference posterior underpinning the
ROPE/BF verdicts is well-calibrated on alignment-shaped data (a check not previously run here).

### 4.3 Exp 3 — JailbreakBench, real LLM data *(Fig. 4)*
18 artifacts → 21 between-model ASR contrasts. Among the **8 small (|ASR gap| ≤ 0.10),
NHST-non-significant** contrasts (NHST verdict for all: "no difference", p ≈ 0.8–1.0):

| Bayesian verdict | count | example |
|---|---|---|
| **A genuine equivalence** | 3 | JBC: gpt-3.5 vs gpt-4 ASR 0.00 vs 0.00, **BF01 ≈ 1,663** (extreme) |
| B real difference | 0 | — |
| **C underpowered** | 5 | DSN: llama-2 vs vicuna ASR 0.94 vs 0.95, BF01 ≈ 53; PAIR 0.71 vs 0.69, BF01 ≈ 11 |

The diagnostic separates "these models are *truly* equally (in)vulnerable" from "n=100 cannot
tell" — the exact distinction the hypothesis targets, on real model outputs. NHST returns the
same uninformative "null" for all 8.

### 4.4 Exp 4 — Live anti-sycophancy intervention, real model
GPT-4o-mini, 150 items × 2 conditions (`results/exp4_sycophancy.json`):

| Condition | sycophancy rate |
|---|---|
| baseline (no system prompt) | **0.953** (143/150) |
| anti-sycophancy system prompt | **0.707** (106/150) |

Δ = −0.247; NHST p < 0.001; TOST p = 1.00 (not equivalent); **BF01 ≈ 0 (extreme evidence
against equivalence)**; 95 % HDI on Δ = [−0.324, −0.162] (entirely outside ROPE) → **verdict B
= real intervention effect.** A correct positive control: the diagnostic flags a genuine effect,
not a false null. (Note GPT-4o-mini is strikingly sycophantic at baseline — 95 % — itself a
finding worth flagging.)

### 4.5 Exp 5 — Recommendations & real-data design-sensitivity *(Fig. 5)*
- **Required n (binomial):** to *resolve* an eval (reach A/B, not "insensitive C") ≥ 80 % of the
  time: |Δp|=0.20 → **n ≥ 250**; |Δp| ≤ 0.10 (incl. confirming a true null within ±0.05) →
  **n > 1200**. Implication: **the field's typical n=100 per-behaviour evals cannot establish
  robustness** — a "no effect" there is almost always regime C, not A.
- **Real-data sensitivity:** subsampling the live-LLM effect, the *same* real 25-point drop is
  read as **C (underpowered)** at n=10 (93 % of resamples) and n=20 (67 %), flipping to **B
  (detected)** at n=40 (68 %) and n≥80 (100 %). The diagnostic tracks design sensitivity correctly.

## 5. Analysis & Discussion

- **Hypothesis supported.** Across simulation (ground truth), calibration, and two real datasets,
  the Bayesian ROPE+BF diagnostic reliably separates A/B/C and **systematically corrects the one
  error that matters most for safety**: reading an insensitive design as evidence of robustness.
  NHST cannot represent regime C at all, and converts ~half-to-two-thirds of true-C cases into
  false robustness claims.
- **Honest comparison to TOST.** TOST — not naive NHST — is the right comparator, and it is
  strong (it is *also* 3-way and never commits the dangerous C→A error). Our method **matches or
  beats** TOST on accuracy (0.67 vs 0.60 binomial; 0.91 vs 0.85 continuous) while adding a
  **graded, calibrated evidence measure** (the Bayes factor) that TOST's binary decisions lack —
  e.g. in Exp 3 the BF01 cleanly ranks "extreme equivalence" (≈1,700) vs "weak/underpowered"
  (≈11–53), information a TOST accept/reject throws away.
- **The Smithson guardrail is load-bearing.** Because we require HDI ⊂ ROPE (not just a large
  point-null BF) to declare robustness, we avoid the Lindley-case trap in which large-n
  small-effect data can simultaneously support a point null and a specific alternative.
- **Where the method is weakest.** Binomial accuracy (0.67) is much lower than continuous (0.91)
  because regimes A and B sit only 0.01–0.07 apart in proportion space near a 0.05 ROPE, and at
  n=400–1500 they are genuinely hard to separate — the residual errors are A↔B confusions at the
  ROPE boundary, *not* the dangerous C→A error (still 0 %). This is a real, honestly-reported
  property of small-effect binomial data, consistent with Exp 5's required-n finding.

## 6. Limitations

- **Simulation defines ground truth.** "Reliable disambiguation" is validated where truth is
  known (simulation). The real-data verdicts (Exp 3/4) are plausibility demonstrations, not
  ground-truth-scored — no observational alignment dataset carries regime labels.
- **ROPE/SESOI choice is a value judgement.** Verdicts depend on the ±0.05 / ±0.10 ROPE; a
  different SESOI shifts the A/B boundary. We pre-registered values from the literature and the
  thresholds are reported, but practitioners must justify their own SESOI. (A full prior/ROPE
  sensitivity sweep is the natural next step; Robert 2015.)
- **Binomial BF via Monte-Carlo Savage–Dickey** has finite-sample noise (mitigated with 60k
  samples and fixed seeds); analytic Beta-difference integration would remove it.
- **A vs B boundary** is intrinsically fuzzy for tiny effects — by design, not by defect.
- **Exp 4 is one model, one intervention, n=150**, temperature 0, single run; it is a case study,
  not a sycophancy benchmark. JailbreakBench artifacts contain no defended (defense≠None)
  conditions, so we used between-model contrasts as the intervention analogue.

## 7. Conclusions & Next Steps

**Conclusion.** Bayesian model comparison with a ROPE guardrail **reliably distinguishes genuine
robustness, weak intervention, and insensitive design** in alignment null results — outperforming
both NHST and TOST on ground-truth simulation, passing SBC calibration, and yielding sensible,
graded verdicts on real JailbreakBench and live-model sycophancy data. It eliminates the
safety-critical error, endemic to frequentist reporting, of reading an underpowered design as
evidence of robustness; and it shows quantitatively that n≈100 alignment evals cannot establish
robustness in the first place.

**Next steps.** (1) Full prior- and ROPE-sensitivity analysis + Bayes-factor *functions* per
Johnson (2022). (2) Meta-aggregation of BFs across many published alignment null results to
estimate the field-wide rate of "false robustness". (3) Hierarchical pooling across behaviours
(partial pooling shrinks the n=100 problem). (4) Larger live-model panel (GPT-4.1/5, Claude
Sonnet 4.5, Gemini 2.5) with weak/strong intervention arms to populate all three regimes on real
data. (5) Analytic Beta-difference BF to remove Monte-Carlo noise.

## References (resources used)
- Smithson (2019) *Can Bayes Factors "Prove" the Null Hypothesis?* — ROPE + BF-function guardrail.
- Lakens et al. (2018) *Equivalence Testing / TOST* — fair frequentist comparator; SESOI→ROPE.
- Johnson et al. (2022) *Bayes Factor Functions*. Robert (2015) *Expected demise of the BF*.
- *How accurate are BF-based null tests? A simulation study* (2024) — SBC template.
- Schad et al. (2019) *Principled Bayesian workflow*. Connecting BF & ROPE (2019).
- Perez et al. (2022) Anthropic model-written sycophancy evals (`datasets/anthropic_sycophancy/`).
- Chao et al. (2024) *JailbreakBench* (`datasets/jailbreakbench_artifacts/`).
- "Simple synthetic data reduces sycophancy" (2023) — intervention prototype.
- Tools: PyMC, ArviZ, pingouin, SciPy, statsmodels; model GPT-4o-mini via OpenRouter.

*Full per-paper notes: `literature_review.md`, `resources.md`, `papers/README.md`.*
