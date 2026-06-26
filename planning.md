# Planning: Bayesian Model Comparison for Disambiguating Null Effects in AI Alignment Interventions

## Motivation & Novelty Assessment

### Why This Research Matters
AI alignment papers routinely report that an intervention "had no significant effect" on a
misalignment behavior (sycophancy, jailbreak susceptibility, alignment faking). Under
frequentist NHST a non-significant *p* is **uninterpretable**: it conflates (a) the model is
genuinely robust, (b) the intervention was too weak, and (c) the experiment was too
small/noisy to detect anything. Mistaking (b)/(c) for (a) means shipping a *false sense of
safety* — a safety-critical error. A method that tells these three apart, with calibrated
evidence, directly improves how the field reads its own null results.

### Gap in Existing Work (from literature_review.md)
- No existing work applies **formal Bayesian model comparison to triage alignment null
  results** into robustness / weak-intervention / insensitive-design.
- Alignment evals live in the **small-effect / large-n** regime where Smithson (2019) shows
  bare point-null Bayes factors mislead ("Lindley cases"). Using ROPE + Bayes-factor functions
  here is novel and directly motivated.
- SBC calibration of Bayes-factor null tests has only been shown on psychology-style continuous
  data — **not on alignment-shaped binomial (per-behavior) data**.

### Our Novel Contribution
A reproducible **3-way diagnostic** (regimes A/B/C) built from a ROPE + Bayes-factor-function
decision rule, validated against **ground truth via simulation**, benchmarked against the two
standard frequentist readings of a null (NHST and TOST equivalence), calibrated with SBC, and
applied to **real LLM alignment data** (JailbreakBench artifacts + a live sycophancy
intervention run through a real model API).

### Experiment Justification
- **Exp 1 — Simulation with ground truth (PRIMARY):** the *only* way to measure whether the
  method "reliably distinguishes" the three regimes is to know the true regime. Scores 3-way
  classification accuracy vs NHST/TOST. Tests the core hypothesis.
- **Exp 2 — SBC calibration:** a method can be accurate on average yet miscalibrated. SBC on
  binomial alignment-shaped data checks the Bayes factors are trustworthy (Schad 2019; "How
  accurate are BF-based null tests?" 2024).
- **Exp 3 — JailbreakBench case study (REAL data):** demonstrates the diagnostic on real
  per-behavior binary outcomes (n=100) — shows which small between-model ASR gaps are "genuine
  equivalence" vs "underpowered," the exact distinction the hypothesis targets.
- **Exp 4 — Live sycophancy intervention (REAL model):** runs a real LLM with/without an
  anti-sycophancy intervention on Perez-2022 items, producing an authentic possibly-null
  alignment result, and applies the full triage to it.

## Research Question
Can Bayesian hypothesis testing with explicit model comparison (Bayes factors + ROPE +
Bayes-factor functions) **reliably distinguish** genuine robustness (A) from insufficient
intervention strength (B) from experimental-design insensitivity (C) in alignment experiments
reporting null effects — recovering structure that frequentist NHST misses?

## Hypothesis Decomposition
- **H-A (separability):** A ROPE+BF decision rule classifies A/B/C with accuracy well above
  chance (1/3) and above what NHST/TOST can achieve (NHST cannot label C distinctly at all).
- **H-B (NHST blindness):** NHST systematically mislabels regime C (insensitive) as "null,"
  i.e. as if it were A — the dangerous confusion. BF/ROPE flags C as inconclusive instead.
- **H-C (calibration):** the binomial Bayes factors are calibrated under SBC (rank uniformity).
- **H-D (applicability):** the diagnostic yields sensible, defensible verdicts on real
  JailbreakBench and live-model sycophancy data.

Independent variables (simulation): true regime (A/B/C), effect size δ, sample size n, noise.
Dependent variables: BF01/BF10, posterior HDI vs ROPE, NHST p, TOST p, assigned label.

## Proposed Methodology

### Approach
Center on a **simulation study with known regime labels** (the accepted design for "does the
test recover ground truth"), use fast **analytic / conjugate** Bayes factors (JZS t-test BF;
Beta-Binomial Savage–Dickey) so the whole study runs on CPU in minutes, and add **two real-data
case studies**. Heed Smithson: never diagnose "genuine null" from a bare point-null BF — use a
ROPE + the Bayes-factor-function shape.

### Experimental Steps
1. **Simulator** of alignment-intervention experiments, continuous and binomial, drawing data
   under regimes A (true effect in ROPE, adequate n), B (true effect just outside ROPE, adequate
   n), C (real moderate effect but tiny n / high noise → undetectable).
2. **Estimators per experiment:** NHST (t-test / 2-proportion z); TOST equivalence; JZS / Beta-
   Binomial **point-null Bayes factor**; **ROPE+HDI** posterior decision; **Bayes-factor
   function** (BF vs effect size) for the precision/informativeness signal.
3. **3-way classifier:** Kruschke-style ROPE+HDI rule generalized to {accept-null→A,
   reject-null→B, undecided→C}, with the BF magnitude as the continuous evidence axis. Score
   accuracy / confusion vs ground truth; compare to NHST-only and TOST-only mappings.
4. **SBC** for the binomial Bayes factor on alignment-shaped data.
5. **Real case studies:** JailbreakBench between-model ASR contrasts (binomial, n=100); live
   sycophancy intervention via a real model API (with/without intervention), full triage.
6. **Recommendations:** minimum-detectable-effect / required-n curves from the simulation.

### Baselines
- **Frequentist NHST** (the target to beat — the uninterpretable *p* > .05).
- **TOST equivalence** (Lakens 2018 — the *fair* frequentist comparator for "absence of effect").
- **CI/HDI width** as an informal sensitivity diagnostic.
(WAIC/LOO noted as complementary; not central since analytic BFs suffice and are faster.)

### Evaluation Metrics
- **3-way classification accuracy + confusion matrix** vs simulated ground truth (PRIMARY).
- BF01/BF10 and log-BF with Jeffreys/Lee–Wagenmakers labels.
- **NHST↔truth confusion** specifically: rate at which NHST calls regime C "null."
- SBC rank uniformity (KS / histogram).
- Case studies: ASR / sycophancy rate, between-condition BF + verdict.

### Statistical Analysis Plan
α = .05 for NHST/TOST. ROPE defined from a SESOI (continuous: ±0.1 SD; binomial: ±0.05 in
proportion). BF thresholds: BF>3 substantial, >10 strong (Jeffreys). HDI = 95%. Multiple
simulated experiments per cell (≥200) for stable rates; bootstrap/Monte-Carlo CIs on accuracy.
Prior-sensitivity sweep over the JZS scale r and ROPE width.

## Expected Outcomes
Supports hypothesis if: BF/ROPE 3-way accuracy ≫ 1/3 and ≫ NHST's (NHST has no "C" label);
NHST mislabels most C cases as null; binomial BF passes SBC; case studies give sensible verdicts.
Refutes / qualifies if: BF/ROPE cannot separate A from B at realistic n, or is miscalibrated.

## Timeline and Milestones (1h budget, CPU)
- Plan + setup: done. (resources pre-gathered, venv ready)
- Implement simulator + estimators + classifier: ~15 min
- Run Exp 1 (analytic, fast) + Exp 2 SBC: ~10 min
- Exp 3 JBB parse + analysis: ~5 min
- Exp 4 live LLM (small, ~150 calls, cached): ~10 min
- Figures + analysis: ~5 min
- REPORT.md + README.md: ~10 min

## Potential Challenges
- **Bridge sampling slow/unstable** → avoid; use closed-form JZS + conjugate Beta-Binomial BFs.
- **Lindley-case mis-diagnosis** → never use bare point-null BF for "genuine null"; require
  HDI⊂ROPE (Smithson guardrail).
- **API failure / rate limits for Exp 4** → cache responses; if API down, document and rely on
  Exp 1–3 (the JBB data is already real LLM output).
- **A vs B boundary fuzzy** → that fuzziness *is* the science; report confusion honestly.

## Success Criteria
Primary metric (3-way accuracy vs ground truth) reported with CIs; NHST blindness to regime C
quantified; SBC run; ≥1 real-data case study with a concrete triage verdict; all in REPORT.md
with figures, reproducible from `src/` with fixed seeds.
