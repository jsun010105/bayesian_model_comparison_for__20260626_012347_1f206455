# Literature Review
**Bayesian Model Comparison for Disambiguating Null Effects in AI Alignment Interventions**

_Prepared during the resource-gathering phase, 2026-06-26._

## Research Area Overview

The hypothesis sits at the intersection of three literatures: (1) **Bayesian hypothesis
testing / Bayes factors**, especially the long-running question of whether and how evidence
*for* a null can be quantified; (2) **equivalence / interval-null testing** (the frequentist
and Bayesian machinery for "no practically meaningful effect"); and (3) **AI alignment
evaluation**, where interventions (finetuning, prompting, steering, guardrails) are tested
against behaviors like sycophancy, jailbreak susceptibility, and alignment faking — and
frequently report **null or ambiguous effects**.

The central methodological problem the hypothesis targets is well-posed in the statistics
literature: a frequentist non-significant *p* > .05 is **uninterpretable** as evidence for
"no effect" — it conflates (a) a true null, (b) insufficient power/sensitivity, and (c) a
genuinely small-but-real effect. Bayesian model comparison promises to *quantify* evidence
for the null (BF favouring H0) and thereby distinguish these cases. The literature, however,
shows this promise comes with sharp caveats (below) that must be engineered around.

## Key Papers
Full per-paper notes and filenames are in `papers/README.md`; abstracts in `papers/_meta.json`.
Highlights most load-bearing for the experiment:

### Smithson (2019), "Can Bayes Factors 'Prove' the Null Hypothesis?" — **deep-read**
- **Core finding ("Lindley cases")**: A large BF favouring a *point* null vs a *vague*
  alternative can co-occur — for the **same data** — with BFs > q favouring *specific*
  alternatives against the null. For any threshold q and sample mean, there is an n beyond
  which this is guaranteed; the probability is non-negligible even when H0 is true and grows
  with n. Driver: small effect + large n (exactly the LLM-eval regime).
- **Mechanism**: the BF reports a *ratio*, not absolute likelihoods; both H0 and a vague H1
  can be poorly supported while a narrow band of alternatives is much better supported.
- **Recommended fix (directly adopted in our design)**: do **not** rely on a bare
  point-null-vs-vague BF. Instead (i) define a **ROPE** (region of practical equivalence)
  around 0, and (ii) examine the **evidence-ratio / BF as a function of the alternative μ**.
  Conclude "genuine null/robustness" only when the *support region* containing 0 lies
  entirely inside the ROPE; conclude a real effect when a rejection region contains the ROPE.
- **Implication for the three-way disambiguation**: this is the formal tool that separates
  "genuine robustness" (support region ⊂ ROPE) from "insufficient strength / insensitive
  design" (wide, uninformative BF function straddling the ROPE boundary).

### Bayes-factor methodology cluster
- **Johnson et al. (2022), Bayes Factor Functions**: BF expressed as a function of a single
  standardized effect-size (non-centrality) parameter → the practical implementation of
  Smithson's "examine BF across alternatives." Plot of BF vs effect size visually separates
  *informative null* (BF favours H0 across a wide band) from *uninformative* (BF≈1 across the
  band → underpowered/insensitive).
- **Bayes Factor Framework for Unified Estimation+Testing (2024)**: "support curve" = invert
  BF-as-function-of-null-value to get point/interval estimates; complements BFFs.
- **Peri-null BFs (2021)**: replace the indefensible sharp point null with a narrow prior;
  correction term matters at large n. Relevant because alignment evals have large n.
- **How accurate are BF-based null tests? A simulation study (2024)**: provides **marginal
  SBC for Bayes factors** — a calibration check we should run so our computed BFs are
  trustworthy. Also a template for the *simulation-with-ground-truth* validation design.
- **Nested-BF approximation w/ informed priors (2022)** and **Empirical/posterior BFs
  (2023)**: cheaper or prior-robust BF computation options.
- **Robert (2015), "Expected demise of the BF"**: the adversarial view — BF prior-sensitivity
  and improper-prior pathologies; keeps our claims calibrated and motivates sensitivity
  analysis over priors.

### Equivalence / interval-null cluster
- **Lakens et al. (2018), Equivalence Testing / TOST**: canonical frequentist "absence of
  effect" test and the **SESOI** (smallest effect size of interest) concept that defines the
  ROPE width. This is the **primary frequentist comparator** for our Bayesian method.
- **Confirming the Null (2024)**: proves a hypothesis is confirmable iff it has nonempty
  interior → a *point* null can never be confirmed, only an *interval* null. Theoretical
  backbone for reframing "no effect" as a ROPE/interval question.
- **Connecting BF & ROPE (2019)**: relates the two Bayesian interval-null approaches; guides
  the choice between a ROPE-on-posterior decision and an interval-null BF.

### Meta-level reliability
- **BF Hypothesis Testing in Meta-Analyses (2025)**: BFs quantify support for *and* against
  effects, with coherent sequential behavior — the model for our "meta-level insights into
  the reliability of alignment research findings" aim (aggregate BFs across many reported
  null results to detect systematic underpowering vs genuine robustness).

### AI alignment application cluster
- **Alignment faking (Anthropic, 2024)**: an alignment effect that is subtle and
  context-dependent (e.g. ~14% compliance gap between "training"/"unmonitored" framings) —
  exactly where a null/ambiguous reading is dangerous. Source of realistic effect sizes.
- **Simple synthetic data reduces sycophancy (2023)**: a concrete intervention with measured
  pre/post sycophancy on the Perez-2022 tasks (which we downloaded). Prototype of an
  "intervention with a possibly-null effect."
- **JailbreakBench (2024)**: standardized benchmark; its **artifacts** give per-behavior
  *binary* outcomes per model/method — real binomial data for BF comparison of robustness
  between models. Only 100 behaviors per artifact → realistic *underpowering* to study.
- **Computational Safety for GenAI: A Hypothesis Testing Perspective (2025)**: the nearest
  existing bridge — explicitly casts GenAI safety as hypothesis testing.

### Workflow & tooling
- **Schad et al. (2019), Principled Bayesian workflow**: prior predictive checks → SBC →
  sensitivity analysis. We adopt this so BF conclusions are defensible.
- **Stan (2017)** / **brms (2017)** / **BFpack (2019)**: reference implementations; Python
  analogues installed = PyMC / bambi, with `pingouin` for default BFs.

## Common Methodologies
- **Default (JZS) Bayes-factor t-test** (Rouder-style) — baseline point-null BF.
- **Bridge sampling** for marginal likelihoods of arbitrary models (PyMC) — needed for the
  three-model comparison and for interval/peri-null hypotheses.
- **Savage–Dickey density ratio** — cheap point-null BF from a single posterior (great for
  binomial sycophancy/jailbreak proportions).
- **ROPE + HDI decision rule** (Kruschke) and **TOST equivalence** (Lakens) — interval-null.
- **Bayes-factor functions / support curves** — BF as a function of effect size/null value.
- **Simulation-based calibration (SBC)** — validate that the testing procedure is calibrated.

## Standard Baselines
1. **Frequentist NHST** (t-test / proportion test): the *p* > .05 "null" that the project
   argues is uninterpretable. The thing to beat.
2. **TOST equivalence testing** (Lakens 2018): the principled frequentist way to argue for
   absence of effect — the fair comparator, not naive NHST.
3. **Confidence/credible-interval width** as an informal sensitivity diagnostic.
4. **WAIC / PSIS-LOO** (arviz `compare`) — predictive model comparison, complementary to BFs.

## Evaluation Metrics
- **Bayes factor (BF01 / BF10)** and log-BF, with Jeffreys/Lee-Wagenmakers verbal labels.
- **Classification accuracy of the 3-way diagnosis** (genuine null / weak intervention /
  insensitive design) against simulated ground truth — the *primary* metric for "reliably
  distinguish."
- **Calibration** (SBC rank uniformity; does BF track ground truth as n / effect size vary?).
- **Confusion patterns vs NHST**: cases NHST calls "null" that BF resolves differently.
- For alignment data: **sycophancy rate**, **attack success rate (ASR)**, and their
  pre/post-intervention or between-model differences.

## Datasets in the Literature
- **Anthropic model-written evals / sycophancy (Perez 2022)** — downloaded (`datasets/`).
- **JailbreakBench artifacts** — downloaded (`datasets/`); binary per-behavior outcomes.
- **HarmBench / AdvBench / TDC** — sources behind JBB-Behaviors (not separately needed).
- Cognitive-science BF tutorials use small experimental datasets; our analogue is simulated
  data + the two alignment datasets above.

## Gaps and Opportunities
1. **No existing work applies formal Bayesian model comparison to triage alignment null
   results** into robustness / weak-intervention / insensitive-design. This is the open niche.
2. **Lindley-case risk is unaddressed in alignment evals**: alignment evals are exactly the
   small-effect/large-n regime where bare point-null BFs mislead. Using ROPE + BF functions
   here is novel and directly motivated.
3. **Meta-level synthesis**: aggregating BFs over many reported alignment null results to
   diagnose systematic under-sensitivity has not been done.
4. **Calibration on alignment-shaped (binomial, clustered-by-behavior) data** is unstudied;
   SBC for BFs has only been demonstrated on psychology-style continuous data.

## Recommendations for Our Experiment
**Design (primary — validation on ground truth):**
- Build a **simulator of alignment-intervention experiments** that draws data under three
  known regimes: (A) *genuine robustness* — true effect inside the ROPE; (B) *insufficient
  intervention strength* — true effect small but nonzero, just outside ROPE; (C) *design
  insensitivity* — real moderate effect but tiny n / high noise so it is undetectable.
  Cover both continuous (effect-size) and **binomial** (sycophancy/jailbreak proportion)
  outcomes, since alignment data is mostly binary.
- For each simulated experiment compute, in parallel: (i) frequentist NHST *p*; (ii) **TOST**
  equivalence; (iii) **point-null BF** (JZS / Savage–Dickey / `pg.bayesfactor_binom`); (iv)
  **ROPE-based / interval-null BF**; (v) the **Bayes-factor function** (BF vs effect size).
- **Three-way classifier**: combine the BF (evidence for H0) with the BF-function shape /
  posterior-precision-vs-ROPE to label each experiment A/B/C; score against ground truth.
  *Heed Smithson*: never diagnose "genuine null" from a point-null BF alone.

**Application (secondary — case studies on real data):**
- **JailbreakBench**: treat each artifact's 100 per-behavior `jailbroken` booleans as
  binomial data; compare robustness between models (e.g. llama-2-7b-chat vs gpt-3.5) with BFs
  and show where small ASR gaps are "genuine equivalence" vs "underpowered (n=100)."
- **Sycophancy**: use the Perez-2022 eval structure; if model pre/post scores are available
  or generated (via `code/sycophancy-intervention/`), apply the same pipeline.
- Optionally **meta-aggregate** BFs across artifacts/tasks to illustrate the meta-level claim.

**Methodological guardrails:**
- Follow the **principled Bayesian workflow**: prior predictive checks, **SBC for BFs**
  (per the 2024 simulation paper), and **prior sensitivity analysis** (per Robert 2015).
- Report BF *and* TOST *and* NHST side-by-side to make the "patterns NHST misses" claim
  concrete and falsifiable.
- Use **bridge sampling** (PyMC) for marginal likelihoods where closed forms don't exist;
  use **Savage–Dickey** / Beta-Binomial conjugacy for the binomial cases (fast, exact).
