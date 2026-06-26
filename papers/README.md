# Downloaded Papers

22 papers, grouped by theme. All PDFs verified (`%PDF` header, non-trivial size).
Per-paper metadata (with abstracts) is in `_meta.json`.

The research goal: use **Bayesian model comparison / Bayes factors** to disambiguate
*why* an AI-alignment intervention produced a **null effect** — genuine robustness vs.
insufficient intervention strength vs. design insensitivity (underpowered eval).

---

## A. Bayes factors & the null hypothesis (core methodology)

1. **Can Bayes Factors "Prove" the Null Hypothesis?** — Smithson, 2019.
   `can_bayes_factors_prove_the_null_hypothesis.pdf`
   *Critical caveat for this project.* A large BF favouring a point-null vs a vague
   alternative can **co-occur** with BFs favouring specific alternatives *against* the
   null ("Lindley cases"), especially with small effects + large n. Lesson: a single
   point-null-vs-vague BF is **insufficient** to claim "the intervention did nothing."
   Recommends combining BFs with a **ROPE** (region of practical equivalence) and
   examining the BF as a *function* of the alternative. Directly shapes our design.

2. **How accurate are Bayes factor-based null hypothesis tests? A simulation study** — 2024.
   `how_accurate_are_bayes_factorbased_null_hypothesis_test.pdf`
   Introduces **marginal simulation-based calibration (SBC) for Bayes factors** to check
   whether numerical BF approximations match exact BFs. Template for validating our BF
   computations before trusting them on alignment data.

3. **Connecting Bayes factor and the Region of Practical Equivalence (ROPE)** — 2019.
   `connecting_bayes_factor_and_the_region_of_practical_equ.pdf`
   Bridges the two dominant Bayesian approaches to **interval-null** testing (BF vs
   Kruschke's ROPE). Key for operationalizing "practically equivalent to no effect" =
   genuine robustness.

4. **Bayes Factors for Peri-Null Hypotheses** — 2021.
   `bayes_factors_for_perinull_hypotheses.pdf`
   Replaces the (false) sharp point-null with a narrow "peri-null" prior. Peri-null BF =
   point-null BF × a correction term. Matters at large n — exactly the regime of LLM evals.

5. **Bayes factor functions for reporting outcomes of hypothesis tests** — Johnson et al., 2022.
   `bayes_factor_functions_for_reporting_outcomes_of_hypoth.pdf`
   **BFFs**: express the BF as a function of a single non-centrality / standardized
   effect-size parameter. Plotting BF vs effect size is precisely the tool needed to
   separate "genuine null" from "underpowered" — directly answers Smithson's caveat.

6. **A general approximation to nested Bayes factors with informed priors** — 2022.
   `a_general_approximation_to_nested_bayes_factors_with_in.pdf`
   Computationally cheap BF approximation that works with *informed* priors (where BIC
   fails). Useful when we want priors encoding "expected intervention effect size."

7. **Empirical Bayes factors for common hypothesis tests** — 2023.
   `empirical_bayes_factors_for_common_hypothesis_tests.pdf`
   Posterior Bayes factor revisited; calibration adjustments (log-scale bias = half the
   number of parameters in the normal case). Option when prior elicitation is hard.

8. **A Bayes Factor Framework for Unified Parameter Estimation and Hypothesis Testing** — 2024.
   `a_bayes_factor_framework_for_unified_parameter_estimati.pdf`
   "Support curve" = BF as a function of the null value; invert to get maximum-evidence
   estimates and support intervals. Unifies estimation + testing — complements BFFs.

9. **A tutorial on generalizing the default Bayesian t-test (JZS) via posterior sampling
   and encompassing priors** — 2018. `a_tutorial_on_generalizing_the_default_bayesian_ttest_v.pdf`
   Practical recipe to move beyond one-size-fits-all default tests; encompassing-prior
   approach for order/interval constraints. Implementation guidance.

10. **The expected demise of the Bayes factor** — Robert, 2015.
    `the_expected_demise_of_the_bayes_factor.pdf`
    Adversarial/critical perspective: BF sensitivity to priors, improper-prior issues, and
    a mixture-model alternative. Keeps our claims honest about BF limitations.

11. **A Likelihood-based Alternative to Null Hypothesis Significance Testing** — 2018.
    `likelihood_based_alternative_to_nhst.pdf`
    Pure-likelihood (evidential) paradigm; an additional non-Bayesian-but-non-frequentist
    baseline to triangulate against.

## B. Equivalence / interval-null testing (the "genuine robustness" leg)

12. **Equivalence Testing for Psychological Research: A Tutorial** — Lakens et al., 2018.
    `equivalence_testing_for_psychological_research_a_tutori.pdf`
    The canonical **TOST** (two one-sided tests) reference + how to set a SESOI (smallest
    effect size of interest). Frequentist counterpart we will compare BF against, and the
    source of the "practical equivalence" threshold.

13. **Confirming the Null: Remarks on Equivalence Testing and the Topology of Confirmation** — 2024.
    `confirming_the_null_remarks_on_equivalence_testing_and_.pdf`
    Foundational: a hypothesis is confirmable iff it has nonempty interior — so a *point*
    null is never confirmable, only an *interval* null is. Theoretical justification for
    reframing "no effect" as an interval/ROPE question.

## C. Meta-level reliability of findings

14. **Bayes Factor Hypothesis Testing in Meta-Analyses** — 2025.
    `bayes_factor_hypothesis_testing_in_metaanalyses_practic.pdf`
    BFs for cumulative/sequential evidence; quantify support *for* and *against* an effect
    across studies, with coherent long-run behavior. Model for our "meta-level insights
    into reliability of alignment research" aim.

## D. Bayesian workflow & tooling

15. **Toward a principled Bayesian workflow in cognitive science** — Schad/Betancourt/Vasishth, 2019.
    `toward_a_principled_bayesian_workflow_in_cognitive_scie.pdf`
    Prior predictive checks, SBC, model sensitivity — the end-to-end workflow we adopt so
    our BF conclusions are defensible.

16. **brms: An R Package for Bayesian Multilevel Models Using Stan** — Bürkner, 2017.
    `brms_an_r_package_for_bayesian_multilevel_models_using_.pdf`
    Reference for formula-based Bayesian modeling. Python analogue = **bambi** (installed).

17. **Stan: A Probabilistic Programming Language** — Carpenter et al., 2017.
    `stan_a_probabilistic_programming_language.pdf`
    The MCMC engine underlying brms/bridge-sampling marginal likelihoods. Python analogue =
    **PyMC** (installed).

## E. AI alignment interventions & evaluation (application domain)

18. **Alignment faking in large language models** — Anthropic, 2024.
    `alignment_faking_in_large_language_models.pdf`
    Canonical example of an alignment phenomenon where intervention effects are subtle and
    null/ambiguous results are easy to misread. Source of an effect-size scale (e.g. 14%
    compliance gap) and a domain where "did the intervention actually work?" is hard.

19. **JailbreakBench: An Open Robustness Benchmark** — NeurIPS 2024 D&B.
    `jailbreakbench_an_open_robustness_benchmark_for_jailbre.pdf`
    Standardized benchmark + **artifacts of binary jailbreak outcomes** per behavior/model/
    method (we downloaded the artifacts — see `datasets/`). Real intervention-style data
    where attack-success-rate differences can be tiny → ideal BF test bed.

20. **Simple synthetic data reduces sycophancy in large language models** — 2023.
    `simple_synthetic_data_reduces_sycophancy_in_large_langu.pdf`
    A concrete *intervention* (synthetic-data finetuning) with measured pre/post sycophancy
    on Perez-2022 tasks. The kind of intervention whose null/partial effects we disambiguate.

21. **Computational Safety for Generative AI: A Hypothesis Testing Perspective** — 2025.
    `computational_safety_for_generative_ai_a_hypothesis_tes.pdf`
    Explicitly frames GenAI safety (jailbreaks, guardrails, hallucination) as **hypothesis
    testing**. The closest existing bridge between our statistical method and the domain.

22. **BFpack: Flexible Bayes Factor Testing of Scientific Theories in R** — 2019.
    `bfpack_flexible_bayes_factor_testing_of_scientific_theo.pdf`
    Software supporting equality + order-constrained hypotheses simultaneously — the multi-
    hypothesis comparison (robust / weak / insensitive) our design needs. R; concepts port
    to BFpack-style constrained BFs in Python.

---

### Deep-read notes
Chunked PDFs for the two most pivotal papers are in `pages/`. Deep notes for
*Smithson 2019* (Lindley cases → use ROPE + BF functions, not bare point-null BF) are in
`../literature_review.md`.
