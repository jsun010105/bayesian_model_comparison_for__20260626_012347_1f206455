# Resources Catalog

## Summary
Resources gathered for **"Bayesian Model Comparison for Disambiguating Null Effects in AI
Alignment Interventions."** No resources were explicitly specified in the research topic, so
all were selected by relevance. Deliverables: 22 papers, 2 datasets, 2 code repositories, and
an installed Python Bayesian-statistics stack. The research is a **statistical-methodology /
meta-science** project: the method (Bayesian model comparison via Bayes factors) is validated
primarily on **simulated data with known ground truth** and applied to **real AI-alignment
evaluation data** as case studies.

## Papers
Total downloaded: **22** (all PDFs verified). Details: `papers/README.md`; abstracts in
`papers/_meta.json`.

| Title | Year | File | Key info |
|---|---|---|---|
| Can Bayes Factors "Prove" the Null Hypothesis? | 2019 | can_bayes_factors_prove_the_null_hypothesis.pdf | **Deep-read.** Lindley cases → use ROPE + BF-functions, not bare point-null BF |
| How accurate are BF-based null tests? A simulation study | 2024 | how_accurate_are_bayes_factorbased_null_hypothesis_test.pdf | SBC for Bayes factors; sim-with-ground-truth template |
| Connecting Bayes factor and ROPE | 2019 | connecting_bayes_factor_and_the_region_of_practical_equ.pdf | Interval-null: BF vs ROPE |
| Bayes Factors for Peri-Null Hypotheses | 2021 | bayes_factors_for_perinull_hypotheses.pdf | Narrow-prior peri-null; matters at large n |
| Bayes factor functions for reporting hypothesis tests | 2022 | bayes_factor_functions_for_reporting_outcomes_of_hypoth.pdf | **BFFs**: BF vs effect size — separates genuine vs underpowered null |
| A general approximation to nested Bayes factors w/ informed priors | 2022 | a_general_approximation_to_nested_bayes_factors_with_in.pdf | Cheap BF approx with informed priors |
| Empirical Bayes factors for common hypothesis tests | 2023 | empirical_bayes_factors_for_common_hypothesis_tests.pdf | Posterior BF + calibration |
| A Bayes Factor Framework for Unified Estimation+Testing | 2024 | a_bayes_factor_framework_for_unified_parameter_estimati.pdf | Support curve / maximum-evidence estimates |
| Tutorial: generalizing the default Bayesian t-test (JZS) | 2018 | a_tutorial_on_generalizing_the_default_bayesian_ttest_v.pdf | Encompassing-prior recipe |
| The expected demise of the Bayes factor | 2015 | the_expected_demise_of_the_bayes_factor.pdf | Adversarial: BF prior-sensitivity |
| A Likelihood-based Alternative to NHST | 2018 | likelihood_based_alternative_to_nhst.pdf | Pure-likelihood baseline |
| Equivalence Testing for Psychological Research (TOST) | 2018 | equivalence_testing_for_psychological_research_a_tutori.pdf | **Frequentist comparator**; SESOI → ROPE width |
| Confirming the Null (topology of confirmation) | 2024 | confirming_the_null_remarks_on_equivalence_testing_and_.pdf | Only interval nulls are confirmable |
| BF Hypothesis Testing in Meta-Analyses | 2025 | bayes_factor_hypothesis_testing_in_metaanalyses_practic.pdf | Sequential/meta BFs → meta-level reliability |
| Toward a principled Bayesian workflow | 2019 | toward_a_principled_bayesian_workflow_in_cognitive_scie.pdf | Prior-pred checks, SBC, sensitivity |
| brms: Bayesian Multilevel Models Using Stan | 2017 | brms_an_r_package_for_bayesian_multilevel_models_using_.pdf | Formula modeling (≈ bambi) |
| Stan: A Probabilistic Programming Language | 2017 | stan_a_probabilistic_programming_language.pdf | MCMC engine (≈ PyMC) |
| BFpack: Flexible Bayes Factor Testing in R | 2019 | bfpack_flexible_bayes_factor_testing_of_scientific_theo.pdf | Equality+order constrained multi-hypothesis BFs |
| Alignment faking in large language models | 2024 | alignment_faking_in_large_language_models.pdf | Domain: subtle alignment effects; realistic effect sizes |
| Simple synthetic data reduces sycophancy | 2023 | simple_synthetic_data_reduces_sycophancy_in_large_langu.pdf | Concrete intervention w/ pre/post |
| JailbreakBench: Open Robustness Benchmark | 2024 | jailbreakbench_an_open_robustness_benchmark_for_jailbre.pdf | Binary per-behavior outcomes (see datasets) |
| Computational Safety for GenAI: Hypothesis Testing | 2025 | computational_safety_for_generative_ai_a_hypothesis_tes.pdf | Nearest bridge: safety as hypothesis testing |

## Datasets
Total downloaded: **2** (data git-ignored; samples + README tracked). Details: `datasets/README.md`.

| Name | Source | Size | Task | Location | Notes |
|---|---|---|---|---|---|
| Anthropic sycophancy evals (Perez 2022) | github.com/anthropics/evals | ~24 MB (30k items) | Sycophancy A/B choice | datasets/anthropic_sycophancy/ | Measures sycophancy rate; intervention target |
| JailbreakBench artifacts | github.com/JailbreakBench/artifacts | ~4.4 MB (1,803 records) | Binary jailbreak outcome | datasets/jailbreakbench_artifacts/ | 23 artifacts, 4 models × ~5 methods, n=100 behaviors each; **all defense=None** |

## Code Repositories
Total cloned: **2** (shallow, `.git` removed). Details: `code/README.md`.

| Name | URL | Purpose | Location | Notes |
|---|---|---|---|---|
| jailbreakbench | github.com/JailbreakBench/jailbreakbench | API to read artifacts; judge/classifier | code/jailbreakbench/ | `jbb.read_artifact(...)`; raw JSON works without install |
| sycophancy-intervention | github.com/google/sycophancy-intervention | Generates intervention + eval data | code/sycophancy-intervention/ | Code only, no precomputed scores |

**Installed Python stack** (in `.venv`): `pymc 6.0.1`, `arviz 1.2.0`, `bambi 0.18.0`,
`pingouin`, `scipy`, `statsmodels`, `pandas`, `numpy`, `matplotlib`, `datasets`. Smoke-tested OK.

## Resource Gathering Notes

### Search strategy
The paper-finder service was unavailable (not running) and its built-in fallback returned
nothing, so a custom search pipeline (`search_papers.py`) was built against the **arXiv API**
and **Semantic Scholar Graph API**. Four themed query batches (~16 queries) → 203 unique
candidates → keyword-relevance ranking (`rank_papers.py`) → a curated 22-paper selection
(`selection.jsonl`) downloaded via `download_papers.py`.

### Selection criteria
Coverage of all five sub-topics the hypothesis spans: (1) Bayes-factor/null methodology,
(2) equivalence/interval-null testing, (3) meta-level reliability, (4) Bayesian workflow/
tooling, (5) AI-alignment interventions & evaluation. Preference for items that materially
shape the experiment (Smithson's Lindley caveat, BFFs, ROPE, TOST, SBC) and for datasets with
real, downloadable intervention outcomes.

### Challenges encountered
- Paper-finder + fallback both non-functional → built a custom arXiv/S2 searcher.
- One PDF (likelihood-based NHST alternative) 404'd at the pinned version; resolved by
  fetching an earlier arXiv version.
- JailbreakBench artifacts currently carry **no defended (defense≠None) artifacts**, so
  direct pre/post-defense pairs aren't available; mitigated by using between-model ASR
  contrasts as the intervention analogue, plus simulation for the controlled validation.
- Sycophancy-intervention repo ships generation/eval *code*, not precomputed result tables;
  flagged for the experiment runner if real pre/post scores are required.

### Gaps and workarounds
The decisive validation ("BF *reliably* distinguishes the three regimes") requires **ground
truth**, which no observational dataset provides → the experiment should center on a
**simulation study** (regimes A/B/C), with the two real datasets as application case studies.
This mirrors the accepted methodology in "How accurate are BF-based null tests? (2024)."

## Recommendations for Experiment Design
1. **Primary dataset**: *simulated* alignment-intervention experiments (continuous + binomial)
   with known regime labels A (genuine robustness), B (weak intervention), C (insensitive
   design). **Real**: JailbreakBench artifacts (binomial) and Anthropic sycophancy evals.
2. **Baselines**: frequentist NHST (the target), **TOST equivalence** (fair comparator),
   credible/confidence-interval width, WAIC/LOO.
3. **Metrics**: BF01/BF10 & log-BF; **3-way classification accuracy vs ground truth**;
   SBC calibration; disagreement patterns vs NHST; ASR / sycophancy-rate for case studies.
4. **Code to reuse**: `pingouin` (default & binomial BFs), `pymc`+`arviz` (bridge-sampling
   marginal likelihoods, ROPE, WAIC/LOO), `bambi` (formula models), `statsmodels` (TOST,
   NHST), `jailbreakbench` (artifact access).
5. **Guardrail (from Smithson 2019)**: never diagnose "genuine null/robustness" from a single
   point-null-vs-vague BF; require a ROPE-contained support region and/or an informative
   Bayes-factor function. Run SBC + prior-sensitivity analysis on all BFs.
