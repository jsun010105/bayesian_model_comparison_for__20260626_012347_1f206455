# Bayesian Model Comparison for Disambiguating Null Effects in AI Alignment Interventions

A null result on an AI-safety eval (`p > .05`) is ambiguous: it could mean the model is
**genuinely robust (A)**, the intervention was **real but too weak (B)**, or the experiment was
**too underpowered to detect a real effect (C)**. Frequentist NHST cannot tell these apart and
mistakes C for A — a false safety signal. This project builds and validates a **Bayesian
ROPE + Bayes-factor diagnostic** that reliably distinguishes A/B/C.

## Key findings
- **Beats both baselines on ground truth.** On 2,400 simulated experiments the diagnostic
  classifies the three regimes at **0.67 (binomial) / 0.91 (continuous)** vs NHST 0.62/0.64 and
  TOST 0.60/0.85.
- **Fixes the dangerous error.** NHST reads **47–68 % of genuinely-insensitive (C) designs as
  "robust" (A)**; the Bayesian diagnostic does this **0 %** of the time (and TOST 0 % too).
- **Calibrated.** The binomial posterior it relies on passes simulation-based calibration
  (KS p = 0.31–0.89 across n=50/200/800).
- **Works on real data.** On JailbreakBench (real LLM outputs, n=100), of 8 small NHST-non-
  significant ASR gaps it resolves **3 as genuine equivalence (BF01 ≈ 1,700)** and **5 as merely
  underpowered** — a split NHST cannot make. A **live GPT-4o-mini anti-sycophancy intervention**
  (95.3 %→70.7 %) is correctly flagged as a real effect, and subsampling that same effect
  correctly degrades it to "underpowered" below n≈40.
- **Actionable.** Confirming robustness within ±0.05 needs **n > 1200** — so typical n=100
  alignment evals cannot establish robustness in principle.

## Reproduce
```bash
uv venv && source .venv/bin/activate          # isolated env (pyproject.toml)
# stack already installed: pymc, arviz, pingouin, scipy, statsmodels, numpy, pandas, matplotlib
python src/exp1_simulation.py        # primary: 3-way accuracy vs ground truth
python src/exp2_sbc.py               # SBC calibration
python src/exp3_jailbreakbench.py    # real-data case study (datasets/jailbreakbench_artifacts/)
python src/exp4_sycophancy_llm.py    # live LLM (needs OPENROUTER_API_KEY)
python src/exp5_recommendations.py   # required-n curves + real-data sensitivity demo
python src/make_figures.py           # all figures -> figures/
```
Seeds fixed; CPU-only; full run ≈ 6 minutes (Exp 4 makes 300 real API calls).

## Structure
```
src/bayes_methods.py        NHST, TOST, JZS & Beta-Binomial BFs, ROPE+HDI, 3-way classifier
src/exp1..5_*.py            the five experiments
src/make_figures.py         figure generation
results/                    *.json summaries, exp1_per_experiment.csv, exp4 cache
figures/                    fig1..5 (.png)
planning.md                 Phase-0/1 motivation, novelty, design, analysis plan
REPORT.md                   full report (methods, results, analysis, limitations)
literature_review.md, resources.md, papers/, datasets/, code/   pre-gathered resources
```
See **REPORT.md** for full details.
