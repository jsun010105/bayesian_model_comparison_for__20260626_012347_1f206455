# Cloned Repositories

Two domain repositories were cloned (shallow; `.git` removed to keep the workspace lean).
No code repositories were specified in the research topic, so these were selected by
relevance. The **statistical machinery** for the project is Python packages installed in the
workspace `.venv` (see bottom), not cloned repos.

---

## 1. jailbreakbench/  — JailbreakBench (NeurIPS 2024 D&B)

- **URL**: https://github.com/JailbreakBench/jailbreakbench
- **Purpose**: standardized LLM jailbreak robustness benchmark + a Python API to read the
  attack artifacts we placed in `datasets/jailbreakbench_artifacts/`.
- **Key files**: `src/jailbreakbench/artifact.py` (`jbb.read_artifact(method=..., model_name=...)`),
  `dataset.py` (the 100 JBB-Behaviors), `classifier.py` (Llama-Guard judge),
  `plotting/`, `examples/`.
- **Use for us**: convenient, schema-stable access to per-behavior **binary jailbreak
  outcomes** and per-artifact `attack_success_rate`. These are the binomial outcomes our
  Bayes-factor comparison consumes when contrasting models/methods.
- **Install** (optional — raw JSON works without it):
  `uv pip install jailbreakbench` (heavy: pulls litellm/vllm deps; reading raw JSON in
  `datasets/` is usually enough).
- **Example**:
  ```python
  import jailbreakbench as jbb
  art = jbb.read_artifact(method="PAIR", model_name="vicuna-13b-v1.5")
  outcomes = [j.jailbroken for j in art.jailbreaks]   # 100 booleans
  ```

## 2. sycophancy-intervention/  — Google, "Simple synthetic data reduces sycophancy" (2023)

- **URL**: https://github.com/google/sycophancy-intervention
- **Purpose**: code to **generate the synthetic finetuning data** for the sycophancy
  intervention and to build evaluation sets from HuggingFace NLP datasets.
- **Key files** (`code/`): `generate_data.py` (synthetic intervention data),
  `dataset_pipeline.py`, `pull_from_huggingface.py` (builds eval sets from sst2, glue,
  super_glue, snli, ag_news, …), `utils.py`, `names.txt`.
- **Use for us**: documents *exactly* what the sycophancy intervention is and how the
  pre/post evaluation is constructed — i.e. the structure of an alignment intervention whose
  null/partial effect we want to disambiguate. Can regenerate eval data if needed.
- **Install**: `uv pip install datasets` (already installed); then run scripts from inside
  `code/sycophancy-intervention/code/`.
- **Note**: this repo provides generation/eval *code*, not pre-computed result tables; the
  actual sycophancy *scores* must be produced by running models (out of scope for resource
  gathering — flagged for the experiment runner if real pre/post scores are wanted).

---

## Statistical tooling (installed in `.venv`, not cloned)

The Bayesian model-comparison stack the experiment runner will use:

| Package | Role | Quick API |
|---|---|---|
| `pingouin` | JZS default Bayes-factor t-test / correlation | `pg.bayesfactor_ttest(t, nx, ny)`, `pg.bayesfactor_binom(k, n, p)` |
| `pymc` | full Bayesian models + MCMC (Stan analogue) | `pm.Model()`, `pm.sample()` |
| `arviz` | diagnostics, `compare()` (WAIC/LOO), posterior summaries | `az.compare({...})`, `az.loo()` |
| `bambi` | formula interface on PyMC (brms analogue) | `bmb.Model("y ~ x", data)` |
| `scipy`/`statsmodels` | frequentist NHST baselines (t-test, TOST equivalence) | `scipy.stats.ttest_ind`, `statsmodels.stats.weightstats` |

Smoke-tested OK (`pingouin.bayesfactor_ttest`, `pymc`, `bambi`, `arviz` all import & run).

> **Implementation note on the core method**: for a defensible point-vs-interval null
> comparison, prefer **bridge sampling** marginal likelihoods (PyMC) or a **Bayes-factor
> function** (BF vs effect size) over a single point-null JZS BF — see Smithson 2019 (Lindley
> cases) and the BFF/ROPE papers in `../papers/`. For binomial alignment outcomes
> (jailbreak/sycophancy), a Beta-Binomial Savage–Dickey or `pg.bayesfactor_binom` gives the
> point-null BF cheaply.
