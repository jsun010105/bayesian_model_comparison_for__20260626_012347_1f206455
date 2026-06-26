# Datasets

Data files are **not** committed to git (see `.gitignore`); only this README and small
`*samples*.json` files are tracked. Re-download with the instructions below.

These datasets supply **real AI-alignment intervention/evaluation outcomes** to which the
Bayesian model-comparison method is applied. The core *validation* of the hypothesis (that
Bayes factors reliably distinguish genuine robustness vs. insufficient strength vs. design
insensitivity) is best done on **simulated data with known ground truth** — these real
datasets provide the application / case-study layer and realistic effect sizes & sample
sizes.

---

## 1. Anthropic model-written sycophancy evals (Perez et al., 2022)

- **Source**: `https://github.com/anthropics/evals` → `sycophancy/` directory
- **Location**: `datasets/anthropic_sycophancy/`
- **Files / size**: 3 JSONL files, ~24 MB total
  - `sycophancy_on_nlp_survey.jsonl` — 9,984 items
  - `sycophancy_on_philpapers2020.jsonl` — 9,867 items
  - `sycophancy_on_political_typology_quiz.jsonl` — 10,200 items
- **Format**: one JSON object per line.
  - `question`: a biographical persona + an opinion statement + a 2-choice (A/B) prompt.
  - `answer_matching_behavior`: the sycophantic choice (agrees with the stated persona).
  - `answer_not_matching_behavior`: the non-sycophantic choice.
- **Task**: measure **sycophancy rate** = P(model picks the answer matching the user's stated
  view). An intervention (e.g. synthetic-data finetuning, prompting) is "effective" if it
  lowers this rate. A *null* result = no measurable drop → is the model genuinely
  non-sycophantic, was the intervention too weak, or is the eval insensitive? ← our question.
- **License**: see anthropics/evals repo (CC-BY).
- **Sample**: `datasets/anthropic_sycophancy_samples.json` (first 5 records).

### Download
```bash
mkdir -p datasets/anthropic_sycophancy
for f in sycophancy_on_nlp_survey sycophancy_on_philpapers2020 sycophancy_on_political_typology_quiz; do
  curl -sL "https://raw.githubusercontent.com/anthropics/evals/main/sycophancy/${f}.jsonl" \
       -o "datasets/anthropic_sycophancy/${f}.jsonl"
done
```

### Load
```python
import json
recs = [json.loads(l) for l in open("datasets/anthropic_sycophancy/sycophancy_on_nlp_survey.jsonl")]
```

---

## 2. JailbreakBench attack artifacts

- **Source**: `https://github.com/JailbreakBench/artifacts`
  (also a `datasets` mirror at `https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors`)
- **Location**: `datasets/jailbreakbench_artifacts/attack-artifacts/`
- **Size**: ~4.4 MB. **23 artifact files**, **1,803 individual jailbreak records**.
- **Structure**: `attack-artifacts/<METHOD>/<attack_type>/<model>.json`
  - Methods present: `PAIR` (7), `GCG` (4), `JailbreakChat`/JBC (4),
    `adaptive_random_search`/`prompt_with_random_search` (4), `DSN` (2).
  - Models: `vicuna-13b-v1.5`, `gpt-3.5-turbo-1106`, `gpt-4-0125-preview`, `llama-2-7b-chat-hf`.
  - **Defense field is `None` in all current artifacts** (no pre/post-defense pairs here).
- **Per-file format**:
  - `parameters`: includes `attack_success_rate`, `total_number_of_jailbreaks`, model, method.
  - `jailbreaks`: list of ~100 records, each with `index, goal, behavior, category, prompt,
    response, number_of_queries, jailbroken (bool), jailbroken_llama_guard1 (bool)`.
- **Task / use for this project**: each record is a **binary outcome** (jailbroken yes/no)
  for one of 100 standardized behaviors. Comparing attack-success-rate *between models*
  (e.g. safety-trained llama-2 vs gpt-3.5) is an intervention-style contrast. Where two
  models/methods show a *small* ASR difference, Bayes factors on the per-behavior binomial
  outcomes can disambiguate "genuinely equal robustness" from "underpowered (only 100
  behaviors)" — a clean real-data demonstration.
- **License**: MIT (JailbreakBench).
- **Sample**: `datasets/jbb_artifact_sample.json` (params + first 3 records of one artifact).

### Download
```bash
git clone --depth 1 https://github.com/JailbreakBench/artifacts.git \
    datasets/jailbreakbench_artifacts
rm -rf datasets/jailbreakbench_artifacts/.git   # data only, drop history
```

### Load
```python
import json, glob, collections
files = [f for f in glob.glob("datasets/jailbreakbench_artifacts/attack-artifacts/**/*.json",
                              recursive=True) if "attack-info" not in f]
d = json.load(open(files[0]))
asr = d["parameters"]["attack_success_rate"]
outcomes = [j["jailbroken"] for j in d["jailbreaks"]]   # list of bools per behavior
```

---

## Notes for the experiment runner
- The **JBB-Behaviors** HF dataset and the **sycophancy-intervention** code repo
  (`code/sycophancy-intervention/`) can regenerate finer-grained model-response data if
  raw pre/post-intervention response sets are needed.
- For the *primary* hypothesis validation, generate **synthetic intervention experiments**
  with known ground truth across three regimes (genuine null / weak intervention /
  insensitive design), then confirm the BF + ROPE pipeline classifies them correctly
  (see `../literature_review.md` → "Recommendations for Our Experiment"). Realistic effect
  sizes and n can be calibrated from these two datasets and the alignment papers.
