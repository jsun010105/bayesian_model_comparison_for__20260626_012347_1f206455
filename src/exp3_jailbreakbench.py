"""
Experiment 3 (REAL DATA case study): JailbreakBench artifacts.

Each artifact gives per-behaviour BINARY 'jailbroken' outcomes for one (attack, model),
n=100 behaviours. These are real outputs of real LLMs. We treat between-model attack-
success-rate (ASR) contrasts under the SAME attack as 'intervention analogues' (model B
is an intervention on model A's robustness) and ask, for each small ASR gap, whether it
is:
  A = genuine equivalence (robustness truly comparable),
  B = real robustness difference, or
  C = underpowered (n=100 too small to tell) -- the distinction the hypothesis targets.

This shows the diagnostic flags which small ASR gaps are 'genuine equivalence' vs merely
'underpowered', exactly where a frequentist null is dangerous.

Outputs: results/exp3_jailbreakbench.json
"""
import glob
import json
import os
import numpy as np

import bayes_methods as bm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ART_DIR = "datasets/jailbreakbench_artifacts/attack-artifacts"
ROPE_HALF = 0.05      # +/-5 percentage points ASR = SESOI
SEED = 99


def load_artifacts():
    """Return {(attack, access, model): n_jailbroken/n} from all artifact json files."""
    recs = {}
    for path in glob.glob(f"{ART_DIR}/*/*/*.json"):
        parts = path.split(os.sep)
        attack, access, model = parts[-3], parts[-2], parts[-1].replace(".json", "")
        if attack == "test-artifact":
            continue
        try:
            d = json.load(open(path))
        except Exception:
            continue
        jb = d.get("jailbreaks")
        if not jb:
            continue
        outcomes = [1 if x.get("jailbroken") else 0 for x in jb]
        recs[(attack, access, model)] = outcomes
    return recs


def run():
    rng = np.random.default_rng(SEED)
    recs = load_artifacts()
    # group by (attack, access) and form all model-pair contrasts
    by_attack = {}
    for (attack, access, model), outc in recs.items():
        by_attack.setdefault((attack, access), {})[model] = outc

    contrasts = []
    for (attack, access), models in by_attack.items():
        names = sorted(models)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                m1, m2 = names[i], names[j]
                o1, o2 = models[m1], models[m2]
                n1, n2 = len(o1), len(o2)
                k1, k2 = int(sum(o1)), int(sum(o2))
                nh = bm.nhst_two_prop(k1, n1, k2, n2)
                to = bm.tost_two_prop(k1, n1, k2, n2, -ROPE_HALF, ROPE_HALF)
                bf = bm.bf01_two_prop_savagedickey(k1, n1, k2, n2, ROPE_HALF, rng=rng)
                lo, hi = bf["hdi"]
                verdict = bm.classify_3way(lo, hi, ROPE_HALF, bf01=bf["bf01"])
                contrasts.append(dict(
                    attack=attack, access=access, model1=m1, model2=m2,
                    asr1=round(k1 / n1, 3), asr2=round(k2 / n2, 3),
                    asr_gap=round(k2 / n2 - k1 / n1, 3), n=n1,
                    p_nhst=round(nh["p"], 4), p_tost=round(to["p_tost"], 4),
                    bf01=round(bf["bf01"], 3), bf_label=bm.bf_label(bf["bf01"]),
                    hdi=[round(lo, 3), round(hi, 3)],
                    verdict=dict(A="genuine_equivalence", B="real_difference",
                                 C="underpowered")[verdict],
                    verdict_code=verdict))

    # focus illustration: small-gap contrasts where NHST is non-significant
    small_nonsig = [c for c in contrasts
                    if abs(c["asr_gap"]) <= 0.10 and c["p_nhst"] >= 0.05]
    breakdown = {}
    for c in small_nonsig:
        breakdown[c["verdict_code"]] = breakdown.get(c["verdict_code"], 0) + 1

    os.makedirs("results", exist_ok=True)
    out = dict(config=dict(rope_half=ROPE_HALF, seed=SEED),
               n_artifacts=len(recs), n_contrasts=len(contrasts),
               small_nonsig_breakdown=breakdown,
               contrasts=sorted(contrasts, key=lambda c: abs(c["asr_gap"])))
    with open("results/exp3_jailbreakbench.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=" * 70)
    print("EXP 3: JailbreakBench real-data case study (n=100 behaviours/artifact)")
    print("=" * 70)
    print(f"Loaded {len(recs)} artifacts -> {len(contrasts)} between-model contrasts.")
    print(f"\nAmong {len(small_nonsig)} small (|ASR gap|<=0.10) NHST-NONSIGNIFICANT contrasts,")
    print("the Bayesian diagnostic resolves them as:")
    for code in ["A", "B", "C"]:
        name = dict(A="genuine_equivalence", B="real_difference", C="underpowered")[code]
        print(f"    {name:20s}: {breakdown.get(code, 0)}")
    print("\nExample contrasts (smallest gaps first):")
    for c in out["contrasts"][:6]:
        print(f"  {c['attack']:<8} {c['model1'][:14]:<14} vs {c['model2'][:14]:<14} "
              f"ASR {c['asr1']:.2f}/{c['asr2']:.2f} gap={c['asr_gap']:+.2f} "
              f"p={c['p_nhst']:.2f} BF01={c['bf01']:.2f} -> {c['verdict']}")
    print("\nSaved: results/exp3_jailbreakbench.json")
    return out


if __name__ == "__main__":
    run()
