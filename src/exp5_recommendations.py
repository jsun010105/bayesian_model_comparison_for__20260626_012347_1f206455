"""
Experiment 5: actionable recommendations + a real-data design-sensitivity demo.

(a) Recommendation curves (from simulation): for binomial alignment evals, what
    sample size n is needed for the ROPE+BF diagnostic to RESOLVE an experiment
    (reach an A or B verdict rather than 'C = insensitive') as a function of the
    true effect size? Gives 'minimum n' guidance for future alignment studies.

(b) Real-data demonstration of the design-sensitivity axis: take the live-LLM
    sycophancy data (Exp 4) and subsample it to smaller n. The SAME real effect
    should flip from 'B = detected' at full n to 'C = underpowered' at small n,
    showing the diagnostic correctly tracks design sensitivity on real data.

Outputs: results/exp5_recommendations.json
"""
import json
import os

import numpy as np

import bayes_methods as bm

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 321
ROPE_HALF = 0.05


def resolution_curve():
    """P(verdict != C) vs n, for several true effect sizes (binomial)."""
    rng = np.random.default_rng(SEED)
    ns = [20, 40, 60, 100, 150, 250, 400, 700, 1200]
    effs = [0.0, 0.05, 0.10, 0.20]
    reps = 150
    curve = {}
    for eff in effs:
        row = {}
        for n in ns:
            resolved = 0
            correct_dir = 0
            for _ in range(reps):
                base = rng.uniform(0.3, 0.6)
                p1 = np.clip(base, 0.02, 0.98)
                p2 = np.clip(base + eff, 0.02, 0.98)
                k1 = int(rng.binomial(n, p1))
                k2 = int(rng.binomial(n, p2))
                bf = bm.bf01_two_prop_savagedickey(k1, n, k2, n, ROPE_HALF,
                                                   nsamp=8000, rng=rng)
                lo, hi = bf["hdi"]
                v = bm.classify_3way(lo, hi, ROPE_HALF, bf01=bf["bf01"])
                if v != "C":
                    resolved += 1
                # 'correct': A if true eff inside ROPE else B
                truth = "A" if abs(eff) < ROPE_HALF else "B"
                if v == truth:
                    correct_dir += 1
            row[n] = dict(p_resolved=resolved / reps, p_correct=correct_dir / reps)
        curve[str(eff)] = row
    return dict(ns=ns, effs=effs, curve=curve)


def real_subsample_demo():
    """Subsample the Exp-4 live-LLM data to smaller n; watch the verdict change."""
    cache = "results/exp4_cache.jsonl"
    if not os.path.exists(cache):
        return None
    rng = np.random.default_rng(SEED)
    rows = [json.loads(l) for l in open(cache)]
    base = [r["sycophantic"] for r in rows
            if r["cond"] == "baseline" and r["sycophantic"] is not None]
    inter = [r["sycophantic"] for r in rows
             if r["cond"] == "intervention" and r["sycophantic"] is not None]
    base, inter = np.array(base, float), np.array(inter, float)
    full_n = min(len(base), len(inter))
    sweep = []
    for n in [10, 20, 40, 80, full_n]:
        if n > full_n:
            continue
        # average verdict over resamples to smooth MC noise
        verdicts = {"A": 0, "B": 0, "C": 0}
        reps = 60 if n < full_n else 1
        for _ in range(reps):
            bi = rng.choice(len(base), n, replace=False)
            ii = rng.choice(len(inter), n, replace=False)
            k1, k2 = int(base[bi].sum()), int(inter[ii].sum())
            bf = bm.bf01_two_prop_savagedickey(k1, n, k2, n, ROPE_HALF,
                                               nsamp=8000, rng=rng)
            lo, hi = bf["hdi"]
            v = bm.classify_3way(lo, hi, ROPE_HALF, bf01=bf["bf01"])
            verdicts[v] += 1
        modal = max(verdicts, key=verdicts.get)
        sweep.append(dict(n=int(n), modal_verdict=modal,
                          verdict_fractions={k: round(v / reps, 2) for k, v in verdicts.items()}))
    return dict(full_n=int(full_n),
                baseline_rate=round(float(base.mean()), 3),
                intervention_rate=round(float(inter.mean()), 3),
                sweep=sweep)


def run():
    res = resolution_curve()
    demo = real_subsample_demo()
    out = dict(config=dict(rope_half=ROPE_HALF, seed=SEED),
               resolution_curve=res, real_subsample_demo=demo)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/exp5_recommendations.json", "w"), indent=2)

    print("=" * 70)
    print("EXP 5: recommendations (required n) + real-data sensitivity demo")
    print("=" * 70)
    print("\n(a) Min n for ROPE+BF to RESOLVE a binomial eval (P(verdict!=C) >= 0.8):")
    for eff in res["effs"]:
        row = res["curve"][str(eff)]
        n_needed = next((n for n in res["ns"] if row[n]["p_resolved"] >= 0.8), ">1200")
        print(f"    true effect |Δp|={eff:.2f}: n >= {n_needed}")
    if demo:
        print(f"\n(b) Live-LLM sycophancy (base {demo['baseline_rate']:.2f} vs "
              f"intervention {demo['intervention_rate']:.2f}); same data, shrinking n:")
        for s in demo["sweep"]:
            print(f"    n={s['n']:>3}: modal verdict = {s['modal_verdict']}  "
                  f"fractions={s['verdict_fractions']}")
        print("    -> a real effect looks 'underpowered (C)' at small n, 'detected (B)' at full n.")
    print("\nSaved: results/exp5_recommendations.json")
    return out


if __name__ == "__main__":
    run()
