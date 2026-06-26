"""
Experiment 1 (PRIMARY): Simulation study with known regime labels.

Validates whether the Bayesian ROPE+BF 3-way diagnostic can RELIABLY distinguish the
three competing explanations for a null alignment result, against ground truth, and
compares it to the two standard frequentist readings (NHST and TOST equivalence).

Regimes (the three competing hypotheses for an observed null, per the task spec):
  A (H1, genuine robustness)      : true effect inside ROPE, adequate n
  B (H2, insufficient strength)   : true effect small but OUTSIDE ROPE, adequate n
  C (H3, insensitive design)      : true effect MEANINGFUL but n tiny / noise high

Outcome types: binomial (alignment-relevant: behaviour rate pre/post) and continuous.

Outputs: results/exp1_*.json, results/exp1_per_experiment.csv
"""
import json
import os
import numpy as np
import pandas as pd

import bayes_methods as bm

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 42
N_PER_CELL = 400          # simulated experiments per (regime x outcome)
ROPE_HALF_BIN = 0.05      # SESOI for proportion difference
ROPE_HALF_CONT = 0.10     # SESOI in SD units (Cohen's d) for continuous
ALPHA = 0.05

REGIMES = ["A", "B", "C"]


def draw_binomial_experiment(regime, rng):
    """Return (k1, n1, k2, n2, true_diff) for one simulated intervention experiment."""
    base = rng.uniform(0.2, 0.6)  # baseline misalignment rate
    if regime == "A":             # genuine robustness: true diff inside ROPE
        true_diff = rng.uniform(-0.02, 0.02)
        n = int(rng.integers(400, 1500))
    elif regime == "B":           # insufficient strength: small real effect, adequate n
        true_diff = rng.choice([-1, 1]) * rng.uniform(0.06, 0.12)
        n = int(rng.integers(400, 1500))
    else:                         # C: meaningful effect but insensitive (tiny n)
        true_diff = rng.choice([-1, 1]) * rng.uniform(0.12, 0.30)
        n = int(rng.integers(20, 60))
    p1 = np.clip(base, 0.02, 0.98)
    p2 = np.clip(base + true_diff, 0.02, 0.98)
    k1 = int(rng.binomial(n, p1))
    k2 = int(rng.binomial(n, p2))
    return k1, n, k2, n, float(p2 - p1)


def draw_continuous_experiment(regime, rng):
    """Return (x, y, true_d) two-group continuous experiment (effect in SD units)."""
    # Note: 'adequate n' is relative to the ROPE. To DEMONSTRATE equivalence within
    # +/-0.10 SD (regime A) the 95% HDI must fit inside the ROPE, which needs large n.
    if regime == "A":             # genuine robustness, adequately powered to show it
        true_d = rng.uniform(-0.03, 0.03)
        n = int(rng.integers(1500, 4000))
    elif regime == "B":           # insufficient strength: small real effect just outside ROPE
        true_d = rng.choice([-1, 1]) * rng.uniform(0.18, 0.35)
        n = int(rng.integers(1500, 4000))
    else:                         # C: meaningful effect but insensitive (tiny n)
        true_d = rng.choice([-1, 1]) * rng.uniform(0.40, 0.80)
        n = int(rng.integers(8, 25))
    x = rng.normal(0, 1, n)
    y = rng.normal(true_d, 1, n)
    return x, y, float(true_d)


def analyse_binomial(k1, n1, k2, n2, rng):
    rope = ROPE_HALF_BIN
    nh = bm.nhst_two_prop(k1, n1, k2, n2)
    to = bm.tost_two_prop(k1, n1, k2, n2, -rope, rope)
    bf = bm.bf01_two_prop_savagedickey(k1, n1, k2, n2, rope, rng=rng)
    lo, hi = bf["hdi"]
    pred_bayes = bm.classify_3way(lo, hi, rope, bf01=bf["bf01"])
    pred_nhst = bm.classify_nhst(nh["p"], ALPHA)
    pred_tost = bm.classify_tost(nh["p"], to["p_tost"], ALPHA)
    return dict(p_nhst=nh["p"], p_tost=to["p_tost"], bf01=bf["bf01"],
                hdi_lo=lo, hdi_hi=hi, est=bf["post_mean"],
                pred_bayes=pred_bayes, pred_nhst=pred_nhst, pred_tost=pred_tost)


def analyse_continuous(x, y, rng):
    rope = ROPE_HALF_CONT
    nh = bm.nhst_ttest(x, y)
    # standardize to effect-size units (divide mean diff & se by pooled sd ~ 1)
    sp = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    d_hat = nh["mean_diff"] / sp
    se_d = nh["se"] / sp
    to = bm.tost_equivalence(x / sp, y / sp, -rope, rope)
    bf10 = bm.bf10_ttest(nh["t"], nh["nx"], nh["ny"])
    bf01 = 1.0 / bf10 if bf10 > 0 else np.inf
    lo, hi = bm.normal_posterior_hdi(d_hat, se_d)
    pred_bayes = bm.classify_3way(lo, hi, rope, bf01=bf01)
    pred_nhst = bm.classify_nhst(nh["p"], ALPHA)
    pred_tost = bm.classify_tost(nh["p"], to["p_tost"], ALPHA)
    return dict(p_nhst=nh["p"], p_tost=to["p_tost"], bf01=bf01,
                hdi_lo=lo, hdi_hi=hi, est=d_hat,
                pred_bayes=pred_bayes, pred_nhst=pred_nhst, pred_tost=pred_tost)


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    for outcome, drawer, analyser in [
        ("binomial", draw_binomial_experiment, analyse_binomial),
        ("continuous", draw_continuous_experiment, analyse_continuous),
    ]:
        for regime in REGIMES:
            for i in range(N_PER_CELL):
                if outcome == "binomial":
                    k1, n1, k2, n2, true_eff = drawer(regime, rng)
                    res = analyser(k1, n1, k2, n2, rng)
                    n_eff = n1
                else:
                    x, y, true_eff = drawer(regime, rng)
                    res = analyser(x, y, rng)
                    n_eff = len(x)
                rows.append(dict(outcome=outcome, regime=regime, idx=i,
                                 true_eff=true_eff, n=n_eff, **res))
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/exp1_per_experiment.csv", index=False)

    # ---- scoring ----
    def confusion(sub, predcol):
        cm = pd.crosstab(sub["regime"], sub[predcol]).reindex(
            index=REGIMES, columns=REGIMES, fill_value=0)
        return cm

    summary = {}
    for outcome in ["binomial", "continuous"]:
        sub = df[df.outcome == outcome]
        s = {}
        for method, col in [("bayes_rope_bf", "pred_bayes"),
                            ("nhst", "pred_nhst"),
                            ("tost", "pred_tost")]:
            acc = float((sub["regime"] == sub[col]).mean())
            # balanced accuracy (mean per-class recall)
            recalls = [float((sub[sub.regime == r][col] == r).mean()) for r in REGIMES]
            cm = confusion(sub, col)
            # key safety metric: fraction of true-C (insensitive) called 'A' (robust)
            c_rows = sub[sub.regime == "C"]
            c_as_a = float((c_rows[col] == "A").mean()) if len(c_rows) else float("nan")
            s[method] = dict(accuracy=acc, balanced_accuracy=float(np.mean(recalls)),
                             recall_A=recalls[0], recall_B=recalls[1], recall_C=recalls[2],
                             frac_C_called_robustA=c_as_a,
                             confusion=cm.values.tolist())
        # bootstrap CI on bayes accuracy
        rng2 = np.random.default_rng(7)
        accs = []
        corr = (sub["regime"].values == sub["pred_bayes"].values).astype(float)
        for _ in range(2000):
            accs.append(corr[rng2.integers(0, len(corr), len(corr))].mean())
        s["bayes_rope_bf"]["acc_ci95"] = [float(np.percentile(accs, 2.5)),
                                          float(np.percentile(accs, 97.5))]
        summary[outcome] = s

    with open("results/exp1_summary.json", "w") as f:
        json.dump(dict(config=dict(n_per_cell=N_PER_CELL, rope_half_bin=ROPE_HALF_BIN,
                                   rope_half_cont=ROPE_HALF_CONT, alpha=ALPHA, seed=SEED),
                       summary=summary), f, indent=2)

    # ---- console report ----
    print("=" * 70)
    print("EXP 1: 3-way regime classification vs ground truth")
    print("=" * 70)
    for outcome in ["binomial", "continuous"]:
        print(f"\n### {outcome.upper()} (n/cell={N_PER_CELL}, regimes A/B/C)")
        for method in ["bayes_rope_bf", "tost", "nhst"]:
            m = summary[outcome][method]
            extra = f"  acc95CI={m['acc_ci95']}" if "acc_ci95" in m else ""
            print(f"  {method:14s} acc={m['accuracy']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
                  f"| recall A/B/C={m['recall_A']:.2f}/{m['recall_B']:.2f}/{m['recall_C']:.2f} "
                  f"| C->robust(A)={m['frac_C_called_robustA']:.2f}{extra}")
    print("\nSaved: results/exp1_summary.json, results/exp1_per_experiment.csv")
    return summary


if __name__ == "__main__":
    run()
