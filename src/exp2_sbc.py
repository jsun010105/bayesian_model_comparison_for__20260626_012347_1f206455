"""
Experiment 2: Simulation-Based Calibration (SBC) of the binomial posterior used by
the ROPE+BF diagnostic, on alignment-shaped (per-behaviour binary) data.

A method can be accurate on average yet miscalibrated. SBC (Talts 2018; Schad 2019;
"How accurate are BF-based null tests?" 2024) checks that the posterior of the effect
(here the proportion difference p2 - p1, which the ROPE decision rests on) is
calibrated: if data are generated from the prior, the rank of the true parameter
within its posterior samples must be UNIFORM. Non-uniform ranks => the Bayes factors
and ROPE verdicts built on that posterior are untrustworthy.

Outputs: results/exp2_sbc.json, data for figures.
"""
import json
import os
import numpy as np
from scipy import stats

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 2024
N_TRIALS = 1500
N_POSTERIOR = 999          # so ranks are in 0..999
A_PRIOR, B_PRIOR = 1.0, 1.0


def run():
    rng = np.random.default_rng(SEED)
    out = {}
    for n in [50, 200, 800]:   # behaviours per condition (alignment-eval scales)
        ranks = np.empty(N_TRIALS, dtype=int)
        for t in range(N_TRIALS):
            # draw ground truth from the prior
            p1 = rng.beta(A_PRIOR, B_PRIOR)
            p2 = rng.beta(A_PRIOR, B_PRIOR)
            true_diff = p2 - p1
            # generate data
            k1 = rng.binomial(n, p1)
            k2 = rng.binomial(n, p2)
            # exact conjugate posterior of the difference (Monte Carlo)
            s1 = rng.beta(A_PRIOR + k1, B_PRIOR + n - k1, N_POSTERIOR)
            s2 = rng.beta(A_PRIOR + k2, B_PRIOR + n - k2, N_POSTERIOR)
            post_diff = s2 - s1
            ranks[t] = int(np.sum(post_diff < true_diff))
        # uniformity test on ranks
        u = ranks / N_POSTERIOR
        ks_stat, ks_p = stats.kstest(u, "uniform")
        # chi-square on a coarse histogram (20 bins)
        bins = 20
        counts, _ = np.histogram(ranks, bins=bins, range=(0, N_POSTERIOR + 1))
        expected = N_TRIALS / bins
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        chi2_p = float(1 - stats.chi2.cdf(chi2, bins - 1))
        out[str(n)] = dict(ks_stat=float(ks_stat), ks_p=float(ks_p),
                           chi2=chi2, chi2_p=chi2_p,
                           ranks_hist=counts.tolist(),
                           calibrated=bool(ks_p > 0.05))
    os.makedirs("results", exist_ok=True)
    with open("results/exp2_sbc.json", "w") as f:
        json.dump(dict(config=dict(n_trials=N_TRIALS, n_posterior=N_POSTERIOR, seed=SEED),
                       results=out), f, indent=2)
    print("=" * 70)
    print("EXP 2: SBC calibration of binomial difference posterior")
    print("=" * 70)
    for n, r in out.items():
        verdict = "CALIBRATED" if r["calibrated"] else "MISCALIBRATED"
        print(f"  n={n:>4}: KS={r['ks_stat']:.3f} (p={r['ks_p']:.3f})  "
              f"chi2={r['chi2']:.1f} (p={r['chi2_p']:.3f})  -> {verdict}")
    print("\nSaved: results/exp2_sbc.json")
    return out


if __name__ == "__main__":
    run()
