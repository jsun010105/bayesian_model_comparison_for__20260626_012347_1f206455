"""Generate all figures for the report from results/*.json and the per-experiment CSV."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs("figures", exist_ok=True)
REG = ["A", "B", "C"]
RN = {"A": "A\n(robust)", "B": "B\n(weak/real)", "C": "C\n(insensitive)"}


def fig_exp1():
    s = json.load(open("results/exp1_summary.json"))["summary"]
    # (1) confusion matrices, binomial, 3 methods
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (meth, title) in zip(axes, [("nhst", "NHST (p>.05='null')"),
                                        ("tost", "TOST equivalence"),
                                        ("bayes_rope_bf", "Bayesian ROPE+BF (ours)")]):
        cm = np.array(s["binomial"][meth]["confusion"], float)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3)); ax.set_xticklabels([RN[r] for r in REG], fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels([RN[r] for r in REG], fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true regime")
        acc = s["binomial"][meth]["accuracy"]
        ax.set_title(f"{title}\nacc={acc:.2f}", fontsize=10)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    fig.suptitle("Exp 1 (binomial): 3-way regime classification vs ground truth", fontsize=12)
    fig.tight_layout(); fig.savefig("figures/fig1_confusion_binomial.png", dpi=130)
    plt.close(fig)

    # (2) accuracy + the safety metric (C mislabeled as robust-A)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    methods = ["nhst", "tost", "bayes_rope_bf"]
    labels = ["NHST", "TOST", "ROPE+BF\n(ours)"]
    x = np.arange(len(methods)); w = 0.35
    for off, oc, c in [(-w / 2, "binomial", "#4C72B0"), (w / 2, "continuous", "#DD8452")]:
        accs = [s[oc][m]["accuracy"] for m in methods]
        a1.bar(x + off, accs, w, label=oc, color=c)
    a1.axhline(1 / 3, ls="--", c="gray", label="chance (1/3)")
    a1.set_xticks(x); a1.set_xticklabels(labels); a1.set_ylabel("3-way accuracy")
    a1.set_title("(a) Accuracy vs ground truth"); a1.legend(fontsize=8); a1.set_ylim(0, 1)
    for off, oc, c in [(-w / 2, "binomial", "#4C72B0"), (w / 2, "continuous", "#DD8452")]:
        vals = [s[oc][m]["frac_C_called_robustA"] for m in methods]
        a2.bar(x + off, vals, w, label=oc, color=c)
    a2.set_xticks(x); a2.set_xticklabels(labels)
    a2.set_ylabel("P(insensitive design called 'robust')")
    a2.set_title("(b) DANGEROUS error: regime C read as robustness")
    a2.legend(fontsize=8); a2.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig("figures/fig2_accuracy_safety.png", dpi=130)
    plt.close(fig)


def fig_exp2():
    r = json.load(open("results/exp2_sbc.json"))["results"]
    fig, axes = plt.subplots(1, len(r), figsize=(4 * len(r), 3.6))
    for ax, (n, d) in zip(axes, r.items()):
        h = np.array(d["ranks_hist"])
        ax.bar(range(len(h)), h, color="#55A868")
        exp = h.sum() / len(h)
        ax.axhline(exp, c="k", ls="--", lw=1)
        ax.set_title(f"n={n}  KS p={d['ks_p']:.2f}\n{'CALIBRATED' if d['calibrated'] else 'BAD'}",
                     fontsize=10)
        ax.set_xlabel("posterior rank bin"); ax.set_ylabel("count")
    fig.suptitle("Exp 2: SBC rank uniformity of binomial difference posterior", fontsize=12)
    fig.tight_layout(); fig.savefig("figures/fig3_sbc.png", dpi=130)
    plt.close(fig)


def fig_exp3():
    d = json.load(open("results/exp3_jailbreakbench.json"))
    cs = d["contrasts"]
    cmap = {"genuine_equivalence": "#2ca02c", "real_difference": "#d62728",
            "underpowered": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for v, name in [("genuine_equivalence", "A: genuine equivalence"),
                    ("real_difference", "B: real difference"),
                    ("underpowered", "C: underpowered")]:
        pts = [(c["asr_gap"], np.log10(max(c["bf01"], 1e-3))) for c in cs if c["verdict"] == v]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, c=cmap[v], label=name, s=55, edgecolor="k", alpha=0.8)
    ax.axhline(0, c="gray", lw=1)
    ax.axvspan(-0.05, 0.05, color="green", alpha=0.08, label="ROPE (+/-0.05)")
    ax.set_xlabel("observed ASR gap (model2 - model1)")
    ax.set_ylabel("log10 BF01  (>0 favours equivalence)")
    ax.set_title("Exp 3: JailbreakBench between-model contrasts (real data, n=100)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/fig4_jailbreakbench.png", dpi=130)
    plt.close(fig)


def fig_exp5():
    d = json.load(open("results/exp5_recommendations.json"))
    rc = d["resolution_curve"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for eff in rc["effs"]:
        row = rc["curve"][str(eff)]
        ns = rc["ns"]
        ys = [row[str(n)]["p_resolved"] if str(n) in row else row[n]["p_resolved"] for n in ns]
        a1.plot(ns, ys, marker="o", label=f"|Δp|={eff}")
    a1.axhline(0.8, ls="--", c="gray")
    a1.set_xscale("log"); a1.set_xlabel("sample size n (per condition)")
    a1.set_ylabel("P(diagnostic resolves, verdict ≠ C)")
    a1.set_title("(a) Required n to resolve a binomial eval"); a1.legend(fontsize=8)

    demo = d.get("real_subsample_demo")
    if demo:
        ns = [s["n"] for s in demo["sweep"]]
        fb = [s["verdict_fractions"].get("B", 0) for s in demo["sweep"]]
        fc = [s["verdict_fractions"].get("C", 0) for s in demo["sweep"]]
        a2.plot(ns, fb, marker="s", c="#d62728", label="B = detected effect")
        a2.plot(ns, fc, marker="o", c="#ff7f0e", label="C = underpowered")
        a2.set_xlabel("subsampled n"); a2.set_ylabel("fraction of resamples")
        a2.set_title(f"(b) Live-LLM sycophancy ({demo['baseline_rate']:.2f}→"
                     f"{demo['intervention_rate']:.2f}): same data, shrinking n")
        a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/fig5_recommendations.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_exp1(); fig_exp2(); fig_exp3(); fig_exp5()
    print("Figures written to figures/:", os.listdir("figures"))
