#!/usr/bin/env python3
# Self-contained demo: why empirical-Bayes variance moderation (the limma idea)
# beats an ordinary t-test on small-sample differential expression. With only a
# few replicates, some null genes get a tiny variance by chance and produce a
# huge t-statistic -- a false positive. Shrinking variances toward a shared
# prior tames exactly those genes.
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from eb_shrink import estimate_prior, moderate

RNG = np.random.default_rng(3)
G = 6000          # genes
N = 3             # replicates per group (small!)
N_DE = 400        # truly differential genes
EFFECT = 2.0
THRESH = 4.0      # |t| cutoff for "significant"


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    true_sd = np.sqrt(RNG.lognormal(0, 0.5, G))
    is_de = np.zeros(G, dtype=bool); is_de[:N_DE] = True
    delta = np.where(is_de, EFFECT, 0.0)
    a = RNG.normal(0.0, true_sd[:, None], size=(G, N))
    b = RNG.normal(delta[:, None], true_sd[:, None], size=(G, N))

    diff = b.mean(1) - a.mean(1)
    df = 2 * N - 2
    s2 = ((a.var(1, ddof=1) + b.var(1, ddof=1)) / 2)            # pooled variance
    se = np.sqrt(s2 * 2.0 / N)
    t_raw = diff / se

    s0_2, d0 = estimate_prior(s2, df)
    s2_mod = moderate(s2, df, s0_2, d0)
    t_mod = diff / np.sqrt(s2_mod * 2.0 / N)

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    # Panel 1: variance shrinkage.
    a1 = ax[0, 0]
    a1.scatter(s2, s2_mod, s=4, alpha=0.2, color="#4C72B0")
    lim = [s2.min(), s2.max()]
    a1.plot(lim, lim, "k--", lw=1, label="no shrinkage")
    a1.axhline(s0_2, color="#C44E52", lw=1.5, label=f"prior s0^2 = {s0_2:.2f}")
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("raw gene variance"); a1.set_ylabel("moderated variance")
    a1.set_title("Variances shrink toward a shared prior"); a1.legend(fontsize=8)

    # Panel 2: null t-statistics -- raw has a heavy tail (false positives).
    a2 = ax[0, 1]
    bins = np.linspace(-8, 8, 60)
    a2.hist(t_raw[~is_de], bins=bins, alpha=0.6, color="#C44E52", label="raw t (null genes)")
    a2.hist(t_mod[~is_de], bins=bins, alpha=0.6, color="#55A868", label="moderated t (null genes)")
    a2.axvline(THRESH, color="k", ls="--", lw=1); a2.axvline(-THRESH, color="k", ls="--", lw=1)
    a2.set_xlabel("t statistic"); a2.set_ylabel("null genes")
    a2.set_title("Moderation calibrates the null"); a2.legend(fontsize=8)

    # Panel 3: ROC for detecting true DE, raw vs moderated.
    a3 = ax[1, 0]
    for score, name, c in [(np.abs(t_raw), "raw t", "#C44E52"), (np.abs(t_mod), "moderated t", "#55A868")]:
        fpr, tpr, _ = roc_curve(is_de, score)
        a3.plot(fpr, tpr, color=c, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    a3.plot([0, 1], [0, 1], "k--", lw=1)
    a3.set_xlabel("false positive rate"); a3.set_ylabel("true positive rate")
    a3.set_title("Better ranking of true DE genes"); a3.legend(fontsize=8, loc="lower right")

    # Panel 4: power at a MATCHED false-positive rate (the fair comparison).
    a4 = ax[1, 1]
    target_fpr = 0.01
    thr_raw = np.quantile(np.abs(t_raw[~is_de]), 1 - target_fpr)
    thr_mod = np.quantile(np.abs(t_mod[~is_de]), 1 - target_fpr)
    power_raw = float((np.abs(t_raw[is_de]) > thr_raw).mean())
    power_mod = float((np.abs(t_mod[is_de]) > thr_mod).mean())
    bars = a4.bar(["raw t", "moderated t"], [power_raw, power_mod], color=["#C44E52", "#55A868"])
    a4.set_ylim(0, 1); a4.set_ylabel("power (true DE detected)")
    a4.set_title(f"More power at the same {target_fpr*100:.0f}% false-positive rate")
    for b, v in zip(bars, [power_raw, power_mod]):
        a4.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v*100:.0f}%", ha="center", fontsize=10)

    fig.suptitle("Empirical-Bayes variance shrinkage for small-sample DE (synthetic data)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig("figures/demo.png", dpi=120)

    fr, tr, _ = roc_curve(is_de, np.abs(t_raw)); fm, tm, _ = roc_curve(is_de, np.abs(t_mod))
    pd.DataFrame([{
        "prior_s0_squared": s0_2, "prior_df_d0": d0,
        "power_raw_at_1pct_fpr": power_raw, "power_moderated_at_1pct_fpr": power_mod,
        "auc_raw": auc(fr, tr), "auc_moderated": auc(fm, tm),
    }]).to_csv("results/summary.csv", index=False)

    print(f"Prior: s0^2={s0_2:.2f}, d0={d0:.2f}")
    print(f"AUC  raw={auc(fr,tr):.3f}  moderated={auc(fm,tm):.3f}")
    print(f"Power at 1% FPR  raw={power_raw*100:.0f}%  moderated={power_mod*100:.0f}%")
    print("Wrote figures/demo.png and results/summary.csv")


if __name__ == "__main__":
    main()
