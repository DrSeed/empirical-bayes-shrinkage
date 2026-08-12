# Empirical-Bayes Variance Shrinkage

You run a differential-expression experiment with three replicates per group — a realistic, common, underpowered design. An ordinary t-test will betray you: a handful of null genes get a freakishly small variance by pure chance, their t-statistic explodes, and they top your results table as false positives. Empirical-Bayes moderation, the engine inside limma, fixes this by letting genes borrow strength from each other.

## Demo Output

![Demo](figures/demo.png)

Produced entirely from simulated data by `demo.py` — 6,000 genes, 3 replicates per group. No downloads.

## Why This Exists

With only a few replicates, the per-gene variance estimate is terrible — it has almost no data behind it. That instability, not biology, drives most small-sample false positives: divide a modest fold change by a variance that happened to land near zero and you get a giant t-statistic for a gene that does nothing. The fix is one of the most elegant ideas in genomics statistics. Across thousands of genes there is information about the *typical* variance, so empirical Bayes fits a prior to that shared distribution and pulls each gene's noisy variance estimate toward it. Genes with implausibly small variances get pulled up (killing their false significance); genes with implausibly large variances get pulled down. The result is a **moderated t-statistic** with a stabilised denominator and extra degrees of freedom — more power *and* fewer false positives at once.

## How It Works

1. **Estimate the prior.** From the spread of all genes' sample variances, estimate the prior location (s0²) and prior degrees of freedom (d0) — how strongly to shrink.
2. **Moderate each variance.** Replace each gene's variance with a weighted blend of its own estimate and the prior: `(d0·s0² + df·s²) / (d0 + df)`.
3. **Recompute the t-statistics** with the moderated variances and compare against the raw t-tests.

The demo then shows the payoff four ways:

1. **Shrinkage.** Raw variances plotted against moderated ones fan in toward the prior line — extreme estimates are reined in.
2. **Calibrated null.** The distribution of t-statistics for the truly-null genes: the raw version has a heavy tail spilling past the significance cutoff (those are the false positives); the moderated version is well-behaved.
3. **Better ranking.** ROC curves for detecting the real DE genes — moderation lifts the area under the curve.
4. **More power at the same false-positive rate.** Matched to a 1% false-positive rate, the moderated test recovers substantially more true DE genes than the raw t-test.

## When NOT to Use This

Moderation borrows strength across genes, so it assumes the genes share a sensible variance distribution; a handful of genes with genuinely unique variance can be over-shrunk. With large sample sizes the per-gene variance is already well estimated and the benefit shrinks to nothing — empirical Bayes is a small-sample rescue, not a universal upgrade. And it corrects the *variance*, not confounding or batch effects, which still need their own handling.

## The Uncomfortable Truth

The most dangerous false positives in a small RNA-seq study are not the noisy, high-variance genes — those look uncertain and you distrust them. They are the low-variance flukes that masquerade as rock-solid hits. An ordinary t-test rewards them; moderation exposes them. If you run differential expression on a few replicates without shrinkage, your top hits are partly an artefact of the variance you failed to estimate.

## Run It

```bash
pip install -r requirements.txt
python demo.py
```

`eb_shrink.py` provides `estimate_prior` and `moderate` for use in your own analyses.

## Further Reading

Inspired by the high-throughput count and testing chapters of *Modern Statistics for Modern Biology* (Holmes & Huber, https://www.huber.embl.de/msmb/) and *Data Analysis for the Life Sciences* (Irizarry & Love). The moderated-variance method is Smyth's limma (2004).

> Demonstrated on synthetic data, so the whole thing is reproducible with no external downloads.
