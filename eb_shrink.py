#!/usr/bin/env python3
# Empirical-Bayes variance moderation for small-sample differential expression,
# the core idea behind limma. numpy only.
import numpy as np


def estimate_prior(s2, df):
    # Estimate the prior variance location (s0^2) and prior degrees of freedom
    # (d0) from the spread of the per-gene sample variances. A tighter spread of
    # log-variances than sampling noise implies a strong prior (large d0).
    z = np.log(s2 + 1e-12)
    s0_2 = float(np.exp(np.median(z)))                 # robust prior location
    # sampling variance of log(chi-square/df) ~ trigamma(df/2); approximate it.
    trigamma = 2.0 / df + 2.0 / df**2                  # cheap approximation
    excess = max(np.var(z) - trigamma, 1e-6)
    d0 = 2.0 * trigamma / excess * df / df             # method-of-moments style
    d0 = float(np.clip(d0, 0.5, 100))
    return s0_2, d0


def moderate(s2, df, s0_2, d0):
    # Posterior (moderated) variance: a weighted blend of the gene's own variance
    # and the shared prior. Moderated t-tests use this in place of s2.
    return (d0 * s0_2 + df * s2) / (d0 + df)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    true_var = rng.lognormal(0, 0.5, 5000)
    s2 = true_var * rng.chisquare(4, 5000) / 4
    s0, d0 = estimate_prior(s2, 4)
    print(f"prior s0^2={s0:.3f} d0={d0:.2f}")
    mod = moderate(s2, 4, s0, d0)
    print("mean raw var:", round(s2.mean(), 3), "mean moderated:", round(mod.mean(), 3))
