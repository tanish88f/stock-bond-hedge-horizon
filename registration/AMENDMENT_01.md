# ZFS Phase 13 — Amendment 01 (disclosed, versioned)

**Date:** 2026-07-03 · **Amends:** PREREGISTRATION.md §4.II.4 (Battery B,
matched-Γ null construction) · **Made before:** any Battery B p-value on any
market was observed (no cross-market data had been passed through Battery B at
the time of this amendment; only the US identification panel — which does not
use Battery B — had been computed, and its numbers were already known from the
frozen corpus).

## What changed

PREREGISTRATION.md §4.II.4 registered Battery B's matched-Γ null as "the frozen
phase10_math construction verbatim … each leg's estimated univariate
autocovariance **to the sample's maximum lag** … Gaussian draws through the PSD
square root." For full-sample daily data (n up to ~6,000 rows) that construction
builds a dense (2n, 2n) covariance matrix (≈12,000×12,000, ≈1.15 GB) and takes
its eigendecomposition (peak working set > 3.5 GB), which is infeasible on the
execution machine (8 GB) — especially concurrently with the Study I simulation.

The matched-Γ null is replaced, for Battery B only, by an **exact joint spectral
synthesis** (Davies–Harte circulant embedding), implemented as
`zfs13_engine.matched_gamma_spectral`, with the univariate autocovariance
preserved to **lag cap L = 252** and zero beyond.

## Why this is a computational fix, not a statistical weakening

1. **Sufficiency of the lag cap.** The signed-component family
   (Δβ̂₂₀, Δβ̂₆₀, Δβ̂₁₂₆, slope, curvature) is a function only of Σ_h for
   h ∈ {1, 20, 60, 126}, and Σ_h uses autocovariances Γ(l) for l < h ≤ 126.
   Autocovariances at lags ≥ 126 do not enter any statistic in the battery.
   L = 252 preserves every lag the statistics can see (a factor of two of
   headroom) and zeros only lags that are provably irrelevant to the test.
2. **Identical PRESERVE/DESTROY semantics.** The sampler preserves (i) each
   leg's univariate autocovariance (to L) and (ii) the contemporaneous Γ(0)
   cross term, while forcing **zero cross-serial autocovariance at all nonzero
   lags** (constant cross-spectrum) — exactly the frozen matched-Γ null's
   contract: concede univariate dynamics and level correlation, test whether the
   cross-serial structure that tilts the map exceeds what those features alone
   produce.
3. **Scale invariance of the statistic.** β_h = (Σ_h)_ER/(Σ_h)_RR is invariant
   to a common rescaling of both legs, so only the *relative* E/R spectral shape
   affects the null distribution; the construction preserves it exactly.
4. **Empirically verified** (`tests/test_equivalence.py::
   test_spectral_matched_gamma_semantics`, and the pre-amendment validation
   log): on a constructed lead–lag world, surrogate per-leg ACF(1) matches the
   input to ≤ 0.003, contemporaneous corr matches to ≤ 0.001, cross-serial
   corr collapses from 0.526 to 0.00, and the true Δβ̂₁₂₆ lies outside the
   surrogate null band — the null rejects the real tilt exactly as a matched-Γ
   null must.

## Scope

- Battery A (the frozen v2 gate) is **unchanged** and still runs the frozen
  `zfs_validation/surrogates.py` per-series AR(1) matched null verbatim.
- The pass rule (matched p < 0.05 AND ≥ 2 model-free p < 0.05), the taxonomy,
  the thresholds, and every governance sentence are unchanged.
- No frozen upstream artifact is touched.

## Provenance discipline

This amendment is recorded here, re-hashed in `FREEZE_RECORD.json` (with the
pre- and post-amendment engine hashes), and disclosed in the paper v1.3
changelog. Per the house rule that silent changes are defects, the change is
versioned and public. The replaced full-construction remains available as
`zfs13_engine.matched_gamma_battery` (the frozen phase10_math path) for
window-scale inputs where it is feasible and is what the equivalence gate
tests against the frozen implementation.
