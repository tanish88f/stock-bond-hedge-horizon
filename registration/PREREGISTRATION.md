# ZFS Phase 13 — Identification Frontier and Cross-Market Measurement Replication
## Pre-Registration (frozen before data contact)

Version 1.0 · Authored 2026-07-03 · This document is SHA-256-frozen before any
new-market data is downloaded and before any simulation cell of the registered
grid is executed. The freeze record is `FREEZE_RECORD.json` in this folder.
Nothing in zfs5–zfs12 is modified; earlier phases remain byte-identical.

Phase 13 registers two studies and nothing else:

- **Study I — The identification frontier.** Formalize the frozen
  detectability rule (n_eff = W/h ≥ 10, MDG_h = 2·se(β̂_h) ≤ 0.75) as
  propositions with explicit assumptions, and test the propositions' finite-
  sample content in constructed worlds where the true β_h is known in closed
  form. Synthetic data only.
- **Study II — Cross-market measurement replication.** Run the frozen
  measurement machinery, unmodified, on six country stock–bond pairs. This is
  registered as an **attempted refutation** of the Phase 5 survivor's external
  validity, per the paper's own falsifier list ("a failure of the surrogate
  gate on extended data"). Measurement only: term-structure existence,
  surrogate noise floors, identification panels, current verdict-bearing
  horizons. No alpha, no prediction, no economic claim of any kind.

Both studies are executed once, mechanically judged, and published whatever
the outcome. A RED outcome in either study is published at the same prominence
as a pass, per house rules.

---

## 0. Binding governance (carried verbatim)

**The canonical kill table** (wording v1.2, carried byte-identical; the
canonical file `KILL_TABLE.md` is copied into this folder unchanged):

| # | Claim | Phase | Frozen verdict |
|---|---|---|---|
| 1 | Equity-internal dynamic coupling has unbounded standalone value | SCP | Bounded |
| 2 | Cross-asset source-layer attribution | LCP | Failed in real data |
| 3 | Binary early warning from the Gamma(0)/S(0) kernel | LSP | Failed |
| 4 | Direct hedge-ratio alpha | ZFS Ph. 6 | Failed (frozen Romano–Wolf) |
| 5 | Selection-safe hedge-ratio SPA | ZFS Ph. 6 | Failed |
| 6 | Universal risk overlay | Program A | YELLOW — closed |
| 7 | Aggregate horizon-consistency index (HCI) | Phase 8A | RED — archived |
| 8 | Cross-sectional risk state \|Δβ₁₂₆₋₂₀\| | Phase 9A | RED — closed |
| — | **Survivor:** hedge map is horizon-dependent, measurable in public data, above surrogate noise floors, source-replicated | Phase 5 | **PASS** |

**Frozen finding taxonomy (the only permitted audit verdicts):**
COHERENT · ELEVATED DISAGREEMENT · HORIZON MISMATCH · STALE INPUT · INSUFFICIENT EVIDENCE — ESTIMATOR UNIDENTIFIED

**Frozen identification gates (run before any verdict):** No verdict is issued
at a horizon where n_eff = W/h < 10 or MDG_h = 2·se(β̂_h) > 0.75 hedge-ratio
units, or where the bootstrap CI is non-finite/pathological or coverage < 95%.

**Forbidden-language block (verbatim, all artifacts):** No buy; no sell; no
alpha; no crash prediction; no risk-on/off; no timing signal; no arbitrage; no
trade instruction; no forecast.

**No validation language.** The Phase 5 global verdict line remains
**Validated: NO** (measurement gates PASS, economic gates FAIL, prospective
gate PENDING), under the frozen sentence *"No validation language is permitted
until the prospective gate passes."* Nothing in Phase 13 may be described as
validation of anything; "at validation" refers strictly to the passed
retrospective Phase 5 measurement gates.

**No revival.** Phase 13 introduces no exploitation claim. Nothing here is a
risk state, an index, a signal, or a forecast. The Phase 9A closure sentence
binds: *"The alpha and risk-state search closes permanently; the measurement
paper and audit product remain."* Per-market term structures are reported as
signed components only; no aggregation across markets into any score or index.

**Thresholds are not retuned.** The frozen thresholds (n_eff ≥ 10,
MDG ≤ 0.75, κ = 2, coverage ≥ 95%) are characterized by Study I, not altered
by it. Any Study I finding about the strength or weakness of the guarantees
these thresholds deliver is disclosed as a finding; the thresholds themselves
change only by version increment with a public changelog, which Phase 13 does
not perform.

## 0.1 Disclosure of prior data contact

Before this freeze, the following data was touched, none of it
outcome-informative for either registered study: (i) a connectivity probe
(SPY, 21 daily rows, January 2024) to confirm the download path works; (ii)
the frozen 2026-06-10 panel `data/v2/panel_tradable_pair_primary.csv` was
re-read to validate the Phase 13 engine against the frozen Phase 10 checkpoint
(reproduction of already-published numbers; results in §2). No non-US market
data has been downloaded at freeze time. Engine timing pilots on synthetic
data (timing only, no registered metric inspected) are permitted before the
single registered execution.

## 0.2 Disclosed provenance note on the existence gate (carried into paper v1.3)

During Phase 13 preparation it was found that the released v1.2 paper
describes the frozen existence gate (its Table `tab:surrogate`) as a test of
the five daily signed components under the block-diagonal matched-Γ null,
whereas the hash-frozen artifact that produced those numbers
(`data/v2/results/surrogate_gate.json`) tested **three statistics**
(`slow_cross_lag_mass`, `annual_block_corr_amplitude`, `beta60_minus_beta1`)
on a **weekly-subsampled E/R factor pair** of the long macro panel (1,247
weekly rows, 1997–2026), with a per-series AR(1) matched null, familywise
standardized-max construction, add-one Monte Carlo p, 9,999 replications. The
frozen PASS verdict and the printed p-values are unaffected; the paper's
description of the generating battery is wrong and will be corrected in paper
v1.3 as a disclosed, versioned correction. Phase 13's Battery A (§4.5) is the
exact frozen v2 battery; Battery B is a new, estimator-native battery
registered here. This note is registered before either battery is run on any
new market.

---

## 1. Frozen inputs and implementations

| Artifact | Role | SHA-256 |
|---|---|---|
| `zfs10/src/phase10_math.py` | Frozen estimator: Bartlett Σ_h, β_h, moving-block bootstrap, matched-Γ target | (recorded in FREEZE_RECORD.json) |
| `zfs_validation/surrogates.py` | Frozen v2 battery: factor pair, 3 statistics, 4 nulls, familywise construction | (recorded in FREEZE_RECORD.json) |
| `zfs13/src/zfs13_engine.py` | Phase 13 batched engine (equivalence-gated) | (recorded in FREEZE_RECORD.json) |
| `zfs13/src/zfs13_dgp.py` | Constructed worlds with closed-form truths | (recorded in FREEZE_RECORD.json) |
| `zfs13/tests/test_equivalence.py` | Equivalence gate engine ↔ frozen implementation | (recorded in FREEZE_RECORD.json) |

Estimator definitions are the frozen ones and are not modified: demeaned
within-window returns, full-window normalization, Σ_h = Γ(0) +
Σ_{0<l<h}(1−l/h)(Γ(l)+Γ(l)ᵀ), β_h = (Σ_h)_ER/(Σ_h)_RR, horizons
h ∈ {1, 20, 60, 126} (Study I adds h = 5 for grid resolution; the added
horizon carries no verdict anywhere), W = 252 primary, W ∈ {126, 504}
robustness reported never blended, moving-block bootstrap block length 21,
percentile intervals, se = bootstrap standard deviation (ddof = 1; the v1.2
raw-se convention, not the v1.1 percentile reconstruction).

## 2. Equivalence gate (already passed at freeze; re-run in the single execution)

The batched engine must reproduce, and at freeze does reproduce:
(i) `phase10_math.horizon_statistics` and `bootstrap_statistics` on identical
inputs and identical index streams to ≤ 1e-10 (9/9 pytest assertions);
(ii) the frozen Phase 10 checkpoint on the frozen panel: max abs difference
2.72e-15 across all ten point statistics; bootstrap se/CI for β̂_1 under the
frozen seed 20260612 to ≤ 1e-14 (0.3341923930028852 vs frozen
0.3341923930028853). The single registered execution re-runs this gate and
aborts if it fails.

## 3. Registered new definitions (v1.3, versioned — no frozen artifact defines these numerically)

**Pathology checks.** The frozen artifacts name three flag categories
(non-finite replications, degenerate denominators, boundary mass) but publish
no numeric thresholds. Phase 13 registers, as new versioned definitions: an
interval is pathological iff (a) any bootstrap replication of the statistic is
non-finite, or (b) any replication's rate-leg denominator (Σ̂_h)_RR is
non-finite or ≤ 1e-16, or (c) the fraction of replications farther than 50
interquartile ranges from the median exceeds 0.1%, or (d) se/quantiles are
non-finite. These definitions apply to all Phase 13 outputs and are proposed
(not imposed) for v1.3 artifacts going forward.

**Deterministic seed formula.** seed = first 8 hex digits of
SHA-256("zfs13:<study>:<part1>:<part2>:...") as an integer. All seeds below
use this formula; no seed is chosen after looking at results.

---

## STUDY I — The identification frontier (constructed worlds)

## 4.I.1 Purpose and claims at stake

The frozen rule is currently a Definition. Study I supports its elevation to
propositions: (P1) sampling error of β̂_h scales as n_eff^{-1/2} in the
identified regime and does not vanish when W/h is bounded (fixed-b regime);
(P2) the gate MDG ≤ 0.75 controls the false-coherence rate at materially
mismatched decision points, with guarantee strength depending on the ratio
MDG/gap; (P3) moving-block bootstrap se is a valid uncertainty description
only away from the frontier, with denominator-driven ratio pathologies below
it. The proposition texts are produced by an independent derivation-and-
adversarial-verification process and must state honest assumptions; Study I's
registered metrics below are frozen regardless of what the propositions end up
claiming, and any divergence between theory and simulation is published as a
finding.

## 4.I.2 Worlds (frozen grid; exact parameter values in `zfs13_dgp.py` at the frozen hash)

Eleven parameter sets across five families, leg order (E, R), daily scales
σ_E = 1.1%, σ_R = 0.42%:

- **F0_iid** — iid Gaussian, ρ = 0.20. True map flat: β_h ≡ β_1 ≈ 0.524.
- **F1_crosslag** — VAR(1), rates lead equities, A_ER = c ∈ {0.10, 0.25, 0.50},
  ρ = 0.20. Tilted true map with closed-form β_h.
- **F2_ratedyn** — VAR(1), A_ER = 0.25, rate-leg AR(1) φ ∈ {−0.30, 0.30, 0.60},
  ρ = 0.20. Denominator dynamics (variance-ratio channel).
- **F3_garch** — VAR(1) mean (A_ER = 0.25) with GARCH(1,1) legs
  (E: α=0.08, β=0.90; R: α=0.05, β=0.92), shock correlation 0.20. Truth is
  quasi-analytic: one 4,000,000-day reference path at frozen seed 20260702;
  the truth's own Monte Carlo error is reported.
- **F4_weakrho** — VAR(1), A_ER = 0.25, ρ ∈ {0.40, 0.15, 0.05}. Ratio-noise
  stress (weak-denominator identification).

True β_h for VAR worlds: Γ(0) from the discrete Lyapunov equation,
Γ(l) = A^l Γ(0), exact Bartlett aggregation. Verified at freeze against a
2,000,000-day simulated path (max abs deviation < 0.02, test 4/9).

## 4.I.3 Grid, replication counts, seeds (frozen)

- Windows W ∈ {126, 252, 504, 1008}; horizons h ∈ {1, 5, 20, 60, 126};
  n_eff = W/h from 1.0 to 1008. 220 cells (11 worlds × 4 W × 5 h).
- M = 400 Monte Carlo replications per cell; independent path per replication,
  path seed `("sim", world_id, W, h, rep)`, 500-day burn-in (2,000 for F3).
- Per replication: moving-block bootstrap with B = 400, block 21, seed
  `("simboot", world_id, W, h, rep)`; se, percentile CI, MDG = 2·se, pathology
  flags per §3; identification gates per the frozen rule (coverage gate is
  satisfied by construction in simulation).
- Implanted decision points at every (cell, rep): β_used = β_h,true + g for
  g ∈ {0, 0.375, 0.75, 1.5}, plus the calibration gap g = median MDG of the
  cell (computed mechanically within the same run). Coherence decision:
  |β_used − β̂_h| ≤ 2·se (the frozen κ = 2 criterion).
  - **Gated protocol:** verdict issued only if all identification gates pass;
    otherwise the mandated category INSUFFICIENT EVIDENCE — ESTIMATOR
    UNIDENTIFIED is recorded as a refusal.
  - **Ungated protocol (contrast only):** verdict always issued. This
    reproduces the v1.0 sample-memo behavior whose correction motivated the
    identification release; it exists to quantify the error the gates remove
    and licenses no other use.

## 4.I.4 Registered metrics and acceptance criteria (mechanical)

Per cell: bias, sd, RMSE of β̂_h; median/mean CI width and MDG; CI coverage of
β_h,true; verdict-issuance rate; refusal reasons; pathology rate; false
coherence P(COHERENT | g) and detection P(flag | g) per implanted gap, gated
and ungated; all with Monte Carlo standard errors (M = 400 ⇒ MC-SE ≤ 2.5pp on
any rate).

- **A1 (rate).** Within each linear family (F0, F1, F2, F4), OLS slope of
  log2(median CI width) on log2(n_eff), restricted to cells with n_eff ≥ 10
  and pathology rate < 5%, lies in [−0.65, −0.35]. (Theory: −0.5.)
- **A2 (coverage).** Among cells where gates pass in ≥ 50% of replications,
  mean coverage of the nominal-95% CI ≥ 0.90 in every world. Full coverage
  surface published, including its degradation below n_eff = 10.
- **A3 (false-coherence control).** Gated P(COHERENT | g = 1.5) ≤ 0.10 in
  every world (every cell issuing verdicts in ≥ 50% of reps). The full curve
  over g ∈ {0.375, 0.75, 1.5} and the ungated contrast are published. At
  g = 0.75 (the boundary gap equal to the MDG ceiling) the expected detection
  is only ≈ 50% by construction; the boundary behavior is reported
  descriptively and feeds the paper's honesty discussion of what MDG ≤ g*
  does and does not guarantee.
- **A4 (false mismatch).** Gated P(non-coherent verdict | g = 0) ≤ 0.10 in
  every world (same cell restriction as A3).
- **A5 (MDG calibration).** Detection probability at the implanted
  calibration gap (cell median MDG) averaged over verdict-issuing cells lies
  in [0.35, 0.65] per world. (Theory: ≈ 0.50 — "minimum detectable gap"
  semantics.)
- **A6 (frontier map, descriptive).** Publish the pathology-rate and
  refusal-rate surfaces over (W, h) per world, and the fraction of
  poorly-covered cells (coverage < 0.90) that the gates refuse. No threshold;
  this is the figure-of-record for the frontier.

**Study I verdict (mechanical):** GREEN iff A1–A5 all pass; YELLOW iff ≥ 3 of
A1–A5 pass; RED otherwise. A YELLOW or RED is published with the failing
criteria named and becomes a finding about either the rule or the propositions
— whichever the evidence indicts.

---

## STUDY II — Cross-market measurement replication (six markets)

## 4.II.1 Registered instruments and selection rule

Candidate instruments are listed in priority order, chosen from public
knowledge before any data contact. Both legs of a pair trade on the same
exchange (same closing time, local currency). R-leg candidates are government-
bond funds; composite (government + corporate) funds are permitted only at the
declared tier-2 fallback with a composition disclosure flag.

| Market | Equity leg (priority order) | Rate leg, tier-1 government (priority order) | Rate leg, tier-2 composite fallback |
|---|---|---|---|
| US | SPY | IEF | — |
| UK | ISF.L, VUKE.L | IGLT.L, VGOV.L | — |
| Germany | EXS1.DE, EXW1.DE | EXX6.DE, EXHB.DE, EXHA.DE, IBCM.DE, IBCA.DE | — |
| Japan | 1306.T, 1321.T | 2510.T, 1482.T, 2561.T | — |
| Canada | XIU.TO | XGB.TO | XBB.TO |
| Australia | STW.AX | IGB.AX, BOND.AX | IAF.AX |

**Coverage probe (existence-only, runs after this freeze, before the
battery).** For each candidate: download, record rows, first/last date, and
per-pair overlap row count after alignment. The probe reads calendars and row
counts only; no return statistic, no covariance, no β is computed. Probe
results and the mechanical pair selection are written to
`results/probe_and_selection.json` and hashed before the battery runs.

**Selection rule (mechanical):** per market, the highest-priority (equity,
tier-1 rate) pair with ≥ 1,750 overlapping valid daily rows; if none, the
highest-priority tier-2 pair meeting the same floor (flagged); if none, the
market is **NOT RUN — INSUFFICIENT DATA**, reported first-class, excluded from
the program-verdict denominator.

## 4.II.2 Data conventions (frozen v2 generation conventions, unchanged)

Prices: provider-adjusted daily closes (`auto_adjust`), timezone-stripped.
Returns: log returns, never filled. Pair alignment on the equity leg's
calendar; rows with any missing leg dropped. QC (v2 philosophy): primary
values are never clipped; causal anomaly flags only (|x − rolling-504-day
median of lagged history| > 10 × 1.4826·MAD, min history 252), flags
published; duplicate dates or non-finite values are hard failures. Window
coverage gate for identification panels: ≥ 95% of the last 252 business days
present, no excluded series. Published artifacts contain derived statistics
only; raw vendor rows are never redistributed.

**Second vendor path.** For each selected instrument, a Stooq daily series is
requested (existence probe first, same rules). Replication status per market:
SOURCE-REPLICATED iff both legs exist on the second vendor with ≥ 95% row
overlap and log-return correlation ≥ 0.995 on the overlap (the frozen v2
exact-series threshold), with max abs difference reported; otherwise
**cross-vendor replication: BLOCKED** — the market's measurement claim is
then explicitly single-vendor, per the frozen rule that a conclusion appearing
under only one vendor path is not validation. (No Phase 13 claim uses the word
validation in any case.)

**Sign-convention audit.** Full-sample corr(E, R) is printed per market with
its sign. Where a daily 10-year government yield series for the market is
available on a public keyless path (FRED `fredgraph.csv` or Stooq), the macro
convention R = −Δyield is computed and the sign of β̂_1 is compared across
conventions; a convention flip is reported as a finding, not a footnote.
Markets without an accessible yield series report the audit NOT AVAILABLE.

## 4.II.3 Battery A — the frozen v2 gate, unchanged, per market (primary)

Exact frozen implementation (`zfs_validation/surrogates.py`, imported at the
recorded hash, functions `factor_pair`, `geometry_stats`, `_one_null`): the
pair's two legs enter as single-column E and R layers; full-sample z-score,
every-5th-business-day subsample, re-standardization; three statistics
(slow_cross_lag_mass, annual_block_corr_amplitude, beta60_minus_beta1); four
nulls with the frozen internals (per-series AR(1) matched null, cbb block
min(13, n/10) weekly, per-column phase randomization with DC and even-length
Nyquist pinned, permR circular shift); familywise standardized-max statistic;
add-one Monte Carlo p; 9,999 replications per null; per-market seeds
`("batteryA", market)` + i·10,000 in the frozen null order
(matched, cbb, phase, permR). Minimum sample: 300 weekly rows, else Battery A
is NOT RUN for that market (reason published).

**Frozen pass rule (unchanged):** matched p < 0.05 AND at least two of
{cbb, phase, permR} p < 0.05.

## 4.II.4 Battery B — estimator-native daily battery (new, registered here)

Statistics: the five daily signed components of the frozen estimator
(Δβ̂_20, Δβ̂_60, Δβ̂_126, slope, curvature) computed on the full aligned
sample. Nulls, four families, per-market seeds `("batteryB", market, null)`:

1. **Matched-Γ** (frozen phase10_math construction verbatim): block-diagonal
   joint autocovariance — each leg's estimated univariate autocovariance to
   the sample's maximum lag, observed contemporaneous Γ(0) cross term, zero
   cross-autocovariance at all nonzero lags; Gaussian draws through the PSD
   square root. 4,999 replications (compute-bound; Monte Carlo SE at
   p = 0.05 is 0.003 — decision-adequate for a 5% gate; declared here, not
   tuned later).
2. **Phase randomization**, per-leg independent phases, DC pinned (Phase 5
   convention, registered for daily pairs). 9,999 replications.
3. **permR**, circular shift of the R leg, shift uniform on [252, n−252].
   9,999 replications.
4. **cbb**, independent circular block bootstrap per leg, block 63 days
   (Phase 5 convention). 9,999 replications.

Per-component two-sided-on-absolute-value add-one p; familywise p = max over
the five components (the estimator-native analogue of the frozen construction;
this battery is new and is never described as the Phase 5 gate).

**Pass rule (same frozen form):** matched-Γ p < 0.05 AND at least two
model-free nulls p < 0.05.

## 4.II.5 Identification panels and robustness (per market)

On the latest 252 business days of the aligned pair: β̂_h, raw bootstrap se
(B = 1,000, block 21, seed `("ident", market, 252)`), 95% percentile CI,
MDG_h = 2·se, n_eff = W/h, pathology flags (§3), gate statuses, and the
verdict-bearing set under the frozen rule. Robustness W ∈ {126, 504}: point
estimates only, never bootstrapped, never blended. Scale-free precision ratios
se(β̂_h)/se(β̂_1) are reported alongside native-unit MDG so cross-market
identification comparisons do not depend on local volatility scales.
Full-sample β̂_h curves with bootstrap bands (B = 1,000, seed
`("band", market)`) are computed for the visual package.

**Registered prediction (secondary, falsifiable):** on W = 252, h = 1 is the
only verdict-bearing horizon in every market. The outcome is reported either
way; it carries no threshold consequence.

## 4.II.6 Verdicts (mechanical)

- Per market: GREEN iff Battery A PASS and Battery B PASS; YELLOW iff exactly
  one PASS; RED iff both FAIL. (NOT RUN markets carry no verdict.)
- Program (Phase 13, Study II): GREEN iff ≥ 4 ran markets are GREEN including
  US; YELLOW iff 2–3 markets GREEN, or ≥ 4 GREEN without US GREEN; RED iff
  ≤ 1 market GREEN.
- A US result below GREEN engages the survivor's falsifier clause and is
  published at launch prominence; the frozen Phase 5 verdict is not
  re-adjudicated (different battery, different sample), and the discrepancy
  becomes a registered finding.
- Licensing ceiling: a GREEN market licenses exactly *"the hedge-map term
  structure is measurable and above surrogate noise floors in this market's
  public data"* plus its replication status; nothing more. YELLOW licenses
  *Suggestive* only. RED licenses the negative claim.

## 5. Execution discipline

Single execution of each registered study after this freeze; deterministic
seeds per the §3 formula; strict finite JSON (non-finite anywhere is a
publication blocker); all results SHA-256-hashed in the release manifest;
same-environment repeat of the identification panels re-run for byte-identity
of statistics; cross-environment reproducibility NOT TESTED (stated, not
claimed). No re-runs with new settings: a failed gate stays failed. Wording
of any frozen sentence is never altered; new definitions in §3 are versioned
additions, not edits.

## 6. What Phase 13 may claim afterward (ceiling, frozen now)

Study I at GREEN licenses: "the frozen identification rule's error-control
properties are characterized and supported in constructed worlds; CI width
scales as n_eff^{-1/2} in the identified regime; the gates control false
coherence at materially mismatched decision points at the registered levels."
Study II at GREEN licenses the per-market measurement sentence of §4.II.6 and
the observation that the identification frontier binds identically across
markets. Neither study at any verdict licenses: validation language, alpha,
prediction, timing, risk states, indices, trading guidance, or any forecast.
Negative results are first-class and are published with the same figures,
tables, and prominence as positive ones.
