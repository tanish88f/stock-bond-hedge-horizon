# Lean proofs

Lean 4 (v4.37.1) with Mathlib. In this folder:

```bash
lake exe cache get
lake build
lake env lean Axioms.lean    # lists the axioms behind each theorem: propext, Classical.choice, Quot.sound
```

| Lean theorem | Paper | What it says |
|---|---|---|
| `rule_event`, `rule_protects` | Proposition 2 | If the rule is met and a ratio wrong by `2g` looks right, the estimate missed by two standard errors; so that event is no likelier than a miss. |
| `card_small_rank`, `group_test_valid` | proof of Proposition 3 | A randomization test over a finite group that preserves the law of the data rejects at level `α` with probability at most `α`. |
| `sign_test_valid` | Proposition 3 | The same for `n` days of two returns, the group reversing both returns on any set of days. |
| `core_bounds`, `long_run_bounds` | Theorem 1 of the companion paper | If `Kᵀ` contracts by `ρ < 1`, the whitened long-run covariance lies between `(1-ρ)/(1+ρ)` and `(1+ρ)/(1-ρ)`. |
| `ratio_of_sandwich` | proof of Proposition 4 | A 2×2 covariance between `m` and `M` times the identity has a regression coefficient at most `(M-m)/(2√(Mm))`. |
| `long_run_hedge_gap` | Proposition 4, long run | The long-run coefficient of a first-order model with predictability at most `ρ` is at most `2ρ/(1-ρ²)`, in coordinates where the same-day covariance is the identity. |

Notation: `K` is the lag-one matrix in coordinates where the same-day covariance is the identity, and
`Contracts M ρ` means `‖M v‖ ≤ ρ ‖v‖` for every `v`.

Not formalized: Proposition 1, the bound on `Σ_h` at finite horizons (von Neumann's inequality), the change of
coordinates to the identity, the model that attains the bound, and everything about data.
