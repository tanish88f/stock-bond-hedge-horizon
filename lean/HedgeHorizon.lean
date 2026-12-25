import Mathlib

/-!
Core statements about the horizon of a hedge ratio: the reporting rule, the validity of the sign test and the
long-run limit of a first-order model.
-/

namespace HedgeHorizon

open Matrix MeasureTheory

/-! ### The reporting rule -/

/-- **Proposition 2**, the event inclusion: if the rule is met (`2s ≤ g`), the ratio used is wrong by at least `2g`
and it looks right (`|βu - βhat| ≤ 2s`), then the estimate missed by at least two standard errors. -/
theorem rule_event {s g β βhat βu : ℝ} (hrule : 2 * s ≤ g) (hwrong : 2 * g ≤ |βu - β|)
    (hlooks : |βu - βhat| ≤ 2 * s) : 2 * s ≤ |βhat - β| := by
  have htri : |βu - β| ≤ |βu - βhat| + |βhat - β| := abs_sub_le βu βhat β
  linarith

/-- **Proposition 2**: hence the probability of that event is at most the miss rate of the band. -/
theorem rule_protects {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (s βhat : Ω → ℝ) (g β βu : ℝ)
    (α : ENNReal) (hmiss : μ {ω | 2 * s ω ≤ |βhat ω - β|} ≤ α) (hwrong : 2 * g ≤ |βu - β|) :
    μ {ω | 2 * s ω ≤ g ∧ |βu - βhat ω| ≤ 2 * s ω} ≤ α :=
  le_trans (measure_mono fun _ h => rule_event h.1 hwrong h.2) hmiss

/-! ### The sign test -/

/-- Among `n` numbers, at most `αn` of them have `αn` or fewer numbers at least as large as themselves. -/
theorem card_small_rank {n : ℕ} (t : Fin n → ℝ) {α : ℝ} (hα : 0 ≤ α) :
    ((Finset.univ.filter fun i => ((Finset.univ.filter fun j => t i ≤ t j).card : ℝ) ≤ α * n).card : ℝ)
      ≤ α * n := by
  set A := Finset.univ.filter fun i => ((Finset.univ.filter fun j => t i ≤ t j).card : ℝ) ≤ α * n with hA
  rcases A.eq_empty_or_nonempty with h | h
  · rw [h]; simpa using mul_nonneg hα n.cast_nonneg
  · obtain ⟨i, hi, hmin⟩ := A.exists_min_image t h
    have hsub : A ⊆ Finset.univ.filter fun j => t i ≤ t j := fun j hj =>
      Finset.mem_filter.mpr ⟨Finset.mem_univ j, hmin j hj⟩
    have hi' : ((Finset.univ.filter fun j => t i ≤ t j).card : ℝ) ≤ α * n := (Finset.mem_filter.mp hi).2
    exact le_trans (by exact_mod_cast Finset.card_le_card hsub) hi'

/-- A finite group `G` acts on the sample space and preserves the law of the sample. Draw `R` elements of `G`
independently and uniformly, and let the p-value be the share of the `R + 1` statistics (the data and the `R` moved
copies) at least as large as that of the data. The left side is the probability that it is at most `α`. -/
theorem group_test_valid {X G : Type*} [MeasurableSpace X] [Group G] [Fintype G] [MulAction G X]
    (hm : ∀ g : G, Measurable fun x : X => g • x) (μ : Measure X) [IsProbabilityMeasure μ]
    (hinv : ∀ g : G, μ.map (fun x => g • x) = μ) (T : X → ℝ) (hT : Measurable T) {R : ℕ} {α : ℝ} (hα : 0 ≤ α) :
    (∑ s : Fin R → G, μ.real {x | ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ)
        ≤ α * (R + 1 : ℕ)}) / (Fintype.card G : ℝ) ^ R ≤ α := by
  classical
  set A : Fin (R + 1) → (Fin (R + 1) → G) → Set X := fun i h =>
    {x | ((Finset.univ.filter fun j => T (h i • x) ≤ T (h j • x)).card : ℝ) ≤ α * (R + 1 : ℕ)} with hA
  have hAm : ∀ i h, MeasurableSet (A i h) := by
    intro i h
    refine measurableSet_le ?_ measurable_const
    have e : (fun x => ((Finset.univ.filter fun j => T (h i • x) ≤ T (h j • x)).card : ℝ))
        = fun x => ∑ j, if T (h i • x) ≤ T (h j • x) then (1 : ℝ) else 0 := by
      funext x; rw [Finset.sum_boole]
    rw [e]
    refine Finset.measurable_sum _ fun j _ => Measurable.ite ?_ measurable_const measurable_const
    exact measurableSet_le (hT.comp (hm _)) (hT.comp (hm _))
  -- invariance moves the data by `g`, which turns the copies into a uniformly drawn tuple
  have hmove : ∀ (g : G) (s : Fin R → G),
      μ.real {x | ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ) ≤ α * (R + 1 : ℕ)}
        = μ.real (A 0 (Fin.cons g fun k => s k * g)) := by
    intro g s
    have hset : MeasurableSet
        {x | ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ) ≤ α * (R + 1 : ℕ)} := by
      refine measurableSet_le ?_ measurable_const
      have e : (fun x => ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ))
          = fun x => 1 + ∑ k, if T x ≤ T (s k • x) then (1 : ℝ) else 0 := by
        funext x; rw [Nat.cast_add, Nat.cast_one, Finset.sum_boole]
      rw [e]
      have hs : Measurable fun x => ∑ k, if T x ≤ T (s k • x) then (1 : ℝ) else 0 := by
        refine Finset.measurable_sum _ fun k _ => Measurable.ite ?_ measurable_const measurable_const
        exact measurableSet_le hT (hT.comp (hm _))
      exact measurable_const.add hs
    have h := congrArg (fun ν : Measure X => ν.real
      {x | ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ) ≤ α * (R + 1 : ℕ)}) (hinv g)
    simp only [Measure.real, Measure.map_apply (hm g) hset] at h
    simp only [Measure.real]
    rw [← h]
    congr 2
    ext x
    have hc : (Finset.univ.filter fun j : Fin (R + 1) =>
          T ((Fin.cons g fun k => s k * g : Fin (R + 1) → G) 0 • x)
            ≤ T ((Fin.cons g fun k => s k * g : Fin (R + 1) → G) j • x)).card
        = 1 + (Finset.univ.filter fun k => T (g • x) ≤ T (s k • g • x)).card := by
      rw [Fin.card_filter_univ_succ']
      simp [mul_smul]
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, hA, hc]
  -- every position in the tuple has the same chance of a small rank
  have hsym : ∀ i, ∑ h : Fin (R + 1) → G, μ.real (A i h) = ∑ h : Fin (R + 1) → G, μ.real (A 0 h) := by
    intro i
    refine Fintype.sum_equiv (Equiv.arrowCongr (Equiv.swap 0 i) (Equiv.refl G)) _ _ fun h => ?_
    congr 1
    ext x
    have he : (Equiv.arrowCongr (Equiv.swap 0 i) (Equiv.refl G)) h = fun j => h (Equiv.swap 0 i j) := by
      funext j; simp [Equiv.arrowCongr, Equiv.symm_swap]
    have hc : (Finset.univ.filter fun j => T (h (Equiv.swap 0 i 0) • x) ≤ T (h (Equiv.swap 0 i j) • x)).card
        = (Finset.univ.filter fun j => T (h i • x) ≤ T (h j • x)).card := by
      rw [Equiv.swap_apply_left]
      exact Finset.card_bij' (fun j _ => Equiv.swap 0 i j) (fun j _ => Equiv.swap 0 i j)
        (fun j hj => by simpa using hj) (fun j hj => by simpa using hj)
        (fun j _ => by simp) (fun j _ => by simp)
    simp only [hA, Set.mem_ofPred_eq, he, hc]
  have hcount : ∀ h : Fin (R + 1) → G, ∑ i, μ.real (A i h) ≤ α * (R + 1 : ℕ) := by
    intro h
    have hint : ∀ i, μ.real (A i h) = ∫ x, (A i h).indicator (fun _ => (1 : ℝ)) x ∂μ := fun i => by
      rw [integral_indicator_const _ (hAm i h), smul_eq_mul, mul_one]
    have hI : ∀ i, Integrable ((A i h).indicator fun _ => (1 : ℝ)) μ := fun i =>
      (integrable_const 1).indicator (hAm i h)
    simp_rw [hint]
    rw [← integral_finsetSum _ fun i _ => hI i]
    have hb : ∀ x, ∑ i, (A i h).indicator (fun _ => (1 : ℝ)) x ≤ α * (R + 1 : ℕ) := by
      intro x
      have e : ∑ i, (A i h).indicator (fun _ => (1 : ℝ)) x = ((Finset.univ.filter fun i => x ∈ A i h).card : ℝ) := by
        simp [Set.indicator_apply, Finset.sum_boole]
      rw [e]
      exact card_small_rank (fun j => T (h j • x)) hα
    refine le_trans (integral_mono (integrable_finsetSum _ fun i _ => hI i) (integrable_const _) hb) ?_
    simp
  have htotal : ∑ h : Fin (R + 1) → G, μ.real (A 0 h) ≤ α * (Fintype.card G : ℝ) ^ (R + 1) := by
    have h1 : ∑ h : Fin (R + 1) → G, ∑ i, μ.real (A i h)
        ≤ ∑ _h : Fin (R + 1) → G, α * (R + 1 : ℕ) := Finset.sum_le_sum fun h _ => hcount h
    rw [Finset.sum_comm] at h1
    simp_rw [hsym] at h1
    rw [Finset.sum_const, Finset.sum_const, Finset.card_univ, Finset.card_univ, Fintype.card_fin,
      Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul, nsmul_eq_mul] at h1
    have hn : (0 : ℝ) < (R + 1 : ℕ) := by positivity
    push_cast at h1 hn ⊢
    exact le_of_mul_le_mul_left (le_trans h1 (le_of_eq (by ring))) hn
  -- tuples are pairs (move of the data, moves of the copies)
  have hpair : ∑ h : Fin (R + 1) → G, μ.real (A 0 h)
      = (Fintype.card G : ℝ) * ∑ s : Fin R → G,
          μ.real {x | ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ) ≤ α * (R + 1 : ℕ)} := by
    let e : G × (Fin R → G) ≃ (Fin (R + 1) → G) :=
      { toFun := fun q => Fin.cons q.1 fun k => q.2 k * q.1
        invFun := fun h => (h 0, fun k => h k.succ * (h 0)⁻¹)
        left_inv := fun q => by
          ext <;> simp
        right_inv := fun h => by
          funext j
          refine Fin.cases ?_ (fun k => ?_) j <;> simp }
    rw [← e.sum_comp, Fintype.sum_prod_type]
    have hg : ∀ g : G, ∑ s : Fin R → G, μ.real (A 0 (e (g, s)))
        = ∑ s : Fin R → G,
          μ.real {x | ((1 + (Finset.univ.filter fun k => T x ≤ T (s k • x)).card : ℕ) : ℝ) ≤ α * (R + 1 : ℕ)} :=
      fun g => Finset.sum_congr rfl fun s _ => (hmove g s).symm
    simp_rw [hg]
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hG : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  rw [hpair, pow_succ] at htotal
  rw [div_le_iff₀ (pow_pos hG R)]
  refine le_of_mul_le_mul_left (le_trans htotal (le_of_eq (by ring))) hG

/-- **Proposition 3**: suppose the law of `n` days of two returns is unchanged when both returns are reversed in sign
on any set of days. Then the test with `R` independent vectors of fair random signs rejects at level `α` with
probability at most `α`. -/
theorem sign_test_valid {n R : ℕ} (μ : Measure (Fin n → ℝ × ℝ)) [IsProbabilityMeasure μ]
    (hinv : ∀ g : Fin n → ℤˣ, μ.map (fun r => g • r) = μ) (T : (Fin n → ℝ × ℝ) → ℝ) (hT : Measurable T)
    {α : ℝ} (hα : 0 ≤ α) :
    (∑ s : Fin R → (Fin n → ℤˣ),
        μ.real {r | ((1 + (Finset.univ.filter fun k => T r ≤ T (s k • r)).card : ℕ) : ℝ) ≤ α * (R + 1 : ℕ)})
      / (Fintype.card (Fin n → ℤˣ) : ℝ) ^ R ≤ α := by
  refine group_test_valid (fun g => Measurable.of_eval fun i => ?_) μ hinv T hT hα
  have h : (fun r : Fin n → ℝ × ℝ => (g • r) i) = fun r => g i • r i := rfl
  rw [h]
  rcases Int.units_eq_one_or (g i) with hg | hg
  · simp only [hg, one_smul]; exact measurable_pi_apply i
  · simp only [hg, Units.neg_smul, one_smul]; exact (measurable_pi_apply i).neg

/-! ### The long-run limit of a first-order model -/

/-- `‖M v‖ ≤ ρ ‖v‖` for every `v`, written with dot products. -/
def Contracts (M : Matrix (Fin 2) (Fin 2) ℝ) (ρ : ℝ) : Prop :=
  ∀ v, (M *ᵥ v) ⬝ᵥ (M *ᵥ v) ≤ ρ ^ 2 * (v ⬝ᵥ v)

/-- Long-run covariance in coordinates where the same-day covariance is the identity. -/
noncomputable def whitened (K : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  (1 - K)⁻¹ * (1 - K * Kᵀ) * (1 - Kᵀ)⁻¹

theorem core_bounds {E : Type*} [SeminormedAddCommGroup E] (z w : E) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1)
    (hw : ‖w‖ ≤ ρ * ‖z‖) :
    (1 - ρ) / (1 + ρ) * ‖z - w‖ ^ 2 ≤ ‖z‖ ^ 2 - ‖w‖ ^ 2 ∧
      ‖z‖ ^ 2 - ‖w‖ ^ 2 ≤ (1 + ρ) / (1 - ρ) * ‖z - w‖ ^ 2 := by
  have hz := norm_nonneg z
  have hw0 := norm_nonneg w
  have hd := norm_nonneg (z - w)
  have hup : ‖z - w‖ ≤ ‖z‖ + ‖w‖ := norm_sub_le z w
  have hlo : ‖z‖ - ‖w‖ ≤ ‖z - w‖ := norm_sub_norm_le z w
  have hwz : ‖w‖ ≤ ‖z‖ := hw.trans (by nlinarith)
  have h1p : 0 < 1 + ρ := by linarith
  have h1m : 0 < 1 - ρ := by linarith
  have key : (1 - ρ) * (‖z‖ + ‖w‖) ≤ (1 + ρ) * (‖z‖ - ‖w‖) := by nlinarith
  constructor
  · rw [div_mul_eq_mul_div, div_le_iff₀ h1p]
    have hsq : ‖z - w‖ ^ 2 ≤ (‖z‖ + ‖w‖) ^ 2 := by nlinarith
    have hmul := mul_le_mul_of_nonneg_right key (add_nonneg hz hw0)
    nlinarith [mul_le_mul_of_nonneg_left hsq h1m.le]
  · rw [div_mul_eq_mul_div, le_div_iff₀ h1m]
    have hsq : (‖z‖ - ‖w‖) ^ 2 ≤ ‖z - w‖ ^ 2 := by nlinarith
    have hmul := mul_le_mul_of_nonneg_right key (sub_nonneg.mpr hwz)
    nlinarith [mul_le_mul_of_nonneg_left hsq h1p.le]

lemma norm_sq_toLp (v : Fin 2 → ℝ) : ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin 2))‖ ^ 2 = v ⬝ᵥ v := by
  rw [EuclideanSpace.norm_sq_eq]
  simp [dotProduct, sq]

lemma det_one_sub_ne_zero {M : Matrix (Fin 2) (Fin 2) ℝ} {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1)
    (h : Contracts M ρ) : (1 - M).det ≠ 0 := by
  intro hd
  obtain ⟨v, hv0, hv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hd
  have hfix : M *ᵥ v = v := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at hv
    exact hv.symm
  have hle := h v
  rw [hfix] at hle
  have hnn : 0 ≤ v ⬝ᵥ v := Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)
  have hρ : ρ ^ 2 < 1 := by nlinarith
  have hzero : v ⬝ᵥ v = 0 := by nlinarith
  exact hv0 (dotProduct_self_eq_zero.mp hzero)

/-- The whitened long-run covariance of a contraction lies between `(1-ρ)/(1+ρ)` and `(1+ρ)/(1-ρ)`. -/
theorem long_run_bounds {K : Matrix (Fin 2) (Fin 2) ℝ} {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1) (hK : Contracts Kᵀ ρ)
    (y : Fin 2 → ℝ) :
    (1 - ρ) / (1 + ρ) * (y ⬝ᵥ y) ≤ y ⬝ᵥ (whitened K *ᵥ y) ∧
      y ⬝ᵥ (whitened K *ᵥ y) ≤ (1 + ρ) / (1 - ρ) * (y ⬝ᵥ y) := by
  have hdet : IsUnit (1 - Kᵀ).det := isUnit_iff_ne_zero.mpr (det_one_sub_ne_zero h0 h1 hK)
  obtain ⟨z, hz⟩ : ∃ z, z = (1 - Kᵀ)⁻¹ *ᵥ y := ⟨_, rfl⟩
  have hy : z - Kᵀ *ᵥ z = y := by
    have h : (1 - Kᵀ) *ᵥ z = y := by
      rw [hz, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
    rwa [Matrix.sub_mulVec, Matrix.one_mulVec] at h
  have hq : y ⬝ᵥ (whitened K *ᵥ y) = z ⬝ᵥ z - (Kᵀ *ᵥ z) ⬝ᵥ (Kᵀ *ᵥ z) := by
    have ht : ((1 - K)⁻¹)ᵀ = (1 - Kᵀ)⁻¹ := by
      rw [Matrix.transpose_nonsing_inv, Matrix.transpose_sub, Matrix.transpose_one]
    unfold whitened
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← hz, Matrix.dotProduct_mulVec,
      ← Matrix.mulVec_transpose, ht, ← hz, Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub,
      ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec z K, ← Matrix.mulVec_transpose]
  have hw : ‖(WithLp.toLp 2 (Kᵀ *ᵥ z) : EuclideanSpace ℝ (Fin 2))‖
      ≤ ρ * ‖(WithLp.toLp 2 z : EuclideanSpace ℝ (Fin 2))‖ := by
    have h := hK z
    rw [← norm_sq_toLp, ← norm_sq_toLp, ← mul_pow] at h
    exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg h0 (norm_nonneg _))).mp h
  have h := core_bounds (WithLp.toLp 2 z : EuclideanSpace ℝ (Fin 2)) (WithLp.toLp 2 (Kᵀ *ᵥ z)) h0 h1 hw
  rw [← WithLp.toLp_sub, hy, norm_sq_toLp, norm_sq_toLp, norm_sq_toLp] at h
  rw [hq]
  exact h

/-- The step from a two-sided bound to the hedge ratio, used in **Proposition 4** at every horizon: if a symmetric
2×2 form lies between `m` and `M` times the identity, with `0 < m`, its regression coefficient is at most
`(M - m) / (2 √(M m))` in size. -/
theorem ratio_of_sandwich {m M p c s : ℝ} (hm : 0 < m)
    (h : ∀ x y : ℝ, m * (x ^ 2 + y ^ 2) ≤ p * x ^ 2 + 2 * c * x * y + s * y ^ 2 ∧
      p * x ^ 2 + 2 * c * x * y + s * y ^ 2 ≤ M * (x ^ 2 + y ^ 2)) :
    |c / s| ≤ (M - m) / (2 * √(M * m)) := by
  have hsm : m ≤ s := by simpa using (h 0 1).1
  have hsM : s ≤ M := by simpa using (h 0 1).2
  have hs : 0 < s := lt_of_lt_of_le hm hsm
  have hM : 0 < M := lt_of_lt_of_le hs hsM
  have hu : c ^ 2 ≤ (M - p) * (M - s) := by
    have hd : discrim (M - p) (-(2 * c)) (M - s) ≤ 0 := discrim_le_zero fun x => by nlinarith [(h x 1).2]
    unfold discrim at hd; nlinarith
  have hl : c ^ 2 ≤ (p - m) * (s - m) := by
    have hd : discrim (p - m) (2 * c) (s - m) ≤ 0 := discrim_le_zero fun x => by nlinarith [(h x 1).1]
    unfold discrim at hd; nlinarith
  have hq : c ^ 2 ≤ (M - s) * (s - m) := by
    rcases le_total (p + s) (m + M) with hc | hc
    · exact hl.trans (mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hsm))
    · calc c ^ 2 ≤ (M - p) * (M - s) := hu
        _ ≤ (s - m) * (M - s) := mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hsM)
        _ = (M - s) * (s - m) := by ring
  have hr : 0 < √(M * m) := Real.sqrt_pos.mpr (mul_pos hM hm)
  have hr2 : √(M * m) ^ 2 = M * m := Real.sq_sqrt (mul_pos hM hm).le
  have hsq : (c / s) ^ 2 ≤ ((M - m) / (2 * √(M * m))) ^ 2 := by
    rw [div_pow, div_pow, mul_pow, hr2, div_le_div_iff₀ (pow_pos hs 2) (by positivity)]
    nlinarith [sq_nonneg ((M + m) * s - 2 * M * m), hq, mul_pos hM hm]
  exact abs_le_of_sq_le_sq hsq (div_nonneg (by linarith) (by positivity))

/-- **Proposition 4**, long run: for two series and a first-order model with predictability at most `ρ < 1`, the
long-run regression coefficient in whitened coordinates is at most `2ρ/(1-ρ²)` in size. Multiplying by
`σ_u/σ_b` gives the bound on `|β_∞ - β_1|`. -/
theorem long_run_hedge_gap {K : Matrix (Fin 2) (Fin 2) ℝ} {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1)
    (hK : Contracts Kᵀ ρ) :
    |whitened K 0 1 / whitened K 1 1| ≤ 2 * ρ / (1 - ρ ^ 2) := by
  set P := whitened K with hP
  have h1p : 0 < 1 + ρ := by linarith
  have h1m : 0 < 1 - ρ := by linarith
  have hsym : P 1 0 = P 0 1 := by
    have h : Pᵀ = P := by
      rw [hP]; unfold whitened
      rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_one,
        Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_nonsing_inv,
        Matrix.transpose_nonsing_inv, Matrix.transpose_sub, Matrix.transpose_sub, Matrix.transpose_one,
        Matrix.transpose_transpose, Matrix.mul_assoc]
    exact congrFun (congrFun h 0) 1
  have hform : ∀ x y : ℝ, ![x, y] ⬝ᵥ (P *ᵥ ![x, y]) = P 0 0 * x ^ 2 + 2 * P 0 1 * x * y + P 1 1 * y ^ 2 := by
    intro x y
    simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two, hsym]
    ring
  have hself : ∀ x y : ℝ, ![x, y] ⬝ᵥ ![x, y] = x ^ 2 + y ^ 2 := by
    intro x y; simp [dotProduct, Fin.sum_univ_two, sq]
  have h := ratio_of_sandwich (p := P 0 0) (c := P 0 1) (s := P 1 1) (div_pos h1m h1p)
    (M := (1 + ρ) / (1 - ρ)) fun x y => by
      have h := long_run_bounds h0 h1 hK ![x, y]
      rwa [← hP, hform, hself] at h
  have hab : (1 + ρ) / (1 - ρ) * ((1 - ρ) / (1 + ρ)) = 1 := by field_simp
  have hρ2 : (1 - ρ ^ 2) ≠ 0 := by
    have : 0 < 1 - ρ ^ 2 := by nlinarith
    exact this.ne'
  have hdiff : ((1 + ρ) / (1 - ρ) - (1 - ρ) / (1 + ρ)) / 2 = 2 * ρ / (1 - ρ ^ 2) := by
    field_simp; ring
  rwa [hab, Real.sqrt_one, mul_one, hdiff] at h

end HedgeHorizon
