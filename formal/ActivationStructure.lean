/-
Copyright (c) 2026 Vör / Gnomon Project. All rights reserved.
-/
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# General Activation Structure & Unified KV Reduction Core (`ACT.1`–`ACT.4`, `KV.U1`–`KV.U2`)

Selected algebraic and analytic steps for
Hidden Information, Activation Probes, and KV Cache Reduction:

1. **`ACT.1` Parity Decoupling & Origin Reduction**
   - `silent_parity_decouple`: exact decoupling of centered even/odd channels under reversal.
   - `origin_vanish_of_antipodal_sum`: when all nonzero antipodal sums vanish, `M_0 = t_0`,
     so `φ(0) ≠ 0` forces `t_0 = 0`.
   - `remove_homogeneous_remainder`: dilation-difference operator eliminating homogeneous
     polynomial remainders.

2. **`ACT.1g` / `ACT.1g+` Smooth-at-Zero Dilation Rigidity Engine**
   - `exists_contraction_degree`: for finite ratios `0 ≤ ρ_i < 1`, there exists `N` with
     `∑ |b_i| ρ_i^N < 1`.
   - `largest_dilation_eventually_nonzero`: for `0 ≤ r_i < r_max` and `a_max ≠ 0`,
     `a_max r_max^n + ∑ a_i r_i^n ≠ 0` for all sufficiently large `n`.
   - `flat_dilation_contraction_zero`: any function `h` on `[0, R]` obeying
     `h(x) = ∑ b_i h(ρ_i x)` (`0 ≤ ρ_i < 1`) with `|h(x)| ≤ C x^N` and `∑ |b_i| ρ_i^N < 1`
     vanishes identically on `[0, R]`.

3. **`ACT.2` Multiplicative Pullback, Complementarity & Deep ReLU Ray Obstruction**
   - `silent_gate_iff`: exact kernel pullback under multiplicative gating.
   - `antipodal_complement_sum`, `antipodal_complement_diff`: single-multiplier pair resolution.
   - `relu_pos_homog`, `pos_homog_comp`, `pos_homog_ray_blind`: arbitrary-depth bias-free
     ReLU networks preserve positive homogeneity and miss ray-balanced discrepancies.

4. **`ACT.4a` Exact Three-Point Geometry Identities**
   - `three_point_identities`: exact squared-correlation laws
     separating odd, even, and one-sided right targets on `{-1, 0, 1}`.

5. **`KV.U1` & `KV.U2` Unified Reduction & Irreducibility Core**
   - `four_axis_error_composition`: triangle composition across 4 compression stages.
   - `support_deletion_identity`, `support_deletion_bound`: exact deletion certificate (`KV.U1d`).
   - `calibration_nullspace_minimax`: unobserved-direction two-point minimax lower bound (`KV.U2d`).
   - `sharp_multiplicative_tv_identity`, `sharp_multiplicative_tv_le`: sharpened TV constant
     `(√(1+η) - √(1-η)) / (√(1+η) + √(1-η)) = η / (1 + √(1-η^2)) ≤ η` for `KV.U1g`.
-/

namespace Vor.Gnomon.ActivationStructure

open scoped BigOperators
open Filter Topology

/-! ## Section 1: `ACT.1` Parity Decoupling, Origin Reduction, and Dilation Annihilators -/

section ParityAndOrigin

variable {ι W : Type*} [Fintype ι]

/-- Signed mass vector `t` is silent on a probe family `f : W → ι → ℝ`. -/
def Silent (t : ι → ℝ) (f : W → ι → ℝ) : Prop :=
  ∀ w, (∑ i, t i * f w i) = 0

/-- `ACT.1`: Constant + even + odd channels decouple exactly whenever `w ↦ rev w` fixes
the even channel, negates the odd channel, and `w0` zeroes both centered channels. -/
theorem silent_parity_decouple
    (t : ι → ℝ) (c : ℝ) (e o : W → ι → ℝ) (rev : W → W) (w0 : W)
    (he : ∀ w i, e (rev w) i = e w i)
    (ho : ∀ w i, o (rev w) i = -o w i)
    (he0 : ∀ i, e w0 i = 0)
    (ho0 : ∀ i, o w0 i = 0) :
    Silent t (fun w i => c + e w i + o w i) ↔
      (c * (∑ i, t i) = 0) ∧ Silent t e ∧ Silent t o := by
  constructor
  · intro h
    have h0 : c * (∑ i, t i) = 0 := by
      have hw0 := h w0
      simp only [he0, ho0, add_zero] at hw0
      rw [Finset.mul_sum]
      calc
        ∑ i, c * t i = ∑ i, t i * c := by
          apply Finset.sum_congr rfl; intro i _; ring
        _ = 0 := hw0
    have hsum_c : ∀ w, (∑ i, t i * (c + e w i + o w i)) =
        c * (∑ i, t i) + (∑ i, t i * e w i) + (∑ i, t i * o w i) := by
      intro w
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro i _; ring
    have hh : ∀ w, (∑ i, t i * e w i) = 0 ∧ (∑ i, t i * o w i) = 0 := by
      intro w
      have ha := h w
      have hb := h (rev w)
      rw [hsum_c w, h0, zero_add] at ha
      rw [hsum_c (rev w), h0, zero_add] at hb
      simp only [he, ho, mul_neg, Finset.sum_neg_distrib] at hb
      constructor <;> linarith
    exact ⟨h0, fun w => (hh w).1, fun w => (hh w).2⟩
  · rintro ⟨hc, he', ho'⟩ w
    calc
      ∑ i, t i * (c + e w i + o w i)
          = c * (∑ i, t i) + (∑ i, t i * e w i) + (∑ i, t i * o w i) := by
            rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
            apply Finset.sum_congr rfl; intro i _; ring
      _ = 0 := by rw [hc, he' w, ho' w]; ring

/-- `ACT.1` Origin Reduction: if all nonzero antipodal sums `a i + b i = 0`, then total mass
reduces identically to the origin mass `t0`. -/
theorem total_mass_eq_origin_of_antipodal_sum
    (t0 : ℝ) (a b : ι → ℝ) (hsum : ∀ i, a i + b i = 0) :
    t0 + ∑ i, (a i + b i) = t0 := by
  simp [hsum]

/-- `ACT.1` Origin Vanishing Corollary: when all nonzero antipodal sums vanish and `φ(0) ≠ 0`,
the constant channel forces `t0 = 0`. -/
theorem origin_vanish_of_antipodal_sum
    (c t0 : ℝ) (a b : ι → ℝ)
    (hc : c ≠ 0)
    (hsum : ∀ i, a i + b i = 0)
    (hconst : c * (t0 + ∑ i, (a i + b i)) = 0) :
    t0 = 0 := by
  rw [total_mass_eq_origin_of_antipodal_sum t0 a b hsum] at hconst
  exact (mul_eq_zero.mp hconst).resolve_left hc

/-- `ACT.1`: Applying a dilation difference `(D_a - c I)` removes any homogeneous
polynomial remainder `P(a x) = c P(x)`. -/
theorem remove_homogeneous_remainder
    (t : ι → ℝ) (F : ι → ℝ → ℝ) (P : ℝ → ℝ) (a c : ℝ)
    (h : ∀ x, (∑ i, t i * F i x) = P x)
    (hp : ∀ x, P (a * x) = c * P x) :
    ∀ x, (∑ i, t i * (F i (a * x) - c * F i x)) = 0 := by
  intro x
  calc
    ∑ i, t i * (F i (a * x) - c * F i x)
        = (∑ i, t i * F i (a * x)) - c * (∑ i, t i * F i x) := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
          apply Finset.sum_congr rfl; intro i _; ring
    _ = 0 := by rw [h, h, hp, sub_self]

end ParityAndOrigin

/-! ## Section 2: `ACT.1g` / `ACT.1g+` Smooth-at-Zero Dilation Rigidity Engine -/

section DilationRigidity

variable {ι : Type*}

/-- Step 1 of `ACT.1g+`: for finitely many contraction ratios `0 ≤ ρ_i < 1`, the weighted
power sum `∑ |b_i| ρ_i^N` converges to `0` and hence drops strictly below `1` for some `N`. -/
theorem exists_contraction_degree
    (s : Finset ι) (b ρ : ι → ℝ)
    (hρ0 : ∀ i ∈ s, 0 ≤ ρ i)
    (hρ1 : ∀ i ∈ s, ρ i < 1) :
    ∃ N : ℕ, (∑ i ∈ s, |b i| * (ρ i) ^ N) < 1 := by
  have htend : Tendsto (fun N : ℕ => ∑ i ∈ s, |b i| * (ρ i) ^ N) atTop (𝓝 0) := by
    have h0 : (0 : ℝ) = ∑ _i ∈ s, (0 : ℝ) := by simp
    rw [h0]
    refine tendsto_finsetSum s ?_
    intro i hi
    have hpow : Tendsto (fun N : ℕ => (ρ i) ^ N) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (hρ0 i hi) (hρ1 i hi)
    simpa using hpow.const_mul |b i|
  have hev : ∀ᶠ N : ℕ in atTop, (∑ i ∈ s, |b i| * (ρ i) ^ N) < 1 :=
    htend.eventually (Iio_mem_nhds (by norm_num : (0 : ℝ) < 1))
  exact hev.exists

/-- Step 2 of `ACT.1g+`: the strictly largest positive dilation eventually dominates any
finite signed combination of smaller nonnegative dilations. -/
theorem largest_dilation_eventually_nonzero
    (s : Finset ι) (a r : ι → ℝ) (a_max r_max : ℝ)
    (hamax : a_max ≠ 0)
    (hrmax : 0 < r_max)
    (hr0 : ∀ i ∈ s, 0 ≤ r i)
    (hrlt : ∀ i ∈ s, r i < r_max) :
    ∃ N0 : ℕ, ∀ n ≥ N0, a_max * r_max ^ n + (∑ i ∈ s, a i * (r i) ^ n) ≠ 0 := by
  have htend : Tendsto (fun n : ℕ => ∑ i ∈ s, a i * (r i / r_max) ^ n) atTop (𝓝 0) := by
    have h0 : (0 : ℝ) = ∑ _i ∈ s, (0 : ℝ) := by simp
    rw [h0]
    refine tendsto_finsetSum s ?_
    intro i hi
    have hq0 : 0 ≤ r i / r_max := div_nonneg (hr0 i hi) hrmax.le
    have hq1 : r i / r_max < 1 := (div_lt_one hrmax).mpr (hrlt i hi)
    have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1
    simpa using hpow.const_mul (a i)
  have hsum_tend : Tendsto (fun n : ℕ => a_max + ∑ i ∈ s, a i * (r i / r_max) ^ n)
      atTop (𝓝 a_max) := by
    simpa using htend.const_add a_max
  have hev : ∀ᶠ n : ℕ in atTop, a_max + ∑ i ∈ s, a i * (r i / r_max) ^ n ≠ 0 :=
    hsum_tend.eventually_ne hamax
  rw [eventually_atTop] at hev
  obtain ⟨N0, hN0⟩ := hev
  refine ⟨N0, fun n hn => ?_⟩
  have hfac : a_max * r_max ^ n + ∑ i ∈ s, a i * (r i) ^ n =
      r_max ^ n * (a_max + ∑ i ∈ s, a i * (r i / r_max) ^ n) := by
    rw [mul_add, Finset.mul_sum]
    congr 1
    · ring
    · apply Finset.sum_congr rfl
      intro i _
      rw [div_pow]
      have hpow_ne : r_max ^ n ≠ 0 := pow_ne_zero n hrmax.ne'
      field_simp [hpow_ne]
  rw [hfac]
  exact mul_ne_zero (pow_ne_zero n hrmax.ne') (hN0 n hn)

/-- Step 3 (Core Contraction Engine of `ACT.1g` and `ACT.1g+`):
If `h` satisfies the finite contraction-dilation relation `h(x) = ∑ b_i h(ρ_i x)` on `[0, R]`
with `0 ≤ ρ_i < 1`, obeys the flatness bound `|h(x)| ≤ C x^N` on `[0, R]`, and
`γ = ∑ |b_i| ρ_i^N < 1`, then `h(x) = 0` identically for all `x ∈ [0, R]`. -/
theorem flat_dilation_contraction_zero
    (s : Finset ι) (b ρ : ι → ℝ) (h : ℝ → ℝ) (R C : ℝ) (N : ℕ)
    (hρ0 : ∀ i ∈ s, 0 ≤ ρ i)
    (hρ1 : ∀ i ∈ s, ρ i ≤ 1)
    (hrel : ∀ x, 0 ≤ x → x ≤ R → h x = ∑ i ∈ s, b i * h (ρ i * x))
    (hflat : ∀ x, 0 ≤ x → x ≤ R → |h x| ≤ C * x ^ N)
    (hγ : (∑ i ∈ s, |b i| * (ρ i) ^ N) < 1) :
    ∀ x, 0 ≤ x → x ≤ R → h x = 0 := by
  set γ : ℝ := ∑ i ∈ s, |b i| * (ρ i) ^ N
  have hγ0 : 0 ≤ γ := by
    apply Finset.sum_nonneg
    intro i hi
    exact mul_nonneg (abs_nonneg _) (pow_nonneg (hρ0 i hi) N)
  have hiter : ∀ k : ℕ, ∀ x, 0 ≤ x → x ≤ R → |h x| ≤ γ ^ k * (C * x ^ N) := by
    intro k
    induction k with
    | zero =>
      intro x hx0 hxR
      simpa using hflat x hx0 hxR
    | succ k ih =>
      intro x hx0 hxR
      rw [hrel x hx0 hxR]
      calc
        |∑ i ∈ s, b i * h (ρ i * x)|
            ≤ ∑ i ∈ s, |b i * h (ρ i * x)| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ i ∈ s, |b i| * |h (ρ i * x)| := by
            apply Finset.sum_congr rfl; intro i _; exact abs_mul _ _
        _ ≤ ∑ i ∈ s, |b i| * (γ ^ k * (C * (ρ i * x) ^ N)) := by
            apply Finset.sum_le_sum
            intro i hi
            have hrx0 : 0 ≤ ρ i * x := mul_nonneg (hρ0 i hi) hx0
            have hrxR : ρ i * x ≤ R := by
              calc ρ i * x ≤ 1 * x := mul_le_mul_of_nonneg_right (hρ1 i hi) hx0
                _ = x := one_mul x
                _ ≤ R := hxR
            exact mul_le_mul_of_nonneg_left (ih (ρ i * x) hrx0 hrxR) (abs_nonneg _)
        _ = (∑ i ∈ s, |b i| * (ρ i) ^ N) * (γ ^ k * (C * x ^ N)) := by
            rw [Finset.sum_mul]
            apply Finset.sum_congr rfl
            intro i _
            rw [mul_pow]; ring
        _ = γ ^ (k + 1) * (C * x ^ N) := by
            rw [pow_succ']; ring
  intro x hx0 hxR
  have htend : Tendsto (fun k : ℕ => γ ^ k * (C * x ^ N)) atTop (𝓝 0) := by
    have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one hγ0 hγ
    simpa using hpow.mul_const (C * x ^ N)
  have hle0 : |h x| ≤ 0 :=
    ge_of_tendsto htend (Eventually.of_forall fun k => hiter k x hx0 hxR)
  exact abs_eq_zero.mp (le_antisymm hle0 (abs_nonneg _))

end DilationRigidity

/-! ## Section 3: `ACT.2` Multiplicative Pullback, Complementarity & Deep ReLU Obstruction -/

section GatingAndDepth

variable {ι W U : Type*} [Fintype ι]

/-- `ACT.2c`: Multiplicative gating pulls back the activation kernel onto the pointwise
rescaled mass `t * g u`. -/
theorem silent_gate_iff
    (t : ι → ℝ) (g : U → ι → ℝ) (f : W → ι → ℝ) :
    Silent t (fun p : U × W => fun i => g p.1 i * f p.2 i) ↔
      ∀ u, Silent (fun i => t i * g u i) f := by
  constructor
  · intro h u w
    simpa only [mul_assoc] using h (u, w)
  · intro h p
    simpa only [mul_assoc] using h p.1 p.2

/-- `ACT.2d` (Sum-sensitive case): One multiplier distinguishing antipodes (`s ≠ r`)
completely resolves any antipodal-sum-silent pair. -/
theorem antipodal_complement_sum
    (a b s r : ℝ) (hne : s ≠ r)
    (hsum : a + b = 0) (hgate : s * a + r * b = 0) :
    a = 0 ∧ b = 0 := by
  have hz : (s - r) * a = 0 := by
    calc (s - r) * a = (s * a + r * b) - r * (a + b) := by ring
      _ = 0 := by rw [hgate, hsum]; ring
  have ha : a = 0 := (mul_eq_zero.mp hz).resolve_left (sub_ne_zero.mpr hne)
  exact ⟨ha, by linarith⟩

/-- `ACT.2d` (Difference-sensitive case): One multiplier distinguishing antipodes (`s ≠ r`)
completely resolves any antipodal-difference-silent pair. -/
theorem antipodal_complement_diff
    (a b s r : ℝ) (hne : s ≠ r)
    (hdiff : a - b = 0) (hgate : s * a - r * b = 0) :
    a = 0 ∧ b = 0 := by
  have hz : (s - r) * a = 0 := by
    calc (s - r) * a = (s * a - r * b) - r * (a - b) := by ring
      _ = 0 := by rw [hgate, hdiff]; ring
  have ha : a = 0 := (mul_eq_zero.mp hz).resolve_left (sub_ne_zero.mpr hne)
  exact ⟨ha, by linarith⟩

/-- Coordinatewise ReLU activation. -/
def relu (x : ℝ) : ℝ := max x 0

/-- Single scalar ReLU is positively homogeneous of degree 1. -/
theorem relu_pos_homog {c : ℝ} (hc : 0 ≤ c) (x : ℝ) :
    relu (c * x) = c * relu x := by
  unfold relu
  rcases le_total 0 x with hx | hx
  · rw [max_eq_left hx, max_eq_left (mul_nonneg hc hx)]
  · rw [max_eq_right hx, max_eq_right (mul_nonpos_of_nonneg_of_nonpos hc hx), mul_zero]

/-- Positive homogeneity predicate on a map between indexed Euclidean spaces. -/
def PosHomog {α β : Type*} (F : (α → ℝ) → (β → ℝ)) : Prop :=
  ∀ c : ℝ, 0 ≤ c → ∀ x i, F (fun j => c * x j) i = c * F x i

/-- A single bias-free ReLU layer `x ↦ relu(W x)` is positively homogeneous. -/
theorem relu_layer_pos_homog {α β : Type*} [Fintype α] (W : β → α → ℝ) :
    PosHomog (fun (x : α → ℝ) (i : β) => relu (∑ j, W i j * x j)) := by
  intro c hc x i
  have hlin : (∑ j, W i j * (c * x j)) = c * (∑ j, W i j * x j) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _; ring
  dsimp only
  rw [hlin, relu_pos_homog hc]

/-- `ACT.2f`: Composition of arbitrary positively homogeneous layers (hence any depth
bias-free ReLU MLP!) remains positively homogeneous. -/
theorem pos_homog_comp {α β γ : Type*}
    {F : (α → ℝ) → (β → ℝ)} {G : (β → ℝ) → (γ → ℝ)}
    (hF : PosHomog F) (hG : PosHomog G) :
    PosHomog (fun x => G (F x)) := by
  intro c hc x k
  have h1 : F (fun j => c * x j) = fun i => c * F x i := funext (hF c hc x)
  dsimp only
  rw [h1]
  exact hG c hc (F x) k

/-- `ACT.2f` Oriented-Ray Blindness: Every positively homogeneous readout (including any
arbitrary-depth bias-free ReLU network) vanishes identically on any ray-balanced signed
discrepancy `∑ t_i r_i = 0` (`r_i ≥ 0`). -/
theorem pos_homog_ray_blind {α : Type*}
    (f : (α → ℝ) → ℝ)
    (hf : ∀ c : ℝ, 0 ≤ c → ∀ x, f (fun j => c * x j) = c * f x)
    (u : α → ℝ) (r t : ι → ℝ)
    (hr : ∀ i, 0 ≤ r i)
    (hbal : (∑ i, t i * r i) = 0) :
    (∑ i, t i * f (fun j => r i * u j)) = 0 := by
  calc
    ∑ i, t i * f (fun j => r i * u j)
        = ∑ i, t i * (r i * f u) := by
          apply Finset.sum_congr rfl; intro i _; rw [hf (r i) (hr i) u]
    _ = (∑ i, t i * r i) * f u := by
          rw [Finset.sum_mul]; apply Finset.sum_congr rfl; intro i _; ring
    _ = 0 := by rw [hbal, zero_mul]

end GatingAndDepth

/-! ## Section 4: `ACT.4a` Exact Three-Point Geometry Identities -/

section ThreePointGeometry

/-- `ACT.4a`: Exact squared correlation formulas on `X ~ Unif{-1, 0, 1}` with
`A = (h(1) - h(-1))/2`, `B = (h(1) + h(-1))/2 - h(0)`. -/
theorem three_point_identities (h_neg h_zero h_pos : ℝ) :
    let A := (h_pos - h_neg) / 2
    let B := (h_pos + h_neg) / 2 - h_zero
    let mean := (h_neg + h_zero + h_pos) / 3
    let varH := ((h_neg - mean) ^ 2 + (h_zero - mean) ^ 2 + (h_pos - mean) ^ 2) / 3
    let covOdd := ((-1) * (h_neg - mean) + 0 * (h_zero - mean) + 1 * (h_pos - mean)) / 3
    let covEven := ((1 - 2 / 3) * (h_neg - mean) + (0 - 2 / 3) * (h_zero - mean) +
        (1 - 2 / 3) * (h_pos - mean)) / 3
    let covRight := ((0 - 1 / 3) * (h_neg - mean) + (0 - 1 / 3) * (h_zero - mean) +
        (1 - 1 / 3) * (h_pos - mean)) / 3
    (covOdd ^ 2 / ((2 / 3) * varH) = (3 * A ^ 2) / (3 * A ^ 2 + B ^ 2)) ∧
    (covEven ^ 2 / ((2 / 9) * varH) = B ^ 2 / (3 * A ^ 2 + B ^ 2)) ∧
    (covRight ^ 2 / ((2 / 9) * varH) = (3 * A + B) ^ 2 / (4 * (3 * A ^ 2 + B ^ 2))) := by
  dsimp only
  have hvar' :
      ((h_neg - (h_neg + h_zero + h_pos) / 3) ^ 2 +
        (h_zero - (h_neg + h_zero + h_pos) / 3) ^ 2 +
        (h_pos - (h_neg + h_zero + h_pos) / 3) ^ 2) / 3 =
      (2 / 9) * (3 * ((h_pos - h_neg) / 2) ^ 2 + ((h_pos + h_neg) / 2 - h_zero) ^ 2) := by
    ring
  rw [hvar']
  refine ⟨?_, ?_, ?_⟩ <;> field_simp <;> ring

end ThreePointGeometry

/-! ## Section 5: `KV.U1` & `KV.U2` Unified KV Reduction & Irreducibility Core -/

section KVReductionCore

/-- `KV.U1`: Four-axis constructive reduction composes cleanly by triangle inequality
without any independence assumption across stages. -/
theorem four_axis_error_composition
    {E : Type*} [PseudoMetricSpace E] (a b c d e : E) :
    dist a e ≤ dist a b + dist b c + dist c d + dist d e := by
  linarith [dist_triangle a b c, dist_triangle a c d, dist_triangle a d e]

/-- `KV.U1d` Exact Support Deletion Identity: for retained conditional output `F_S`,
deleted conditional output `F_D`, and deleted probability mass `τ`,
`F - F_S = τ • (F_D - F_S)` where `F = (1 - τ) • F_S + τ • F_D`. -/
theorem support_deletion_identity
    {E : Type*} [AddCommGroup E] [Module ℝ E]
    (F_S F_D : E) (τ : ℝ) :
    ((1 - τ) • F_S + τ • F_D) - F_S = τ • (F_D - F_S) := by
  rw [sub_smul, one_smul, smul_sub]
  abel

/-- `KV.U1d` Exact Support Deletion Norm Bound: `‖F - F_S‖ ≤ τ · D_V`. -/
theorem support_deletion_bound
    {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (F_S F_D : E) (τ D_V : ℝ)
    (hτ : 0 ≤ τ) (hD : ‖F_D - F_S‖ ≤ D_V) :
    ‖((1 - τ) • F_S + τ • F_D) - F_S‖ ≤ τ * D_V := by
  rw [support_deletion_identity, norm_smul, Real.norm_of_nonneg hτ]
  exact mul_le_mul_of_nonneg_left hD hτ

/-- `KV.U2d` Calibration-Nullspace Two-Point Minimax Lower Bound:
Any estimator `y_hat` attempting to predict two calibration-indistinguishable targets
`y0 + u` and `y0 - u` suffers worst-case error at least `‖u‖`. -/
theorem calibration_nullspace_minimax
    {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (y_hat y0 u : E) :
    ‖u‖ ≤ max ‖y_hat - (y0 + u)‖ ‖y_hat - (y0 - u)‖ := by
  have h2 : (2 : ℝ) * ‖u‖ ≤ ‖y_hat - (y0 + u)‖ + ‖y_hat - (y0 - u)‖ := by
    have heq : (2 : ℝ) • u = (y_hat - (y0 - u)) - (y_hat - (y0 + u)) := by
      rw [two_smul]; abel
    have hnorm : ‖(2 : ℝ) • u‖ = (2 : ℝ) * ‖u‖ := by
      rw [norm_smul, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    rw [← hnorm, heq]
    calc
      ‖(y_hat - (y0 - u)) - (y_hat - (y0 + u))‖
          ≤ ‖y_hat - (y0 - u)‖ + ‖y_hat - (y0 + u)‖ := norm_sub_le _ _
      _ = ‖y_hat - (y0 + u)‖ + ‖y_hat - (y0 - u)‖ := add_comm _ _
  have hle1 : ‖y_hat - (y0 + u)‖ ≤ max ‖y_hat - (y0 + u)‖ ‖y_hat - (y0 - u)‖ := le_max_left _ _
  have hle2 : ‖y_hat - (y0 - u)‖ ≤ max ‖y_hat - (y0 + u)‖ ‖y_hat - (y0 - u)‖ := le_max_right _ _
  linarith

/-- `KV.U1g` Sharpened Multiplicative TV Constant:
For `0 ≤ η < 1`, `(√(1+η) - √(1-η)) / (√(1+η) + √(1-η)) = η / (1 + √(1-η^2))`. -/
theorem sharp_multiplicative_tv_identity {η : ℝ} (h0 : 0 ≤ η) (h1 : η < 1) :
    (Real.sqrt (1 + η) - Real.sqrt (1 - η)) / (Real.sqrt (1 + η) + Real.sqrt (1 - η)) =
      η / (1 + Real.sqrt (1 - η ^ 2)) := by
  have hp : 0 ≤ 1 + η := by linarith
  have hm : 0 ≤ 1 - η := by linarith
  have hpos_sum : 0 < Real.sqrt (1 + η) + Real.sqrt (1 - η) := by
    have : 0 < Real.sqrt (1 + η) := Real.sqrt_pos.mpr (by linarith)
    linarith [Real.sqrt_nonneg (1 - η)]
  have hpos_den : 0 < 1 + Real.sqrt (1 - η ^ 2) := by
    linarith [Real.sqrt_nonneg (1 - η ^ 2)]
  have hprod : Real.sqrt (1 + η) * Real.sqrt (1 - η) = Real.sqrt (1 - η ^ 2) := by
    rw [← Real.sqrt_mul hp]
    congr 1; ring
  have hsq1 : Real.sqrt (1 + η) * Real.sqrt (1 + η) = 1 + η := Real.mul_self_sqrt hp
  have hsq2 : Real.sqrt (1 - η) * Real.sqrt (1 - η) = 1 - η := Real.mul_self_sqrt hm
  rw [div_eq_div_iff hpos_sum.ne' hpos_den.ne']
  have hnum : (Real.sqrt (1 + η) - Real.sqrt (1 - η)) * (Real.sqrt (1 + η) + Real.sqrt (1 - η)) =
      2 * η := by
    nlinarith [hsq1, hsq2]
  have hden : (Real.sqrt (1 + η) + Real.sqrt (1 - η)) ^ 2 =
      2 * (1 + Real.sqrt (1 - η ^ 2)) := by
    nlinarith [hsq1, hsq2, hprod]
  nlinarith [hnum, hden]

/-- `KV.U1g` Strict Improvement: `η / (1 + √(1 - η^2)) ≤ η` for all `η ≥ 0`. -/
theorem sharp_multiplicative_tv_le {η : ℝ} (h0 : 0 ≤ η) :
    η / (1 + Real.sqrt (1 - η ^ 2)) ≤ η := by
  have hden : 1 ≤ 1 + Real.sqrt (1 - η ^ 2) := by
    linarith [Real.sqrt_nonneg (1 - η ^ 2)]
  exact div_le_self h0 hden

/-- `ACT.1g+` Contraction scalar core: nonnegative `C ≤ γ C` with `γ < 1` forces `C = 0`. -/
theorem flat_sup_zero (C γ : ℝ) (hC : 0 ≤ C) (hγ : γ < 1) (h : C ≤ γ * C) : C = 0 := by
  apply le_antisymm _ hC
  by_contra! hpos
  have hp := mul_pos (sub_pos.mpr hγ) hpos
  nlinarith

/-- `KV.U1a+` Exact square remainder underlying optimal multiplicative-weight TV stability. -/
theorem tv_chord_identity (a b m : ℝ) :
    (b - a) ^ 2 * m - (b ^ 2 - m) * (m - a ^ 2) = (m - a * b) ^ 2 := by
  ring

/-- `KV.U1a+` Unnormalized chord bound `(b^2 - m)(m - a^2) ≤ (b - a)^2 m`. -/
theorem tv_chord_bound (a b m : ℝ) :
    (b ^ 2 - m) * (m - a ^ 2) ≤ (b - a) ^ 2 * m := by
  have hs := sq_nonneg (m - a * b)
  nlinarith

/-- `MOM.3` Dimensionless sharp cubic peak certificate: `3 u - u^3 ≤ 2` for `u ≥ 0`. -/
theorem cubic_peak (u : ℝ) (hu : 0 ≤ u) : 3 * u - u ^ 3 ≤ 2 := by
  have hp : 0 ≤ u + 2 := by linarith
  have hs := mul_nonneg (sq_nonneg (u - 1)) hp
  nlinarith

/-- `MOM.3` Centered two-point third central moment identity (denominators cleared). -/
theorem centered_pair_cubic (u v : ℝ) :
    v * (-u) ^ 3 + u * v ^ 3 = (u + v) * (u * v * (v - u)) := by
  ring

end KVReductionCore

end Vor.Gnomon.ActivationStructure

#print axioms Vor.Gnomon.ActivationStructure.silent_parity_decouple
#print axioms Vor.Gnomon.ActivationStructure.total_mass_eq_origin_of_antipodal_sum
#print axioms Vor.Gnomon.ActivationStructure.origin_vanish_of_antipodal_sum
#print axioms Vor.Gnomon.ActivationStructure.remove_homogeneous_remainder
#print axioms Vor.Gnomon.ActivationStructure.exists_contraction_degree
#print axioms Vor.Gnomon.ActivationStructure.largest_dilation_eventually_nonzero
#print axioms Vor.Gnomon.ActivationStructure.flat_dilation_contraction_zero
#print axioms Vor.Gnomon.ActivationStructure.silent_gate_iff
#print axioms Vor.Gnomon.ActivationStructure.antipodal_complement_sum
#print axioms Vor.Gnomon.ActivationStructure.antipodal_complement_diff
#print axioms Vor.Gnomon.ActivationStructure.relu_pos_homog
#print axioms Vor.Gnomon.ActivationStructure.relu_layer_pos_homog
#print axioms Vor.Gnomon.ActivationStructure.pos_homog_comp
#print axioms Vor.Gnomon.ActivationStructure.pos_homog_ray_blind
#print axioms Vor.Gnomon.ActivationStructure.three_point_identities
#print axioms Vor.Gnomon.ActivationStructure.four_axis_error_composition
#print axioms Vor.Gnomon.ActivationStructure.support_deletion_identity
#print axioms Vor.Gnomon.ActivationStructure.support_deletion_bound
#print axioms Vor.Gnomon.ActivationStructure.calibration_nullspace_minimax
#print axioms Vor.Gnomon.ActivationStructure.sharp_multiplicative_tv_identity
#print axioms Vor.Gnomon.ActivationStructure.sharp_multiplicative_tv_le
#print axioms Vor.Gnomon.ActivationStructure.flat_sup_zero
#print axioms Vor.Gnomon.ActivationStructure.tv_chord_identity
#print axioms Vor.Gnomon.ActivationStructure.tv_chord_bound
#print axioms Vor.Gnomon.ActivationStructure.cubic_peak
#print axioms Vor.Gnomon.ActivationStructure.centered_pair_cubic
