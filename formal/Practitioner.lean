import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Proofs and intermediate results for the practitioner book

The numbered sections identify the printed results. A lemma in a section need
not establish the whole result. See the theorem index and formal/NEON.md.
-/

namespace HiddenInformation

section Recovery

variable {X Y Z : Type*}

/-- Theorem 1.1(1). X is the admissible domain. A decoder is defined even
at readings outside the image. -/
theorem decoder_iff [Nonempty Z] (M : X → Y) (T : X → Z) :
    (∃ D : Y → Z, ∀ x, D (M x) = T x) ↔
    ∀ x x', M x = M x' → T x = T x' := by
  classical
  constructor
  · rintro ⟨D, h⟩ x x' hM
    rw [← h, ← h x', hM]
  · intro h
    let D (y : Y) := if h' : ∃ x, M x = y then T h'.choose else Classical.arbitrary Z
    refine ⟨D, fun x => ?_⟩
    have hx : ∃ a, M a = M x := ⟨x, rfl⟩
    exact (dite_eq_left hx).trans (h _ _ hx.choose_spec)

/-- Theorem 1.1(2), at a common reading. Only the triangle inequality
is needed, whether or not the common reading is unique. -/
theorem pair_error [PseudoMetricSpace Z] (D : Y → Z) (T : X → Z) (x x' : X) (z : Y) :
    dist (T x) (T x') / 2 ≤ max (dist (D z) (T x)) (dist (D z) (T x')) := by
  have h := dist_triangle (T x) (D z) (T x')
  rw [dist_comm (T x) (D z)] at h
  linarith [le_max_left (dist (D z) (T x)) (dist (D z) (T x')),
            le_max_right (dist (D z) (T x)) (dist (D z) (T x'))]

/-- Every uniform error bound on possible readings must be at least the same
lower bound. This form also handles errors with no finite upper bound. -/
theorem worst_error [PseudoMetricSpace Z] (D : Y → Z) (T : X → Z) (B : X → Set Y)
    (x x' : X) (z : Y) (hz : z ∈ B x ∩ B x') (r : ℝ)
    (bound : ∀ t, ∀ y ∈ B t, dist (D y) (T t) ≤ r) : dist (T x) (T x') / 2 ≤ r :=
  (pair_error D T x x' z).trans (max_le (bound _ _ hz.1) (bound _ _ hz.2))

/-- Theorem 1.2. The first bad index is n+1. Reports may have different
types at different stages. Only the first L transitions matter. -/
theorem first_loss {R : ℕ → Type*} (T : X → Z) (F : ∀ n, X → R n)
    (M : ∀ n, R n → R (n + 1)) (L : ℕ)
    (step : ∀ n < L, ∀ x, F (n+1) x = M n (F n x))
    (raw : ∀ x y, F 0 x = F 0 y → T x = T y)
    (loss : ¬ ∀ x y, F L x = F L y → T x = T y) :
    ∃ n < L, (∀ i ≤ n, ∀ x y, F i x = F i y → T x = T y) ∧
      ∃ x y, T x ≠ T y ∧ F n x ≠ F n y ∧ M n (F n x) = M n (F n y) := by
  classical
  let bad (i : ℕ) := ¬ ∀ x y, F i x = F i y → T x = T y
  have h : ∃ i, bad i := ⟨L, loss⟩
  have hL := Nat.find_min' h loss
  have first := Nat.find_spec h
  have earlier := fun i (hi : i < Nat.find h) => not_not.mp (Nat.find_min h hi)
  cases e : Nat.find h with
  | zero => rw [e] at first; exact (first raw).elim
  | succ n =>
    rw [e] at hL first earlier
    have hn : n < L := hL
    change ¬ ∀ x y, F (n+1) x = F (n+1) y → T x = T y at first
    push Not at first
    obtain ⟨x, y, hxy, ne⟩ := first
    rw [step n hn, step n hn] at hxy
    exact ⟨n, hn, fun i hi => earlier i (Nat.lt_succ_of_le hi),
      x, y, ne, fun eq => ne (earlier n (Nat.lt_succ_self _) x y eq), hxy⟩

/-- The representation part of Theorem 3.2. -/
theorem nuisance_and_target [Nonempty Z] (N : X → X → Prop) (M : X → Y) (T : X → Z) :
    ((∀ x y, N x y → M x = M y) ∧ ∃ D : Y → Z, ∀ x, D (M x) = T x) ↔
    ((∀ x y, N x y → M x = M y) ∧ ∀ x y, M x = M y → T x = T y) := by
  rw [decoder_iff]

end Recovery

/-- The erasure arithmetic for one cut in Study 1, U.5. A cut with
no private direction places no constraint. This is not a moment bound. -/
theorem cut_after_erasure (b c s q : ℕ) :
    (∀ d ≤ min s b, 0 < c → c + q ≤ b - d) ↔
    (0 < c → c + s + q ≤ b) := by
  constructor
  · intro h hc
    have := h (min s b) le_rfl hc
    omega
  · intro h d hd hc
    have := h hc
    omega

section TwoOrders
variable {I : Type*}

/-- Sharp error of a linear combination under independent interval bounds.
The attaining signs can vary with the coefficient vector. -/
theorem signed_error (s : Finset I) (a : I → ℝ) (ε : ℝ) (hε : 0 ≤ ε) :
    (∀ e : I → ℝ, (∀ i ∈ s, |e i| ≤ ε) →
       |∑ i ∈ s, a i * e i| ≤ (∑ i ∈ s, |a i|) * ε) ∧
    (∃ e : I → ℝ, (∀ i ∈ s, |e i| ≤ ε) ∧
       (∑ i ∈ s, a i * e i) = (∑ i ∈ s, |a i|) * ε) := by
  constructor
  · intro e he
    rw [Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
    intro i hi
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (he i hi) (abs_nonneg _)
  · refine ⟨fun i => if a i < 0 then -ε else ε, ?_, ?_⟩
    · intro i _
      dsimp only
      split <;> simp [abs_of_nonneg hε]
    · rw [Finset.sum_mul]
      refine Finset.sum_congr rfl ?_
      intro i _
      dsimp only
      split
      · next h => rw [abs_of_neg h, neg_mul, mul_neg]
      · next h => rw [abs_of_nonneg (le_of_not_gt h)]

/-- The sum over both coefficient rows in Theorem 14.2 given the two
multiplicities in each. The cyclic indexing is still a paper argument. -/
theorem two_row_cost (k h : ℝ) (hk : 0 < k) (hh : 0 ≤ h) (hle : h ≤ k) :
    2 * (h * |1 - h/k| + (k-h) * |h/k|) = 4*h*(k-h)/k := by
  rw [abs_of_nonneg (sub_nonneg.mpr ((div_le_one hk).mpr hle)),
      abs_of_nonneg (div_nonneg hh hk.le)]
  field_simp
  ring

end TwoOrders

/-- The two Cauchy–Schwarz steps in Theorem 15.1. Here t is the sum
of singular values, p and q are the diagonal entries. The nuclear norm
bound is an explicit hypothesis. -/
theorem balancing_bounds {I : Type*} (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i) (hq : ∀ i ∈ s, 0 ≤ q i)
    (t : ℝ) (ht : 0 ≤ t) (h : t ≤ ∑ i ∈ s, Real.sqrt (p i * q i)) :
    t ^ 2 ≤ (s.card : ℝ) * ∑ i ∈ s, p i * q i ∧
    t ^ 2 ≤ (∑ i ∈ s, p i) * ∑ i ∈ s, q i := by
  have hs := pow_le_pow_left₀ ht h 2
  have sq : ∀ i ∈ s, Real.sqrt (p i * q i) ^ 2 ≤ p i * q i :=
    fun i hi => (Real.sq_sqrt (mul_nonneg (hp i hi) (hq i hi))).le
  constructor
  · have h1 : ∀ _i ∈ s, (0 : ℝ) ≤ 1 := fun _ _ => zero_le_one
    have h2 : ∀ i ∈ s, 0 ≤ p i * q i := fun i hi => mul_nonneg (hp i hi) (hq i hi)
    have hc := Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul s
      (r := fun i => Real.sqrt (p i * q i)) h1 h2 (by simpa using sq)
    simpa using hs.trans hc
  · exact hs.trans (Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul s hp hq sq)

/-- Theorem 17.3. A uniform bound is given pointwise on the same set.
The two feasible minimizers also witness nonemptiness. -/
theorem allocation_regret {X : Type*} (A : Set X) (L H : X → ℝ)
    (x y : X) (hx : x ∈ A) (hy : y ∈ A) (opt : ∀ z ∈ A, L x ≤ L z)
    (fit : ∀ z ∈ A, H y ≤ H z) (ε : ℝ) (h : ∀ z ∈ A, |L z - H z| ≤ ε) :
    L x ≤ L y ∧ L y ≤ L x + 2*ε := by
  exact ⟨opt _ hy, by linarith [(abs_le.mp (h x hx)).1, (abs_le.mp (h y hy)).2, fit _ hx]⟩

/-- The finite difference in Theorem 18.2. Put t = T, s = S_T and
u = ρ^(2T). No assumption about the source of the risk formula here. -/
theorem risk_difference (t s u σ : ℝ) (ht : 0 < t) (hs : 0 < s) (hu : 0 < u) :
    (1/(t+1) + 1/(s+u) + σ^2 * (s+u)) - (1/t + 1/s + σ^2*s) =
    u * (σ^2 - (1/(s*(s+u)) + 1/(t*(t+1)*u))) := by
  have : 0 < t + 1 := by linarith
  have : 0 < s + u := by linarith
  field_simp
  ring

namespace Stopping

/-! Index n corresponds to T = n+1 observations. Set r = ρ².
The remaining proofs start from the closed risk formula, not a probability law. -/

def gain (r : ℝ) (n : ℕ) := ∑ i ∈ Finset.range (n + 1), r ^ i

noncomputable def risk (r σ : ℝ) (n : ℕ) :=
  1 / ((n : ℝ) + 1) + 1 / gain r n + σ^2 * gain r n

noncomputable def threshold (r : ℝ) (n : ℕ) :=
  1 / (gain r n * gain r (n+1)) +
    1 / (((n : ℝ)+1) * ((n : ℝ)+1+1) * r^(n+1))

variable {r : ℝ}

theorem gain_step (r : ℝ) (n : ℕ) :
    gain r (n+1) = gain r n + r^(n+1) := Finset.sum_range_succ _ _

theorem gain_lower (hr : 1 ≤ r) (n : ℕ) : (n : ℝ)+1 ≤ gain r n := by
  induction n with
  | zero => simp [gain]
  | succ n ih =>
    rw [gain_step, Nat.cast_succ]
    exact add_le_add ih (one_le_pow₀ hr)

theorem gain_pos (hr : 1 ≤ r) (n : ℕ) : 0 < gain r n :=
  lt_of_lt_of_le (by positivity) (gain_lower hr n)

theorem gain_increasing (hr : 1 ≤ r) : StrictMono (gain r) := by
  apply strictMono_nat_of_lt_succ
  intro n
  rw [gain_step]
  exact lt_add_of_pos_right _ (pow_pos (zero_lt_one.trans_le hr) _)

theorem threshold_falls (hr : 1 ≤ r) : StrictAnti (threshold r) := by
  intro i j hij
  have t : (i : ℝ)+1 < (j : ℝ)+1 := by exact_mod_cast Nat.succ_lt_succ hij
  have hi : 0 < (i : ℝ)+1 := by positivity
  have hr' := zero_lt_one.trans_le hr
  have hg := gain_increasing hr
  apply add_lt_add
  · apply one_div_lt_one_div_of_lt (mul_pos (gain_pos hr i) (gain_pos hr (i+1)))
    exact (mul_lt_mul_of_pos_right (hg hij) (gain_pos hr (i+1))).trans
      (mul_lt_mul_of_pos_left (hg (Nat.succ_lt_succ hij)) (gain_pos hr j))
  · apply one_div_lt_one_div_of_lt (by positivity)
    have t' : ((i : ℝ)+1)*((i : ℝ)+1+1) < ((j : ℝ)+1)*((j : ℝ)+1+1) :=
      (mul_lt_mul_of_pos_right t (by positivity)).trans
        (mul_lt_mul_of_pos_left (by linarith) (by positivity))
    exact (mul_lt_mul_of_pos_right t' (pow_pos hr' _)).trans_le
      (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hr (Nat.succ_le_succ hij.le)) (by positivity))

/-- An elementary bound sufficient for a finite crossing. -/
theorem threshold_small (hr : 1 ≤ r) (n : ℕ) :
    threshold r n ≤ 2 / ((n : ℝ)+1) := by
  have t : 0 < (n : ℝ)+1 := by positivity
  have a : 1 ≤ gain r (n+1) := by
    exact (by simp only [Nat.cast_succ]; linarith : (1 : ℝ) ≤ ((n+1 : ℕ) : ℝ)+1).trans (gain_lower hr _)
  have b : 1 ≤ (n : ℝ)+1+1 := by linarith
  have c : 1 ≤ r^(n+1) := one_le_pow₀ hr
  have left : (n : ℝ)+1 ≤ gain r n * gain r (n+1) :=
    (gain_lower hr n).trans (le_mul_of_one_le_right (gain_pos hr n).le a)
  have right : (n : ℝ)+1 ≤ ((n : ℝ)+1)*((n : ℝ)+1+1)*r^(n+1) :=
    (le_mul_of_one_le_right t.le b).trans (le_mul_of_one_le_right (by positivity) c)
  calc
    _ ≤ 1 / ((n : ℝ)+1) + 1 / ((n : ℝ)+1) :=
      add_le_add (one_div_le_one_div_of_le t left) (one_div_le_one_div_of_le t right)
    _ = _ := by rw [← add_div]; norm_num

theorem successive (hr : 1 ≤ r) (σ : ℝ) (n : ℕ) :
    risk r σ (n+1) - risk r σ n = r^(n+1) * (σ^2 - threshold r n) := by
  unfold risk threshold
  rw [Nat.cast_succ, gain_step]
  exact risk_difference _ _ _ _ (by positivity) (gain_pos hr _)
    (pow_pos (zero_lt_one.trans_le hr) _)

/-- For positive drift the threshold is crossed at a finite index. -/
theorem crosses (hr : 1 ≤ r) {σ : ℝ} (hσ : 0 < σ) :
    ∃ n, threshold r n ≤ σ^2 := by
  obtain ⟨n, hn⟩ := exists_nat_gt (2/σ^2)
  refine ⟨n, (threshold_small hr n).trans ?_⟩
  apply le_of_lt
  rw [div_lt_iff₀ (by positivity)]
  have h := (div_lt_iff₀ (sq_pos_of_pos hσ)).mp hn
  nlinarith [sq_pos_of_pos hσ]

/-- The first crossing minimizes the displayed risk, every earlier
index is strictly worse, and equality gives a tie with the next index. -/
theorem earliest (hr : 1 ≤ r) {σ : ℝ} (hσ : 0 < σ) :
    ∃ n, threshold r n ≤ σ^2 ∧ (∀ i < n, σ^2 < threshold r i) ∧
      (∀ i < n, risk r σ n < risk r σ i) ∧
      (∀ i, risk r σ n ≤ risk r σ i) ∧
      (risk r σ (n+1) = risk r σ n ↔ σ^2 = threshold r n) ∧
      (∀ i > n+1, risk r σ n < risk r σ i) := by
  classical
  let n := Nat.find (crosses hr hσ)
  have hn : threshold r n ≤ σ^2 := Nat.find_spec (crosses hr hσ)
  have early : ∀ i < n, σ^2 < threshold r i :=
    fun _ hi => lt_of_not_ge (Nat.find_min (crosses hr hσ) hi)
  have hp : ∀ i : ℕ, 0 < r^(i+1) := fun i => pow_pos (zero_lt_one.trans_le hr) _
  have down : ∀ i < n, risk r σ (i+1) < risk r σ i := by
    intro i hi
    rw [← sub_neg, successive hr]
    exact mul_neg_of_pos_of_neg (hp i) (sub_neg.mpr (early i hi))
  have up : ∀ i > n, risk r σ i < risk r σ (i+1) := by
    intro i hi
    rw [← sub_pos, successive hr]
    exact mul_pos (hp i) (sub_pos.mpr ((threshold_falls hr hi).trans_le hn))
  have left : ∀ i < n, risk r σ n < risk r σ i := by
    intro i hi
    have chain : ∀ j, i+1 ≤ j → j ≤ n → risk r σ j < risk r σ i := by
      intro j hj
      induction j, hj using Nat.le_induction with
      | base => exact fun _ => down i hi
      | succ j _ ih =>
        intro hjn
        exact (down j hjn).trans (ih (Nat.le_of_succ_le hjn))
    exact chain n hi le_rfl
  have right : ∀ j ≥ n, risk r σ n ≤ risk r σ j := by
    intro j hj
    induction j, hj using Nat.le_induction with
    | base => exact le_rfl
    | succ j hj ih =>
      refine ih.trans ?_
      rw [← sub_nonneg, successive hr]
      exact mul_nonneg (hp j).le (sub_nonneg.mpr
        ((threshold_falls hr).antitone hj |>.trans hn))
  refine ⟨n, hn, early, left, ?_, ?_, ?_⟩
  · intro i
    rcases lt_or_ge i n with h | h
    · exact (left i h).le
    · exact right i h
  · rw [← sub_eq_zero, successive hr, mul_eq_zero,
        or_iff_right (hp n).ne', sub_eq_zero]
  · rintro (_ | i) hi
    · exact False.elim (Nat.not_lt_zero _ hi)
    · have hi' : n < i := Nat.lt_of_succ_lt_succ hi
      exact (right i hi'.le).trans_lt (up i hi')

/-- With no drift every additional observation strictly reduces the risk. -/
theorem no_drift (hr : 1 ≤ r) : StrictAnti (risk r 0) := by
  apply strictAnti_nat_of_succ_lt
  intro n
  rw [← sub_neg, successive hr, zero_pow (by decide : 2 ≠ 0)]
  have a := gain_pos hr n
  have b := gain_pos hr (n+1)
  have c := zero_lt_one.trans_le hr
  apply mul_neg_of_pos_of_neg (by positivity)
  apply sub_neg.mpr
  unfold threshold
  positivity

end Stopping


end HiddenInformation
