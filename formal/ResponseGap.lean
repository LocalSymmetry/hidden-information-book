import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith

/-!
# A sharper calculation after Theorem 21.1

Write d i for the change in the ith value. The change in response i is
a • d i + b • (∑ j, d j), with a = (exp s - 1)/(exp s + K - 1)
and b = 1/(exp s + K - 1). We work directly with these two weights.
-/
namespace HiddenInformation
open scoped InnerProductSpace

variable {I V : Type*} [Fintype I] [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Some changed row has a nonnegative inner product with the sum of all changes. -/
theorem aligned_change (d : I → V) (changed : ∃ i, d i ≠ 0) :
    ∃ i, d i ≠ 0 ∧ 0 ≤ ⟪d i, ∑ j, d j⟫_ℝ := by
  by_cases h : (∑ j, d j) = 0
  · obtain ⟨i, hi⟩ := changed
    exact ⟨i, hi, by simp [h]⟩
  have hs := real_inner_self_pos.mpr h
  rw [sum_inner] at hs
  by_contra missing
  apply (not_le.mpr hs)
  refine Finset.sum_nonpos ?_
  intro i _
  by_cases hi : d i = 0
  · simp [hi]
  · exact le_of_not_ge (fun hpos => missing ⟨i, hi, hpos⟩)

/-- Lower bound for the largest Euclidean response change. -/
theorem response_gap (d : I → V) (a b Δ : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (changed : ∃ i, d i ≠ 0) (sep : ∀ i, d i ≠ 0 → Δ ≤ ‖d i‖) :
    ∃ i, a*Δ ≤ ‖a • d i + b • (∑ j, d j)‖ := by
  obtain ⟨i, hi, hd⟩ := aligned_change d changed
  refine ⟨i, (mul_le_mul_of_nonneg_left (sep i hi) ha).trans ?_⟩
  have ht : 0 ≤ ⟪a • d i, b • (∑ j, d j)⟫_ℝ := by
    rw [real_inner_smul_left, real_inner_smul_right]
    exact mul_nonneg ha (mul_nonneg hb hd)
  rw [← Real.norm_of_nonneg ha, ← norm_smul, Real.norm_of_nonneg ha]
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [norm_add_sq_real]
  linarith [sq_nonneg ‖b • (∑ j, d j)‖]

/-- Swapping the two closest values at two distinct sites attains the bound.
The two changes are v and -v. -/
theorem response_swap [DecidableEq I] (i j : I) (h : i ≠ j)
    (v : V) (a b : ℝ) (ha : 0 ≤ a) :
    let d := fun k => (if k = i then v else 0) - (if k = j then v else 0)
    ∀ k, ‖a • d k + b • (∑ l, d l)‖ =
      if k = i ∨ k = j then a*‖v‖ else 0 := by
  intro d k
  have hz : (∑ l, d l) = 0 := by simp [d, Finset.sum_sub_distrib]
  rw [hz, smul_zero, add_zero, norm_smul, Real.norm_of_nonneg ha]
  by_cases hi : k = i
  · subst k
    simp [d, h]
  by_cases hj : k = j
  · subst k
    simp [d, Ne.symm h]
  · simp [d, hi, hj]

end HiddenInformation
