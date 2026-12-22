import Mathlib.Analysis.Normed.Module.Basic

/-!
# The set of tied minimizers (Chapter 16)

A quadratic cost is allowed to vanish away from zero. The set-valued
identity only needs a codeword to be one of its own nearest points.
-/
namespace HiddenInformation

/-- Include every tied minimizer, with no tie-breaking rule. -/
def nearest {X : Type*} (C : Set X) (cost : X → X → ℝ) (x : X) : Set X :=
  {c | c ∈ C ∧ ∀ z ∈ C, cost x c ≤ cost x z}

/-- An exact change of variables for a cost that is minimized on the diagonal.
We need no assumption on the existence of minimizers off the codebook. -/
theorem nearest_iff {X Y : Type*} (G : X ≃ Y) (C : Set X) (C' : Set Y)
    (q : X → X → ℝ) (q' : Y → Y → ℝ)
    (self : ∀ x z, q x x ≤ q x z)
    (preserve : ∀ x z, q' (G x) (G z) = q x z) :
    (∀ x, nearest C' q' (G x) = G '' nearest C q x) ↔ C' = G '' C := by
  constructor
  · intro h
    ext y
    obtain ⟨x, rfl⟩ := G.surjective y
    constructor
    · intro hx
      have ht : G x ∈ nearest C' q' (G x) := by
        refine ⟨hx, ?_⟩
        intro y _
        obtain ⟨z, rfl⟩ := G.surjective y
        rw [preserve, preserve]
        exact self x z
      rw [h x] at ht
      obtain ⟨z, hz, eq⟩ := ht
      exact ⟨z, hz.1, eq⟩
    · rintro ⟨z, hz, eq⟩
      have hm : G z ∈ G '' nearest C q z :=
        ⟨z, ⟨hz, fun a _ => self z a⟩, rfl⟩
      rw [← h z] at hm
      exact eq ▸ hm.1
  · rintro rfl x
    ext y
    constructor
    · rintro ⟨⟨c, hc, rfl⟩, h⟩
      refine ⟨c, ⟨hc, ?_⟩, rfl⟩
      intro z hz
      have hz' := h (G z) ⟨z, hz, rfl⟩
      rwa [preserve, preserve] at hz'
    · rintro ⟨c, ⟨hc, h⟩, rfl⟩
      refine ⟨⟨c, hc, rfl⟩, ?_⟩
      rintro _ ⟨z, hz, rfl⟩
      rw [preserve, preserve]
      exact h z hz

/-- Theorem 16.1 in displacement form. For Q(v) = vᵀ M v the new cost is
Q(G⁻¹(w'-c')), whose matrix is (G⁻¹)ᵀ M G⁻¹. No minimizing codeword
is selected or discarded. -/
theorem rounding_transport {V W : Type*}
    [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (G : V ≃ₗ[ℝ] W) (C : Set V) (C' : Set W)
    (Q : V → ℝ) (zero : Q 0 = 0) (pos : ∀ v, 0 ≤ Q v) :
    (∀ w, nearest C' (fun w' c' => Q (G.symm (w' - c'))) (G w) =
      G '' nearest C (fun x c => Q (x - c)) w) ↔ C' = G '' C := by
  apply nearest_iff G.toEquiv
  · intro x c
    simpa [zero] using pos (x - c)
  · intro x c
    simp

end HiddenInformation
