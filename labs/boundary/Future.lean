/-!
# Exact prediction under deterministic interventions

An output can itself be a tuple of readouts. A word lists edits in execution
order. All results except the final size bound allow arbitrary state spaces.
Lean 4 core only.
-/

namespace Gnomon

universe u v w z

structure System (X : Type u) (A : Type v) (O : Type w) where
  edit : A → X → X
  out : X → O

namespace System

variable {X : Type u} {A : Type v} {O : Type w} {C : Type z}
variable (M : System X A O)

def run (x : X) : List A → X
  | [] => x
  | a :: w => run (M.edit a x) w

theorem run_append (x : X) (v w : List A) :
    M.run x (v ++ w) = M.run (M.run x v) w := by
  induction v generalizing x with
  | nil => rfl
  | cons a v ih => exact ih (M.edit a x)

def Future (x y : X) : Prop :=
  ∀ w, M.out (M.run x w) = M.out (M.run y w)

def futures : Setoid X where
  r := M.Future
  iseqv := ⟨fun _ _ => rfl, fun h w => (h w).symm,
    fun h k w => (h w).trans (k w)⟩

theorem rightInvariant {x y : X} (h : M.Future x y) (v : List A) :
    M.Future (M.run x v) (M.run y v) := by
  intro w
  rw [← M.run_append, ← M.run_append]
  exact h (v ++ w)

structure Congruence (R : X → X → Prop) : Prop where
  read : ∀ x y, R x y → M.out x = M.out y
  step : ∀ a x y, R x y → R (M.edit a x) (M.edit a y)

theorem futureCongruence : M.Congruence M.Future :=
  ⟨fun _ _ h => h [], fun a _ _ h w => h (a :: w)⟩

/-- Maximal even among relations for which equivalence was never assumed. -/
theorem coarsest {R : X → X → Prop} (h : M.Congruence R)
    {x y : X} (xy : R x y) : M.Future x y := by
  intro w
  induction w generalizing x y with
  | nil => exact h.read x y xy
  | cons a w ih => exact ih (h.step a x y xy)

def project : X → Quotient M.futures := Quotient.mk M.futures

theorem project_eq {x y : X} : M.project x = M.project y ↔ M.Future x y :=
  ⟨Quotient.exact, @Quotient.sound X M.futures x y⟩

def reduced : System (Quotient M.futures) A O where
  out := Quotient.lift M.out M.futureCongruence.read
  edit a := Quotient.lift (fun x => M.project (M.edit a x))
    (fun x y h => M.project_eq.mpr (M.futureCongruence.step a x y h))

/-- The code carries both the readout and its own deterministic updates. -/
structure Realizes (q : X → C) (N : System C A O) : Prop where
  read : ∀ x, N.out (q x) = M.out x
  step : ∀ a x, N.edit a (q x) = q (M.edit a x)

theorem realizes_project : M.Realizes M.project M.reduced :=
  ⟨fun _ => rfl, fun _ _ => rfl⟩

variable {M} {q : X → C} {N : System C A O}

theorem Realizes.kernel (h : M.Realizes q N) :
    M.Congruence (fun x y => q x = q y) where
  read x y e := by rw [← h.read x, ← h.read y, e]
  step a x y e := by rw [← h.step a x, ← h.step a y, e]

/-- Take the codomain to be the represented codes. Surjectivity avoids any
    conditions on how a decoder would behave at unused codes. -/
theorem realization_iff (onto : Function.Surjective q) :
    (∃ N : System C A O, M.Realizes q N) ↔ M.Congruence (fun x y => q x = q y) := by
  constructor
  · rintro ⟨N, h⟩
    exact h.kernel
  · intro h
    let rep c := Classical.choose (onto c)
    have back (c) : q (rep c) = c := Classical.choose_spec (onto c)
    exact ⟨⟨fun a c => q (M.edit a (rep c)), fun c => M.out (rep c)⟩,
      fun x => h.read _ _ (back (q x)), fun a x => h.step a _ _ (back (q x))⟩

/-- A code can predict all observations even when it cannot update itself.
    Such a code still determines a unique state of the future quotient. -/
theorem prediction_iff (onto : Function.Surjective q) :
    (∀ x y, q x = q y → M.Future x y) ↔
    ∃ f : C → Quotient M.futures, (∀ x, f (q x) = M.project x) ∧
      ∀ g, (∀ x, g (q x) = M.project x) → g = f := by
  constructor
  · intro h
    let f c := M.project (Classical.choose (onto c))
    have fac (x) : f (q x) = M.project x :=
      M.project_eq.mpr (h _ _ (Classical.choose_spec (onto (q x))))
    refine ⟨f, fac, fun g hg => ?_⟩
    funext c
    obtain ⟨x, rfl⟩ := onto c
    exact (hg x).trans (fac x).symm
  · rintro ⟨f, fac, _⟩ x y e
    exact M.project_eq.mp ((fac x).symm.trans ((congrArg f e).trans (fac y)))

theorem Realizes.factor (h : M.Realizes q N) (onto : Function.Surjective q) :
    ∃ f : C → Quotient M.futures, (∀ x, f (q x) = M.project x) ∧
      N.Realizes f M.reduced ∧ Function.Surjective f := by
  obtain ⟨f, fac, _⟩ := (prediction_iff (M := M) onto).mp
    (fun _ _ e => M.coarsest h.kernel e)
  refine ⟨f, fac, ⟨?_, ?_⟩, ?_⟩
  · intro c
    obtain ⟨x, rfl⟩ := onto c
    rw [fac, h.read]
    rfl
  · intro a c
    obtain ⟨x, rfl⟩ := onto c
    rw [fac, h.step, fac]
    rfl
  · intro s
    exact Quotient.inductionOn s (fun x => ⟨q x, fac x⟩)

/-! ## Finite witnesses -/

/-- Depth zero runs no tests. Depth one tests the current output. -/
def Agrees (M : System X A O) (n : Nat) (x y : X) : Prop :=
  ∀ w : List A, w.length < n → M.out (M.run x w) = M.out (M.run y w)

variable {x y : X} {n : Nat}

theorem agrees_succ : M.Agrees (n + 1) x y ↔
    M.out x = M.out y ∧ ∀ a, M.Agrees n (M.edit a x) (M.edit a y) := by
  constructor
  · intro h
    exact ⟨h [] (Nat.zero_lt_succ n), fun a w hw => h (a :: w) (Nat.succ_lt_succ hw)⟩
  · rintro ⟨h, next⟩ (_ | ⟨a, w⟩) hw
    · exact h
    · exact next a w (Nat.succ_lt_succ_iff.mp hw)

theorem stable_depth (stop : ∀ a b, M.Agrees n a b → M.Agrees (n + 1) a b)
    (h : M.Agrees n x y) : M.Future x y :=
  M.coarsest (R := M.Agrees n)
    ⟨fun a b e => (agrees_succ.mp (stop a b e)).1,
     fun i a b e => (agrees_succ.mp (stop a b e)).2 i⟩ h

private theorem weaken (h : M.Agrees (n + 1) x y) : M.Agrees n x y :=
  fun w hw => h w (Nat.lt_succ_of_lt hw)

private theorem depthEqv (M : System X A O) (n : Nat) : Equivalence (M.Agrees n) :=
  ⟨fun _ _ _ => rfl, fun h w hw => (h w hw).symm,
    fun h k w hw => (h w hw).trans (k w hw)⟩

/-- A failure still hidden at depth n forces every refinement through n+1
    to split a class. Keep one representative per class already found. -/
private theorem manyClasses (n : Nat) (h : M.Agrees n x y) (bad : ¬ M.Future x y) :
    ∃ l : List X, l.length = n + 2 ∧ l.Pairwise (fun a b => ¬ M.Agrees (n + 1) a b) := by
  obtain ⟨l, size, sep⟩ : ∃ l : List X, l.length = n + 1 ∧
      l.Pairwise (fun a b => ¬ M.Agrees n a b) := by
    cases n with
    | zero => exact ⟨[x], rfl, .cons (by simp) .nil⟩
    | succ k => exact manyClasses k (weaken h) bad
  have split : ¬ ∀ a b, M.Agrees n a b → M.Agrees (n + 1) a b :=
    fun stop => bad (stable_depth stop h)
  obtain ⟨a, ha⟩ := Classical.not_forall.mp split
  obtain ⟨b, hb⟩ := Classical.not_forall.mp ha
  obtain ⟨ab, diff⟩ := Classical.not_imp.mp hb
  have fresh : ∃ t, ∀ z ∈ l, ¬ M.Agrees (n + 1) t z := by
    by_cases found : ∃ c ∈ l, M.Agrees (n + 1) a c
    · obtain ⟨c, hc, ac⟩ := found
      refine ⟨b, fun d hd bd => ?_⟩
      have unique := List.Pairwise.forall_of_forall_of_flip
        (R := fun u v => M.Agrees n u v → u = v) (fun _ _ _ => rfl)
        (sep.imp (fun ne e => (ne e).elim))
        (sep.imp (fun ne e => (ne ((M.depthEqv n).symm e)).elim))
      have e := M.depthEqv n
      have cd : c = d := unique hc hd (e.trans (e.symm (weaken ac)) (e.trans ab (weaken bd)))
      subst d
      exact diff ((M.depthEqv _).trans ac ((M.depthEqv _).symm bd))
    · exact ⟨a, fun c hc ac => found ⟨c, hc, ac⟩⟩
  obtain ⟨t, ht⟩ := fresh
  exact ⟨t :: l, congrArg Nat.succ size, .cons ht (sep.imp (fun ne e => ne (weaken e)))⟩

/-- K predictive codes suffice to bound a witness by K−2 edits, even on
    infinite state spaces. One can take q to be the future projection. -/
theorem code_witness (codes : List C) (cover : ∀ z, q z ∈ codes)
    (predict : ∀ a b, q a = q b → M.Future a b) (bad : ¬ M.Future x y) :
    ∃ w : List A, w.length + 2 ≤ codes.length ∧ M.out (M.run x w) ≠ M.out (M.run y w) := by
  apply Classical.byContradiction
  intro no
  have h : M.Agrees (codes.length - 1) x y := by
    intro w hw
    exact Classical.byContradiction (fun ne => no ⟨w, by omega, ne⟩)
  obtain ⟨l, size, sep⟩ := manyClasses _ h bad
  have nd : (l.map q).Nodup := by
    rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
    apply sep.imp
    intro a b ne e
    exact ne (fun w _ => predict a b e w)
  have bound := nd.length_le_of_subset (l₂ := codes) (by
    intro c hc
    obtain ⟨z, _, rfl⟩ := List.mem_map.mp hc
    exact cover z)
  rw [List.length_map] at bound
  omega

/-- Identity coding gives the N−2 bound on N states, with no restriction
    on the intervention alphabet. The additive form covers N below two. -/
theorem short_witness (states : List X) (all : ∀ z, z ∈ states) (bad : ¬ M.Future x y) :
    ∃ w : List A, w.length + 2 ≤ states.length ∧ M.out (M.run x w) ≠ M.out (M.run y w) :=
  code_witness (q := id) states all (fun _ _ e w => congrArg (fun z => M.out (M.run z w)) e) bad

#print axioms run_append
#print axioms rightInvariant
#print axioms futureCongruence
#print axioms coarsest
#print axioms project_eq
#print axioms realizes_project
#print axioms realization_iff
#print axioms prediction_iff
#print axioms Realizes.factor
#print axioms agrees_succ
#print axioms stable_depth
#print axioms code_witness
#print axioms short_witness

end System
end Gnomon
