/-!
# Private endpoints force a star at minimum storage

Standalone Lean 4.37.1. The list E labels the requests. Each request i
reads two distinct cells a i and b i, in either order. The analytic
input is NoDoubleShared. Everything after that is finite counting.

Theorem forest chooses a leaf for each edge. Theorem Forest.bound
counts these leaves together with any distinct centers. Theorem star
gives a common center and exact storage for a nonempty family.
-/

namespace Gnomon.Star

variable {I C : Type} {E : List I} {a b leaf hub : I → C} {cells : List C}

/-- Some other request reads this cell. -/
def Shared (E : List I) (a b : I → C) (i : I) (x : C) : Prop :=
  ∃ j ∈ E, j ≠ i ∧ (a j = x ∨ b j = x)

def NoDoubleShared (E : List I) (a b : I → C) : Prop :=
  ∀ i ∈ E, ¬ (Shared E a b i (a i) ∧ Shared E a b i (b i))

def Covered (E : List I) (a b : I → C) (cells : List C) : Prop :=
  ∀ i ∈ E, a i ∈ cells ∧ b i ∈ cells

/-- Edges are oriented from distinct leaves to centers. No leaf is a center.
Each fiber of hub is one star, including a possible one-edge component. -/
structure Forest (E : List I) (a b leaf hub : I → C) : Prop where
  ends : ∀ i ∈ E, (a i = leaf i ∧ b i = hub i) ∨ (b i = leaf i ∧ a i = hub i)
  distinct : (E.map leaf).Nodup
  separate : ∀ i ∈ E, ∀ j ∈ E, leaf i ≠ hub j

private theorem nodupMap (f : I → C) (hd : E.Nodup)
    (hinj : ∀ i ∈ E, ∀ j ∈ E, f i = f j → i = j) : (E.map f).Nodup := by
  induction E with
  | nil => simp
  | cons i E ih =>
    obtain ⟨hi, hd⟩ := List.nodup_cons.mp hd
    apply List.nodup_cons.mpr
    constructor
    · intro h
      obtain ⟨j, hj, he⟩ := List.mem_map.mp h
      have eq := hinj j (List.mem_cons_of_mem i hj) i (by simp) he
      exact hi (eq ▸ hj)
    · exact ih hd (fun j hj k hk =>
        hinj j (List.mem_cons_of_mem i hj) k (List.mem_cons_of_mem i hk))

/-- Choose either private end on an isolated edge. No storage cap is needed. -/
theorem forest (hd : E.Nodup) (hne : ∀ i ∈ E, a i ≠ b i)
    (h : NoDoubleShared E a b) : ∃ leaf hub, Forest E a b leaf hub := by
  classical
  let leaf := fun i => if Shared E a b i (a i) then b i else a i
  let hub := fun i => if Shared E a b i (a i) then a i else b i
  have ends (i : I) :
      (a i = leaf i ∧ b i = hub i) ∨ (b i = leaf i ∧ a i = hub i) := by
    by_cases hs : Shared E a b i (a i) <;> simp [leaf, hub, hs]
  have unique (i) (hi : i ∈ E) (j) (hj : j ∈ E)
      (he : a j = leaf i ∨ b j = leaf i) : j = i := by
    apply Classical.byContradiction
    intro hji
    have hs : Shared E a b i (leaf i) := ⟨j, hj, hji, he⟩
    by_cases ha : Shared E a b i (a i)
    · exact h i hi ⟨ha, by simpa [leaf, ha] using hs⟩
    · simp [leaf, ha] at hs
  refine ⟨leaf, hub, fun i _ => ends i, nodupMap leaf hd ?_, ?_⟩
  · intro i hi j hj he
    apply unique j hj i hi
    rcases ends i with ⟨e, _⟩ | ⟨e, _⟩
    · exact Or.inl (e.trans he)
    · exact Or.inr (e.trans he)
  · intro i hi j hj he
    have eq : j = i := by
      apply unique i hi j hj
      rcases ends j with ⟨_, e⟩ | ⟨_, e⟩
      · exact Or.inr (e.trans he.symm)
      · exact Or.inl (e.trans he.symm)
    subst j
    apply hne i hi
    rcases ends i with ⟨e, f⟩ | ⟨e, f⟩
    · exact e.trans (he.trans f.symm)
    · exact f.trans (he.symm.trans e.symm)

theorem Forest.covered (F : Forest E a b leaf hub) (hc : Covered E a b cells) :
    Covered E leaf hub cells := by
  intro i hi
  rcases F.ends i hi with ⟨e, f⟩ | ⟨e, f⟩
  · rw [← e, ← f]
    exact hc i hi
  · rw [← e, ← f]
    exact (hc i hi).symm

/-- n edges and k distinct centers require at least n + k cells.
The covering list may include unused cells or even repetitions. -/
theorem Forest.bound (F : Forest E a b leaf hub) (hc : Covered E a b cells)
    (H : List C) (hd : H.Nodup) (hh : H ⊆ E.map hub) :
    E.length + H.length ≤ cells.length := by
  have dis : (E.map leaf ++ H).Nodup := by
    refine List.nodup_append.mpr ⟨F.distinct, hd, ?_⟩
    intro x hx y hy
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hx
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp (hh hy)
    exact F.separate i hi j hj
  have sub : E.map leaf ++ H ⊆ cells := by
    intro x hx
    rcases List.mem_append.mp hx with hl | hr
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hl
      exact (F.covered hc i hi).1
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (hh hr)
      exact (F.covered hc i hi).2
  simpa using dis.length_le_of_subset sub

/-- A single edge already needs one center in addition to all leaves. -/
theorem Forest.lower (F : Forest E a b leaf hub) (hc : Covered E a b cells)
    {i : I} (hi : i ∈ E) : E.length + 1 ≤ cells.length := by
  apply F.bound hc [hub i] (by simp)
  intro x hx
  exact List.mem_map.mpr ⟨i, hi, (List.mem_singleton.mp hx).symm⟩

/-- Any two remaining endpoints agree. This also holds vacuously for E = []. -/
theorem Forest.collapse (F : Forest E a b leaf hub) (hc : Covered E a b cells)
    (cap : cells.length ≤ E.length + 1) : ∀ i ∈ E, ∀ j ∈ E, hub i = hub j := by
  intro i hi j hj
  apply Classical.byContradiction
  intro ne
  have h := F.bound hc [hub i, hub j] (by simp [ne]) (by
    intro x hx
    rcases List.mem_cons.mp hx with e | e
    · exact List.mem_map.mpr ⟨i, hi, e.symm⟩
    · exact List.mem_map.mpr ⟨j, hj, (List.mem_singleton.mp e).symm⟩)
  simp only [List.length_cons, List.length_nil] at h
  omega

/-- The n + 1 budget is tight and every edge has the same center. -/
theorem star (hd : E.Nodup) (hp : E ≠ []) (hne : ∀ i ∈ E, a i ≠ b i)
    (h : NoDoubleShared E a b) (hc : Covered E a b cells)
    (cap : cells.length ≤ E.length + 1) :
    cells.length = E.length + 1 ∧
      ∃ (c : C) (leaf : I → C), c ∈ cells ∧ Forest E a b leaf (fun _ => c) := by
  obtain ⟨leaf, hub, F⟩ := forest hd hne h
  obtain ⟨i, hi⟩ : ∃ i, i ∈ E := by
    obtain ⟨i, t, rfl⟩ := List.exists_cons_of_ne_nil hp
    exact ⟨i, by simp⟩
  refine ⟨Nat.le_antisymm cap (F.lower hc hi), hub i, leaf, (F.covered hc i hi).2,
    ?_, F.distinct, fun j hj _ _ => F.separate j hj i hi⟩
  intro j hj
  simpa only [F.collapse hc cap j hj i hi] using F.ends j hj

#print axioms forest
#print axioms Forest.bound
#print axioms Forest.lower
#print axioms Forest.collapse
#print axioms star

end Gnomon.Star
