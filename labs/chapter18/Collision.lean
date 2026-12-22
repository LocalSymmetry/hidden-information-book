import Init

/-!
# The 17 targets in Chapter 18, Example U.L3-B
Independent check, 22 December 2026. Lean 4.37.1, no Mathlib.

Every assignment into sixteen entries incurs at least 1/2 in total squared
error for the tied table. A single explicit assignment attains that cost
when tied and zero with two tables and the stated odd-pass shares.
-/
namespace HiddenInformation.Collision

open Lean.Grind Std
attribute [local instance] Semiring.natCast
abbrev Target := Fin 17
abbrev Slot := Fin 16

theorem duplicate (q : Target → Slot) :
    ∃ i j : Target, i < j ∧ q i = q j := by
  apply Classical.byContradiction
  intro h
  have inj : ∀ i j, i ≠ j → q i ≠ q j := by
    intro i j hi he
    by_cases lt : i < j
    · exact h ⟨i, j, lt, he⟩
    · exact h ⟨j, i, by unfold Target at *; omega, he.symm⟩
  have nd : ((List.finRange 17).map q).Nodup :=
    List.Pairwise.map q inj (List.nodup_finRange 17)
  have short := nd.length_le_of_subset
    (l₂ := List.finRange 16) (fun x _ => List.mem_finRange x)
  simp at short

variable {R : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- Two distinct integer targets that share one prediction cost at least 1/2. -/
theorem pair (x : R) (i j : Nat) (h : i < j) :
    1/2 ≤ (x - (i : R))^2 + (x - (j : R))^2 := by
  have sep : (i : R) + 1 ≤ (j : R) := by
    have g := OrderedRing.natCast_le_natCast_of_le (R := R) (i+1) j h
    rw [Semiring.natCast_add] at g
    grind
  have gap := OrderedRing.mul_nonneg (a := (j : R)-i-1) (b := (j : R)-i+1)
    (by grind) (by grind)
  have mid := OrderedRing.sq_nonneg (a := 2*x-(i : R)-(j : R))
  grind

/-- Total squared error on the listed integer targets. -/
def cost (out : Target → R) (xs : List Target) : R :=
  (xs.map (fun i => (out i - (i.val : R))^2)).sum

theorem nonnegative (out : Target → R) (xs : List Target) : 0 ≤ cost out xs := by
  induction xs with
  | nil => simp [cost]
  | cons x xs ih =>
    have h := OrderedRing.sq_nonneg (a := out x - (x.val : R))
    simp only [cost, List.map_cons, List.sum_cons] at ih ⊢
    grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem permute (out : Target → R) {xs ys : List Target} (p : xs.Perm ys) :
    cost out xs = cost out ys := by
  induction p with
  | nil => rfl
  | cons _ _ ih =>
    simp only [cost, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
  | swap =>
    simp only [cost, List.map_cons, List.sum_cons]
    grind
  | trans _ _ a b => exact a.trans b

/-- The lower bound holds over every index assignment and tied table. -/
theorem tied_lower (q : Target → Slot) (c : Slot → R) :
    1/2 ≤ cost (fun i => c (q i)) (List.finRange 17) := by
  obtain ⟨i,j,lt,eq⟩ := duplicate q
  let rest := ((List.finRange 17).erase i).erase j
  have mem : j ∈ (List.finRange 17).erase i :=
    (List.mem_erase_of_ne (by unfold Target at *; omega)).mpr (List.mem_finRange j)
  have p : (List.finRange 17).Perm (i :: j :: rest) :=
    (List.perm_cons_erase (List.mem_finRange i)).trans
      (List.Perm.cons i (List.perm_cons_erase mem))
  rw [permute _ p]
  have lower := pair (c (q j)) i.val j.val lt
  have tail := nonnegative (fun i => c (q i)) rest
  simp only [cost, List.map_cons, List.sum_cons, eq] at tail ⊢
  grind

/-- Only targets 0 and 1 share an index. -/
def slot (i : Target) : Slot := ⟨i.val - 1, by have := i.isLt; omega⟩

/-- Use the indicated entry at index zero, then store 2, ..., 16. -/
def table (first : R) (k : Slot) : R :=
  if k.val = 0 then first else (k.val : R) + 1

def share (i : Target) : R :=
  if i.val = 0 then 3/4 else if i.val = 1 then 1/4 else 1/2

def paired (i : Target) : R :=
  share i * table (-1/2) (slot i) + (1 - share i) * table (3/2) (slot i)

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem ordinary_entry (x : R) (i : Target) (h : 1 < i.val) :
    table x (slot i) = (i.val : R) := by
  have eq : (i.val - 1) + 1 = i.val := by omega
  have cast := Semiring.natCast_add (α := R) (i.val - 1) 1
  rw [eq] at cast
  simp only [table, slot]
  grind

theorem paired_exact (i : Target) : paired i = (i.val : R) := by
  unfold paired
  by_cases h : 1 < i.val
  · rw [ordinary_entry _ i h, ordinary_entry _ i h]
    grind
  have cases : i.val = 0 ∨ i.val = 1 := by omega
  rcases cases with hi | hi <;> simp [share, table, slot, hi] <;> grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem zero_on (out : Target → R) (xs : List Target)
    (ok : ∀ i ∈ xs, out i = (i.val : R)) : cost out xs = 0 := by
  induction xs with
  | nil => simp [cost]
  | cons i xs ih =>
    have h := ok i (List.mem_cons_self ..)
    have t := ih (fun j hj => ok j (List.mem_cons_of_mem i hj))
    simp only [cost, List.map_cons, List.sum_cons] at t ⊢
    rw [h, t]
    grind

theorem paired_cost : cost (paired (R := R)) (List.finRange 17) = 0 :=
  zero_on _ _ (fun i _ => paired_exact i)

theorem tied_attained :
    cost (fun i => table (1/2 : R) (slot i)) (List.finRange 17) = 1/2 := by
  let rest := ((List.finRange 17).erase 0).erase 1
  have mem : (1 : Target) ∈ (List.finRange 17).erase 0 := by decide
  have p : (List.finRange 17).Perm (0 :: 1 :: rest) :=
    (List.perm_cons_erase (List.mem_finRange 0)).trans
      (List.Perm.cons 0 (List.perm_cons_erase mem))
  have clean : ∀ i ∈ rest, 1 < i.val := by decide
  have t := zero_on (fun i => table (1/2 : R) (slot i)) rest
    (fun i hi => ordinary_entry _ i (clean i hi))
  rw [permute _ p]
  simp only [cost, List.map_cons, List.sum_cons] at t ⊢
  rw [t]
  simp [table, slot]
  grind

#print axioms tied_lower
#print axioms tied_attained
#print axioms paired_cost

end HiddenInformation.Collision
