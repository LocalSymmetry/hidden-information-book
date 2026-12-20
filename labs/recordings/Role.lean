import Std

/- Binary tape experiments. All masses are unnormalized. The two certificates in
   frontier are hypotheses. The cover half is analyzed independently below. -/

namespace Role

section Accounting
variable {K : Type} [Lean.Grind.CommRing K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [Lean.Grind.OrderedRing K]
  [DecidableRel (fun a b : K => a ≤ b)]

def lo (x y : K) := if x ≤ y then x else y
def hi (x y : K) := if x ≤ y then y else x

/-- In the accounting identities, G is the guess budget and d counts contested pairs. -/
theorem arithmetic (m M n a b C G : K)
    (rows : m = M + n) (live : C = M + M + a + b) (cap : m ≤ G) :
    let d := hi 0 (a + b - n)
    let t := lo d (G - m)
    0 ≤ t ∧ t ≤ d ∧ m + t ≤ G ∧ C - d + t = lo C (G + M) := by
  dsimp [hi, lo]
  grind

/-- If upper bounds and paired allocations are supplied, the proposed frontier
    is attained and bounds every other feasible success at the same budget. -/
theorem frontier (m M n a b C G : K)
    (rows : m = M + n) (live : C = M + M + a + b) (cap : m ≤ G)
    (feasible : K → K → Prop)
    (upper : ∀ s g, feasible s g → s ≤ C ∧ s ≤ g + M)
    (paired : ∀ t, 0 ≤ t → t ≤ hi 0 (a + b - n) →
      ∃ g, g ≤ m + t ∧ feasible (C - hi 0 (a + b - n) + t) g) :
    (∃ g, g ≤ G ∧ feasible (lo C (G + M)) g) ∧
    (∀ s g, feasible s g → g ≤ G → s ≤ lo C (G + M)) := by
  obtain ⟨ht, hd, hg, eq⟩ := arithmetic m M n a b C G rows live cap
  constructor
  · obtain ⟨g, bound, witness⟩ := paired _ ht hd
    rw [eq] at witness
    exact ⟨g, by grind, witness⟩
  · intro s g feasibleSG allowed
    obtain ⟨cBound, gBound⟩ := upper s g feasibleSG
    unfold lo
    grind

end Accounting

/-- Place the a live left rows first and the b live right rows last among n
    positions. The contested positions are indexed exactly once by Fin (a+b-n).
    Subtraction on Nat truncates at zero. -/
theorem contested_indices (n a b : Nat) (ha : a ≤ n) (hb : b ≤ n) :
    let pos := fun j : Fin (a + b - n) => n - b + j.val
    (∀ i : Nat, (i < n ∧ i < a ∧ n - b ≤ i) ↔ ∃ j, i = pos j) ∧
    (∀ j k, pos j = pos k → j = k) := by
  dsimp
  constructor
  · intro i
    constructor
    · intro live
      exact ⟨⟨i - (n - b), by omega⟩, by dsimp; omega⟩
    · rintro ⟨j, rfl⟩
      omega
  · intro j k h
    omega

section Cover
variable {R H : Type} (rows : List R) (answer : R → Bool)
  (ok : R → H → Bool) (removed : R → Bool)

/-- The row set selected by removed meets every opposite-answer shared success. -/
def Cover : Prop :=
  ∀ u ∈ rows, ∀ v ∈ rows, ∀ h, answer u ≠ answer v →
    ok u h = true → ok v h = true → removed u = true ∨ removed v = true

/-- Guess true if an undeleted true row accepts the tape, and false otherwise. -/
def color (h : H) : Bool :=
  rows.any fun u => !removed u && ok u h && answer u

theorem color_correct (hc : Cover rows answer ok removed)
    {u : R} (hu : u ∈ rows) {h : H} (keep : removed u = false)
    (good : ok u h = true) :
    color rows answer ok removed h = answer u := by
  unfold color
  cases ans : answer u with
  | true =>
    apply List.any_eq_true.mpr
    exact ⟨u, hu, by simp [keep, good, ans]⟩
  | false =>
    apply List.any_eq_false.mpr
    intro v hv hit
    simp at hit
    obtain ⟨⟨keepv, goodv⟩, ansv⟩ := hit
    have clash := hc u hu v hv h (by simp [ans, ansv]) good goodv
    simp [keep, keepv] at clash

theorem cover_iff_decoder :
    Cover rows answer ok removed ↔
    ∃ guess : H → Bool, ∀ u ∈ rows, ∀ h, removed u = false →
      ok u h = true → guess h = answer u := by
  constructor
  · exact fun hc => ⟨color rows answer ok removed,
      fun _ hu _ keep good => color_correct rows answer ok removed hc hu keep good⟩
  · rintro ⟨guess, right⟩ u hu v hv h opp goodu goodv
    cases ku : removed u with
    | true => exact Or.inl rfl
    | false =>
      cases kv : removed v with
      | true => exact Or.inr rfl
      | false =>
        exact False.elim (opp ((right u hu h ku goodu).symm.trans (right v hv h kv goodv)))

variable {K : Type} [Lean.Grind.CommRing K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [Lean.Grind.OrderedRing K]

def mass (w : R → H → K) (test : R → H → Bool) : List (R × H) → K
  | [] => 0
  | (u, h) :: tail => (if test u h then w u h else 0) + mass w test tail

/-- Success mass is at most the mass correctly decoded plus the mass on removed rows.
    The same decoder works for every list of events and nonnegative choice of weights. -/
theorem mass_bound (hc : Cover rows answer ok removed)
    (w : R → H → K) (nonneg : ∀ u h, 0 ≤ w u h)
    (events : List (R × H)) (inside : ∀ e ∈ events, e.1 ∈ rows) :
    mass w ok events ≤
      mass w (fun u h => color rows answer ok removed h == answer u) events +
      mass w (fun u _ => removed u) events := by
  induction events with
  | nil => simp only [mass]; grind
  | cons e tail ih =>
    obtain ⟨u, h⟩ := e
    have hu : u ∈ rows := inside (u, h) (by simp)
    have bound := ih (fun s hs => inside s (by simp [hs]))
    have pos := nonneg u h
    have right := @color_correct R H rows answer ok removed hc u hu h
    simp only [mass, beq_iff_eq]
    grind

end Cover
end Role

#print axioms Role.frontier
#print axioms Role.contested_indices
#print axioms Role.cover_iff_decoder
#print axioms Role.mass_bound
