/-!
# Balanced width for a down-set with a finite cover

Standalone Lean 4.37.1. Coordinates are distinct natural-number labels.
A face is its membership predicate, so empty and repeated blocks are allowed.
For a finite family use its duplicate-free list of faces for F. The lower
bound holds even if F has duplicates. The theorem 'lower' allows coverage
of more than q*d+r coordinates and only requires r ≤ d.

The theorem 'attained' realizes equality in the arithmetic optimization.
It does not construct the down-set itself.
-/

namespace Gnomon.BlockWidth

def width (d q r : Nat) :=
  1 + (d-r) * (2^q - 1) + r * (2^(q+1) - 1)

/-- The affine support through consecutive powers at q and q+1. -/
theorem tangent (s q : Nat) : (s+1)*2^q ≤ 2^s + q*2^q := by
  by_cases h : s < q
  · exact Nat.le_trans (Nat.mul_le_mul_right (2^q) h) (Nat.le_add_left _ _)
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_gt h)
    clear h
    induction j with
    | zero => rw [Nat.add_zero q, Nat.add_mul, Nat.one_mul, Nat.add_comm]; exact Nat.le_refl _
    | succ j ih =>
      have hp : 2^q ≤ (2:Nat)^(q+j) := Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _)
      rw [← Nat.add_assoc, Nat.pow_succ, Nat.add_mul (q+j+1), Nat.one_mul]
      omega

theorem aggregate (b : List Nat) (q : Nat) :
    (b.sum + b.length)*2^q ≤ (b.map (fun k => 2^k)).sum + b.length*(q*2^q) := by
  induction b with
  | nil => simp
  | cons k b ih =>
    simp only [List.length_cons, List.map_cons, List.sum_cons]
    have h := Nat.add_le_add (tangent k q) ih
    rw [← Nat.add_mul] at h
    rw [show k + b.sum + (b.length+1) = k+1+(b.sum+b.length) by omega,
      Nat.add_mul b.length 1, Nat.one_mul]
    omega

theorem balanced (b : List Nat) (d q r : Nat) (hd : b.length = d)
    (hr : r ≤ d) (hn : q*d + r ≤ b.sum) :
    width d q r ≤ 1 + (b.map (fun k => 2^k - 1)).sum := by
  have hp (k : Nat) : 2^k - 1 + 1 = 2^k :=
    Nat.sub_add_cancel (Nat.one_le_pow k 2 (by decide))
  have e (c : List Nat) :
      (c.map (fun k => 2^k - 1)).sum + c.length = (c.map (fun k => 2^k)).sum := by
    induction c with
    | nil => simp
    | cons k c ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      have := hp k
      omega
  have h := aggregate b q
  have f := e b
  rw [hd] at h f
  have t := Nat.le_trans (Nat.mul_le_mul_right (2^q) (Nat.add_le_add_right hn d)) h
  have a := congrArg (fun k : Nat => (d-r)*k) (hp q)
  have c := congrArg (fun k : Nat => r*k) (hp (q+1))
  rw [Nat.add_mul, Nat.add_mul, Nat.mul_comm q d, Nat.mul_assoc] at t
  rw [Nat.mul_add, Nat.mul_one, Nat.sub_mul d r (2^q)] at a
  rw [Nat.mul_add, Nat.mul_one, Nat.pow_succ, ← Nat.mul_assoc] at c
  have g := Nat.mul_le_mul_right (2^q) hr
  unfold width
  rw [Nat.pow_succ]
  omega

/-- The balanced vector realizes equality even if some blocks have size zero. -/
theorem attained (d q r : Nat) (hr : r ≤ d) :
    ∃ b : List Nat, b.length = d ∧ b.sum = q*d+r ∧
      1 + (b.map (fun k => 2^k - 1)).sum = width d q r := by
  refine ⟨List.replicate (d-r) q ++ List.replicate r (q+1), ?_, ?_, ?_⟩
  · simp [Nat.sub_add_cancel hr]
  · simp only [List.sum_append, List.sum_replicate_nat]
    rw [Nat.mul_add, Nat.mul_one, ← Nat.add_assoc, ← Nat.add_mul, Nat.sub_add_cancel hr, Nat.mul_comm d q]
  · simp [width, List.sum_replicate_nat, Nat.add_assoc]

open Classical
abbrev Face := Nat → Prop

theorem split {α : Type} (p : α → Prop) (l : List α) :
    (l.filter (fun a => decide (p a))).length +
    (l.filter (fun a => decide (¬ p a))).length = l.length := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    by_cases h : p a <;> simp only [List.filter_cons, decide_eq_true_eq, List.length_cons,
      h, not_true, not_false_eq_true, ite_true, ite_false] <;> simp_all <;> omega

/-- Realizing every Boolean pattern on distinct coordinates requires that many faces. -/
theorem cube (xs : List Nat) (F : List Face) (hd : xs.Nodup)
    (hs : ∀ p : Face, ∃ a ∈ F, ∀ x ∈ xs, a x ↔ p x) : 2^xs.length ≤ F.length := by
  induction xs generalizing F with
  | nil =>
    obtain ⟨a,ha,_⟩ := hs (fun _ => False)
    exact List.length_pos_of_mem ha
  | cons x xs ih =>
    obtain ⟨hx,hd⟩ := List.nodup_cons.mp hd
    have h (b : Prop) : 2^xs.length ≤
        (F.filter (fun a => decide (a x ↔ b))).length := by
      apply ih _ hd
      intro p
      obtain ⟨a,ha,hp⟩ := hs (fun y => if y = x then b else p y)
      refine ⟨a, List.mem_filter.mpr ⟨ha, ?_⟩, ?_⟩
      · simpa using hp x (by simp)
      · intro y hy
        have he : y ≠ x := fun e => hx (e ▸ hy)
        simpa [he] using hp y (by simp [hy])
    have h1 := h True
    have h2 := h False
    simp only [iff_true, iff_false] at h1 h2
    have hspl := split (fun a : Face => a x) F
    rw [List.length_cons, Nat.pow_succ]
    omega

/-- Only subsets of each covering face supported on the current coordinates are needed. -/
theorem cover (xs : List Nat) (F A : List Face) (hd : xs.Nodup)
    (he : (fun _ => False) ∈ F)
    (hc : ∀ x ∈ xs, ∃ a ∈ A, a x)
    (hf : ∀ a ∈ A, ∀ p : Face, (∀ x, p x → x ∈ xs ∧ a x) → p ∈ F) :
    ∃ b : List Nat, b.length = A.length ∧ b.sum = xs.length ∧
      1 + (b.map (fun k => 2^k - 1)).sum ≤ F.length := by
  induction A generalizing xs F with
  | nil =>
    have hx : xs = [] := by
      cases xs with
      | nil => rfl
      | cons x xs => obtain ⟨a,h,_⟩ := hc x (by simp); simp at h
    refine ⟨[], rfl, by simp [hx], ?_⟩
    exact List.length_pos_of_mem he
  | cons a A ih =>
    let u := xs.filter (fun x => decide (a x))
    let v := xs.filter (fun x => decide (¬ a x))
    let hits := fun p : Face => ∃ x, p x ∧ a x
    let G := F.filter (fun p => decide (hits p))
    let H := F.filter (fun p => decide (¬ hits p))
    have eu : u.length + v.length = xs.length := split a xs
    have eg : G.length + H.length = F.length := split hits F
    have hv (x) (hx : x ∈ v) : x ∈ xs ∧ ¬ a x := by simpa [v] using hx
    have hu (x) (hx : x ∈ u) : x ∈ xs ∧ a x := by simpa [u] using hx
    have recov : ∀ x ∈ v, ∃ p ∈ A, p x := by
      intro x hx
      obtain ⟨p,hp,h⟩ := hc x (hv x hx).1
      rcases List.mem_cons.mp hp with e | m
      · subst p; exact ((hv x hx).2 h).elim
      · exact ⟨p,m,h⟩
    have refam : ∀ c ∈ A, ∀ p : Face, (∀ x, p x → x ∈ v ∧ c x) → p ∈ H := by
      intro c h p hp
      apply List.mem_filter.mpr
      refine ⟨hf c (List.mem_cons_of_mem _ h) p (fun x hx =>
        ⟨(hv x (hp x hx).1).1, (hp x hx).2⟩), decide_eq_true ?_⟩
      rintro ⟨x,hx,ha⟩
      exact (hv x (hp x hx).1).2 ha
    have he' : (fun _ => False) ∈ H := by simp [H,hits,he]
    obtain ⟨b,hl,hs,hw⟩ := ih v H (hd.sublist List.filter_sublist) he' recov refam
    have hg : 2^u.length ≤ ((fun _ => False) :: G).length := by
      apply cube u _ (hd.sublist List.filter_sublist)
      intro p
      by_cases h : ∃ x ∈ u, p x
      · obtain ⟨x,hx,hp⟩ := h
        refine ⟨fun y => y ∈ u ∧ p y, List.mem_cons_of_mem _ ?_, ?_⟩
        · exact List.mem_filter.mpr ⟨hf a (by simp) _ (fun y hy => hu y hy.1),
            decide_eq_true (show hits _ from ⟨x,⟨hx,hp⟩,(hu x hx).2⟩)⟩
        · intro y hy; simp [hy]
      · refine ⟨fun _ => False, by simp, ?_⟩
        intro x hx
        exact ⟨False.elim, fun hp => h ⟨x,hx,hp⟩⟩
    refine ⟨u.length :: b, by simp [hl], by simp [hs,eu], ?_⟩
    simp only [List.length_cons] at hg
    simp only [List.map_cons,List.sum_cons]
    omega

/-- A down-set containing the empty face and a cover by A has the indicated size. -/
theorem lower (xs : List Nat) (F A : List Face) (hd : xs.Nodup)
    (he : (fun _ => False) ∈ F) (ha : A ⊆ F)
    (hc : ∀ x ∈ xs, ∃ a ∈ A, a x)
    (hf : ∀ a ∈ F, ∀ p : Face, (∀ x, p x → a x) → p ∈ F)
    (q r : Nat) (hr : r ≤ A.length) (hn : q*A.length+r ≤ xs.length) :
    width A.length q r ≤ F.length := by
  obtain ⟨b,hl,hs,hw⟩ := cover xs F A hd he hc
    (fun a h p hp => hf a (ha h) p (fun x hx => (hp x hx).2))
  exact Nat.le_trans (balanced b _ q r hl hr (by omega)) hw

#print axioms cube
#print axioms cover
#print axioms lower

#print axioms attained
#print axioms tangent
#print axioms aggregate
#print axioms balanced
end Gnomon.BlockWidth
