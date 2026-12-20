/- A finite pool with an arbitrary ordered scalar type. Only the listed algebraic
   laws are needed. Lean core alone suffices for this argument. -/
namespace CorePool

variable {R I : Type} [Zero R] [Add R] [Mul R] [Sub R] [LE R]

def total (f : I → R) : List I → R
  | [] => 0
  | i :: tail => f i + total f tail

/-- A sum over the rivals, after centering all prices at the winner's price. -/
theorem multiplier
    (zero_le_zero : (0 : R) ≤ 0)
    (add_nonneg : ∀ {u v : R}, 0 ≤ u → 0 ≤ v → 0 ≤ u + v)
    (mul_nonneg : ∀ {u v : R}, 0 ≤ u → 0 ≤ v → 0 ≤ u * v)
    (sub_nonneg : ∀ {u v : R}, u ≤ v → 0 ≤ v - u)
    (zero_add : ∀ u : R, 0 + u = u)
    (zero_mul : ∀ u : R, 0 * u = 0)
    (add_mul : ∀ u v t : R, (u + v) * t = u * t + v * t)
    (mul_add : ∀ u v t : R, u * (v + t) = u * v + u * t)
    (assoc : ∀ u v t : R, (u + v) + t = u + (v + t))
    (comm : ∀ u v : R, u + v = v + u)
    (diff : ∀ u v t : R, u - t = (u - v) + (v - t))
    (rivals : List I) (w p : I → R) (winnerWeight winnerPrice fit : R)
    (balance : winnerWeight + total w rivals = 0)
    (weights : ∀ i ∈ rivals, 0 ≤ w i)
    (feasible : ∀ i ∈ rivals, winnerPrice ≤ p i) :
    0 ≤ winnerWeight * (winnerPrice - fit) + total (fun i => w i * (p i - fit)) rivals := by
  have split (xs : List I) :
      total (fun i => w i * (p i - fit)) xs =
        total w xs * (winnerPrice - fit) + total (fun i => w i * (p i - winnerPrice)) xs := by
    induction xs with
    | nil => simp only [total, zero_mul, zero_add]
    | cons i tail ih =>
      simp only [total]
      rw [ih, diff (p i) winnerPrice fit, mul_add, add_mul]
      rw [comm (w i * (p i - winnerPrice)) (w i * (winnerPrice - fit)), assoc,
        assoc (w i * (winnerPrice - fit)) (total w tail * (winnerPrice - fit)),
        ← assoc (w i * (p i - winnerPrice)), comm (w i * (p i - winnerPrice))
          (total w tail * (winnerPrice - fit)), assoc (total w tail * (winnerPrice - fit))]
  rw [split, ← assoc, ← add_mul, balance, zero_mul, zero_add]
  clear balance
  induction rivals with
  | nil => exact zero_le_zero
  | cons i tail ih =>
    exact add_nonneg
      (mul_nonneg (weights i (List.Mem.head _)) (sub_nonneg (feasible i (List.Mem.head _))))
      (ih (fun j hj => weights j (List.mem_cons_of_mem i hj))
          (fun j hj => feasible j (List.mem_cons_of_mem i hj)))

#print axioms multiplier

end CorePool
