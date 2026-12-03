import Mathlib

open Polynomial

namespace MoeckelCertificate

theorem coeff_nonneg_mul {p q : ℝ[X]} (hp : ∀ n, 0 ≤ p.coeff n) (hq : ∀ n, 0 ≤ q.coeff n) (n : ℕ) :
    0 ≤ (p * q).coeff n := by
  rw [coeff_mul]
  exact Finset.sum_nonneg fun x _ => mul_nonneg (hp _) (hq _)

theorem coeff_nonneg_prod_X_sub_C (s : Multiset ℝ) (hs : ∀ r ∈ s, r ≤ 0) (n : ℕ) :
    0 ≤ ((s.map fun a => X - C a).prod).coeff n := by
  induction s using Multiset.induction_on generalizing n with
  | empty => simp [coeff_one]; split_ifs <;> norm_num
  | cons r s ih =>
    rw [Multiset.map_cons, Multiset.prod_cons]
    refine coeff_nonneg_mul (fun k => ?_) (fun k => ih (fun x hx => hs x (Multiset.mem_cons_of_mem hx)) k) n
    have hr : r ≤ 0 := hs r (Multiset.mem_cons_self r s)
    rw [coeff_sub, coeff_X, coeff_C]
    split_ifs <;> linarith

theorem coeff_nonneg_of_roots_nonpos {p : ℝ[X]} (hmonic : p.Monic) (hsplit : p.roots.card = p.natDegree)
    (hroots : ∀ r ∈ p.roots, r ≤ 0) (n : ℕ) : 0 ≤ p.coeff n := by
  rw [← prod_multiset_X_sub_C_of_monic_of_roots_card_eq hmonic hsplit]
  exact coeff_nonneg_prod_X_sub_C _ hroots n

theorem not_all_roots_nonpos_of_neg_coeff {p : ℝ[X]} (hmonic : p.Monic) {n : ℕ} (hn : p.coeff n < 0) :
    ¬ (p.roots.card = p.natDegree ∧ ∀ r ∈ p.roots, r ≤ 0) := by
  rintro ⟨hsplit, hroots⟩
  exact absurd (coeff_nonneg_of_roots_nonpos hmonic hsplit hroots n) (not_le.mpr hn)

end MoeckelCertificate
