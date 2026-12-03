import Mathlib

open Polynomial Set Filter

namespace MoeckelCertificate

theorem exists_root_between {f : ℝ[X]} {a b : ℝ} (hab : a < b) (h : f.eval a * f.eval b < 0) :
    ∃ r ∈ Ioo a b, f.eval r = 0 := by
  have hc : ContinuousOn (fun t => f.eval t) (Icc a b) := (Polynomial.continuous f).continuousOn
  rcases lt_or_gt_of_ne (show f.eval a ≠ 0 by intro h0; simp [h0] at h) with ha | ha
  · have hb : 0 < f.eval b := by
      rcases le_or_gt (f.eval b) 0 with hb | hb
      · nlinarith [mul_nonneg_of_nonpos_of_nonpos ha.le hb]
      · exact hb
    obtain ⟨r, hr, hr0⟩ := intermediate_value_Ioo hab.le hc ⟨ha, hb⟩
    exact ⟨r, hr, hr0⟩
  · have hb : f.eval b < 0 := by
      rcases le_or_gt 0 (f.eval b) with hb | hb
      · nlinarith [mul_nonneg ha.le hb]
      · exact hb
    obtain ⟨r, hr, hr0⟩ := intermediate_value_Ioo' hab.le hc ⟨hb, ha⟩
    exact ⟨r, hr, hr0⟩

theorem roots_of_sign_changes (f : ℝ[X]) (N : ℕ) (hdeg : f.natDegree = 2 * N)
    (heven : ∀ t : ℝ, f.eval (-t) = f.eval t) (x : ℕ → ℝ) (hx0 : 0 < x 0) (hmono : StrictMono x)
    (hsign : ∀ i < N, f.eval (x i) * f.eval (x (i + 1)) < 0) :
    f.roots.card = 2 * N ∧ f.roots.Nodup := by
  rcases Nat.eq_zero_or_pos N with hN | hN
  · subst hN
    have hc : f.roots.card = 0 := by
      have := Polynomial.card_roots' f
      omega
    refine ⟨by simpa using hc, ?_⟩
    rw [Multiset.card_eq_zero.mp hc]
    exact Multiset.nodup_zero
  have hf : f ≠ 0 := by
    intro h0
    have := hsign 0 hN
    simp [h0] at this
  have hex : ∀ i, i < N → ∃ r ∈ Ioo (x i) (x (i + 1)), f.eval r = 0 := fun i hi =>
    exists_root_between (hmono (Nat.lt_succ_self i)) (hsign i hi)
  choose! r hr using hex
  have hrpos : ∀ i, i < N → 0 < r i := fun i hi =>
    lt_of_lt_of_le hx0 (le_of_lt (lt_of_le_of_lt (hmono.monotone (Nat.zero_le i)) (hr i hi).1.1))
  have hrmono : ∀ i j, i < N → j < N → i < j → r i < r j := by
    intro i j hi hj hij
    calc r i < x (i + 1) := (hr i hi).1.2
      _ ≤ x j := hmono.monotone hij
      _ < r j := (hr j hj).1.1
  have hinj : Set.InjOn r (Finset.range N : Set ℕ) := by
    intro i hi j hj hij
    simp only [Finset.coe_range, Set.mem_Iio] at hi hj
    by_contra hne
    rcases lt_or_gt_of_ne hne with h | h
    · exact absurd hij (ne_of_lt (hrmono i j hi hj h))
    · exact absurd hij (ne_of_gt (hrmono j i hj hi h))
  have hinj' : Set.InjOn (fun i => -r i) (Finset.range N : Set ℕ) := by
    intro i hi j hj hij
    exact hinj hi hj (neg_injective hij)
  set P := (Finset.range N).image r
  set Q := (Finset.range N).image (fun i => -r i)
  have hP : P.card = N := by
    rw [Finset.card_image_of_injOn hinj, Finset.card_range]
  have hQ : Q.card = N := by
    rw [Finset.card_image_of_injOn hinj', Finset.card_range]
  have hdisj : Disjoint P Q := by
    rw [Finset.disjoint_left]
    intro a ha hb
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp ha
    obtain ⟨j, hj, hji⟩ := Finset.mem_image.mp hb
    have h1 := hrpos i (Finset.mem_range.mp hi)
    have h2 := hrpos j (Finset.mem_range.mp hj)
    linarith
  have hsub : P ∪ Q ⊆ f.roots.toFinset := by
    intro a ha
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hf, Polynomial.IsRoot.def]
    rcases Finset.mem_union.mp ha with ha | ha
    · obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp ha
      exact (hr i (Finset.mem_range.mp hi)).2
    · obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp ha
      rw [heven]
      exact (hr i (Finset.mem_range.mp hi)).2
  have hcardPQ : (P ∪ Q).card = 2 * N := by
    rw [Finset.card_union_of_disjoint hdisj, hP, hQ]
    ring
  have h1 : 2 * N ≤ f.roots.toFinset.card := hcardPQ ▸ Finset.card_le_card hsub
  have h2 : f.roots.toFinset.card ≤ f.roots.card := Multiset.toFinset_card_le _
  have h3 : f.roots.card ≤ 2 * N := hdeg ▸ Polynomial.card_roots' f
  refine ⟨le_antisymm h3 (h1.trans h2), ?_⟩
  exact Multiset.toFinset_card_eq_card_iff_nodup.mp (le_antisymm h2 (h3.trans h1))

theorem exists_pos_root_of_neg_at_zero (f : ℝ[X]) (hmonic : f.Monic) (hdeg : 0 < f.degree)
    (h0 : f.eval 0 < 0) : ∃ s, 0 < s ∧ f.eval s = 0 := by
  have hlim : Tendsto (fun t => f.eval t) atTop atTop :=
    Polynomial.tendsto_atTop_of_leadingCoeff_nonneg f hdeg (by rw [hmonic.leadingCoeff]; norm_num)
  obtain ⟨b, hb⟩ := (hlim.eventually (eventually_gt_atTop 0)).exists_forall_of_atTop
  set c := max b 1
  have hc : 0 < c := lt_of_lt_of_le one_pos (le_max_right b 1)
  have hfc : 0 < f.eval c := hb c (le_max_left b 1)
  obtain ⟨r, hr, hr0⟩ := intermediate_value_Ioo hc.le (Polynomial.continuous f).continuousOn ⟨h0, hfc⟩
  exact ⟨r, hr.1, hr0⟩

end MoeckelCertificate
