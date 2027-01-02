# Code for "When do images of a few points come from a real scene?"

Checks for the paper by Michael Werman, and the scripts for its tables of random views and its figures.

The numerical checks are not part of the proofs. Where a proof or an example of the paper uses an explicit number, it is verified exactly: `exact_checks.py` (interval arithmetic) and `rieck_identity.py` (computer algebra).

The files are named by topic. Theorem and proposition numbers below are those of the paper.

## Run

```
pip install -r requirements.txt
sh run_all.sh
```

This takes about five minutes. `random_views.py` (about 15 minutes) and `short_focal_lengths.py` (about 5 minutes) are separate.

## Files

| File | What it checks |
|---|---|
| `grunert.py` | shared functions: Grunert's equations, viewpoints (called positions in the code), F_k, Delta |
| `signed_count_with_ties.py` | Theorems 1 and 2 and Lemma 2 for acute triangles with ties (Proposition 6) |
| `rieck_all_triangles.py` | Theorem 3 and Proposition 6: when a triangle fits, and the corrected conjecture of Rieck, for all triangles of Theorem 2(a), with ties |
| `exact_number_obtuse.py` | Theorem 2 for right and obtuse triangles, with the quartic of part (b) |
| `quoted_numbers.py` | the numbers quoted in the paper, and Theorem 2 on random triangles |
| `rieck_conjecture.py` | Rieck's Conjecture 1, as printed and corrected, against exact counts |
| `many_views_tiles.py` | the construction in the proof of Theorem 5 |
| `signs_four_views.py` | Proposition 3: groups of at most four views |
| `four_points_constructions.py` | the constructions for Theorem 7(b) and 7(c), case 1 |
| `two_views_front_top.py` | Theorem 7(c), case 2 (front view and top view); also Theorems 1(c) and 7(a) |
| `two_views_on_lines.py` | Theorem 7(c), case 3 (both views on a line) |
| `approximate_relation.py` | Lemma 6: the approximate relation and its inequality |
| `lines_through_principal_point.py` | the construction for Proposition 5 |
| `examples.py` | the example in Section 5.6 (lines through the principal point): the signs, and the inequality in its proof |
| `rays_in_a_plane.py` | Lemma 3: triangles with their vertices on three rays in a plane |
| `exact_test.py` | the practical test after Proposition 1: do V calibrated views of three points come from a scene? Call `decide(T)` with V triples of angles in radians |
| `exact_test_check.py` | check of this test against the distance equations |
| `short_focal_lengths.py` | Proposition 2: the line test for short focal lengths against the exact test, and the table of simulated scenes |
| `random_views.py` | Table 3 (Section 4.1): how often random views of three points are impossible, decided with `exact_test.py` |
| `exact_checks.py` | certified signs (interval arithmetic, 60 digits) of the explicit numbers used in proofs and examples of the text: the two values of Δ in the proof of the theorem on many views, the examples for Rieck's conjecture, and the two examples of Appendix A with the number of positive roots of the quartic |
| `rieck_identity.py` | exact proof by computer algebra of Δ = −c₁²c₂¹⁴c₃²·D (about 10 minutes; not in `run_all.sh`) |
| `make_figures.py` | Figures 2, 5 and 7 (copies are in `figures/`) |

`signed_count_with_ties.py` reports 9 mismatches among 30,000 cases. These are rounding errors of the solver in double precision (the cases agree with the theorems at 40 digits). They are
close to a vertex.
