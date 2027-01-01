# Code for "When do images of a few points come from a real scene?"

Numerical checks for the paper by Michael Werman, and the scripts for its tables of random views and its figures.
The checks are not part of the proofs.

## Run

```
pip install -r requirements.txt
sh run_all.sh
```

This takes about five minutes. `random_views.py` (about 15 minutes) and `proposition_2_short_focal.py` (about 5 minutes) are separate.

## Files

| File | What it checks |
|---|---|
| `grunert.py` | shared functions: Grunert's equations, viewpoints (called positions in the code), F_k, Delta |
| `theorems_1_2_ties.py` | Theorems 1 and 2 and Lemma 2 for acute triangles with ties (Proposition 5) |
| `rieck_all_triangles.py` | Proposition 5: the corrected conjecture of Rieck for all triangles of Theorem 2(a), with ties |
| `theorem_2_all_triangles.py` | Theorem 2 for right and obtuse triangles, with the quartic of part (b) |
| `quoted_numbers.py` | the numbers quoted in the paper, and Theorem 2 on random triangles |
| `rieck_conjecture.py` | Rieck's Conjecture 1, as printed and corrected, against exact counts |
| `theorem_4_tiles.py` | the construction in the proof of Theorem 4 |
| `proposition_3_groups.py` | Proposition 3: groups of at most four views |
| `theorem_6_constructions.py` | the constructions for Theorem 6(b) and 6(c), case 1 |
| `theorem_6c_front_top.py` | Theorem 6(c), case 2 (front view and top view); also Theorems 1(c) and 6(a) |
| `theorem_6c_case3.py` | Theorem 6(c), case 3 (both views on a line) |
| `lemma_6_relation.py` | Lemma 6: the approximate relation and its inequality |
| `proposition_4a.py` | the construction for Proposition 4(a) |
| `examples.py` | the example in Section 5.2 (lines through the principal point): the signs, and the inequality in its proof |
| `lemma_3_flat.py` | Lemma 3: triangles with their vertices on three rays in a plane |
| `exact_test.py` | the practical test after Proposition 1: do V calibrated views of three points come from a scene? Call `decide(T)` with V triples of angles in radians |
| `exact_test_check.py` | check of this test against the distance equations |
| `proposition_2_short_focal.py` | Proposition 2(a): the line test for short focal lengths against the exact test, and the table of real scenes |
| `random_views.py` | the table in the introduction: how often random views of three points are impossible, decided with `exact_test.py` |
| `make_figures.py` | Figures 2, 5 and 7 (copies are in `figures/`) |

`theorems_1_2_ties.py` reports 9 mismatches among 30,000 cases. These are rounding errors of the solver in double precision (the cases agree with the theorems at 40 digits). They are
close to a vertex.
