#!/bin/sh
# runs all checks (about five minutes)
set -e
for f in quoted_numbers theorems_1_2_ties theorem_2_all_triangles rieck_conjecture rieck_all_triangles theorem_4_tiles lemma_3_flat exact_test_check proposition_3_groups theorem_6_constructions theorem_6c_front_top theorem_6c_case3 lemma_6_relation proposition_4a examples; do
  echo "== $f"; python3 -W ignore "$f.py"
done
