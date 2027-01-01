#!/bin/sh
# runs all checks (about two minutes)
set -e
for f in quoted_numbers theorems_1_2_ties theorem_2_all_triangles rieck_conjecture theorem_4_tiles exact_test_check proposition_2_groups theorem_6_constructions theorem_6c_front_top theorem_6c_case3 proposition_3a examples; do
  echo "== $f"; python3 -W ignore "$f.py"
done
