#!/bin/sh
# runs all checks (about five minutes)
set -e
for f in quoted_numbers signed_count_with_ties exact_number_obtuse rieck_conjecture rieck_all_triangles many_views_tiles rays_in_a_plane exact_test_check signs_four_views four_points_constructions two_views_front_top two_views_on_lines approximate_relation lines_through_principal_point examples exact_checks; do
  echo "== $f"; python3 -W ignore "$f.py"
done
