# Comparing LibreLane final metrics

Run from the repository root with Python 3. Use two final metrics files for
the same design, clock constraints, PDK, extraction stage and corner set.
The tool cannot infer those run settings from flat metrics.

    python tools/neon_corner_diff.py baseline/metrics.json candidate/metrics.json --expect-corners 9

The table hides unchanged passing checks. Each corner requires nonnegative
setup and hold worst slack in ns and zero slew, cap and fanout violations.
Physical checks require zero route, Magic and KLayout DRC errors, XOR
differences, LVS errors, antenna nets, antenna pins and route antenna violations.
A positive slack can shrink and still pass. A falling violation count can still fail.

Use --json for all rows including unchanged checks. Delta is candidate minus
baseline. Summary counts refer to check rows. A pin may appear in multiple
corners. The tool does not count unique failing pins.

* Exit 0 means the candidate passed the listed checks with complete evidence.
* Exit 1 means a candidate check failed. With --fail-on-regression, any
  decrease in slack or increase in violations also returns 1.
* Exit 2 means invalid or missing evidence, including a corner present
  in only one file. Use --expect-corners to catch corners absent from both.

This comparison does not establish timing constraint coverage, equivalence,
or foundry signoff. Check the run provenance before promoting a candidate.

    python -m unittest model.test_neon_corner_diff

