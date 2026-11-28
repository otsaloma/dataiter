---
name: speed-comparison
description: Compare end-to-end runtime of Dataiter against Pandas and
  Polars on realistic analyses of 10+ real-world datasets and update the
  speed comparison section in README.md. Use when asked to compare or
  benchmark Dataiter's speed against Pandas and Polars, e.g. for a new
  release.
---

Compare overall speed of Dataiter against Pandas and Polars by doing
realistic end-to-end analyses, as in the fuzz skill
(`.agents/skills/fuzz/SKILL.md`), but don't record or fix issues, only
compare runtimes. Follow the fuzz skill for how to write the Dataiter
code (based on `llms-full.txt`), download data and where to put files.
You may reuse datasets listed there.

If `tmp/bench` exists from a previous comparison, rerun those analyses
first with `tmp/bench/run-all.sh` for a comparable result and summarize
with `tmp/bench/summary.py final --steps`. Otherwise, or additionally:

1. Pick 10+ datasets of varying shape: small and large, narrow and wide,
   numeric and string-heavy, CSV, Parquet and many small files. Spend up
   to two hours. If Dataiter's relative speed varies a lot between
   datasets, add more to see what explains it.

2. Write each analysis as a chain of 8–10 timed steps, e.g. read, clean,
   join, aggregate, pivot, write, in all three libraries: idiomatic,
   default options and equivalent results. Print summary figures and
   check that the three agree. Use Polars' eager API, as lazy queries
   would defer all work to the final step and break the per-step timing.

3. Run each library in a separate process, interleaved, three rounds,
   one dataset at a time, and take each library's best total time.

Finally, update the "Speed Comparison" section at the bottom of
`README.md`: date, versions (Python, NumPy, PyArrow, Pandas, Polars),
the table of total times per dataset, their sum and geometric mean of
time relative to Dataiter, and notes on where the biggest differences
come from.
