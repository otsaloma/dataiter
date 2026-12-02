---
name: explore-speedup
description: Explore ways to speed up a slow operation by having subagents
  prepare candidate approaches from different angles, then timing and
  combining them in one place. Takes a description of the slow operation
  to speed up. Use only when invoked explicitly as `/explore-speedup`.
---

Topic: $ARGUMENTS — if that's empty, what we're currently working on.

Work under `tmp/speedup/{name}`, naming it after the topic. Don't edit
the repo until the user has chosen an approach.

Keep changes small. A recommended step should make an existing code path
faster or add at most one, in tens of lines, not hundreds. Rank a simple
change with most of the gain above a complex one with all of it. Mention
bigger rewrites or branchy combinations only as such, never as the
recommendation. Put this in the brief too.

## 1. Setup

Write `brief.md` covering:

- The slow operation, with a reproducing call and its code locations.
- The current code timed step by step, line by line where it matters.
- A target: how fast Polars or Pandas are, or the cost of the
  unavoidable core work, e.g. one sequential pass over the data.
- Known properties of the data at that point, e.g. dense codes,
  contiguous groups, sorted order, value ranges, missing values.
- A candidate interface: the function signature candidates implement,
  so that they can be swapped in and compared to the current output.

Write `harness.py` with data shapes covering the real case and others
that differ in the dimensions that matter, e.g. few/many groups,
few/many distinct values, numbers/strings, missing values, small data.
Mark each shape as common or rare. Print progress and skip a candidate's
remaining repeats once a call exceeds 10x the current code's time.

## 2. Candidates

Spawn subagents in parallel, one per lens below, each given the brief.
Each writes candidates as functions in `{lens}.py`, one idea each,
checks them against the current output on small data only and reports
per candidate the idea, the conditions where it should win or lose, a
rough cost model (full-scale estimates labeled as such), lines of code
and new code paths. Subagents must not time anything at scale:
concurrent benchmarks distort each other and can run out of memory.

1. Waste: unused results, repeated passes, needless copies or conversions
2. Algorithms: hashing, sorting, direct addressing, counting, scanning
3. Data properties: what each known property of the data enables
4. Granularity: global, per chunk or per group, loops costed, not dismissed
5. Primitives: NumPy, Arrow and stdlib, and how Polars or DuckDB do it
6. Memory: random vs sequential access, table sizes vs cache, peak use
7. Caller: changing how the operation is used or structured around it
8. Parallelism: threads and chunking, GIL limits, `util.get_executor()`

## 3. Timing and Combining

Screen candidates at a medium scale, e.g. 1/10, and drop those far
slower than the current code. Time the rest serially with the harness on
all data shapes, checking results identical to the current code. Combine
parts where that pays off, preferring the fewest code paths, e.g. a fast
path with a fallback chosen by a cost model, thresholds measured and
rounded to the 1-2-5 series. Time the best combinations end to end, with
repeats; treat differences within about 10% as noise.

## 4. Report

Present a table of the main candidates by data shape, then a
recommendation as a sequence of independently committable steps, ordered
by gain per line of code, each with its end-to-end gain on the common
shapes, lines and new code paths. Say so if the gains are small, around
2x or less, or the best falls well short of the target. When
implementing a step, re-measure its gain against the previous commit.
