# AGENTS.md

## API Design

We favor elementary operations, composability and method chaining. Do
not overload individual methods with arguments to cover things that can
be done in chained steps. Example:
`data.pivot_wider(...).replace_na(...)` instead of
`data.pivot_wider(..., fill_value=...)`. Hint in docstrings to steps
commonly chained with the operation, e.g. `pivot_wider` → `replace_na`,
not to recipes for tasks such as finding duplicates.

The `DataFrame` and `ListOfDicts` classes have a mostly matching API.
When adding a method or an argument to one, also add it to the other if
it makes sense there as well. `ListOfDicts` is for small data: don't
mirror performance or large-data fixes to it.

## NumPy

Dataiter's simplicity, light-weight and composability means that users
are expected to be familiar with NumPy and use NumPy together with
Dataiter. We do not want to reimplement various functions that work fine
in NumPy (examples: `np.nonzero`, `np.where`). We do reimplement some
functions/methods but always for some gain: a simpler interface, missing
value handling, return a copy semantics, method instead of function,
performance optimization etc. Data types we use from NumPy directly.

Avoid using NumPy's cryptic dtype shorthands, example: instead of
`np.dtype("M8")` use `np.dtype("datetime64")`. As an exception,
something like `x.dtype.kind in "biufc"` is acceptable as writing that
out clearer would expand the code too much, into five lines of or'd
`np.issubdtype` checks.

Use only documented NumPy and PyArrow APIs. Never read or write internal
memory layouts, e.g. StringDType's 16-byte elements via `ctypes` or
`np.frombuffer`, not even in prototypes.

Refer to the string missing value as `Vector.na_value` (preferred if you
have a `Vector` instance) or `dtypes.string.na_object`, never a literal
`""`, and don't rely on its properties, e.g. that it sorts first.

## PyArrow

Besides reading and writing files, PyArrow can be used under the hood in
implementations of operations and in reusable helper functions, e.g. for
fast hashing or sorting. It must never show in any API, public or
undocumented, such as `util`: function arguments and return values are
always Dataiter or NumPy data structures, never PyArrow ones. The one
exception is the internal `arrow` module, which holds conversions from
PyArrow to NumPy. Reading and writing files belongs in the `DataFrame`
methods, not there.

## Validation, Testing

After making changes, run `uv run make check` and `uv run make test` (or
`uv run pytest ...` to test only a subset). uv ensures these use the
virtualenv present in `.venv`. Similarly, run any benchmark or test
scripts via `uv run python ...`. Generating documentation (`uv run make
doc`) is slow; skip that when making simple docstring changes that can
be expected to parse and generate fine.

## API Documentation

The API documentation currently requires new methods, properties and
attributes to be manually added to the index at the top of `doc/*.rst`
files. Run `uv run make doc-check` to check these are up to date.

Avoid exploring the numerous files under `doc/comparison`. We rarely
have need to update that and the existing static documentation page
therein does not need to be any state-of-the-art web app.

## Known Issues

Do not complain about these or spend too much time investigating, unless
I specifically ask you to think outside the box, consider bigger
changes, for example ideas for further speed-ups.

- `DataFrame` methods copy all columns, making long chains on large,
  wide data slow, e.g. 0.2 s per `modify` for 3.4M rows × 101 columns.
  By design: consistent, safe (sharing mutable NumPy arrays would leak
  in-place edits) and what enables chaining. Rejected: sharing unchanged
  columns read-only with copy-on-write (prevents in-place edits). This
  explains about 2x peak memory per call (input plus output), not more;
  measure each call's peak before blaming a higher one on this.

- Ungrouped `aggregate` and `count` return no rows for empty data,
  unlike dplyr's `summarise`. By design: functions are never called on
  empty data, as many raise (`max`, `x[0]`) or warn (`mean`). Grouped
  aggregation of empty data gives float64 columns, as types can't be
  known; `DataFrame.rbind` ignores types of empty data frames for this.

- Grouping is supported only by operations listed in the `group_by`
  docstrings, others ignore it. By design: evaluate grouped support for
  further operations on its own merit, not for completeness.

- Grouping is kept only for the operation immediately following
  `group_by`, all operations return ungrouped data. By design:
  `data.group_by(...).aggregate(...)` is explicit, carrying grouping
  further would be concealed state that leads to surprises.

- Operations that introduce missing values upcast integer columns to
  float64, e.g. `pivot_wider`, `rbind` and joins; `replace_na` keeps
  them float64, users can convert back with `Vector.as_integer`. A NumPy
  limitation: integers can't represent missing values.

- Operations that introduce missing values cast boolean columns to
  object with `None`, which e.g. `di.sum` and `di.mean` reject. Users
  can convert explicitly with `Vector.as_float` (NaN for missing). A
  NumPy limitation: booleans can't represent missing values.

- Nanosecond datetimes and timedeltas are rare and not expected to work
  fully: NumPy casts them to int for object, e.g. in `tolist`. Readers
  and aggregation convert to microseconds; elsewhere, do so before any
  operation that would break. Losing nanosecond precision is fine.

- `mean`, `median` and `quantile` of datetimes and timedeltas keep the
  input unit, rounded, e.g. the mean of 1 and 2 days (`timedelta64[D]`)
  is 2 days. By design, matching NumPy (which truncates); a finer unit
  would turn mean dates into datetimes. Users can cast before.

- CSV is lossy, not everything survives a `write_csv`-`read_csv`
  round-trip, e.g. missing values in a one-column data frame (empty
  lines are skipped) or timedeltas (written as text). Don't try to fix
  this, users can use NPZ or Parquet for lossless round-trips.

- Joins default to `multiple="first"`, unlike SQL, dplyr, Pandas and
  Polars, which keep all matches. By design: simpler, faster and less
  surprising as a default. Users can pass `multiple="all"`. Applies to
  `ListOfDicts` joins too.

- `regex` functions are 3–7x slower than Arrow's RE2 kernels on large
  data, e.g. 30 s vs. 9 s for six `regex.sub` calls on 11.5M mostly
  unique addresses. By design: they match Python's `re`, which RE2
  doesn't (Unicode `\w`, `\d`, `\s` and `\b`, lookarounds,
  backreferences, replacement syntax), and a fast path guarded by
  pattern and data checks isn't worth the complexity.
