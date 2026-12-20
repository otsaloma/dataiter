# TODO

- Drop the PyArrow workaround for strings in `Vector.is_in` once we can
  require a NumPy release with fast `np.isin` for `StringDType`,
  expected after 2.5.4: https://github.com/numpy/numpy/pull/32693

- Use `np.minmax` in `DataFrame._get_codes` to get both minimum and
  maximum in one pass, once we can require a NumPy release with it,
  expected after 2.5.4: https://github.com/numpy/numpy/pull/32231

- Use `descending=True` for `dir=-1` in `Vector.sort`, instead of
  reversing an ascending sort, and in `Vector.rank(method="ordinal")`,
  instead of sorting reversed codes, which for numbers is twice as fast,
  once we can require a NumPy release with descending sorts also for
  `StringDType` and object, expected after 2.5.4:
  https://github.com/numpy/numpy/pull/32286
  https://github.com/numpy/numpy/pull/31431

- Consider lazy imports (PEP 810, Python 3.15) for PyArrow, about 45 ms
  of the 100–125 ms `import dataiter`. `__lazy_modules__` works without
  requiring 3.15, older versions ignore it and import eagerly. Only
  `pyarrow.dataset` (8 ms) is I/O-only, the core (18 ms) and `compute`
  (18 ms) are needed by many common operations, so a script would likely
  load them soon anyway.
