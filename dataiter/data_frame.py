# -*- coding: utf-8 -*-

# Copyright (c) 2019 Osmo Salomaa
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import codecs
import contextlib
import copy
import dataiter
import functools
import glob
import itertools
import json
import numpy as np
import pickle
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import random
import re
import warnings
import wcwidth
import zipfile

from concurrent.futures import ThreadPoolExecutor
from dataiter import deco
from dataiter import util
from dataiter import Vector
from pathlib import Path
from pyarrow import csv

class DataFrameColumn(Vector):

    """
    A column in a data frame.

    DataFrameColumn is a subclass of :class:`.Vector`. See the vector
    documentation for relevant properties and methods.
    """

    def __new__(cls, object, dtype=None, nrow=None):
        column = Vector(object, dtype)
        if nrow is not None and nrow != column.length:
            if column.length != 1 or nrow < 0:
                raise ValueError(f"Can't broadcast length {column.length} to {nrow} rows")
            column = column.repeat(nrow)
        return column.view(cls)

    def __init__(self, object, dtype=None, nrow=None):
        """
        Return a new data frame column.

        `dtype` is the NumPy-compatible data type for the vector. Providing
        `dtype` will make creating the vector faster, otherwise the appropriate
        data type will be guessed by introspecting the elements of `object`,
        which is potentially slow, especially for large objects.

        If provided, `nrow` is the row count to produce, i.e. the length to
        which `object` will be broadcast.

        >>> di.DataFrameColumn([1, 2, 3], int)
        >>> di.DataFrameColumn([1], int, nrow=10)
        """
        super().__init__(object, dtype)

    @property
    def nrow(self):
        """
        Return the amount of rows.
        """
        return self.length

class DataFrame(dict):

    """
    A class for tabular data.

    DataFrame is a subclass of ``dict``, with columns being
    :class:`.DataFrameColumn`, which are :class:`.Vector`, which are NumPy
    ``ndarray``. This means that basic ``dict`` methods, such as ``items()``,
    ``keys()`` and ``values()`` can be used iterate over and manage the data as
    a whole and NumPy functions and array methods can be used for fast
    vectorized computations on the data.

    Columns can be accessed by attribute notation, e.g. ``data.x`` in addition
    to ``data["x"]``. In most cases, attribute access should be more convenient
    and is the way recommended by dataiter. You'll still need to use the
    bracket notation for any column names that are not valid identifiers, such
    as ones with spaces, or ones that conflict with methods or attributes of
    the data frame, such as "count", "items" or "pop". Note that assignment,
    e.g. ``data.count = ...``, still creates a column, but ``data.count`` gives
    the method.

    DataFrame does not support indexing directly as the bracket notation is
    used to refer to dict keys, i.e. columns by name. If you want to index the
    whole data frame object, use the method :meth:`slice`. Individual columns
    are indexed the same as NumPy arrays.
    """

    # List of names that are actual attributes, not columns
    ATTRIBUTES = ["colnames", "_group_colnames"]

    def __init__(self, *args, **kwargs):
        """
        Return a new data frame.

        `args` and `kwargs` are like for ``dict``.

        https://docs.python.org/3/library/stdtypes.html#dict
        """
        super().__init__(*args, **kwargs)
        nrow = max(map(util.length, self.values()), default=0)
        for key, value in self.items():
            if (isinstance(value, DataFrameColumn) and
                value.nrow == nrow): continue
            try:
                column = DataFrameColumn(value, nrow=nrow)
            except ValueError as error:
                raise ValueError(f"Column {key!r}: {error}") from None
            super().__setitem__(key, column)
        # Check that we have a uniform table.
        self._check_dimensions()
        self._group_colnames = ()

    def __copy__(self):
        return self.__class__(self)

    @deco.new_from_parallel_generator
    def __deepcopy__(self, memo=None):
        for colname, column in self.items():
            yield colname, util.submit(np.ndarray.copy, column)

    def __delattr__(self, name):
        if name in self:
            return self.__delitem__(name)
        return super().__delattr__(name)

    def __dir__(self):
        # Used for tab completion of column names at a Python shell.
        names = super().__dir__()
        return names + [x for x in self if
                        isinstance(x, str) and
                        x.isidentifier() and
                        x not in names]

    def __eq__(self, other):
        return (isinstance(other, DataFrame) and
                self.nrow == other.nrow and
                self.ncol == other.ncol and
                set(self.colnames) == set(other.colnames) and
                all(self[x].equal(other[x]) for x in self))

    def __getattr__(self, name):
        if name in self:
            return self.__getitem__(name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self.ATTRIBUTES:
            return super().__setattr__(name, value)
        return self.__setitem__(name, value)

    def __setitem__(self, key, value):
        try:
            value = self._reconcile_column(value)
        except ValueError as error:
            raise ValueError(f"Column {key!r}: {error}") from None
        return super().__setitem__(key, value)

    def __repr__(self):
        return self.to_string()

    def __str__(self):
        return self.to_string()

    def aggregate(self, **colname_function_pairs):
        """
        Return group-wise calculated summaries.

        Usually aggregation is preceded by grouping, which can be conveniently
        written via method chaining as ``data.group_by(...).aggregate(...)``.

        In `colname_function_pairs`, `function` receives as an argument a data
        frame object, a group-wise subset of all rows. It should return a
        scalar value. Common aggregation functions have shorthand helpers
        available under :mod:`dataiter`, see the guide on :doc:`aggregation
        </aggregation>` for details.

        >>> data = di.read_csv("data/listings.csv")
        >>> # The below aggregations are identical. Usually you'll get by
        >>> # with the shorthand helpers, but for complicated calculations,
        >>> # you might need custom lambda functions.
        >>> data.group_by("hood").aggregate(n=di.count(), price=di.mean("price"))
        >>> data.group_by("hood").aggregate(n=lambda x: x.nrow, price=lambda x: x.price.mean())
        """
        group_colnames = self._group_colnames
        order, starts = self._get_groups(*group_colnames)
        rows = order[starts]
        keys = {x: util.submit(np.take, self[x], rows) for x in group_colnames}
        stat = self.__class__({x: util.result(y) for x, y in keys.items()}, _index_=rows)
        # Reorder columns upon first use to make groups contiguous,
        # so that slices make cheap NumPy views instead of copies.
        # Data sorted by group needs no reordering.
        ordered = self._view_rows(slice(None) if (order[1:] > order[:-1]).all() else order)
        if not all(getattr(x, "group_aware", False) for x in colname_function_pairs.values()):
            ends = np.append(starts[1:], self.nrow)
            slices = [slice(a, b) for a, b in zip(starts.tolist(), ends.tolist())]
        for colname, function in colname_function_pairs.items():
            if getattr(function, "group_aware", False):
                column = function(ordered, starts)
                assert len(column) == stat.nrow
                stat[colname] = DataFrameColumn.fast(column)
            else:
                # When using an arbitrary function, we cannot know what special
                # values to expect and thus we end up needing to use the slow
                # Vector.__init__. Create views lazily, as holding hundreds of
                # thousands of views alive at once makes garbage collection slow.
                stat[colname] = [function(ordered._view_rows(x)) for x in slices]
        del stat._index_
        return stat

    @deco.new_from_parallel_generator
    def anti_join(self, other, *by):
        """
        Return rows with no matches in `other`.

        `by` are column names, by which to look for matching rows, or tuples of
        column names if the correspoding column name differs between `self` and
        `other`.

        Rows with missing values in `by` never match. Note that for strings,
        missing values are empty strings. If you need those to match, use e.g.
        :meth:`replace_na` before joining.

        >>> # All listings that don't have reviews
        >>> listings = di.read_csv("data/listings.csv")
        >>> reviews = di.read_csv("data/listings-reviews.csv")
        >>> listings.anti_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        rows = np.flatnonzero(~self._get_join_found(other, by1, by2))
        for colname, column in self.items():
            yield colname, util.submit(np.take, column, rows)

    @deco.new_from_parallel_generator
    def cbind(self, *others):
        """
        Return data frame with columns from `others` added.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.cbind(di.DataFrame(x=1))
        """
        found_colnames = set()
        for data in [self, *others]:
            for colname, column in data.items():
                if colname in found_colnames: continue
                found_colnames.add(colname)
                new = self._reconcile_column(column)
                yield colname, util.submit(np.ndarray.copy, column) if new is column else new

    def _check_dimensions(self):
        if not self: return
        nrows = [x.nrow for x in self.columns]
        if len(set(nrows)) == 1: return
        raise ValueError(f"Bad dimensions: {nrows!r}")

    def _check_join_types(self, other, by1, by2):
        kind = lambda x: "number" if x.dtype.kind in "biufc" else x.dtype.kind
        for colname1, colname2 in zip(by1, by2):
            a, b = self[colname1], other[colname2]
            if a.is_object() or b.is_object(): continue
            # Data types of empty data are often guesses, e.g. float64 from
            # grouped aggregation, and can't cause any wrong matches.
            if a.length == 0 or b.length == 0: continue
            if kind(a) != kind(b):
                raise TypeError(f"Can't join {colname1!r} with {colname2!r} due to incompatible "
                                f"types: {a.dtype_label} vs. {b.dtype_label}")

    def clear(self):
        """"""
        return self._new()

    @property
    def colnames(self):
        """
        Get or set column names as a list.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.head()
        >>> data.colnames
        >>> data.colnames = ["a", "b", "c", "d", "e", "f"]
        >>> data.head()
        """
        return list(self)

    @colnames.setter
    def colnames(self, colnames):
        for fm, to in zip(list(self.keys()), colnames):
            self[to] = self.pop(fm)

    @property
    def columns(self):
        """
        Return columns as a list.
        """
        return list(self.values())

    def compare(self, other, *by, ignore_columns=[]):
        """
        Find differences against another data frame.

        `by` are identifier columns which are used to uniquely identify rows
        and match them between `self` and `other`. `compare` will not work if
        your data lacks suitable identifiers. `ignore_columns` is an optional
        list of columns, differences in which to ignore.

        `compare` returns three data frames: added rows, removed rows and
        changed values. The first two are basically subsets of the rows of
        `self` and `other`, respectively. Changed values are returned as a data
        frame with one row per differing value (not per differing row), ordered
        by row and then by column. If no differences are found, the data frames
        have no rows.

        Floats computed in different ways might not match exactly. Consider
        rounding them first, e.g. ``data.map_columns(di.of_type(float), lambda
        x: x.round(6))``.

        >>> old = di.read_csv("data/vehicles.csv")
        >>> new = old.modify(hwy=lambda x: np.minimum(100, x.hwy))
        >>> added, removed, changed = new.compare(old, "id")
        >>> changed
        """
        # Joins never match missing values, but here missing identifiers
        # should match, so join by codes that treat them as equal.
        keys = self.select(*by).rbind(other.select(*by))
        codes = self._get_codes(self._get_unordered_codes(keys.values()), ordered=False)
        # Dense to keep bincount small for sparse codes, e.g. integer identifiers.
        codes = util.dense_codes(codes)[0]
        if np.bincount(codes[:self.nrow], minlength=1).max() > 1:
            raise ValueError(f"self not unique by {by}")
        if np.bincount(codes[self.nrow:], minlength=1).max() > 1:
            raise ValueError(f"other not unique by {by}")
        # Work on row indices only, taking values of the needed rows at the end.
        x = self.__class__(_i_=np.arange(self.nrow), _k_=codes[:self.nrow])
        y = self.__class__(_j_=np.arange(other.nrow), _k_=codes[self.nrow:])
        added = self.slice(x.anti_join(y, "_k_")._i_)
        removed = other.slice(y.anti_join(x, "_k_")._j_)
        z = x.inner_join(y, "_k_")
        colnames = util.unique_keys(self.colnames + other.colnames)
        colnames = [x for x in colnames if x not in ignore_columns]

        def find(xs, ys):
            if xs is not None and ys is not None:
                xs, ys = util.take(xs, z._i_), util.take(ys, z._j_)
                return np.flatnonzero((xs != ys) & ~(xs.is_na() & ys.is_na()))
            present = util.take(xs, z._i_) if xs is not None else util.take(ys, z._j_)
            return np.flatnonzero(~present.is_na())

        futures = {x: util.submit(find, self.get(x), other.get(x)) for x in colnames}
        rows, columns, xvalues, yvalues = [], [], [], []
        for colname in colnames:
            found = util.result(futures[colname])
            if len(found) == 0: continue
            rows.append(found)
            columns.append(np.full(len(found), colname, dataiter.dtypes.string))
            # XXX: How to make a distinction between a missing column and a missing value?
            xvalues.append(self[colname][z._i_[found]] if colname in self else np.full(len(found), None, object))
            yvalues.append(other[colname][z._j_[found]] if colname in other else np.full(len(found), None, object))
        if rows:
            # List changes ordered by row, then by column.
            order = np.argsort(np.concatenate(rows), kind="stable")
            def combine(pieces):
                if len(set(piece.dtype for piece in pieces)) == 1 and pieces[0].dtype != object:
                    return np.concatenate(pieces)[order]
                # Let mixed data types be guessed as with Python values.
                values = [value for piece in pieces for value in piece]
                return [values[k] for k in order]
            i = z._i_[np.concatenate(rows)[order]]
            changed = self.__class__(**{k: self[k][i] for k in by},
                                     _column_=np.concatenate(columns)[order],
                                     _xvalue_=combine(xvalues),
                                     _yvalue_=combine(yvalues))
        else:
            changed = self.__class__(**{k: self[k][:0] for k in by},
                                     _column_=Vector.fast([], str),
                                     _xvalue_=Vector.fast([], object),
                                     _yvalue_=Vector.fast([], object))
        for name in ["column", "xvalue", "yvalue"]:
            if name in changed:
                new = name
                while new in changed: new += "_"
                changed = changed.rename(**{new: name})
            changed = changed.rename(**{name: f"_{name}_"})
        return added, removed, changed

    def copy(self):
        """
        Return a shallow copy.
        """
        return self.__copy__()

    def count(self, *colnames):
        """
        Return row counts grouped by `colnames`.

        The count column is always named "n". If `colnames` include "n", that
        column is renamed by appending underscores, e.g. ``"n_"``.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.count("hood")
        """
        stat = self.group_by(*colnames).aggregate(_n_=dataiter.count())
        if (name := "n") in stat:
            while name in stat: name += "_"
            stat = stat.rename(**{name: "n"})
        stat.n = stat.pop("_n_")
        return stat

    def deepcopy(self):
        """
        Return a deep copy.
        """
        return self.__deepcopy__()

    def drop_na(self, *colnames):
        """
        Return data frame without rows that have missing values in `colnames`.

        If `colnames` not given, use all columns.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.drop_na("sqft")
        """
        drop = Vector.fast([False], bool).repeat(self.nrow)
        for na in [util.submit(Vector.is_na, self[x]) for x in colnames or self.colnames]:
            drop = drop | util.result(na)
        return self.filter_out(drop)

    @classmethod
    def expand_grid(cls, **colname_value_pairs):
        """
        Return a new data frame with all combinations of values.

        Rows are ordered so that the first column varies the slowest. A common
        use is completing data to include missing combinations by following up
        with a :meth:`left_join`. To include also values missing from the data,
        e.g. dates, pass a full sequence, e.g. from :func:`.dt.sequence`.

        >>> data = di.read_csv("data/listings.csv")
        >>> stat = data.group_by("hood", "guests").aggregate(n=di.count())
        >>> grid = di.DataFrame.expand_grid(hood=stat.hood.unique(), guests=stat.guests.unique())
        >>> grid.left_join(stat, "hood", "guests")
        """
        values = [DataFrameColumn(x) for x in colname_value_pairs.values()]
        indices = np.meshgrid(*[np.arange(len(x)) for x in values], indexing="ij")
        return cls(**{colname: value[index.ravel()]
                      for colname, value, index
                      in zip(colname_value_pairs, values, indices)})

    @staticmethod
    def _expand_paths(path):
        # Return files matching path if it's a glob pattern, not an existing file.
        if Path(path).exists() or not util.is_glob(str(path)):
            return [str(path)]
        paths = sorted(glob.glob(str(path), recursive=True))
        if not paths:
            raise FileNotFoundError(f"No files match {str(path)!r}")
        return paths

    @deco.new_from_parallel_generator
    def explode(self, colname, *, sep=None, dtype=None):
        """
        Return data frame with elements of `colname` split to rows.

        `colname` should refer to a column of sequences, such as lists, or a
        column of strings to split by `sep`. Other columns are repeated for
        each element. Missing values and empty sequences give one row with a
        missing value. To split multiple columns, chain calls, which gives all
        combinations.

        `dtype` is the data type of the elements of a sequence column.
        Providing `dtype` will make exploding faster, otherwise the appropriate
        data type will be guessed by introspecting the elements. Split strings
        are always strings, follow up with :meth:`modify` to strip whitespace
        or convert them as needed.

        For JSON strings, first parse them into lists with :meth:`modify` and
        ``json.loads``.

        >>> # Explode comma-delimited strings
        >>> data = di.DataFrame(id=[1, 2], type=["a,b", "c"])
        >>> data.explode("type", sep=",")
        >>> # Explode JSON lists
        >>> data = di.DataFrame(id=[1, 2], type=["[5, 6]", "[7]"])
        >>> data.type = data.type.map(json.loads)
        >>> data.explode("type", dtype=int)
        """
        column = self[colname]
        if column.is_string():
            if sep is None:
                raise ValueError(f"Column {colname!r} is strings, give sep to split")
            counts, values = self._explode_strings(column, sep)
        else:
            counts, values = self._explode_sequences(column, dtype)
        rows = np.repeat(np.arange(self.nrow), counts)
        for name, column in self.items():
            yield name, values if name == colname else util.submit(np.take, column, rows)

    @staticmethod
    @deco.release_arrow_memory
    def _explode_strings(column, sep):
        pieces = pc.split_pattern(pa.array(np.asarray(column), pa.large_string()), sep)
        counts = pc.list_value_length(pieces).to_numpy()
        return counts, util.strings_from_arrow(pa.chunked_array([pieces.flatten()])).view(Vector)

    @staticmethod
    def _explode_sequences(column, dtype):
        counts = np.fromiter((0 if x is None else len(x) for x in column), np.int64, len(column))
        if (empty := np.flatnonzero(counts == 0)).size:
            column = column.copy()
            for i in empty:
                column[i] = [None]
            counts[empty] = 1
        values = np.fromiter(itertools.chain.from_iterable(column), object, counts.sum())
        na = np.equal(values, None)
        valid = values[~na]
        if dtype is None and len(set(map(type, valid))) == 1:
            dtype = Vector([valid[0]]).dtype
        valid = Vector.fast(valid, dtype) if dtype is not None else Vector(valid.tolist())
        if not na.any():
            return counts, valid
        values = np.full(len(values), valid.na_value, valid.na_dtype)
        values[~na] = valid
        return counts, Vector.fast(values)

    @deco.new_from_parallel_generator
    def filter(self, rows=None, **colname_value_pairs):
        """
        Return rows that match condition.

        Filtering can be done by `rows`, `colname_value_pairs` or both, in
        which case rows must match all conditions. `rows` can be either a
        boolean vector or a function that receives the data frame as argument
        and returns a boolean vector. The latter is especially useful in a
        method chaining context where you don't have direct access to the data
        frame in question. `colname_value_pairs` provides a shorthand to check
        against a fixed value, or if `value` is a sequence, such as a list,
        against any of its elements. See the example below of equivalent
        filtering all three ways.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.filter((data.hood == "Manhattan") & (data.guests == 2))
        >>> data.filter(lambda x: (x.hood == "Manhattan") & (x.guests == 2))
        >>> data.filter(hood="Manhattan", guests=2)

        If the data frame is grouped, a `rows` function is applied to
        group-wise subsets of the data frame.

        >>> # Listings priced over the mean of their neighbourhood
        >>> data.group_by("hood").filter(lambda x: x.price > x.price.mean())
        """
        rows = self._parse_rows_from_filter(rows, colname_value_pairs)
        for colname, column in self.items():
            yield colname, util.submit(np.take, column, rows)

    @deco.new_from_parallel_generator
    def filter_out(self, rows=None, **colname_value_pairs):
        """
        Return rows that don't match condition.

        `filter_out` is the inverse of :meth:`filter`, see it for details on
        the arguments, which are the same.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.filter_out(hood="Manhattan")
        """
        rows = self._parse_rows_from_filter(rows, colname_value_pairs)
        for colname, column in self.items():
            yield colname, util.submit(np.delete, column, rows)

    @classmethod
    def from_arrow(cls, data, *, dtypes={}, timezone="keep"):
        """
        Return a new data frame from ``pyarrow.Table`` `data`.

        `dtypes` is an optional dict mapping column names to NumPy datatypes.
        `timezone` determines how to handle timestamps with a timezone, which
        NumPy datetimes can't hold: ``"keep"`` to keep them in the timezone
        they're stored in, ``"utc"`` to convert them to UTC.
        """
        columns = dict(zip(data.column_names, data.columns))
        return cls._from_arrow_columns(columns, dtypes=dtypes, timezone=timezone)

    @classmethod
    @deco.release_arrow_memory
    @deco.new_from_parallel_generator
    def _from_arrow_columns(cls, columns, *, dtypes={}, timezone="keep"):
        # Return a new data frame from a dict of pyarrow.ChunkedArray columns,
        # popping them as converted to free Arrow memory early, if the caller
        # doesn't hold the table, as read_parquet doesn't. Holding all of both
        # Arrow and NumPy data would need memory for over twice the data size.
        if timezone not in ["keep", "utc"]:
            raise ValueError(f"Bad {timezone=}")
        for name in dtypes:
            if name not in columns:
                raise KeyError(name)
        if sum(x.nbytes for x in columns.values()) > 100_000_000:
            # Release scratch buffers left in Arrow's pool by e.g. CSV or
            # Parquet readers before NumPy allocates the output columns.
            pa.default_memory_pool().release_unused()

        def numbers_from_arrow(column):
            # to_numpy would concatenate chunks into memory allocated by Arrow,
            # which Arrow's pool keeps for reuse after the data frame is freed.
            # Concatenate zero-copy views of chunks with NumPy instead. Avoid
            # non-zero-copy conversions of chunks, which release and wait for
            # the GIL each, slow while strings are converted in parallel.
            dtype = column.slice(0, 0).to_numpy().dtype
            if dtype.kind in "iu" and column.null_count > 0:
                dtype = np.dtype(float)
            if pa.types.is_boolean(column.type):
                column = column.cast(pa.uint8())
            if dtype.kind in "mM":
                column = column.cast(pa.int64() if column.type.bit_width == 64 else pa.int32())
            if column.null_count > 0:
                # Missing values are set by the caller.
                column = column.fill_null(0)
            chunks = [chunk.to_numpy() for chunk in column.chunks]
            return np.concatenate(chunks, out=np.empty(len(column), dtype), casting="unsafe") if chunks else np.empty(0, dtype)

        def column_from_arrow(column, req_dtype):
            if (timezone == "keep" and
                pa.types.is_timestamp(column.type) and
                # Values are stored in UTC, skip the slow no-op conversion.
                column.type.tz not in [None, "UTC", "Etc/UTC", "+00:00"]):
                column = pc.local_timestamp(column)
            if pa.types.is_time(column.type):
                # NumPy has no time of day type, use strings instead
                # of an object column of datetime.time.
                digits = {"s": 0, "ms": 3, "us": 6, "ns": 9}[column.type.unit]
                column = column.cast(pa.string())
                # Drop fractional seconds if all are zero. Keep seconds
                # always, so that the format doesn't depend on the data.
                suffix = "." + "0" * digits
                if digits > 0 and pc.all(pc.ends_with(column, suffix)).as_py():
                    column = pc.utf8_slice_codeunits(column, 0, -len(suffix))
            if (req_dtype is None and
                (pa.types.is_null(column.type) or
                 pa.types.is_decimal(column.type))):
                # Arrow types columns with no values as null and NumPy has no
                # decimal type, use float instead of an object column of None
                # or slow decimal.Decimal, as for numbers.
                column = column.cast(pa.float64())
            if ((pa.types.is_binary(column.type) or
                 pa.types.is_large_binary(column.type)) and
                req_dtype is not None and np.dtype(req_dtype).kind in "iuf"):
                # Parse numbers stored as binary, as written by e.g. ClickHouse,
                # as strings to treat blanks as missing.
                column = column.cast(pa.large_string())
            value_type = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
            is_string = (pa.types.is_string(value_type) or
                         pa.types.is_large_string(value_type))
            if (req_dtype is None and
                (pa.types.is_list(column.type) or
                 pa.types.is_large_list(column.type) or
                 pa.types.is_fixed_size_list(column.type))):
                # to_numpy would give NumPy arrays as elements,
                # use lists instead, as DataFrame(...) does.
                column = column.to_pylist()
                return DataFrameColumn.fast(np.fromiter(column, object, len(column)), object)
            if req_dtype is None and column.type == pa.month_day_nano_interval():
                # NumPy has no interval type and Arrow can't cast intervals to
                # anything, use timedelta instead of an object column of Pandas
                # DateOffset, counting a month as 30 days, as DuckDB does.
                values = (np.iinfo(np.int64).min if x is None else
                          (x.months * 30 + x.days) * 86_400_000_000 + x.nanoseconds // 1000
                          for x in column.to_pylist())
                column = np.fromiter(values, np.int64, len(column)).view("timedelta64[us]")
                return DataFrameColumn.fast(column, column.dtype)
            if is_string and (req_dtype is None or Vector.fast([], req_dtype).is_string()):
                # Pass in a list popped by the worker so the future doesn't
                # hold the Arrow column alive while NumPy allocates strings.
                box = [column]
                return util.submit(lambda: util.strings_from_arrow(box.pop()).view(DataFrameColumn), parallel=len(column) >= 50_000)
            if (is_string and
                req_dtype is not None and
                np.dtype(req_dtype).kind == "M" and
                (unit := np.datetime_data(np.dtype(req_dtype))[0]) != "generic"):
                arrow_type = pa.date32() if unit == "D" else pa.timestamp(unit) if unit in ["s", "ms", "us", "ns"] else None
                with contextlib.suppress(pa.ArrowInvalid):
                    if arrow_type is not None:
                        empty = pc.equal(column, "")
                        casted = pc.if_else(empty, pa.scalar(None, column.type), column) if pc.any(empty).as_py() else column
                        casted = casted.cast(arrow_type)
                        if (unit == "ns" or
                            not pc.any(pc.less(casted, pa.scalar("0001-01-01").cast(arrow_type))).as_py()):
                            column, is_string = casted, False
                if is_string:
                    strings = util.strings_from_arrow(column).view(DataFrameColumn)
                    return strings._as_datetime64(np.dtype(req_dtype), "date" if unit == "D" else "datetime", "strict")
            if is_string and np.dtype(req_dtype).kind in "iuf":
                with contextlib.suppress(pa.ArrowInvalid):
                    empty = pc.equal(column, "")
                    casted = pc.if_else(empty, pa.scalar(None, column.type), column) if pc.any(empty).as_py() else column
                    column, is_string = casted.cast(pa.from_numpy_dtype(np.dtype(req_dtype))), False
            if is_string and np.dtype(req_dtype).kind in "iuf":
                # Parse numbers with NumPy, which names bad values in errors,
                # treating blanks as missing, as Vector.as_float does.
                # Arrow's parsing is stricter, e.g. rejecting " 1" and "+1".
                strings = util.strings_from_arrow(column)
                na = strings == dataiter.dtypes.string.na_object
                column = DataFrameColumn.fast(np.where(na, "0", strings), req_dtype)
            else:
                na = column.is_null(nan_is_null=True).to_numpy()
                if (req_dtype is None and
                    (pa.types.is_binary(column.type) or
                     pa.types.is_large_binary(column.type))):
                    # Vector.fast assumes object if any element is missing i.e. None.
                    column = column.fill_null(b"")
                if column.slice(0, 0).to_numpy().dtype.kind in "biufmM":
                    column = numbers_from_arrow(column)
                else:
                    column = column.to_numpy()
                if ((req_dtype is None or np.dtype(req_dtype) in
                     [np.dtype("datetime64"), np.dtype("timedelta64")]) and
                    column.dtype.kind in "mM" and
                    np.datetime_data(column.dtype)[0] == "ns"):
                    # Python's datetime and timedelta don't support nanoseconds,
                    # breaking conversions to object, e.g. in dt and tolist.
                    # Keep nanoseconds only if explicitly requested.
                    column = column.astype(column.dtype.name.replace("ns", "us"))
                if (np.issubdtype(column.dtype, np.object_) and
                    (req_dtype is None or np.dtype(req_dtype) != np.dtype(object))):
                    # Likely to be strings, but not necessarily.
                    # Force type-guessing in Vector.fast.
                    column = column.tolist()
                if (isinstance(column, np.ndarray) and
                    column.dtype.kind in "biufmM" and
                    column.flags.writeable and
                    (req_dtype is None or np.dtype(req_dtype) == column.dtype)):
                    # Already a new array, filled above, don't copy again.
                    column = column.view(DataFrameColumn)
                else:
                    with np.errstate(invalid="ignore"):
                        # Casting NaN to int warns, but missing values are set below.
                        column = DataFrameColumn.fast(column, req_dtype)
            if na.any():
                if column.dtype != column.na_dtype:
                    # Upcast integer to float if needed.
                    column = column.astype(column.na_dtype)
                column[na] = column.na_value
            return column

        freed = 0
        for name in list(columns):
            column = columns.pop(name)
            freed += column.nbytes
            try:
                column = column_from_arrow(column, dtypes.get(name))
            except Exception as error:
                error.add_note(f"Column: {name}")
                raise
            if freed > 100_000_000:
                pa.default_memory_pool().release_unused()
                freed = 0
            yield name, column

    @classmethod
    def from_json(cls, string, *, select=[], dtypes={}, **kwargs):
        """
        Return a new data frame from JSON `string`.

        `select` is an optional column or glob pattern, or a list of such, to
        limit to, as in :meth:`.DataFrame.select`. `dtypes` is an optional dict
        mapping column names to NumPy datatypes. `kwargs` are passed to
        ``json.load``.
        """
        data = string
        if isinstance(data, str):
            with util.gc_paused():
                data = json.loads(data, **kwargs)
        if not isinstance(data, list):
            raise TypeError("Not a list")
        keys = util.unique_keys(itertools.chain(*data))
        if select:
            keys = util.glob_all(select, keys)
        data = {k: [x.get(k, None) for x in data] for k in keys}
        for name, dtype in dtypes.items():
            data[name] = DataFrameColumn(data[name], dtype)
        return cls(**data)

    @classmethod
    @deco.release_arrow_memory
    def from_pandas(cls, data, *, dtypes={}):
        """
        Return a new data frame from ``pandas.DataFrame`` `data`.

        `dtypes` is an optional dict mapping column names to NumPy datatypes.
        """
        for name in dtypes:
            if name not in data.columns:
                raise KeyError(name)
        # Convert via Arrow, naming columns by position,
        # as Arrow requires string names, unlike pandas.
        arrays, others = {}, {}
        for i, name in enumerate(data.columns):
            try:
                arrays[str(i)] = pa.array(data[name], from_pandas=True)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
                # Arrow can't hold e.g. mixed types, let Vector guess.
                values = [None if na else x for x, na in zip(data[name].tolist(), data[name].isna())]
                others[str(i)] = DataFrameColumn(values, dtypes.get(name))
        table = pa.table(list(arrays.values()), names=list(arrays))
        positions = {str(i): name for i, name in enumerate(data.columns)}
        columns = cls.from_arrow(table, dtypes={k: dtypes[v] for k, v in positions.items() if k in arrays and v in dtypes})
        return cls((v, columns[k] if k in columns else others[k]) for k, v in positions.items())

    def full_join(self, other, *by, multiple="first"):
        """
        Return data frame with matching rows merged from `self` and `other`.

        `full_join` keeps all rows from both data frames, merging matching
        ones. If there are multiple matches, `multiple` determines which to
        use: ``"first"``, ``"last"`` or ``"all"``. Rows of `other` not used are
        added after rows of `self`. For rows, for which matches are not found
        or not used, missing values are added.

        `by` are column names, by which to look for matching rows, or tuples of
        column names if the correspoding column name differs between `self` and
        `other`.

        Rows with missing values in `by` never match. Note that for strings,
        missing values are empty strings. If you need those to match, use e.g.
        :meth:`replace_na` before joining.

        Columns other than `by` found in both `self` and `other` keep their
        values from `self` for rows found in `self`. Rename such columns before
        joining if you need both.

        >>> listings = di.read_csv("data/listings.csv")
        >>> reviews = di.read_csv("data/listings-reviews.csv")
        >>> listings.full_join(reviews, "id")
        """
        b = other.modify(_bid_=np.arange(other.nrow))
        ab = self.left_join(b, *by, multiple=multiple)
        b = other.slice_off(ab._bid_.drop_na().astype(int))
        ab = ab.unselect("_bid_")
        if b.nrow == 0:
            return ab
        # For identifiers in by whose name differs in self and b,
        # rename and keep the variant found in self.
        by1, by2 = self._split_join_by(*by)
        renames = {k1: k2 for k1, k2 in zip(by1, by2) if k1 != k2}
        conflicts = [x for x in renames if x in b and x not in renames.values()]
        return ab.rbind(b.unselect(*conflicts).rename(**renames))

    @staticmethod
    def _as_integer(x):
        # Return float x as int64 if all values are integers, e.g. IDs upcast
        # by missing values, which can then be encoded by their range instead
        # of slow sorting or hashing. Missing values become the maximum + 1,
        # i.e. one value, last in sort order. Otherwise return None.
        na = np.isnan(x)
        valid = x[~na] if na.any() else x
        if not np.all((np.abs(valid) < 2**62) & (valid == np.trunc(valid))): return None
        y = np.where(na, 0, x).astype(np.int64)
        if na.any():
            y[na] = y[~na].max(initial=-1) + 1
        return y

    @staticmethod
    def _encode(x, dense=False, ordered=True):
        # Return integer codes for a numeric or datetime x and an upper bound
        # for them, offsetting integers by their minimum and falling back to
        # dense codes for floats or if the range would overflow. If ordered,
        # codes follow the sort order of x.
        if x.dtype.kind == "f" and (y := DataFrame._as_integer(x)) is not None:
            x = y
        if not dense and x.dtype.kind in "biumM" and x.dtype != np.uint64 and len(x) > 0:
            x = x.astype(np.int64)
            lo, hi = int(x.min()), int(x.max())
            if hi - lo < 2**62:
                return x - lo, hi - lo + 1
        if x.dtype.kind in "iufmM":
            # Hashing or parallel sorting is faster than np.unique.
            codes = util.sorted_codes(x) if ordered else util.dense_codes(x)[0]
        else:
            codes = np.unique(x, return_inverse=True)[1]
        return codes, int(codes.max(initial=0)) + 1

    @staticmethod
    def _get_codes(columns, ordered=True):
        # Return one combined code per row for a list of numeric or datetime
        # columns. If ordered, codes follow the sort order of rows, as needed
        # for grouping.
        codes, size = 0, 1
        for column in columns:
            column, n = DataFrame._encode(column, ordered=ordered)
            # On overflow, make the larger one dense first, often enough alone.
            if size * n >= 2**62 and n > size:
                column, n = DataFrame._encode(column, dense=True, ordered=ordered)
            if size * n >= 2**62:
                codes, size = DataFrame._encode(codes, dense=True, ordered=ordered)
                if not ordered and size == len(codes):
                    # All rows are distinct, further columns can't merge any.
                    return codes
            if size * n >= 2**62:
                column, n = DataFrame._encode(column, dense=True, ordered=ordered)
            codes, size = codes * n + column, size * n
        return codes

    def _get_group_positions(self):
        # Return row indices in group order, the position
        # of each row within its group and its group size.
        order, starts = self._get_groups(*self._group_colnames)
        sizes = np.diff(starts, append=self.nrow)
        positions = np.arange(self.nrow) - np.repeat(starts, sizes)
        return order, positions, np.repeat(sizes, sizes)

    def _get_groups(self, *colnames):
        # Return row indices in group order, as sort would give, and starts of
        # groups in that order. Instead of sorting all columns, combine codes
        # that preserve order and put missing values last into one key.
        if not colnames:
            return np.arange(self.nrow), np.arange(min(1, self.nrow))

        def encode(column):
            na = column.is_na()
            if column.is_string() or column.is_bytes():
                column = util.sorted_codes(column)
            elif column.is_object():
                column = column.rank(method="min")
            elif column.is_datetime() or column.is_timedelta():
                column = column.view(np.int64)
            elif column.is_float():
                if (integer := self._as_integer(column)) is not None:
                    column = integer
                else:
                    # Hashing or parallel sorting is faster than np.unique.
                    column = util.sorted_codes(column)
            column = np.asarray(column)
            if na.any():
                column = column.astype(np.int64)
                column[na] = column[~na].max(initial=0) + 1
            return column

        # Columns can be encoded in parallel, even strings, for which NumPy
        # serializes access to each array, but not separate arrays.
        columns = [util.submit(encode, self[x]) for x in colnames]
        key = self._get_codes([util.result(x) for x in columns])
        if key.max(initial=0) < 2**16:
            # Stable sort of 16-bit integers is a radix sort, much faster,
            # and counting group sizes is faster than comparing sorted keys.
            key = key.astype(np.uint16)
            sizes = np.bincount(key)
            sizes = sizes[sizes > 0]
            return util.argsort(key), np.cumsum(sizes) - sizes
        order = util.argsort(key)
        key = key[order]
        change = np.ones(self.nrow, bool)
        change[1:] = key[1:] != key[:-1]
        return order, np.flatnonzero(change)

    def _get_join_codes(self, other, by1, by2):
        # Return dense int64 codes for rows of self and other, equal for equal
        # keys and -1 for rows that can't match, i.e. missing values in by.
        # String columns are encoded as codes and other non-numeric columns
        # together via a dict of tuples, the results of which are combined
        # arithmetically with numeric and datetime columns. Sparse codes, e.g.
        # from random IDs or microsecond datetimes, are made dense by hashing,
        # for which the matching in _get_join_indices is fast. Encode string
        # columns whole, as boolean indexing to drop missing values copies,
        # slow for strings, and the codes give missing values. Columns can be
        # encoded in parallel, see _get_groups.
        pairs = [(self[x], other[y]) for x, y in zip(by1, by2)]
        strings = {i: util.submit(self._get_join_codes_strings, a, b)
                   for i, (a, b) in enumerate(pairs)
                   if a.is_string() and b.is_string()}
        a_na = np.zeros(self.nrow, bool)
        b_na = np.zeros(other.nrow, bool)
        for i, (a, b) in enumerate(pairs):
            if i in strings: continue
            a_na |= a.is_na()
            b_na |= b.is_na()
        for i, future in strings.items():
            a, b = pairs[i] = util.result(future)
            a_na |= a < 0
            b_na |= b < 0
        a_rows = ~a_na if a_na.any() else slice(None)
        b_rows = ~b_na if b_na.any() else slice(None)
        numeric, hashable = [], []
        for a, b in pairs:
            a, b = a[a_rows], b[b_rows]
            if all(x.dtype.kind in "biufcmM" for x in (a, b)):
                dtype = np.result_type(a.dtype, b.dtype)
                if dtype.kind in "fc":
                    # Promotion to float rounds integer keys beyond its exact range.
                    limit = 2**(np.finfo(dtype).nmant + 1)
                    if any(x.dtype.kind in "iu" and (x.min(initial=0) < -limit or x.max(initial=0) > limit)
                           for x in (a, b)):
                        hashable.append((a, b))
                        continue
                numeric.append(np.concatenate([a, b]))
            else:
                hashable.append((a, b))
        if hashable:
            numeric.append(np.concatenate(self._get_join_codes_hashable(hashable)))
        codes = self._get_codes(numeric, ordered=False)
        n = self.nrow - a_na.sum()
        if codes.max(initial=0) > 2 * len(codes):
            codes = self._get_join_codes_sparse(codes, n)
        a_codes = np.full(self.nrow, -1)
        b_codes = np.full(other.nrow, -1)
        a_codes[~a_na] = codes[:n]
        b_codes[~b_na] = codes[n:]
        return a_codes, b_codes

    @staticmethod
    def _get_join_codes_hashable(pairs):
        # Return one code per row for a list of pairs of columns, using a dict
        # of values or tuples of values for multiple columns, since np.unique
        # can't sort e.g. mixed types. The dict is built from the smaller side,
        # since inserting is slower than looking up. Codes are row indices of
        # first occurrences in the smaller side. Rows of the larger side not
        # found get a shared code past those indices, which can't match.
        # Calling dict methods via map avoids a slow Python-level function call
        # per row.
        if len(pairs) == 1:
            a, b = map(np.ndarray.tolist, pairs[0])
        else:
            a = zip(*[np.ndarray.tolist(x) for x, y in pairs])
            b = zip(*[np.ndarray.tolist(y) for x, y in pairs])
        na, nb = len(pairs[0][0]), len(pairs[0][1])
        swap = na > nb
        (small, n_small), (large, n_large) = ((b, nb), (a, na)) if swap else ((a, na), (b, nb))
        groups = {}
        small = np.fromiter(map(groups.setdefault, small, itertools.count()), np.int64, n_small)
        large = np.fromiter(map(groups.get, large, itertools.repeat(n_small)), np.int64, n_large)
        return (large, small) if swap else (small, large)

    @staticmethod
    @deco.release_arrow_memory
    def _get_join_codes_lookup(a, b):
        # Return codes for a and b by hashing only the smaller side and looking
        # up the larger side, rows not found getting -1, which can't match. For
        # strings, missing values also get -1.
        swap = len(a) > len(b)
        small, large = (b, a) if swap else (a, b)
        is_string = large.dtype.kind == "T"
        type = pa.large_string() if is_string else None
        encoded = pa.array(np.asarray(small), type=type).dictionary_encode()
        value_set = encoded.dictionary
        small = encoded.indices.to_numpy().astype(np.int64)
        del encoded
        large = pa.array(np.asarray(large), type=type)
        index_in = lambda x: pc.index_in(x, value_set=value_set).fill_null(-1).to_numpy().astype(np.int64)
        # pc.index_in is single-threaded, so look chunks up in parallel. Each
        # call hashes the value set again, taking memory per thread, so cap
        # threads by value-set size to keep that memory bounded.
        chunks = min(pa.cpu_count(), max(1, 32_000_000 // max(len(value_set), 1))) if len(large) >= 1_000_000 else 1
        large = np.concatenate(util.map_slices(index_in, large, chunks))
        if is_string and (na := pc.index(value_set, pa.scalar(dataiter.dtypes.string.na_object, pa.large_string())).as_py()) >= 0:
            small[small == na] = -1
            large[large == na] = -1
        return (large, small) if swap else (small, large)

    @staticmethod
    def _get_join_codes_sparse(codes, n):
        # Return dense codes for sparse integer codes, of which the first n are
        # of self and the rest of other. If one side is much smaller, look it
        # up, as hashing the larger side too would build a large hash table,
        # slow for many unique values. Otherwise encoding both sides together
        # is faster.
        if 50 * min(n, len(codes) - n) > max(n, len(codes) - n):
            return util.dense_codes(codes)[0]
        return np.concatenate(DataFrame._get_join_codes_lookup(codes[:n], codes[n:]))

    @staticmethod
    def _get_join_codes_strings(a, b):
        # Return codes for string columns a and b, -1 for missing values and
        # rows not found in a lookup. If one side is much smaller, look it up,
        # otherwise hashing both sides together is faster. Finding missing
        # values among unique values is faster than comparing all strings.
        if 2 * min(len(a), len(b)) <= max(len(a), len(b)):
            return DataFrame._get_join_codes_lookup(a, b)
        unique, _, codes = util.unique_codes(np.concatenate([a, b]))
        a, b = codes[:len(a)], codes[len(a):]
        na = np.flatnonzero(unique == dataiter.dtypes.string.na_object)
        if len(na) > 0:
            a[a == na[0]] = -1
            b[b == na[0]] = -1
        return a, b

    def _get_join_found(self, other, by1, by2):
        # Return for each row in self whether it has a match in other, via a
        # lookup table of codes found in other, which is much faster than
        # getting the matches, especially when other has duplicate keys.
        self._check_join_types(other, by1, by2)
        a, b = self._get_join_codes(other, by1, by2)
        size = int(max(a.max(initial=-1), b.max(initial=-1))) + 1
        table = np.zeros(size + 1, bool)
        table[b[b > -1]] = True
        # Codes -1 in a index the extra last element, i.e. no match.
        return table[a]

    def _get_join_indices(self, other, by1, by2, multiple="first"):
        # Return aligned indices of rows in self and their matches in other.
        # Rows of self without a match are included once with -1 in other.
        if multiple not in ["first", "last", "all"]:
            raise ValueError(f"Bad {multiple=}")
        self._check_join_types(other, by1, by2)
        a, b = self._get_join_codes(other, by1, by2)
        src = self._get_join_lookup(a, b)
        if src is not None:
            return np.arange(len(a)), src
        left, right, order = self._get_join_ranges(a, b)
        return self._get_join_matches(left, right, order, multiple)

    @staticmethod
    def _get_join_lookup(a, b):
        # If codes are unique in b, return for each code in a its row in b or
        # -1, via a lookup table, which is much faster than sorting b.
        # Otherwise return None.
        size = int(max(a.max(initial=-1), b.max(initial=-1))) + 1
        valid = np.flatnonzero(b > -1)
        if np.bincount(b[valid], minlength=size).max(initial=0) > 1: return None
        table = np.full(size + 1, -1)
        table[b[valid]] = valid
        # Codes -1 in a index the extra last element, i.e. no match.
        return table[a]

    @staticmethod
    def _get_join_matches(left, right, order, multiple):
        # Return aligned indices of a and b for the first, last or all matches
        # in the ranges, with rows of a without a match once with -1 in b.
        if multiple == "first":
            right = np.minimum(right, left + 1)
        if multiple == "last":
            left = np.maximum(left, right - 1)
        found = right > left
        n = np.maximum(right - left, 1)
        rows = np.repeat(np.arange(len(left)), n)
        offsets = np.arange(len(rows)) - np.repeat(np.cumsum(n) - n, n)
        pos = np.repeat(left, n) + offsets
        found = np.repeat(found, n)
        src = np.full(len(rows), -1)
        src[found] = order[pos[found]]
        return rows, src

    @staticmethod
    def _get_join_ranges(a, b):
        # Return for each code in a the range left:right of equal codes in b,
        # as positions in order, the stable sort order of b. Codes -1 never
        # match: they are left out of order and index the extra last count,
        # which is zero, giving an empty range. Ranges from counts of codes are
        # much faster than binary search, which is cache-unfriendly.
        size = int(max(a.max(initial=-1), b.max(initial=-1))) + 1
        order = np.flatnonzero(b > -1)
        order = order[util.argsort(b[order])]
        counts = np.bincount(b[order], minlength=size + 1)
        left = (np.cumsum(counts) - counts)[a]
        return left, left + counts[a], order

    def group_by(self, *colnames):
        """
        Return data frame with `colnames` set for grouped operations.

        Supported grouped operations:

        * :meth:`aggregate`
        * :meth:`filter`
        * :meth:`filter_out`
        * :meth:`head`
        * :meth:`modify`
        * :meth:`replace_na`
        * :meth:`tail`
        """
        data = self.copy()
        data._group_colnames = tuple(colnames)
        return data

    def head(self, n=None):
        """
        Return the first `n` rows.

        If `n` is negative, return all rows except the last ``-n``. If the data
        frame is grouped, do the same for each group, ordered by group.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.head(5)
        >>> # The two most expensive listings in each neighbourhood
        >>> data.sort(price=-1).group_by("hood").head(2)
        """
        if n is None:
            n = dataiter.DEFAULT_PEEK_ROWS
        if self._group_colnames:
            rows, positions, sizes = self._get_group_positions()
            return self.slice(rows[positions < (n if n >= 0 else sizes + n)])
        n = min(self.nrow, n) if n >= 0 else max(0, self.nrow + n)
        return self.slice(np.arange(n))

    @deco.new_from_parallel_generator
    def inner_join(self, other, *by, multiple="first"):
        """
        Return data frame with matching rows merged from `self` and `other`.

        `inner_join` keeps only rows found in both data frames, merging
        matching ones. If there are multiple matches, `multiple` determines
        which to use: ``"first"``, ``"last"`` or ``"all"``.

        `by` are column names, by which to look for matching rows, or tuples of
        column names if the correspoding column name differs between `self` and
        `other`.

        Rows with missing values in `by` never match. Note that for strings,
        missing values are empty strings. If you need those to match, use e.g.
        :meth:`replace_na` before joining.

        Columns other than `by` found in both `self` and `other` keep their
        values from `self`. Rename such columns before joining if you need
        both.

        >>> listings = di.read_csv("data/listings.csv")
        >>> reviews = di.read_csv("data/listings-reviews.csv")
        >>> listings.inner_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        rows, src = self._get_join_indices(other, by1, by2, multiple)
        found = src > -1
        rows, src = rows[found], src[found]
        for colname, column in self.items():
            yield colname, util.submit(np.take, column, rows)
        for colname, column in other.items():
            if colname in by2: continue
            if colname in self: continue
            yield colname, util.submit(util.take, column, src)

    @deco.new_from_parallel_generator
    def left_join(self, other, *by, multiple="first"):
        """
        Return data frame with matching rows merged from `self` and `other`.

        `left_join` keeps all rows in `self`, merging matching ones. If there
        are multiple matches, `multiple` determines which to use: ``"first"``,
        ``"last"`` or ``"all"``. For rows, for which matches are not found,
        missing values are added.

        `by` are column names, by which to look for matching rows, or tuples of
        column names if the correspoding column name differs between `self` and
        `other`.

        Rows with missing values in `by` never match. Note that for strings,
        missing values are empty strings. If you need those to match, use e.g.
        :meth:`replace_na` before joining.

        Columns other than `by` found in both `self` and `other` keep their
        values from `self`. Rename such columns before joining if you need
        both.

        >>> listings = di.read_csv("data/listings.csv")
        >>> reviews = di.read_csv("data/listings-reviews.csv")
        >>> listings.left_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        rows, src = self._get_join_indices(other, by1, by2, multiple)
        found = np.flatnonzero(src > -1)
        for colname, column in self.items():
            # Copying is faster than indexing, rows is a plain
            # range if no row of self matched multiple in other.
            yield colname, (util.submit(np.take, column, rows)
                            if len(rows) > self.nrow else
                            util.submit(np.ndarray.copy, column))
        def take_with_na(column, src, found):
            if len(column) <= len(src):
                # src is -1 for rows without a match, which takes the last
                # element, a missing value appended to column. Appending
                # copies column, so it's faster only if not longer than src.
                na = DataFrameColumn(column.na_value, column.na_dtype, 1)
                return util.take(np.concatenate([column.astype(column.na_dtype), na]), src).view(DataFrameColumn)
            new = DataFrameColumn(column.na_value, column.na_dtype, len(src))
            new[found] = util.take(column, src[found])
            return new
        for colname, column in other.items():
            if colname in by2: continue
            if colname in self: continue
            if len(found) == len(src):
                # No missing values needed, keep data type.
                yield colname, util.submit(util.take, column, src)
                continue
            yield colname, util.submit(take_with_na, column, src, found)

    @deco.new_from_parallel_generator
    def map_columns(self, predicate, function, *args, **kwargs):
        """
        Return data frame with `function` applied to columns matching `predicate`.

        `predicate` is either a function that receives a column as argument and
        returns ``True`` or ``False``, a column name or glob pattern, a list of
        such, or ``None`` to match all columns. :func:`dataiter.of_type` is a
        shorthand for a `predicate` that checks the data type. `function`
        receives a column and `args` and `kwargs` as arguments and should
        return the new column.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.map_columns(di.of_type(float), lambda x: x.replace_na(0))
        >>> data.map_columns(["sqft", "price"], lambda x: x.round())
        """
        if predicate is None:
            colnames = self.colnames
        elif callable(predicate):
            colnames = [k for k, v in self.items() if predicate(v)]
        else:
            colnames = util.glob_all(predicate, self)
        for colname, column in self.items():
            if colname in colnames:
                new = function(column, *args, **kwargs)
                yield colname, util.submit(np.ndarray.copy, new) if (
                    isinstance(new, DataFrameColumn) and
                    np.may_share_memory(new, column)
                ) else new
            else:
                yield colname, util.submit(np.ndarray.copy, column)

    def _match_colnames(self, colnames):
        matches = {}
        for colname in colnames:
            if callable(colname):
                matches.update(dict.fromkeys(k for k, v in self.items() if colname(v)))
            else:
                matches.update(dict.fromkeys(util.glob_all([colname], self)))
        return list(matches)

    def _match_pairs(self, colname_value_pairs):
        rows = Vector.fast([True], bool).repeat(self.nrow)
        for colname, value in colname_value_pairs.items():
            if util.is_scalar(value):
                rows = rows & (self[colname] == value)
            else:
                rows = rows & self[colname].is_in(value)
        return rows

    @deco.new_from_parallel_generator
    def modify(self, **colname_value_pairs):
        """
        Return data frame with columns modified.

        In `colname_value_pairs`, `value` can be either a vector or a function
        that receives the data frame as argument and returns a vector. See the
        example below of equivalent modification with both ways. Functions are
        evaluated in order and can use columns created by earlier ones.

        Note that column modification can often be done simpler with a plain
        assignment, such as ``data.price_per_guest = data.price /
        data.guests``. `modify` just allows you to do the same in a method
        chain context.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.modify(price_per_guest=data.price/data.guests)
        >>> data.modify(price_per_guest=lambda x: x.price / x.guests)

        If the data frame is grouped, then `colname_value_pairs` need to be
        functions, which are applied to group-wise subsets of the data frame.
        Common aggregation and window functions have faster shorthand helpers
        available under :mod:`dataiter`.

        >>> data = di.read_csv("data/listings.csv")
        >>> # The below modifications are identical.
        >>> data.group_by("hood").modify(n=di.count(), rank=di.rank("price"))
        >>> data.group_by("hood").modify(n=lambda x: x.nrow, rank=lambda x: x.price.rank())
        """
        for colname, column in self.items():
            # Overwritten columns are yielded uncopied
            # only to keep their position, values come later.
            if colname in colname_value_pairs:
                yield colname, column
            else:
                yield colname, util.submit(np.ndarray.copy, column)
        if self._group_colnames:
            yield from self._modify_group_wise(**colname_value_pairs).items()
        else:
            data = self.copy()
            for colname, value in colname_value_pairs.items():
                if getattr(value, "group_aware", False):
                    view = data._view_rows(slice(None))
                    column = view._call_group_aware(value, np.arange(min(1, data.nrow)))
                else:
                    column = value(data) if callable(value) else value
                data[colname] = column
                # Unless the column was stored as is, __setitem__ made a copy.
                yield colname, column.copy() if data[colname] is column else data[colname]

    def _call_group_aware(self, function, starts):
        # Aggregation functions return a value per group,
        # broadcast that to rows, window functions a value per row.
        column = function(self, starts)
        if len(column) == self.nrow: return column
        return np.repeat(column, np.diff(starts, append=self.nrow))

    def _modify_group_wise(self, **colname_function_pairs):
        order, starts = self._get_groups(*self._group_colnames)
        if (order[1:] > order[:-1]).all():
            # Data sorted by group, as usual before window functions,
            # needs no reordering to group order and back.
            order = restore_indices = slice(None)
        else:
            # Invert permutation by scatter, much faster than argsort.
            restore_indices = np.empty_like(order)
            restore_indices[order] = np.arange(len(order))
        data = self._view_rows(order)
        if not all(getattr(x, "group_aware", False) for x in colname_function_pairs.values()):
            ends = np.append(starts[1:], self.nrow)
            # Contiguous slices make cheap NumPy views instead of copies.
            # Create them lazily, as holding hundreds of thousands
            # of views alive at once makes garbage collection slow.
            slices = [slice(a, b) for a, b in zip(starts.tolist(), ends.tolist())]
            # Without rows, call functions once with an empty group
            # to get a column of the correct data type.
            slices = slices or [slice(0, 0)]
        columns = {}
        for colname, function in colname_function_pairs.items():
            if not callable(function):
                raise ValueError(f"{colname} argument not callable")
            if getattr(function, "group_aware", False):
                data[colname] = DataFrameColumn.fast(data._call_group_aware(function, starts))
            else:
                column = [DataFrameColumn(function(data._view_rows(x)), nrow=x.stop-x.start) for x in slices]
                data[colname] = np.concatenate(column).view(DataFrameColumn)
            columns[colname] = data[colname][restore_indices]
        return columns

    @property
    def ncol(self):
        """
        Return the amount of columns.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.ncol
        """
        return len(self)

    @classmethod
    def _new(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    @property
    def nrow(self):
        """
        Return the amount of rows.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.nrow
        """
        if not self: return 0
        return self[next(iter(self))].nrow

    def _parse_cols(self, cols):
        cols = Vector.fast(cols)
        if not cols.is_boolean():
            return Vector.fast(cols, int)
        if len(cols) != self.ncol:
            raise ValueError("Bad length for boolean cols")
        return Vector.fast(np.nonzero(cols)[0], int)

    def _parse_rows(self, rows):
        rows = Vector.fast(rows)
        if not rows.is_boolean():
            return Vector.fast(rows, int)
        if len(rows) != self.nrow:
            raise ValueError("Bad length for boolean rows")
        return Vector.fast(np.nonzero(rows)[0], int)

    def _parse_rows_from_filter(self, rows, colname_value_pairs):
        if callable(rows):
            rows = (self._modify_group_wise(_rows_=rows)["_rows_"]
                    if self._group_colnames else rows(self))
        if colname_value_pairs:
            pairs = self._match_pairs(colname_value_pairs)
            rows = pairs if rows is None else pairs & rows
        return self._parse_rows(Vector.fast(rows, bool))

    def pivot_longer(self, *, ids, names="name", values="value"):
        """
        Pivot data from wide to long format.

        `ids` should be the name or a list of names of identifier columns. All
        other columns are considered variable columns and will be pivoted.
        `names` and `values` are names of columns into which the variable names
        and values are put in the result. If all variable columns are of the
        same kind, e.g. numbers, `values` will have their common data type,
        otherwise object.

        >>> wide = di.read_csv("data/listings.csv")
        >>> wide
        >>> wide.pivot_longer(ids="id")
        """
        ids = util.sequencify(ids)
        if not all(x in self for x in ids):
            raise ValueError(f"Bad {ids=}")
        columns = {x: self[x] for x in self if x not in ids}
        # NumPy would also promote e.g. integer and timedelta to timedelta,
        # so check that all are of the same kind before promoting.
        kind = lambda x: "number" if x.dtype.kind in "biuf" else x.dtype.kind
        if len(set(map(kind, columns.values()))) == 1:
            dtype = functools.reduce(np.promote_types, [x.dtype for x in columns.values()])
            columns = {k: v.astype(dtype, copy=False) for k, v in columns.items()}
        else:
            columns = {k: v.as_object() for k, v in columns.items()}
        # Take by repeated and tiled indices instead of np.repeat and np.tile,
        # which hold the GIL for strings, to build the columns in parallel.
        rows = np.repeat(np.arange(self.nrow), len(columns))
        cols = np.tile(np.arange(len(columns)), self.nrow)
        stack = lambda *x: np.stack(x, axis=1).ravel().view(DataFrameColumn)
        futures = {x: util.submit(np.take, self[x], rows) for x in ids}
        futures[names] = util.submit(np.take, DataFrameColumn.fast(list(columns), str), cols)
        futures[values] = util.submit(stack, *columns.values())
        return self.__class__({k: util.result(v) for k, v in futures.items()})

    def pivot_wider(self, *, ids=None, names="name", values="value", rename=None):
        """
        Pivot data from long to wide format.

        `ids` should be the name or a list of names of identifier columns by
        which the result will be unique. If `ids` is not given, it defaults to
        all columns except `names` and `values`. `names` should be the name of
        the column that contains the names of variables, which become new
        columns. `values` should be the name of the column that contains the
        corresponding values. `rename` is an optional function that you can use
        to e.g. lowercase the new column names or add a prefix or suffix.

        New columns are ordered by first appearance of names. Sort before
        pivoting if you need e.g. alphabetical order. Missing values in names
        raise ``ValueError``, replace them with :meth:`replace_na` or drop them
        with :meth:`drop_na` before pivoting.

        Each combination of `ids` and `names` should occur only once, otherwise
        ``ValueError`` is raised. If you have multiple values per combination,
        first either :meth:`aggregate` or drop duplicates with :meth:`unique`.

        Combinations of `ids` and `names` not found in the data will be missing
        values in the result, which upcasts integers to float. To fill them in,
        e.g. with zero, and if needed, convert back to integer, follow up with
        e.g. ``map_columns(di.of_type(float), lambda x:
        x.replace_na(0).as_integer())``.

        >>> long = di.read_csv("data/downloads.csv")
        >>> long = long.sort(date=1)
        >>> long
        >>> long.pivot_wider(ids="date", names="category", values="downloads", rename=str.lower)
        """
        if names not in self:
            raise ValueError(f"Bad {names=}")
        if values not in self:
            raise ValueError(f"Bad {values=}")
        if not ids:
            ids = [x for x in self if x not in [names, values]]
        ids = util.sequencify(ids)
        if not all(x in self for x in ids):
            raise ValueError(f"Bad {ids=}")
        if self[names].is_na().any():
            raise ValueError(f"Missing values in {names!r}, either replace them "
                             "with data.replace_na(...) or drop them with data.drop_na(...)")
        # Map rows to rows of wide via sorted groups, since unlike
        # joins, this treats missing values in ids as equal.
        order, starts = self._get_groups(*ids)
        # Order is stable, so the first row of each group is its first occurrence.
        firsts = order[starts]
        rank = np.empty(len(starts), int)
        rank[np.argsort(firsts)] = np.arange(len(starts))
        row = np.empty(self.nrow, int)
        row[order] = np.repeat(rank, np.diff(starts, append=self.nrow))
        wide = self.select(*ids).slice(np.sort(firsts))
        if self[names].dtype.kind in "biufmMT":
            # np.unique sorts, which is slow, especially for strings.
            # unique_codes gives unique values in order of appearance
            # instead of sorted, which doesn't matter, as columns are
            # ordered by first below.
            unique, first, code = util.unique_codes(self[names])
        else:
            unique, first, code = np.unique(self[names], return_index=True, return_inverse=True)
        # Sorting one combined key is faster than np.lexsort((row, code)).
        key = code * wide.nrow + row
        order = util.argsort(key)
        key = key[order]
        unique_rows = np.ones(len(order), bool)
        unique_rows[1:] = key[1:] != key[:-1]
        if not unique_rows.all():
            i = order[~unique_rows][0]
            example = {x: self[x][[i]].tolist()[0] for x in [*ids, names]}
            raise ValueError(f"Values not unique by ids and names, e.g. {example}, "
                             "either aggregate with group_by(...).aggregate(...) "
                             "or drop duplicates with data.unique(...)")
        bounds = np.searchsorted(key, np.arange(len(unique) + 1) * wide.nrow)
        column = self[values]
        oldnames = [str(unique[i]) for i in np.argsort(first)]
        newnames = list(map(rename, oldnames)) if rename else oldnames
        if len(set(ids) | set(newnames)) < len(ids) + len(newnames):
            raise ValueError(f"Duplicate column names after pivoting: {util.format_duplicate_renames([*ids, *oldnames], [*ids, *newnames])}")
        for i, colname in zip(np.argsort(first), newnames):
            indices = order[bounds[i]:bounds[i+1]]
            if len(indices) == wide.nrow:
                # No missing values needed, keep data type.
                wide[colname] = column[indices]
                continue
            new = DataFrameColumn(column.na_value, column.na_dtype, wide.nrow)
            new[row[indices]] = column[indices]
            wide[colname] = new
        return wide

    def print(self, *, max_rows=None, max_width=None, truncate_width=None):
        """
        Print data frame to ``sys.stdout``.

        This method does the same as calling Python's builtin ``print``
        function, but since it's a method, you can use it at the end of a
        method chain instead of wrapping a ``print`` call around the whole
        chain.

        >>> di.read_csv("data/listings.csv").print()
        """
        print(self.to_string(max_rows=max_rows,
                             max_width=max_width,
                             truncate_width=truncate_width))

    print_ = print

    def print_memory_use(self):
        """
        Print memory use by column and total.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.print_memory_use()
        """
        mem = DataFrame()
        sizes = {k: util.submit(v.get_memory_use, parallel=True) for k, v in self.items()}
        for name, column in self.items():
            new = DataFrame(column=name)
            new.dtype = column.dtype_label
            new.item_size = column.itemsize
            new.total_size = util.result(sizes[name])
            if (column.is_string() or column.is_object()) and self.nrow > 0:
                # StringDType and objects store data outside the array,
                # which is not included in column.itemsize.
                new.item_size = new.total_size / self.nrow
            mem = mem.rbind(new)
        new = DataFrame(column="TOTAL")
        new.dtype = "--"
        new.item_size = mem.item_size.sum()
        new.total_size = mem.total_size.sum()
        mem = mem.rbind(new)
        # Format sizes into sensible values for display.
        mem.item_size = [f"{x:.0f} B" for x in mem.item_size]
        mem.total_size = [f"{x/1024**2:,.0f} MB" for x in mem.total_size]
        mem.colnames = [x.upper() for x in mem.colnames]
        mem.print(max_rows=mem.nrow)

    def print_na_counts(self):
        """
        Print counts of missing values by column.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.print_na_counts()
        """
        nas = DataFrame()
        for name in self.colnames:
            n = self[name].is_na().sum()
            if n == 0: continue
            nas = nas.rbind(DataFrame(column=name, nna=n))
        if not nas:
            return print("No missing values")
        nas.pna = [f"{100*x/self.nrow:.1f}%" for x in nas.nna]
        nas.colnames = [x.upper() for x in nas.colnames]
        nas.print(max_rows=nas.nrow)

    @deco.new_from_parallel_generator
    def rbind(self, *others):
        """
        Return data frame with rows from `others` added.

        Float columns with only missing values, such as :meth:`read_csv` gives
        for blank columns, are treated like missing columns, i.e. they take the
        data type of the column in other data frames.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.rbind(data)
        """
        data_frames = [self] + list(others)
        colnames = util.unique_keys(itertools.chain(*data_frames))
        # Data types of empty data frames are often guesses, e.g. float64
        # from aggregating zero groups, use them only if all are empty.
        nonempty = [x for x in data_frames if any(map(len, x.values()))] or data_frames
        def get_part(data, colname):
            if colname in data:
                return data[colname]
            for ref in [*nonempty, *data_frames]:
                if colname not in ref: continue
                value = ref[colname].na_value
                dtype = ref[colname].na_dtype
                return Vector.fast([value], dtype).repeat(data.nrow)
        def concatenate(*parts):
            return np.concatenate(parts).view(DataFrameColumn)
        for colname in colnames:
            parts = [get_part(x, colname) for x in nonempty if colname in x or x.nrow > 0]
            if len({x.dtype for x in parts}) > 1:
                # Data types of all-missing float columns are often guesses
                # as well, e.g. from read_csv for blank columns, so treat
                # them like missing columns.
                blank = [x.is_float() and x.is_na().all() for x in parts]
                ref = next((x for x, b in zip(parts, blank) if not b), None)
                if ref is not None:
                    parts = [Vector.fast([ref.na_value], ref.na_dtype).repeat(len(x)) if b else x
                             for x, b in zip(parts, blank)]
            try:
                # Check types upfront, as errors in threads would
                # surface only when collecting the results.
                np.result_type(*{x.dtype for x in parts})
            except TypeError:
                dtypes = ", ".join(util.unique_keys(x.dtype_label for x in parts))
                raise TypeError(f"Can't combine column {colname!r} of incompatible types: {dtypes}") from None
            parallel = max(map(len, parts)) >= 10_000
            yield colname, util.submit(concatenate, *parts, parallel=parallel)

    @classmethod
    @deco.release_arrow_memory
    def read_csv(cls, path, *, encoding="utf-8", sep=",", quote='"', skip=0, header=True, colnames=[], na=[], select=[], dtypes={}):
        """
        Return a new data frame from CSV file `path`.

        `path` can also be a directory or a glob pattern, e.g.
        ``"data/*.csv"``, to read multiple files into one data frame. For a
        directory, files ending in ``.csv`` are read. Will automatically
        decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.

        `quote` is the character used to quote values, ``None`` to disable
        quoting. `skip` is the amount of lines to skip at the start of the
        file, before the header row, e.g. comments or metadata. `header` is
        whether the first row contains column names. `colnames` is an optional
        list of column names to use instead of those in the header row or, if
        there's no header row, instead of the default "a", "b", "c", etc. `na`
        is an optional string or list of strings to read as missing values, in
        addition to the defaults: blanks in all columns and common markers such
        as "NA" and "NULL" in non-string columns. `select` is an optional
        column or glob pattern, or a list of such, to limit to, as in
        :meth:`.DataFrame.select`, and `dtypes` an optional dict mapping column
        names to NumPy datatypes, both using `colnames` if given. Columns with
        no values are read as float, use `dtypes` to specify. Date and datetime
        `dtypes` expect ISO 8601 text, for other formats, read as string and
        use :func:`.dt.from_string`. Timestamps with UTC offsets, e.g.
        "2025-01-01T12:00:00+02:00", are converted to UTC. Boolean `dtypes`
        expect "true" and "false", in lower, title or upper case, or "1" and
        "0", for other values, read as string and compare, e.g. ``data.x ==
        "t"``.
        """
        na = [na] if isinstance(na, str) else list(na)
        if Path(path).is_dir():
            path = Path(glob.escape(str(path))) / "*.csv"
        paths = cls._expand_paths(path)
        # Strings need to be requested already at parse time,
        # otherwise e.g. leading zeros would be lost to type guessing.
        column_types = {k: pa.string() for k, v in dtypes.items() if Vector.fast([], v).is_string()}
        # Booleans too, as text not recognized as boolean, e.g. "t",
        # would be read as strings, which convert to bool by truthiness.
        column_types |= {k: pa.bool_() for k, v in dtypes.items() if Vector.fast([], v).is_boolean()}
        # Floats too, as for any column left to type guessing, Arrow keeps all
        # columns parsed until the end, even with select. Not integers or
        # datetimes, which Arrow parses more strictly, e.g. rejects "1.0".
        column_types |= {k: pa.float64() for k, v in dtypes.items() if Vector.fast([], v).is_float()}
        read_options = csv.ReadOptions(encoding=encoding,
                                       skip_rows=skip,
                                       column_names=colnames,
                                       autogenerate_column_names=not header and not colnames,
                                       # Unlike skip_rows, this counts parsed rows,
                                       # handling line breaks in quoted names.
                                       skip_rows_after_names=int(header and bool(colnames)))

        parse_options = csv.ParseOptions(delimiter=sep, quote_char=quote or False, newlines_in_values=True)
        if select:
            names = colnames
            if not names:
                # Get column names to match select against by parsing only the first block.
                with util.xopen(paths[0], "rb") as f:
                    names = csv.open_csv(f, read_options=read_options, parse_options=parse_options).schema.names
                names = names if header else util.generate_colnames(len(names))
            select = util.glob_all(select, names)
        if not header and not colnames and (select or column_types):
            # Translate our generated column names to pyarrow's f0, f1, ...
            names = list(util.yield_colnames())
            to_arrow = {x: f"f{names.index(x)}" for x in [*select, *column_types] if x in names}
            select = [to_arrow.get(x, x) for x in select]
            column_types = {to_arrow.get(k, k): v for k, v in column_types.items()}
        convert_options = csv.ConvertOptions(include_columns=select,
                                             column_types=column_types,
                                             null_values=csv.ConvertOptions().null_values + na)

        def read(path, read_options=read_options):
            try:
                with util.xopen(path, "rb") as f:
                    return csv.read_csv(f,
                                        read_options=read_options,
                                        parse_options=parse_options,
                                        convert_options=convert_options)
            except Exception as error:
                if (isinstance(error, pa.ArrowInvalid) and
                    "straddling object" in str(error) and
                    read_options.block_size < 1024**3):
                    # Rows longer than block_size, by default 1 MB, fail to parse.
                    # Retry with larger blocks, keeping the default, which gives
                    # more parallelism, for normal files.
                    larger = copy.copy(read_options)
                    larger.block_size *= 4
                    return read(path, larger)
                if (isinstance(error, pa.ArrowInvalid) and
                    (match := re.match(r"In CSV column #(\d+): CSV conversion error to \w+: (.*)", str(error)))):
                    # Arrow names columns of column_types it fails to parse by
                    # their index in the file, regardless of include_columns.
                    with util.xopen(path, "rb") as f:
                        names = csv.open_csv(f, read_options=read_options, parse_options=parse_options).schema.names
                    names = names if header or colnames else util.generate_colnames(len(names))
                    name = names[int(match[1])]
                    error = ValueError(f"Can't convert {name!r} to {np.dtype(dtypes[name])}: {match[2]}")
                if len(paths) > 1:
                    error.add_note(f"File: {path}")
                raise error from None

        def extract_columns(table):
            if not header and not colnames:
                # Translate pyarrow's f0, f1, ... back to our generated column names.
                indices = [int(x[1:]) for x in table.column_names]
                names = util.generate_colnames(max(indices, default=-1) + 1)
                table = table.rename_columns([names[i] for i in indices])
            for name in table.column_names:
                # Non-ISO dates, e.g. YYYYMMDD, are parsed as numbers,
                # which NumPy would cast to datetimes as offsets from epoch.
                if (name in dtypes and
                    Vector.fast([], dtypes[name]).is_datetime() and
                    (pa.types.is_integer(table[name].type) or pa.types.is_floating(table[name].type))):
                    raise ValueError(f"Can't convert {name!r} to {np.dtype(dtypes[name])}, expected ISO 8601 text, "
                                     "read as string and use dt.from_string with a format, e.g. '%Y%m%d'")
            columns = dict(zip(table.column_names, table.columns))
            if na:
                for name, column in list(columns.items()):
                    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
                        # pyarrow's strings_can_be_null would apply also the default
                        # null_values to strings, so handle our na values separately.
                        missing = pc.is_in(column, pa.array(na, column.type))
                        if pc.any(missing).as_py():
                            columns[name] = pc.if_else(missing, pa.scalar(None, column.type), column)
            return columns

        # Combine files in Arrow to convert to NumPy only once,
        # which for many small files is much faster than rbind.
        # With newlines_in_values, Arrow parses a file only partly in
        # parallel, so read files in parallel too, but large files only two
        # at a time, as each takes about 2.6x its size in memory to parse.
        if all(Path(x).stat().st_size < 10 * 1024**2 for x in paths):
            tables = list(util.get_executor().map(read, paths))
        else:
            with ThreadPoolExecutor(2) as executor:
                tables = list(executor.map(read, paths))
        try:
            columns = extract_columns(pa.concat_tables(tables, promote_options="permissive"))
        except pa.ArrowTypeError:
            # Arrow can't combine e.g. dates and datetimes, which rbind can.
            data = [cls._from_arrow_columns(extract_columns(tables.pop(0)), dtypes=dtypes)
                    for _ in range(len(tables))]
            return data[0].rbind(*data[1:])
        del tables
        return cls._from_arrow_columns(columns, dtypes=dtypes)

    @classmethod
    @deco.release_arrow_memory
    def read_duckdb(cls, query, *, params=None):
        """
        Return a new data frame from the result of SQL `query` run in DuckDB.

        DuckDB can query Parquet, CSV and JSON files directly, reading only
        what the query needs, e.g. to read a subset of data too large to fit in
        memory. Requires the ``duckdb`` package. The query is run on DuckDB's
        default connection, so you can change settings beforehand, e.g.
        ``duckdb.sql("SET memory_limit = '4GB'")``. See the guide on
        :doc:`out-of-memory data </out-of-memory>`.

        `params` is an optional list of values for ``?`` placeholders or dict
        of values for ``$name`` placeholders in `query`. You can use regular
        string formatting into `query` as well, but that can break with at
        least quotes within values. Placeholders work where SQL accepts a
        value, so for a file name, use e.g. ``read_parquet($path)``.

        Timestamps with a time zone (``TIMESTAMPTZ``) are returned in UTC. To
        get them in another time zone, convert them in `query`, e.g. ``ts AT
        TIME ZONE 'Europe/Helsinki'``.

        **References**

        * https://duckdb.org/docs/2.0/guides/python/execute_sql

        >>> di.read_duckdb("SELECT hood, count(*) AS n FROM 'data/listings.csv' GROUP BY hood ORDER BY hood")
        """
        import duckdb
        table = duckdb.sql(query, params=params).to_arrow_table()
        columns = dict(zip(table.column_names, table.columns))
        del table
        for name, column in list(columns.items()):
            if pa.types.is_timestamp(column.type) and column.type.tz is not None:
                # DuckDB labels these with its TimeZone setting, by default the
                # system time zone, which from_arrow would convert to. Values
                # are UTC, relabeling doesn't change them.
                columns[name] = column.cast(pa.timestamp(column.type.unit, "UTC"))
        return cls._from_arrow_columns(columns)

    @classmethod
    def read_json(cls, path, *, encoding="utf-8", select=[], dtypes={}, **kwargs):
        """
        Return a new data frame from JSON file `path`.

        Will automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        `select` is an optional column or glob pattern, or a list of such, to
        limit to, as in :meth:`.DataFrame.select`. `dtypes` is an optional dict
        mapping column names to NumPy datatypes. `kwargs` are passed to
        ``json.load``.
        """
        with util.xopen(path, "rt", encoding=encoding) as f:
            return cls.from_json(f.read(), select=select, dtypes=dtypes, **kwargs)

    @classmethod
    def read_jsonl(cls, path, *, encoding="utf-8", select=[], dtypes={}, **kwargs):
        """
        Return a new data frame from JSON Lines file `path`.

        JSON Lines, also known as NDJSON, has one object per line. Will
        automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        `select` is an optional column or glob pattern, or a list of such, to
        limit to, as in :meth:`.DataFrame.select`. `dtypes` is an optional dict
        mapping column names to NumPy datatypes. `kwargs` are passed to
        ``json.loads``.

        Lines are parsed one by one in Python, which can be slow. For large
        files (about >1M rows), consider using :meth:`read_duckdb` instead,
        e.g. ``SELECT * FROM 'data.jsonl'``.
        """
        data = util.read_jsonl(path, encoding=encoding, select=select, **kwargs)
        return cls.from_json(data, select=select, dtypes=dtypes)

    @classmethod
    def read_npz(cls, path, *, select=[], allow_pickle=True):
        """
        Return a new data frame from NumPy file `path`.

        `select` is an optional column or glob pattern, or a list of such, to
        limit to, as in :meth:`.DataFrame.select`. See `numpy.load` for an
        explanation of `allow_pickle`:
        https://numpy.org/doc/stable/reference/generated/numpy.load.html
        """
        with np.load(path, allow_pickle=allow_pickle) as data:
            names = util.glob_all(select, data.files) if select else data.files
            return cls(**{x: data[x] for x in names})

    @classmethod
    @deco.release_arrow_memory
    def read_parquet(cls, path, *, select=[], dtypes={}, timezone="keep"):
        """
        Return a new data frame from Parquet file `path`.

        `path` can also be a directory or a glob pattern, e.g.
        ``"data/*.parquet"``, to read multiple files into one data frame.
        Partitions in directory names, e.g. ``date=2024-01-01``, are read as
        columns of integers, dates or strings. `select` is an optional column
        or glob pattern, or a list of such, to limit to, as in
        :meth:`.DataFrame.select`. `dtypes` is an optional dict mapping column
        names to NumPy datatypes. `timezone` determines how to handle
        timestamps with a timezone, which NumPy datetimes can't hold:
        ``"keep"`` to keep them in the timezone they're stored in, ``"utc"`` to
        convert them to UTC.
        """
        paths = cls._expand_paths(path)
        # Arrow reads partitions from the full path of files, but for a directory
        # only below it, missing e.g. "year=2024" when that's the directory read.
        base = str(Path(path).parent) if Path(path).is_dir() else None
        path = [f for x in paths for f in (ds.dataset(x, format="parquet").files if Path(x).is_dir() else [x])]
        if not path:
            raise FileNotFoundError(f"No files in {paths[0]!r}")
        partitions = set()
        try:
            # Unlike pq.ParquetDataset, this reads partitions as plain values,
            # not dictionaries, which can't merge with the same column in files.
            dataset = ds.dataset(path, format="parquet", partitioning="hive", partition_base_dir=base)
            partitions = set(dataset.partitioning.schema.names) - set(pq.read_schema(path[0]).names)
        except pa.ArrowTypeError:
            # Partition columns also in files, but as different types, e.g. int64
            # or dates, can't merge with types guessed from directory names. If all
            # are in files, read those instead.
            dataset = ds.dataset(path, format="parquet")
            keys = {x.split("=")[0] for f in dataset.files for x in Path(f).parts if "=" in x}
            if not keys <= set(dataset.schema.names): raise
        names = dataset.schema.names
        if select:
            names = util.glob_all(select, names)
        columns = dict(zip(names, dataset.to_table(columns=names).columns))
        for name in partitions & set(names):
            # Arrow guesses partition types from directory names as int32 or string.
            if pa.types.is_int32(columns[name].type):
                columns[name] = columns[name].cast(pa.int64())
            elif pa.types.is_string(columns[name].type):
                with contextlib.suppress(pa.ArrowInvalid):
                    columns[name] = columns[name].cast(pa.date32())
        return cls._from_arrow_columns(columns, dtypes=dtypes, timezone=timezone)

    @classmethod
    def read_parquet_chunked(cls, path, chunk_nrow, *, select=[], dtypes={}, timezone="keep"):
        """
        Yield new data frames of `chunk_nrow` rows from Parquet file `path`.

        The last data frame can have fewer rows. Use this to process data too
        large to fit in memory, e.g. by reducing each chunk and combining the
        result with that of previous chunks. A sensible `chunk_nrow` is usually
        around 1–10M depending on your data and system. Unlike
        :meth:`read_parquet`, `path` must be a single file; to process multiple
        files, loop over them. See :meth:`read_parquet` for an explanation of
        the other arguments.

        See the guide on :doc:`out-of-memory data </out-of-memory>` for
        an explanation and examples of chunked processing.
        """
        # With pre-buffering, the reader keeps all data read so far
        # in memory until closed, i.e. eventually the whole file.
        with pq.ParquetFile(path, pre_buffer=False) as file:
            if select:
                select = util.glob_all(select, file.schema_arrow.names)
            batches = file.iter_batches(batch_size=chunk_nrow, columns=select or None)
            # Batches end at row group boundaries if there are dictionary
            # columns, e.g. Polars enums, combine them to chunk_nrow rows.
            pending = []
            for batch in itertools.chain(batches, [None]):
                if batch is not None:
                    pending.append(batch)
                    if sum(x.num_rows for x in pending) < chunk_nrow:
                        continue
                if not pending:
                    break
                table = pa.Table.from_batches(pending)
                pending = table.slice(chunk_nrow).to_batches()
                columns = dict(zip(table.column_names, table.slice(0, chunk_nrow).columns))
                # As util.release_arrow_memory, but the batches are read before
                # the loop body could count them. Chunks are meant to be large.
                del batch, table
                chunk = [cls._from_arrow_columns(columns, dtypes=dtypes, timezone=timezone)]
                pa.default_memory_pool().release_unused()
                # Don't keep a reference across yield, so that the chunk can
                # be freed if the loop body replaces it, e.g. by filtering.
                yield chunk.pop()

    @classmethod
    def read_pickle(cls, path):
        """
        Return a new data frame from Pickle file `path`.

        Will automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        """
        with util.xopen(path, "rb") as f:
            return cls(pickle.load(f))

    def _reconcile_column(self, column):
        if isinstance(column, DataFrameColumn):
            if column.nrow == self.nrow:
                return column
        nrow = self.nrow if self else None
        return DataFrameColumn(column, nrow=nrow)

    @deco.new_from_parallel_generator
    def rename(self, function=None, /, **to_from_pairs):
        """
        Return data frame with columns renamed.

        `function` is an optional function to apply to all column names, e.g.
        ``str.lower``. `to_from_pairs` are applied after `function`, referring
        to columns by their new names.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.rename(listing_id="id")
        >>> data.rename(str.upper)
        """
        names = {x: function(x) if function else x for x in self}
        for fm in to_from_pairs.values():
            if fm not in names.values():
                raise KeyError(fm)
        from_to_pairs = {v: k for k, v in to_from_pairs.items()}
        names = {k: from_to_pairs.get(v, v) for k, v in names.items()}
        if len(set(names.values())) < len(names):
            raise ValueError(f"Duplicate column names after renaming: {util.format_duplicate_renames(names, names.values())}")
        for fm, to in names.items():
            yield to, util.submit(np.ndarray.copy, self[fm])

    @deco.new_from_parallel_generator
    def replace_na(self, **colname_value_pairs):
        """
        Return data frame with missing values replaced.

        In `colname_value_pairs`, missing values in column `colname` are
        replaced with `value`, which can be a scalar or a vector. `value` can
        also be :attr:`dataiter.PREVIOUS` or :attr:`dataiter.NEXT` to replace
        missing values with the previous or next non-missing value, i.e. to
        fill forward or backward, see also :meth:`Vector.replace_na`. If the
        data frame is grouped, these take values only from the same group.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.replace_na(sqft=0)
        >>> data = di.DataFrame(id=[1, 1, 1, 2, 2], value=[1, None, 3, None, 5])
        >>> data.group_by("id").replace_na(value=di.PREVIOUS)
        """
        for colname, column in self.items():
            # Replaced columns are yielded uncopied
            # only to keep their position, values come later.
            if colname in colname_value_pairs:
                yield colname, column
            else:
                yield colname, util.submit(np.ndarray.copy, column)
        groups = self._get_groups(*self._group_colnames) if self._group_colnames else None
        for colname, value in colname_value_pairs.items():
            if groups and (value is dataiter.PREVIOUS or value is dataiter.NEXT):
                yield colname, util.submit(Vector._replace_na_adjacent, self[colname], value, *groups)
            else:
                yield colname, util.submit(Vector.replace_na, self[colname], value)

    def sample(self, n=None):
        """
        Return randomly chosen `n` rows.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.sample(5)
        """
        if n is None:
            n = dataiter.DEFAULT_PEEK_ROWS
        n = min(self.nrow, n)
        # Seed from random so that set_random_seed gives reproducible samples.
        rng = np.random.default_rng(random.getrandbits(64))
        rows = np.sort(rng.choice(self.nrow, n, replace=False))
        return self.slice(rows)

    @deco.new_from_parallel_generator
    def select(self, *colnames):
        """
        Return data frame, keeping only `colnames`.

        `colnames` can include glob patterns, e.g. ``"price_*"``, and functions
        that receive a column as argument and return ``True`` or ``False``,
        e.g. :func:`dataiter.of_type`, both of which give matching columns in
        data frame order. Columns are included only once, which allows
        reordering, e.g. ``select("id", "*")`` moves "id" first.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.select("id", "hood", "zipcode")
        >>> data.select("zipcode", "*")
        >>> data.select("id", di.of_type(np.number))
        """
        for colname in self._match_colnames(colnames):
            yield colname, util.submit(np.ndarray.copy, self[colname])

    @deco.new_from_parallel_generator
    def semi_join(self, other, *by):
        """
        Return rows with matches in `other`.

        `by` are column names, by which to look for matching rows, or tuples of
        column names if the correspoding column name differs between `self` and
        `other`.

        Rows with missing values in `by` never match. Note that for strings,
        missing values are empty strings. If you need those to match, use e.g.
        :meth:`replace_na` before joining.

        >>> # All listings that have reviews
        >>> listings = di.read_csv("data/listings.csv")
        >>> reviews = di.read_csv("data/listings-reviews.csv")
        >>> listings.semi_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        rows = np.flatnonzero(self._get_join_found(other, by1, by2))
        for colname, column in self.items():
            yield colname, util.submit(np.take, column, rows)

    @deco.new_from_parallel_generator
    def slice(self, rows=None, cols=None):
        """
        Return a row-wise and/or column-wise subset of data frame.

        Both `rows` and `cols` should be either integer vectors of the indices
        of the rows or columns to keep or boolean vectors with ``True`` for the
        rows or columns to keep.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.slice(rows=[0, 1, 2])
        >>> data.slice(cols=[0, 1, 2])
        >>> data.slice(rows=[0, 1, 2], cols=[0, 1, 2])
        """
        rows = np.arange(self.nrow) if rows is None else rows
        cols = np.arange(self.ncol) if cols is None else cols
        rows = self._parse_rows(rows)
        cols = self._parse_cols(cols)
        colnames = self.colnames
        for colname in (colnames[x] for x in cols):
            yield colname, util.submit(util.take, self[colname], rows)

    @deco.new_from_parallel_generator
    def slice_off(self, rows=None, cols=None):
        """
        Return a row-wise and/or column-wise negative subset of data frame.

        Both `rows` and `cols` should be either integer vectors of the indices
        of the rows or columns to drop or boolean vectors with ``True`` for the
        rows or columns to drop.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.slice_off(rows=[0, 1, 2])
        >>> data.slice_off(cols=[0, 1, 2])
        >>> data.slice_off(rows=[0, 1, 2], cols=[0, 1, 2])
        """
        rows = [] if rows is None else rows
        cols = [] if cols is None else cols
        rows = self._parse_rows(rows)
        cols = self._parse_cols(cols)
        for i, colname in enumerate(self.colnames):
            if i in cols: continue
            yield colname, util.submit(np.delete, self[colname], rows)

    @deco.new_from_parallel_generator
    def sort(self, **colname_dir_pairs):
        """
        Return rows in sorted order.

        `colname_dir_pairs` defines the sort order by column name with `dir`
        being ``1`` for ascending sort, ``-1`` for descending. Missing values
        are sorted last, regardless of `dir`.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.sort(hood=1, zipcode=1)
        """
        def sort_key(column, dir):
            na = column.is_na()
            if column.is_string():
                column = util.sorted_codes(column)
            elif column.is_object():
                column = column.rank(method="min")
            return np.asarray(column), dir, na

        def combine(keys):
            # Return one key combining integer keys, with missing values last,
            # or None for floats or on overflow. Unlike chained argsorts, one
            # argsort is fast for partly sorted data, e.g. rbinded sorted data.
            combined, size = np.zeros(self.nrow, np.int64), 1
            for key, dir, na in keys:
                if key.dtype.kind not in "biumM" or key.dtype == np.uint64:
                    return None
                key = key.astype(np.int64)
                has_na = bool(na.any())
                valid = key[~na] if has_na else key
                lo, hi = (int(valid.min()), int(valid.max())) if len(valid) else (0, 0)
                n = hi - lo + 1 + has_na
                if size * n >= 2**62:
                    return None
                key = key - lo if dir > 0 else hi - key
                key[na] = n - 1
                combined, size = combined * n + key, size * n
            # Stable sort of 16-bit integers is a radix sort, much faster.
            return combined.astype(np.uint16) if size <= 2**16 else combined

        def chain_keys(key, dir, na):
            yield key, dir
            # Keys are sorted by least significant first,
            # so yielding na after the values takes precedence.
            if na.any(): yield na, 1

        if any(x not in [1, -1] for x in colname_dir_pairs.values()):
            raise ValueError("dir should be 1 or -1")
        # Columns can be encoded in parallel, see _get_groups.
        keys = [util.submit(sort_key, self[x], dir) for x, dir in colname_dir_pairs.items()]
        keys = [util.result(x) for x in keys]
        combined = combine(keys)
        if combined is not None:
            indices = util.argsort(combined)
        else:
            # Chained stable argsorts give the same result as np.lexsort,
            # but are faster, especially for strings.
            indices = None
            for key, dir in itertools.chain.from_iterable(chain_keys(*x) for x in reversed(keys)):
                if indices is not None:
                    key = key[indices]
                order = util.argsort(key, descending=dir < 0)
                indices = order if indices is None else indices[order]
        for colname, column in self.items():
            yield colname, util.submit(util.take, column, indices)

    def split(self, *by):
        """
        Split data frame into groups and return a list of their row indices.

        To get data frames, use :meth:`slice`, e.g. ``[data.slice(x) for x
        in data.split("x")]``.

        >>> data = di.DataFrame(x=[1, 2, 2, 3, 3, 3])
        >>> data.split("x")
        """
        order, starts = self._get_groups(*by)
        return np.split(Vector.fast(order), starts[1:]) if len(starts) > 0 else []

    def _split_join_by(self, *by):
        for x in by:
            if isinstance(x, str) or (isinstance(x, tuple) and len(x) == 2): continue
            raise TypeError(f"Expected column name or tuple of two column names, got {x!r}")
        by1 = [x if isinstance(x, str) else x[0] for x in by]
        by2 = [x if isinstance(x, str) else x[1] for x in by]
        return by1, by2

    def tail(self, n=None):
        """
        Return the last `n` rows.

        If `n` is negative, return all rows except the first ``-n``. If the
        data frame is grouped, do the same for each group, ordered by group.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.tail(5)
        >>> # The two cheapest listings in each neighbourhood
        >>> data.sort(price=-1).group_by("hood").tail(2)
        """
        if n is None:
            n = dataiter.DEFAULT_PEEK_ROWS
        if self._group_colnames:
            rows, positions, sizes = self._get_group_positions()
            return self.slice(rows[positions >= (sizes - n if n >= 0 else -n)])
        n = min(self.nrow, n) if n >= 0 else max(0, self.nrow + n)
        return self.slice(np.arange(self.nrow - n, self.nrow))

    def to_arrow(self):
        """
        Return data frame converted to a ``pyarrow.Table``.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.to_arrow()
        """
        def convert(colname, x):
            # Arrow supports only some units, cast others to a supported one.
            if x.is_datetime() and (unit := np.datetime_data(x.dtype)[0]) not in ["D", "s", "ms", "us", "ns"]:
                x = x.astype("datetime64[D]" if unit in ["Y", "M", "W"] else "datetime64[s]")
            if x.is_timedelta() and np.datetime_data(x.dtype)[0] not in ["s", "ms", "us", "ns"]:
                x = x.astype("timedelta64[s]")
            try:
                return pa.array(np.asarray(x), mask=np.asarray(x.is_na()))
            except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
                raise type(error)(f"Column {colname!r}: {error}") from error
        data = [util.submit(convert, colname, x) for colname, x in self.items()]
        data = [util.result(x) for x in data]
        return pa.table(data, names=self.colnames)

    def to_json(self, **kwargs):
        """
        Return data frame converted to a JSON string.

        `kwargs` are passed to ``json.dump``.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.to_json()[:100]
        """
        return self._to_list_of_plain_dicts().to_json(**kwargs)

    def to_list_of_dicts(self):
        """
        Return data frame converted to a :class:`.ListOfDicts`.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.to_list_of_dicts()
        """
        from dataiter import ListOfDicts
        data = [{} for i in range(self.nrow)]
        for colname in self.colnames:
            for i, value in enumerate(self[colname].tolist()):
                data[i][colname] = value
        return ListOfDicts(data)

    def _to_list_of_plain_dicts(self):
        # Writers only iterate and encode, skip the slow conversion to
        # attribute dicts, which can be half of the time of writing JSON.
        from dataiter import ListOfDicts
        columns = [self[x].tolist() for x in self.colnames]
        return ListOfDicts([dict(zip(self.colnames, row)) for row in zip(*columns)], as_is=True)

    @deco.release_arrow_memory
    def to_pandas(self):
        """
        Return data frame converted to a ``pandas.DataFrame``.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.to_pandas()
        """
        # Arrow can't hold e.g. mixed types, pass objects as is.
        objects = [k for k, v in self.items() if v.is_object()]
        data = self.unselect(*objects).to_arrow().to_pandas(date_as_object=False)
        for colname in objects:
            data[colname] = np.asarray(self[colname])
        return data[self.colnames]

    def to_string(self, *, max_rows=None, max_width=None, truncate_width=None):
        """
        Return data frame as a string formatted for display.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.to_string()
        """
        if not self: return ""
        max_rows = max_rows or dataiter.PRINT_MAX_ROWS
        max_width = max_width or util.get_print_width()
        truncate_width = truncate_width or dataiter.PRINT_TRUNCATE_WIDTH
        n = min(self.nrow, max_rows)
        columns = [util.upad([
            colname,
            column.dtype_label,
            *column[:n].to_strings(quote=False, truncate_width=truncate_width),
        ]) for colname, column in self.items()]
        for column in columns:
            column.insert(2, "─" * wcwidth.width(column[0]))
        width = len(str(max(n - 1, 0)))
        row_numbers = [x.rjust(width) for x in ["", "", "", *map(str, range(n))]]
        # If the length of rows exceeds max_width, split to
        # batches of columns (like R's print.data.frame).
        rows_to_print = []
        while columns:
            batch_rows = [" ".join(x) for x in zip(row_numbers, columns.pop(0))]
            while columns and wcwidth.width(batch_rows[0] + columns[0][0]) + 1 <= max_width:
                batch_rows = [" ".join(x) for x in zip(batch_rows, columns.pop(0))]
            rows_to_print += ["", *batch_rows]
        rows_to_print.append("")
        if max_rows < self.nrow:
            rows_to_print.append(f"... {self.nrow} rows total")
        return "\n".join(rows_to_print)

    @staticmethod
    def _get_unordered_codes(columns):
        # Return columns as numeric or datetime, equal where values are equal,
        # but not in sort order, for hashing, which is faster than sorting.
        columns = [util.submit(lambda x: util.unique_codes(x)[2], x) if x.is_string() else x for x in columns]
        columns = [util.result(x) for x in columns]
        # Arrow can't hash Python objects, rank them as grouping does,
        # which handles unhashable values, e.g. lists.
        return [x.rank(method="min") if x.dtype == np.dtype(object) else x for x in columns]

    @staticmethod
    def _get_unique_rows(columns, nrow):
        # Return indices of first occurrences of unique rows for a list of
        # numeric or datetime columns, combining codes as in _get_codes. When
        # re-encoding, keep rows with codes occurring once, as further columns
        # can't merge them, and continue only with the rest, which is much
        # faster for wide data, where rows are usually unique early on.
        keep = np.zeros(nrow, bool)
        rows = np.arange(nrow)
        codes, size = 0, 1
        for column in columns:
            column = column[rows] if len(rows) < nrow else column
            column, n = DataFrame._encode(column, ordered=False)
            if size * n >= 2**62:
                codes, size = DataFrame._encode(codes, dense=True, ordered=False)
                single = np.bincount(codes)[codes] == 1
                keep[rows[single]] = True
                rows, codes, column = rows[~single], codes[~single], column[~single]
                column, n = DataFrame._encode(column, dense=True, ordered=False)
            codes, size = codes * n + column, size * n
        if size <= 4 * len(codes):
            # Codes small enough to index an array of first occurrences
            # are faster to process that way than via hashing, which is
            # slow especially when most codes are distinct.
            first = np.full(size, len(codes))
            np.minimum.at(first, codes, np.arange(len(codes)))
            is_first = np.zeros(len(codes) + 1, bool)
            is_first[first] = True
            first = np.flatnonzero(is_first[:-1])
        else:
            first = util.dense_codes(codes)[1]
        if len(rows) == nrow:
            return first
        keep[rows[first]] = True
        return np.flatnonzero(keep)

    @deco.new_from_parallel_generator
    def unique(self, *colnames):
        """
        Return unique rows by `colnames`, keeping the first of each.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.unique("hood")
        """
        colnames = colnames or self.colnames
        # Hashing one combined code per row gives first occurrences
        # without slow sorting, especially of strings.
        columns = self._get_unordered_codes([self[x] for x in colnames])
        keep = self._get_unique_rows(columns, self.nrow)
        for colname, column in self.items():
            yield colname, util.submit(np.take, column, keep)

    @deco.new_from_parallel_generator
    def unselect(self, *colnames):
        """
        Return data frame, dropping `colnames`.

        `colnames` can include glob patterns, e.g. ``"price_*"``, and functions
        that receive a column as argument and return ``True`` or ``False``,
        e.g. :func:`dataiter.of_type`.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.unselect("guests", "sqft", "price")
        >>> data.unselect(di.of_type(str))
        """
        colnames = set(self._match_colnames(colnames))
        for colname in self.colnames:
            if colname not in colnames:
                yield colname, util.submit(np.ndarray.copy, self[colname])

    @deco.new_from_parallel_generator
    def update(self, other):
        """
        Return data frame with columns from `other` added.

        >>> data = di.read_csv("data/listings.csv")
        >>> data.update(di.DataFrame(x=1))
        """
        for colname, column in self.items():
            if colname in other: continue
            yield colname, util.submit(np.ndarray.copy, column)
        for colname, column in other.items():
            new = self._reconcile_column(column)
            yield colname, util.submit(np.ndarray.copy, column) if new is column else new

    def _view_rows(self, rows):
        return LazyDataFrame.from_rows(self, rows)

    @deco.release_arrow_memory
    def write_csv(self, path, *, encoding="utf-8", header=True, sep=","):
        """
        Write data frame to CSV file `path`.

        Will automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip.
        """
        data = self.copy()
        for colname, column in data.items():
            if column.is_timedelta():
                # Arrow would write integers with no indication of unit,
                # write as printed instead, e.g. "1 day 04:44:39".
                strings = column.to_strings(quote=False)
                strings[column.is_na()] = strings.na_value
                data[colname] = strings
        table = data.to_arrow()
        # Arrow's CSV writer is single-threaded, write chunks of rows in
        # parallel to buffers and those in order, a batch at a time.
        chunk_size = 20_000
        def write_chunk(start):
            buffer = pa.BufferOutputStream()
            csv.write_csv(table.slice(start, chunk_size), buffer,
                          write_options=csv.WriteOptions(include_header=header and start == 0,
                                                         delimiter=sep,
                                                         quoting_style="needed"))
            return buffer.getvalue()
        starts = range(0, max(table.num_rows, 1), chunk_size)
        util.makedirs_for_file(path)
        with util.xopen(path, "wb") as f:
            for batch in itertools.batched(starts, pa.cpu_count()):
                for chunk in util.get_executor().map(write_chunk, batch):
                    f.write(chunk)

        # XXX: Arrow's WriteOptions doesn't include encoding.
        # If user requested something else than UTF-8, we need to rewrite!
        if codecs.lookup(encoding) != codecs.lookup("utf-8"):
            with util.xopen(path, "rt", encoding="utf-8") as f: text = f.read()
            with util.xopen(path, "wt", encoding=encoding) as f: f.write(text)

    def write_json(self, path, *, encoding="utf-8", **kwargs):
        """
        Write data frame to JSON file `path`.

        Will automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip. `kwargs`
        are passed to ``json.JSONEncoder``.
        """
        return self._to_list_of_plain_dicts().write_json(path, encoding=encoding, **kwargs)

    def write_jsonl(self, path, *, encoding="utf-8", **kwargs):
        """
        Write data frame to JSON Lines file `path`.

        JSON Lines, also known as NDJSON, has one object per line. Will
        automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip. `kwargs`
        are passed to ``json.JSONEncoder``.
        """
        return self._to_list_of_plain_dicts().write_jsonl(path, encoding=encoding, **kwargs)

    def write_npz(self, path, *, compress=False):
        """
        Write data frame to NumPy file `path`.

        While NumPy's NPZ is the most native format with Dataiter, its string
        columns are pickled, which is slow for large data. Parquet is also
        lossless for common data types and much faster with string data, see
        :meth:`write_parquet`.
        """
        util.makedirs_for_file(path)
        # Write the zip ourselves as numpy.savez takes columns as keyword
        # arguments, which clash with its 'file' and 'allow_pickle' arguments,
        # i.e. a data frame with a 'file' or 'allow_pickle' column cannot be saved.
        compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        with zipfile.ZipFile(path, "w", compression=compression, allowZip64=True) as zf, warnings.catch_warnings():
            # StringDType is pickled, which read_npz allows by default.
            message = "Custom dtypes are saved as python objects using the pickle protocol"
            warnings.filterwarnings("ignore", message=message, category=UserWarning)
            for name, column in self.items():
                with zf.open(f"{name}.npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, column, allow_pickle=True)

    @deco.release_arrow_memory
    def write_parquet(self, path, **kwargs):
        """
        Write data frame to Parquet file `path`.

        `kwargs` are passed to ``pyarrow.parquet.write_table``.
        """
        data = self.to_arrow()
        util.makedirs_for_file(path)
        pq.write_table(data, path, **kwargs)

    def write_pickle(self, path):
        """
        Write data frame to Pickle file `path`.

        Will automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip.

        String columns are pickled, which is slow for large data. Parquet is
        also lossless for common data types and much faster with string data,
        see :meth:`write_parquet`.
        """
        util.makedirs_for_file(path)
        with util.xopen(path, "wb") as f:
            out = {k: np.array(v, v.dtype) for k, v in self.items()}
            pickle.dump(out, f, pickle.HIGHEST_PROTOCOL)

class LazyDataFrame(DataFrame):

    # Data frame of rows of a source data frame, with columns taken from the
    # source only upon first access, so that functions given to grouped
    # operations pay only for the columns they use. Columns not yet taken are
    # None in the underlying dict, which keeps keys complete. Instantiate via
    # LazyDataFrame.from_rows.

    ATTRIBUTES = DataFrame.ATTRIBUTES + ["_nrow", "_rows", "_source"]

    def __getitem__(self, key):
        column = super().__getitem__(key)
        if column is None:
            # Materialize column from source.
            column = self._source[key][self._rows]
            dict.__setitem__(self, key, column)
        return column

    def __iter__(self):
        # Overriding makes CPython's dict(self), {**self}, dict.update(x,
        # self), dict.copy(self) etc. go via keys and __getitem__ instead of
        # reading the underlying values directly.
        return super().__iter__()

    @classmethod
    def from_rows(cls, source, rows):
        data = cls()
        dict.update(data, dict.fromkeys(source))
        data._source = source
        data._rows = rows
        data._nrow = (len(range(source.nrow)[rows])
                      if isinstance(rows, slice)
                      else len(rows))
        return data

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        self._take_all()
        return super().items()

    @classmethod
    def _new(cls, *args, **kwargs):
        return DataFrame(*args, **kwargs)

    @property
    def nrow(self):
        if any(x is None for x in dict.values(self)):
            return self._nrow
        return super().nrow

    def pop(self, key, *default):
        if key in self:
            self[key]
        return super().pop(key, *default)

    def popitem(self):
        self._take_all()
        return super().popitem()

    def setdefault(self, key, default=None):
        return self[key] if key in self else super().setdefault(key, default)

    def _peek(self, key, indices):
        # Return elements of column key at indices, read through to source
        # without materializing the column. Unlike __getitem__ and _take_all,
        # this leaves self unchanged, which pays off when needing only a few
        # elements of a column, e.g. one per group.
        column = dict.__getitem__(self, key)
        if column is not None:
            return column[indices]
        rows = (np.arange(*self._rows.indices(self._source.nrow))[indices]
                if isinstance(self._rows, slice) else self._rows[indices])
        if isinstance(self._source, LazyDataFrame):
            return self._source._peek(key, rows)
        return self._source[key][rows]

    def _map(self, key, function):
        # Return function applied to column key, in rows of self, computed
        # without materializing the column: function receives the source column
        # in source order and its result, one element per row, is then taken in
        # rows of self. This pays off when the result is cheaper to reorder
        # than the column, e.g. integer codes of strings. Use only with
        # functions whose result doesn't depend on row order, or only in ways
        # the caller ignores, e.g. labels of value codes.
        column = dict.__getitem__(self, key)
        if column is not None or isinstance(self._source, LazyDataFrame):
            return function(self[key])
        return function(self._source[key])[self._rows]

    def _take_all(self):
        # Materialize all columns not yet taken from source, as __getitem__
        # does for one column, storing them in self. To get only some elements
        # of a column without materializing it, use _peek.
        keys = [k for k, v in dict.items(self) if v is None]
        if not keys: return
        # Via items, a lazy source takes all its columns in parallel.
        source = dict(self._source.items())
        if isinstance(self._rows, slice):
            dict.update(self, {k: source[k][self._rows] for k in keys})
            return
        columns = {k: util.submit(util.take, source[k], self._rows) for k in keys}
        dict.update(self, {k: util.result(v) for k, v in columns.items()})

    def values(self):
        self._take_all()
        return super().values()
