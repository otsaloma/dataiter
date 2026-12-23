# -*- coding: utf-8 -*-

# Copyright (c) 2022 Osmo Salomaa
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

import functools
import itertools
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dataiter import util
from dataiter import Vector

def composite(function):
    @functools.wraps(function)
    def wrapper(x, *args, **kwargs):
        if not isinstance(x, (Vector, str)):
            raise TypeError("Expected Vector or str")
        if (isinstance(x, Vector) and
            x.dtype.kind in "mM" and
            np.datetime_data(x.dtype)[0] == "ns"):
            # Python's datetime and timedelta don't support nanoseconds,
            # for which item() would give ints.
            x = x.astype(x.dtype.name.replace("ns", "us"))
        return function(x, *args, **kwargs)
    return wrapper

@composite
def all(x, *, drop_na=True):
    """
    Return whether all elements of `x` evaluate to ``True``.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    Equivalent to ``numpy.all``, see the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.all.html

    >>> di.all(di.Vector([True, False]))
    >>> di.all(di.Vector([True, True]))
    >>> di.all("x")
    """
    return all_any(x, np.logical_and, True, drop_na)

def all_any(x, function, empty, drop_na):
    # function is np.logical_and or np.logical_or. Replacing missing values
    # with the result for empty input gives the same result as dropping them.
    def all_any_groups(x, starts):
        na = x.is_na()
        y = np.full(len(x), empty)
        y[~na] = x[~na].as_boolean()
        n = np.diff(starts, append=len(x))
        out = np.full(len(starts), empty)
        if n.any():
            out[n > 0] = function.reduceat(y, starts[n > 0])
        if drop_na or not na.any(): return out
        # Without a decisive value, missing values make the result unknown.
        has_na = np.zeros(len(starts), bool)
        has_na[n > 0] = np.logical_or.reduceat(na, starts[n > 0])
        out = out.astype(object)
        out[(out == empty) & has_na] = None
        return out
    return dispatch(all_any_groups, x)

@composite
def any(x, *, drop_na=True):
    """
    Return whether any element of `x` evaluates to ``True``.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    Equivalent to ``numpy.any``, see the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.any.html

    >>> di.any(di.Vector([False, False]))
    >>> di.any(di.Vector([True, False]))
    >>> di.any("x")
    """
    return all_any(x, np.logical_or, False, drop_na)

def check_kind(x, name, kinds):
    if x.dtype.kind not in kinds:
        raise TypeError(f"Can't calculate {name} of {util.format_type(x)}")

# @composite skipped on purpose due to allowing calls with no x given.
def count(x="", *, drop_na=False):
    """
    Return the amount of elements in `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`. Since all columns in a data frame should have the
    same amount of elements (i.e. rows), you can just leave the x argument at
    its default blank string, which will give you that row count.

    >>> di.count(di.Vector([1, 2, 3]))
    >>> di.count()
    """
    def count_groups(x, starts):
        y, starts = handle_na_groups(x, starts, drop_na)
        return np.diff(starts, append=len(y))
    if isinstance(x, str) and not x:
        def aggregate(data, starts):
            return np.diff(starts, append=data.nrow)
        aggregate.group_aware = True
        return aggregate
    if not isinstance(x, (Vector, str)):
        raise TypeError("Expected Vector or str")
    return dispatch(count_groups, x)

@composite
def count_unique(x, *, drop_na=False):
    """
    Return the amount of unique elements in `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.count_unique(di.Vector([1, 2, 2, 3, 3, 3]))
    >>> di.count_unique("x")
    """
    def count_unique_groups(codes, starts, take, weights):
        m = codes.max(initial=0) + 1
        if len(starts) * (m + 5000) <= 100 * len(codes):
            # Counting codes group by group into a table that fits in cache is
            # faster than sorting pairs of group and code, unless the per-group
            # overhead and table size add up, i.e. many groups or many codes.
            ends = np.append(starts[1:], len(codes))
            return np.array([np.count_nonzero(np.bincount(codes[a:b]))
                             for a, b in zip(starts.tolist(), ends.tolist())], np.int64)
        # Sort by code, keeping group order within code, then count changes of
        # group or code. NumPy's stable sort of 16-bit integers is a radix
        # sort, much faster than other sorts or hashing pairs, so sort 16 bits
        # at a time, least significant first.
        order = np.argsort(codes.astype(np.uint16), stable=True)
        for shift in range(16, int(m - 1).bit_length(), 16):
            digit = (codes[order] >> shift).astype(np.uint16)
            order = order[np.argsort(digit, stable=True)]
        n = np.diff(starts, append=len(codes))
        group = np.repeat(np.arange(len(starts)), n)[order]
        codes = codes[order]
        new = np.ones(len(codes), bool)
        new[1:] = (group[1:] != group[:-1]) | (codes[1:] != codes[:-1])
        return np.bincount(group[new], minlength=len(starts))
    return dispatch_codes(count_unique_groups, x, drop_na)

def datetime_as_float(x):
    if not (x.is_datetime() or x.is_timedelta()): return x
    # NaT would otherwise become the smallest int64 as float.
    out = x.as_float()
    out[x.is_na()] = np.nan
    return out

def datetime_from_float(value, x):
    if not (x.is_datetime() or x.is_timedelta()): return value
    # Float conversion loses precision for datetime64[ns],
    # results are exact to only about a microsecond.
    return np.round(np.asarray(value, float)).astype(x.dtype)

def dispatch(function, x):
    # function takes a vector and starts of its groups and returns a value per
    # group. Return a group-aware function for use with DataFrame.aggregate if
    # x is a column name, else the value for x.
    if isinstance(x, str):
        def aggregate(data, starts):
            return function(data[x], starts)
        aggregate.group_aware = True
        return aggregate
    return item(function(x, np.array([0]))[0])

def dispatch_codes(function, x, drop_na, weights=None):
    # Like dispatch, but function takes value codes of x instead of x, starts
    # of their groups, a function returning elements of x at indices of codes
    # and weights, an array or None. For a column, codes are computed in source
    # order and reordered to group order, which is faster than reordering e.g.
    # strings first. With drop_na, missing values get code -1, hashing only the
    # rest. Rows with code -1 are dropped before calling function.
    def get_codes(x):
        na = x.is_na() if drop_na else None
        if na is None or not na.any():
            return value_codes(x)
        codes = np.full(len(x), -1, np.int64)
        codes[~na] = value_codes(x[~na])
        return codes

    def call(codes, take, starts, weights):
        if weights is not None:
            weights = np.asarray(weights.as_float())
            drop = np.isnan(weights)
            if not drop_na and drop.any():
                # Drop whole groups to have their results missing.
                n = np.diff(starts, append=len(weights))
                drop = np.repeat(np.logical_or.reduceat(drop, starts), n)
            codes = np.where(drop | (weights == 0), -1, codes)
        valid = codes >= 0
        if valid.all():
            return function(codes, starts, take, weights)
        kept = np.flatnonzero(valid)
        starts = (np.cumsum(valid) - valid)[starts]
        weights = None if weights is None else weights[kept]
        return function(codes[kept], starts, lambda i: take(kept[i]), weights)

    if isinstance(x, str):
        def aggregate(data, starts):
            take = functools.partial(data._peek, x)
            w = None if weights is None else data[weights]
            return call(data._map(x, get_codes), take, starts, w)
        aggregate.group_aware = True
        return aggregate
    if weights is not None and not isinstance(weights, Vector):
        raise TypeError("Expected Vector for weights")
    return item(call(get_codes(x), x.__getitem__, np.array([0]), weights)[0])

def dispatch_weights(function, x, weights):
    # Like dispatch, but function also takes weights, a vector or None.
    if isinstance(x, str):
        def aggregate(data, starts):
            w = None if weights is None else data[weights]
            return function(data[x], w, starts)
        aggregate.group_aware = True
        return aggregate
    if weights is not None and not isinstance(weights, Vector):
        raise TypeError("Expected Vector for weights")
    return item(function(x, weights, np.array([0]))[0])

def fill_missing(values, found):
    if found.all(): return values
    # Upcast to have missing values, e.g. int to float.
    out = np.full(len(found), values.na_value, values.na_dtype)
    out[found] = values
    return out

def first(x, *, drop_na=False):
    """
    Return the first element of `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.first(di.Vector([1, 2, 3]))
    >>> di.first("x")
    """
    return nth(x, 0, drop_na=drop_na)

def group_starts(group):
    # Return starts of groups, group being contiguous group indices per row.
    change = np.ones(len(group), bool)
    change[1:] = group[1:] != group[:-1]
    return np.flatnonzero(change)

def handle_na_groups(x, starts, drop_na):
    # Return x and starts of its groups, dropping missing values if drop_na.
    # Groups can be left empty, i.e. their start is the next group's start.
    if not drop_na: return x, starts
    valid = x.is_not_na()
    if valid.all(): return x, starts
    nvalid_before = np.cumsum(valid) - valid
    return x[valid], nvalid_before[starts]

def item(x):
    # NumPy returns strings as str, other scalars as NumPy generics.
    return x.item() if isinstance(x, np.generic) else x

def last(x, *, drop_na=False):
    """
    Return the last element of `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.last(di.Vector([1, 2, 3]))
    >>> di.last("x")
    """
    return nth(x, -1, drop_na=drop_na)

@composite
def max(x, *, drop_na=True):
    """
    Return the maximum of elements in `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.max(di.Vector([4, 5, 6]))
    >>> di.max("x")
    """
    return min_max(x, np.maximum, drop_na)

@composite
def mean(x, *, weights=None, drop_na=True):
    """
    Return the arithmetic mean of `x`, optionally weighted by `weights`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`, weighted by column `weights`, if given. If `x` is
    a vector, `weights` should be a vector of the same length.

    With `drop_na`, rows where either `x` or `weights` is missing are dropped.
    If weights sum to zero, the result is NaN.

    Equivalent to ``numpy.mean``, or ``numpy.average`` with `weights`, see
    the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.mean.html
    https://numpy.org/doc/stable/reference/generated/numpy.average.html

    >>> di.mean(di.Vector([1, 2, 10]))
    >>> di.mean(di.Vector([1, 2, 10]), weights=di.Vector([3, 2, 1]))
    >>> di.mean("x")
    >>> di.mean("x", weights="w")
    """
    def mean_groups(x, weights, starts):
        check_kind(x, "mean", "biufmM")
        y = datetime_as_float(x)
        if weights is None:
            valid = y.is_not_na()
            num, den = y, np.broadcast_to(1.0, len(y))
        else:
            valid = y.is_not_na() & weights.is_not_na()
            num, den = np.multiply(y, weights, dtype=float), weights
        if drop_na and not valid.all():
            nvalid_before = np.cumsum(valid) - valid
            num, den, starts = num[valid], den[valid], nvalid_before[starts]
        n = np.diff(starts, append=len(num))
        out = np.full(len(starts), np.nan)
        if n.any():
            # reduceat gives the next element for empty groups, skip them.
            s = starts[n > 0]
            num = np.add.reduceat(num, s, dtype=float)
            den = np.add.reduceat(den, s, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[n > 0] = np.where(den == 0, np.nan, num / den)
        return datetime_from_float(out, x)
    return dispatch_weights(mean_groups, x, weights)

@composite
def median(x, *, weights=None, drop_na=True):
    """
    Return the median of `x`, optionally weighted by `weights`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`, weighted by column `weights`, if given. If `x` is
    a vector, `weights` should be a vector of the same length.

    Equivalent to ``numpy.median``, see the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.median.html With
    `weights`, equivalent to :func:`quantile` with `q` 0.5, see there for
    details.

    >>> di.median(di.Vector([5, 1, 2]))
    >>> di.median(di.Vector([5, 1, 2]), weights=di.Vector([3, 2, 1]))
    >>> di.median("x")
    >>> di.median("x", weights="w")
    """
    if weights is not None:
        function = functools.partial(weighted_quantile_groups, q=0.5, name="median", drop_na=drop_na)
        return dispatch_weights(function, x, weights)
    def median_groups(x, starts):
        check_kind(x, "median", "biufmM")
        y, starts = handle_na_groups(datetime_as_float(x).as_float(), starts, drop_na)
        y = np.asarray(y)
        n = np.diff(starts, append=len(y))
        out = np.full(len(starts), np.nan)
        if len(starts) == 1 or len(y) >= 200 * len(starts):
            # Looping is faster than sorting for one or large groups.
            for i, (a, k) in enumerate(zip(starts.tolist(), n.tolist())):
                if k > 0: out[i] = np.median(y[a:a+k])
            return datetime_from_float(out, x)
        ys = sort_float_groups(y, starts)
        ok = n > 0
        s, k = starts[ok], n[ok]
        # Average the middle values as np.median does.
        values = (ys[s + (k - 1) // 2] + ys[s + k // 2]) / 2
        # Missing values are sorted last, making the result missing.
        values[np.isnan(ys[s + k - 1])] = np.nan
        out[ok] = values
        return datetime_from_float(out, x)
    return dispatch(median_groups, x)

@composite
def min(x, *, drop_na=True):
    """
    Return the minimum of elements in `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.min(di.Vector([4, 5, 6]))
    >>> di.min("x")
    """
    return min_max(x, np.minimum, drop_na)

def min_max(x, function, drop_na):
    # function is np.minimum or np.maximum.
    def min_max_groups(x, starts):
        y, starts = handle_na_groups(x, starts, drop_na)
        n = np.diff(starts, append=len(y))
        nonempty = n > 0
        if not nonempty.any():
            values = y[:0]
        elif y.is_string() or y.is_bytes():
            # reduceat doesn't support strings or bytes, reduce their sorted
            # codes and map back to strings via a row index for each code.
            codes = util.sorted_codes(y)
            rows = np.empty(codes.max() + 1, int)
            rows[codes] = np.arange(len(y))
            values = y[rows[function.reduceat(codes, starts[nonempty])]]
            if not drop_na:
                values[np.logical_or.reduceat(y.is_na(), starts[nonempty])] = y.na_value
        else:
            values = function.reduceat(y, starts[nonempty])
        return fill_missing(values, nonempty)
    return dispatch(min_max_groups, x)

@composite
def mode(x, *, weights=None, drop_na=True):
    """
    Return the most common value in `x`, the first one if tied.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`, weighted by column `weights`, if given. If `x` is
    a vector, `weights` should be a vector of the same length.

    With `weights`, return the value with the largest sum of weights. With
    `drop_na`, rows where either `x` or `weights` is missing are dropped. If
    all weights are zero, the result is missing.

    >>> di.mode(di.Vector([1, 2, 2, 3, 3, 3]))
    >>> di.mode(di.Vector([1, 2, 2]), weights=di.Vector([3, 1, 1]))
    >>> di.mode("x")
    >>> di.mode("x", weights="w")
    """
    def mode_groups(codes, starts, take, weights):
        n = np.diff(starts, append=len(codes))
        found = n > 0
        if found.any():
            group = np.repeat(np.arange(len(starts)), n)
            m = codes.max() + 1
            keys, first, pairs = util.unique_codes(group * m + codes)
            # Unique pairs of group and value are in order of first appearance
            # and thus by group. Pick the most common pair of each group,
            # breaking ties by first appearance, as statistics.mode does.
            count = np.bincount(pairs, weights=weights)
            pair_group = keys // m
            pair_starts = group_starts(pair_group)
            most = np.maximum.reduceat(count, pair_starts)
            most = np.repeat(most, np.diff(pair_starts, append=len(keys)))
            candidates = np.flatnonzero(count == most)
            chosen = candidates[group_starts(pair_group[candidates])]
            values = take(first[chosen])
        else:
            values = take(np.array([], np.int64))
        return fill_missing(values, found)
    return dispatch_codes(mode_groups, x, drop_na, weights)

@composite
def nth(x, index, *, drop_na=False):
    """
    Return the element of `x` at `index` (zero-based).

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.nth(di.Vector([1, 2, 3]), 1)
    >>> di.nth("x", 1)
    """
    def nth_groups(take, starts, length):
        # take is a function returning elements at given indices.
        n = np.diff(starts, append=length)
        i = n + index if index < 0 else np.full(len(n), index)
        found = (i >= 0) & (i < n)
        return fill_missing(take((starts + i)[found]), found)
    if isinstance(x, str):
        def aggregate(data, starts):
            if not drop_na:
                # Take only the needed rows, not the whole column.
                return nth_groups(functools.partial(data._peek, x), starts, data.nrow)
            y, starts = handle_na_groups(data[x], starts, drop_na)
            return nth_groups(y.__getitem__, starts, len(y))
        aggregate.group_aware = True
        return aggregate
    y, starts = handle_na_groups(x, np.array([0]), drop_na)
    return item(nth_groups(y.__getitem__, starts, len(y))[0])

@composite
def prod(x, *, drop_na=True):
    """
    Return the product of `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.prod(di.Vector([1, 2, 3]))
    >>> di.prod("x")
    """
    return sum_prod(x, np.multiply, "product", "biufc", drop_na)

@composite
def quantile(x, q, *, weights=None, drop_na=True):
    """
    Return the `qth` quantile of `x`, optionally weighted by `weights`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`, weighted by column `weights`, if given. If `x` is
    a vector, `weights` should be a vector of the same length.

    Equivalent to ``numpy.quantile``, see the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.quantile.html

    With `weights`, values are placed at the middle of their share of the
    cumulative weight and interpolated linearly, a weighted version of NumPy's
    method "hazen" (R's type 5). With equal weights, the median is the same as
    unweighted, but other quantiles can differ slightly from the unweighted
    default method "linear" (R's type 7). With `drop_na`, rows where either `x`
    or `weights` is missing are dropped. If weights sum to zero, the result is
    NaN.

    >>> di.quantile(di.Vector([1, 5, 6]), 0.5)
    >>> di.quantile(di.Vector([1, 5, 6]), 0.5, weights=di.Vector([3, 2, 1]))
    >>> di.quantile("x", 0.5)
    >>> di.quantile("x", 0.5, weights="w")
    """
    if not 0 <= q <= 1:
        raise ValueError("Quantiles must be in the range [0, 1]")
    if weights is not None:
        function = functools.partial(weighted_quantile_groups, q=q, name="quantile", drop_na=drop_na)
        return dispatch_weights(function, x, weights)
    def quantile_groups(x, starts):
        check_kind(x, "quantile", "biufmM")
        y, starts = handle_na_groups(datetime_as_float(x).as_float(), starts, drop_na)
        y = np.asarray(y)
        n = np.diff(starts, append=len(y))
        out = np.full(len(starts), np.nan)
        if len(starts) == 1 or len(y) >= 500 * len(starts):
            # Looping is faster than sorting for one or large groups,
            # less so than for median, as np.quantile is slower.
            for i, (a, k) in enumerate(zip(starts.tolist(), n.tolist())):
                if k > 0: out[i] = np.quantile(y[a:a+k], q)
            return datetime_from_float(out, x)
        ys = sort_float_groups(y, starts)
        ok = n > 0
        s, k = starts[ok], n[ok]
        virtual = (k - 1) * q
        if isinstance(q, (int, np.integer)):
            # np.quantile takes elements without interpolating for integer q,
            # which differs from interpolating with infinities.
            values = ys[s + virtual]
        else:
            # Interpolate linearly as np.quantile does, including its
            # previous index of -1 and thus gamma at and above the top.
            top = virtual >= k - 1
            previous = np.where(top, -1, np.floor(virtual))
            gamma = virtual - previous
            lo = np.where(top, k - 1, previous).astype(int)
            hi = np.where(top, k - 1, previous + 1).astype(int)
            a, b = ys[s + lo], ys[s + hi]
            diff = b - a
            values = np.where(gamma >= 0.5, b - diff * (1 - gamma), a + diff * gamma)
        # Missing values are sorted last, making the result missing.
        values[np.isnan(ys[s + k - 1])] = np.nan
        out[ok] = values
        return datetime_from_float(out, x)
    return dispatch(quantile_groups, x)

def sort_float_groups(y, starts):
    # Return float array y sorted within groups, NaN last. Sorting groups one
    # at a time is faster than sorting all at once by group and value, unless
    # groups are so small that the loop dominates.
    if len(y) < 20 * len(starts):
        return y[sort_groups(starts, y)]
    y = y.copy()
    bounds = np.append(starts, len(y)).tolist()
    for a, b in zip(bounds[:-1], bounds[1:]):
        y[a:b].sort()
    return y

def sort_groups(starts, *columns):
    # Return indices sorting float columns within groups, NaN last.
    group = np.repeat(np.arange(len(starts)), np.diff(starts, append=len(columns[0])))
    arrays = [group, *(pa.array(x, mask=np.isnan(x)) for x in columns)]
    table = pa.table(arrays, names=list(map(str, range(len(arrays)))))
    keys = [(name, "ascending", "at_end") for name in table.column_names]
    return pc.sort_indices(table, sort_keys=keys).to_numpy()

@composite
def std(x, *, ddof=0, drop_na=True):
    """
    Return the standard deviation of `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    Equivalent to ``numpy.std``, see the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.std.html

    >>> di.std(di.Vector([3, 6, 7]))
    >>> di.std("x")
    """
    if isinstance(x, str):
        f = var(x, ddof=ddof, drop_na=drop_na)
        def aggregate(data, starts):
            check_kind(data[x], "std", "biuf")
            return np.sqrt(f(data, starts))
        aggregate.group_aware = True
        return aggregate
    check_kind(x, "std", "biuf")
    return np.sqrt(var(x, ddof=ddof, drop_na=drop_na)).item()

@composite
def sum(x, *, drop_na=True):
    """
    Return the sum of `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    >>> di.sum(di.Vector([1, 2, 3]))
    >>> di.sum("x")
    """
    return sum_prod(x, np.add, "sum", "biufcm", drop_na)

def sum_prod(x, function, name, kinds, drop_na):
    # function is np.add or np.multiply.
    def sum_prod_groups(x, starts):
        check_kind(x, name, kinds)
        y, starts = handle_na_groups(x, starts, drop_na)
        n = np.diff(starts, append=len(y))
        # Like np.sum and np.prod, promote small integers and booleans to
        # int64, but unlike them, calculate also float32 in float64 for accuracy.
        dtype = float if y.dtype.kind == "f" else np.sum(y[:0]).dtype
        out = np.full(len(starts), function.identity, dtype)
        if n.any():
            # reduceat gives the next element for empty groups, skip them.
            out[n > 0] = function.reduceat(y.astype(dtype, copy=False), starts[n > 0])
        return out
    return dispatch(sum_prod_groups, x)

def value_codes(x):
    # Return integer codes of x, equal for equal values and for all missing values.
    if x.is_object():
        found = {}
        return np.fromiter(map(found.setdefault, x.tolist(), itertools.count()), np.int64, len(x))
    if x.is_integer() and len(x) > 0:
        # Integers with a small range, e.g. IDs, are faster to offset than to
        # hash. The codes aren't dense, but bounded by len(x). Values above
        # int64 wrap around, still differing by their true difference.
        y = np.asarray(x).astype(np.int64, copy=False)
        lo, hi = int(y.min()), int(y.max())
        if hi - lo < len(y):
            return y - lo
    return util.unique_codes(x)[2]

@composite
def var(x, *, ddof=0, drop_na=True):
    """
    Return the variance of `x`.

    If `x` is a string, return a function usable with
    :meth:`.DataFrame.aggregate` and :meth:`.DataFrame.modify` that operates
    group-wise on column `x`.

    Equivalent to ``numpy.var``, see the NumPy documentation for details:
    https://numpy.org/doc/stable/reference/generated/numpy.var.html

    >>> di.var(di.Vector([3, 6, 7]))
    >>> di.var("x")
    """
    def var_groups(x, starts):
        check_kind(x, "var", "biuf")
        y, starts = handle_na_groups(x, starts, drop_na)
        n = np.diff(starts, append=len(y))
        out = np.full(len(starts), np.nan)
        if n.any():
            # reduceat gives the next element for empty groups, skip them.
            s, k = starts[n > 0], n[n > 0]
            mean = np.add.reduceat(y, s, dtype=float) / k
            with np.errstate(divide="ignore", invalid="ignore"):
                out[n > 0] = np.add.reduceat((y - np.repeat(mean, k))**2, s) / (k - ddof)
            out[n <= ddof] = np.nan
        return out
    return dispatch(var_groups, x)

def weighted_quantile_groups(x, w, starts, q, name, drop_na):
    check_kind(x, name, "biufmM")
    y = np.asarray(datetime_as_float(x).as_float())
    w = np.asarray(w.as_float())
    na = np.isnan(y) | np.isnan(w)
    na_groups = np.logical_or.reduceat(na, starts) if not drop_na and na.any() else None
    # Zero weights would still be interpolation points, drop them.
    keep = ~na & (w != 0)
    if not keep.all():
        y, w, starts = y[keep], w[keep], (np.cumsum(keep) - keep)[starts]
    n = np.diff(starts, append=len(y))
    out = np.full(len(starts), np.nan)
    if n.any():
        # Sort ties by weight too, as their order affects interpolation.
        order = sort_groups(starts, y, w)
        y, w = y[order], w[order]
        a = starts[n > 0]
        b = a + n[n > 0] - 1
        # Normalize weights within groups, as large totals of preceding
        # groups would make the positions below imprecise.
        w = w / np.repeat(np.add.reduceat(w, a), n[n > 0])
        # Positions are midpoints of weights on a cumulative scale over all
        # groups, increasing, so that one search finds the target of each.
        cumw = np.cumsum(w)
        position = cumw - w / 2
        before = cumw[a] - w[a]
        target = before + q * (cumw[b] - before)
        hi = np.searchsorted(position, target)
        lo = np.maximum(hi - 1, a)
        hi = np.minimum(hi, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            gamma = np.where(hi > lo, (target - position[lo]) / (position[hi] - position[lo]), 0)
            # Infinities can't be interpolated, not even between equal ones.
            out[n > 0] = np.where(y[lo] == y[hi], y[lo], y[lo] + gamma * (y[hi] - y[lo]))
    if na_groups is not None:
        out[na_groups] = np.nan
    return datetime_from_float(out, x)
