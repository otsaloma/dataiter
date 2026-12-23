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

import datetime
import functools
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import re

from dataiter import deco
from dataiter import dtypes
from dataiter import util
from dataiter import Vector
from numpy.dtypes import StringDType

def _vectorized_datetime(function):
    # Call function with a vector of one for a scalar x.
    @functools.wraps(function)
    def wrapper(x, *args, **kwargs):
        if util.is_scalar(x):
            return function(Vector([x], np.datetime64), *args, **kwargs)[0]
        if not (isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.datetime64)):
            raise TypeError(f"Expected datetime, got {util.format_type(x)}")
        return function(x, *args, **kwargs)
    return wrapper

@_vectorized_datetime
def convert_timezone(x, current, to, *, errors="strict"):
    """
    Return datetime `x` converted from timezone `current` to `to`.

    Datetimes don't carry a timezone, `current` is the one `x` is in, e.g.
    ``"UTC"`` for data read with UTC offsets. Timezones are IANA names, e.g.
    ``"America/New_York"``, and conversions follow their daylight saving time.
    The data type is that of `x`, or seconds if coarser.

    Around daylight saving time transitions, local times can be ambiguous,
    occurring twice as clocks are turned back, or nonexistent, skipped as
    clocks are turned forward. `errors` determines how to handle those in
    `current`: ``"strict"`` to raise ``ValueError``, ``"replace"`` to replace
    them with missing values, ``"earliest"`` or ``"latest"`` to take the first
    or second occurrence of ambiguous times and, for nonexistent times, the
    last time before or the first time after the gap.

    >>> x = dt.new(["2024-11-05T23:00:00"])
    >>> dt.convert_timezone(x, "UTC", "America/New_York")
    """
    if errors not in ["strict", "replace", "earliest", "latest"]:
        raise ValueError(f"Bad {errors=}")
    unit = np.datetime_data(x.dtype)[0]
    if unit not in ["s", "ms", "us", "ns"]:
        x, unit = x.astype("datetime64[s]"), "s"
    def convert_chunk(x, choose):
        y = pa.array(x)
        y = (y.cast(pa.timestamp(unit, "UTC")) if current == "UTC" else
             pc.assume_timezone(y, current, ambiguous=choose, nonexistent=choose))
        if to == "UTC":
            return y.cast(pa.timestamp(unit)).to_numpy(zero_copy_only=False)
        return pc.local_timestamp(y.cast(pa.timestamp(unit, to))).to_numpy(zero_copy_only=False)
    def convert(choose):
        # Arrow's timezone functions are single-threaded.
        with util.release_arrow_memory():
            chunks = np.array_split(np.asarray(x), pa.cpu_count())
            try:
                futures = [util.submit(convert_chunk, chunk, choose) for chunk in chunks]
                return np.concatenate([util.result(f) for f in futures])
            except pa.ArrowInvalid as error:
                raise ValueError(str(error)) from None
    if errors != "replace":
        return Vector.fast(convert("raise" if errors == "strict" else errors), x.dtype)
    # Ambiguous and nonexistent times are the ones
    # for which the earliest and latest choices differ.
    earliest, latest = convert("earliest"), convert("latest")
    return Vector.fast(np.where(earliest == latest, earliest, np.datetime64("NaT", unit)), x.dtype)

def day(x):
    """
    Extract day of the month from datetime `x`.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.day(x)
    """
    return _pull_int_by_day(x, lambda y: (
        y.astype("datetime64[D]") -
        y.astype("datetime64[M]").astype("datetime64[D]")
    ).astype(int) + 1)

def day_of_year(x):
    """
    Extract day of the year from datetime `x`.

    Day of the year is an integer between 1 and 366.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.day_of_year(x)
    """
    return _pull_int_by_day(x, lambda y: (
        y.astype("datetime64[D]") -
        y.astype("datetime64[Y]").astype("datetime64[D]")
    ).astype(int) + 1)

@_vectorized_datetime
def floor(x, unit):
    """
    Round datetime `x` down to the start of `unit`.

    `unit` can be "year", "quarter", "month", "week", "day", "hour", "minute"
    or "second", in singular or plural or abbreviated to any unambiguous
    prefix, e.g. "mo" for month and "min" for minute. Weeks start on Monday, as
    in ISO 8601. The data type of `x` is retained.

    `unit` can also have a multiple, e.g. "15 minutes" for 15-minute bins.
    Multiples are counted from the start of the next larger unit, e.g. "7
    minutes" gives :00, :07, …, :56 within each hour and "2 months" January,
    March, etc. Multiples can't exceed the next larger unit, e.g. "90 minutes"
    is not supported. Multiples of weeks are not supported.

    >>> x = dt.new(["2022-10-15", "2022-11-20"])
    >>> dt.floor(x, "month")
    """
    n, unit = _parse_unit(unit)
    if unit == "week":
        if n > 1:
            raise ValueError(f"Multiples of weeks not supported, got {n}")
        # 1970-01-01 was a Thursday.
        out = x.astype("datetime64[D]")
        out -= ((out.astype(np.int64) + 3) % 7).astype("timedelta64[D]")
        return out.astype(x.dtype).view(Vector)
    # Larger multiples would floor to the start of the next larger unit.
    limit = dict(quarter=4, month=12, day=31, hour=24, minute=60, second=60).get(unit)
    if limit is not None and n > limit:
        raise ValueError(f"Multiples of {unit}s can be at most {limit}, got {n}")
    if unit == "quarter":
        n, unit = 3 * n, "month"
    code = dict(year="Y", month="M", day="D", hour="h", minute="m", second="s")[unit]
    ticks = _ticks(x, code)
    if ticks and (n == 1 or unit != "day"):
        i = np.asarray(x).view(np.int64)
        if limit % n == 0:
            # Epoch starts all larger units too, so if multiples
            # fit those evenly, they can be counted from epoch.
            out = i - i % (n * ticks)
        else:
            i = i // ticks
            out = (i - i % limit % n) * ticks
        out = out.view(x.dtype)
        # NaT is the smallest integer, which the arithmetic doesn't keep.
        out[np.isnat(x)] = np.datetime64("NaT", "ns")
        return out.view(Vector)
    out = x.astype(f"datetime64[{code}]")
    if n > 1:
        # Integer values count from 1970-01-01T00:00:00, the start of all
        # larger units, so the position within the next larger unit is a
        # remainder, except for days of the month and years.
        i = out.astype(np.int64)
        if unit == "year":
            i = i + 1970
        elif unit == "day":
            i = i - out.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
        else:
            i = i % dict(month=12, hour=24, minute=60, second=60)[unit]
        # NaT minus any timedelta remains NaT.
        out -= (i % n).astype(f"timedelta64[{code}]")
    return out.astype(x.dtype).view(Vector)

def from_components(year, month=1, day=1, hour=None, minute=None, second=None, microsecond=None, *, errors="strict"):
    """
    Initialize a date or datetime scalar or vector from components.

    Components can be scalars or vectors, e.g. columns of a data frame. If any
    of `hour`, `minute`, `second` or `microsecond` is given, return datetimes,
    otherwise dates. Missing values in components give missing values. `errors`
    determines how to handle invalid components, e.g. February 30: ``"strict"``
    to raise ``ValueError``, ``"replace"`` to replace them with missing values.

    >>> dt.from_components(2022, 10, 15)
    >>> dt.from_components(2022, 10, 15, 12, 30)
    >>> dt.from_components(di.Vector([2022, 2023]), 6, 30)
    """
    if errors not in ["strict", "replace"]:
        raise ValueError(f"Bad {errors=}")
    time = dict(hour=hour, minute=minute, second=second, microsecond=microsecond)
    components = dict(year=year, month=month, day=day) | {k: v for k, v in time.items() if v is not None}
    if all(map(util.is_scalar, components.values())):
        components = {k: [v] for k, v in components.items()}
        return from_components(**components, errors=errors)[0]
    is_datetime = len(components) > 3
    arrays = np.broadcast_arrays(*[np.asarray(x) for x in components.values()])
    # Only non-integers can be missing or fractional, check those as floats.
    components = {k: x if x.dtype.kind in "iu" else x.astype(float) for k, x in zip(components, arrays)}
    na = np.zeros(len(arrays[0]), bool)
    valid = np.ones_like(na)
    for x in components.values():
        if x.dtype.kind == "f":
            na |= np.isnan(x)
            valid &= x == np.floor(x)
    bad = na | ~valid
    any_bad = bad.any()
    get = lambda k: (np.where(bad, 0, components[k]) if any_bad else components[k]).astype(np.int64, copy=False)
    y, mo, d = map(get, ["year", "month", "day"])
    months = ((y - 1970) * 12 + mo - 1).astype("datetime64[M]")
    out = months.astype("datetime64[D]")
    out += (d - 1).astype("timedelta64[D]")
    # Day past the end of the month overflows to the next month.
    valid &= (mo >= 1) & (mo <= 12) & (d >= 1) & (out.astype("datetime64[M]") == months)
    if is_datetime:
        out = out.astype("datetime64[us]")
        for k, high, us in [("hour", 23, 3_600_000_000),
                            ("minute", 59, 60_000_000),
                            ("second", 59, 1_000_000),
                            ("microsecond", 999_999, 1)]:
            if k in components:
                x = get(k)
                valid &= (x >= 0) & (x <= high)
                out += (x * us).astype("timedelta64[us]")
    invalid = ~na & ~valid
    if errors == "strict" and invalid.any():
        i = np.flatnonzero(invalid)[0]
        example = ", ".join(f"{k}={v[i]:g}" for k, v in components.items())
        raise ValueError(f"Invalid components, e.g. {example}")
    out[na | invalid] = np.datetime64("NaT", "us" if is_datetime else "D")
    return out.view(Vector)

def from_string(x, format, *, errors="strict"):
    """
    Initialize a datetime scalar or vector from `x`.

    `format` uses Python ``strptime`` format codes:
    https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes

    Timestamps with UTC offsets, e.g. parsed with ``%z``, are converted to UTC.
    `errors` determines how to handle strings that can't be parsed:
    ``"strict"`` to raise ``ValueError``, ``"replace"`` to replace them with
    missing values.

    >>> x = di.Vector(["15.10.2022", "32.10.2022"])
    >>> dt.from_string(x, "%d.%m.%Y", errors="replace")
    """
    if errors not in ["strict", "replace"]:
        raise ValueError(f"Bad {errors=}")
    if util.is_scalar(x):
        x = Vector([x], str)
        return from_string(x, format, errors=errors)[0]
    if not (isinstance(x, np.ndarray) and isinstance(x.dtype, StringDType)):
        raise TypeError(f"Expected string, got {util.format_type(x)}")
    if util.is_repetitive(x):
        # Parsing only unique values, e.g. timestamps shared by many rows,
        # is faster than splitting and parsing dates and times of all rows.
        unique, _, codes = util.unique_codes(x)
        return from_string(unique, format, errors=errors)[codes]
    out = _from_string_split(x, format)
    # Parse whole values that didn't split, e.g. due to whitespace that
    # strptime allows, but the regular expression doesn't, or are invalid.
    todo = out.is_na() & (x != dtypes.string.na_object)
    if todo.any():
        unique, _, codes = util.unique_codes(x[todo])
        parsed = _strptime(unique.tolist(), format)
        if errors == "strict" and np.isnat(parsed).any():
            # Raise strptime's error for the first invalid value.
            datetime.datetime.strptime(unique[np.isnat(parsed)][0], format)
        out[todo] = parsed[codes]
    valid = out.is_not_na()
    if valid.any() and (out[valid] == out[valid].as_date()).all():
        out = out.as_date()
    return out

@deco.release_arrow_memory
def _from_string_split(x, format):
    # Split values into hours, minutes, seconds etc. and the rest, which repeat
    # a lot more than whole values, and parse each separately, needing far
    # fewer strptime calls. Hours, minutes, seconds, microseconds and UTC
    # offsets parsed alone are shifts that can be added to the rest. Like
    # strptime, match whitespace in format to any whitespace, other literals
    # exactly, leave values not matching unparsed.
    out = np.full(len(x), np.datetime64("NaT", "us")).view(Vector)
    pattern, rest, time = "", [], []
    matches = re.findall(r"((?:%[^%])+)|(\s+)|(%%|.)", format)
    for i, (directives, space, literal) in enumerate(matches):
        if directives:
            pattern += f"(?P<g{i}>.+?)"
            (time if set(directives[1::2]) <= set("HMSfz")
             else rest).append((f"g{i}", directives))
        else:
            pattern += r"\s+" if space else re.escape(literal.replace("%%", "%"))
    if not time: return out
    chunks = pa.cpu_count() if len(x) >= 10_000 else 1
    matched = util.map_slices(pc.extract_regex, pa.array(np.asarray(x), pa.large_string()), chunks, f"^{pattern}$")
    matched = pa.concat_arrays(matched)
    keep = matched.is_valid().to_numpy(zero_copy_only=False)
    if not keep.any(): return out
    if not keep.all():
        matched = matched.filter(keep)
    def parse(fields, format):
        values = (fields[0] if len(fields) == 1 else
                  pc.binary_join_element_wise(*fields, pa.scalar("|", pa.large_string())))
        encoded = values.dictionary_encode()
        return _strptime(encoded.dictionary.to_pylist(), format)[encoded.indices.to_numpy()]
    # strptime defaults to 1900-01-01 for missing date fields.
    default = np.datetime64("1900-01-01", "us")
    start = parse([matched.field(k) for k, f in rest], "|".join(f for k, f in rest)) if rest else default
    out[keep] = start + sum((parse([matched.field(k)], f) - default for k, f in time), np.timedelta64(0, "us"))
    return out

def hour(x):
    """
    Extract hour from datetime `x`.

    >>> x = dt.new(["2022-10-15T12:34:56"])
    >>> dt.hour(x)
    """
    return _pull_int(x, lambda y: _since_epoch(y, "h") % 24)

@_vectorized_datetime
def isoformat(x):
    """
    Return datetime `x` as a string in ISO 8601 format.

    For dates, return `YYYY-MM-DD`, for datetimes `YYYY-MM-DDTHH:MM:SS`. If any
    element has fractional seconds, all elements get them with as many digits
    as needed to show all exactly, e.g. `.500` for milliseconds.

    >>> x = dt.new([dt.today()])
    >>> dt.isoformat(x)
    >>> y = dt.new([dt.now()])
    >>> dt.isoformat(y)
    """
    na = np.isnat(x)
    unit = "D"
    if np.datetime_data(x.dtype)[0] not in ["Y", "M", "W", "D"]:
        values = x[~na]
        unit = next(u for u in ["s", "ms", "us", "ns"]
                    if np.all(values.astype(f"datetime64[{u}]") == values))
    if util.is_repetitive(x):
        # Formatting only unique values is faster if values repeat.
        unique, _, codes = util.unique_codes(x)
        out = Vector.fast(unique.astype(f"datetime64[{unit}]"), dtypes.string)[codes]
    else:
        out = Vector.fast(x.astype(f"datetime64[{unit}]"), dtypes.string)
    out[na] = dtypes.string.na_object
    return out

def _iso_thursday(x):
    # ISO week and year are those of the Thursday of the same Monday-start week.
    x = x.astype("datetime64[D]")
    return x - ((x.astype(int) + 3) % 7).astype("timedelta64[D]") + np.timedelta64(3, "D")

def isoweek(x):
    """
    Extract ISO 8601 week from datetime `x`.

    Days around New Year can belong to a week of the previous or the next year,
    use :func:`isoyear` instead of :func:`year` to pair with the week.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.isoweek(x)
    """
    def f(y):
        thursday = _iso_thursday(y)
        return (thursday - thursday.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) // 7 + 1
    return _pull_int_by_day(x, f)

def isoweekday(x):
    """
    Extract day of the week from datetime `x`.

    Day of the week is an integer between 1 and 7, where 1 is Monday and 7 is
    Sunday.

    See also: :func:`weekday`

    >>> x = dt.new(["2022-10-15"])
    >>> dt.isoweekday(x)
    """
    return weekday(x) + 1

def isoyear(x):
    """
    Extract ISO 8601 week-numbering year from datetime `x`.

    This is the year that :func:`isoweek` belongs to, which differs from
    :func:`year` for some days around New Year.

    >>> x = dt.new(["2019-12-30"])
    >>> dt.year(x)
    >>> dt.isoyear(x)
    """
    return _pull_int_by_day(x, lambda y: _iso_thursday(y).astype("datetime64[Y]").astype(int) + 1970)

def microsecond(x):
    """
    Extract microsecond from datetime `x`.

    >>> x = dt.new(["2022-10-15T12:34:56.789"])
    >>> dt.microsecond(x)
    """
    return _pull_int(x, lambda y: _since_epoch(y, "us") % 1_000_000)

def minute(x):
    """
    Extract minute from datetime `x`.

    >>> x = dt.new(["2022-10-15T12:34:56"])
    >>> dt.minute(x)
    """
    return _pull_int(x, lambda y: _since_epoch(y, "m") % 60)

def month(x):
    """
    Extract month from datetime `x`.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.month(x)
    """
    return _pull_int_by_day(x, lambda y: y.astype("datetime64[M]").astype(int) % 12 + 1)

def new(x):
    """
    Initialize a datetime scalar or vector from `x`.

    >>> dt.new("2022-10-15")
    >>> dt.new("2022-10-15T12:00:00")
    >>> dt.new(["2022-10-15"])
    >>> dt.new(["2022-10-15T12:00:00"])
    """
    if util.is_scalar(x):
        return np.datetime64(x)
    return Vector.fast(map(np.datetime64, x), np.datetime64)

def now():
    """
    Return the current local datetime.

    >>> dt.now()
    """
    return np.datetime64(datetime.datetime.now())

def _parse_unit(unit):
    # Return multiple and full name of unit, e.g. (15, "minute") for "15min".
    match = re.fullmatch(r"(\d*) *([a-z]*)", unit)
    n, name = (int(match.group(1) or 1), match.group(2)) if match else (0, "")
    units = ["year", "quarter", "month", "week", "day", "hour", "minute", "second"]
    found = [x for x in units if f"{x}s".startswith(name)] if name else []
    if len(found) > 1:
        raise ValueError(f"Ambiguous {unit=}, could be {' or '.join(found)}")
    if not found or n < 1:
        raise ValueError(f"Bad {unit=}")
    return n, found[0]

@_vectorized_datetime
def _pull_int(x, function):
    na = np.isnat(x)
    if len(x) > 0 and not na.any():
        return function(np.asarray(x)).view(Vector)
    out = np.full_like(x, np.nan, float)
    out = out.view(Vector)
    if na.all(): return out
    out[~na] = function(np.asarray(x[~na]))
    return out

def _pull_int_by_day(x, function):
    # Calendar components depend only on the day, so compute them once per
    # day in range and look up, much faster than NumPy's unit casts for all.
    def f(y):
        days = _since_epoch(y, "D")
        lo, hi = days.min(), days.max()
        if hi - lo > len(days): return function(y)
        return function(np.arange(lo, hi + 1).astype("datetime64[D]"))[days - lo]
    return _pull_int(x, f)

@_vectorized_datetime
def _pull_str(x, function):
    out = np.full_like(x, dtypes.string.na_object, dtypes.string)
    out = out.view(Vector)
    na = np.isnat(x)
    if na.all(): return out
    # Hashing is faster than np.unique, which sorts.
    y = x[~na]
    unique, _, codes = util.unique_codes(y)
    f = np.vectorize(function, otypes=[dtypes.string])
    out[~na] = f(_to_object(unique))[codes]
    return out

def quarter(x):
    """
    Extract quarter from datetime `x`.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.quarter(x)
    """
    y = np.ceil(month(x) / 3)
    return y if np.isnan(y).any() else y.astype(int)

@_vectorized_datetime
def replace(x, year=None, month=None, day=None, hour=None, minute=None, second=None, microsecond=None, *, errors="strict"):
    """
    Return datetime `x` with given components replaced.

    `errors` determines how to handle invalid results, e.g. February 29 in a
    non-leap year: ``"strict"`` to raise ``ValueError``, ``"replace"`` to
    replace them with missing values.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.replace(x, month=1, day=1)
    """
    given = dict(year=year, month=month, day=day, hour=hour, minute=minute, second=second, microsecond=microsecond)
    given = {k: v for k, v in given.items() if v is not None}
    keys = ["year", "month", "day"]
    is_date = np.datetime_data(x.dtype)[0] in ["Y", "M", "W", "D"]
    if not is_date:
        keys += ["hour", "minute", "second", "microsecond"]
    # Arguments shadow the component functions of the same names.
    components = {k: globals()[k](x) for k in keys} | given
    # Keep shape and missing values of x even if all components are given.
    components["year"] = np.where(np.isnat(x), np.nan, components["year"])
    out = from_components(**components, errors=errors)
    return out if is_date and len(components) > 3 else out.astype(x.dtype)

def second(x):
    """
    Extract second from datetime `x`.

    >>> x = dt.new(["2022-10-15T12:34:56"])
    >>> dt.second(x)
    """
    return _pull_int(x, lambda y: _since_epoch(y, "s") % 60)

def sequence(start, stop, unit):
    """
    Return a vector of dates or datetimes from `start` to `stop`, inclusive.

    `unit` is the step: "year", "quarter", "month", "week", "day", "hour",
    "minute" or "second", in singular or plural or abbreviated to any
    unambiguous prefix, e.g. "mo" for month and "min" for minute, and can have
    a multiple, e.g. "15 minutes". Steps of years, quarters and months keep the
    day of month of `start`, limited to the last day of shorter months. The
    data type is that of `start`, or finer if needed for `unit`.

    >>> dt.sequence(dt.new("2026-10-19"), dt.new("2026-10-25"), "day")
    """
    steps = dict(year=(12, "M"), quarter=(3, "M"), month=(1, "M"), week=(7, "D"), day=(1, "D"), hour=(1, "h"), minute=(1, "m"), second=(1, "s"))
    multiple, unit = _parse_unit(unit)
    n, code = steps[unit]
    n *= multiple
    start, stop = np.datetime64(start), np.datetime64(stop)
    dtype = np.promote_types(start.dtype, np.dtype(f"datetime64[{code}]"))
    if code == "M":
        x = start.astype(np.promote_types(dtype, np.dtype("datetime64[D]")))
        day = x.astype("datetime64[D]")
        first = day.astype("datetime64[M]")
        months = np.arange(first, stop.astype("datetime64[M]") + np.timedelta64(1, "M"), np.timedelta64(n, "M"))
        last = (months + np.timedelta64(1, "M")).astype("datetime64[D]") - np.timedelta64(1, "D")
        out = np.minimum(months.astype("datetime64[D]") + (day - first.astype("datetime64[D]")), last) + (x - day)
    else:
        step = np.timedelta64(n, code)
        out = np.arange(start.astype(dtype), stop.astype(dtype) + step, step)
    out = out.astype(dtype)
    return out[out <= stop].view(Vector)

def _since_epoch(x, code):
    # Return integer count of unit code since 1970-01-01T00:00:00.
    # Integer division is much faster than NumPy's datetime unit cast.
    ticks = _ticks(x, code)
    if ticks:
        return np.asarray(x).view(np.int64) // ticks
    return x.astype(f"datetime64[{code}]").astype(np.int64)

def _strptime(x, format):
    # Return list of strings x parsed as datetime64[us], NaT if invalid.
    def parse(x):
        try:
            y = datetime.datetime.strptime(x, format)
        except ValueError:
            return None
        if y.tzinfo is not None:
            y = y.astimezone(datetime.UTC).replace(tzinfo=None)
        return y
    return np.array([parse(x) for x in x], object).astype("datetime64[us]")

def _ticks(x, code):
    # Return how many units of x make one unit code, zero if not whole.
    unit, count = np.datetime_data(x.dtype)
    fixed = ["D", "h", "m", "s", "ms", "us", "ns"]
    if unit not in fixed or code not in fixed or count != 1: return 0
    return int(np.timedelta64(1, code) // np.timedelta64(1, unit))

def to_string(x, format):
    """
    Format datetime `x` as string.

    `format` uses Python ``strftime`` format codes:
    https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes

    >>> x = dt.new(["2022-10-15"])
    >>> dt.to_string(x, "%d.%m.%Y")
    """
    # Floor to the finest unit used in format to reduce the amount
    # of unique values to format, e.g. to months for "%Y-%m".
    units = dict(year="CYy", month="Bbhm", day="ADFGUVWadegjuwx", hour="HIklp", minute="MR", second="STXcrs")
    codes = re.findall(r"%[-_0^#]?(.)", format.replace("%%", ""))
    if all(any(code in chars for chars in units.values()) for code in codes):
        found = [unit for unit, chars in units.items() if any(code in chars for code in codes)]
        x = floor(x, found[-1] if found else "year")
    return _pull_str(x, lambda x: x.strftime(format))

def _to_object(x):
    # Python's datetime doesn't support nanoseconds,
    # for which astype(object) would give ints.
    if np.datetime_data(x.dtype)[0] == "ns":
        x = x.astype("datetime64[us]")
    return x.astype(object)

def today():
    """
    Return the current local date.

    >>> dt.today()
    """
    return np.datetime64(datetime.date.today())

def total_seconds(x):
    """
    Return timedelta `x` as a float amount of seconds.

    The result doesn't depend on the unit of `x`. Divide by e.g. 3600 or 86400
    to get hours or days. Missing values are returned as NaN.

    >>> x = dt.new(["2022-10-15T12:00:00"]) - dt.new(["2022-10-14T00:00:00"])
    >>> dt.total_seconds(x)
    >>> dt.total_seconds(x) / 86400
    """
    if util.is_scalar(x):
        x = Vector([x], np.timedelta64)
        return total_seconds(x)[0]
    if not (isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.timedelta64)):
        raise TypeError(f"Expected timedelta, got {util.format_type(x)}")
    return (x / np.timedelta64(1, "s")).view(Vector)

def weekday(x):
    """
    Extract day of the week from datetime `x`.

    Day of the week is an integer between 0 and 6, where 0 is Monday and 6 is
    Sunday.

    See also: :func:`isoweekday`

    >>> x = dt.new(["2022-10-15"])
    >>> dt.weekday(x)
    """
    # 1970-01-01 was a Thursday.
    return _pull_int(x, lambda y: (_since_epoch(y, "D") + 3) % 7)

def year(x):
    """
    Extract year from datetime `x`.

    >>> x = dt.new(["2022-10-15"])
    >>> dt.year(x)
    """
    return _pull_int_by_day(x, lambda y: y.astype("datetime64[Y]").astype(int) + 1970)
