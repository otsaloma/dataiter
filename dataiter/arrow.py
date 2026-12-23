# -*- coding: utf-8 -*-

# Copyright (c) 2026 Osmo Salomaa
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

import contextlib
import dataiter
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dataiter import util
from dataiter import Vector

def column_from_arrow(column, req_dtype, timezone):
    # Return a DataFrameColumn, or a future of one, see util.submit, from
    # pyarrow.ChunkedArray column. See DataFrame.from_arrow for timezone.
    if req_dtype is not None:
        req_dtype = np.dtype(Vector._map_input_dtype(req_dtype))
    if (pa.types.is_dictionary(column.type) and
        not pa.types.is_string(column.type.value_type) and
        not pa.types.is_large_string(column.type.value_type)):
        # Decode e.g. Pandas categoricals of datetimes. Only
        # strings are faster to convert from a dictionary.
        column = column.cast(column.type.value_type)
    if (timezone == "keep" and
        pa.types.is_timestamp(column.type) and
        # Values are stored in UTC, skip the slow no-op conversion.
        column.type.tz not in [None, "UTC", "Etc/UTC", "+00:00"]):
        column = pc.local_timestamp(column)
    if pa.types.is_time(column.type):
        # NumPy has no time of day type, use strings instead
        # of an object column of datetime.time.
        column = times_to_strings(column)
    if (req_dtype is None and
        (pa.types.is_null(column.type) or
         pa.types.is_decimal(column.type))):
        # Arrow types columns with no values as null and NumPy has no
        # decimal type, use float instead of an object column of None
        # or slow decimal.Decimal, as for numbers.
        column = column.cast(pa.float64())
    is_binary = (pa.types.is_binary(column.type) or
                 pa.types.is_large_binary(column.type))
    if is_binary and req_dtype is not None and req_dtype.kind in "iuf":
        # Parse numbers stored as binary, as written by e.g. ClickHouse,
        # as strings to treat blanks as missing.
        column = column.cast(pa.large_string())
    if (req_dtype is None and
        (pa.types.is_list(column.type) or
         pa.types.is_large_list(column.type) or
         pa.types.is_fixed_size_list(column.type))):
        # to_numpy would give NumPy arrays as elements,
        # use lists instead, as DataFrame(...) does.
        column = column.to_pylist()
        return dataiter.DataFrameColumn.fast(np.fromiter(column, object, len(column)), object)
    if req_dtype is None and pa.types.is_map(column.type):
        # Much faster than to_pylist(maps_as_pydicts=...).
        values = [None if x is None else dict(x) for x in column.to_numpy()]
        return dataiter.DataFrameColumn.fast(np.fromiter(values, object, len(values)), object)
    if req_dtype is None and column.type == pa.month_day_nano_interval():
        return intervals_from_arrow(column)
    value_type = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
    if pa.types.is_string(value_type) or pa.types.is_large_string(value_type):
        if req_dtype is None or Vector.fast([], req_dtype).is_string():
            # Pass in a list popped by the worker so the future doesn't
            # hold the Arrow column alive while NumPy allocates strings.
            box = [column]
            return util.submit(lambda: strings_from_arrow(box.pop()).view(dataiter.DataFrameColumn), parallel=len(column) >= 50_000)
        if req_dtype.kind in "iufM" and req_dtype != np.dtype("datetime64"):
            parsed = parse_strings_arrow(column, req_dtype)
            if parsed is None:
                return parse_strings_numpy(column, req_dtype)
            column = parsed
    np_dtype = column.slice(0, 0).to_numpy().dtype
    if req_dtype is None and np_dtype.kind in "iuf":
        box = [column]
        return util.submit(lambda: numbers_from_arrow(box.pop(), np_dtype).view(dataiter.DataFrameColumn), parallel=len(column) >= 50_000)
    na = column.is_null(nan_is_null=True).to_numpy()
    if np_dtype.kind in "biufmM":
        column = numbers_from_arrow(column, np_dtype).view(dataiter.DataFrameColumn)
        if ((req_dtype is None or req_dtype in
             [np.dtype("datetime64"), np.dtype("timedelta64")]) and
            column.dtype.kind in "mM" and
            np.datetime_data(column.dtype)[0] == "ns"):
            # Python's datetime and timedelta don't support nanoseconds,
            # breaking conversions to object, e.g. in dt and tolist.
            # Keep nanoseconds only if explicitly requested.
            column = column.astype(column.dtype.name.replace("ns", "us"))
        if req_dtype is not None and req_dtype != column.dtype:
            with np.errstate(invalid="ignore"):
                # Casting NaN to int warns, but missing values are set below.
                column = dataiter.DataFrameColumn.fast(column, req_dtype)
    else:
        if is_binary and req_dtype is None:
            # Vector.fast assumes object if any element is missing i.e. None.
            column = column.fill_null(b"")
        column = column.to_numpy()
        if req_dtype is None or req_dtype != np.dtype(object):
            # Likely to be strings, but not necessarily.
            # Force type-guessing in Vector.fast.
            column = column.tolist()
        column = dataiter.DataFrameColumn.fast(column, req_dtype)
    return set_missing(column, na)

def intervals_from_arrow(column):
    # NumPy has no interval type and Arrow can't cast intervals to
    # anything, use timedelta instead of an object column of Pandas
    # DateOffset, counting a month as 30 days, as DuckDB does.
    values = (np.iinfo(np.int64).min if x is None else
              (x.months * 30 + x.days) * 86_400_000_000 + x.nanoseconds // 1000
              for x in column.to_pylist())
    return np.fromiter(values, np.int64, len(column)).view("timedelta64[us]").view(dataiter.DataFrameColumn)

def numbers_from_arrow(column, dtype):
    # to_numpy would concatenate chunks into memory allocated by Arrow,
    # which Arrow's pool keeps for reuse after the data frame is freed.
    # Concatenate zero-copy views of chunks with NumPy instead. Avoid
    # non-zero-copy conversions of chunks, which release and wait for
    # the GIL each, slow while strings are converted in parallel.
    if dtype.kind in "iu" and column.null_count > 0:
        dtype = np.dtype(float)
        column = column.cast(pa.float64(), safe=False)
    if pa.types.is_boolean(column.type):
        column = column.cast(pa.uint8())
    if dtype.kind in "mM":
        column = column.cast(pa.int64() if column.type.bit_width == 64 else pa.int32())
    if column.null_count > 0:
        # Missing values other than NaN are set by the caller.
        column = column.fill_null(np.nan if dtype.kind == "f" else 0)
    chunks = [chunk.to_numpy() for chunk in column.chunks]
    return np.concatenate(chunks, out=np.empty(len(column), dtype), casting="unsafe") if chunks else np.empty(0, dtype)

def parse_strings_arrow(column, dtype):
    # Return column parsed, with blanks as nulls, or None if Arrow can't.
    with contextlib.suppress(pa.ArrowInvalid, pa.ArrowNotImplementedError):
        blank = pc.equal(column, "")
        if pc.any(blank).as_py():
            column = pc.if_else(blank, pa.scalar(None, column.type), column)
        column = column.cast(pa.from_numpy_dtype(dtype))
        # Leave years before 1 for NumPy parsing to raise an error.
        if (dtype.kind != "M" or
            np.datetime_data(dtype)[0] == "ns" or
            not pc.any(pc.less(column, pa.scalar("0001-01-01").cast(column.type))).as_py()):
            return column

def parse_strings_numpy(column, dtype):
    # Slower than Arrow, but accepts more, e.g. " 1" and "+1",
    # and names bad values in errors.
    strings = strings_from_arrow(column).view(dataiter.DataFrameColumn)
    if dtype.kind == "M":
        type = "date" if np.datetime_data(dtype)[0] == "D" else "datetime"
        return strings._as_datetime64(dtype, type, "strict")
    na = strings.is_na()
    return set_missing(dataiter.DataFrameColumn.fast(np.where(na, "0", strings), dtype), na)

def set_missing(column, na):
    if na.any():
        if column.dtype != column.na_dtype:
            # Upcast integer to float if needed.
            column = column.astype(column.na_dtype)
        column[na] = column.na_value
    return column

def strings_from_arrow(column):
    # Return a StringDType array from pyarrow.ChunkedArray column of strings,
    # plain or dictionary-encoded. Conversion to StringDType goes via Python
    # objects, which is slow and holds the GIL. For large data, if values
    # repeat, hash in Arrow, which releases the GIL, and convert only unique
    # values. Judge by a sample of evenly spaced blocks, as util.is_repetitive
    # does. For small data, threads and hashing don't pay off.
    if pa.types.is_dictionary(column.type):
        # Already encoded, e.g. Parquet written from Pandas categoricals.
        # Indices can be as small as int8, cast to fit the appended index.
        column = column.unify_dictionaries()
        dictionary = column.chunk(0).dictionary if column.num_chunks else pa.array([], column.type.value_type)
        indices = pa.chunked_array([x.indices for x in column.chunks], column.type.index_type)
        return strings_from_dictionary(dictionary, indices.cast(pa.int32()) if indices.type.bit_width < 32 else indices)
    if len(column) >= 50_000:
        sample = column
        if len(column) > 100_000:
            # Take concatenates all chunks first, which overflows 32-bit string
            # offsets for over 2 GiB of data. Slicing doesn't copy or concatenate.
            starts = np.linspace(0, len(column) - 100, 1000, dtype=int)
            sample = pa.chunked_array([chunk for start in starts for chunk in column.slice(start, 100).chunks])
        if pc.count_distinct(sample).as_py() < 0.5 * len(sample):
            encoded = pc.dictionary_encode(column).combine_chunks()
            if column.nbytes > 100_000_000:
                # Free the Arrow strings before NumPy allocates the output.
                column = sample = None
                pa.default_memory_pool().release_unused()
            return strings_from_dictionary(encoded.dictionary, encoded.indices)
    # Convert in slices, as Python objects of all at once would take several
    # times the memory of the result. Small slices keep memory low also for
    # long strings, e.g. text, and are faster too. Pop chunks as converted to
    # free their memory along the way.
    strings = np.empty(len(column), dataiter.dtypes.string)
    chunks, pos, freed = column.chunks, 0, 0
    del column
    while chunks:
        chunk = chunks.pop(0)
        freed += chunk.nbytes
        for start in range(0, len(chunk), 20_000):
            piece = chunk.slice(start, 20_000).fill_null(dataiter.dtypes.string.na_object)
            strings[pos:pos + len(piece)] = piece.to_numpy(zero_copy_only=False)
            pos += len(piece)
        if freed > 100_000_000:
            # Without nulls, fill_null returns the slice, sharing the chunk.
            chunk = piece = None
            pa.default_memory_pool().release_unused()
            freed = 0
    return strings

def strings_from_dictionary(dictionary, indices):
    # Point nulls to an appended missing value instead of
    # filling them first, which would copy all strings.
    unique = dictionary.to_numpy(zero_copy_only=False).astype(dataiter.dtypes.string)
    unique = np.append(unique, dataiter.dtypes.string.na_object)
    return np.take(unique, indices.fill_null(len(unique) - 1).to_numpy())

def times_to_strings(column):
    digits = {"s": 0, "ms": 3, "us": 6, "ns": 9}[column.type.unit]
    column = column.cast(pa.string())
    # Drop fractional seconds if all are zero. Keep seconds
    # always, so that the format doesn't depend on the data.
    suffix = "." + "0" * digits
    if digits > 0 and pc.all(pc.ends_with(column, suffix)).as_py():
        column = pc.utf8_slice_codeunits(column, 0, -len(suffix))
    return column
