# -*- coding: utf-8 -*-

# Copyright (c) 2020 Osmo Salomaa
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

import bz2
import codecs
import contextlib
import dataiter
import datetime
import fnmatch
import functools
import gc
import gzip
import itertools
import json
import lzma
import math
import numpy as np
import os
import pyarrow as pa
import pyarrow.compute as pc
import shutil
import string
import sys
import wcwidth

from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

class Sentinel:
    def __init__(self, name):
        self.name = name
    def __repr__(self):
        return f"dataiter.{self.name}"

def argsort(x, *, descending=False):
    # Return np.argsort(x, stable=True), for large numeric data faster by
    # sorting slices in parallel threads and then all at once: NumPy's
    # stable sort detects the sorted slices as runs and only merges them.
    # 8- and 16-bit integers get a radix sort. Strings get our own radix sort,
    # which for small data doesn't pay off its overhead, e.g. Arrow conversion.
    if x.dtype.kind == "T" and len(x) >= 10_000 and not descending:
        return argsort_strings(x)[0]
    if (len(x) < 50_000 or
        pa.cpu_count() == 1 or
        x.dtype.kind not in "iufmM" or
        x.dtype.kind in "iu" and x.dtype.itemsize <= 2):
        return np.argsort(x, stable=True, descending=descending)
    bounds = np.linspace(0, len(x), pa.cpu_count() + 1).astype(np.int64)
    indices = np.empty(len(x), np.int64)
    def sort_chunk(lo, hi):
        indices[lo:hi] = np.argsort(x[lo:hi], stable=True, descending=descending) + lo
    futures = [submit(sort_chunk, lo, hi, parallel=True)
               for lo, hi in zip(bounds[:-1], bounds[1:])]
    for f in futures:
        result(f)
    return indices[np.argsort(x[indices], stable=True, descending=descending)]

def argsort_strings(x):
    # Return np.argsort(x, stable=True) and sorted_codes(x) for StringDType x,
    # faster by an MSD radix sort on the UTF-8 bytes of the strings. NumPy
    # sorts StringDType with a generic comparison sort, unpacking both strings
    # for each of the ~n log n comparisons, slow for many unique strings.
    # Bytewise UTF-8 order equals code point order, which is NumPy's order,
    # so the result is identical. Missing values in StringDType(na_object="")
    # are "" in Arrow.
    #
    # Each round builds one uint64 key per row from the next k bytes of the
    # string and sorts rows by it with argsort, which is stable and parallel.
    # Rows tied with a neighbor, whose strings continue past those k bytes, go
    # on to the next round, until no ties remain. Stability of each round
    # traces the order of rows still tied back to input order. Rows with equal
    # keys whose strings end within those k bytes are equal strings, which
    # gives codes directly, without hashing.
    #
    # Getting bytes of strings via np.strings is slow, Arrow's large_string
    # gives them as one contiguous buffer with int64 offsets. Read both buffers
    # zero-copy and release Arrow memory once the rounds finish.
    n = len(x)
    idx_dtype = np.int32 if n < 2**31 else np.int64
    with release_arrow_memory():
        array = pa.array(np.asarray(x), pa.large_string())
        offsets = np.frombuffer(array.buffers()[1], np.int64)[:n + 1]
        buf = array.buffers()[2]
        data = np.frombuffer(buf, np.uint8) if buf is not None and len(buf) else np.zeros(1, np.uint8)
        data_len = len(data)
        max_idx = data_len - 1

        def fill_keys_chunk(rows_c, classes_c, pos, k, out_c):
            # Pack the k bytes of strings at rows_c from byte pos on as a
            # big-endian integer, zeros past the end of the string, followed by
            # a byte of remaining bytes, capped at k + 1. That last byte sorts
            # a string ending within the k bytes before longer ones ("ab"
            # before "abc"), distinguishes padding from real NULs ("ab" vs.
            # "ab\0") and tells which strings continue to the next round (k + 1).
            # Fill in cache-sized blocks with in-place shifts to keep peak
            # memory small.
            for a in range(0, len(rows_c), 65_536):
                b = a + 65_536
                r = rows_c[a:b]
                start = offsets[r] + pos
                rem = offsets[r + 1] - start
                keys = classes_c[a:b].astype(np.uint64) if classes_c is not None else np.zeros(len(r), np.uint64)
                near_end = int(start.max()) + k > data_len
                for j in range(k):
                    idx = start + j
                    if near_end:
                        np.minimum(idx, max_idx, out=idx)
                    byte = data[idx]
                    byte[rem <= j] = 0
                    keys <<= np.uint64(8)
                    keys |= byte
                keys <<= np.uint64(8)
                np.clip(rem, 0, k + 1, out=rem)
                keys |= rem.astype(np.uint64)
                out_c[a:b] = keys

        def build_keys_parallel(rows, classes, pos, k):
            # Gathering from data is random memory access, which dominates the
            # time of a round and parallelizes well, as NumPy releases the GIL.
            keys = np.empty(len(rows), np.uint64)
            chunks = min(pa.cpu_count(), len(rows) // 65_536)
            if chunks < 2:
                fill_keys_chunk(rows, classes, pos, k, keys)
                return keys
            bounds = np.linspace(0, len(rows), chunks + 1).astype(np.int64)
            futures = [submit(fill_keys_chunk,
                              rows[lo:hi],
                              None if classes is None else classes[lo:hi],
                              pos, k, keys[lo:hi],
                              parallel=True)
                       for lo, hi in zip(bounds[:-1], bounds[1:])]
            for f in futures:
                result(f)
            return keys

        def sort_within_classes(rows, keys, classes):
            # In rounds 2+, rows are already ordered by classes, so snapping
            # chunk boundaries to class transitions lets threads sort chunks
            # independently without a global merge.
            chunks = min(pa.cpu_count(), len(keys) // 50_000)
            if chunks < 2:
                if not (keys[1:] < keys[:-1]).any():
                    return rows, keys, False
                o = np.argsort(keys, stable=True)
                return rows[o], keys[o], True
            raw = np.linspace(0, len(keys), chunks + 1).astype(np.int64)
            bounds = [0]
            for b in raw[1:-1]:
                snapped = int(np.searchsorted(classes, classes[b], side="left"))
                if snapped > bounds[-1]:
                    bounds.append(snapped)
            if bounds[-1] < len(keys):
                bounds.append(len(keys))
            if len(bounds) == 2:
                if not (keys[1:] < keys[:-1]).any():
                    return rows, keys, False
                o = argsort(keys)
                return rows[o], keys[o], True
            def sort_slice(lo, hi):
                k_s = keys[lo:hi]
                if not (k_s[1:] < k_s[:-1]).any():
                    return False
                o = argsort(k_s) if hi - lo > len(keys) // 2 else np.argsort(k_s, stable=True)
                rows[lo:hi] = rows[lo:hi][o]
                keys[lo:hi] = k_s[o]
                return True
            futures = [submit(sort_slice, lo, hi, parallel=True)
                       for lo, hi in zip(bounds[:-1], bounds[1:])]
            changed = any([result(f) for f in futures])
            return rows, keys, changed

        # Rows still tied, positions of those rows in order, which are
        # contiguous per tie class, the dense tie class of each and the byte
        # position the strings are tied up to. Whether the string at each
        # position in order equals the previous one, set as ties resolve.
        order = np.arange(n, dtype=idx_dtype)
        same = np.zeros(n, bool)
        rows, slots, classes, pos = order.copy(), order.copy(), None, 0
        while len(rows):
            if classes is None:
                # uint64 is the widest integer NumPy sorts natively, holding 7
                # bytes of the string and the byte of remaining bytes.
                k = 7
                keys = build_keys_parallel(rows, None, pos, k)
                o = argsort(keys).astype(idx_dtype, copy=False)
                rows, keys = rows[o], keys[o]
                del o
                order[slots] = rows
            else:
                # Pack the tie class into the high bits so that one sort of one
                # key orders rows both by class and within. Reserve at least
                # one bit for classes, as shifting uint64 by 64 is undefined.
                k = (64 - max(int(classes[-1]).bit_length(), 1)) // 8 - 1
                keys = build_keys_parallel(rows, classes, pos, k)
                rows, keys, changed = sort_within_classes(rows, keys, classes)
                if changed:
                    order[slots] = rows
            change = np.ones(len(keys), bool)
            np.not_equal(keys[1:], keys[:-1], out=change[1:])
            more = (keys & np.uint64(0xFF)) > np.uint64(k)
            del keys
            same[slots] = ~change & ~more
            tied = np.zeros(len(change), bool)
            tied[1:] = ~change[1:]
            tied[:-1] |= ~change[1:]
            keep = tied & more
            del tied, more
            rows, slots = rows[keep], slots[keep]
            classes = np.cumsum(change[keep], dtype=idx_dtype) - 1 if len(rows) else None
            del change, keep
            pos += k
        offsets = buf = data = array = None
    codes = np.empty(n, np.int64)
    codes[order] = np.cumsum(~same) - 1
    return order.astype(np.int64, copy=False), codes

def dense_codes(x):
    # Return dense codes of elements of x, in no particular order, and indices
    # of first occurrences in ascending order. For mostly unique integers, e.g.
    # combined codes of multiple columns, sorting is faster than hashing, which
    # builds a hash table, slow and taking several times the memory of x.
    if x.dtype.kind not in "iu" or is_repetitive(x):
        unique, first, codes = unique_codes(x)
        return codes, first
    order = argsort(x)
    y = x[order]
    change = np.ones(len(x), bool)
    np.not_equal(y[1:], y[:-1], out=change[1:])
    codes = np.empty(len(x), np.int64)
    codes[order] = np.cumsum(change) - 1
    # The sort is stable, so the first of each run is the first occurrence.
    first = np.zeros(len(x), bool)
    first[order[change]] = True
    return codes, np.flatnonzero(first)

def format_alias_doc(alias, target):
    return (f"{target.__doc__}\n\n{' '*8}"
            f".. note:: :func:`{alias.__name__}` is a convenience "
            f"alias for :meth:`{target.__qualname__}`.")

def format_floats(seq, ksep=None):
    precision = dataiter.PRINT_FLOAT_PRECISION
    if any(0 < abs(x) < 1/10**precision or
           10**16 - 1 < abs(x) < math.inf for x in seq):
        # Format tiny and huge numbers in scientific notation, using NumPy's
        # array printing, which gives all the most decimals any value needs.
        # Options are explicit to not depend on np.set_printoptions.
        text = np.array2string(np.asarray(seq, float),
                               max_line_width=sys.maxsize,
                               precision=precision,
                               suppress_small=False,
                               separator=",",
                               threshold=sys.maxsize,
                               sign="-",
                               floatmode="maxprec",
                               legacy=False)

        return [x.strip().replace(".e", "e") for x in text[1:-1].split(",")]
    if ksep is None:
        ksep = dataiter.PRINT_THOUSAND_SEPARATOR
    # Like R, use for all the most decimals that any value needs
    # to show its significant digits, without trailing zeros.
    def count_decimals(x):
        mantissa, exponent = f"{x:.{precision - 1}e}".split("e")
        return len(mantissa.lstrip("-").rstrip("0").replace(".", "")) - 1 - int(exponent)
    decimals = max((count_decimals(x) for x in seq if x != 0 and math.isfinite(x)), default=0)
    decimals = min(precision, max(0, decimals))
    return [f"{x:,.{decimals}f}".replace(",", ksep) for x in seq]

def format_timedeltas(x):
    # Format as e.g. "1 day 04:44:39.5", with fractions of seconds
    # as precise as needed for all values, and only days if whole.
    na = np.isnat(x)
    unit = "ns" if np.datetime_data(x.dtype)[0] == "ns" else "us"
    second = 10**9 if unit == "ns" else 10**6
    values = x.astype(f"timedelta64[{unit}]").astype(np.int64).tolist()
    valid = [v for v, n in zip(values, na) if not n]
    whole_days = all(v % (86400 * second) == 0 for v in valid)
    digits = 0
    while any(v % (second // 10**digits) for v in valid):
        digits += 3
    def format(value):
        sign = "-" if value < 0 else ""
        seconds, fraction = divmod(abs(value), second)
        days, seconds = divmod(seconds, 86400)
        day_part = f"{days} day{'' if days == 1 else 's'}"
        if whole_days:
            return sign + day_part
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        clock = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        if digits > 0:
            clock += "." + f"{fraction:0{len(str(second)) - 1}d}"[:digits]
        return sign + (f"{day_part} {clock}" if days else clock)
    return ["NaT" if n else format(v) for v, n in zip(values, na)]

@contextlib.contextmanager
def gc_paused():
    # Python's cyclic garbage collector rescans the growing heap while millions
    # of dicts and lists are created, e.g. parsing JSON, which makes that several
    # times slower. Such data has no reference cycles for it to collect.
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()

def generate_colnames(n):
    return list(itertools.islice(yield_colnames(), n))

@functools.cache
def get_executor():
    # Size like Arrow's thread pool, which users can limit with environment
    # variables OMP_NUM_THREADS and OMP_THREAD_LIMIT or pa.set_cpu_count.
    return ThreadPoolExecutor(pa.cpu_count(), thread_name_prefix="dataiter")

# Threads don't survive fork, a child needs its own executor.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=get_executor.cache_clear)

def get_print_width():
    return shutil.get_terminal_size((dataiter.PRINT_MAX_WIDTH, 24))[0] - 1

def glob(pattern, names):
    # Exact names take precedence, so that names containing
    # glob special characters can still be used as such.
    if pattern in names:
        return [pattern]
    if is_glob(pattern):
        return [x for x in names if fnmatch.fnmatchcase(x, pattern)]
    return []

def glob_all(patterns, names):
    # Return names matching patterns, in pattern order, each once.
    matches = {}
    for pattern in patterns:
        found = glob(pattern, names)
        if not found:
            raise KeyError(pattern)
        matches.update(dict.fromkeys(found))
    return list(matches)

def is_glob(pattern):
    return isinstance(pattern, str) and any(x in pattern for x in "*?[")

def is_repetitive(x):
    # Return whether values of x repeat enough for hashing to pay off,
    # judging by a sample, as hashing is slow with many unique values.
    # Sample uniformly at random with a fixed seed so the result is
    # reproducible and independent of row order: a stride misses repeats
    # in sorted data, while consecutive blocks mistake short runs of many
    # unique values for low global cardinality. For small inputs, Arrow's
    # per-call overhead outweighs the gain.
    if x.dtype.kind not in "biufmMT":
        raise TypeError(f"Expected string, number or datetime, got {x.dtype}")
    if len(x) < 1000:
        return False
    if len(x) > 100_000:
        x = x[np.random.default_rng(0).choice(len(x), 100_000, replace=False)]
    return len(unique_codes(x)[0]) < 0.9 * len(x)

def is_scalar(value):
    # np.isscalar doesn't cover all needed cases.
    return (np.isscalar(value) or
            value is None or
            isinstance(value, (bytes,
                               bool,
                               float,
                               int,
                               str,
                               datetime.date,
                               datetime.datetime,
                               datetime.timedelta)))

def length(value):
    return 1 if is_scalar(value) else len(value)

def makedirs_for_file(path):
    return Path(path).parent.mkdir(parents=True, exist_ok=True)

def quote(value):
    return '"{}"'.format(str(value).replace('"', r'\"'))

def read_jsonl(path, *, encoding="utf-8", select=[], **kwargs):
    # Drop unselected keys line by line to not hold them all in memory.
    # This keeps a superset of matches, from_json does the final select.
    @functools.cache
    def keep(key):
        return any(key == x or fnmatch.fnmatchcase(key, x) for x in select)
    with xopen(path, "rt", encoding=encoding) as f, gc_paused():
        if not select:
            return [json.loads(line, **kwargs) for line in f if line.strip()]
        return [{k: v for k, v in json.loads(line, **kwargs).items() if keep(k)}
                for line in f if line.strip()]

@contextlib.contextmanager
def release_arrow_memory():
    # PyArrow's default memory pool keeps freed memory allocated for reuse by
    # Arrow, which NumPy can't use, e.g. after reading a file as much as the
    # data itself. Return it to the OS once Arrow data used within the block
    # has been freed. Releasing costs ~1 ms, skip it for little allocated.
    pool = pa.default_memory_pool()
    start = pool.total_bytes_allocated()
    try:
        yield
    finally:
        if pool.total_bytes_allocated() - start > 100_000_000:
            pool.release_unused()

def result(value):
    # Return the result of a future from submit, other values as is.
    # Run a future not yet started in this thread instead of waiting for it,
    # like work stealing, so that tasks can submit tasks of their own and wait
    # for them, without all threads ending up waiting, none left to run them.
    if not isinstance(value, Future):
        return value
    if value.cancel():
        return value.call()
    return value.result()

def sequencify(value):
    if isinstance(value, (np.ndarray, list, tuple)):
        return value
    if is_scalar(value):
        return [value]
    if hasattr(value, "__iter__"):
        # Evaluate generator or iterator.
        return list(value)
    raise ValueError(f"Unexpected type: {type(value)}")

def sorted_changes(x):
    # Return whether elements of x differ from the previous one if x is
    # strings already in ascending order, else None. Data is often sorted by
    # an identifier, e.g. database dumps, for which this is much faster than
    # hashing or sorting. A sample rules out most unsorted data without
    # comparing all: adjacent pairs catch data unsorted locally, the order
    # of the sampled elements data unsorted over long distances, e.g. long
    # runs clustered by another column, whose few boundaries adjacent pairs
    # miss. Missing values are left to the general path, so as to not
    # depend on how they compare.
    if x.dtype.kind != "T" or len(x) < 10_000:
        return None
    sample = np.linspace(0, len(x) - 2, 1000).astype(np.int64)
    y = x[sample]
    if (x[sample + 1] < y).any() or (y[1:] < y[:-1]).any():
        return None
    if (x[1:] < x[:-1]).any() or (x == dataiter.dtypes.string.na_object).any():
        return None
    change = np.ones(len(x), bool)
    np.not_equal(x[1:], x[:-1], out=change[1:])
    return change

def sorted_codes(x):
    # Return codes of elements of x as ranks of unique elements in sorted
    # order. Sorting only unique elements is faster than sorting all, unless
    # most are unique, for which hashing is slow too, sort all instead.
    # For numbers, that gives NaN and NaT distinct codes, as they don't
    # compare equal, callers need to handle missing values.
    if (change := sorted_changes(x)) is not None:
        return np.cumsum(change) - 1
    if x.dtype.kind == "T" and len(x) >= 10_000 and not is_repetitive(x):
        return argsort_strings(x)[1]
    if x.dtype.kind in "iufmM" and not is_repetitive(x):
        order = argsort(x)
        y = x[order]
        change = np.ones(len(x), bool)
        np.not_equal(y[1:], y[:-1], out=change[1:])
        codes = np.empty(len(x), np.int64)
        codes[order] = np.cumsum(change) - 1
        return codes
    unique, _, codes = unique_codes(x)
    rank = np.empty(len(unique), np.int64)
    rank[argsort(unique)] = np.arange(len(unique))
    return rank[codes]

def strings_from_arrow(column):
    # Return a StringDType array from pyarrow.ChunkedArray column of strings,
    # plain or dictionary-encoded.
    # Conversion to StringDType goes via Python objects, which is slow and
    # holds the GIL. For large data, if values repeat, hash in Arrow, which
    # releases the GIL, and convert only unique values. Judge by a random
    # sample, as is_repetitive does. For small data, threads and hashing don't
    # pay off.
    na_object = dataiter.dtypes.string.na_object

    def take(dictionary, indices):
        # Point nulls to an appended missing value instead of
        # filling them first, which would copy all strings.
        unique = dictionary.to_numpy(zero_copy_only=False).astype(dataiter.dtypes.string)
        unique = np.append(unique, na_object)
        return np.take(unique, indices.fill_null(len(unique) - 1).to_numpy())

    if pa.types.is_dictionary(column.type):
        # Already encoded, e.g. Parquet written from Pandas categoricals.
        # Indices can be as small as int8, cast to fit the appended index.
        column = column.unify_dictionaries()
        dictionary = column.chunk(0).dictionary if column.num_chunks else pa.array([], column.type.value_type)
        indices = pa.chunked_array([x.indices for x in column.chunks], column.type.index_type)
        return take(dictionary, indices.cast(pa.int32()) if indices.type.bit_width < 32 else indices)
    if len(column) >= 50_000:
        sample = column
        if len(column) > 100_000:
            # ChunkedArray.take concatenates all chunks first, which overflows
            # 32-bit string offsets for over 2 GiB of data. Sample each chunk
            # separately instead.
            rng = np.random.default_rng(0)
            chunks = [chunk.take(rng.choice(len(chunk), k, replace=False))
                      for chunk in column.chunks
                      if (k := min(len(chunk), round(100_000 * len(chunk) / len(column))))]
            sample = pa.chunked_array(chunks, column.type)
        if pc.count_distinct(sample).as_py() < 0.5 * len(sample):
            encoded = pc.dictionary_encode(column).combine_chunks()
            nbytes = column.nbytes
            # Free the Arrow strings before NumPy allocates the output.
            column = sample = None
            if nbytes > 100_000_000:
                pa.default_memory_pool().release_unused()
            return take(encoded.dictionary, encoded.indices)
    # Convert in slices, as Python objects of all at once
    # would take several times the memory of the result.
    # Small slices keep memory low also for long strings,
    # e.g. text, and are faster too.
    strings = np.empty(len(column), dataiter.dtypes.string)
    chunks = list(column.chunks)
    del column
    pos = freed = 0
    while chunks:
        chunk = chunks.pop(0)
        nbytes = chunk.nbytes
        for start in range(0, len(chunk), 20_000):
            piece = chunk.slice(start, 20_000).fill_null(na_object)
            strings[pos:pos + len(piece)] = piece.to_numpy(zero_copy_only=False)
            pos += len(piece)
        del chunk
        freed += nbytes
        if freed > 100_000_000:
            pa.default_memory_pool().release_unused()
            freed = 0
    return strings

def submit(function, *args, parallel=None):
    # Return a future of function called with args, run in a thread, or the
    # result directly if the largest array in args, e.g. a column or indices,
    # is too small for threads to pay off. NumPy releases the GIL for most
    # operations, partly for strings and not for objects, so this speeds up
    # especially wide data frames of numbers. For strings, np.take releases
    # the GIL, but indexing x[indices] doesn't, so use np.take for reordering.
    # Pass parallel to skip the size check, which is slow for many args.
    # Wait for the future with result, not Future.result, see result.
    # See deco.new_from_parallel_generator.
    if parallel is None:
        parallel = max((len(x) for x in args if isinstance(x, np.ndarray)), default=0) >= 50_000
    if not parallel:
        return function(*args)
    future = get_executor().submit(function, *args)
    future.call = functools.partial(function, *args)
    return future

def take(x, indices):
    # Return np.take(x, indices), for strings with scattered indices faster
    # via codes. np.take of strings copies element by element, each waiting
    # on cache misses for scattered indices, several times slower than in
    # order. If values repeat, take integer codes instead, whose misses
    # overlap, and then strings from the few unique values, which stay in
    # cache. Judge scattering by a sample of adjacent pairs, as e.g. sorting
    # by time often gives local, but not monotonic, indices, which are fast.
    # For small data, all fits in cache, and for a few indices, it doesn't
    # pay off to hash all of x.
    if (x.dtype.kind != "T" or
        len(x) < 500_000 or
        len(indices) < len(x) // 2):
        return np.take(x, indices)
    starts = np.linspace(0, len(indices) - 2, 1000).astype(np.int64)
    jumps = np.abs(indices[starts + 1] - indices[starts])
    if np.mean(jumps > 256) <= 0.5 or not is_repetitive(x):
        return np.take(x, indices)
    unique, first, codes = unique_codes(x)
    return np.take(unique, codes[indices])

def unique_codes(x):
    # Return unique elements of x, indices of their first occurrences and
    # codes of elements as indices to unique, all in order of appearance.
    # Unlike np.unique, use Arrow's hashing, which avoids slow sorting,
    # especially for strings. Arrow doesn't treat NaN, NaT and -0.0 as NumPy
    # does, so hash floats and datetimes as integers, with floats normalized
    # first, -0.0 to 0.0 and all NaNs to one, as their bits differ.
    # large_string avoids a chunked array for large data.
    if (change := sorted_changes(x)) is not None:
        first = np.flatnonzero(change)
        return x[first], first, np.cumsum(change) - 1
    y = x
    if x.dtype.kind == "f":
        y = np.where(np.isnan(x), np.nan, x.astype(float) + 0.0).view(np.int64)
    elif x.dtype.kind in "mM":
        y = x.view(np.int64)
    elif x.dtype.kind == "b":
        y = x.view(np.uint8)
    elif x.dtype.kind not in "iuST":
        raise TypeError(f"Expected string, bytes, number or datetime, got {x.dtype}")
    type = pa.large_string() if x.dtype.kind == "T" else None
    with release_arrow_memory():
        if x.dtype.kind == "T" and len(y) >= 1_000_000:
            # Convert and hash large string arrays in bounded parallel waves
            # to avoid materializing the whole column in Arrow at once.
            arr = np.asarray(y)
            chunk_size = 500_000
            starts = range(0, len(arr), chunk_size)
            def encode_chunk(lo):
                return pa.array(arr[lo:lo + chunk_size], type=type).dictionary_encode()
            encoded = []
            for wave in itertools.batched(starts, min(4, pa.cpu_count())):
                futures = [submit(encode_chunk, lo, parallel=len(wave) > 1) for lo in wave]
                encoded.extend(result(f) for f in futures)
            unified = pa.chunked_array(encoded).unify_dictionaries()
            del encoded
            codes = np.empty(len(arr), np.int64)
            pos = 0
            for chunk in unified.chunks:
                codes[pos:pos + len(chunk)] = chunk.indices.to_numpy()
                pos += len(chunk)
            del unified
        else:
            codes = pa.array(np.asarray(y), type=type).dictionary_encode().indices
            codes = codes.to_numpy().astype(np.int64)
    first = np.ones(len(codes), bool)
    first[1:] = codes[1:] > np.maximum.accumulate(codes)[:-1]
    first = np.flatnonzero(first)
    return x[first], first, codes

def unique_keys(keys):
    return list(dict.fromkeys(keys))

def unique_types(seq):
    return set(x.__class__ for x in seq if
               x is not None and
               not (isinstance(x, float) and math.isnan(x)))

def upad(strings, *, align="right"):
    width = max(map(wcwidth.width, strings))
    justify = wcwidth.rjust if align == "right" else wcwidth.ljust
    return [justify(x, width) for x in strings]

def xopen(path, mode="r", **kwargs):
    if "b" not in mode:
        kwargs.setdefault("encoding", "utf-8")
    if "r" in mode and "b" not in mode and codecs.lookup(kwargs["encoding"]).name == "utf-8":
        # Skip a byte order mark, as written by e.g. Excel.
        kwargs["encoding"] = "utf-8-sig"
    if str(path).endswith(".bz2"):
        kwargs.setdefault("compresslevel", 6)
        return bz2.open(path, mode, **kwargs)
    if str(path).endswith(".gz"):
        kwargs.setdefault("compresslevel", 6)
        return gzip.open(path, mode, **kwargs)
    if str(path).endswith(".xz"):
        return lzma.open(path, mode, **kwargs)
    if str(path).endswith(".zst"):
        try:
            from compression import zstd
        except ModuleNotFoundError:
            raise ModuleNotFoundError("Zstandard compression requires Python 3.14 or later") from None
        return zstd.open(path, mode, **kwargs)
    return open(path, mode, **kwargs)

def yield_colnames():
    # Like Excel: a, b, c, ..., aa, bb, cc, ...
    for batch in range(1, 1000):
        for letter in string.ascii_lowercase:
            yield letter * batch
