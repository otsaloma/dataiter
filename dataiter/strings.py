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

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dataiter import arrow
from dataiter import deco
from dataiter import util
from dataiter import Vector

def _arrow_substring(function, string, *args):
    # Arrow's substring kernels are single-threaded, run them on slices in
    # parallel and return a chunked array of the results.
    array = pa.array(string)
    chunks = pa.cpu_count() if len(array) >= 10_000 else 1
    results = util.map_slices(function, array, chunks, *args)
    # pa.array can give chunked arrays, which pa.chunked_array doesn't
    # take as arrays, but iterates element by element, very slow.
    chunks = [x for y in results for x in (y.chunks if isinstance(y, pa.ChunkedArray) else [y])]
    return pa.chunked_array(chunks, results[0].type)

def _is_long(string):
    # Return whether strings are long enough on average for Arrow to be faster
    # than NumPy, whose time grows with length, but which stores up to 15
    # bytes inline, faster than Arrow including conversions for short ones.
    if not string.is_string() or len(string) < 1000:
        return False
    sample = string[np.linspace(0, len(string) - 1, 1000, dtype=int)]
    return np.strings.str_len(sample).mean() >= 16

def _partition(function, string, sep):
    # np.strings.partition has no loop for StringDType
    # with a str separator, it needs to be StringDType too.
    sep = np.asarray(sep, string.dtype)
    return tuple(x.view(Vector) for x in function(string, sep))

def _slice(string, *args):
    # np.strings.slice raises for missing values, i.e. empty strings
    # with our na_object, so slice only the others.
    na = string.is_na()
    if not na.any():
        return np.strings.slice(string, *args)
    out = np.array(string, copy=True)
    args = [np.asarray(x)[~na] if np.ndim(x) > 0 else x for x in args]
    out[~na] = np.strings.slice(out[~na], *args)
    return out

@deco.release_arrow_memory
def contains(string, x):
    if not string.is_string() or not isinstance(x, str):
        return (np.strings.find(string, x) > -1).view(Vector)
    # np.strings.find is slow for long strings, as it counts characters
    # to return an index. Arrow matches bytes, with the same results,
    # as missing values are converted to empty strings, not nulls.
    return (_arrow_substring(pc.match_substring, string, x)
            .to_numpy()
            .view(Vector))

@deco.release_arrow_memory
def count(string, sub, *args, **kwargs):
    if (not isinstance(sub, str) or
        # Arrow counts an empty sub per byte, not per character.
        not sub or args or kwargs or
        not _is_long(string)):
        return np.strings.count(string, sub, *args, **kwargs).view(Vector)
    # np.strings.count is slow for long strings, Arrow is not.
    return (_arrow_substring(pc.count_substring, string, sub)
            .to_numpy()
            .astype(np.int64)
            .view(Vector))

@deco.release_arrow_memory
def endswith(string, suffix, *args, **kwargs):
    if not string.is_string() or not isinstance(suffix, str) or args or kwargs:
        return np.strings.endswith(string, suffix, *args, **kwargs).view(Vector)
    # np.strings.endswith is slow for long strings, Arrow is not.
    return (pc.ends_with(pa.array(string), suffix)
            .to_numpy(zero_copy_only=False)
            .view(Vector))

def partition(string, sep):
    return _partition(np.strings.partition, string, sep)

@deco.release_arrow_memory
def replace(string, old, new, *args, **kwargs):
    if (not string.is_string() or
        not isinstance(old, str) or
        not isinstance(new, str) or
        # Arrow hangs for an empty old.
        not old or args or kwargs):
        return np.strings.replace(string, old, new, *args, **kwargs).view(Vector)
    # np.strings.replace is slow, Arrow is not, even with converting back.
    y = _arrow_substring(pc.replace_substring, string, old, new)
    return arrow.strings_from_arrow(y).view(Vector)

def rpartition(string, sep):
    return _partition(np.strings.rpartition, string, sep)

@deco.release_arrow_memory
def slice(string, *args):
    if (len(args) not in [1, 2] or
        not all(x is None or isinstance(x, int) for x in args) or
        not _is_long(string)):
        return _slice(string, *args).view(Vector)
    # Like Python's slice, a single argument is the stop.
    start, stop = (None, *args) if len(args) == 1 else args
    y = pc.utf8_slice_codeunits(pa.array(string), start or 0, stop)
    if isinstance(y, pa.Array):
        y = pa.chunked_array([y])
    return arrow.strings_from_arrow(y).view(Vector)

@deco.release_arrow_memory
def startswith(string, prefix, *args, **kwargs):
    if not string.is_string() or not isinstance(prefix, str) or args or kwargs:
        return np.strings.startswith(string, prefix, *args, **kwargs).view(Vector)
    # np.strings.startswith is slow for long strings, Arrow is not.
    return (pc.starts_with(pa.array(string), prefix)
            .to_numpy(zero_copy_only=False)
            .view(Vector))

@deco.release_arrow_memory
def str_len(string):
    if not _is_long(string):
        return np.strings.str_len(string).view(Vector)
    return (pc.utf8_length(pa.array(string))
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
            .view(Vector))
