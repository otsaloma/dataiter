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

import datetime
import gc
import math
import numpy as np
import pytest
import sys

from dataiter import dtypes
from dataiter import util

class TestUtil:

    @pytest.mark.parametrize("descending", [False, True])
    def test_argsort(self, descending):
        rng = np.random.default_rng(1)
        for x in [rng.integers(0, 100, 100_000),
                  rng.integers(0, 100, 100_000, dtype=np.int16),
                  np.where(rng.random(100_000) < 0.1, np.nan, rng.random(100_000)),
                  rng.integers(0, 2**34, 100_000).astype("datetime64[ms]")]:
            expected = np.argsort(x, stable=True, descending=descending)
            assert np.array_equal(util.argsort(x, descending=descending), expected)

    def test_argsort_strings(self):
        rng = np.random.default_rng(1)
        pieces = np.array(["", "a", "b", "ab", "\0", "ä", "😀", "x" * 10], dtypes.string)
        for x in [np.array([], dtypes.string),
                  np.array([""] * 1000, dtypes.string),
                  np.array([f"user_{x}" for x in rng.integers(0, 50_000, 100_000)], dtypes.string),
                  np.array([f"prefix_common_{x % 100:02d}_{x:08d}" for x in rng.integers(0, 100_000, 200_000)], dtypes.string),
                  pieces[rng.integers(0, 8, 100_000)] + pieces[rng.integers(0, 8, 100_000)] + pieces[rng.integers(0, 8, 100_000)]]:
            assert np.array_equal(util.argsort(x), np.argsort(x, stable=True))
            assert np.array_equal(util.argsort_strings(x)[1], np.unique(x, return_inverse=True)[1])

    def test_argsort_strings_long(self):
        rng = np.random.default_rng(1)
        x = np.array(["x" * 600 + str(x) for x in rng.integers(0, 10_000, 20_000)], dtypes.string)
        assert np.array_equal(util.argsort(x), np.argsort(x, stable=True))
        assert np.array_equal(util.sorted_codes(x), np.unique(x, return_inverse=True)[1])

    def test_dense_codes(self):
        rng = np.random.default_rng(1)
        for x in [rng.integers(0, 2**40, 100_000),
                  rng.integers(0, 2**40, 100)[rng.integers(0, 100, 100_000)]]:
            codes, first = util.dense_codes(x)
            n = len(np.unique(x))
            assert codes.min() == 0 and codes.max() == n - 1
            # Codes and values map one-to-one.
            assert len(np.unique(np.stack([codes, x]), axis=1)[0]) == n
            assert np.array_equal(first, np.sort(np.unique(x, return_index=True)[1]))

    def test_format_floats_1(self):
        a = [1/1_000_000_000, 1/1_000_000, 1/1_000, np.nan]
        b = ["1e-09", "1e-06", "1e-03", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_2(self):
        a = [0.000123456, 0.123456, 0, np.nan]
        b = ["0.000123", "0.123456", "0.000000", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_3(self):
        a = [0.123456, 1, 123.456, np.nan]
        b = ["0.123456", "1.000000", "123.456000", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_4(self):
        a = [123.456789, 123456.789, 123456789, np.nan]
        b = ["123.457", "123456.789", "123456789.000", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_4_ksep(self):
        a = [123.456789, 123456.789, 123456789, np.nan]
        b = ["123.457", "123,456.789", "123,456,789.000", "nan"]
        assert util.format_floats(a, ksep=",") == b

    def test_format_floats_large(self):
        a = [121662.41, 121754.0, 112700.5, np.nan]
        b = ["121662", "121754", "112700", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_mixed_magnitude(self):
        a = [113708.31, 0.5, 0, np.nan]
        b = ["113708.3", "0.5", "0.0", "nan"]
        assert util.format_floats(a) == b
        a = [113708.31, 2.5631, 0.035927, -0.25]
        b = ["113708.310000", "2.563100", "0.035927", "-0.250000"]
        assert util.format_floats(a) == b

    def test_format_floats_5(self):
        a = [12345678, 1234567812345678, 123456781234567812345678, np.nan]
        b = ["1.234568e+07", "1.234568e+15", "1.234568e+23", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_scientific_common_decimals(self):
        a = [0.04, 3.2e-8, 1.5e-12, 0, np.nan]
        b = ["4.0e-02", "3.2e-08", "1.5e-12", "0.0e+00", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_6(self):
        a = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
        b = ["0.10000", "0.01000", "0.00100", "0.00010", "0.00001"]
        assert util.format_floats(a) == b

    def test_format_floats_inf(self):
        a = [-math.inf, 0.5, math.inf, np.nan]
        b = ["-inf", "0.5", "inf", "nan"]
        assert util.format_floats(a) == b

    def test_format_floats_integer(self):
        a = [1.0, 2.0, 3.0, np.nan]
        b = ["1", "2", "3", "nan"]
        assert util.format_floats(a) == b

    def test_format_timedeltas(self):
        a = np.array([17079, "NaT", -60, 90061], "timedelta64[s]")
        b = ["04:44:39", "NaT", "-00:01:00", "1 day 01:01:01"]
        assert util.format_timedeltas(a) == b

    def test_format_timedeltas_days(self):
        a = np.array([3, 1, -2], "timedelta64[D]")
        b = ["3 days", "1 day", "-2 days"]
        assert util.format_timedeltas(a) == b

    def test_format_timedeltas_days_large(self):
        a = np.array([200_000_000, "NaT"], "timedelta64[D]")
        b = ["200000000 days", "NaT"]
        assert util.format_timedeltas(a) == b

    def test_format_timedeltas_fraction(self):
        a = np.array([1500, 250], "timedelta64[ms]")
        b = ["00:00:01.500", "00:00:00.250"]
        assert util.format_timedeltas(a) == b

    def test_gc_paused(self):
        assert gc.isenabled()
        with util.gc_paused():
            assert not gc.isenabled()
            with util.gc_paused():
                assert not gc.isenabled()
            assert not gc.isenabled()
        assert gc.isenabled()

    def test_gc_paused_value_error(self):
        with pytest.raises(ValueError), util.gc_paused():
            raise ValueError
        assert gc.isenabled()

    def test_generate_colnames(self):
        colnames = util.generate_colnames(1000)
        assert len(colnames) == 1000
        assert len(set(colnames)) == 1000

    def test_get_print_width(self):
        assert 0 < util.get_print_width() < 1000

    def test_is_repetitive(self):
        assert not util.is_repetitive(np.zeros(500, int))
        assert util.is_repetitive(np.repeat(np.arange(10_000), 20))

    def test_is_repetitive_type_error(self):
        with pytest.raises(TypeError):
            util.is_repetitive(np.array([None] * 2000, object))

    def test_is_scalar(self):
        assert util.is_scalar(None)
        assert util.is_scalar(b"")
        assert util.is_scalar(1.0)
        assert util.is_scalar(1)
        assert util.is_scalar("")
        assert util.is_scalar(datetime.date.today())
        assert util.is_scalar(datetime.datetime.now())
        assert util.is_scalar(datetime.timedelta(days=1))
        assert not util.is_scalar(np.array([1, 2, 3]))
        assert not util.is_scalar([1, 2, 3])
        assert not util.is_scalar((1, 2, 3))

    def test_length(self):
        assert util.length(1) == 1
        assert util.length([1]) == 1
        assert util.length([1, 2]) == 2

    def test_make_unique(self):
        assert util.make_unique([]) == []
        assert util.make_unique(["a", "b"]) == ["a", "b"]
        assert util.make_unique(["a", "b", "a", "a"]) == ["a", "b", "a_1", "a_2"]
        assert util.make_unique(["a", "a", "a_1"]) == ["a", "a_1", "a_1_1"]
        assert util.make_unique(["a_1", "a", "a"]) == ["a_1", "a", "a_2"]

    def test_quote(self):
        assert util.quote("hello") == '"hello"'
        assert util.quote('"hello"') == '"\\"hello\\""'

    def test_sequencify(self):
        assert util.sequencify(np.array([1])) == np.array([1])
        assert util.sequencify([1]) == [1]
        assert util.sequencify((1,)) == (1,)
        assert util.sequencify(None) == [None]
        assert util.sequencify(1) == [1]
        assert util.sequencify(map(math.sqrt, [1, 4, 9])) == [1, 2, 3]

    def test_sorted_changes(self):
        x = np.array([f"id_{x:06d}" for x in range(50_000) for _ in range(2)], dtypes.string)
        assert util.sorted_changes(x) is not None
        y = x.copy()
        y[:10] = dtypes.string.na_object
        assert util.sorted_changes(y) is None
        y = x.copy()
        y[[12345, 12346]] = y[[12346, 12345]]
        assert util.sorted_changes(y) is None

    def test_sorted_codes(self):
        x = np.array([f"id_{x:06d}" for x in range(50_000) for _ in range(2)], dtypes.string)
        expected = np.repeat(np.arange(50_000), 2)
        assert np.array_equal(util.sorted_codes(x), expected)
        x[[12345, 12346]] = x[[12346, 12345]]
        expected[[12345, 12346]] = expected[[12346, 12345]]
        assert np.array_equal(util.sorted_codes(x), expected)

    @pytest.mark.parametrize("unique", [100, 100_000])
    def test_sorted_codes_numbers(self, unique):
        rng = np.random.default_rng(0)
        for x in [rng.integers(-2**62, 2**62, unique)[rng.integers(0, unique, 100_000)],
                  rng.normal(size=unique)[rng.integers(0, unique, 100_000)],
                  np.datetime64("2026-01-01", "us") + rng.integers(0, 10**12, unique)[rng.integers(0, unique, 100_000)]]:
            assert np.array_equal(util.sorted_codes(x), np.unique(x, return_inverse=True)[1])

    def test_strings_from_unicode(self):
        rng = np.random.default_rng(1)
        low = np.array(["", "a", "ä", "😀", "x" * 20])[rng.integers(0, 5, 200_000)]
        high = np.array([f"id_{i}" for i in range(200_000)])
        for x in [low, low[::2], low.astype(">U20"), high]:
            out = util.strings_from_unicode(x)
            assert out.dtype == dtypes.string
            assert out.tolist() == x.tolist()

    def test_take(self):
        rng = np.random.default_rng(1)
        pieces = np.array(["", "a", "ä", "😀", "x" * 20], dtypes.string)
        x = pieces[rng.integers(0, 5, 500_000)]
        for indices in [rng.permutation(500_000), rng.integers(0, 500_000, 1_000_000), np.arange(500_000)]:
            assert np.array_equal(util.take(x, indices), np.take(x, indices))

    def test_unique_codes(self):
        x = np.array([f"id_{x:06d}" for x in range(50_000) for _ in range(2)], dtypes.string)
        unique, first, codes = util.unique_codes(x)
        assert np.array_equal(unique, x[::2])
        assert np.array_equal(first, np.arange(0, 100_000, 2))
        assert np.array_equal(codes, np.repeat(np.arange(50_000), 2))

    def test_unique_keys(self):
        assert util.unique_keys([1, 2, 3]) == [1, 2, 3]
        assert util.unique_keys([1, 2, 3, 1]) == [1, 2, 3]

    def test_unique_types(self):
        assert util.unique_types([1, 2, 3.3, np.nan, None]) == {int, float}

    def test_upad(self):
        assert util.upad(["a", "aa", "aaa"], align="right") == ["  a", " aa", "aaa"]
        assert util.upad(["a", "aa", "aaa"], align="left")  == ["a  ", "aa ", "aaa"]

    def test_xopen_bz2(self, tmp_path):
        text = "test åäö"
        path = str(tmp_path / "test.bz2")
        with util.xopen(path, "wt") as f:
            f.write(text)
        with util.xopen(path, "rt") as f:
            assert f.read() == text

    def test_xopen_gz(self, tmp_path):
        text = "test åäö"
        path = str(tmp_path / "test.gz")
        with util.xopen(path, "wt") as f:
            f.write(text)
        with util.xopen(path, "rt") as f:
            assert f.read() == text

    def test_xopen_txt(self, tmp_path):
        text = "test åäö"
        path = str(tmp_path / "test.txt")
        with util.xopen(path, "wt") as f:
            f.write(text)
        with util.xopen(path, "rt") as f:
            assert f.read() == text

    def test_xopen_xz(self, tmp_path):
        text = "test åäö"
        path = str(tmp_path / "test.xz")
        with util.xopen(path, "wt") as f:
            f.write(text)
        with util.xopen(path, "rt") as f:
            assert f.read() == text

    def test_xopen_xz_encoding(self, tmp_path):
        text = "test åäö"
        path = str(tmp_path / "test.xz")
        with util.xopen(path, "wt", encoding="latin-1") as f:
            f.write(text)
        with util.xopen(path, "rb") as f:
            assert f.read() == text.encode("latin-1")

    @pytest.mark.skipif(sys.version_info < (3, 14), reason="compression.zstd requires Python 3.14")
    def test_xopen_zst(self, tmp_path):
        text = "test åäö"
        path = str(tmp_path / "test.zst")
        with util.xopen(path, "wt") as f:
            f.write(text)
        with util.xopen(path, "rt") as f:
            assert f.read() == text
