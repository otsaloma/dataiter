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
import numpy as np
import pytest

from dataiter import DataFrame
from dataiter import Vector
from dataiter import dtypes
from dataiter.aggregate import all
from dataiter.aggregate import any
from dataiter.aggregate import count
from dataiter.aggregate import count_unique
from dataiter.aggregate import first
from dataiter.aggregate import last
from dataiter.aggregate import max
from dataiter.aggregate import mean
from dataiter.aggregate import median
from dataiter.aggregate import min
from dataiter.aggregate import mode
from dataiter.aggregate import nth
from dataiter.aggregate import prod
from dataiter.aggregate import quantile
from dataiter.aggregate import std
from dataiter.aggregate import sum
from dataiter.aggregate import var

T = True
F = False

D1 = datetime.date.today()
D2 = D1 + datetime.timedelta(days=1)
D3 = D1 + datetime.timedelta(days=2)
D4 = D1 + datetime.timedelta(days=3)
D5 = D1 + datetime.timedelta(days=4)
D6 = D1 + datetime.timedelta(days=5)
D7 = D1 + datetime.timedelta(days=6)

S0 = np.timedelta64(0, "s")
S1 = np.timedelta64(1, "s")
S2 = np.timedelta64(2, "s")
S3 = np.timedelta64(3, "s")
S4 = np.timedelta64(4, "s")
S5 = np.timedelta64(5, "s")
S6 = np.timedelta64(6, "s")
S7 = np.timedelta64(7, "s")
S11 = np.timedelta64(11, "s")

NaN = np.nan
NaT = np.datetime64("NaT", "D")
NaTd = np.timedelta64("NaT", "s")
NaS = dtypes.string.na_object

EMPTY_VECTOR = Vector([], float)
GROUPS = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]

def nth0(x):
    return nth(x, 0)

def quantile05(x):
    return quantile(x, 0.5)

TEST_MATRIX = [

    (all, [T, T, T, T, T, F, F, F, F, F], [T, T, F, F, F]),
    (all, [1, 2, 3, 4, 5, 0, 0, 0, 0, 0], [T, T, F, F, F]),
    (all, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, NaN, NaN, NaN], [F, F, T, T, T]),
    (all, [D1, D2, D3, D4, D5, NaT, NaT, NaT, NaT, NaT], [T, T, T, T, T]),
    (all, ["a", "b", "c", "d", "e", NaS, NaS, NaS, NaS, NaS], [T, T, T, T, T]),

    (any, [T, T, T, T, T, F, F, F, F, F], [T, T, T, F, F]),
    (any, [1, 2, 3, 4, 5, 0, 0, 0, 0, 0], [T, T, T, F, F]),
    (any, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, NaN, NaN, NaN], [F, T, T, T, F]),
    (any, [D1, D2, D3, D4, D5, NaT, NaT, NaT, NaT, NaT], [T, T, T, F, F]),
    (any, ["a", "b", "c", "d", "e", NaS, NaS, NaS, NaS, NaS], [T, T, T, F, F]),

    (count, [T, T, T, T, T, F, F, F, F, F], [2, 2, 2, 2, 2]),
    (count, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 2, 2, 2, 2]),
    (count, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [2, 2, 2, 2, 2]),
    (count, [D1, D2, D3, D4, D5, D6, D7, NaT, NaT, NaT], [2, 2, 2, 2, 2]),
    (count, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [2, 2, 2, 2, 2]),
    (count, ["a", "b", "c", "d", "e", "f", "g", NaS, NaS, NaS], [2, 2, 2, 2, 2]),

    (count_unique, [T, T, T, T, T, F, F, F, F, F], [1, 1, 2, 1, 1]),
    (count_unique, [1, 1, 3, 3, 5, 6, 7, 8, 9, 10], [1, 1, 2, 2, 2]),
    (count_unique, [1.0, 1.0, 3.0, 3.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1, 1, 2, 2, 1]),
    (count_unique, [D1, D1, D3, D3, D5, D6, D7, NaT, NaT, NaT], [1, 1, 2, 2, 1]),
    (count_unique, ["a", "a", "c", "c", "e", "f", "g", NaS, NaS, NaS], [1, 1, 2, 2, 1]),

    (first, [T, T, T, T, T, F, F, F, F, F], [T, T, T, F, F]),
    (first, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 3, 5, 7, 9]),
    (first, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.0, 3.0, 5.0, 7.0, NaN]),
    (first, [D1, D2, D3, D4, D5, D6, D7, NaT, NaT, NaT], [D1, D3, D5, D7, NaT]),
    (first, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [S1, S3, S5, S7, NaTd]),
    (first, ["a", "b", "c", "d", "e", "f", "g", NaS, NaS, NaS], ["a", "c", "e", "g", NaS]),

    (last, [T, T, T, T, T, F, F, F, F, F], [T, T, F, F, F]),
    (last, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 4, 6, 8, 10]),
    (last, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [2.0, 4.0, 6.0, NaN, NaN]),
    (last, [D1, D2, D3, D4, D5, D6, D7, NaT, NaT, NaT], [D2, D4, D6, NaT, NaT]),
    (last, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [S2, S4, S6, NaTd, NaTd]),
    (last, ["a", "b", "c", "d", "e", "f", "g", NaS, NaS, NaS], ["b", "d", "f", NaS, NaS]),

    (max, [T, T, T, T, T, F, F, F, F, F], [T, T, T, F, F]),
    (max, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 4, 6, 8, 10]),
    (max, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [2.0, 4.0, 6.0, 7.0, NaN]),
    (max, [D1, D2, D3, D4, D5, D6, D7, NaT, NaT, NaT], [D2, D4, D6, D7, NaT]),
    (max, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [S2, S4, S6, S7, NaTd]),

    (mean, [T, T, T, T, T, F, F, F, F, F], [1.0, 1.0, 0.5, 0.0, 0.0]),
    (mean, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1.5, 3.5, 5.5, 7.5, 9.5]),
    (mean, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.5, 3.5, 5.5, 7.0, NaN]),
    (mean, [D1, D3, D3, D5, D5, D7, D7, NaT, NaT, NaT], [D2, D4, D6, D7, NaT]),
    (mean, [S1, S3, S3, S5, S5, S7, S7, NaTd, NaTd, NaTd], [S2, S4, S6, S7, NaTd]),

    (median, [T, T, T, T, T, F, F, F, F, F], [1.0, 1.0, 0.5, 0.0, 0.0]),
    (median, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1.5, 3.5, 5.5, 7.5, 9.5]),
    (median, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.5, 3.5, 5.5, 7.0, NaN]),
    (median, [D1, D3, D3, D5, D5, D7, D7, NaT, NaT, NaT], [D2, D4, D6, D7, NaT]),
    (median, [S1, S3, S3, S5, S5, S7, S7, NaTd, NaTd, NaTd], [S2, S4, S6, S7, NaTd]),

    (min, [T, T, T, T, T, F, F, F, F, F], [T, T, F, F, F]),
    (min, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 3, 5, 7, 9]),
    (min, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.0, 3.0, 5.0, 7.0, NaN]),
    (min, [D1, D2, D3, D4, D5, D6, D7, NaT, NaT, NaT], [D1, D3, D5, D7, NaT]),
    (min, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [S1, S3, S5, S7, NaTd]),

    (mode, [T, T, T, T, T, F, F, F, F, F], [T, T, T, F, F]),
    (mode, [1, 1, 3, 3, 5, 6, 7, 8, 9, 10], [1, 3, 5, 7, 9]),
    (mode, [1.0, 1.0, 3.0, 3.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.0, 3.0, 5.0, 7.0, NaN]),
    (mode, [D1, D1, D3, D3, D5, D6, D7, NaT, NaT, NaT], [D1, D3, D5, D7, NaT]),
    (mode, [S1, S1, S3, S3, S5, S6, S7, NaTd, NaTd, NaTd], [S1, S3, S5, S7, NaTd]),
    (mode, ["a", "a", "c", "c", "e", "f", "g", NaS, NaS, NaS], ["a", "c", "e", "g", NaS]),

    (nth0, [T, T, T, T, T, F, F, F, F, F], [T, T, T, F, F]),
    (nth0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 3, 5, 7, 9]),
    (nth0, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.0, 3.0, 5.0, 7.0, NaN]),
    (nth0, [D1, D2, D3, D4, D5, D6, D7, NaT, NaT, NaT], [D1, D3, D5, D7, NaT]),
    (nth0, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [S1, S3, S5, S7, NaTd]),
    (nth0, ["a", "b", "c", "d", "e", "f", "g", NaS, NaS, NaS], ["a", "c", "e", "g", NaS]),

    (prod, [T, T, T, T, T, F, F, F, F, F], [1, 1, 0, 0, 0]),
    (prod, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 12, 30, 56, 90]),
    (prod, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [2.0, 12.0, 30.0, 7.0, 1.0]),

    (quantile05, [T, T, T, T, T, F, F, F, F, F], [1.0, 1.0, 0.5, 0.0, 0.0]),
    (quantile05, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1.5, 3.5, 5.5, 7.5, 9.5]),
    (quantile05, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [1.5, 3.5, 5.5, 7.0, NaN]),
    (quantile05, [D1, D3, D3, D5, D5, D7, D7, NaT, NaT, NaT], [D2, D4, D6, D7, NaT]),
    (quantile05, [S1, S3, S3, S5, S5, S7, S7, NaTd, NaTd, NaTd], [S2, S4, S6, S7, NaTd]),

    (std, [T, T, T, T, T, F, F, F, F, F], [0.0, 0.0, 0.5, 0.0, 0.0]),
    (std, [1, 1, 2, 3, 5, 7, 8, 12, 13, 21], [0.0, 0.5, 1.0, 2.0, 4.0]),
    (std, [1.0, 1.0, 2.0, 3.0, 5.0, 7.0, 8.0, NaN, NaN, NaN], [0.0, 0.5, 1.0, 0.0, NaN]),

    (sum, [T, T, T, T, T, F, F, F, F, F], [2, 2, 1, 0, 0]),
    (sum, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [3, 7, 11, 15, 19]),
    (sum, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, NaN, NaN], [3.0, 7.0, 11.0, 7.0, 0.0]),
    (sum, [S1, S2, S3, S4, S5, S6, S7, NaTd, NaTd, NaTd], [S3, S7, S11, S7, S0]),

    (var, [T, T, T, T, T, F, F, F, F, F], [0.0, 0.0, 0.25, 0.0, 0.0]),
    (var, [1, 1, 2, 3, 5, 7, 8, 12, 13, 21], [0.0, 0.25, 1.0, 4.0, 16.0]),
    (var, [1.0, 1.0, 2.0, 3.0, 5.0, 7.0, 8.0, NaN, NaN, NaN], [0.0, 0.25, 1.0, 0.0, NaN]),

]

class TestAggregate:

    @pytest.mark.parametrize("function,input,output", TEST_MATRIX)
    def test_aggregate(self, function, input, output):
        data = DataFrame(g=GROUPS, a=input)
        fast = data.group_by("g").aggregate(a=function("a")).a
        slow = data.group_by("g").aggregate(a=lambda x: function(x.a)).a
        expected = Vector(output)
        assert fast.equal(expected), f"\n{data}\nExpected:\n{expected}\nGot:\n{fast}"
        assert slow.equal(expected), f"\n{data}\nExpected:\n{expected}\nGot:\n{slow}"

    def test_aggregate_count(self):
        data = DataFrame(g=GROUPS)
        stat = data.group_by("g").aggregate(n=count())
        assert (stat.n == 2).all()

    def test_all(self):
        assert all(EMPTY_VECTOR)
        assert all(Vector([T, T]))
        assert not all(Vector([T, F]))
        assert not all(Vector([F, F]))

    def test_all_na(self):
        assert all(Vector([1.0, NaN])) is True
        assert all(Vector([1.0, NaN]), drop_na=False) is None
        assert all(Vector([0.0, NaN]), drop_na=False) is False

    def test_all_na_grouped(self):
        data = DataFrame(g=[1, 1, 2, 2, 3, 3], a=[1.0, NaN, 0.0, NaN, 1.0, 1.0])
        stat = data.group_by("g").aggregate(a=all("a", drop_na=False))
        assert stat.a.tolist() == [None, False, True]

    def test_any(self):
        assert not any(EMPTY_VECTOR)
        assert any(Vector([T, T]))
        assert any(Vector([T, F]))
        assert not any(Vector([F, F]))

    def test_any_na(self):
        assert any(Vector([0.0, NaN])) is False
        assert any(Vector([0.0, NaN]), drop_na=False) is None
        assert any(Vector([1.0, NaN]), drop_na=False) is True

    def test_any_na_grouped(self):
        data = DataFrame(g=[1, 1, 2, 2, 3, 3], a=[0.0, NaN, 1.0, NaN, 0.0, 0.0])
        stat = data.group_by("g").aggregate(a=any("a", drop_na=False))
        assert stat.a.tolist() == [None, True, False]

    def test_count(self):
        assert count(EMPTY_VECTOR) == 0
        assert count(Vector([1])) == 1
        assert count(Vector([1, 2])) == 2
        assert count(Vector([1, 2, NaN])) == 3
        assert count(Vector([1, 2, NaN]), drop_na=True) == 2

    def test_count_type_error(self):
        with pytest.raises(TypeError):
            count(DataFrame(x=[1]))

    def test_count_unique(self):
        assert count_unique(EMPTY_VECTOR) == 0
        assert count_unique(Vector([1])) == 1
        assert count_unique(Vector([1, 1])) == 1
        assert count_unique(Vector([1, 1, 2])) == 2
        assert count_unique(Vector([1, 1, 2, NaN])) == 3
        assert count_unique(Vector([1, 1, 2, NaN, NaN])) == 3
        assert count_unique(Vector([1, 1, 2, NaN]), drop_na=True) == 2
        assert count_unique(Vector([b"a", b"a", b"b"])) == 2

    def test_count_unique_integer_range(self):
        # Integers with a small range are coded as offsets from the minimum.
        assert count_unique(Vector(np.arange(-128, 128, dtype=np.int8))) == 256
        assert count_unique(Vector(np.array([2**64-1, 2**64-2, 2**64-1], np.uint64))) == 2
        assert count_unique(Vector(np.array([2**63-1, 2**63, 5], np.uint64))) == 3

    def test_count_unique_grouped(self):
        data = DataFrame(g=[2, 1, 2, 1, 2, 1], a=["a", "b", "a", NaS, "c", "b"], b=[1, 2, 1, 3, 2, 2])
        stat = data.group_by("g").aggregate(a=count_unique("a"), b=count_unique("a", drop_na=True), c=max("b"), d=count_unique("b"))
        assert stat.a.tolist() == [2, 2]
        assert stat.b.tolist() == [1, 2]
        assert stat.c.tolist() == [3, 2]
        assert stat.d.tolist() == [2, 2]
        data = data.group_by("g").modify(n=count_unique("a", drop_na=True))
        assert data.n.tolist() == [2, 1, 2, 1, 2, 1]

    def test_count_unique_grouped_many(self):
        # Many groups sort pairs of group and code, codes over 16 bits in two passes.
        rng = np.random.default_rng(1)
        data = DataFrame(g=rng.integers(0, 20_000, 100_000), x=rng.integers(0, 90_000, 100_000))
        stat = data.group_by("g").aggregate(a=count_unique("x"))
        assert stat.a.tolist() == data.group_by("g").aggregate(a=lambda x: len(set(x.x.tolist()))).a.tolist()

    def test_count_unique_grouped_large(self):
        # Large groups use per-group counting instead of sorting pairs.
        # With drop_na, some groups are left empty.
        rng = np.random.default_rng(1)
        g = rng.integers(0, 20, 100_000)
        x = rng.integers(0, 1000, len(g)).astype(float)
        x[g == 5] = NaN
        x[rng.random(len(g)) < 0.1] = NaN
        data = DataFrame(g=g, x=x)
        stat = data.group_by("g").aggregate(a=count_unique("x"), b=count_unique("x", drop_na=True))
        assert stat.a.tolist() == data.group_by("g").aggregate(a=lambda x: len(set(x.x.tolist()))).a.tolist()
        assert stat.b.tolist() == data.group_by("g").aggregate(b=lambda x: len(set(x.x.drop_na().tolist()))).b.tolist()
        assert stat.b[5] == 0

    def test_first(self):
        assert first(Vector([1, 2, 3])) == 1
        assert first(Vector([NaN, 1, 2]), drop_na=True) == 1
        assert first(Vector(["a", "b"])) == "a"

    def test_first_nan(self):
        assert np.isnan(first(EMPTY_VECTOR))
        assert np.isnan(first(Vector([NaN, 1, 2])))

    def test_last(self):
        assert last(Vector([1, 2, 3])) == 3
        assert last(Vector([1, 2, NaN]), drop_na=True) == 2
        assert last(Vector(["a", "b"])) == "b"

    def test_last_nan(self):
        assert np.isnan(last(EMPTY_VECTOR))
        assert np.isnan(last(Vector([1, 2, NaN])))

    def test_max(self):
        assert max(Vector([3, 2, 1])) == 3
        assert max(Vector([3, 2, NaN])) == 3
        assert max(Vector(["b", "c", "a"])) == "c"
        assert max(Vector([b"b", b"c", b"a"])) == b"c"

    def test_max_nanoseconds(self):
        x = Vector([D1, D2]).as_datetime("ns")
        assert max(x) == datetime.datetime.combine(D2, datetime.time())
        assert max(x - x[0]) == datetime.timedelta(days=1)

    def test_max_nan(self):
        assert np.isnan(max(EMPTY_VECTOR))
        assert np.isnan(max(Vector([3, 2, NaN]), drop_na=False))
        x = Vector(["b", None, "a"])
        assert max(x, drop_na=False) == x.na_value
        assert max(Vector([b"b", b"", b"a"]), drop_na=False) == b""
        data = DataFrame(g=[1, 1, 2, 2], s=["x", None, "a", "b"], b=[b"x", b"", b"a", b"b"])
        stat = data.group_by("g").aggregate(s=max("s", drop_na=False), b=max("b", drop_na=False))
        assert stat.s.tolist() == [None, "b"]
        assert stat.b.tolist() == [None, b"b"]

    def test_mean(self):
        assert np.isclose(mean(Vector([1, 2, 10])), 4.333333)
        assert np.isclose(mean(Vector([1, 2, NaN])), 1.5)

    def test_mean_date(self):
        assert mean(Vector([D1, D3, NaT])) == D2

    def test_mean_nan(self):
        assert np.isnan(mean(EMPTY_VECTOR))
        assert np.isnan(mean(Vector([1, 2, NaN]), drop_na=False))

    def test_mean_weights(self):
        assert np.isclose(mean(Vector([1, 2, 10]), weights=Vector([3, 2, 1])), 17 / 6)
        assert mean(Vector([D1, D3]), weights=Vector([1, 1])) == D2

    def test_mean_weights_not_vector_type_error(self):
        with pytest.raises(TypeError, match="Expected Vector for weights"):
            mean(Vector([1, 2]), weights=[1, 3])

    def test_mean_weights_grouped(self):
        data = DataFrame(g=[1, 1, 2, 2, 3, 3], x=[1.0, 3.0, 5.0, 7.0, 1.0, 2.0], w=[1, 3, 0, 0, 1, -1])
        stat = data.group_by("g").aggregate(x=mean("x", weights="w"))
        assert stat.x.equal(Vector([2.5, NaN, NaN]))

    @pytest.mark.parametrize("dtype,value,weight", [
        (np.int32, 2_000_000_000, 2),
        (np.int64, 10**12, 10**8),
        (np.uint64, 2**63, 3),
        (np.float32, 1e20, 1e20),
    ])
    def test_mean_weights_overflow(self, dtype, value, weight):
        x = Vector([value, value], dtype)
        w = Vector([weight, weight], dtype)
        expected = float(x[0])
        assert np.isclose(mean(x, weights=w), expected)
        data = DataFrame(g=[1, 1], x=x, w=w)
        stat = data.group_by("g").aggregate(x=mean("x", weights="w"))
        assert np.isclose(stat.x[0], expected)

    def test_mean_weights_nan(self):
        assert mean(Vector([1, 2, NaN]), weights=Vector([1, NaN, 1])) == 1
        assert np.isnan(mean(Vector([1, 2]), weights=Vector([1, NaN]), drop_na=False))
        assert np.isnan(mean(Vector([1, 2]), weights=Vector([0, 0])))
        assert np.isnan(mean(Vector([1, 2]), weights=Vector([1, -1])))

    def test_median(self):
        assert median(Vector([1, 4, 6, 8, 5])) == 5
        assert median(Vector([1, 4, 6, NaN, NaN])) == 4

    def test_median_date(self):
        assert median(Vector([D1, D2, D7, NaT])) == D2

    def test_median_nan(self):
        assert np.isnan(median(EMPTY_VECTOR))
        assert np.isnan(median(Vector([1, 4, NaN]), drop_na=False))

    @pytest.mark.parametrize("x", [[np.inf], [np.inf, np.inf], [1, np.inf, np.inf]])
    def test_median_weights_inf(self, x):
        assert median(Vector(x), weights=Vector([1] * len(x))) == np.inf

    def test_median_weights(self):
        assert median(Vector([1, 2, 3, 4]), weights=Vector([1, 1, 1, 1])) == 2.5
        assert median(Vector([1, 2, 3, 10]), weights=Vector([1, 1, 1, 5])) == 6.5
        assert median(Vector([D1, D3]), weights=Vector([1, 1])) == D2

    @pytest.mark.parametrize("drop_na", [True, False])
    def test_median_quantile_grouped_medium(self, drop_na):
        # Medium groups sort per group instead of all at once.
        rng = np.random.default_rng(1)
        g = np.repeat(np.arange(100), rng.integers(20, 100, 100))
        x = rng.normal(size=len(g))
        x[rng.random(len(g)) < 0.1] = NaN
        data = DataFrame(g=g, x=x)
        stat = data.group_by("g").aggregate(a=median("x", drop_na=drop_na), b=quantile("x", 0.3, drop_na=drop_na))
        f = np.nanquantile if drop_na else np.quantile
        expected = data.group_by("g").aggregate(a=lambda x: f(x.x, 0.5), b=lambda x: f(x.x, 0.3))
        assert np.allclose(stat.a, expected.a, equal_nan=True)
        assert np.allclose(stat.b, expected.b, equal_nan=True)

    def test_min(self):
        assert min(Vector([3, 2, 1])) == 1
        assert min(Vector([3, 2, NaN])) == 2
        assert min(Vector(["b", "c", "a"])) == "a"
        assert min(Vector([b"b", b"c", b"a"])) == b"a"

    def test_min_nan(self):
        assert np.isnan(min(EMPTY_VECTOR))
        assert np.isnan(min(Vector([3, 2, NaN]), drop_na=False))
        x = Vector(["b", None, "a"])
        assert min(x, drop_na=False) == x.na_value
        assert min(Vector([b"b", b"", b"a"]), drop_na=False) == b""
        data = DataFrame(g=[1, 1, 2, 2], s=["x", None, "a", "b"], b=[b"x", b"", b"a", b"b"])
        stat = data.group_by("g").aggregate(s=min("s", drop_na=False), b=min("b", drop_na=False))
        assert stat.s.tolist() == [None, "a"]
        assert stat.b.tolist() == [None, b"a"]

    def test_mode(self):
        assert mode(Vector([1])) == 1
        assert mode(Vector([1, 2])) == 1
        assert mode(Vector([1, 2, 2])) == 2
        assert mode(Vector([1, 2, 2, NaN])) == 2
        assert mode(Vector([1, 2, 2, NaN]), drop_na=False) == 2
        assert type(mode(Vector([1.5]))) is float
        assert mode(Vector([b"a", b"b", b"b"])) == b"b"

    def test_mode_grouped(self):
        data = DataFrame(g=[2, 1, 3, 2, 1, 3, 1, 2, 1], a=["c", NaS, "y", "a", NaS, "x", "b", "a", "b"])
        stat = data.group_by("g").aggregate(a=mode("a"), b=mode("a", drop_na=False))
        assert stat.a.tolist() == ["b", "a", "y"]
        assert stat.b.tolist() == [None, "a", "y"]
        data = data.group_by("g").modify(m=mode("a"))
        assert data.m.tolist() == ["a", "b", "y", "a", "b", "y", "b", "a", "b"]

    def test_mode_nan(self):
        assert np.isnan(mode(EMPTY_VECTOR))
        assert np.isnan(mode(Vector([NaN, NaN], float), drop_na=False))

    def test_mode_weights(self):
        assert mode(Vector([1, 2, 2]), weights=Vector([3, 1, 1])) == 1
        assert mode(Vector([1, 2, 2]), weights=Vector([2, 1, 1])) == 1
        assert mode(Vector([1, 2, 2]), weights=Vector([0.5, 0.5, 0.5])) == 2
        assert mode(Vector(["a", "b", "b"]), weights=Vector([3, 1, 1])) == "a"

    def test_mode_weights_not_vector_type_error(self):
        with pytest.raises(TypeError, match="Expected Vector for weights"):
            mode(Vector([1, 2]), weights=[1, 3])

    def test_mode_weights_grouped(self):
        data = DataFrame(g=[2, 1, 3, 2, 1, 3, 2, 1, 4],
                         x=["a", "c", "e", "b", "d", "f", "b", NaS, "g"],
                         w=[3, 1, NaN, 1, 2, 1, 1, 5, 0])

        stat = data.group_by("g").aggregate(a=mode("x", weights="w"), b=mode("x", weights="w", drop_na=False))
        assert stat.a.tolist() == ["d", "a", "f", None]
        assert stat.b.tolist() == [None, "a", None, None]

    def test_mode_weights_nan(self):
        assert mode(Vector([1, 2, NaN]), weights=Vector([1, NaN, 3])) == 1
        assert np.isnan(mode(Vector([1, 2]), weights=Vector([1, NaN]), drop_na=False))
        assert np.isnan(mode(Vector([1, 2]), weights=Vector([0, 0])))
        assert np.isnan(mode(EMPTY_VECTOR, weights=EMPTY_VECTOR))

    def test_nth(self):
        assert nth(Vector([1, 2, 3]), 0) == 1
        assert nth(Vector([NaN, 1, 2]), 0, drop_na=True) == 1
        assert nth(Vector(["a", "b"]), 1) == "b"

    def test_nth_grouped(self):
        data = DataFrame(g=[2, 1, 2, 1, 2], a=[1, 2, 3, 4, 5])
        stat = data.group_by("g").aggregate(a=nth("a", 2), b=max("a"), c=nth("a", 0), d=nth("a", -1, drop_na=True))
        assert stat.a.equal(Vector([NaN, 5.0]))
        assert stat.b.tolist() == [4, 5]
        assert stat.c.tolist() == [2, 1]
        assert stat.d.tolist() == [4, 5]

    def test_nth_nan(self):
        assert np.isnan(nth(EMPTY_VECTOR, 0))
        assert np.isnan(nth(Vector([NaN, 1, 2]), 0))

    @pytest.mark.parametrize("function", [mean, median, prod, std, sum, var, lambda x: quantile(x, 0.5)])
    @pytest.mark.parametrize("x", [["a", "b"], [b"a", b"b"], Vector([1, 2], object)])
    def test_numeric_non_number_type_error(self, function, x):
        with pytest.raises(TypeError, match="Can't calculate"):
            function(Vector(x))

    @pytest.mark.parametrize("function", [mean, median, prod, std, sum, var, lambda x: quantile(x, 0.5)])
    @pytest.mark.parametrize("x", [["a", "b"], [b"a", b"b"], Vector([1, 2], object)])
    def test_numeric_non_number_grouped_type_error(self, function, x):
        with pytest.raises(TypeError, match="Can't calculate"):
            DataFrame(g=[1, 1], a=x).group_by("g").aggregate(a=function("a"))

    def test_prod(self):
        assert prod(EMPTY_VECTOR) == 1
        assert prod(Vector([2])) == 2
        assert prod(Vector([2, 3])) == 6
        assert prod(Vector([2, 3, NaN])) == 6

    def test_prod_date_type_error(self):
        with pytest.raises(TypeError):
            prod(Vector([D1, D2]))

    def test_prod_date_grouped_type_error(self):
        with pytest.raises(TypeError):
            DataFrame(g=[1, 1], a=[D1, D2]).group_by("g").aggregate(a=prod("a"))

    def test_prod_nan(self):
        assert np.isnan(prod(Vector([2, 3, NaN]), drop_na=False))

    def test_quantile(self):
        assert quantile(Vector([1, 4, 6, 8, 5]), 0.5) == 5
        assert quantile(Vector([1, 4, 6, NaN, NaN]), 0.5) == 4

    @pytest.mark.parametrize("q", [-0.1, 1.1, np.nan, -np.inf, np.inf])
    def test_quantile_bad_q_value_error(self, q):
        with pytest.raises(ValueError, match="range"):
            quantile(Vector([10, 20]), q)

    @pytest.mark.parametrize("q", [-0.1, 1.1, np.nan, -np.inf, np.inf])
    def test_quantile_bad_q_grouped_value_error(self, q):
        data = DataFrame(g=[1, 1, 2, 2], x=[10, 20, 30, 40])
        with pytest.raises(ValueError, match="range"):
            data.group_by("g").aggregate(x=quantile("x", q))

    @pytest.mark.parametrize("q", [0, 0.0, 1, 1.0])
    def test_quantile_bounds(self, q):
        assert quantile(Vector([10, 20]), q) == (10 if q == 0 else 20)
        data = DataFrame(g=[1, 1, 2, 2], x=[10, 20, 30, 40])
        stat = data.group_by("g").aggregate(x=quantile("x", q))
        assert stat.x.tolist() == ([10, 30] if q == 0 else [20, 40])

    def test_quantile_date(self):
        assert quantile(Vector([D1, D3, NaT]), 0.5) == D2

    def test_quantile_nan(self):
        assert np.isnan(quantile(EMPTY_VECTOR, 0.5))
        assert np.isnan(quantile(Vector([1, 4, NaN]), 0.5, drop_na=False))

    @pytest.mark.parametrize("q", [0, 0.1, 0.25, 0.5, 0.9, 1])
    def test_quantile_weights_equal(self, q):
        x = np.random.default_rng(0).integers(0, 10, 1000).astype(float)
        assert np.isclose(quantile(Vector(x), q, weights=Vector(np.ones(1000))), np.quantile(x, q, method="hazen"))

    def test_quantile_weights(self):
        assert quantile(Vector([1, 2, 3, 10]), 0.25, weights=Vector([1, 1, 1, 5])) == 2.5
        assert quantile(Vector([1, 2, 3, 10]), 0.9, weights=Vector([1, 1, 1, 5])) == 10

    def test_quantile_weights_grouped(self):
        data = DataFrame(g=[1, 1, 2, 2, 3, 3], x=[1.0, 3.0, 5.0, 7.0, 1.0, 2.0], w=[1, 3, 0, 0, 1, 0])
        stat = data.group_by("g").aggregate(x=quantile("x", 0.5, weights="w"))
        assert stat.x.equal(Vector([2.5, NaN, 1.0]))

    def test_quantile_weights_grouped_precision(self):
        data = DataFrame(g=[1, 2, 2, 2], x=[0.0, 1.0, 2.0, 3.0], w=[1e12, 0.1, 0.2, 0.3])
        stat = data.group_by("g").aggregate(x=quantile("x", 0.5, weights="w"))
        assert np.isclose(stat.x[1], 2.4)

    def test_quantile_weights_nan(self):
        assert quantile(Vector([1, 2, NaN]), 0.5, weights=Vector([1, NaN, 1])) == 1
        assert np.isnan(quantile(Vector([1, 2]), 0.5, weights=Vector([1, NaN]), drop_na=False))
        assert np.isnan(quantile(Vector([1, 2]), 0.5, weights=Vector([0, 0])))

    def test_quantile_weights_ties(self):
        a = quantile(Vector([1, 2, 2, 3]), 0.3, weights=Vector([1, 5, 1, 1]))
        b = quantile(Vector([1, 2, 2, 3]), 0.3, weights=Vector([1, 1, 5, 1]))
        assert a == b

    def test_std(self):
        assert np.isclose(std(Vector([3, 6, 7])), 1.699673)
        assert np.isclose(std(Vector([3, 6, NaN])), 1.5)
        assert std(Vector([3])) == 0

    def test_std_date_type_error(self):
        with pytest.raises(TypeError):
            std(Vector([D1, D2]))

    def test_std_date_grouped_type_error(self):
        with pytest.raises(TypeError):
            DataFrame(g=[1, 1], a=[D1, D2]).group_by("g").aggregate(a=std("a"))

    def test_std_nan(self):
        assert np.isnan(std(EMPTY_VECTOR))
        assert np.isnan(std(Vector([1]), ddof=1))
        assert np.isnan(std(Vector([3, 6, NaN]), drop_na=False))

    def test_sum(self):
        assert sum(EMPTY_VECTOR) == 0
        assert sum(Vector([1])) == 1
        assert sum(Vector([1, 2])) == 3
        assert sum(Vector([1, 2, NaN])) == 3

    def test_sum_date_type_error(self):
        with pytest.raises(TypeError):
            sum(Vector([D1, D2]))

    def test_sum_date_grouped_type_error(self):
        with pytest.raises(TypeError):
            DataFrame(g=[1, 1], a=[D1, D2]).group_by("g").aggregate(a=sum("a"))

    def test_sum_nan(self):
        assert np.isnan(sum(Vector([1, 2, NaN]), drop_na=False))

    def test_var(self):
        assert np.isclose(var(Vector([3, 6, 7])), 2.888889)
        assert np.isclose(var(Vector([3, 6, NaN])), 2.25)
        assert var(Vector([3])) == 0

    def test_var_date_type_error(self):
        with pytest.raises(TypeError):
            var(Vector([D1, D2]))

    def test_var_date_grouped_type_error(self):
        with pytest.raises(TypeError):
            DataFrame(g=[1, 1], a=[D1, D2]).group_by("g").aggregate(a=var("a"))

    def test_var_nan(self):
        assert np.isnan(var(EMPTY_VECTOR))
        assert np.isnan(var(Vector([1]), ddof=1))
        assert np.isnan(var(Vector([3, 6, NaN]), drop_na=False))
