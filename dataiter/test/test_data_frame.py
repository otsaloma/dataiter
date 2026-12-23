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

import collections
import dataiter as di
import datetime
import itertools
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import weakref

from concurrent.futures import ThreadPoolExecutor
from dataiter import DataFrame
from dataiter import DataFrameColumn
from dataiter import NEXT
from dataiter import PREVIOUS
from dataiter import test
from dataiter import Vector
from unittest.mock import patch

class TestDataFrameColumn:

    def test___init___given_array(self):
        column = DataFrameColumn(np.array([1, 2, 3]))
        assert column.tolist() == [1, 2, 3]

    def test___init___given_iterator(self):
        column = DataFrameColumn(range(3))
        assert column.tolist() == [0, 1, 2]
        column = DataFrameColumn(x for x in range(3))
        assert column.tolist() == [0, 1, 2]
        column = DataFrameColumn(map(lambda x: x, range(3)))
        assert column.tolist() == [0, 1, 2]

    def test___init___given_list(self):
        column = DataFrameColumn([1, 2, 3])
        assert column.tolist() == [1, 2, 3]

    def test__init___given_scalar(self):
        column = DataFrameColumn(1)
        assert column.tolist() == [1]

    def test___init___with_dtype(self):
        column = DataFrameColumn([1, 2, 3], dtype=float)
        assert column.is_float()

    def test__init___with_nrow(self):
        column = DataFrameColumn([1], nrow=3)
        assert column.tolist() == [1, 1, 1]

    def test_nrow(self):
        assert DataFrameColumn([1, 2, 3]).nrow == 3

class TestDataFrame:

    def test___init___broadcast(self):
        data = DataFrame(a=[1, 2, 3], b=[1], c=1)
        assert data.a.tolist() == [1, 2, 3]
        assert data.b.tolist() == [1, 1, 1]
        assert data.c.tolist() == [1, 1, 1]

    def test___init___broadcast_value_error(self):
        with pytest.raises(ValueError, match="'b'.* length 2 to 3 rows"):
            DataFrame(a=[1, 2, 3], b=[1, 2])

    def test___init___empty(self):
        data = DataFrame()
        assert data.nrow == 0
        assert data.ncol == 0
        assert not data.columns
        assert not data.colnames

    def test___init___given_data_frame_column(self):
        data = DataFrame(a=DataFrameColumn([1, 2, 3]))
        assert data.a.tolist() == [1, 2, 3]

    def test___init___given_list(self):
        data = DataFrame(a=[1, 2, 3])
        assert data.a.tolist() == [1, 2, 3]

    def test___init___reserved_names(self):
        # Columns names that conflict with method names should
        # not be made attributes, only accessible as keys.
        data = DataFrame(items=[1, 2, 3])
        assert callable(data.items)
        assert not callable(data["items"])

    def test___delattr__(self):
        data = DataFrame(a=[1, 2, 3])
        assert "a" in data
        del data.a
        assert "a" not in data

    def test___eq__(self):
        data = test.data_frame("vehicles.csv")
        assert data == data.copy()
        assert data == data.deepcopy()

    def test___getattr__(self):
        data = test.data_frame("vehicles.csv")
        assert data.make is data["make"]

    def test___dir__(self):
        data = DataFrame(a=[1, 2, 3], items=[1, 2, 3])
        data["b c"] = 1
        names = dir(data)
        assert "a" in names
        assert "b c" not in names
        assert names.count("items") == 1
        assert "left_join" in names

    def test___setattr__(self):
        data = test.data_frame("vehicles.csv")
        assert "test" not in data
        data.test = 1
        assert "test" in data

    def test___setitem__(self):
        data = test.data_frame("vehicles.csv")
        assert "test" not in data
        data["test"] = 1
        assert "test" in data

    def test___setitem___broadcast_value_error(self):
        data = DataFrame(a=[1, 2, 3])
        with pytest.raises(ValueError, match="'b'.* length 2 to 3 rows"):
            data["b"] = [1, 2]

    def test___setitem___broadcast_modify_value_error(self):
        data = DataFrame(a=[1, 2, 3])
        with pytest.raises(ValueError, match="'b'.* length 2 to 3 rows"):
            data.modify(b=[1, 2])

    def test_aggregate(self):
        data = test.data_frame("vehicles.csv")
        data = data.filter_out(data.cyl.is_na())
        data = data.filter_out(data.displ.is_na())
        stat = (data
                .group_by("make", "model")
                .aggregate(cyl=di.median("cyl"),
                           displ=di.mean("displ")))

        assert stat.nrow == 3240
        assert stat.ncol == 4
        assert stat.sort(make=1, model=1) == stat
        assert np.isclose(np.sum(stat.cyl), 19964.5, atol=0.1)
        assert np.isclose(np.sum(stat.displ), 11430.1, atol=0.1)

    def test_aggregate_bytes_missing(self):
        data = DataFrame(g=np.array([b"b", b"", b"a", b"b"]), x=[1, 2, 3, 4])
        stat = data.group_by("g").aggregate(x=di.sum("x"))
        assert stat.g.tolist() == [b"a", b"b", None]
        assert stat.x.tolist() == [3, 5, 2]

    @pytest.mark.parametrize("values", [[3.0, np.nan, -1.0, 3.0, -0.0, 0.0, 2.0**53],
                                        [3.5, np.nan, -1.0, 3.5, -0.0, 0.0, np.inf]])
    @pytest.mark.parametrize("repeat", [1, 1000])
    def test_aggregate_float(self, values, repeat):
        values = values * repeat
        data = DataFrame(g=values, x=range(len(values)))
        stat = data.group_by("g").aggregate(x=di.sum("x"))
        expected = sorted(set(x for x in values if not np.isnan(x)))
        assert stat.g.tolist() == expected + [None]
        assert stat.x.tolist() == ([sum(i for i, x in enumerate(values) if x == g) for g in expected] +
                                   [sum(i for i, x in enumerate(values) if np.isnan(x))])

    @pytest.mark.parametrize("by", [("a", "b"), ("b", "a"), ("a", "c"), ("c", "a")])
    def test_aggregate_large_integers_overflowing(self, by):
        rng = np.random.default_rng(0)
        data = DataFrame(a=rng.integers(0, 3, 10000),
                         b=rng.choice([0, 5, 2**61], 10000),
                         c=rng.choice([-2**62, 0, 2**62], 10000))
        stat = data.group_by(*by).aggregate(n=di.count())
        expected = data.sort(**dict.fromkeys(by, 1)).unique(*by)
        assert stat.select(*by) == expected.select(*by)
        assert stat.n.sum() == data.nrow
        assert stat.n.tolist() == [((data[by[0]] == x) & (data[by[1]] == y)).sum()
                                   for x, y in zip(stat[by[0]].tolist(), stat[by[1]].tolist())]

    def test_aggregate_large_integers_overflowing_unique(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 2**50, 10000)
        a[::10] = a[1::10]
        data = DataFrame(a=a, b=rng.choice([0, 2**40], 10000))
        stat = data.group_by("a", "b").aggregate(n=di.count())
        expected = data.sort(a=1, b=1).unique("a", "b")
        assert stat.select("a", "b") == expected.select("a", "b")
        assert stat.n.sum() == data.nrow

    def test_aggregate_function(self):
        def function(x):
            values = x.x.tolist()
            x.x[:] = 0
            return str(values)
        orig = DataFrame(g=["b", "a", "b", "a", "b"], x=[1, 2, 3, 4, 5])
        stat = orig.group_by("g").aggregate(x=function)
        assert stat.g.tolist() == ["a", "b"]
        assert stat.x.tolist() == ["[2, 4]", "[1, 3, 5]"]
        assert orig.x.tolist() == [1, 2, 3, 4, 5]

    def test_aggregate_sorted(self):
        orig = DataFrame(g=["a", "a", "b", "b", "b"], x=[1, 2, 3, 4, 5])
        stat = orig.group_by("g").aggregate(s=di.sum("x"), f=di.first("x"), u=di.count_unique("x"))
        assert stat.g.tolist() == ["a", "b"]
        assert stat.s.tolist() == [3, 12]
        assert stat.f.tolist() == [1, 3]
        assert stat.u.tolist() == [2, 3]
        assert orig.x.tolist() == [1, 2, 3, 4, 5]

    def test_aggregate_ungrouped(self):
        data = test.data_frame("downloads.csv")
        stat = data.aggregate(n=di.count(), downloads=lambda x: x.downloads.sum())
        assert stat.nrow == 1
        assert stat.n[0] == data.nrow
        assert stat.downloads[0] == data.downloads.sum()

    def test_anti_join(self):
        orig = test.data_frame("downloads.csv")
        holidays = test.data_frame("holidays.csv")
        data = orig.anti_join(holidays, "date")
        assert data.nrow == 870
        assert data.ncol == orig.ncol
        assert np.sum(data.downloads) == 523109256

    def test_anti_join_multiple(self):
        a = DataFrame(k=[1, 2, 3, np.nan, 2], x=[1, 2, 3, 4, 5])
        b = DataFrame(k=[2, 1, 2, np.nan])
        assert a.anti_join(b, "k").x.tolist() == [3, 4]

    def test_anti_join_incompatible_types_type_error(self):
        a = DataFrame(k=[1, 2, 3, np.nan, 2], x=[1, 2, 3, 4, 5])
        with pytest.raises(TypeError):
            a.anti_join(DataFrame(k=["1"]), "k")

    def test_cbind(self):
        data1 = test.data_frame("vehicles.csv")
        data2 = test.data_frame("vehicles.csv")
        data1.colnames = [x + "1" for x in data1.colnames]
        data2.colnames = [x + "2" for x in data2.colnames]
        data = data1.cbind(data2)
        assert data.nrow == data1.nrow
        assert data.ncol == data1.ncol + data2.ncol

    def test_cbind_broadcast(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.cbind(DataFrame(test=1))
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol + 1
        assert np.all(data.test == 1)
        assert data.unselect("test") == orig

    def test_clear(self):
        data = test.data_frame("vehicles.csv")
        assert not data.clear()

    def test_colnames(self):
        data = test.data_frame("downloads.csv")
        assert data.colnames == ["category", "date", "downloads"]

    def test_colnames_set(self):
        data = test.data_frame("downloads.csv")
        data.colnames = ["a", "b", "c"]
        assert data.colnames == ["a", "b", "c"]

    def test_colnames_set_again(self):
        data = test.data_frame("downloads.csv")
        data.colnames = ["a", "b", "c"]
        assert data.colnames == ["a", "b", "c"]
        data.colnames = ["a", "b", "c"]
        assert data.colnames == ["a", "b", "c"]

    def test_colnames_set_reserved(self):
        # One should be able to use column names that clash with
        # method names without any error setting or deleting attributes.
        data = test.data_frame("downloads.csv")
        data.colnames = ["a", "count", "update"]
        assert data.colnames == ["a", "count", "update"]
        assert callable(data.count)
        assert callable(data.update)
        data.colnames = ["a", "b", "c"]
        assert data.colnames == ["a", "b", "c"]
        assert callable(data.count)
        assert callable(data.update)

    def test_columns(self):
        data = test.data_frame("downloads.csv")
        assert data.columns == [data.category, data.date, data.downloads]

    def test_compare(self):
        old = test.data_frame("vehicles.csv")
        new = old.modify(hwy=lambda x: np.minimum(100, x.hwy))
        added, removed, changed = new.compare(old, "id")
        assert added.nrow == 0
        assert removed.nrow == 0
        assert changed.nrow == 9
        assert all(changed.column == "hwy")

    def test_compare_added_removed(self):
        old = DataFrame(a=[1, 2, 3, 4], b=["w", "x", "y", "z"])
        new = DataFrame(a=[5, 4, 2, 6], b=["v", "z", "x", "u"])
        added, removed, changed = new.compare(old, "a")
        assert added == DataFrame(a=[5, 6], b=["v", "u"])
        assert removed == DataFrame(a=[1, 3], b=["w", "y"])
        assert changed.nrow == 0
        added, removed, changed = new.compare(old.head(0), "a")
        assert added == new
        assert removed.nrow == 0

    def test_compare_not_unique_new_value_error(self):
        old = DataFrame(a=[1, 2, 3])
        new = DataFrame(a=[1, 1, 2])
        with pytest.raises(ValueError):
            new.compare(old, "a")

    def test_compare_not_unique_old_value_error(self):
        old = DataFrame(a=[1, 1, 2])
        new = DataFrame(a=[1, 2, 3])
        with pytest.raises(ValueError):
            new.compare(old, "a")

    def test_compare_equal(self):
        data = test.data_frame("vehicles.csv")
        added, removed, changed = data.compare(data, "id")
        assert added.nrow == 0
        assert removed.nrow == 0
        assert changed.nrow == 0
        assert added.colnames == data.colnames
        assert removed.colnames == data.colnames
        assert changed.colnames == ["id", "column", "xvalue", "yvalue"]
        assert changed.id.dtype == data.id.dtype
        assert changed.column.is_string()

    def test_compare_na(self):
        old = DataFrame(a=[1, 1, 2], b=["x", "", ""], c=[1, 2, 3])
        new = old.modify(c=[1, 5, 3])
        added, removed, changed = new.compare(old, "a", "b")
        assert added.nrow == 0
        assert removed.nrow == 0
        assert changed.nrow == 1
        assert changed.a.tolist() == [1]
        assert changed.b.tolist() == [None]
        assert changed.xvalue.tolist() == [5]

    def test_compare_na_values_and_missing_columns(self):
        old = DataFrame(a=[1, 2, 3], b=[np.nan, np.nan, 1.0], c=["x", "", ""])
        new = old.modify(b=[np.nan, 5.0, 1.0], d=[1, 2, 3]).unselect("c")
        added, removed, changed = new.compare(old, "a")
        assert changed.a.tolist() == [1, 1, 2, 2, 3]
        assert changed.column.tolist() == ["d", "c", "b", "d", "d"]

    def test_compare_dtypes(self):
        old = DataFrame(a=[1, 2], b=[1.0, 2.0], c=[1.5, 2.5], d=[1, 2])
        added, removed, changed = old.modify(b=[3.0, 4.0], c=[1.5, 5.0]).compare(old, "a")
        assert changed.column.tolist() == ["b", "b", "c"]
        assert changed.xvalue.tolist() == [3.0, 4.0, 5.0]
        assert changed.xvalue.is_float()
        added, removed, changed = old.modify(b=[3.0, 2.0], d=[1, 5]).compare(old, "a")
        assert changed.xvalue.tolist() == [3.0, 5.0]
        assert changed.xvalue.is_float()

    def test_compare_order(self):
        old = DataFrame(a=[1, 2], b=[1, 2], c=[1, 2])
        new = old.modify(b=[3, 4], c=[3, 4])
        added, removed, changed = new.compare(old, "a")
        assert changed.a.tolist() == [1, 1, 2, 2]
        assert changed.column.tolist() == ["b", "c", "b", "c"]

    def test_compare_name_clash(self):
        old = DataFrame(column=[1, 2], xvalue=[1, 2], a=[1, 2])
        new = old.modify(a=[1, 3])
        added, removed, changed = new.compare(old, "column", "xvalue")
        assert changed.colnames == ["column_", "xvalue_", "column", "xvalue", "yvalue"]
        assert changed.column_.tolist() == [2]
        assert changed.column.tolist() == ["a"]
        added, removed, changed = old.compare(old, "column", "xvalue")
        assert changed.colnames == ["column_", "xvalue_", "column", "xvalue", "yvalue"]

    def test_copy(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.copy()
        assert data == orig
        assert data is not orig

    def test_count(self):
        data = test.data_frame("listings.csv")
        stat = data.count("hood")
        assert stat.hood.equal(data.hood.unique().sort())
        assert stat.n.sum() == data.nrow

    def test_count_n_exists(self):
        data = test.data_frame("listings.csv")
        stat1 = data.count("zipcode")
        stat2 = data.count("zipcode").count("n")
        assert stat1.colnames == ["zipcode", "n"]
        assert stat2.colnames == ["n_", "n"]
        assert stat2.nrow == len(stat1.n.unique())
        assert sum(stat2.n) == stat1.nrow

    def test_count_parallel(self):
        # Columns are encoded in threads, which sort unique strings in further
        # threads. With a small pool, all threads could end up waiting.
        rng = np.random.default_rng(0)
        data = DataFrame(**{x: rng.integers(0, 100_000, 100_000).astype(str).astype(di.dtypes.string) for x in "abcd"})
        pool = ThreadPoolExecutor(2)
        with patch("dataiter.util.get_executor", lambda: pool):
            stat = data.count("a", "b", "c", "d")
        expected = sorted(collections.Counter(zip(*[data[x].tolist() for x in "abcd"])).items())
        assert list(zip(stat.a, stat.b, stat.c, stat.d)) == [x for x, n in expected]
        assert stat.n.tolist() == [n for x, n in expected]

    def test_deepcopy(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.copy()
        assert data == orig
        assert data is not orig

    def test_drop_na(self):
        data = test.data_frame("listings.csv")
        data = data.drop_na("sqft")
        assert data.nrow == 396
        assert not (data.sqft.is_na()).any()

    def test_drop_na_all(self):
        data = DataFrame(a=[1, None, 3], b=["x", "y", ""])
        assert data.drop_na().a.tolist() == [1]

    def test_expand_grid(self):
        data = DataFrame.expand_grid(x=[1, 2], y=["a", "b", "c"])
        assert data.colnames == ["x", "y"]
        assert data.x.tolist() == [1, 1, 1, 2, 2, 2]
        assert data.y.tolist() == ["a", "b", "c", "a", "b", "c"]

    def test_explode_given_sep(self):
        data = DataFrame(id=[1, 2, 3], x=["a,b", "", "c"])
        for sep in [",", ", "]:
            data.x = data.x.str.replace(",", sep)
            result = data.explode("x", sep=sep)
            assert result.id.tolist() == [1, 1, 2, 3]
            assert result.x.tolist() == ["a", "b", None, "c"]
            assert result.x.is_string()

    @pytest.mark.parametrize("repetitive", [False, True])
    def test_explode_given_sep_large(self, repetitive):
        data = DataFrame(x=[f"{i % 10 if repetitive else i},,b" for i in range(50_000)])
        result = data.explode("x", sep=",")
        assert result.nrow == 150_000
        assert result.x.is_string()
        assert result.x[:3].tolist() == ["0", None, "b"]
        assert result.x[-3:].tolist() == ["9" if repetitive else "49999", None, "b"]

    def test_explode_given_sep_overlapping(self):
        data = DataFrame(x=["a,,,b"])
        assert data.explode("x", sep=",,").x.tolist() == ["a", ",b"]

    def test_explode_given_sequences(self):
        data = DataFrame(id=[1, 2, 3, 4], x=["[1, 2]", "null", "[]", "[3, null]"])
        data.x = data.x.map(json.loads)
        result = data.explode("x")
        assert result.id.tolist() == [1, 1, 2, 3, 4, 4]
        assert result.x.is_float()
        assert np.array_equal(result.x, [1, 2, np.nan, np.nan, 3, np.nan], equal_nan=True)
        assert data.explode("x", dtype=int).x.is_float()
        assert data.filter(id=1).explode("x", dtype=int).x.tolist() == [1, 2]

    def test_filter_given_rows(self):
        data = test.data_frame("vehicles.csv")
        data = data.filter(data.make == "Saab")
        assert data.nrow == 424
        assert np.all(data.make == "Saab")
        assert np.sum(data.hwy) == 10672

    def test_filter_given_colname_value_pairs(self):
        data = test.data_frame("vehicles.csv")
        data = data.filter(make="Saab")
        assert data.nrow == 424
        assert np.all(data.make == "Saab")
        assert np.sum(data.hwy) == 10672

    def test_filter_given_rows_and_colname_value_pairs(self):
        data = DataFrame(x=["a", "b", "a", "b"], y=[1, 2, 3, 4])
        assert data.filter(data.y > 1, x="a").y.tolist() == [3]
        assert data.filter(lambda x: x.y > 1, x="a").y.tolist() == [3]
        assert data.filter_out(lambda x: x.y > 1, x="a").y.tolist() == [1, 2, 4]

    def test_filter_group_wise_and_colname_value_pairs(self):
        data = DataFrame(g=[1, 3, 3, 2, 3, 2], x=[1, 5, 9, 2, 3, 7])
        data = data.group_by("g").filter(lambda x: x.x == x.x.max(), g=[2, 3])
        assert data.g.tolist() == [3, 2]
        assert data.x.tolist() == [9, 7]

    def test_filter_given_colname_sequence_pairs(self):
        data = DataFrame(x=["a", "b", "c", "d"], y=[1, 2, 3, 4])
        for value in [["a", "c"], ("a", "c"), {"a", "c"}, np.array(["a", "c"]), Vector(["a", "c"])]:
            assert data.filter(x=value).y.tolist() == [1, 3]
        assert data.filter(x=["a", "c"], y=3).y.tolist() == [3]
        assert data.filter_out(x=["a", "c"]).y.tolist() == [2, 4]

    def test_filter_given_colname_long_sequence_pairs(self):
        data = test.data_frame("vehicles.csv")
        makes = data.make.unique()[:20].tolist()
        expected = data.filter(np.isin(data.make, makes))
        assert data.filter(make=makes) == expected
        assert data.filter(make=iter(makes)) == expected

    def test_filter_group_wise(self):
        data = DataFrame(g=[1, 3, 3, 2, 3, 2], x=[1, 5, 9, 2, 3, 7])
        data = data.group_by("g").filter(lambda x: x.x == x.x.max())
        assert data.g.tolist() == [1, 3, 2]
        assert data.x.tolist() == [1, 9, 7]

    def test_filter_group_wise_scalar(self):
        data = DataFrame(g=[1, 3, 3, 2, 3, 2], x=[1, 5, 9, 2, 3, 7])
        data = data.group_by("g").filter(lambda x: x.nrow > 1)
        assert data.g.tolist() == [3, 3, 2, 3, 2]

    def test_filter_out_group_wise(self):
        data = DataFrame(g=[1, 3, 3, 2, 3, 2], x=[1, 5, 9, 2, 3, 7])
        data = data.group_by("g").filter_out(lambda x: x.x == x.x.max())
        assert data.g.tolist() == [3, 2, 3]
        assert data.x.tolist() == [5, 2, 3]

    def test_filter_out_given_rows(self):
        data = test.data_frame("vehicles.csv")
        data = data.filter_out(data.make == "Saab")
        assert data.nrow == 33018
        assert np.all(data.make != "Saab")
        assert np.sum(data.hwy) == 776930

    def test_filter_out_given_colname_value_pairs(self):
        data = test.data_frame("vehicles.csv")
        data = data.filter_out(make="Saab")
        assert data.nrow == 33018
        assert np.all(data.make != "Saab")
        assert np.sum(data.hwy) == 776930

    def test_from_arrow(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.to_arrow()
        assert isinstance(data, pa.Table)
        assert data.num_rows == orig.nrow
        assert data.num_columns == orig.ncol
        data = DataFrame.from_arrow(data)
        assert data == orig

    def test_from_arrow_writeable(self):
        a = pa.chunked_array([[1, 2, 3]])
        b = pa.chunked_array([[1, 2], [3]])
        data = DataFrame.from_arrow(pa.table({"a": a, "b": b}))
        assert data.a.flags.writeable
        assert data.b.flags.writeable
        data.a[0] = data.b[0] = 9
        assert a.to_pylist() == [1, 2, 3]
        assert b.to_pylist() == [1, 2, 3]

    def test_from_arrow_memory_pool(self):
        table = pa.table({
            "a": pa.chunked_array([[1, 2], [3, 4]]),
            "b": pa.chunked_array([[1, 2], [3, None]]),
            "c": pa.chunked_array([[1.5], [None, 2.5, 3.5]]),
            "d": pa.chunked_array([[True], [False, None, True]]),
            "e": pa.chunked_array([pa.array([1, 2], pa.timestamp("s"))] * 2),
            "f": pa.chunked_array([pa.array([1, None], pa.duration("s"))] * 2),
            "g": pa.chunked_array([pa.array([1, 2], pa.date32())] * 2),
        })
        pool = pa.default_memory_pool()
        start = pool.bytes_allocated()
        data = DataFrame.from_arrow(table)
        assert pool.bytes_allocated() == start
        assert data.a.tolist() == [1, 2, 3, 4]
        assert data.b.tolist() == [1.0, 2.0, 3.0, None]
        assert data.c.tolist() == [1.5, None, 2.5, 3.5]
        assert data.d.tolist() == [True, False, None, True]
        assert data.e.dtype == np.dtype("datetime64[s]")
        assert data.f.dtype == np.dtype("timedelta64[s]")
        assert data.f.tolist()[1] is None
        assert data.g.dtype == np.dtype("datetime64[D]")

    def test_from_arrow_dtypes_missing_key_error(self):
        data = DataFrame(a=[1]).to_arrow()
        with pytest.raises(KeyError, match="b"):
            DataFrame.from_arrow(data, dtypes={"b": str})

    def test_from_arrow_decimal(self):
        import decimal
        values = [decimal.Decimal("1.10"), None, decimal.Decimal("123456789.25")]
        table = pa.table({"a": pa.array(values, pa.decimal128(12, 2))})
        data = DataFrame.from_arrow(table)
        assert data.a.is_float()
        assert data.a.tolist() == [1.1, None, 123456789.25]
        data = DataFrame.from_arrow(table, dtypes={"a": object})
        assert data.a.tolist() == values

    @pytest.mark.parametrize("n", [1, 100_000])
    def test_from_arrow_dictionary(self, n):
        a = pa.array(["a", None, "b"] * n).dictionary_encode()
        b = pa.array(["c", "a", None] * n).dictionary_encode()
        table = pa.table({"x": pa.chunked_array([a, b])})
        data = DataFrame.from_arrow(table)
        assert data.x.is_string()
        assert data.x.tolist() == ["a", None, "b"] * n + ["c", "a", None] * n
        data = DataFrame.from_arrow(pa.table({"x": a.slice(0, 0)}))
        assert data.x.is_string()
        assert data.nrow == 0
        values = [str(i) for i in range(128)] + [None]
        c = pa.array(values).cast(pa.dictionary(pa.int8(), pa.string()))
        data = DataFrame.from_arrow(pa.table({"x": c}))
        assert data.x.tolist() == values

    @pytest.mark.parametrize("values", [
        [True, None, False],
        [1, None, 2],
        [datetime.date(2020, 1, 1), None],
        [datetime.datetime(2020, 1, 1, 12), None],
        [datetime.time(12, 30), None],
        [datetime.timedelta(days=1), None],
    ])
    def test_from_arrow_dictionary_not_string(self, values):
        a = pa.array(values)
        data = DataFrame.from_arrow(pa.table({"a": a.dictionary_encode()}))
        assert data == DataFrame.from_arrow(pa.table({"a": a}))

    def test_from_arrow_duplicate_names(self):
        table = pa.table([pa.array([1]), pa.array([2])], names=["a", "a"])
        data = DataFrame.from_arrow(table)
        assert data == DataFrame(a=[1], a_1=[2])

    def test_from_arrow_interval(self):
        values = [(1, 2, 3000), None, (0, -1, 0)]
        table = pa.table({"a": pa.array(values, pa.month_day_nano_interval())})
        data = DataFrame.from_arrow(table)
        assert data.a.is_timedelta()
        assert data.a.tolist() == [
            datetime.timedelta(days=32, microseconds=3),
            None,
            datetime.timedelta(days=-1),
        ]

    @pytest.mark.filterwarnings("error")
    def test_from_arrow_int_with_missing(self):
        table = pa.table({"a": pa.array([1, None])})
        data = DataFrame.from_arrow(table, dtypes={"a": int})
        assert data.a.is_float()
        assert data.a.tolist() == [1.0, None]
        data = DataFrame.from_pandas(table.to_pandas(), dtypes={"a": int})
        assert data.a.is_float()
        assert data.a.tolist() == [1.0, None]

    def test_from_arrow_list(self):
        orig = DataFrame(a=[[1, 2], None, []], b=[[1, 2], [3, 4], [5, 6]])
        data = DataFrame.from_arrow(orig.to_arrow())
        assert data.a.is_object()
        assert data.a.tolist() == [[1, 2], None, []]
        assert data.b.tolist() == [[1, 2], [3, 4], [5, 6]]
        array = pa.array([[1, 2], [3, 4]], pa.list_(pa.int64(), 2))
        data = DataFrame.from_arrow(pa.table({"a": array}))
        assert data.a.tolist() == [[1, 2], [3, 4]]

    def test_from_arrow_map(self):
        type = pa.map_(pa.string(), pa.int64())
        a = pa.array([[("x", 1), ("y", 2)], None, []], type)
        b = pa.array([[("x", 1)], [("y", 2)], [("z", 3)]], type)
        data = DataFrame.from_arrow(pa.table({"a": a, "b": b}))
        assert data.a.is_object()
        assert data.a.tolist() == [{"x": 1, "y": 2}, None, {}]
        assert data.b.tolist() == [{"x": 1}, {"y": 2}, {"z": 3}]

    def test_from_arrow_nanoseconds(self):
        time = pa.array([1767332184539000000, None], pa.timestamp("ns"))
        table = pa.table({"time": time, "duration": pa.compute.subtract(time, time[0])})
        for dtypes in [{}, {"time": np.datetime64, "duration": np.timedelta64}]:
            data = DataFrame.from_arrow(table, dtypes=dtypes)
            assert data.time.dtype == np.dtype("datetime64[us]")
            assert data.duration.dtype == np.dtype("timedelta64[us]")
        data = DataFrame.from_arrow(table, dtypes={"time": "datetime64[ns]"})
        assert data.time.dtype == np.dtype("datetime64[ns]")

    def test_from_arrow_datetimes_from_strings(self):
        table = pa.table({"a": pa.array(["2020-01-01", "", None, "2024-02-29"])})
        data = DataFrame.from_arrow(table, dtypes={"a": "datetime64[D]"})
        assert data.a.tolist() == [datetime.date(2020, 1, 1), None, None, datetime.date(2024, 2, 29)]
        table = pa.table({"a": pa.array(["2020-01-01", "", None]).dictionary_encode()})
        assert DataFrame.from_arrow(table, dtypes={"a": "datetime64[D]"}).a.tolist() == [datetime.date(2020, 1, 1), None, None]
        table = pa.table({"a": pa.array(["2020-01-01T12:34:56", "2020-01-01T12:34:56.123456", None])})
        assert DataFrame.from_arrow(table, dtypes={"a": "datetime64[us]"}).a.tolist() == [
            datetime.datetime(2020, 1, 1, 12, 34, 56), datetime.datetime(2020, 1, 1, 12, 34, 56, 123456), None]
        table = pa.table({"a": pa.array(["2020-01-01T12:34:56Z", "2020-01-01T12:34:56+02:00", None])})
        assert DataFrame.from_arrow(table, dtypes={"a": "datetime64[s]"}).a.tolist() == [
            datetime.datetime(2020, 1, 1, 12, 34, 56), datetime.datetime(2020, 1, 1, 10, 34, 56), None]

    @pytest.mark.parametrize("bad", ["nope", "20200101", "0000-01-01"])
    def test_from_arrow_datetimes_from_strings_value_error(self, bad):
        table = pa.table({"a": pa.array(["2020-01-01", bad])})
        with pytest.raises(ValueError) as error:
            DataFrame.from_arrow(table, dtypes={"a": "datetime64[D]"})
        assert error.value.__notes__ == ["Column: a"]

    def test_from_arrow_numbers_from_strings(self):
        table = pa.table({"a": pa.array(["1", "", None, "2"])})
        assert DataFrame.from_arrow(table, dtypes={"a": float}).a.tolist() == [1.0, None, None, 2.0]
        table = pa.table({"a": pa.array(["1", "2"]).dictionary_encode()})
        data = DataFrame.from_arrow(table, dtypes={"a": np.int32})
        assert data.a.dtype == np.int32
        assert data.a.tolist() == [1, 2]
        table = pa.table({"a": pa.array(["1", "", None, " 2", "+3"])})
        data = DataFrame.from_arrow(table, dtypes={"a": float})
        assert data.a.tolist() == [1.0, None, None, 2.0, 3.0]
        data = DataFrame.from_arrow(table, dtypes={"a": int})
        assert data.a.is_float()
        assert data.a.tolist() == [1.0, None, None, 2.0, 3.0]
        data = DataFrame.from_arrow(table.slice(3), dtypes={"a": int})
        assert data.a.is_integer()

    def test_from_arrow_numbers_from_strings_value_error(self):
        table = pa.table({"a": pa.array(["1", "", "E2"])})
        with pytest.raises(ValueError, match="'E2'") as error:
            DataFrame.from_arrow(table, dtypes={"a": float})
        assert error.value.__notes__ == ["Column: a"]

    @pytest.mark.parametrize("type", [pa.binary(), pa.large_binary()])
    def test_from_arrow_numbers_from_bytes(self, type):
        table = pa.table({"a": pa.array([b"1", b"", None, b"2"], type)})
        data = DataFrame.from_arrow(table, dtypes={"a": float})
        assert data.a.tolist() == [1.0, None, None, 2.0]
        data = DataFrame.from_arrow(table.slice(3), dtypes={"a": int})
        assert data.a.is_integer()
        assert data.a.tolist() == [2]

    def test_from_arrow_null(self):
        table = pa.table({"a": pa.nulls(2)})
        data = DataFrame.from_arrow(table)
        assert data.a.is_float()
        assert data.a.is_na().all()
        data = DataFrame.from_arrow(table, dtypes={"a": object})
        assert data.a.is_object()

    def test_from_arrow_bytes_missing(self):
        orig = DataFrame(a=[b"x", None])
        data = DataFrame.from_arrow(orig.to_arrow())
        assert data.a.is_bytes()
        assert data.a.tolist() == [b"x", None]

    def test_from_arrow_string_first_missing(self):
        orig = DataFrame(a=["", "x"])
        data = DataFrame.from_arrow(orig.to_arrow())
        assert data.a.is_string()
        assert data.a.tolist() == [None, "x"]

    @pytest.mark.parametrize("repetitive", [False, True])
    def test_from_arrow_strings_large_missing(self, repetitive):
        values = [None if i % 3 == 0 else str(i % 10 if repetitive else i) for i in range(1_500_000)]
        table = pa.table({"a": pa.chunked_array([values[:700_000], values[700_000:]])})
        data = DataFrame.from_arrow(table)
        assert data.a.is_string()
        assert data.a.tolist() == values

    def test_from_arrow_time(self):
        table = pa.table({"a": pa.array([datetime.time(16, 6, 30), None], pa.time32("s"))})
        data = DataFrame.from_arrow(table)
        assert data.a.is_string()
        assert data.a.tolist() == ["16:06:30", None]

    def test_from_arrow_time_zeros(self):
        a = pa.array([datetime.time(16, 6), datetime.time(8, 0, 30, 500000)], pa.time64("us"))
        b = pa.array([datetime.time(16, 6), datetime.time(8, 0)], pa.time64("us"))
        data = DataFrame.from_arrow(pa.table({"a": a, "b": b}))
        assert data.a.tolist() == ["16:06:00.000000", "08:00:30.500000"]
        assert data.b.tolist() == ["16:06:00", "08:00:00"]

    def test_from_arrow_timezone(self):
        values = [datetime.datetime(2025, 1, 1, 10), datetime.datetime(2025, 7, 1, 10), None]
        a = pa.array(values, pa.timestamp("s", tz="Europe/Helsinki"))
        b = pa.array(values, pa.timestamp("s", tz="+03:00"))
        table = pa.table({"a": a, "b": b})
        data = DataFrame.from_arrow(table)
        assert data.a.tolist() == [datetime.datetime(2025, 1, 1, 12), datetime.datetime(2025, 7, 1, 13), None]
        assert data.b.tolist() == [datetime.datetime(2025, 1, 1, 13), datetime.datetime(2025, 7, 1, 13), None]
        data = DataFrame.from_arrow(table, timezone="utc")
        assert data.a.tolist() == values
        assert data.b.tolist() == values

    def test_from_arrow_timezone_value_error(self):
        a = pa.array([datetime.datetime(2025, 1, 1, 10)], pa.timestamp("s", tz="Europe/Helsinki"))
        with pytest.raises(ValueError):
            DataFrame.from_arrow(pa.table({"a": a}), timezone="local")

    @pytest.mark.parametrize("tz", ["UTC", "Etc/UTC", "+00:00"])
    def test_from_arrow_timezone_utc(self, tz):
        values = [datetime.datetime(2025, 1, 1, 10), datetime.datetime(2025, 7, 1, 10), None]
        table = pa.table({"a": pa.array(values, pa.timestamp("us", tz=tz))})
        data = DataFrame.from_arrow(table)
        assert data.a.dtype == np.dtype("datetime64[us]")
        assert data.a.tolist() == values

    def test_from_json(self):
        orig = test.data_frame("downloads.json")
        text = orig.to_json()
        data = DataFrame.from_json(text)
        assert data == orig

    def test_from_pandas(self):
        import pandas as pd
        orig = test.data_frame("vehicles.csv")
        data = orig.to_pandas()
        assert isinstance(data, pd.DataFrame)
        assert data.shape[0] == orig.nrow
        assert data.shape[1] == orig.ncol
        data = DataFrame.from_pandas(data)
        assert data == orig

    def test_from_pandas_nanoseconds(self):
        import pandas as pd
        time = np.array(["2026-01-02T05:36:24.539", "NaT"], "datetime64[ns]")
        data = pd.DataFrame({"time": time, "duration": time - time[0]})
        for dtypes in [{}, {"time": np.datetime64, "duration": np.timedelta64}]:
            new = DataFrame.from_pandas(data, dtypes=dtypes)
            assert new.time.dtype == np.dtype("datetime64[us]")
            assert new.duration.dtype == np.dtype("timedelta64[us]")
            assert new.time.dt.to_string("%H:%M:%S").tolist() == ["05:36:24", None]

    def test_from_pandas_special_columns(self):
        import pandas as pd
        time = pd.to_datetime(["2026-01-02T12:00", "NaT"]).tz_localize("Europe/Helsinki")
        data = pd.DataFrame({0: [1, 2], "x": [[1, 2], None], "y": [1, "a"], "time": time})
        data = DataFrame.from_pandas(data)
        assert data[0].tolist() == [1, 2]
        assert data.x.tolist() == [[1, 2], None]
        assert data.y.tolist() == ["1", "a"]
        assert data.time.tolist() == [datetime.datetime(2026, 1, 2, 12), None]

    def test_from_pandas_dtypes_missing_key_error(self):
        data = DataFrame(a=[1]).to_pandas()
        with pytest.raises(KeyError, match="b"):
            DataFrame.from_pandas(data, dtypes={"b": str})

    def test_from_pandas_date(self):
        import pandas as pd
        orig = pd.DataFrame({"date": [datetime.date(2024, 1, 1), None]})
        assert orig.date.dtype == object
        data = DataFrame.from_pandas(orig)
        assert data.date.dtype == np.dtype("datetime64[D]")
        assert data.date.tolist() == [datetime.date(2024, 1, 1), None]

    def test_full_join(self):
        orig = test.data_frame("downloads.csv")
        holidays = test.data_frame("holidays.csv")
        data = orig.full_join(holidays, "date")
        assert data.nrow == 930
        assert data.ncol == 4
        assert sum(data.holiday.is_not_na()) == 60
        assert sum(data.downloads.is_na()) == 25
        assert np.nansum(data.downloads) == 541335745

    def test_full_join_by_tuple_conflicting_key(self):
        a = DataFrame(ka=[1], x=[1])
        b = DataFrame(kb=[1, 2], ka=[90, 99], y=[1, 2])
        data = a.full_join(b, ("ka", "kb"))
        assert data.colnames == ["ka", "x", "y"]
        assert data.ka.tolist() == [1, 2]
        assert data.y.tolist() == [1, 2]
        assert b.ka.tolist() == [90, 99]

    def test_full_join_by_tuple_swapped(self):
        a = DataFrame(k1=["A", "C"], k2=["B", "D"], x=[1, 2])
        b = DataFrame(k1=["B", "E"], k2=["A", "F"], y=[3, 4])
        data = a.full_join(b, ("k1", "k2"), ("k2", "k1"))
        assert data.k1.tolist() == ["A", "C", "F"]
        assert data.k2.tolist() == ["B", "D", "E"]
        assert data.x.tolist() == [1, 2, None]
        assert data.y.tolist() == [3, None, 4]

    def test_full_join_multiple(self):
        a = DataFrame(k=[1, 2, 3], x=[1, 2, 3])
        b = DataFrame(k=[2, 1, 2, 4], y=[1, 2, 3, 4])
        data = a.full_join(b, "k", multiple="all")
        assert data.k.tolist() == [1, 2, 2, 3, 4]
        assert data.x.tolist() == [1, 2, 2, 3, None]
        assert data.y.tolist() == [2, 1, 3, None, 4]
        data = a.full_join(b, "k", multiple="first")
        assert data.k.tolist() == [1, 2, 3, 2, 4]
        assert data.x.tolist() == [1, 2, 3, None, None]
        assert data.y.tolist() == [2, 1, None, 3, 4]
        data = a.full_join(b, "k", multiple="last")
        assert data.k.tolist() == [1, 2, 3, 2, 4]
        assert data.x.tolist() == [1, 2, 3, None, None]
        assert data.y.tolist() == [2, 3, None, 1, 4]

    def test_head(self):
        data = test.data_frame("vehicles.csv")
        assert data.head(10) == data.slice(list(range(10)))

    def test_head_group_wise(self):
        data = DataFrame(g=[2, 1, 2, 1, 2], x=[1, 2, 3, 4, 5])
        data = data.group_by("g").head(2)
        assert data.g.tolist() == [1, 1, 2, 2]
        assert data.x.tolist() == [2, 4, 1, 3]

    def test_head_negative(self):
        data = DataFrame(g=[2, 1, 2, 1, 2], x=[1, 2, 3, 4, 5])
        assert data.head(-2).x.tolist() == [1, 2, 3]
        assert data.head(-9).x.tolist() == []
        assert data.group_by("g").head(-1).x.tolist() == [2, 1, 3]

    def test_inner_join(self):
        orig = test.data_frame("downloads.csv")
        holidays = test.data_frame("holidays.csv")
        data = orig.inner_join(holidays, "date")
        assert data.nrow == 35
        assert data.ncol == orig.ncol + 1
        assert np.sum(data.holiday.is_na()) == 0
        assert np.sum(data.downloads) == 18226489

    def test_inner_join_multiple(self):
        a = DataFrame(k=[1, 2, 3], x=[1, 2, 3])
        b = DataFrame(k=[2, 1, 2], y=[1, 2, 3])
        assert a.inner_join(b, "k", multiple="first").y.tolist() == [2, 1]
        assert a.inner_join(b, "k", multiple="last").y.tolist() == [2, 3]
        data = a.inner_join(b, "k", multiple="all")
        assert data.x.tolist() == [1, 2, 2]
        assert data.y.tolist() == [2, 1, 3]

    def test_left_join(self):
        orig = test.data_frame("downloads.csv")
        holidays = test.data_frame("holidays.csv")
        data = orig.left_join(holidays, "date")
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol + 1
        assert np.sum(data.holiday.is_not_na()) == 35
        assert np.sum(data.downloads) == 541335745

    def test_left_join_all_found(self):
        a = DataFrame(k=[1, 2])
        b = DataFrame(k=[2, 1], n=[3, 4], f=[True, False])
        data = a.left_join(b, "k")
        assert data.n.is_integer()
        assert data.f.is_boolean()
        assert data.n.tolist() == [4, 3]
        assert data.f.tolist() == [False, True]

    @pytest.mark.parametrize("nrow", [2, 4])
    def test_left_join_not_all_found(self, nrow):
        # Missing values are filled differently depending
        # on whether other is longer than the result.
        a = DataFrame(k=[1, 9, 2, 9][:nrow])
        b = DataFrame(k=[2, 1, 3],
                      i=[3, 4, 5],
                      f=[True, False, True],
                      s=["a", "b", "c"],
                      d=di.dt.new(["2026-01-01", "2026-01-02", "2026-01-03"]))
        data = a.left_join(b, "k")
        assert data.i.is_float()
        assert data.f.is_object()
        assert data.s.is_string()
        assert data.d.is_datetime()
        assert isinstance(data.i, DataFrameColumn)
        assert data.i.tolist() == [4, None, 3, None][:nrow]
        assert data.f.tolist() == [False, None, True, None][:nrow]
        assert data.s.tolist() == ["b", None, "a", None][:nrow]
        assert data.d.tolist() == [datetime.date(2026, 1, 2), None, datetime.date(2026, 1, 1), None][:nrow]

    def test_left_join_by_tuple(self):
        orig = test.data_frame("downloads.csv")
        holidays = test.data_frame("holidays.csv")
        holidays = holidays.rename(holiday_date="date")
        data = orig.left_join(holidays, ("date", "holiday_date"))
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol + 1
        assert np.sum(data.holiday.is_not_na()) == 35
        assert np.sum(data.downloads) == 541335745

    def test_left_join_by_columns(self):
        a = DataFrame(i=[1, 1, 2, 2, np.nan], s=["a", "b", "a", "", "a"], x=[1, 2, 3, 4, 5])
        b = DataFrame(i=[2, 1, 1, 2, np.nan], s=["a", "b", "b", "", "a"], y=[1, 2, 3, 4, 5])
        assert a.left_join(b, "i", "s", multiple="first").y.tolist() == [None, 2, 1, None, None]
        assert a.left_join(b, "i", "s", multiple="last").y.tolist() == [None, 3, 1, None, None]
        data = a.left_join(b, "i", "s", multiple="all")
        assert data.x.tolist() == [1, 2, 2, 3, 4, 5]
        assert data.y.tolist() == [None, 2, 3, 1, None, None]

    def test_left_join_by_columns_dates(self):
        a = DataFrame(d=di.dt.new(["2024-01-01", "2024-01-02"]), k=[1, 1])
        b = DataFrame(d=di.dt.new(["2024-01-02T00:00:00", "2024-01-01T12:00:00"]), k=[1, 1], y=[1, 2])
        assert a.left_join(b, "d", "k").y.tolist() == [None, 1]

    def test_left_join_by_columns_large_integers(self):
        a = DataFrame(i=[0, 2**62, 2**62], j=[-2**62, 5, 2**62], k=[2**62, 1, -2**62])
        b = DataFrame(i=[2**62, 0], j=[2**62, -2**62], k=[-2**62, 2**62], y=[1, 2])
        assert a.left_join(b, "i", "j", "k").y.tolist() == [2, None, 1]

    @pytest.mark.parametrize("dtype1,dtype2", [
        (np.int64, np.uint64),
        (np.int64, np.float64),
        (np.uint64, np.float64),
    ])
    @pytest.mark.parametrize("by", [("i",), ("i", "j")])
    def test_left_join_mixed_numeric_types(self, dtype1, dtype2, by):
        a = DataFrame(i=Vector([2**53, 2**53 + 1, 2**53 + 2], dtype1), j=[1, 1, 1], x=[1, 2, 3])
        b = DataFrame(i=Vector([2**53, 2**53 + 2], dtype2), j=[1, 1], y=[1, 2])
        assert a.left_join(b, *by).y.tolist() == [1, None, 2]
        assert b.left_join(a, *by).x.tolist() == [1, 3]

    @pytest.mark.parametrize("offset", [0, 0.5])
    def test_left_join_by_columns_floats(self, offset):
        a = DataFrame(i=[1 + offset, np.nan, 3 + offset, -0.0], j=[1, 1, 1, 1])
        b = DataFrame(i=[np.nan, 3 + offset, 1 + offset, 0.0], j=[1, 1, 1, 1], y=[1, 2, 3, 4])
        assert a.left_join(b, "i").y.tolist() == [3, None, 2, 4]
        assert a.left_join(b, "i", "j").y.tolist() == [3, None, 2, 4]

    def test_left_join_by_columns_strings(self):
        # Test both self smaller and larger than other.
        a = DataFrame(s=["a", "b", "c"], t=["x", "x", "x"], x=[1, 2, 3])
        b = DataFrame(s=["b", "a", "d", "c", "e"], t=["x", "x", "x", "y", "x"], y=[1, 2, 3, 4, 5])
        assert a.left_join(b, "s", "t").y.tolist() == [2, 1, None]
        assert b.left_join(a, "s", "t").x.tolist() == [2, 1, None, None, None]

    @pytest.mark.parametrize("multiple", ["first", "last", "all"])
    def test_left_join_unique_dense_codes(self, multiple):
        a = DataFrame(s=["a", "", "b", "c", "a"], x=[1, 2, 3, 4, 5])
        b = DataFrame(s=["c", "", "a", "d"], y=[1, 2, 3, 4])
        data = a.left_join(b, "s", multiple=multiple)
        assert data.x.tolist() == [1, 2, 3, 4, 5]
        assert data.y.tolist() == [3, None, None, 1, 3]

    @pytest.mark.parametrize("multiple", ["first", "last", "all"])
    def test_left_join_unique_sparse_codes(self, multiple):
        a = DataFrame(k=[10**12, 5, 3 * 10**12, 10**12], x=[1, 2, 3, 4])
        b = DataFrame(k=[5, 10**12, 7], y=[1, 2, 3])
        data = a.left_join(b, "k", multiple=multiple)
        assert data.x.tolist() == [1, 2, 3, 4]
        assert data.y.tolist() == [2, 1, None, 2]

    def test_left_join_by_columns_objects(self):
        a = DataFrame(o=Vector([1, "a", None], object), k=[1, 1, 1])
        b = DataFrame(o=Vector(["a", 1, None], object), k=[1, 1, 1], y=[1, 2, 3])
        assert a.left_join(b, "o", "k").y.tolist() == [2, 1, None]

    def test_left_join_compatible_types(self):
        a = DataFrame(k=[1, 2])
        b = DataFrame(k=[1.0, 2.0], v=[3, 4])
        assert a.left_join(b, "k").v.tolist() == [3, 4]

    def test_left_join_incompatible_types_type_error(self):
        a = DataFrame(k=[1, 2])
        b = DataFrame(k=["1", "2"], v=[3, 4])
        with pytest.raises(TypeError):
            a.left_join(b, "k")

    def test_join_empty_incompatible_types(self):
        a = DataFrame(k=["a", "b"], x=[1, 2])
        b = DataFrame(k=[], y=[])
        assert a.left_join(b, "k").k.tolist() == ["a", "b"]
        assert a.inner_join(b, "k").nrow == 0
        assert a.semi_join(b, "k").nrow == 0
        assert a.anti_join(b, "k").nrow == 2
        assert a.full_join(b, "k").k.tolist() == ["a", "b"]
        assert b.full_join(a, "k").k.tolist() == ["a", "b"]

    def test_left_join_multiple(self):
        a = DataFrame(k=[1, 2, 3, np.nan], x=[1, 2, 3, 4])
        b = DataFrame(k=[2, 1, 2, np.nan], y=[1, 2, 3, 4])
        assert a.left_join(b, "k", multiple="first").y.tolist() == [2, 1, None, None]
        assert a.left_join(b, "k", multiple="last").y.tolist() == [2, 3, None, None]
        data = a.left_join(b, "k", multiple="all")
        assert data.x.tolist() == [1, 2, 2, 3, 4]
        assert data.y.tolist() == [2, 1, 3, None, None]

    def test_left_join_multiple_strings(self):
        # Test both self smaller and larger than other.
        a = DataFrame(k=["b", "a", "c", ""], x=[1, 2, 3, 4])
        b = DataFrame(k=["a", "b", "a", "", "d", "e"], y=[1, 2, 3, 4, 5, 6])
        assert a.left_join(b, "k", multiple="first").y.tolist() == [2, 1, None, None]
        assert a.left_join(b, "k", multiple="last").y.tolist() == [2, 3, None, None]
        data = a.left_join(b, "k", multiple="all")
        assert data.x.tolist() == [1, 2, 2, 3, 4]
        assert data.y.tolist() == [2, 1, 3, None, None]
        assert b.left_join(a, "k").x.tolist() == [2, 1, 2, None, None, None]

    def test_left_join_multiple_sparse_codes(self):
        a = DataFrame(k=[10**12, 5, 3 * 10**12], x=[1, 2, 3])
        b = DataFrame(k=[5, 10**12, 5, 7], y=[1, 2, 3, 4])
        assert a.left_join(b, "k", multiple="first").y.tolist() == [2, 1, None]
        assert a.left_join(b, "k", multiple="last").y.tolist() == [2, 3, None]
        data = a.left_join(b, "k", multiple="all")
        assert data.x.tolist() == [1, 2, 2, 3]
        assert data.y.tolist() == [2, 1, 3, None]

    @pytest.mark.parametrize("multiple", ["first", "last", "all"])
    def test_join_sparse_codes_small_vs_large(self, multiple):
        # Test both self much smaller and much larger than other.
        a = DataFrame(k=np.arange(200) * 10**10, x=np.arange(200))
        b = DataFrame(k=[5 * 10**10, 7, 199 * 10**10, 5 * 10**10], y=[1, 2, 3, 4])
        y5 = [4] if multiple == "last" else [1, 4] if multiple == "all" else [1]
        data = a.left_join(b, "k", multiple=multiple).drop_na("y")
        assert data.x.tolist() == [5] * len(y5) + [199]
        assert data.y.tolist() == y5 + [3]
        assert a.semi_join(b, "k").x.tolist() == [5, 199]
        assert a.anti_join(b, "k").nrow == 198
        assert a.inner_join(b, "k", multiple=multiple).y.tolist() == y5 + [3]
        assert a.full_join(b, "k", multiple=multiple).nrow == 202
        assert b.left_join(a, "k", multiple=multiple).x.tolist() == [5, None, 199, 5]
        assert b.semi_join(a, "k").y.tolist() == [1, 3, 4]
        assert b.anti_join(a, "k").y.tolist() == [2]

    def test_join_lookup_parallel(self):
        a = DataFrame(k=np.arange(1_000_000) * 10**7)
        b = DataFrame(k=[999_999 * 10**7, 5, 0, 500_000 * 10**7], y=[1, 2, 3, 4])
        assert a.left_join(b, "k").drop_na("y").y.tolist() == [3, 4, 1]
        a = a.modify(k=lambda x: x.k.as_string())
        a.k[1] = a.k.na_value
        b = b.modify(k=lambda x: x.k.as_string()).rbind(DataFrame(k=[a.k.na_value], y=[5]))
        assert a.left_join(b, "k").drop_na("y").y.tolist() == [3, 4, 1]
        assert a.semi_join(b.head(0), "k").nrow == 0

    def test_join_sparse_codes_vs_empty(self):
        a = DataFrame(k=np.arange(200) * 10**10, x=np.arange(200))
        b = a.head(0).rename(y="x")
        assert a.left_join(b, "k").y.is_na().all()
        assert a.semi_join(b, "k").nrow == 0
        assert b.left_join(a, "k").nrow == 0

    def test_left_join_multiple_empty(self):
        a = DataFrame(k=[1, 2], x=[1, 2])
        b = DataFrame(k=[1, 2], y=[1, 2]).head(0)
        assert a.left_join(b, "k", multiple="all").y.tolist() == [None, None]
        assert b.left_join(a, "k", multiple="all").nrow == 0

    def test_map_columns(self):
        orig = DataFrame(a=[1, None], b=["", "x"], c=[1, 2])
        data = orig.map_columns(lambda x: x.is_float(), lambda x: x.replace_na(0).as_integer())
        assert data.colnames == ["a", "b", "c"]
        assert data.a.tolist() == [1, 0]
        assert data.a.is_integer()
        assert data.b.tolist() == [None, "x"]
        assert orig.a.tolist() == [1, None]

    def test_map_columns_all(self):
        data = DataFrame(a=[1.5, 2.5], b=["x", "y"])
        data = data.map_columns(None, lambda x: x[::-1])
        assert data.a.tolist() == [2.5, 1.5]
        assert data.b.tolist() == ["y", "x"]

    @pytest.mark.parametrize("function", [lambda x: x, lambda x: x[::-1]])
    def test_map_columns_independent(self, function):
        orig = DataFrame(a=[1, 2], b=["x", "y"])
        data = orig.map_columns(None, function)
        data.a[0] = 0
        data.b[0] = "z"
        assert orig.a.tolist() == [1, 2]
        assert orig.b.tolist() == ["x", "y"]

    def test_map_columns_args(self):
        data = DataFrame(a=[1, None], b=["", "x"])
        data = data.map_columns(lambda x: x.is_string(), Vector.replace_na, "-")
        assert data.a.tolist() == [1, None]
        assert data.b.tolist() == ["-", "x"]

    def test_map_columns_colnames(self):
        data = DataFrame(a_x=[1], b_x=[2], c=[3])
        assert data.map_columns("*_x", lambda x: x + 1) == DataFrame(a_x=[2], b_x=[3], c=[3])
        assert data.map_columns("c", lambda x: x + 1) == DataFrame(a_x=[1], b_x=[2], c=[4])
        assert data.map_columns(["a_x", "c"], lambda x: x + 1) == DataFrame(a_x=[2], b_x=[2], c=[4])

    def test_map_columns_colnames_key_error(self):
        data = DataFrame(a_x=[1], b_x=[2], c=[3])
        with pytest.raises(KeyError):
            data.map_columns("d", lambda x: x + 1)

    def test_modify(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.modify(test=1)
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol + 1
        assert np.all(data.test == 1)

    def test_modify_function(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.modify(test=lambda x: x.make)
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol + 1
        assert np.all(data.test == data.make)

    def test_modify_group_wise(self):
        data = DataFrame(g=[1, 2, 2, 3, 3, 3])
        data = data.group_by("g").modify(f=lambda x: 1 / x.nrow)
        assert data.f.tolist() == [1, 1/2, 1/2, 1/3, 1/3, 1/3]

    def test_modify_group_wise_aggregate(self):
        data = DataFrame(g=[1, 3, 3, 3, 2, 2], x=[1, 2, 3, 4, 5, 6])
        data = data.group_by("g").modify(n=di.count(), s=di.sum("x"), f=di.first("x"))
        assert data.n.tolist() == [1, 3, 3, 3, 2, 2]
        assert data.s.tolist() == [1, 9, 9, 9, 11, 11]
        assert data.f.tolist() == [1, 2, 2, 2, 5, 5]

    def test_modify_group_wise_window(self):
        data = DataFrame(g=[1, 3, 3, 3, 2, 2], x=[1, 2, 3, 4, 5, 6])
        data = data.group_by("g").modify(s=di.cumsum("x"), p=di.shift("x"))
        assert data.s.tolist() == [1, 2, 5, 9, 5, 11]
        assert data.p.equal(di.Vector([np.nan, np.nan, 2, 3, np.nan, 5]))

    def test_modify_group_wise_window_sorted(self):
        orig = DataFrame(g=[1, 2, 2, 3, 3, 3], x=[1, 2, 3, 4, 5, 6])
        data = orig.group_by("g").modify(s=di.cumsum("x"), x=di.shift("x"))
        assert data.s.tolist() == [1, 2, 5, 4, 9, 15]
        assert data.x.equal(di.Vector([np.nan, np.nan, 2, np.nan, 4, 5]))
        assert orig.x.tolist() == [1, 2, 3, 4, 5, 6]

    def test_modify_aggregate(self):
        data = DataFrame(x=[1, 2, 3])
        data = data.modify(n=di.count(), s=di.sum("x"), f=di.last("x"))
        assert data.n.tolist() == [3, 3, 3]
        assert data.s.tolist() == [6, 6, 6]
        assert data.f.tolist() == [3, 3, 3]

    def test_modify_group_wise_unsorted(self):
        data = DataFrame(g=[1, 3, 3, 3, 2, 2])
        data = data.group_by("g").modify(f=lambda x: 1 / x.nrow)
        assert data.f.tolist() == [1, 1/3, 1/3, 1/3, 1/2, 1/2]

    def test_modify_group_wise_sequential(self):
        data = DataFrame(g=[1, 3, 3, 3, 2, 2], x=[1, 2, 3, 4, 5, 6])
        data = data.group_by("g").modify(s=lambda x: x.x.sum(), f=lambda x: x.x / x.s)
        assert data.s.tolist() == [1, 9, 9, 9, 11, 11]
        assert data.f.tolist() == [1, 2/9, 3/9, 4/9, 5/11, 6/11]

    def test_modify_sequential(self):
        data = DataFrame(x=[1, 2, 3])
        data = data.modify(y=lambda x: x.x * 2, x=lambda x: x.y + 1, z=lambda x: x.x)
        assert data.colnames == ["x", "y", "z"]
        assert data.x.tolist() == [3, 5, 7]
        assert data.y.tolist() == [2, 4, 6]
        assert data.z.tolist() == [3, 5, 7]

    def test_ncol(self):
        data = test.data_frame("vehicles.csv")
        assert data.ncol == 12

    def test_nrow(self):
        data = test.data_frame("vehicles.csv")
        assert data.nrow == 33442

    def test_pivot_longer(self):
        wide = test.data_frame("listings.csv")
        wide = wide.sort(id=1).head(10)
        long = wide.pivot_longer(ids="id",
                                 names="name",
                                 values="value")

        assert long.nrow == 50
        assert long.ncol == 3
        assert all(long.name.is_in(wide.colnames))

    def test_pivot_longer_common_type(self):
        wide = DataFrame(id=[1, 2], a=[True, False], b=[3, 4], c=[5.5, 6.5])
        long = wide.pivot_longer(ids="id")
        assert long.value.is_float()
        assert long.value.tolist() == [1.0, 3.0, 5.5, 0.0, 4.0, 6.5]

    def test_pivot_longer_independent(self):
        wide = DataFrame(id=[1, 2], a=[3.5, 4.5])
        long = wide.pivot_longer(ids="id")
        long.value[0] = 0
        assert wide.a.tolist() == [3.5, 4.5]

    def test_pivot_longer_order(self):
        wide = DataFrame(id=["b", "a", "b"], x=[1, 2, 3], y=[4, 5, 6])
        long = wide.pivot_longer(ids="id")
        assert long.id.tolist() == ["b", "b", "a", "a", "b", "b"]
        assert long.name.tolist() == ["x", "y", "x", "y", "x", "y"]
        assert long.value.tolist() == [1, 4, 2, 5, 3, 6]

    def test_pivot_longer_mixed_kinds(self):
        wide = DataFrame(id=[1, 2], a=[3, 4], b=np.array([5, 6], "timedelta64[s]"))
        long = wide.pivot_longer(ids="id")
        assert long.value.is_object()

    def test_pivot_longer_defaults(self):
        wide = DataFrame(id=[1, 2], a=[3, 4], b=[5, 6])
        long = wide.pivot_longer(ids="id")
        assert long.colnames == ["id", "name", "value"]
        assert long.pivot_wider(ids="id") == wide

    def test_pivot_wider(self):
        long = test.data_frame("downloads.csv")
        long = long.sort(date=1).tail(100)
        wide = long.pivot_wider(ids="date",
                                names="category",
                                values="downloads",
                                rename=lambda x: f"dl_{x.lower()}")

        assert wide.nrow == 20
        assert wide.ncol == 6
        total_downloads = sum(
            sum(wide[x]) for x in wide.colnames
            if x.startswith("dl_"))
        assert total_downloads == sum(long.downloads)

    def test_pivot_wider_duplicates_value_error(self):
        long = DataFrame(id=[1, 1, 2, 2], m=["a", "b", "a", "a"], value=[1, 2, 3, 4])
        with pytest.raises(ValueError, match=r"\{'id': 2, 'm': 'a'\}"):
            long.pivot_wider(ids="id", names="m", values="value")

    def test_pivot_wider_duplicate_names_rename_value_error(self):
        long = DataFrame(id=[1, 1], m=["A", "a"], value=[1, 2])
        with pytest.raises(ValueError, match="'A', 'a' → 'a'"):
            long.pivot_wider(ids="id", names="m", values="value", rename=str.lower)

    def test_pivot_wider_duplicate_names_ids_value_error(self):
        long = DataFrame(id=[1, 1], m=["id", "a"], value=[1, 2])
        with pytest.raises(ValueError, match="'id', 'id' → 'id'"):
            long.pivot_wider(ids="id", names="m", values="value")

    def test_pivot_wider_missing(self):
        long = DataFrame(id=[1, 1, 2], m=["a", "b", "a"], value=[1, 2, 3])
        wide = long.pivot_wider(ids="id", names="m", values="value")
        assert wide.a.tolist() == [1, 3]
        assert wide.a.is_integer()
        assert wide.b.tolist() == [2, None]

    def test_pivot_wider_integer_names(self):
        long = DataFrame(id=[1, 1, 2], m=[2, 10, 1], value=[1, 2, 3])
        wide = long.pivot_wider(ids="id", names="m", values="value")
        assert wide.colnames == ["id", "2", "10", "1"]
        wide = long.pivot_wider(ids="id", names="m", values="value", rename=lambda x: "m" + x)
        assert wide.colnames == ["id", "m2", "m10", "m1"]

    @pytest.mark.parametrize("names", [["a", ""], [1.0, np.nan]])
    def test_pivot_wider_missing_names_value_error(self, names):
        long = DataFrame(id=[1, 1], m=names, value=[1, 2])
        with pytest.raises(ValueError):
            long.pivot_wider(ids="id", names="m", values="value")

    def test_pivot_wider_missing_ids(self):
        long = DataFrame(id=["x", "", ""], m=["a", "a", "b"], value=[1, 2, 3])
        wide = long.pivot_wider(ids="id", names="m", values="value")
        assert wide.id.tolist() == ["x", None]
        assert wide.a.tolist() == [1, 2]
        assert wide.b.tolist() == [None, 3]
        long = DataFrame(id=[2.0, None, 1.0, None], m=["a", "a", "a", "b"], value=[1, 2, 3, 4])
        wide = long.pivot_wider(ids="id", names="m", values="value")
        assert wide.id.tolist() == [2.0, None, 1.0]
        assert wide.a.tolist() == [1, 2, 3]
        assert wide.b.tolist() == [None, 4, None]

    def test_pivot_wider_order(self):
        long = DataFrame(id=[1, 1, 2, 2], m=["Mar", "Jan", "Feb", "Jan"], value=[1, 2, 3, 4])
        wide = long.pivot_wider(ids="id", names="m", values="value")
        assert wide.colnames == ["id", "Mar", "Jan", "Feb"]

    def test_pop(self):
        data = test.data_frame("vehicles.csv")
        data.pop("fuel")
        assert "fuel" not in data
        assert not hasattr(data, "fuel")

    def test_popitem(self):
        data = test.data_frame("vehicles.csv")
        key, value = data.popitem()
        assert key not in data
        assert not hasattr(data, key)
        assert isinstance(value, DataFrameColumn)

    @patch("builtins.print")
    def test_print_memory_use(self, mock_print):
        data = test.data_frame("vehicles.csv")
        data.print_memory_use()
        mock_print.assert_called()

    @patch("builtins.print")
    @patch("dataiter.PRINT_MAX_ROWS", 1)
    def test_print_memory_use_all_rows(self, mock_print):
        data = test.data_frame("vehicles.csv")
        data.print_memory_use()
        assert "TOTAL" in mock_print.call_args.args[0]

    @patch("builtins.print")
    def test_print_na_counts(self, mock_print):
        data = test.data_frame("vehicles.csv")
        data.print_na_counts()
        mock_print.assert_called()

    @patch("builtins.print")
    def test_print_na_counts_none(self, mock_print):
        data = test.data_frame("vehicles.csv")
        data = data.select("id", "make", "model")
        data.print_na_counts()
        mock_print.assert_called_once_with("No missing values")

    def test_rbind(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.rbind(orig, orig)
        assert data.nrow == orig.nrow * 3
        assert data.ncol == orig.ncol
        assert data.slice(range(orig.nrow*0, orig.nrow*1)) == orig
        assert data.slice(range(orig.nrow*1, orig.nrow*2)) == orig
        assert data.slice(range(orig.nrow*2, orig.nrow*3)) == orig

    def test_rbind_na(self):
        part1 = test.data_frame("vehicles.csv")
        part2 = test.data_frame("vehicles.csv")
        part1.test1 = 1
        part2.test2 = 2
        data = part1.rbind(part2)
        assert data.nrow == part1.nrow + part2.nrow
        assert data.ncol == part1.ncol + 1
        assert np.all(data.test1[:3] == 1)
        assert np.all(np.isnan(data.test1[-3:]))
        assert np.all(np.isnan(data.test2[:3]))
        assert np.all(data.test2[-3:] == 2)

    def test_rbind_incompatible_type_error(self):
        a = DataFrame(x=[1.5])
        b = DataFrame(x=["a"])
        with pytest.raises(TypeError, match="'x'.*float64, string"):
            a.rbind(b)

    def test_rbind_ignore_blank_float(self):
        a = DataFrame(s=[np.nan], b=[np.nan], d=[np.nan], f=[np.nan])
        b = DataFrame(s=["x"], b=[True], d=[np.datetime64("2020-01-01")], f=[1.5])
        data = a.rbind(b)
        assert data.s.tolist() == [None, "x"]
        assert data.b.tolist() == [None, True]
        assert data.d.tolist() == [None, datetime.date(2020, 1, 1)]
        assert data.f.tolist() == [None, 1.5]
        assert data.s.is_string()
        assert data.d.is_datetime()
        assert a.rbind(a).s.is_float()
        assert b.rbind(a, b).s.tolist() == ["x", None, "x"]

    def test_rbind_onto_empty(self):
        data = DataFrame().rbind(DataFrame(a=[1, 2]))
        assert data.a.is_integer()
        data = data.rbind(DataFrame(b=[3]))
        assert data.a.is_float()
        assert data.b.is_float()

    def test_rbind_ignore_empty(self):
        a = DataFrame(s=["x"], n=[1])
        b = DataFrame(n=[2])
        empty = DataFrame(s=[1.5], n=[1.5], x=[1.5]).head(0)
        data = empty.rbind(a, b)
        assert data.s.tolist() == ["x", None]
        assert data.n.tolist() == [1, 2]
        assert data.x.tolist() == [None, None]
        assert data.s.is_string()
        assert data.n.is_integer()
        assert empty.rbind(empty).n.is_float()

    def test_read_csv(self):
        path = str(test.get_data_path("vehicles.csv"))
        data = DataFrame.read_csv(path)
        assert data.nrow == 33442
        assert data.ncol == 12

    def test_read_csv_select(self):
        path = test.get_data_path("vehicles.csv")
        data = DataFrame.read_csv(path, select=["make", "model"])
        assert data.colnames == ["make", "model"]

    def test_read_csv_select_glob(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,price_x,price_y\n1,2,3\n", "utf-8")
        data = DataFrame.read_csv(path, select=["price_*", "a"])
        assert data.colnames == ["price_x", "price_y", "a"]
        data = DataFrame.read_csv(path, header=False, select=["[bc]"])
        assert data.colnames == ["b", "c"]

    def test_read_csv_select_glob_key_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,price_x,price_y\n1,2,3\n", "utf-8")
        with pytest.raises(KeyError, match="x_"):
            DataFrame.read_csv(path, select=["x_*"])

    def test_read_csv_select_no_header_key_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,price_x,price_y\n1,2,3\n", "utf-8")
        with pytest.raises(KeyError, match="d"):
            DataFrame.read_csv(path, header=False, select=["a", "d"])

    def test_read_csv_directory(self, tmp_path):
        (tmp_path / "1.csv").write_text("a,b\n1,x\n2,y\n", "utf-8")
        (tmp_path / "2.csv").write_text("a,b\n3,z\n", "utf-8")
        (tmp_path / "3.txt").write_text("a,b\n4,w\n", "utf-8")
        data = DataFrame.read_csv(tmp_path)
        assert data == DataFrame(a=[1, 2, 3], b=["x", "y", "z"])

    def test_read_csv_glob(self, tmp_path):
        (tmp_path / "1.csv").write_text("a,b\n1,x\n2,\n", "utf-8")
        (tmp_path / "2.csv").write_text("a,b\n3.5,\n", "utf-8")
        (tmp_path / "3.csv").write_text("a,c\n4,w\n", "utf-8")
        data = DataFrame.read_csv(tmp_path / "*.csv")
        assert data.a.tolist() == [1, 2, 3.5, 4]
        assert data.b.tolist() == ["x", None, None, None]
        assert data.c.tolist() == [None, None, None, "w"]

    def test_read_csv_glob_file_not_found_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No files match"):
            DataFrame.read_csv(tmp_path / "*.tsv")

    def test_read_csv_glob_compatible(self, tmp_path):
        (tmp_path / "1.csv").write_text("a\n2024-01-01\n", "utf-8")
        (tmp_path / "2.csv").write_text("a\n2024-01-01T12:00:00\n", "utf-8")
        data = DataFrame.read_csv(tmp_path / "*.csv")
        assert data.a.is_datetime()
        assert data.a.tolist() == [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 1, 12)]

    def test_read_csv_glob_incompatible_type_error(self, tmp_path):
        (tmp_path / "1.csv").write_text("a\n2024-01-01\n", "utf-8")
        (tmp_path / "2.csv").write_text("a\n2024-01-01T12:00:00\n", "utf-8")
        (tmp_path / "3.csv").write_text("a\nx\n", "utf-8")
        with pytest.raises(TypeError, match="Can't combine column 'a'"):
            DataFrame.read_csv(tmp_path / "*.csv")

    def test_read_csv_glob_arrow_invalid(self, tmp_path):
        (tmp_path / "1.csv").write_text("a,b\n1,2\n", "utf-8")
        (tmp_path / "2.csv").write_text("a,b\n1,2,3\n", "utf-8")
        with pytest.raises(pa.ArrowInvalid) as error:
            DataFrame.read_csv(tmp_path / "*.csv")
        assert str(tmp_path / "2.csv") in "".join(error.value.__notes__)

    def test_read_csv_dtypes(self):
        path = test.get_data_path("vehicles.csv")
        dtypes = {"make": object, "model": object}
        data = DataFrame.read_csv(path, dtypes=dtypes)
        assert data.make.is_object()
        assert data.model.is_object()

    def test_read_csv_dtypes_string(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("zip\n02134\n", "utf-8")
        data = DataFrame.read_csv(path, dtypes={"zip": str})
        assert data.zip.tolist() == ["02134"]

    def test_read_csv_dtypes_boolean(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\ntrue,1\nFALSE,0\n", "utf-8")
        data = DataFrame.read_csv(path, dtypes={"a": bool, "b": bool})
        assert data.a.tolist() == [True, False]
        assert data.b.tolist() == [True, False]
        data = DataFrame.read_csv(path, header=False, skip=1, dtypes={"a": bool})
        assert data.a.tolist() == [True, False]

    def test_read_csv_dtypes_boolean_value_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a\nt\nf\n", "utf-8")
        with pytest.raises(ValueError, match="'t'"):
            DataFrame.read_csv(path, dtypes={"a": bool})

    def test_read_csv_dtypes_integer_value_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\n1,2\n3,x\n", "utf-8")
        with pytest.raises(ValueError, match="'x'") as error:
            DataFrame.read_csv(path, dtypes={"a": int, "b": int})
        assert error.value.__notes__ == ["Column: b"]

    def test_read_csv_dtypes_float_value_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\n1,2\n3,x\n", "utf-8")
        with pytest.raises(ValueError, match="'b'.*'x'") as error:
            DataFrame.read_csv(path, dtypes={"a": float, "b": float})
        assert type(error.value) is ValueError

    def test_read_csv_dtypes_select_value_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\n1,2\n3,x\n", "utf-8")
        with pytest.raises(ValueError, match="'b'.*'x'"):
            DataFrame.read_csv(path, select="b", dtypes={"b": float})

    def test_read_csv_dtypes_no_header_value_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\n1,2\n3,x\n", "utf-8")
        with pytest.raises(ValueError, match="'b'.*'x'"):
            DataFrame.read_csv(path, header=False, skip=1, dtypes={"b": float})

    def test_read_csv_dtypes_missing_key_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("zip,n\n02134,1\n", "utf-8")
        with pytest.raises(KeyError, match="zipcode"):
            DataFrame.read_csv(path, dtypes={"zipcode": str})

    def test_read_csv_dtypes_missing_select_key_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("zip,n\n02134,1\n", "utf-8")
        with pytest.raises(KeyError, match="zip"):
            DataFrame.read_csv(path, select=["n"], dtypes={"zip": str})

    def test_read_csv_dtypes_missing_no_header_key_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("zip,n\n02134,1\n", "utf-8")
        with pytest.raises(KeyError, match="zip"):
            DataFrame.read_csv(path, header=False, dtypes={"zip": str})

    @pytest.mark.parametrize("dtype", ["datetime64[D]", "datetime64[us]"])
    def test_read_csv_dtypes_datetime_not_iso_value_error(self, tmp_path, dtype):
        path = tmp_path / "test.csv"
        path.write_text("date\n19941222\n\n", "utf-8")
        with pytest.raises(ValueError, match="dt.from_string"):
            DataFrame.read_csv(path, dtypes={"date": dtype})

    def test_read_csv_fractional_seconds(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("time\n2026-01-02 05:36:24.539\n", "utf-8")
        data = DataFrame.read_csv(path)
        assert data.time.dtype == np.dtype("datetime64[us]")
        assert data.time.dt.hour().tolist() == [5]

    def test_read_csv_duplicate_names(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,a,b,,\n1,2,3,,\n", "utf-8")
        data = DataFrame.read_csv(path)
        assert data.colnames == ["a", "a_1", "b", "", "_1"]
        assert data.a.tolist() == [1]
        assert data.a_1.tolist() == [2]
        assert data.b.tolist() == [3]

    def test_read_csv_duplicate_names_dtypes(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,a\n1,007\n", "utf-8")
        data = DataFrame.read_csv(path, dtypes={"a_1": str})
        assert data.a.tolist() == [1]
        assert data.a_1.tolist() == ["007"]

    def test_read_csv_duplicate_names_select(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,a,b\n1,2,3\n", "utf-8")
        data = DataFrame.read_csv(path, select=["a_1"])
        assert data.colnames == ["a_1"]
        assert data.a_1.tolist() == [2]

    def test_read_csv_empty_column(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\n1,\n2,\n", "utf-8")
        data = DataFrame.read_csv(path)
        assert data.b.is_float()
        assert data.b.is_na().all()

    def test_read_csv_long_row(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("a,b\n" + "1,y\n" * 500_000 + f"2,{'x' * 2_000_000}\n", "utf-8")
        data = DataFrame.read_csv(path)
        assert data.nrow == 500_001
        assert data.b.str.str_len().max() == 2_000_000

    def test_read_csv_long_row_select(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text(f"a,b\n1,{'x' * 2_000_000}\n", "utf-8")
        data = DataFrame.read_csv(path, select="a")
        assert data == DataFrame(a=[1])

    def test_read_csv_time(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("time\n16:06\n08:00:00\n", "utf-8")
        data = DataFrame.read_csv(path)
        assert data.time.is_string()
        assert data.time.tolist() == ["16:06:00", "08:00:00"]

    def test_read_csv_no_header_select(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("1,2,3\n", "utf-8")
        data = DataFrame.read_csv(path, header=False, select=["c", "a"])
        assert data.colnames == ["c", "a"]
        assert data.c.tolist() == [3]

    def test_read_csv_no_header_dtypes(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("02134,007\n", "utf-8")
        data = DataFrame.read_csv(path, header=False, dtypes={"b": str})
        assert data.b.tolist() == ["007"]

    def test_read_csv_colnames(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text('"Postal\nCode",Count\n02134,1\n', "utf-8")
        data = DataFrame.read_csv(path, colnames=["zip", "n"], select=["n", "zip"], dtypes={"zip": str})
        assert data.colnames == ["n", "zip"]
        assert data.zip.tolist() == ["02134"]
        assert data.n.tolist() == [1]

    def test_read_csv_colnames_count_value_error(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("1,2,3\n", "utf-8")
        with pytest.raises(ValueError, match="Expected 2 columns, got 3"):
            DataFrame.read_csv(path, header=False, colnames=["a", "b"])

    def test_read_csv_colnames_no_header(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text("02134,1\n", "utf-8")
        data = DataFrame.read_csv(path, header=False, colnames=["zip", "n"], dtypes={"zip": str})
        assert data.colnames == ["zip", "n"]
        assert data.zip.tolist() == ["02134"]
        assert data.n.tolist() == [1]

    def test_read_csv_missing_blank(self, tmp_path):
        text = """
int,float,string,bool,date
,2.5,"test",TRUE,2025-01-01
1,,"test",TRUE,2025-01-01
1,2.5,"",TRUE,2025-01-01
1,2.5,"test",,2025-01-01
1,2.5,"test",TRUE,
""".strip()
        path = tmp_path / "test.csv"
        path.write_text(text, "utf-8")
        data = DataFrame.read_csv(path)
        for i, column in enumerate(data.columns):
            assert column.is_na().sum() == 1
            assert column.is_na()[i]

    def test_read_csv_missing_excel(self, tmp_path):
        text = """
int,float,string,bool,date
#N/A,2.5,"test",TRUE,2025-01-01
1,#N/A,"test",TRUE,2025-01-01
1,2.5,"",TRUE,2025-01-01
1,2.5,"test",#N/A,2025-01-01
1,2.5,"test",TRUE,#N/A
""".strip()
        path = tmp_path / "test.csv"
        path.write_text(text, "utf-8")
        data = DataFrame.read_csv(path)
        for i, column in enumerate(data.columns):
            assert column.is_na().sum() == 1
            assert column.is_na()[i]

    def test_read_csv_missing_na(self, tmp_path):
        text = """
int,float,string,bool,date
NA,2.5,"test",TRUE,2025-01-01
1,NA,"test",TRUE,2025-01-01
1,2.5,"",TRUE,2025-01-01
1,2.5,"test",NA,2025-01-01
1,2.5,"test",TRUE,NA
""".strip()
        path = tmp_path / "test.csv"
        path.write_text(text, "utf-8")
        data = DataFrame.read_csv(path)
        for i, column in enumerate(data.columns):
            assert column.is_na().sum() == 1
            assert column.is_na()[i]

    def test_read_csv_na(self, tmp_path):
        text = """
int,float,string,bool,date,other
\\N,2.5,test,TRUE,2025-01-01,NA
1,\\N,test,TRUE,2025-01-01,NA
1,2.5,\\N,TRUE,2025-01-01,NA
1,2.5,test,\\N,2025-01-01,NA
1,2.5,test,TRUE,\\N,NA
""".strip()
        path = tmp_path / "test.csv"
        path.write_text(text, "utf-8")
        data = DataFrame.read_csv(path, na="\\N", dtypes={"other": str})
        for i, column in enumerate(data.columns[:-1]):
            assert column.is_na().sum() == 1
            assert column.is_na()[i]
        assert data.int.is_float()
        assert data.string.is_string()
        assert data.other.tolist() == ["NA"] * 5

    def test_read_csv_quote(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text('a\tb\n"x\t1\n', "utf-8")
        data = DataFrame.read_csv(path, sep="\t", quote=None)
        assert data.a.tolist() == ['"x']
        assert data.b.tolist() == [1]

    def test_read_csv_skip(self, tmp_path):
        path = tmp_path / "test.csv"
        path.write_text('# a "comment\n# another\na,b\n1,2\n', "utf-8")
        data = DataFrame.read_csv(path, skip=2, select=["b"])
        assert data.colnames == ["b"]
        assert data.b.tolist() == [2]

    def test_read_csv_missing_null(self, tmp_path):
        text = """
int,float,string,bool,date
NULL,2.5,"test",TRUE,2025-01-01
1,NULL,"test",TRUE,2025-01-01
1,2.5,"",TRUE,2025-01-01
1,2.5,"test",NULL,2025-01-01
1,2.5,"test",TRUE,NULL
""".strip()
        path = tmp_path / "test.csv"
        path.write_text(text, "utf-8")
        data = DataFrame.read_csv(path)
        for i, column in enumerate(data.columns):
            assert column.is_na().sum() == 1
            assert column.is_na()[i]

    def test_read_duckdb(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = tmp_path / "test.parquet"
        orig.write_parquet(path)
        data = DataFrame.read_duckdb(f"SELECT * FROM '{path}' WHERE year = 2000 ORDER BY id")
        assert data == orig.filter(year=2000).sort(id=1)

    def test_read_duckdb_duplicate_names(self):
        data = DataFrame.read_duckdb("""
            SELECT *
            FROM (VALUES (1, 'a'), (2, 'b')) AS x(id, name)
            LEFT JOIN (VALUES (1, 'c')) AS y(id, name) ON x.id = y.id
            ORDER BY x.id
        """)
        assert data.colnames == ["id", "name", "id_1", "name_1"]
        assert data.id.tolist() == [1, 2]
        assert data.name.tolist() == ["a", "b"]
        assert data.id_1.tolist() == [1, None]
        assert data.name_1.tolist() == ["c", None]

    def test_read_duckdb_interval(self):
        data = DataFrame.read_duckdb("SELECT TIMESTAMP '2024-01-02 12:00:00' - TIMESTAMP '2024-01-01' AS x")
        assert data.x.tolist() == [datetime.timedelta(days=1, hours=12)]

    def test_read_duckdb_params(self, tmp_path):
        orig = DataFrame(name=["O'Brien", "Smith"], x=[1, 2])
        path = tmp_path / "test.parquet"
        orig.write_parquet(path)
        query = "SELECT * FROM read_parquet($path) WHERE name = $name"
        data = DataFrame.read_duckdb(query, params={"path": str(path), "name": "O'Brien"})
        assert data == orig.head(1)
        data = DataFrame.read_duckdb(f"SELECT * FROM '{path}' WHERE x > ?", params=[1])
        assert data == orig.tail(1)

    def test_read_duckdb_timezone(self):
        import duckdb
        duckdb.sql("SET TimeZone = 'Asia/Tokyo'")
        data = DataFrame.read_duckdb("SELECT TIMESTAMPTZ '2024-01-01 12:00:00+00' AS t")
        assert data.t[0] == np.datetime64("2024-01-01T12:00:00")

    def test_read_json(self):
        path = str(test.get_data_path("downloads.json"))
        data = DataFrame.read_json(path)
        assert data.nrow == 905
        assert data.ncol == 3

    def test_read_json_select(self):
        path = str(test.get_data_path("vehicles.json"))
        data = DataFrame.read_json(path, select=["make", "model"])
        assert data.colnames == ["make", "model"]

    def test_read_json_select_glob(self):
        data = DataFrame.from_json('[{"a": 1, "price_x": 2}, {"price_y": 3}]', select=["price_*", "a"])
        assert data.colnames == ["price_x", "price_y", "a"]

    def test_read_json_select_glob_key_error(self):
        with pytest.raises(KeyError, match="x_"):
            DataFrame.from_json('[{"a": 1}]', select=["x_*"])

    def test_read_json_dtypes(self):
        path = str(test.get_data_path("vehicles.json"))
        dtypes = {"make": object, "model": object}
        data = DataFrame.read_json(path, dtypes=dtypes)
        assert data.make.is_object()
        assert data.model.is_object()

    def test_read_json_path(self):
        DataFrame.read_json(test.get_data_path("vehicles.json"))

    def test_read_jsonl(self, tmp_path):
        path = tmp_path / "test.jsonl"
        path.write_text('{"a": 1, "b": "x"}\n\n{"a": 2}\n', "utf-8")
        data = DataFrame.read_jsonl(path)
        assert data.a.tolist() == [1, 2]
        assert data.b.tolist() == ["x", None]

    def test_read_jsonl_select(self, tmp_path):
        path = tmp_path / "test.jsonl"
        path.write_text('{"a": 1, "b": "x"}\n{"a": 2}\n', "utf-8")
        data = DataFrame.read_jsonl(path, select=["b"])
        assert data.colnames == ["b"]
        data = DataFrame.read_jsonl(path, select=["b*", "a"])
        assert data.colnames == ["b", "a"]

    def test_read_jsonl_select_key_error(self, tmp_path):
        path = tmp_path / "test.jsonl"
        path.write_text('{"a": 1, "b": "x"}\n{"a": 2}\n', "utf-8")
        with pytest.raises(KeyError, match="x_"):
            DataFrame.read_jsonl(path, select=["x_*"])

    def test_read_jsonl_select_string(self, tmp_path):
        path = tmp_path / "test.jsonl"
        path.write_text('{"id": 1, "name": "x"}\n', "utf-8")
        data = DataFrame.read_jsonl(path, select="name")
        assert data.colnames == ["name"]

    def test_read_npz(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.npz")
        orig.write_npz(path)
        data = DataFrame.read_npz(path)
        assert data == orig

    def test_read_npz_path(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = tmp_path / "test.npz"
        orig.write_npz(path)
        DataFrame.read_npz(path)

    def test_read_npz_select(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.npz")
        orig.write_npz(path)
        data = DataFrame.read_npz(path, select=["model", "make"])
        assert data == orig.select("model", "make")
        data = DataFrame.read_npz(path, select=["c*"])
        assert data.colnames == ["class", "cyl", "cty"]

    def test_read_npz_select_key_error(self, tmp_path):
        path = str(tmp_path / "test.npz")
        test.data_frame("vehicles.csv").write_npz(path)
        with pytest.raises(KeyError, match="x_"):
            DataFrame.read_npz(path, select=["x_*"])

    def test_read_parquet(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.parquet")
        orig.write_parquet(path)
        data = DataFrame.read_parquet(path)
        assert data == orig

    def test_read_parquet_directory(self, tmp_path):
        DataFrame(a=[1, 2], b=["x", "y"]).write_parquet(tmp_path / "1.parquet")
        DataFrame(a=[3], b=["z"]).write_parquet(tmp_path / "2.parquet")
        data = DataFrame.read_parquet(tmp_path, select=["a"])
        assert data.sort(a=1) == DataFrame(a=[1, 2, 3])

    def test_read_parquet_directory_file_not_found_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No files in"):
            DataFrame.read_parquet(tmp_path)

    def test_read_parquet_glob(self, tmp_path):
        DataFrame(a=[1, 2], b=["x", "y"]).write_parquet(tmp_path / "1.parquet")
        DataFrame(a=[3], b=["z"]).write_parquet(tmp_path / "2.parquet")
        DataFrame(a=[4], b=["w"]).write_parquet(tmp_path / "3.parq")
        data = DataFrame.read_parquet(tmp_path / "*.parquet", select=["b"])
        assert data == DataFrame(b=["x", "y", "z"])

    def test_read_parquet_glob_file_not_found_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No files match"):
            DataFrame.read_parquet(tmp_path / "*.parquet")

    def test_read_parquet_glob_characters(self, tmp_path):
        DataFrame(a=[1]).write_parquet(tmp_path / "[1].parquet")
        data = DataFrame.read_parquet(tmp_path / "[1].parquet")
        assert data == DataFrame(a=[1])

    def test_read_parquet_partitioned(self, tmp_path):
        for date, a in [("2024-01-01", [1, 2]), ("2024-01-02", [3])]:
            (tmp_path / f"date={date}").mkdir()
            DataFrame(a=a).write_parquet(tmp_path / f"date={date}" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path).sort(a=1)
        assert data.a.tolist() == [1, 2, 3]
        assert data.date.dtype == np.dtype("datetime64[D]")
        assert data.date.as_string().tolist() == ["2024-01-01", "2024-01-01", "2024-01-02"]

    def test_read_parquet_partitioned_integer(self, tmp_path):
        for congress, a in [(117, [1, 2]), (118, [3])]:
            (tmp_path / f"congress={congress}").mkdir()
            DataFrame(a=a).write_parquet(tmp_path / f"congress={congress}" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path).sort(a=1)
        assert data.congress.dtype == np.int64
        assert data.congress.tolist() == [117, 117, 118]

    def test_read_parquet_partitioned_string(self, tmp_path):
        for month, a in [("2024-01", [1, 2]), ("2024-02", [3])]:
            (tmp_path / f"month={month}").mkdir()
            DataFrame(a=a).write_parquet(tmp_path / f"month={month}" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path).sort(a=1)
        assert data.month.tolist() == ["2024-01", "2024-01", "2024-02"]

    def test_read_parquet_partitioned_directory(self, tmp_path):
        for date, a in [("2024-01-01", [1, 2]), ("2024-01-02", [3])]:
            (tmp_path / "x=1" / f"date={date}").mkdir(parents=True)
            DataFrame(a=a).write_parquet(tmp_path / "x=1" / f"date={date}" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path / "x=1" / "date=2024-01-01")
        assert data == DataFrame(a=[1, 2], date=np.array(["2024-01-01", "2024-01-01"], "datetime64[D]"))

    def test_read_parquet_partitioned_glob_directories(self, tmp_path):
        for date, a in [("2023-12-31", [0]), ("2024-01-01", [1, 2]), ("2024-01-02", [3])]:
            (tmp_path / f"date={date}").mkdir()
            DataFrame(a=a).write_parquet(tmp_path / f"date={date}" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path / "date=2024*")
        assert data == DataFrame(a=[1, 2, 3], date=np.array(["2024-01-01", "2024-01-01", "2024-01-02"], "datetime64[D]"))

    def test_read_parquet_partitioned_column_in_files(self, tmp_path):
        for date, a in [("2024-01-01", [1, 2]), ("2024-01-02", [3])]:
            (tmp_path / f"date={date}").mkdir()
            DataFrame(a=a, date=date).write_parquet(tmp_path / f"date={date}" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path).sort(a=1)
        assert data.a.tolist() == [1, 2, 3]
        assert data.date.tolist() == ["2024-01-01", "2024-01-01", "2024-01-02"]

    def test_read_parquet_partitioned_column_in_files_typed(self, tmp_path):
        for year, a in [(2023, [1, 2]), (2024, [3])]:
            (tmp_path / f"year={year}" / "date=2024-01-01").mkdir(parents=True)
            data = DataFrame(a=a, year=year, date=np.datetime64("2024-01-01"))
            data.write_parquet(tmp_path / f"year={year}" / "date=2024-01-01" / "part.parquet")
        data = DataFrame.read_parquet(tmp_path).sort(a=1)
        assert data.a.tolist() == [1, 2, 3]
        assert data.year.tolist() == [2023, 2023, 2024]
        assert data.year.is_integer()
        assert data.date.is_datetime()

    def test_read_parquet_select_glob(self, tmp_path):
        path = str(tmp_path / "test.parquet")
        DataFrame(a=[1], price_x=[2], price_y=[3]).write_parquet(path)
        data = DataFrame.read_parquet(path, select=["price_*", "a"])
        assert data.colnames == ["price_x", "price_y", "a"]
        data = DataFrame.read_parquet(path, select="price_*")
        assert data.colnames == ["price_x", "price_y"]

    def test_read_parquet_select_glob_key_error(self, tmp_path):
        path = str(tmp_path / "test.parquet")
        DataFrame(a=[1], price_x=[2], price_y=[3]).write_parquet(path)
        with pytest.raises(KeyError, match="x_"):
            DataFrame.read_parquet(path, select=["x_*"])

    def test_read_parquet_chunked(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.parquet")
        pq.write_table(orig.to_arrow(), path, row_group_size=7)
        chunks = list(DataFrame.read_parquet_chunked(path, 10))
        assert [x.nrow for x in chunks[:-1]] == [10] * (len(chunks) - 1)
        assert 0 < chunks[-1].nrow <= 10
        assert DataFrame().rbind(*chunks) == orig

    def test_read_parquet_chunked_dictionary(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.parquet")
        table = orig.to_arrow()
        i = table.column_names.index("make")
        table = table.set_column(i, "make", table["make"].dictionary_encode())
        pq.write_table(table, path, row_group_size=700)
        chunks = list(DataFrame.read_parquet_chunked(path, 1000))
        assert [x.nrow for x in chunks[:-1]] == [1000] * (len(chunks) - 1)
        assert 0 < chunks[-1].nrow <= 1000
        assert DataFrame().rbind(*chunks) == orig

    def test_read_parquet_chunked_no_reference(self, tmp_path):
        path = str(tmp_path / "test.parquet")
        pq.write_table(test.data_frame("vehicles.csv").to_arrow(), path)
        chunks = DataFrame.read_parquet_chunked(path, 10)
        chunk = weakref.ref(next(chunks))
        assert chunk() is None

    def test_read_parquet_chunked_select_glob(self, tmp_path):
        path = str(tmp_path / "test.parquet")
        DataFrame(a=[1], price_x=[2], price_y=[3]).write_parquet(path)
        data, = DataFrame.read_parquet_chunked(path, 10, select=["price_*", "a"])
        assert data.colnames == ["price_x", "price_y", "a"]

    def test_read_parquet_chunked_select_glob_key_error(self, tmp_path):
        path = str(tmp_path / "test.parquet")
        DataFrame(a=[1], price_x=[2], price_y=[3]).write_parquet(path)
        with pytest.raises(KeyError, match="x_"):
            next(DataFrame.read_parquet_chunked(path, 10, select=["x_*"]))

    def test_read_pickle(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.pkl")
        orig.write_pickle(path)
        data = DataFrame.read_pickle(path)
        assert data == orig

    def test_read_pickle_path(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = tmp_path / "test.pkl"
        orig.write_pickle(path)
        DataFrame.read_pickle(path)

    def test_rename(self):
        orig = test.data_frame("downloads.csv")
        assert orig.colnames == ["category", "date", "downloads"]
        data = orig.rename(ymd="date")
        assert data.colnames == ["category", "ymd", "downloads"]
        assert data.category.equal(orig.category)
        assert data.ymd.equal(orig.date)
        assert data.downloads.equal(orig.downloads)

    def test_rename_duplicate_value_error(self):
        data = DataFrame(a=[1], A=[2], b=[3])
        with pytest.raises(ValueError, match="'a', 'b' → 'a'$"):
            data.rename(a="b")

    def test_rename_duplicate_function_value_error(self):
        data = DataFrame(a=[1], A=[2], b=[3])
        with pytest.raises(ValueError, match="'a', 'A' → 'a'$"):
            data.rename(str.lower)

    def test_rename_function(self):
        data = DataFrame(**{" a ": [1], "b": [2]})
        assert data.rename(str.strip).colnames == ["a", "b"]
        assert data.rename(str.strip, c="a").colnames == ["c", "b"]

    def test_rename_function_key_error(self):
        data = DataFrame(**{" a ": [1], "b": [2]})
        with pytest.raises(KeyError):
            data.rename(str.strip, c=" a ")

    def test_rename_missing_key_error(self):
        data = test.data_frame("downloads.csv")
        with pytest.raises(KeyError):
            data.rename(ymd="nope")

    def test_replace_na(self):
        orig = DataFrame(a=[1, None], b=["", "x"], c=[None, 2])
        data = orig.replace_na(a=0, b="-")
        assert data.colnames == ["a", "b", "c"]
        assert data.a.tolist() == [1, 0]
        assert data.b.tolist() == ["-", "x"]
        assert data.c.tolist() == [None, 2]
        assert orig.a.tolist() == [1, None]

    def test_replace_na_grouped(self):
        orig = DataFrame(g=[1, 2, 1, 2, 1, 2], a=[None, 1, 2, None, None, 3])
        data = orig.group_by("g").replace_na(a=PREVIOUS)
        assert data.a.tolist() == [None, 1, 2, 1, 2, 3]
        data = orig.group_by("g").replace_na(a=NEXT)
        assert data.a.tolist() == [2, 1, 2, 3, None, 3]
        assert data.g.tolist() == orig.g.tolist()

    def test_replace_na_function_type_error(self):
        data = DataFrame(a=["", "x"], b=["y", "z"])
        with pytest.raises(TypeError):
            data.replace_na(a=lambda x: x.b)

    def test_replace_na_vector(self):
        data = DataFrame(a=["", "x"], b=["y", "z"])
        assert data.replace_na(a=data.b).a.tolist() == ["y", "x"]

    def test_sample(self):
        data = test.data_frame("vehicles.csv")
        assert data.sample(10).nrow == 10
        data = DataFrame(x=np.arange(100))
        assert data.sample(100).x.tolist() == list(range(100))
        di.set_random_seed(1)
        a = data.sample(10)
        di.set_random_seed(1)
        b = data.sample(10)
        assert a.x.tolist() == b.x.tolist()

    def test_select(self):
        orig = test.data_frame("vehicles.csv")
        orig_colnames = list(orig.colnames)
        data = orig.select("make", "model")
        assert data.colnames == ["make", "model"]
        assert orig.colnames == orig_colnames

    def test_select_glob(self):
        data = DataFrame(**{"id": [1], "x_1": [2], "y": [3], "x_2": [4], "x*": [5]})
        assert data.select("x_*").colnames == ["x_1", "x_2"]
        assert data.select("x_[2-3]", "id").colnames == ["x_2", "id"]
        assert data.select("y", "*").colnames == ["y", "id", "x_1", "x_2", "x*"]
        assert data.select("x*").colnames == ["x*"]

    def test_select_glob_key_error(self):
        data = DataFrame(id=[1], x_1=[2], y=[3], x_2=[4])
        with pytest.raises(KeyError):
            data.select("z_*")

    def test_select_predicate(self):
        data = DataFrame(id=[1], a=[1.5], b=["x"], c=[2.5])
        assert data.select(di.of_type(float)).colnames == ["a", "c"]
        assert data.select("c", di.of_type(np.number)).colnames == ["c", "id", "a"]
        assert data.select(lambda x: x.is_bytes()).colnames == []

    def test_semi_join(self):
        orig = test.data_frame("downloads.csv")
        holidays = test.data_frame("holidays.csv")
        data = orig.semi_join(holidays, "date")
        assert data.nrow == 35
        assert data.ncol == orig.ncol
        assert np.sum(data.downloads) == 18226489

    def test_semi_join_multiple(self):
        a = DataFrame(k=[1, 2, 3, np.nan, 2], x=[1, 2, 3, 4, 5])
        b = DataFrame(k=[2, 1, 2, np.nan])
        assert a.semi_join(b, "k").x.tolist() == [1, 2, 5]
        a = DataFrame(k=["b", "a", "c", "", "b"], x=[1, 2, 3, 4, 5])
        b = DataFrame(k=["a", "b", "a", "", "d", "e"])
        assert a.semi_join(b, "k").x.tolist() == [1, 2, 5]

    def test_semi_join_incompatible_types_type_error(self):
        a = DataFrame(k=["b", "a", "c", "", "b"], x=[1, 2, 3, 4, 5])
        with pytest.raises(TypeError):
            a.semi_join(DataFrame(k=[1]), "k")

    def test_slice_boolean(self):
        data = DataFrame(x=[1, 2, 3], y=[4, 5, 6], z=[7, 8, 9])
        data = data.slice(rows=[True, False, True], cols=np.array([True, False, True]))
        assert data.colnames == ["x", "z"]
        assert data.x.tolist() == [1, 3]

    def test_slice_given_both(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.slice(rows=[0, 1, 2], cols=[0, 1, 2])
        assert data.nrow == 3
        assert data.ncol == 3
        assert data.colnames == orig.colnames[:3]

    def test_slice_given_cols(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.slice(cols=[0, 1, 2])
        assert data.nrow == orig.nrow
        assert data.ncol == 3
        assert data.colnames == orig.colnames[:3]

    def test_slice_given_rows(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.slice(rows=[0, 1, 2])
        assert data.nrow == 3
        assert data.ncol == orig.ncol
        assert data.colnames == orig.colnames

    def test_slice_off_boolean(self):
        data = DataFrame(x=[1, 2, 3], y=[4, 5, 6], z=[7, 8, 9])
        data = data.slice_off(rows=[True, False, True], cols=np.array([True, False, True]))
        assert data.colnames == ["y"]
        assert data.y.tolist() == [5]

    def test_slice_off_given_both(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.slice_off(rows=[0, 1, 2], cols=[0, 1, 2])
        assert data.nrow == orig.nrow - 3
        assert data.ncol == orig.ncol - 3
        assert data.colnames == orig.colnames[3:]

    def test_slice_off_given_cols(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.slice_off(cols=[0, 1, 2])
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol - 3
        assert data.colnames == orig.colnames[3:]

    def test_slice_off_given_rows(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.slice_off(rows=[0, 1, 2])
        assert data.nrow == orig.nrow - 3
        assert data.ncol == orig.ncol
        assert data.colnames == orig.colnames

    def test_sort(self):
        orig = test.data_frame("vehicles.csv").sort(id=1)
        data = orig.sort(year=-1, make=1, model=1)
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol
        assert data.year.tolist() == sorted(data.year, reverse=True)

    def test_sort_object(self):
        orig1 = test.data_frame("vehicles.csv").sort(id=1)
        data1 = orig1.sort(year=-1, make=1, model=1)
        orig2 = test.data_frame("vehicles.csv").sort(id=1)
        orig2.make = orig2.make.as_object()
        orig2.model = orig2.model.as_object()
        data2 = orig2.sort(year=-1, make=1, model=1)
        assert (data1.year == data2.year).all()
        assert (data1.make == data2.make).all()
        assert (data1.model == data2.model).all()

    def test_sort_combined(self):
        rng = np.random.default_rng(1)
        n = 1000
        data = DataFrame(a=rng.integers(-3, 3, n),
                         b=rng.integers(0, 10, n).astype("datetime64[D]"),
                         c=rng.choice(["x", "y", ""], n),
                         d=rng.random(n) < 0.5,
                         i=np.arange(n),
                         z=np.zeros(n))
        data.b[rng.random(n) < 0.1] = np.datetime64("NaT", "D")
        for dirs in itertools.product([1, -1], repeat=4):
            pairs = dict(zip("abcd", dirs))
            # A float key is never combined, sorting by it uses chained argsorts.
            assert data.sort(**pairs).i.tolist() == data.sort(**pairs, z=1).i.tolist()

    def test_sort_descending_unsigned(self):
        data = DataFrame(x=np.array([0, 3, 1], np.uint8))
        assert data.sort(x=-1).x.tolist() == [3, 1, 0]

    def test_sort_string_fixed_na(self):
        orig = DataFrame(x=np.array(["b", "", "a"]))
        data = orig.sort(x=1)
        assert orig.x.tolist() == ["b", None, "a"]
        assert data.x.tolist() == ["a", "b", None]

    @pytest.mark.parametrize("values", [
        np.array(["b", "", "a"]),
        Vector(["b", None, "a"]),
        Vector(["b", None, "a"], object),
        Vector([2.0, None, 1.0]),
        Vector([np.datetime64("2020-01-02"), None, np.datetime64("2020-01-01")]),
    ])
    def test_sort_na(self, values):
        data = DataFrame(g=[1, 1, 1], x=values)
        assert data.sort(x=1).x.is_na().tolist() == [False, False, True]
        assert data.sort(x=-1).x.is_na().tolist() == [False, False, True]
        assert data.sort(g=1, x=-1).x.is_na().tolist() == [False, False, True]
        assert data.sort(x=-1).x[0] == values[0]

    def test_split(self):
        data = DataFrame(
            x=[1, 2, 2, 3, 3, 3],
            y=[1, 1, 1, 1, 1, 2],
        )
        rows = data.split("x", "y")
        assert all(type(x) is Vector for x in rows)
        rows = [x.tolist() for x in rows]
        assert rows == [[0], [1, 2], [3, 4], [5]]

    def test_tail(self):
        data = test.data_frame("vehicles.csv")
        assert data.tail(10) == data.slice(list(range(data.nrow - 10, data.nrow)))

    def test_tail_group_wise(self):
        data = DataFrame(g=[2, 1, 2, 1, 2], x=[1, 2, 3, 4, 5])
        data = data.group_by("g").tail(2)
        assert data.g.tolist() == [1, 1, 2, 2]
        assert data.x.tolist() == [2, 4, 3, 5]

    def test_tail_negative(self):
        data = DataFrame(g=[2, 1, 2, 1, 2], x=[1, 2, 3, 4, 5])
        assert data.tail(-2).x.tolist() == [3, 4, 5]
        assert data.tail(-9).x.tolist() == []
        assert data.group_by("g").tail(-1).x.tolist() == [4, 3, 5]

    def test_to_json(self):
        orig = test.data_frame("downloads.json")
        text = orig.to_json()
        data = DataFrame.from_json(text)
        assert data == orig

    def test_to_list_of_dicts(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.to_list_of_dicts()
        assert len(data) == orig.nrow

    def test_to_arrow(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.to_arrow()
        assert isinstance(data, pa.Table)
        assert data.num_rows == orig.nrow
        assert data.num_columns == orig.ncol

    def test_to_arrow_names_column_arrow_invalid(self):
        data = DataFrame(a=[1, 2], b=Vector([1.0, [2.0, 3.0]], object))
        with pytest.raises(pa.ArrowInvalid, match="Column 'b': "):
            data.to_arrow()

    @pytest.mark.parametrize("unit", ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns"])
    def test_to_arrow_datetime_unit(self, unit):
        orig = DataFrame(a=np.array(["2026-01-01", "NaT"], f"datetime64[{unit}]"))
        data = DataFrame.from_arrow(orig.to_arrow())
        assert data.a[0] == orig.a[0]
        assert data.a.is_na().tolist() == [False, True]

    @pytest.mark.parametrize("unit", ["W", "D", "h", "m", "s", "ms", "us", "ns"])
    def test_to_arrow_timedelta_unit(self, unit):
        orig = DataFrame(a=np.array([5000, "NaT"], f"timedelta64[{unit}]"))
        data = DataFrame.from_arrow(orig.to_arrow())
        assert data.a[0] == orig.a[0]
        assert data.a.is_na().tolist() == [False, True]

    def test_to_pandas(self):
        import pandas as pd
        orig = test.data_frame("vehicles.csv")
        data = orig.to_pandas()
        assert isinstance(data, pd.DataFrame)
        assert data.shape[0] == orig.nrow
        assert data.shape[1] == orig.ncol

    def test_to_pandas_date(self):
        orig = DataFrame(a=np.array(["2024-01-01", "2024-02-01", "NaT"], "datetime64[D]"))
        data = orig.to_pandas()
        assert data.a.dt.month.tolist()[:2] == [1, 2]
        assert data.a.isna().tolist() == [False, False, True]

    def test_to_pandas_object(self):
        orig = DataFrame(a=[1, 2], b=Vector(["x", 1], object), c=[{1}, None])
        data = orig.to_pandas()
        assert data.columns.tolist() == ["a", "b", "c"]
        assert data.b.tolist() == ["x", 1]
        assert data.c.tolist() == [{1}, None]
        data = orig.select("b").to_pandas()
        assert data.b.tolist() == ["x", 1]

    def test_to_string(self):
        data = test.data_frame("vehicles.csv")
        assert data.head(0).to_string()
        assert data.head(5).to_string()

    def test_to_string_empty(self):
        data = DataFrame(a=[1])
        assert data.to_string() == "\n      a\n  int64\n  ─────\n0     1\n"
        assert data.head(0).to_string() == "\n      a\n  int64\n  ─────\n"

    def test_unique(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.unique("make", "year", "displ")
        assert data.nrow == 6415
        by = list(zip(data.make, data.year, data.displ))
        assert len(set(by)) == len(by)

    def test_unique_by_all(self):
        orig = test.data_frame("vehicles.csv")
        orig = orig.rbind(orig.tail(100))
        data = orig.unique()
        assert data.nrow == orig.nrow - 100

    def test_unique_by_large_integers(self):
        orig = DataFrame(i=[0, 2**62, 0, 2**62], j=[-2**62, 5, -2**62, 5], k=[2**62, 1, 2**62, -2**62])
        data = orig.unique("i", "j", "k")
        assert data.k.tolist() == [2**62, 1, -2**62]

    def test_unique_by_large_integers_overflowing(self):
        orig = DataFrame(i=[0, 2**61, 5, 7], j=[0, 0, 2**61, 2**61], k=[1, 1, 1, 1])
        assert orig.unique("i", "j", "k").i.tolist() == [0, 2**61, 5, 7]
        orig = DataFrame(i=[0, 2**61, 5, 5], j=[0, 0, 2**61, 2**61], k=[1, 1, 1, 1])
        assert orig.unique("i", "j", "k").i.tolist() == [0, 2**61, 5]

    def test_unique_by_large_integers_overflowing_then_more(self):
        orig = DataFrame(i=[0, 2**61, 0, 2**61, 5], j=[0, 0, 0, 0, 2**61], k=[1, 2, 1, 3, 4], l=[1.5, 1.5, 1.5, 1.5, 1.5])
        data = orig.unique()
        assert data.i.tolist() == [0, 2**61, 2**61, 5]
        assert data.k.tolist() == [1, 2, 3, 4]

    @pytest.mark.parametrize("offset", [0, 0.5])
    def test_unique_by_floats(self, offset):
        orig = DataFrame(i=[np.nan, 1 + offset, -0.0, np.nan, 1 + offset, 0.0, 2 + offset], x=[1, 2, 3, 4, 5, 6, 7])
        assert orig.unique("i").x.tolist() == [1, 2, 3, 7]
        assert orig.modify(j=1).unique("j", "i").x.tolist() == [1, 2, 3, 7]

    def test_unique_by_one(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.unique("make")
        assert data.nrow == 128
        by = list(zip(data.make))
        assert len(set(by)) == len(by)

    def test_unique_by_same_dtype(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.unique("make", "model")
        assert data.nrow == 3264
        by = list(zip(data.make, data.model))
        assert len(set(by)) == len(by)

    def test_unique_by_string_and_datetime(self):
        orig = DataFrame(a=["x", "x", "x", "y", "x", "x"],
                         b=np.array(["2023-01-01T12", "2023-01-01T12", "NaT", "2023-01-01T12", "NaT", "2023-01-02T00"], "datetime64[h]"),
                         c=np.array([60, 60, "NaT", 60, "NaT", 30], "timedelta64[m]"))
        data = orig.unique("a", "b", "c")
        assert data.a.tolist() == ["x", "x", "y", "x"]
        assert data.b.dtype == np.dtype("datetime64[h]")
        assert data.b.is_na().tolist() == [False, True, False, False]
        assert data.c.dtype == np.dtype("timedelta64[m]")
        assert data.c.is_na().tolist() == [False, True, False, False]

    def test_unique_by_sparse_codes(self):
        orig = DataFrame(i=[3, 0, 3, 1], j=[0, 1, 0, 2], k=[1, 2, 3, 4])
        data = orig.unique("i", "j")
        assert data.k.tolist() == [1, 2, 4]

    def test_unique_by_object_and_timedelta(self):
        orig = DataFrame(a=[None, None, None, None],
                         b=np.array([0, "NaT", 0, "NaT"], "timedelta64[m]"))
        assert orig.a.is_object()
        data = orig.unique("a", "b")
        assert data.b.is_na().tolist() == [False, True]

    def test_unique_by_unhashable_object(self):
        orig = DataFrame(a=Vector([[1, 2], [3], [1, 2], None], object), b=[1, 2, 1, 3])
        assert orig.unique("a").b.tolist() == [1, 2, 3]
        assert orig.unique().b.tolist() == [1, 2, 3]

    def test_unique_preserve_order(self):
        orig = test.data_frame("vehicles.csv")
        orig.order = np.arange(orig.nrow)
        assert not orig.year.sort().equal(orig.year)
        assert not orig.cyl.sort().equal(orig.cyl)
        data = orig.unique("year", "cyl")
        assert np.all(np.diff(data.order) > 0)

    def test_unselect(self):
        orig = test.data_frame("vehicles.csv")
        orig_colnames = list(orig.colnames)
        data = orig.unselect("make", "model")
        assert data.colnames == [x for x in orig_colnames if not x in ["make", "model"]]
        assert orig.colnames == orig_colnames

    def test_unselect_glob(self):
        data = DataFrame(id=[1], x_1=[2], y=[3], x_2=[4])
        assert data.unselect("x_*").colnames == ["id", "y"]
        assert data.unselect("x_1", "x_*").colnames == ["id", "y"]

    def test_unselect_glob_key_error(self):
        data = DataFrame(id=[1], x_1=[2], y=[3], x_2=[4])
        with pytest.raises(KeyError):
            data.unselect("z_*")

    def test_unselect_predicate(self):
        data = DataFrame(id=[1], a=[1.5], b=["x"], c=[2.5])
        assert data.unselect(di.of_type(float)).colnames == ["id", "b"]
        assert data.unselect("id", di.of_type(str)).colnames == ["a", "c"]
        assert data.unselect(lambda x: x.is_bytes()).colnames == ["id", "a", "b", "c"]

    def test_unselect_missing_key_error(self):
        data = test.data_frame("vehicles.csv")
        with pytest.raises(KeyError):
            data.unselect("make", "nope")

    def test_update(self):
        orig = test.data_frame("vehicles.csv")
        data = orig.update({"make": "Talbot", "test": 1})
        assert data.nrow == orig.nrow
        assert data.ncol == orig.ncol + 1
        assert np.all(data.make == "Talbot")
        assert np.all(data.test == 1)

    def test_write_csv(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.csv")
        orig.write_csv(path)
        data = DataFrame.read_csv(path)
        assert data == orig

    @pytest.mark.parametrize("extension", ["bz2", "gz", "xz"])
    def test_write_csv_compressed(self, tmp_path, extension):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / f"test.csv.{extension}")
        orig.write_csv(path)
        data = DataFrame.read_csv(path)
        assert data == orig

    @pytest.mark.parametrize("header", [True, False])
    def test_write_csv_chunks(self, tmp_path, header):
        orig = DataFrame(a=np.arange(50_001))
        path = tmp_path / "test.csv"
        orig.write_csv(path, header=header)
        rows = "".join(f"{i}\n" for i in range(50_001))
        assert path.read_text("utf-8") == ('"a"\n' if header else "") + rows

    def test_write_csv_empty(self, tmp_path):
        orig = DataFrame(a=np.array([], int))
        path = tmp_path / "test.csv"
        orig.write_csv(path)
        assert path.read_text("utf-8") == '"a"\n'

    @pytest.mark.parametrize("encoding", ["latin-1", "utf-16"])
    def test_write_csv_encoding(self, tmp_path, encoding):
        orig = DataFrame(a=["x\r\ny", "ä"] * 25_000)
        path = tmp_path / "test.csv"
        orig.write_csv(path, encoding=encoding)
        text = '"a"\n' + '"x\r\ny"\n"ä"\n' * 25_000
        assert path.read_bytes() == text.encode(encoding)

    def test_write_csv_path(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = tmp_path / "test.csv"
        orig.write_csv(path)

    def test_write_csv_timedelta(self, tmp_path):
        orig = DataFrame(a=np.array([615, 1440, "NaT"], "timedelta64[m]"))
        path = tmp_path / "test.csv"
        orig.write_csv(path)
        assert path.read_text("utf-8") == '"a"\n"10:15:00"\n"1 day 00:00:00"\n\n'
        assert orig.a.is_timedelta()

    def test_write_json(self, tmp_path):
        orig = test.data_frame("downloads.json")
        path = str(tmp_path / "test.json")
        orig.write_json(path)
        data = DataFrame.read_json(path)
        assert data == orig

    def test_write_json_path(self, tmp_path):
        orig = test.data_frame("downloads.json")
        path = tmp_path / "test.json"
        orig.write_json(path)

    def test_write_jsonl(self, tmp_path):
        orig = test.data_frame("downloads.json")
        path = tmp_path / "test.jsonl"
        orig.write_jsonl(path)
        assert len(path.read_text("utf-8").splitlines()) == orig.nrow
        data = DataFrame.read_jsonl(path)
        assert data == orig

    def test_write_jsonl_types(self, tmp_path):
        orig = DataFrame(a=[1, 2],
                         b=[1.5, np.nan],
                         c=["x", ""],
                         d=[True, False],
                         e=np.array(["2025-01-01", "NaT"], "datetime64[D]"),
                         f=[None, [1, 2]])

        path = tmp_path / "test.jsonl"
        orig.write_jsonl(path)
        expected = tmp_path / "expected.jsonl"
        orig.to_list_of_dicts().write_jsonl(expected)
        assert path.read_text("utf-8") == expected.read_text("utf-8")
        assert orig.to_json() == orig.to_list_of_dicts().to_json()

    def test_write_npz(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.npz")
        orig.write_npz(path)
        data = DataFrame.read_npz(path)
        assert data == orig

    def test_write_npz_path(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = tmp_path / "test.npz"
        orig.write_npz(path)

    @pytest.mark.parametrize("compress", [False, True])
    def test_write_npz_numpy_argument_colnames(self, tmp_path, compress):
        orig = DataFrame(file=[1, 2], allow_pickle=[True, False], name=["a", "b"])
        path = tmp_path / "test.npz"
        orig.write_npz(path, compress=compress)
        data = DataFrame.read_npz(path)
        assert data == orig
        assert data.colnames == orig.colnames

    def test_write_parquet(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.parquet")
        orig.write_parquet(path)
        data = DataFrame.read_parquet(path)
        assert data == orig

    def test_write_pickle(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = str(tmp_path / "test.pkl")
        orig.write_pickle(path)
        data = DataFrame.read_pickle(path)
        assert data == orig

    def test_write_pickle_path(self, tmp_path):
        orig = test.data_frame("vehicles.csv")
        path = tmp_path / "test.pkl"
        orig.write_pickle(path)
