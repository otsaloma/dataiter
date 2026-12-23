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
import math
import numpy as np
import operator
import pytest
import sys
import weakref

from dataiter import NEXT
from dataiter import of_type
from dataiter import PREVIOUS
from dataiter import set_random_seed
from dataiter import Vector
from numpy.dtypes import StringDType

NaN = np.nan
NaT = np.datetime64("NaT", "D")
DATE = datetime.date(2026, 11, 5)
DATETIME = datetime.datetime(2026, 11, 5, 23, 2, 10, 158123)

class TestVector:

    def test___new___iterator(self):
        a = Vector(list(range(10)))
        b = Vector(range(10))
        c = Vector(x for x in range(10))
        d = Vector(map(lambda x: x, range(10)))
        assert a.equal(b)
        assert a.equal(c)
        assert a.equal(d)

    def test___new___list_of_numpy(self):
        assert Vector([np.bool_(True)]).is_boolean()
        assert Vector([np.datetime64(DATE)]).is_datetime()
        assert Vector([np.datetime64(DATETIME)]).is_datetime()
        assert Vector([np.float64(0.5)]).is_float()
        assert Vector([np.int_(1)]).is_integer()
        assert Vector([np.object_(np)]).is_object()
        x = np.array([""], StringDType())[0]
        assert Vector([x]).is_string()

    @pytest.mark.parametrize("seq", [
        [[1, 2], [3, 4]],
        [[1, 2], [3]],
        [None, [1, 2], [3, 4]],
        [(1, 2), (3, 4)],
        [np.array([1, 2]), np.array([3, 4])],
    ])
    def test___new___sequences(self, seq):
        for x in [Vector(seq), Vector(seq, object), Vector.fast(seq, object)]:
            assert x.is_object()
            assert x.length == len(seq)

    def test___new___na(self):
        Vector([None])
        Vector([NaN])
        Vector([NaT])
        Vector([""])

    def test___new___na_boolean(self):
        # Should be upcast to object.
        # Missing values should be None.
        a = Vector([True, False, NaN, None])
        b = Vector([True, False, None, None])
        assert a.is_object()
        assert a.equal(b)

    def test___new___na_date(self):
        # Should be converted to np.datetime64.
        # Missing values should be NaT.
        a = Vector([DATE, NaT, NaN, None])
        b = Vector([DATE, NaT, NaT, NaT])
        assert a.is_datetime()
        assert a.equal(b)

    def test___new___na_datetime(self):
        # Should be converted to np.datetime64.
        # Missing values should be NaT.
        a = Vector([DATETIME, NaN, NaT, None])
        b = Vector([DATETIME, NaT, NaT, NaT])
        assert a.is_datetime()
        assert a.equal(b)

    def test___new___na_timedelta(self):
        # Should be converted to np.timedelta64.
        # Missing values should be NaT.
        td = datetime.timedelta(days=1, microseconds=1)
        a = Vector([td, NaN, np.timedelta64("NaT", "us"), None])
        assert a.dtype == np.dtype("timedelta64[us]")
        assert a.is_na().tolist() == [False, True, True, True]
        assert a[0] == td

    def test___new___na_float(self):
        # Missing values should be NaN.
        a = Vector([1.1, 2.2, NaN, None])
        b = Vector([1.1, 2.2, NaN, NaN])
        assert a.is_float()
        assert a.equal(b)

    def test___new___na_float_all(self):
        assert Vector([NaN]).is_float()
        assert Vector([None, NaN]).is_float()
        assert Vector([None]).is_object()

    def test___new___na_float_mixed_nan(self):
        # Missing values should be NaN.
        # Mixing Python and NumPy floats should be fine.
        a = Vector([1.1, np.float64(2.2), NaN])
        b = Vector([1.1, 2.2, NaN])
        assert a.is_float()
        assert a.equal(b)

    def test___new___na_float_mixed_none(self):
        # Missing values should be NaN.
        # Mixing Python and NumPy floats should be fine.
        a = Vector([1.1, np.float64(2.2), None])
        b = Vector([1.1, 2.2, NaN])
        assert a.is_float()
        assert a.equal(b)

    def test___new___na_integer(self):
        # Should be upcast to float.
        # Missing values should be NaN.
        a = Vector([1, 2, NaN, None])
        b = Vector([1, 2, NaN, NaN])
        assert a.is_float()
        assert a.equal(b)

    def test___new___na_integer_dtype(self):
        # Should be upcast to float.
        # Missing values should be NaN.
        a = Vector([np.int64(1), None, float("nan")], int)
        b = Vector([1, NaN, NaN])
        assert a.is_float()
        assert a.equal(b)
        assert Vector([np.int64(1), np.int64(2)], int).is_integer()

    def test___new___na_integer_mixed_nan(self):
        # Should be upcast to float.
        # Missing values should be NaN.
        # Mixing Python and NumPy integers should be fine.
        a = Vector([1, np.int64(2), NaN])
        b = Vector([1, 2, NaN])
        assert a.is_float()
        assert a.equal(b)

    def test___new___na_integer_mixed_none(self):
        # Should be upcast to float.
        # Missing values should be NaN.
        # Mixing Python and NumPy integers should be fine.
        a = Vector([1, np.int64(2), None])
        b = Vector([1, 2, NaN])
        assert a.is_float()
        assert a.equal(b)

    def test___new___na_object(self):
        # Missing values should be None.
        a = Vector(["a", "b", "", NaN, None], object)
        assert a.is_object()
        assert a[0] == "a"
        assert a[1] == "b"
        assert a[2] == ""
        assert a[3] is None
        assert a[4] is None

    def test___new___na_object_single(self):
        # Missing values should be None.
        a = Vector([None], object)
        assert a.is_object()
        assert a[0] is None

    def test___new___na_string(self):
        # Missing values should be blank strings.
        a = Vector(["a", "b", "", NaN, None])
        b = Vector(["a", "b", "", "", ""])
        assert a.is_string()
        assert a.equal(b)

    def test___new___string_fixed(self):
        assert Vector(np.array(["a", "b"])).is_string()
        assert Vector(np.array(["a", "b"]), "U").dtype == np.dtype("U1")

    def test__array_wrap___expect_vector(self):
        result = Vector([1, 2, 3]) * 2
        assert isinstance(result, Vector)
        assert result.tolist() == [2, 4, 6]

    def test__array_wrap___expect_scalar(self):
        result = np.mean(Vector([1, 2, 3]))
        assert np.isscalar(result)
        assert result == 2

    @pytest.mark.parametrize("op,expected", [
        (operator.eq, [False, True, False]),
        (operator.ge, [False, True, False]),
        (operator.gt, [False, False, False]),
        (operator.le, [True, True, False]),
        (operator.lt, [True, False, False]),
        (operator.ne, [True, False, True]),
    ])
    def test___eq___datetime_string(self, op, expected):
        a = Vector(["2025-01-01", "2025-01-02", None]).as_date()
        assert op(a, "2025-01-02").tolist() == expected
        b = Vector(["2025-01-01T12:00:00", "2025-01-02T00:00:00", None]).as_datetime()
        assert op(b, "2025-01-02").tolist() == expected
        for other in [["2025-01-02"] * 3, ("2025-01-02",) * 3, Vector(["2025-01-02"] * 3)]:
            assert op(a, other).tolist() == expected
            assert op(b, other).tolist() == expected

    @pytest.mark.parametrize("op,expected", [
        (operator.eq, [False, True, False]),
        (operator.ge, [True, True, False]),
        (operator.gt, [True, False, False]),
        (operator.le, [False, True, False]),
        (operator.lt, [False, False, False]),
        (operator.ne, [True, False, True]),
    ])
    def test___eq___string_datetime(self, op, expected):
        a = Vector(["2025-01-01", "2025-01-02", None]).as_date()
        assert op(Vector(["2025-01-02"] * 3), a).tolist() == expected
        b = Vector(["2025-01-01T12:00:00", "2025-01-02T00:00:00", None]).as_datetime()
        assert op(Vector(["2025-01-02"] * 3), b).tolist() == expected

    def test___eq___datetime_string_na(self):
        a = Vector(["2025-01-01", "2025-01-02"]).as_date()
        assert (a == Vector(["2025-01-01", ""])).tolist() == [True, False]
        assert (a != ["2025-01-01", None]).tolist() == [False, True]

    def test___len__(self):
        assert len(Vector([1, 2, 3])) == 3

    def test_as_boolean_int(self):
        a = Vector([1, 0]).as_boolean()
        assert a.is_boolean()
        assert np.all(a == [True, False])

    def test_as_boolean_string(self):
        a = Vector(["1", "0"]).as_boolean()
        assert a.is_boolean()
        assert np.all(a == [True, True])

    @pytest.mark.parametrize("values", [
        [1.0, None],
        [np.datetime64("2020-01-01"), None],
        ["1", None],
        [True, None],
    ])
    def test_as_boolean_na_value_error(self, values):
        with pytest.raises(ValueError):
            Vector(values).as_boolean()

    def test_as_bytes(self):
        a = Vector([0, 1]).as_bytes()
        assert a.is_bytes()
        assert np.all(a == [b"0", b"1"])

    def test_as_bytes_string(self):
        a = Vector(["a", "ö"]).as_bytes()
        assert a.is_bytes()
        assert np.all(a == [b"a", b"\xc3\xb6"])

    @pytest.mark.parametrize("values", [
        [1.5, np.nan],
        np.array(["1.5", None], object),
        ["1.5", ""],
    ])
    def test_as_bytes_missing(self, values):
        a = Vector(values).as_bytes()
        assert a.is_bytes()
        assert a.tolist() == [b"1.5", None]

    def test_as_date(self):
        a = Vector([DATETIME]).as_date()
        assert a.is_datetime()
        assert np.all(a == [np.datetime64(DATE, "D")])

    def test_as_date_year_only(self):
        a = Vector(["2020", ""]).as_date()
        assert a.tolist() == [datetime.date(2020, 1, 1), None]

    def test_as_date_digits_only_value_error(self):
        with pytest.raises(ValueError):
            Vector(["2020-01-01", "20200101"]).as_date()

    def test_as_datetime(self):
        a = Vector([DATETIME]).as_datetime()
        assert a.is_datetime()
        assert np.all(a == [np.datetime64(DATETIME, "us")])

    def test_as_datetime_errors(self):
        x = Vector(["2020-01-01T12:00:00", "12:00:00", "20200101", ""])
        a = x.as_datetime(errors="replace")
        assert a.dtype == np.dtype("datetime64[us]")
        assert a.tolist() == [datetime.datetime(2020, 1, 1, 12), None, None, None]
        b = x.as_date(errors="replace")
        assert b.dtype == np.dtype("datetime64[D]")
        assert b.tolist() == [datetime.date(2020, 1, 1), None, None, None]

    def test_as_datetime_errors_value_error(self):
        x = Vector(["2020-01-01T12:00:00", "12:00:00", "20200101", ""])
        with pytest.raises(ValueError):
            x.as_datetime()

    @pytest.mark.filterwarnings("error")
    def test_as_datetime_utc(self):
        a = Vector(["2020-01-01T12:00:00.5Z", ""]).as_datetime()
        assert a.tolist() == [datetime.datetime(2020, 1, 1, 12, 0, 0, 500000), None]
        b = Vector(["2020-01-01T12:00:00Z"]).as_date()
        assert b.tolist() == [datetime.date(2020, 1, 1)]

    @pytest.mark.parametrize("precision", ["h", "m"])
    def test_as_datetime_utc_coarse_precision(self, precision):
        x = Vector(["2020-01-01T12:00:00Z", ""]).as_datetime(precision=precision)
        assert x.dtype == np.dtype(f"datetime64[{precision}]")
        assert x.tolist() == [datetime.datetime(2020, 1, 1, 12), None]

    @pytest.mark.filterwarnings("error")
    def test_as_datetime_utc_offset(self):
        x = Vector(["2020-01-01T12:00:00+02:00", "2020-01-01 00:30:00+02:00", "???"])
        a = x.as_datetime(errors="replace")
        assert a.tolist() == [datetime.datetime(2020, 1, 1, 10), datetime.datetime(2019, 12, 31, 22, 30), None]
        b = x.as_date(errors="replace")
        assert b.tolist() == [datetime.date(2020, 1, 1), datetime.date(2019, 12, 31), None]

    @pytest.mark.filterwarnings("error")
    def test_as_datetime_utc_offset_missing(self):
        x = Vector(["", "2020-01-01T12:00:00.5+02:00", "2020-01-01 00:30:00-0530", "2020-01-01T12:00:00Z"])
        a = x.as_datetime()
        assert a.dtype == np.dtype("datetime64[us]")
        assert a.tolist() == [None, datetime.datetime(2020, 1, 1, 10, 0, 0, 500000), datetime.datetime(2020, 1, 1, 6), datetime.datetime(2020, 1, 1, 12)]
        b = x.as_date()
        assert b.dtype == np.dtype("datetime64[D]")
        assert b.tolist() == [None, datetime.date(2020, 1, 1), datetime.date(2020, 1, 1), datetime.date(2020, 1, 1)]

    @pytest.mark.filterwarnings("error")
    def test_as_datetime_utc_offset_mixed(self):
        x = Vector(["2020-01-01T12:00:00+02:00", "2020-01-01T12:00:00"])
        assert x.as_datetime().tolist() == [datetime.datetime(2020, 1, 1, 10), datetime.datetime(2020, 1, 1, 12)]

    @pytest.mark.parametrize("precision", ["us", "ns"])
    def test_as_datetime_digits_only_value_error(self, precision):
        with pytest.raises(ValueError):
            Vector(["20200101"]).as_datetime(precision)

    def test_as_datetime_precision(self):
        a = Vector([DATETIME]).as_datetime("s")
        assert a.is_datetime()
        assert np.all(a == [np.datetime64(DATETIME, "s")])

    def test_as_float(self):
        a = Vector([1, 2]).as_float()
        assert a.is_float()
        assert np.all(a == [1.0, 2.0])

    @pytest.mark.parametrize("values", [
        ["1", "", "3"],
        np.array([1, None, 3], object),
        np.array([1, "NaT", 3], "timedelta64[s]"),
    ])
    def test_as_float_missing(self, values):
        a = Vector(values).as_float()
        assert a.is_float()
        assert a.equal(Vector([1.0, np.nan, 3.0]))

    def test_as_float_strings(self):
        a = Vector(["1", "2.5", "-3e2", "inf"]).as_float()
        assert a.flags.writeable
        assert a.equal(Vector([1.0, 2.5, -300.0, np.inf]))
        assert Vector([" 1", "+2.5", "1_000"]).as_float().equal(Vector([1.0, 2.5, 1000.0]))

    def test_as_float_errors(self):
        a = Vector(["1", "", "2.5", "DQ", "-3"])
        b = a.as_float(errors="replace")
        assert b.equal(Vector([1.0, np.nan, 2.5, np.nan, -3.0]))
        c = Vector([1, None, "x", {}], object)
        assert c.as_float(errors="replace").equal(Vector([1.0, np.nan, np.nan, np.nan]))

    def test_as_float_errors_value_error(self):
        a = Vector(["1", "", "2.5", "DQ", "-3"])
        with pytest.raises(ValueError):
            a.as_float()

    def test_as_float_errors_repetitive(self):
        a = Vector(["1", "", "2.5", "DQ", "-3"] * 1000)
        b = a.as_float(errors="replace")
        assert b.equal(Vector([1.0, np.nan, 2.5, np.nan, -3.0] * 1000))

    def test_as_integer(self):
        a = Vector([1.1, 2.2]).as_integer()
        assert a.is_integer()
        assert np.all(a == [1, 2])

    @pytest.mark.parametrize("values", [
        [1.0, None],
        [np.datetime64("2020-01-01"), None],
        ["1", None],
    ])
    def test_as_integer_na_value_error(self, values):
        with pytest.raises(ValueError):
            Vector(values).as_integer()

    def test_as_object(self):
        a = Vector([1, 2]).as_object()
        assert a.is_object()
        assert np.all(a == [1, 2])

    def test_as_string(self):
        a = Vector([1, 2]).as_string()
        assert a.is_string()
        assert np.all(a == ["1", "2"])

    @pytest.mark.parametrize("values,expected", [
        ([1.5, np.nan, 3.5], ["1.5", None, "3.5"]),
        (np.array(["a", None, "c"], object), ["a", None, "c"]),
        (np.array(["2020-01-01", "NaT", "2020-01-03"], "datetime64[D]"), ["2020-01-01", None, "2020-01-03"]),
    ])
    def test_as_string_missing(self, values, expected):
        a = Vector(values).as_string()
        assert a.is_string()
        assert a.tolist() == expected

    def test_concat(self):
        a = Vector([1, 2, 3])
        b = Vector([4, 5, 6])
        c = Vector([7, 8, 9])
        assert a.concat(b, c).tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9]

    def test_drop_na(self):
        a = Vector([1, 2, 3, None])
        b = a.drop_na()
        assert b.tolist() == [1, 2, 3]

    def test_dt(self):
        a = Vector(["2025-01-11"], np.datetime64)
        assert a.dt.year().tolist() == [2025]
        assert a.dt.month().tolist() == [1]
        assert a.dt.day().tolist() == [11]
        assert a.dt.floor("month").tolist() == [datetime.date(2025, 1, 1)]
        assert a.dt.isoformat().tolist() == ["2025-01-11"]

    @pytest.mark.parametrize("proxy", ["dt", "re", "str"])
    def test_proxy_no_reference_cycle(self, proxy):
        # The vector should be freed without waiting for garbage collection.
        a = Vector(["a"])
        getattr(a, proxy)
        ref = weakref.ref(a)
        del a
        assert ref() is None

    def test_equal_boolean(self):
        a = Vector([True, False])
        b = Vector([True, False])
        assert a.equal(b)
        assert not a.equal(b[::-1])

    def test_equal_date(self):
        a = Vector([DATE, NaT])
        b = Vector([DATE, NaT])
        assert a.equal(b)
        assert not a.equal(b[::-1])

    def test_equal_datetime(self):
        a = Vector([DATETIME, NaT])
        b = Vector([DATETIME, NaT])
        assert a.equal(b)
        assert not a.equal(b[::-1])

    def test_equal_float(self):
        a = Vector([1.1, 2.2, NaN])
        b = Vector([1.1, 2.2, NaN])
        assert a.equal(b)
        assert not a.equal(b[::-1])

    def test_equal_integer(self):
        a = Vector([1, 2, 3])
        b = Vector([1, 2, 3])
        assert a.equal(b)
        assert not a.equal(b[::-1])

    def test_equal_string(self):
        a = Vector(["a", "b", ""])
        b = Vector(["a", "b", ""])
        assert a.equal(b)
        assert not a.equal(b[::-1])

    def test_fast(self):
        a = Vector.fast([1, 2, 3], int)
        b = Vector([1, 2, 3], int)
        assert a.is_integer()
        assert a.equal(b)

    def test_fast_iterator(self):
        a = Vector.fast(list(range(10)))
        b = Vector.fast(range(10))
        c = Vector.fast(x for x in range(10))
        d = Vector.fast(map(lambda x: x, range(10)))
        assert a.equal(b)
        assert a.equal(c)
        assert a.equal(d)

    def test_fast_string_fixed(self):
        assert Vector.fast(np.array(["a", "b"])).is_string()

    def test_get_memory_use(self):
        a = Vector(range(100))
        assert a.get_memory_use() > 100

    def test_get_memory_use_object(self):
        a = Vector(["1", "12", "123"], object)
        assert a.get_memory_use() > 3

    def test_get_memory_use_object_nested(self):
        a = Vector([[1, "a"], {"k": (2,)}], object)
        assert a.get_memory_use() == (16 +
                                      sys.getsizeof([1, "a"]) + sys.getsizeof(1) + sys.getsizeof("a") +
                                      sys.getsizeof({"k": (2,)}) + sys.getsizeof("k") +
                                      sys.getsizeof((2,)) + sys.getsizeof(2))

    def test_get_memory_use_string(self):
        a = Vector(["a" * 100, "b" * 100])
        assert a.get_memory_use() > 200

    def test_get_memory_use_string_short(self):
        a = Vector(["a" * 15, "b" * 15])
        assert a.get_memory_use() == 32

    def test_head(self):
        a = Vector([1, 2, 3, 4, 5])
        assert a.head(3).tolist() == [1, 2, 3]

    def test_head_negative(self):
        a = Vector([1, 2, 3, 4, 5])
        assert a.head(-2).tolist() == [1, 2, 3]
        assert a.head(-9).tolist() == []

    def test_is_boolean(self):
        assert not Vector([b"1"]).is_boolean()
        assert Vector([True]).is_boolean()
        assert not Vector([1]).is_boolean()
        assert not Vector([1.1]).is_boolean()
        assert not Vector(["a"]).is_boolean()
        assert not Vector([DATE]).is_boolean()
        assert not Vector([DATETIME]).is_boolean()
        assert not Vector([self]).is_boolean()

    def test_is_bytes(self):
        assert Vector([b"1"]).is_bytes()
        assert not Vector([True]).is_bytes()
        assert not Vector([1]).is_bytes()
        assert not Vector([1.1]).is_bytes()
        assert not Vector(["a"]).is_bytes()
        assert not Vector([DATE]).is_bytes()
        assert not Vector([DATETIME]).is_bytes()
        assert not Vector([self]).is_bytes()

    def test_is_datetime(self):
        assert not Vector([b"1"]).is_datetime()
        assert not Vector([True]).is_datetime()
        assert not Vector([1]).is_datetime()
        assert not Vector([1.1]).is_datetime()
        assert not Vector(["a"]).is_datetime()
        assert Vector([DATE]).is_datetime()
        assert Vector([DATETIME]).is_datetime()
        assert not Vector([self]).is_datetime()

    def test_is_float(self):
        assert not Vector([b"1"]).is_float()
        assert not Vector([True]).is_float()
        assert not Vector([1]).is_float()
        assert Vector([1.1]).is_float()
        assert not Vector(["a"]).is_float()
        assert not Vector([DATE]).is_float()
        assert not Vector([DATETIME]).is_float()
        assert not Vector([self]).is_float()

    @pytest.mark.parametrize("values", [["a", "c"], ("a", "c"), {"a", "c"}, iter(["a", "c"]), Vector(["a", "c"])])
    def test_is_in(self, values):
        a = Vector(["a", "b", "c", "d"])
        assert a.is_in(values).tolist() == [True, False, True, False]

    def test_is_in_datetime_string(self):
        a = Vector(["2025-01-01", "2025-01-02", None]).as_date()
        assert a.is_in(["2025-01-02"]).tolist() == [False, True, False]
        assert a.is_in({"2025-01-01", "2025-01-02"}).tolist() == [True, True, False]
        assert a.is_in(Vector(["2025-01-02"])).tolist() == [False, True, False]

    def test_is_in_many_strings(self):
        a = Vector([str(i) for i in range(100)])
        values = [str(i) for i in range(0, 100, 3)]
        assert a.is_in(values).tolist() == np.isin(np.array(a.tolist()), values).tolist()
        large = Vector(np.tile(["a", "b", "c", "d", "e", ""], 40_000))
        expected = np.tile([True, False, True, True, False, True], 40_000)
        assert np.array_equal(large.is_in(["a", "c", "d", ""]), expected)

    def test_is_in_scalar_type_error(self):
        with pytest.raises(TypeError):
            Vector(["ab", "a"]).is_in("ab")

    def test_is_integer(self):
        assert not Vector([b"1"]).is_integer()
        assert not Vector([True]).is_integer()
        assert Vector([1]).is_integer()
        assert not Vector([1.1]).is_integer()
        assert not Vector(["a"]).is_integer()
        assert not Vector([DATE]).is_integer()
        assert not Vector([DATETIME]).is_integer()
        assert not Vector([self]).is_integer()

    def test_is_na_bytes(self):
        a = Vector([b"a", b"b", None])
        assert a.is_bytes()
        assert a.is_na().tolist() == [False, False, True]
        assert a.na_value == b""
        assert a.na_dtype == a.dtype

    def test_is_na_date(self):
        a = Vector([DATE, DATE, NaT])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_na_datetime(self):
        a = Vector([DATETIME, DATETIME, NaT])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_na_float(self):
        a = Vector([1, 2, None])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_na_object(self):
        a = Vector([self, self, None])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_na_string(self):
        a = Vector(["a", "b", ""])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_na_timedelta_date(self):
        a = Vector([DATE, DATE, NaT]) - Vector([DATE])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_na_timedelta_datetime(self):
        a = Vector([DATETIME, DATETIME, NaT]) - Vector([DATETIME])
        assert a.is_na().tolist() == [False, False, True]

    def test_is_not_na(self):
        a = Vector([1, 2, None])
        assert a.is_not_na().tolist() == [True, True, False]

    def test_is_number(self):
        assert not Vector([b"1"]).is_number()
        assert not Vector([True]).is_number()
        assert Vector([1]).is_number()
        assert Vector([1.1]).is_number()
        assert not Vector(["a"]).is_number()
        assert not Vector([DATE]).is_number()
        assert not Vector([DATETIME]).is_number()
        assert not Vector([self]).is_number()

    def test_is_object(self):
        assert not Vector([b"1"]).is_object()
        assert not Vector([True]).is_object()
        assert not Vector([1]).is_object()
        assert not Vector([1.1]).is_object()
        assert not Vector(["a"]).is_object()
        assert not Vector([DATE]).is_object()
        assert not Vector([DATETIME]).is_object()
        assert Vector([self]).is_object()

    def test_is_string(self):
        assert not Vector([b"1"]).is_string()
        assert not Vector([True]).is_string()
        assert not Vector([1]).is_string()
        assert not Vector([1.1]).is_string()
        assert Vector(["a"]).is_string()
        assert not Vector([DATE]).is_string()
        assert not Vector([DATETIME]).is_string()
        assert not Vector([self]).is_string()

    def test_is_timedelta_date(self):
        date = Vector([DATE])
        assert (date - date).is_timedelta()

    def test_is_timedelta_datetime(self):
        datetime = Vector([DATETIME])
        assert (datetime - datetime).is_timedelta()

    def test_map(self):
        a = Vector([1, 2, 3, 4, 5])
        assert a.map(math.pow, 2).tolist() == [1, 4, 9, 16, 25]

    def test_map_dtype(self):
        a = Vector(["a", "ab", "abc"], object)
        b = a.map(str.replace, "a", "x", dtype=object)
        assert b.tolist() == ["x", "xb", "xbc"]
        assert b.is_object()

    def test_map_get_repetitive(self):
        a = Vector(["a", "b", "", "c"] * 1000)
        b = a.map({"a": 1, "b": 2}.get)
        assert b.is_float()
        assert b.equal(Vector([1, 2, np.nan, np.nan] * 1000))
        b = a.map({"a": "x", "": "y"}.get, "z")
        assert b.equal(Vector(["x", "z", "y", "z"] * 1000))

    def test_map_get_repetitive_dtype(self):
        a = Vector([1.5, np.nan, 2.5] * 1000)
        b = a.map({1.5: 1}.get, 0, dtype=float)
        assert b.is_float()
        assert b.equal(Vector([1.0, 0.0, 0.0] * 1000))

    def test_of_type(self):
        assert of_type(float)(Vector(np.array([1.5], np.float32)))
        assert of_type(int, float)(Vector([1]))
        assert of_type(np.number)(Vector([1.5]))
        assert of_type(str)(Vector(["a"]))
        assert of_type(object)(Vector([[1]]))
        assert of_type(np.datetime64)(Vector([datetime.date(2025, 1, 1)]))
        assert not of_type(float)(Vector([1]))
        assert not of_type(str)(Vector([1.5]))
        assert not of_type(int)(Vector([True]))

    def test_range(self):
        a = Vector([1, 2, 3, 4, 5, None])
        assert a.range().tolist() == [1, 5]

    def test_range_datetime(self):
        a = Vector(["2025-02-01", None, "2025-01-01"]).as_datetime()
        assert a.range().equal(Vector(["2025-01-01", "2025-02-01"]).as_datetime())

    def test_range_string(self):
        a = Vector(["b", "", "a"])
        assert a.range().tolist() == ["a", "b"]

    def test_range_na(self):
        a = Vector([np.nan, np.nan], float)
        assert a.range().is_na().all()

    def test_rank_average(self):
        a = Vector([1, 2, 1, 2, 2, 3])
        b = a.rank(method="average")
        assert b.tolist() == [1.5, 4, 1.5, 4, 4, 6]

    def test_rank_average_na(self):
        a = Vector([NaN, 1, 2, 2, NaN])
        b = a.rank(method="average")
        assert b.tolist() == [4.5, 1, 2.5, 2.5, 4.5]

    def test_rank_dense(self):
        a = Vector([1, 3, 1, 3, 4])
        b = a.rank(method="dense")
        assert b.tolist() == [1, 2, 1, 2, 3]

    def test_rank_dense_na(self):
        a = Vector([NaN, 1, 2, 2, NaN])
        b = a.rank(method="dense")
        assert b.tolist() == [3, 1, 2, 2, 3]

    def test_rank_max(self):
        a = Vector([1, 2, 1, 2, 3])
        b = a.rank(method="max")
        assert b.tolist() == [2, 4, 2, 4, 5]

    def test_rank_max_na(self):
        a = Vector([NaN, 1, 2, 3, NaN])
        b = a.rank(method="max")
        assert b.tolist() == [5, 1, 2, 3, 5]

    def test_rank_min(self):
        a = Vector([1, 2, 1, 2, 3])
        b = a.rank(method="min")
        assert b.tolist() == [1, 3, 1, 3, 5]

    def test_rank_min_na(self):
        a = Vector([NaN, 1, 2, 3, NaN])
        b = a.rank(method="min")
        assert b.tolist() == [4, 1, 2, 3, 4]
        a = Vector([NaN, 1, 2, 2, NaN])
        b = a.rank(method="min")
        assert b.tolist() == [4, 1, 2, 2, 4]

    def test_rank_ordinal(self):
        a = Vector([1, 2, 1, 2, 3])
        b = a.rank(method="ordinal")
        assert b.tolist() == [1, 3, 2, 4, 5]

    def test_rank_ordinal_na(self):
        a = Vector([NaN, 1, 2, 3, NaN])
        b = a.rank(method="ordinal")
        assert b.tolist() == [4, 1, 2, 3, 5]

    def test_rank_na_all(self):
        a = Vector([NaN, NaN, NaN])
        assert a.rank(method="min").tolist() == [1, 1, 1]
        assert a.rank(method="max").tolist() == [3, 3, 3]
        assert a.rank(method="average").tolist() == [2, 2, 2]
        assert a.rank(method="dense").tolist() == [1, 1, 1]
        assert a.rank(method="ordinal").tolist() == [1, 2, 3]

    def test_rank_descending(self):
        a = Vector([1, 2, 1, NaN, 3])
        assert a.rank(method="min", dir=-1).tolist() == [3, 2, 3, 5, 1]
        assert a.rank(method="max", dir=-1).tolist() == [4, 2, 4, 5, 1]
        assert a.rank(method="average", dir=-1).tolist() == [3.5, 2, 3.5, 5, 1]
        assert a.rank(method="dense", dir=-1).tolist() == [3, 2, 3, 4, 1]
        assert a.rank(method="ordinal", dir=-1).tolist() == [3, 2, 4, 5, 1]
        b = Vector(["b", "a", "c", ""])
        assert b.rank(dir=-1).tolist() == [2, 3, 1, 4]
        assert b.rank(method="dense", dir=-1).tolist() == [2, 3, 1, 4]

    def test_rank_string_sorted_runs(self):
        # https://github.com/numpy/numpy/issues/33089
        a = Vector([f"{i:04d}" for i in range(128)] * 2)
        assert a.rank(method="min").tolist() == [2 * i + 1 for i in range(128)] * 2
        assert a.rank(method="max").tolist() == [2 * i + 2 for i in range(128)] * 2
        assert a.rank(method="average").tolist() == [2 * i + 1.5 for i in range(128)] * 2
        assert a.rank(method="ordinal", dir=-1).tolist() == [256 - 2 * i - 1 for i in range(128)] + [256 - 2 * i for i in range(128)]

    def test_rank_without_ties(self):
        # Without ties, all methods should give the same result.
        a = Vector([NaN, 3, 2, 4, 5, 1])
        assert a.rank(method="min").equal(a.rank(method="max"))
        assert a.rank(method="min").equal(a.rank(method="average"))
        assert a.rank(method="min").equal(a.rank(method="ordinal"))
        assert a.rank(method="min").equal(a.rank(method="dense"))

    def test_re(self):
        a = Vector(["great", "fantastic"])
        assert a.re.sub(r"$", r"!").tolist() == ["great!", "fantastic!"]
        assert a.re.sub(r"a", r"o", 1).tolist() == ["greot", "fontastic"]
        assert a.re.sub(r"a", repl=r"o", count=1).tolist() == ["greot", "fontastic"]
        assert a.re.sub(pattern=r"a", repl=r"o").tolist() == ["greot", "fontostic"]
        assert a.re.extract(r"(.)a", 1).tolist() == ["e", "f"]
        assert a.re.split(r"a", 1).tolist() == [["gre", "t"], ["f", "ntastic"]]

    def test_replace_na(self):
        a = Vector([1, 2, 3, None])
        assert a.replace_na(0).tolist() == [1, 2, 3, 0]

    def test_replace_na_function_type_error(self):
        a = Vector([1, None])
        with pytest.raises(TypeError):
            a.replace_na(lambda x: 0)

    def test_replace_na_vector(self):
        a = Vector([1, None, None])
        assert a.replace_na(Vector([4, 5, None])).tolist() == [1, 5, None]
        assert a.replace_na([4, 5, 6]).tolist() == [1, 5, 6]
        a = Vector(["a", "", ""])
        assert a.replace_na(Vector(["x", "y", ""])).tolist() == ["a", "y", None]

    def test_replace_na_no_missing(self):
        a = Vector([1, 2, 3])
        assert a.replace_na("").tolist() == [1, 2, 3]

    def test_replace_na_next(self):
        a = Vector([None, 1, None, None, 4, None])
        assert a.replace_na(NEXT).tolist() == [1, 1, 4, 4, 4, None]

    def test_replace_na_previous(self):
        a = Vector([None, 1, None, None, 4, None])
        assert a.replace_na(PREVIOUS).tolist() == [None, 1, 1, 1, 4, 4]
        assert a.replace_na(PREVIOUS).replace_na(NEXT).tolist() == [1, 1, 1, 1, 4, 4]

    @pytest.mark.parametrize("values", [
        ["a", None, "c"],
        [True, None, False],
        [datetime.date(2026, 1, 1), None, datetime.date(2026, 1, 3)],
        [datetime.timedelta(1), None, datetime.timedelta(3)],
    ])
    def test_replace_na_previous_types(self, values):
        a = Vector(values)
        b = a.replace_na(PREVIOUS)
        assert b.dtype == a.dtype
        assert b.tolist() == [values[0], values[0], values[2]]

    def test_round(self):
        a = Vector([1.234, 15.0, NaN])
        for decimals in [0, 2, -1]:
            assert isinstance(a.round(decimals), Vector)
            assert isinstance(np.round(a, decimals), Vector)
        assert a.round(2).tolist()[:2] == [1.23, 15.0]
        assert a.round(-1).tolist()[:2] == [0.0, 20.0]
        assert isinstance(Vector([15, 25]).round(-1), Vector)

    def test_sample(self):
        a = Vector([1, 2, 3, 4, 5])
        assert np.all(a.sample(3).is_in(a))
        assert a.sample(5).tolist() == [1, 2, 3, 4, 5]
        set_random_seed(1)
        b = a.sample(3)
        set_random_seed(1)
        assert a.sample(3).tolist() == b.tolist()

    def test_shift(self):
        a = Vector([1, 2, 3])
        assert a.shift().tolist() == [None, 1, 2]
        assert a.shift(2).tolist() == [None, None, 1]
        assert a.shift(5).tolist() == [None, None, None]
        assert a.shift(-1).tolist() == [2, 3, None]
        assert a.shift(-2).tolist() == [3, None, None]
        assert a.shift(-5).tolist() == [None, None, None]
        assert a.shift(0).tolist() == [1, 2, 3]
        assert a.shift(0).is_integer()
        assert Vector(["a", "b"]).shift().tolist() == [None, "a"]
        assert Vector(["a", "b"]).shift(-1).tolist() == ["b", None]

    def test_sort(self):
        a = Vector([3, 4, 2, 1, 5])
        assert a.sort(dir=1).tolist() == [1, 2, 3, 4, 5]
        assert a.sort(dir=-1).tolist() == [5, 4, 3, 2, 1]

    def test_sort_np_sort(self):
        a = Vector([3, 4, 2, 1, 5])
        b = np.sort(a)
        assert isinstance(b, Vector)
        assert b.tolist() == [1, 2, 3, 4, 5]
        assert a.tolist() == [3, 4, 2, 1, 5]
        assert np.histogram(a, bins=[0, 2, 6])[0].tolist() == [1, 4]

    def test_sort_object(self):
        a = Vector([1, None, True, None, "Hello"], object)
        assert a.sort(dir=1).tolist() == [1, "Hello", True, None, None]
        assert a.sort(dir=-1).tolist() == [True, "Hello", 1, None, None]

    def test_sort_string(self):
        a = Vector(["abc", "def", "", "bcd", "cde"], str)
        assert a.sort(dir=1).tolist() == ["abc", "bcd", "cde", "def", None]
        assert a.sort(dir=-1).tolist() == ["def", "cde", "bcd", "abc", None]

    def test_sort_na(self):
        a = Vector([None, 1, 2, 3, 4, 5, None])
        assert a.sort(dir=1).tolist() == [1, 2, 3, 4, 5, None, None]
        assert a.sort(dir=-1).tolist() == [5, 4, 3, 2, 1, None, None]

    def test_str(self):
        a = Vector(["asdf", "1234"])
        assert a.str.isalpha().tolist() == [True, False]
        assert a.str.str_len().tolist() == [4, 4]
        assert a.str.upper().tolist() == ["ASDF", "1234"]

    def test_str_contains(self):
        a = Vector(["asdf", "1234"])
        assert a.str.contains("df").tolist() == [True, False]
        assert a.str.contains("23").tolist() == [False, True]

    def test_str_contains_missing(self):
        a = Vector(["asdf", ""])
        assert a.str.contains("df").tolist() == [True, False]
        assert a.str.contains("").tolist() == [True, True]

    def test_str_contains_vector(self):
        a = Vector(["asdf", "1234"])
        assert a.str.contains(Vector(["sd", "23"])).tolist() == [True, True]
        assert a.str.contains(Vector(["23", "sd"])).tolist() == [False, False]

    def test_str_contains_unicode(self):
        a = Vector(["café", "café", "北京", "a\x00"])
        assert a.str.contains("é").tolist() == [True, False, False, False]
        assert a.str.contains("北").tolist() == [False, False, True, False]
        assert a.str.contains("\x00").tolist() == [False, False, False, True]

    def test_str_count(self):
        a = Vector(["aaaa café", ""])
        assert a.str.count("a").tolist() == [5, 0]
        a = Vector(["aaaa, a long string with café and 日本語 in it", ""] * 1000)
        for sub in ["a", "aa", "é", "日本", "x", ""]:
            assert a.str.count(sub).tolist() == [(x or "").count(sub) for x in a.tolist()]
        assert a.str.count("a", 2).tolist() == [(x or "")[2:].count("a") for x in a.tolist()]
        assert a.str.count("a").dtype == np.int64
        assert isinstance(a.str.count("a"), Vector)

    def test_str_endswith(self):
        a = Vector(["a long string, café", "1234", ""])
        assert a.str.endswith("café").tolist() == [True, False, False]
        assert a.str.endswith("").tolist() == [True, True, True]
        assert a.str.endswith("12", 0, 2).tolist() == [False, True, False]
        assert a.str.endswith(Vector(["é", "4", "x"])).tolist() == [True, True, False]
        assert isinstance(a.str.endswith("4"), Vector)

    def test_str_partition(self):
        a = Vector(["A B C", "A", ""])
        before, sep, after = a.str.partition(" ")
        assert before.tolist() == ["A", "A", None]
        assert sep.tolist() == [" ", None, None]
        assert after.tolist() == ["B C", None, None]
        assert isinstance(before, Vector)

    def test_str_replace(self):
        a = Vector(["A & B, café", "AAA", ""])
        assert a.str.replace("&", "AND").tolist() == ["A AND B, café", "AAA", None]
        assert a.str.replace("é", "e").tolist() == ["A & B, cafe", "AAA", None]
        assert a.str.replace("A", "").tolist() == [" & B, café", None, None]
        assert a.str.replace("A", "a", 2).tolist() == ["a & B, café", "aaA", None]
        assert a.str.replace("", "-").tolist() == ["-A- -&- -B-,- -c-a-f-é-", "-A-A-A-", "-"]
        assert a.str.replace(Vector(["A", "B", "C"]), "x").tolist() == ["x & B, café", "AAA", None]
        assert isinstance(a.str.replace("A", "a"), Vector)

    def test_str_replace_large(self):
        a = Vector(["A & B, café", "AAA", ""] * 10_000)
        assert a.str.replace("A", "x").tolist() == ["x & B, café", "xxx", None] * 10_000

    def test_str_rpartition(self):
        a = Vector(["A B C", "A", ""])
        before, sep, after = a.str.rpartition(" ")
        assert before.tolist() == ["A B", None, None]
        assert sep.tolist() == [" ", None, None]
        assert after.tolist() == ["C", "A", None]
        assert isinstance(after, Vector)

    def test_str_slice(self):
        a = Vector(["asdf", "1234", ""])
        assert a.str.slice(2).tolist() == ["as", "12", None]
        assert a.str.slice(1, -1).tolist() == ["sd", "23", None]
        assert a.str.slice(0, Vector([1, 2, 3])).tolist() == ["a", "12", None]
        assert a.str.slice([0, 1, 2], [1, 2, 3]).tolist() == ["a", "2", None]
        assert isinstance(a.str.slice(2), Vector)

    def test_str_slice_long(self):
        a = Vector(["a long string with café and 日本語 in it", "123456789012345678901234567890", ""] * 1000)
        for args in [(3,), (-3,), (2, None), (None, -2), (-5, -2), (17, 100)]:
            expected = [x[slice(*args)] or None if x else None for x in a.tolist()]
            assert a.str.slice(*args).tolist() == expected
        assert isinstance(a.str.slice(2), Vector)

    def test_str_str_len(self):
        a = Vector(["café", ""])
        assert a.str.str_len().tolist() == [4, 0]
        a = Vector(["a long string with café and 日本語 in it", ""] * 1000)
        assert a.str.str_len().tolist() == [37, 0] * 1000
        assert a.str.str_len().dtype == np.int64
        assert isinstance(a.str.str_len(), Vector)

    def test_str_startswith(self):
        a = Vector(["café, a long string", "1234", ""])
        assert a.str.startswith("café").tolist() == [True, False, False]
        assert a.str.startswith("").tolist() == [True, True, True]
        assert a.str.startswith("34", 2).tolist() == [False, True, False]
        assert a.str.startswith(Vector(["c", "1", "x"])).tolist() == [True, True, False]
        assert isinstance(a.str.startswith("1"), Vector)

    def test_tail(self):
        a = Vector([1, 2, 3, 4, 5])
        assert a.tail(3).tolist() == [3, 4, 5]

    def test_tail_negative(self):
        a = Vector([1, 2, 3, 4, 5])
        assert a.tail(-2).tolist() == [3, 4, 5]
        assert a.tail(-9).tolist() == []

    def test_to_string(self):
        assert Vector(np.arange(1)).to_string()
        assert Vector(np.arange(1000)).to_string()
        assert Vector(np.arange(1000000)).to_string()

    def test_to_strings_boolean(self):
        a = [True, False]
        b = ["True", "False"]
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_date(self):
        a = [DATE, DATE]
        b = [DATE.isoformat(), DATE.isoformat()]
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_datetime(self):
        a = [DATETIME, DATETIME]
        b = [DATETIME.isoformat(), DATETIME.isoformat()]
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_datetime_coarsest_unit(self):
        a = Vector(["2025-01-01T12:00:00", None]).as_datetime()
        assert a.to_strings().tolist() == ["2025-01-01T12:00:00", "NaT"]
        a = Vector(["2025-01-01T12:00:00", "2025-01-01T12:00:00.5"]).as_datetime()
        assert a.to_strings().tolist() == ["2025-01-01T12:00:00.000", "2025-01-01T12:00:00.500"]

    def test_to_strings_float(self):
        a = [0.1, 1/3]
        b = ["0.100000", "0.333333"]
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_integer(self):
        a = [1, 2]
        b = ["1", "2"]
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_string(self):
        a = ["a", "b"]
        b = ['"a"', '"b"']
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_string_newline(self):
        a = ["a\nb", "c\nd"]
        b = ['"a\nb"', '"c\nd"']
        assert Vector(a).to_strings().tolist() == b

    def test_to_strings_string_newline_truncate(self):
        # Used especially by DataFrame.to_strings to avoid ruining
        # tabular display with a multiline mess.
        a = ["a\nb", "c\nd"]
        b = ["a…", "c…"]
        assert Vector(a).to_strings(quote=False, truncate_width=36).tolist() == b

    def test_to_strings_timedelta_date(self):
        a = Vector([DATE, DATE])
        a = (a + np.timedelta64(1, "D")) - a
        b = ["1 day", "1 day"]
        assert a.to_strings().tolist() == b

    def test_to_strings_timedelta_datetime(self):
        a = Vector([DATETIME, DATETIME])
        a = (a + np.timedelta64(1, "us")) - a
        b = ["00:00:00.000001", "00:00:00.000001"]
        assert a.to_strings().tolist() == b

    def test_tolist_boolean(self):
        a = [True, False]
        b = [True, False]
        assert Vector(a).tolist() == b

    def test_tolist_date(self):
        a = [DATE, NaT]
        b = [DATE, None]
        assert Vector(a).tolist() == b

    def test_tolist_datetime(self):
        a = [DATETIME, NaT]
        b = [DATETIME, None]
        assert Vector(a).tolist() == b

    def test_tolist_float(self):
        a = [1.1, 2.2, NaN]
        b = [1.1, 2.2, None]
        assert Vector(a).tolist() == b

    def test_tolist_integer(self):
        a = [1, 2]
        b = [1, 2]
        assert Vector(a).tolist() == b

    def test_tolist_object(self):
        a = [True, False, None]
        b = [True, False, None]
        assert Vector(a).tolist() == b

    def test_tolist_string(self):
        a = ["a", "b", ""]
        b = ["a", "b", None]
        assert Vector(a).tolist() == b

    def test_tolist_timedelta_date(self):
        a = Vector([DATE, DATE])
        a = (a + np.timedelta64(1, "D")) - a
        b = [datetime.timedelta(days=1), datetime.timedelta(days=1)]
        assert Vector(a).tolist() == b

    def test_tolist_timedelta_datetime(self):
        a = Vector([DATETIME, DATETIME])
        a = (a + np.timedelta64(1, "us")) - a
        b = [datetime.timedelta(microseconds=1), datetime.timedelta(microseconds=1)]
        assert Vector(a).tolist() == b

    def test_unique_int(self):
        a = Vector([1, 2, None, 1, 2, 3])
        assert a.unique().tolist() == [1, 2, None, 3]

    def test_unique_np_unique(self):
        a = Vector([3, 1, 3, 2])
        values, counts = np.unique(a, return_counts=True)
        assert isinstance(values, Vector)
        assert values.tolist() == [1, 2, 3]
        assert counts.tolist() == [1, 1, 2]
        assert np.unique_counts(a).counts.tolist() == [1, 1, 2]

    def test_unique_object(self):
        a = Vector([True, None, False, True, None])
        assert a.unique().tolist() == [True, None, False]
        a = Vector([[1], None, [1], [2]])
        assert a.unique().tolist() == [[1], None, [2]]

    def test_unique_string(self):
        a = Vector(["a", "b", None, "a", "b", "c"])
        assert a.unique().tolist() == ["a", "b", None, "c"]
