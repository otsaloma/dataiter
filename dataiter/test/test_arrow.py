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

from dataiter import arrow
from dataiter import dtypes

class TestArrow:

    def test_numbers_from_arrow(self):
        x = pa.chunked_array([pa.array([1, None, 3]), pa.array([], pa.int64()), pa.array([4])])
        out = arrow.numbers_from_arrow(x, np.dtype(int))
        assert out.dtype == np.dtype(float)
        np.testing.assert_array_equal(out, [1, np.nan, 3, 4])
        out = arrow.numbers_from_arrow(x.drop_null(), np.dtype(int))
        assert out.dtype == np.dtype(int)
        assert out.tolist() == [1, 3, 4]
        x = pa.chunked_array([pa.array([1.5, None, np.nan])])
        out = arrow.numbers_from_arrow(x, np.dtype(float))
        np.testing.assert_array_equal(out, [1.5, np.nan, np.nan])

    def test_strings_from_arrow(self):
        low = pa.chunked_array([pa.array(["a", "b", None] * 20_000), pa.array([], pa.string()), pa.array(["c", "a", None] * 20_000)])
        out = arrow.strings_from_arrow(low)
        na = dtypes.string.na_object
        assert len(out) == 120_000
        assert out[:6].tolist() == ["a", "b", na, "a", "b", na]
        assert out[60_000:60_003].tolist() == ["c", "a", na]
        high = pa.chunked_array([pa.array([f"id_{i}" for i in range(60_000) for _ in range(2)])])
        out = arrow.strings_from_arrow(high)
        assert len(out) == 120_000
        assert out[:4].tolist() == ["id_0", "id_0", "id_1", "id_1"]
