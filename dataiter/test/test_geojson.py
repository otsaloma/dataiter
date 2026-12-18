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

import json
import pytest

from dataiter import GeoJSON
from dataiter import test

class TestGeoJSON:

    path = "neighbourhoods.geojson"

    def test_read(self):
        path = str(test.get_data_path(self.path))
        data = GeoJSON.read(path)
        assert data.nrow == 233
        assert data.ncol == 3
        assert data.geometry[0].type == "MultiPolygon"
        assert data.metadata.type == "FeatureCollection"

    def test_metadata(self):
        data = GeoJSON.read(test.get_data_path(self.path))
        data.metadata.name = "neighbourhoods"
        for new in [data.filter(neighbourhood_group="Queens"), data.copy(), data.deepcopy()]:
            assert new.metadata == data.metadata
            new.metadata.name = "new"
            assert data.metadata.name == "neighbourhoods"

    def test_read_select(self):
        path = test.get_data_path(self.path)
        data = GeoJSON.read(path, select=["neighbourhood"])
        assert data.colnames == ["neighbourhood", "geometry"]

    def test_read_select_glob(self):
        path = test.get_data_path(self.path)
        data = GeoJSON.read(path, select=["geometry", "*_group"])
        assert data.colnames == ["neighbourhood_group", "geometry"]
        with pytest.raises(KeyError, match="x_"):
            GeoJSON.read(path, select=["x_*"])

    def test_read_dtypes(self):
        path = test.get_data_path(self.path)
        dtypes = {"neighbourhood": object, "neighbourhood_group": object}
        data = GeoJSON.read(path, dtypes=dtypes)
        assert data.neighbourhood.is_object()
        assert data.neighbourhood_group.is_object()

    def test_to_data_frame(self):
        orig = test.geojson(self.path)
        data = orig.to_data_frame()
        assert data.ncol == orig.ncol
        assert data.nrow == orig.nrow
        assert not isinstance(data, GeoJSON)

    def test_to_data_frame_drop_geometry(self):
        orig = test.geojson(self.path)
        data = orig.to_data_frame(drop_geometry=True)
        assert data.ncol == orig.ncol - 1
        assert data.nrow == orig.nrow
        assert not isinstance(data, GeoJSON)
        assert "geometry" not in data.colnames

    def test_print_(self, capsys):
        data = test.geojson(self.path)
        data.print_(truncate_width=10)
        assert capsys.readouterr().out

    def test_to_string(self):
        data = test.geojson(self.path)
        assert data.head(0).to_string()
        assert data.head(5).to_string()

    def test_to_string_no_geometry(self):
        data = test.geojson(self.path)
        del data.geometry
        assert data.head(0).to_string()
        assert data.head(5).to_string()

    def test_write(self, tmp_path):
        orig = test.geojson(self.path)
        path = str(tmp_path / "test.geojson")
        orig.write(path)
        data = GeoJSON.read(path)
        assert data == orig
        assert data.metadata == orig.metadata

    def test_write_feature_id(self, tmp_path):
        feature = {"type": "Feature", "id": "a", "properties": {"x": 1}, "geometry": {"type": "Point", "coordinates": [0, 0]}}
        path = tmp_path / "test.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
        data = GeoJSON.read(path)
        assert data.colnames == ["feature_id", "x", "geometry"]
        data.write(path)
        assert json.loads(path.read_text())["features"] == [feature]

    def test_write_property_id(self, tmp_path):
        feature = {"type": "Feature", "properties": {"id": "a"}, "geometry": {"type": "Point", "coordinates": [0, 0]}}
        path = tmp_path / "test.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
        data = GeoJSON.read(path)
        assert data.colnames == ["id", "geometry"]
        data.write(path)
        assert json.loads(path.read_text())["features"] == [feature]

    def test_write_path(self, tmp_path):
        orig = test.geojson(self.path)
        path = tmp_path / "test.geojson"
        orig.write(path)
