"""Import/smoke + end-to-end wiring tests for the analysis UI and workflow."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Geod
from rasterio.transform import from_origin

from component.analysis.service import AnalysisService
from component.model.state_manager import AppState
from component.scripts.accuracy import derive_from_classification
from component.scripts.geospatial import compute_area_from_raster
from component.widget.analysis_tab import (
    _EXAMPLE_AREA_CSV,
    AnalysisPanel,
    guess_column_mapping,
    load_example_analysis_data,
)

_EXAMPLE_MAP = Path(__file__).parent / "data" / "aa_test_congo.tif"


def _write(path, data):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=from_origin(0, 4, 1, 1),
    ) as dst:
        dst.write(data, 1)


def test_guess_column_mapping_matches_common_headers():
    cols = ["id", "PredictedClass", "ReferenceClass", "location_x", "location_y"]
    m = guess_column_mapping(cols)
    assert m["map"] == "PredictedClass"
    assert m["ref"] == "ReferenceClass"
    assert m["x"] == "location_x"
    assert m["y"] == "location_y"


@pytest.mark.parametrize(
    ("cols", "x", "y"),
    [
        # Collect Earth Online sample export
        (
            ["plotid", "lon", "lat", "collection_time", "analysis_duration"],
            "lon",
            "lat",
        ),
        (["index", "country", "longitude", "latitude"], "longitude", "latitude"),
        (["plate", "elongation", "POINT_X", "POINT_Y"], "POINT_X", "POINT_Y"),
        (["centerLon", "centerLat"], "centerLon", "centerLat"),
        # points are read as lon/lat, so these win over projected x/y
        (["x", "y", "lon", "lat"], "lon", "lat"),
        (["index", "country", "plate"], None, None),
    ],
)
def test_guess_column_mapping_finds_the_coordinate_columns(cols, x, y):
    m = guess_column_mapping(cols)
    assert (m.get("x"), m.get("y")) == (x, y)


def test_guess_column_mapping_prefers_the_specific_class_columns():
    m = guess_column_mapping(["ref_id", "map_area", "map_code", "ref_code"])
    assert m["map"] == "map_code"
    assert m["ref"] == "ref_code"


def test_analysis_panel_is_component():
    assert callable(AnalysisPanel)


def test_design_area_feeds_analysis_end_to_end():
    st = AppState()
    # design side output (map_code / map_area in m²) + class lookup
    st.area_data.value = pd.DataFrame(
        {
            "map_code": [1, 2],
            "map_area": [600000.0, 400000.0],
            "map_edited_class": ["Forest", "NonForest"],
        }
    )
    rows = [(1, 1)] * 45 + [(1, 2)] * 5 + [(2, 1)] * 10 + [(2, 2)] * 40
    st.analysis_reference_df.value = pd.DataFrame(rows, columns=["mapc", "refc"])
    st.analysis_column_mapping.value = {"map": "mapc", "ref": "refc"}
    st.analysis_area_source.value = "design"
    st.analysis_confidence_level.value = 95.0

    assert AnalysisService.is_ready(st) is True
    res = AnalysisService.analyze_from_state(st)
    assert res.success is True
    total = sum(c.area_estimate for c in res.class_estimates)
    assert np.isclose(total, 1000000.0)  # estimates sum to A_total (native m²)
    names = {c.map_code: c.class_name for c in res.class_estimates}
    assert names[1] == "Forest"  # class lookup from area_data


def test_load_example_analysis_data_runs_analysis():
    st = AppState()
    load_example_analysis_data(st)

    # self-contained: uses the bundled reference + strata via the upload source
    assert st.analysis_area_source.value == "upload"
    assert not st.analysis_reference_df.value.empty
    assert not st.analysis_area_df.value.empty

    assert AnalysisService.is_ready(st) is True
    res = AnalysisService.analyze_from_state(st)
    assert res.success is True
    assert res.confusion_matrix is not None and not res.confusion_matrix.empty
    # 9 classes in the bundled example (2,4,11,12,13,31,32,33,34)
    assert len(res.class_estimates) == 9
    assert 0.0 <= res.overall_accuracy <= 1.0
    # area estimates sum to A_total (native units of the strata file)
    total_area = sum(c.area_estimate for c in res.class_estimates)
    assert np.isclose(total_area, res.total_area)


def test_example_area_csv_matches_example_map_area():
    """The example strata are the example map's class areas in m², not pixels."""
    example = pd.read_csv(_EXAMPLE_AREA_CSV).set_index("map_code")["map_area"]
    expected = compute_area_from_raster(str(_EXAMPLE_MAP)).set_index("map_code")
    expected = expected["map_area"]

    assert example.index.tolist() == expected.index.tolist()
    # the CSV stores whole m², so each class is within 0.5 m² of the raster
    np.testing.assert_allclose(example.to_numpy(), expected.to_numpy(), atol=0.5)
    assert abs(example.sum() - expected.sum()) <= 0.5 * len(expected)


def test_standalone_map_analysis_end_to_end(tmp_path):
    data = np.array(
        [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]], dtype=np.uint8
    )
    p = tmp_path / "clas.tif"
    _write(p, data)
    ref = pd.DataFrame(
        {
            "lon": [0.5, 1.5, 2.5, 3.5, 0.5, 3.5],
            "lat": [3.5, 3.5, 0.5, 0.5, 0.5, 3.5],
            "ref_code": [1, 1, 4, 4, 3, 2],
        }
    )
    mapping = {"x": "lon", "y": "lat", "ref": "ref_code"}
    ref_out, area_df, dropped = derive_from_classification(ref, mapping, str(p))
    assert dropped == 0

    st = AppState()
    st.analysis_reference_df.value = ref
    st.analysis_map_tables.value = {"reference": ref_out, "area": area_df}
    st.analysis_area_source.value = "map"
    st.analysis_column_mapping.value = mapping
    st.analysis_confidence_level.value = 95.0
    results = AnalysisService.analyze_from_state(st)
    assert results.success
    d = results.to_dict()
    # every reference point's map_code == ref_code by construction -> perfect accuracy
    assert d["overall_accuracy"] == 1.0
    assert len(d["class_estimates"]) == 4
    # geographic CRS -> geodesic area; the 4x4 grid is one weight tile, so the
    # per-class areas sum to the exact geodesic footprint of lon [0,4] x lat [0,4]
    footprint, _ = Geod(ellps="WGS84").polygon_area_perimeter(
        [0, 4, 4, 0], [4, 4, 0, 0]
    )
    assert np.isclose(
        sum(c["area_estimate"] for c in d["class_estimates"]), abs(footprint)
    )
    # perfect agreement => diagonal confusion matrix (no off-diagonal confusion)
    cm = d["confusion_matrix"]
    for i, row in enumerate(cm["data"]):
        for j, val in enumerate(row):
            if i != j:
                assert val == 0
