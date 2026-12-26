"""Calculate must use the loaded tables, whatever was calculated before."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from component.model.state_manager import AppState
from component.widget import analysis_tab

_MAPPING = {"map": "mapc", "ref": "refc", "x": "lon", "y": "lat"}


def _write_raster(path, data):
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
    return str(path)


@pytest.fixture
def rasters(tmp_path):
    """Class 1 in the west and 2 in the east: whole grid, and its north half."""
    data = np.array([[1, 1, 2, 2]] * 4, dtype=np.uint8)
    return {
        "full": _write_raster(tmp_path / "full.tif", data),
        "north": _write_raster(tmp_path / "north.tif", data[:2]),
        "invalid": _write_raster(
            tmp_path / "invalid.tif", np.full((4, 4), 1.5, dtype=np.float32)
        ),
    }


@pytest.fixture
def state():
    """One point per pixel of the 4x4 grid; ``mapc`` disagrees with the rasters."""
    points = [(x + 0.5, y + 0.5) for x in range(4) for y in range(4)]
    ref = pd.DataFrame(points, columns=["lon", "lat"])
    ref["refc"] = np.where(ref["lon"] < 2, 1, 2)
    ref["mapc"] = 3 - ref["refc"]
    st = AppState()
    st.analysis_reference_df.value = ref
    st.analysis_reference_name.value = "ref.csv"
    st.analysis_column_mapping.value = dict(_MAPPING)
    st.area_data.value = pd.DataFrame(
        {
            "map_code": [1, 2],
            "map_area": [600.0, 400.0],
            "map_edited_class": ["Forest", "Other"],
        }
    )
    return st


def _calculate_on_raster(st, path):
    st.analysis_area_source.value = "map"
    st.analysis_classification_path.value = path
    analysis_tab.run_calculation(st)


def _load_area_csv(st, areas):
    st.analysis_area_source.value = "upload"
    st.analysis_area_name.value = "area.csv"
    st.analysis_area_df.value = pd.DataFrame({"code": [1, 2], "area": areas})
    st.analysis_column_mapping.value = {
        **st.analysis_column_mapping.value,
        "area_class": "code",
        "area_value": "area",
    }


def _sample_count(st):
    return sum(
        c["number_samples"] for c in st.analysis_results.value["class_estimates"]
    )


def test_next_raster_samples_every_loaded_point(state, rasters):
    _calculate_on_raster(state, rasters["north"])
    assert _sample_count(state) == 8

    _calculate_on_raster(state, rasters["full"])

    assert _sample_count(state) == 16


def test_map_source_leaves_the_loaded_reference_and_mapping(state, rasters):
    loaded = state.analysis_reference_df.value.copy()

    _calculate_on_raster(state, rasters["north"])

    pd.testing.assert_frame_equal(state.analysis_reference_df.value, loaded)
    assert state.analysis_column_mapping.value == _MAPPING


def test_design_source_uses_the_csv_classes_after_a_map_run(state, rasters):
    analysis_tab.run_calculation(state)
    before = state.analysis_results.value
    assert before["overall_accuracy"] == 0.0

    _calculate_on_raster(state, rasters["full"])
    assert state.analysis_results.value["overall_accuracy"] == 1.0
    state.analysis_area_source.value = "design"
    analysis_tab.run_calculation(state)

    assert state.analysis_results.value == before


def test_area_csv_survives_a_map_run(state, rasters):
    _load_area_csv(state, [600.0, 400.0])

    _calculate_on_raster(state, rasters["full"])
    state.analysis_area_source.value = "upload"
    analysis_tab.run_calculation(state)

    assert state.analysis_results.value["total_area"] == 1000.0


def test_failed_raster_does_not_reuse_the_previous_one(state, rasters):
    _calculate_on_raster(state, rasters["full"])

    _calculate_on_raster(state, rasters["invalid"])

    assert state.analysis_results.value is None
    assert state.error_messages.value


def test_new_reference_drops_the_rows_sampled_for_the_old_one(state, rasters):
    _calculate_on_raster(state, rasters["full"])

    analysis_tab.load_example_analysis_data(state)
    state.analysis_area_source.value = "map"

    assert len(state.analysis_reference_used) == len(state.analysis_reference_df.value)
    assert "location_x" in state.analysis_reference_used.columns


def test_exported_reference_has_the_sampled_map_code(state, rasters):
    _calculate_on_raster(state, rasters["north"])
    exported = state.export_reference_csv().splitlines()
    assert "map_code" in exported[0]
    assert len(exported) == 1 + 8

    state.analysis_area_source.value = "design"

    assert "map_code" not in state.export_reference_csv().splitlines()[0]


def test_corrected_area_csv_makes_the_results_stale(state):
    _load_area_csv(state, [6.0, 4.0])
    analysis_tab.run_calculation(state)
    assert analysis_tab._results_are_fresh(state)

    _load_area_csv(state, [600.0, 400.0])  # same file name and shape

    assert not analysis_tab._results_are_fresh(state)


def test_other_design_map_makes_the_results_stale(state):
    analysis_tab.run_calculation(state)
    assert analysis_tab._results_are_fresh(state)

    area = state.area_data.value.copy()
    area["map_area"] = [500.0, 500.0]  # another raster with the same two classes
    state.area_data.value = area

    assert not analysis_tab._results_are_fresh(state)


def test_renaming_a_class_keeps_the_results(state):
    analysis_tab.run_calculation(state)

    state.update_class_name(1, "Primary forest")

    assert analysis_tab._results_are_fresh(state)
