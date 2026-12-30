"""Tests for the analysis service (state -> inputs -> results)."""

import types

import numpy as np
import pandas as pd

from component.analysis.service import AnalysisService


class _R:
    def __init__(self, value):
        self.value = value


def _fake_state():
    rows = [(1, 1)] * 45 + [(1, 2)] * 5 + [(2, 1)] * 10 + [(2, 2)] * 40
    ref = pd.DataFrame(rows, columns=["mapc", "refc"])
    st = types.SimpleNamespace(
        analysis_reference_df=_R(ref),
        analysis_column_mapping=_R({"map": "mapc", "ref": "refc"}),
        analysis_confidence_level=_R(95.0),
        analysis_filter=_R(None),
        analysis_area_unit=_R("ha"),
        analysis_area_source=_R("design"),
        analysis_area_df=_R(pd.DataFrame()),
        area_data=_R(pd.DataFrame({"map_code": [1, 2], "map_area": [60.0, 40.0]})),
    )
    st.get_class_lookup = lambda: {1: "Forest", 2: "NonForest"}
    return st


def test_is_ready_and_analyze_from_state():
    st = _fake_state()
    assert AnalysisService.is_ready(st) is True
    res = AnalysisService.analyze_from_state(st)
    assert res.success is True
    by_code = {c.map_code: c for c in res.class_estimates}
    assert np.isclose(by_code[1].area_estimate, 62.0)
    assert by_code[1].class_name == "Forest"


def test_not_ready_when_no_reference():
    st = _fake_state()
    st.analysis_reference_df = _R(pd.DataFrame())
    assert AnalysisService.is_ready(st) is False
    assert AnalysisService.get_validation_errors(st)


def test_create_inputs_map_source_uses_the_derived_tables():
    from component.model.state_manager import AppState

    st = AppState()
    loaded = pd.DataFrame({"mapc": [2, 2], "ref_code": [1, 1]})
    st.analysis_reference_df.value = loaded
    st.analysis_column_mapping.value = {"map": "mapc", "ref": "ref_code"}
    st.analysis_map_tables.value = {
        "reference": loaded.assign(map_code=[1, 2]),
        "area": pd.DataFrame({"map_code": [1, 2], "map_area": [100.0, 50.0]}),
    }
    st.analysis_area_source.value = "map"
    inputs = AnalysisService.create_inputs_from_state(st)
    assert list(inputs.area_data["map_area"]) == [100.0, 50.0]
    assert list(inputs.reference_df["map_code"]) == [1, 2]


def test_mapped_column_is_used_when_the_file_also_has_map_code():
    st = _fake_state()
    expected = AnalysisService.analyze_from_state(st)
    st.analysis_reference_df = _R(st.analysis_reference_df.value.assign(map_code=9))

    res = AnalysisService.analyze_from_state(st)

    assert res.success is True, res.error_message
    pd.testing.assert_frame_equal(res.confusion_matrix, expected.confusion_matrix)


def test_filter_reads_the_column_as_loaded():
    """The filter offers the file's own values, whatever role a column has."""
    st = _fake_state()
    ref = st.analysis_reference_df.value
    st.analysis_reference_df = _R(ref.assign(map_code=[7, 8] * 50))

    # shadowed by the mapped class column
    st.analysis_filter = _R({"column": "map_code", "include_values": ["7"]})
    res = AnalysisService.analyze_from_state(st)
    assert res.success is True, res.error_message
    assert res.confusion_matrix.to_numpy().sum() == 50

    # mapped to a role itself
    st.analysis_filter = _R({"column": "refc", "include_values": ["1"]})
    res = AnalysisService.analyze_from_state(st)
    assert res.success is True, res.error_message
    assert res.ref_legend == [1]
