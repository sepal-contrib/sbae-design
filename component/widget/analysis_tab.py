"""Accuracy-assessment analysis UI: upload -> mapping -> compute -> results."""

import logging
import re
from pathlib import Path

import pandas as pd
import solara
from pysepal.solara.components.inputs import FileInputComponent

from component.analysis.service import AnalysisService
from component.message import msg
from component.model import app_state
from component.scripts.geospatial import get_file_info
from component.scripts.raster_source import NotThematicError
from component.tile.upload import area_error_message, reject_reason
from component.widget.analysis_results import AnalysisResultsView  # Task 9/10
from component.widget.custom_widgets import Section, use_batch
from component.widget.sample_configuration import MethodologyHelpButton

logger = logging.getLogger("sbae.analysis.ui")

# The internal area/strata keys stay "design" / "map" / "upload"; only the
# dropdown display is translated.
_AREA_SOURCE_ORDER = ["design", "map", "upload"]


def area_source_labels() -> dict:
    """Display label per area/strata source key, in presentation order."""
    return {key: msg(f"analysis.area_source.{key}") for key in _AREA_SOURCE_ORDER}


# Bundled example dataset (collected reference + strata for the aa_test_congo map).
_EXAMPLE_DIR = (
    Path(__file__).parent.parent.parent / "tests" / "data" / "analysis_example"
)
_EXAMPLE_REFERENCE_CSV = _EXAMPLE_DIR / "reference_example.csv"
_EXAMPLE_AREA_CSV = _EXAMPLE_DIR / "area_example.csv"
_EXAMPLE_COLUMN_MAPPING = {
    "map": "map_code",
    "ref": "ref_code",
    "x": "location_x",
    "y": "location_y",
    "area_class": "map_code",
    "area_value": "map_area",
}


def load_example_analysis_data(state) -> None:
    """Load the bundled example reference + strata into the analysis state.

    Self-contained: uses the "upload" area source so it never overwrites the
    design tab's ``area_data``. Loads inputs only -- the dashboard stays blank
    until the user presses Calculate (results are only computed on that action).
    """
    if not _EXAMPLE_REFERENCE_CSV.exists() or not _EXAMPLE_AREA_CSV.exists():
        state.add_error(msg("analysis.error.example_not_found", path=_EXAMPLE_DIR))
        return
    try:
        ref_df = pd.read_csv(_EXAMPLE_REFERENCE_CSV)
        area_df = pd.read_csv(_EXAMPLE_AREA_CSV)
    except Exception as e:  # pragma: no cover - defensive
        state.add_error(msg("analysis.error.example_failed", error=e))
        return
    state.analysis_map_tables.value = None
    state.analysis_reference_df.value = ref_df
    state.analysis_reference_name.value = _EXAMPLE_REFERENCE_CSV.name
    state.analysis_area_df.value = area_df
    state.analysis_area_name.value = _EXAMPLE_AREA_CSV.name
    state.analysis_area_source.value = "upload"
    state.analysis_column_mapping.value = dict(_EXAMPLE_COLUMN_MAPPING)
    state.analysis_confidence_level.value = 95.0
    state.analysis_status.value = ""
    state.set_analysis_results(None)  # explicit Calculate reveals the result


# Tried in order, so the most specific come first. Points are read as lon/lat,
# so those names also come before x/y, which may be projected.
_ROLE_HINTS = {
    "map": (
        "map_code",
        "map_class",
        "mapclass",
        "class_map",
        "predicted",
        "map",
        "pred",
    ),
    "ref": ("ref_code", "reference", "ref", "validated", "truth", "actual"),
    "x": ("longitude", "lon", "long", "xcoord", "x"),
    "y": ("latitude", "lat", "ycoord", "y"),
    "sample_area": ("area", "plot_size", "weight"),
}
# Too short to search inside a word: "index", "country", "analysis_duration".
_WHOLE_WORD_HINTS = {"lon", "long", "lat", "x", "y"}
_HEADER_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def _matches_hint(column: str, hint: str) -> bool:
    if hint in _WHOLE_WORD_HINTS:
        return hint in (word.lower() for word in _HEADER_WORD.findall(column))
    return hint in column.lower()


def guess_column_mapping(columns: list) -> dict:
    """Best-effort default mapping from CSV header names."""
    mapping = {}
    for role, hints in _ROLE_HINTS.items():
        for hint in hints:
            match = next((c for c in columns if _matches_hint(c, hint)), None)
            if match:
                mapping[role] = match
                break
    return mapping


def reference_class_columns(state) -> dict:
    """The columns holding each point's map_code and ref_code, for the map layer.

    The "map" source samples its own ``map_code``; the others read the mapped one.
    """
    mapping = state.analysis_column_mapping.value or {}
    sampled = state.analysis_area_source.value == "map"
    return {
        "map_code": "map_code" if sampled else mapping.get("map") or "map_code",
        "ref_code": mapping.get("ref") or "ref_code",
    }


def derive_map_source(state, sbae_map=None):
    """Sample the classification raster for the "map" area source.

    Fills ``map_code`` on a copy of the reference table by sampling the raster
    at each point, computes the per-class area table, derives class colors when
    the design step didn't (standalone mode), and renders the raster on
    ``sbae_map``. The two tables go to ``analysis_map_tables``; the loaded ones
    are left alone, so each Calculate starts from every loaded point. Errors are
    surfaced via ``state.add_error`` and never raised. Returns the dropped-point
    count, or ``None`` when there is nothing to derive.

    Called from the Calculate action (``run_calculation``), off the UI thread,
    so it may block on raster I/O and call the map methods directly.
    """
    raster = state.analysis_classification_path.value
    ref = state.analysis_reference_df.value
    if not raster or ref is None or ref.empty:
        return None
    from component.scripts.accuracy import derive_from_classification

    try:
        ref_out, area_df, dropped = derive_from_classification(
            ref, state.analysis_column_mapping.value or {}, raster
        )
    except NotThematicError as e:
        state.add_error(area_error_message(e))
        return None
    except Exception as e:  # surface, don't crash the Calculate task
        state.add_error(msg("analysis.error.classification_failed", error=e))
        return None

    state.analysis_map_tables.value = {"reference": ref_out, "area": area_df}

    # Standalone mode never runs the design-step upload that populates
    # class_colors, so it's empty here -- without this, add_raster falls
    # back to a continuous colormap and the map renders near-black. Derive it
    # from the raster; guarded so a real design-step palette is kept.
    if not state.class_colors.value:
        from component.scripts.geospatial import get_color_palette

        state.class_colors.value = get_color_palette(
            raster, sorted(int(c) for c in area_df["map_code"].tolist())
        )

    if sbae_map is not None:
        try:
            sbae_map.add_raster(
                raster,
                layer_name=msg("analysis.classification_map.layer_name"),
                key="clas_an",
                class_colors=state.class_colors.value or {},
            )
            # Reference points are drawn by the panel's render thread (from
            # analysis_reference_used, for every source) on their own layer.
        except Exception as e:  # results are valid; only the map layer failed
            state.add_error(msg("analysis.error.raster_render_failed", error=e))
    return dropped


def run_calculation(state, sbae_map=None):
    """Run the explicit Calculate action for the analysis tab.

    Derives the map source (if selected), runs the accuracy assessment, and
    stores the results with their inputs signature.
    Never raises; user-correctable problems are surfaced via
    ``state.add_error`` and leave the dashboard blank. Runs off the UI thread
    (the map source samples a raster), so callers wrap it in ``to_thread``.
    """
    if (
        state.analysis_area_source.value == "map"
        and derive_map_source(state, sbae_map) is None
    ):
        state.analysis_map_tables.value = None  # not the previous raster's tables

    if not AnalysisService.is_ready(state):
        state.set_analysis_results(None)
        errors = AnalysisService.get_validation_errors(state)
        state.add_error(
            "; ".join(errors) if errors else msg("analysis.error.missing_inputs")
        )
        return

    results = AnalysisService.analyze_from_state(state)
    if results.success:
        state.set_analysis_results(
            results.to_dict(), signature=AnalysisService.inputs_signature(state)
        )
        if set(results.map_legend) != set(results.ref_legend):
            note = msg("analysis.note.legend_mismatch")
            if note not in state.error_messages.value:
                state.add_error(note)
    else:
        state.set_analysis_results(None)
        state.add_error(results.error_message or msg("analysis.error.failed"))


def _results_are_fresh(state) -> bool:
    """True when the stored results still match the current inputs.

    Calculate stamps the results with a signature of the inputs that produced
    them; any later edit changes the live signature, so the dashboard is hidden
    until the user recalculates.
    """
    return (
        state.analysis_results.value is not None
        and state.analysis_results_signature.value
        == AnalysisService.inputs_signature(state)
    )


@solara.component
def ExampleDataButton():
    """One-click loader for the bundled example analysis dataset."""
    batch = use_batch()

    solara.Button(
        msg("analysis.reference.example_button"),
        on_click=batch(lambda: load_example_analysis_data(app_state)),
        color="default",
        text=True,
        small=True,
    )


@solara.component
def CurrentTableDisplay(title: str, df, name: str = "", on_clear=None):
    """Compact card showing a loaded analysis table.

    Mirrors ``CurrentFileDisplay`` from the design tab: once a CSV is loaded we
    show its name and shape with a clear button instead of the file picker.
    """
    if df is None or df.empty:
        return

    n_rows, n_cols = df.shape
    shape = ", ".join(
        [
            msg("common.rows", count=n_rows, rows=f"{n_rows:,}"),
            msg("common.columns", count=n_cols),
        ]
    )

    with solara.Card(classes=["mb-2"]):
        with solara.Row(justify="space-between", style={"align-items": "center"}):
            with solara.Column(gap="0px"):
                with solara.Row(gap="6px", style="align-items: baseline;"):
                    solara.Text(f"{title}:", style="font-weight: 600; font-size: 14px;")
                    solara.Text(name or "loaded", style="font-size: 14px;")
                solara.Text(
                    shape,
                    style="font-size: 12px;",
                )
            if on_clear is not None:
                solara.Button(
                    label="",
                    icon_name="mdi-close",
                    on_click=on_clear,
                    color="error",
                    text=True,
                    icon=True,
                    small=True,
                )


@solara.component
def AnalysisPanel(sbae_map=None, theme_state=None):
    """Full analysis panel filling the Analysis tab."""
    batch = use_batch()
    reading = solara.use_reactive(False)
    ref_path = solara.use_reactive(None)
    show_ref_modal = solara.use_reactive(False)

    def read_reference_worker():
        path = ref_path.value
        if not path:
            return None
        return pd.read_csv(path)

    read_result = solara.use_thread(
        read_reference_worker, dependencies=[ref_path.value], intrusive_cancel=False
    )

    def handle_read_result():
        if read_result.state == solara.ResultState.RUNNING:
            reading.value = True
            app_state.analysis_status.value = msg("analysis.reference.reading")
        elif read_result.state == solara.ResultState.ERROR:
            reading.value = False
            app_state.analysis_status.value = ""
            app_state.add_error(
                msg("analysis.error.reference_read_failed", error=read_result.error)
            )
        elif read_result.state == solara.ResultState.FINISHED and (
            read_result.value is not None
        ):
            df = read_result.value
            app_state.analysis_map_tables.value = None
            app_state.analysis_reference_df.value = df
            if ref_path.value:
                app_state.analysis_reference_name.value = Path(ref_path.value).name
            app_state.analysis_column_mapping.value = guess_column_mapping(
                list(df.columns)
            )
            app_state.analysis_status.value = ""
            reading.value = False

    solara.use_effect(handle_read_result, [read_result.state])

    @batch
    def clear_reference():
        """Clear the loaded reference table (mirrors the design 'clear file')."""
        ref_path.set(None)
        app_state.analysis_map_tables.value = None
        app_state.analysis_reference_df.value = pd.DataFrame()
        app_state.analysis_reference_name.value = ""
        app_state.analysis_column_mapping.value = {}
        app_state.set_analysis_results(None)

    # ---- explicit Calculate action ----
    # No auto-recalc: results are computed only when the user presses Calculate,
    # and the dashboard is hidden again as soon as any input changes (see
    # _results_are_fresh). A trigger counter re-runs the worker on each click;
    # use_thread (not use_task) keeps it off the UI thread without needing a
    # running asyncio loop -- matching the panel's other workers.
    calc_trigger = solara.use_reactive(0)

    def _calc_worker():
        if calc_trigger.value == 0:
            return None  # don't compute on mount
        run_calculation(app_state, sbae_map)
        return calc_trigger.value

    calc_result = solara.use_thread(
        _calc_worker, dependencies=[calc_trigger.value], intrusive_cancel=False
    )

    # Render the analysis reference points on their own map layer (distinct color
    # + name from the design sample), for every source, whenever the reference
    # table and its x/y mapping are ready. Runs as a use_task: the build offloads
    # tippecanoe off-thread (open_async) and the attach happens on the loop.
    async def render_reference_points_worker():
        if sbae_map is None:
            return None
        df = app_state.analysis_reference_used
        mapping = app_state.analysis_column_mapping.value or {}
        x, y = mapping.get("x"), mapping.get("y")
        if (
            df is None
            or df.empty
            or not x
            or not y
            or x not in df.columns
            or y not in df.columns
        ):
            # Data cleared / not renderable: drop any stale reference layer so
            # the map stays in sync with the reference table.
            sbae_map.clear_reference_points()
            return None
        data = {"longitude": df[x], "latitude": df[y]}
        # map_code / ref_code decide correctness (green vs red). Include each only
        # when actually known: the map class is absent until the classification
        # raster is sampled (Calculate), so omitting it leaves the points neutral
        # rather than falsely "incorrect" against a placeholder.
        for name, column in reference_class_columns(app_state).items():
            if column in df.columns:
                data[name] = df[column]
        points = pd.DataFrame(data)
        await sbae_map.add_reference_points(points)
        return len(points)

    _mapping_now = app_state.analysis_column_mapping.value or {}
    # prefer_threaded defaults to True (non-GEE worker); see point_generation.
    solara.lab.use_task(
        render_reference_points_worker,
        dependencies=[
            app_state.analysis_reference_used,
            _mapping_now.get("x"),
            _mapping_now.get("y"),
            *reference_class_columns(app_state).values(),
        ],
    )

    ref_df = app_state.analysis_reference_df.value
    ref_loaded = ref_df is not None and not ref_df.empty

    def can_calculate() -> bool:
        """Enough inputs present to attempt a calculation (per-source file)."""
        if not ref_loaded:
            return False
        source = app_state.analysis_area_source.value
        if source == "design":
            area = app_state.area_data.value
            return area is not None and not area.empty
        if source == "upload":
            area = app_state.analysis_area_df.value
            return area is not None and not area.empty
        if source == "map":
            return bool(app_state.analysis_classification_path.value)
        return False

    def close_ref_modal_when_loaded():
        # Once a reference table is loaded (upload or example), close the modal
        # so the "current table" card + downstream controls take over.
        if ref_loaded:
            show_ref_modal.value = False

    solara.use_effect(close_ref_modal_when_loaded, [ref_loaded])

    with solara.Column(style="gap: 12px;"):
        with solara.Row(style="align-items: center; gap: 4px;"):
            with solara.Column(style="flex: 1;"):
                solara.Markdown(msg("analysis.intro"))
            MethodologyHelpButton(
                title=msg("analysis.help.title"),
                content=msg("analysis.help.body"),
            )

        # Reference upload sits directly under the intro (no subtitle).
        if ref_loaded:
            CurrentTableDisplay(
                msg("analysis.reference.table_title"),
                ref_df,
                name=app_state.analysis_reference_name.value,
                on_clear=clear_reference,
            )
        else:
            solara.Button(
                msg("analysis.reference.upload_button"),
                on_click=lambda: show_ref_modal.set(True),
                color="primary",
                block=True,
                small=True,
            )

        if ref_loaded:
            _ColumnMappingCard(
                list(ref_df.columns), app_state.analysis_area_source.value
            )
            _AnalysisControls(sbae_map)
            _FilterCard(list(ref_df.columns))

            calc_running = calc_result.state in (
                solara.ResultState.STARTING,
                solara.ResultState.RUNNING,
            )
            solara.Button(
                msg("analysis.calculate"),
                on_click=lambda: calc_trigger.set(calc_trigger.value + 1),
                color="primary",
                block=True,
                small=True,
                loading=calc_running,
                disabled=calc_running or not can_calculate(),
            )

        # Results section, always present like the design's Summary: the worked
        # output once fresh, otherwise a hint on what to do next. Results are
        # stamped with an inputs signature at Calculate time; once any input
        # changes the dashboard is hidden until the user recalculates.
        if _results_are_fresh(app_state):
            AnalysisResultsView(theme_state=theme_state)
        elif not ref_loaded:
            solara.Info(msg("analysis.empty.no_reference"))
        else:
            solara.Info(msg("analysis.empty.not_calculated"))

    # Rendered outside the Column so state changes don't unmount it mid-flow.
    if show_ref_modal.value:
        with solara.v.Dialog(
            v_model=show_ref_modal.value,
            on_v_model=show_ref_modal.set,
            max_width=900,
        ):
            _ReferenceUploadDialog(ref_path, on_close=lambda: show_ref_modal.set(False))


@solara.component
def _ReferenceUploadDialog(ref_path, on_close=None):
    """Modal card for uploading the reference CSV (mirrors the design upload modal).

    Same styling as ``UploadDialogCard``: a titled card with the file picker and
    example-data shortcut inside, and a right-aligned Close button.
    """
    with solara.v.Card():
        solara.v.CardTitle(children=[msg("analysis.reference.dialog_title")])
        with solara.v.CardText(style="max-height: 70vh; overflow-y: auto;"):
            solara.Markdown(msg("analysis.reference.dialog_body"))
            FileInputComponent(extensions=[".csv"], on_value=lambda p: ref_path.set(p))
            if app_state.analysis_status.value:
                solara.Info(app_state.analysis_status.value)
            with solara.Row(justify="center", classes=["mt-2"]):
                solara.Text(msg("common.or_divider"))
                ExampleDataButton()
        with solara.v.CardActions():
            solara.v.Spacer()
            solara.Button(msg("common.close"), text=True, small=True, on_click=on_close)


@solara.component
def _ColumnMappingCard(columns: list, area_source: str = "upload"):
    """Dropdowns mapping CSV columns to analysis roles."""
    mapping = app_state.analysis_column_mapping.value
    options = [None, *list(columns)]

    def make_setter(role):
        def _set(value):
            updated = dict(app_state.analysis_column_mapping.value)
            updated[role] = value
            app_state.analysis_column_mapping.value = updated

        return _set

    map_source = area_source == "map"
    required = {
        "map": True,
        "ref": True,
        "x": map_source,
        "y": map_source,
        "sample_area": False,
    }
    labels = {}
    for role, needed in required.items():
        label = msg(f"analysis.column_mapping.role.{role}")
        labels[role] = f"{label} *" if needed else label
    if map_source:
        del labels["map"]  # map_code is derived from the raster
    with solara.Column(gap="4px"):
        Section(msg("analysis.column_mapping.title"), "mdi-swap-horizontal")
        solara.Markdown(msg("analysis.column_mapping.help"))
        for role, label in labels.items():
            solara.Select(
                label=label,
                value=mapping.get(role),
                values=options,
                on_value=make_setter(role),
            )


@solara.component
def _AnalysisControls(sbae_map=None):
    """Area source, confidence level, unit, and optional filter controls."""
    labels = area_source_labels()
    by_label = {label: key for key, label in labels.items()}
    with solara.Column(gap="8px"):
        Section(msg("analysis.options.title"), "mdi-tune")
        solara.Markdown(msg("analysis.options.help"))
        source = app_state.analysis_area_source.value
        has_design_area = (
            app_state.area_data.value is not None
            and not app_state.area_data.value.empty
        )
        solara.Select(
            label=msg("analysis.options.area_source"),
            value=labels[source],
            values=[labels[k] for k in _AREA_SOURCE_ORDER],
            on_value=lambda label: app_state.analysis_area_source.set(by_label[label]),
        )
        if source == "design":
            if has_design_area:
                DesignClassificationCard()
            else:
                solara.Warning(msg("analysis.design_map.missing"))
        elif source == "upload":
            _AreaUpload()
        elif source == "map":
            _ClassificationMapUpload(sbae_map)
        solara.Select(
            label=msg("analysis.options.confidence_level"),
            value=app_state.analysis_confidence_level.value,
            values=[90.0, 95.0, 99.0],
            on_value=lambda v: app_state.analysis_confidence_level.set(float(v)),
        )
        solara.Select(
            label=msg("analysis.options.display_unit"),
            value=app_state.analysis_area_unit.value,
            values=["ha", "m2"],
            on_value=lambda v: app_state.analysis_area_unit.set(v),
        )


@solara.component
def _FilterCard(columns: list):
    """Optional row filter: keep only reference rows whose column is in selected values."""
    current = app_state.analysis_filter.value or {}
    col = current.get("column")

    def set_column(value):
        if not value:
            app_state.analysis_filter.value = None
        else:
            app_state.analysis_filter.value = {"column": value, "include_values": []}

    def set_values(values):
        if col:
            app_state.analysis_filter.value = {"column": col, "include_values": values}

    with solara.Column(gap="4px"):
        Section(msg("analysis.filter.title"), "mdi-filter-variant")
        solara.Markdown(msg("analysis.filter.help"))
        solara.Select(
            label=msg("analysis.filter.column"),
            value=col,
            values=[None, *list(columns)],
            on_value=set_column,
        )
        if col and col in app_state.analysis_reference_df.value.columns:
            all_values = sorted(
                app_state.analysis_reference_df.value[col].dropna().unique().tolist(),
                key=str,
            )
            solara.SelectMultiple(
                label=msg("analysis.filter.keep_values"),
                values=current.get("include_values", []),
                all_values=[str(v) for v in all_values],
                on_value=set_values,
            )


@solara.component
def _AreaUpload():
    """Upload + read a separate area/strata CSV (standalone mode)."""
    batch = use_batch()
    area_path = solara.use_reactive(None)

    def read_area_worker():
        return pd.read_csv(area_path.value) if area_path.value else None

    result = solara.use_thread(
        read_area_worker, dependencies=[area_path.value], intrusive_cancel=False
    )

    def handle():
        if result.state == solara.ResultState.FINISHED and result.value is not None:
            app_state.analysis_area_df.value = result.value
            if area_path.value:
                app_state.analysis_area_name.value = Path(area_path.value).name
        elif result.state == solara.ResultState.ERROR:
            app_state.add_error(
                msg("analysis.error.area_read_failed", error=result.error)
            )

    solara.use_effect(handle, [result.state])

    @batch
    def clear_area():
        """Clear the loaded area/strata table."""
        area_path.set(None)
        app_state.analysis_area_df.value = pd.DataFrame()
        app_state.analysis_area_name.value = ""

    area_df = app_state.analysis_area_df.value
    if area_df is not None and not area_df.empty:
        CurrentTableDisplay(
            msg("analysis.area_table.title"),
            area_df,
            name=app_state.analysis_area_name.value,
            on_clear=clear_area,
        )
    else:
        FileInputComponent(extensions=[".csv"], on_value=lambda p: area_path.set(p))
    # map/value columns are chosen via the same mapping keys area_class/area_value
    cols = (
        list(app_state.analysis_area_df.value.columns)
        if not app_state.analysis_area_df.value.empty
        else []
    )
    if cols:
        mapping = app_state.analysis_column_mapping.value

        def set_area_role(role):
            def _set(v):
                updated = dict(app_state.analysis_column_mapping.value)
                updated[role] = v
                app_state.analysis_column_mapping.value = updated

            return _set

        solara.Select(
            label=msg("analysis.area_table.class_column"),
            value=mapping.get("area_class"),
            values=[None, *cols],
            on_value=set_area_role("area_class"),
        )
        solara.Select(
            label=msg("analysis.area_table.area_column"),
            value=mapping.get("area_value"),
            values=[None, *cols],
            on_value=set_area_role("area_value"),
        )


@solara.component
def DesignClassificationCard():
    """Read-only card naming the design-step classification reused as the source.

    Mirrors the design tab's ``CurrentFileDisplay`` minus the clear button --
    the design step owns that file.
    """
    file_path = app_state.file_path.value
    area = app_state.area_data.value
    info = app_state.uploaded_file_info.value or {}
    source = info.get("source_path") or file_path
    name = Path(source).name if source else msg("analysis.design_map.fallback_name")
    n_classes = 0 if area is None or area.empty else int(area["map_code"].nunique())
    with solara.Card(classes=["mb-2"]):
        with solara.Column(gap="0px"):
            with solara.Row(gap="6px", style="align-items: baseline;"):
                solara.Text(
                    msg("analysis.design_map.title"),
                    style="font-weight: 600; font-size: 14px;",
                )
                solara.Text(name, style="font-size: 14px;")
            solara.Text(
                msg("analysis.design_map.detail", count=n_classes),
                style="font-size: 12px;",
            )


@solara.component
def CurrentRasterDisplay(path: str, on_clear=None):
    """Design-style card for the uploaded classification raster (map source).

    Mirrors ``CurrentFileDisplay``: name + driver/size and a clear button,
    instead of a bare filename row.
    """
    # hooks run before the early return so their order never changes
    info = solara.use_memo(lambda: get_file_info(path) if path else {}, [path])
    if not path:
        return
    name = Path(path).name
    driver = info.get("driver") or msg("upload.preview.type")
    size_mb = info.get("size_mb", 0.0)
    with solara.Card(classes=["mb-2"]):
        with solara.Row(justify="space-between", style={"align-items": "center"}):
            with solara.Column(gap="0px"):
                with solara.Row(gap="6px", style="align-items: baseline;"):
                    solara.Text(
                        msg("analysis.classification_map.title"),
                        style="font-weight: 600; font-size: 14px;",
                    )
                    solara.Text(name, style="font-size: 14px;")
                solara.Text(
                    msg(
                        "analysis.classification_map.detail",
                        driver=driver,
                        size=f"{size_mb:.1f}",
                    ),
                    style="font-size: 12px;",
                )
            if on_clear is not None:
                solara.Button(
                    label="",
                    icon_name="mdi-close",
                    on_click=on_clear,
                    color="error",
                    text=True,
                    icon=True,
                    small=True,
                )


def select_classification_map(path) -> None:
    """Store a picked classification raster, or toast why it is refused.

    Selection-time validation only (metadata): the raster is sampled and its
    areas computed when the user presses Calculate.
    """
    if not path:
        app_state.analysis_classification_path.value = None
        return
    reason = reject_reason(get_file_info(path))
    if reason:
        app_state.add_error(reason)
        app_state.analysis_classification_path.value = None
        return
    app_state.analysis_classification_path.value = path


@solara.component
def _ClassificationMapUpload(sbae_map=None):
    """Pick a classification raster for the "map" area source.

    Any raster GDAL can open; ``select_classification_map`` refuses the rest at
    selection. The raster is sampled (map_code + per-class areas) and rendered
    when the user presses Calculate -- see ``derive_map_source`` /
    ``run_calculation``. Clearing the path also drops the rendered raster layer
    (``clas_an``) so it doesn't outlive the data that produced it.
    """
    path = app_state.analysis_classification_path

    def clear_classification():
        path.set(None)
        if sbae_map is not None:
            sbae_map.remove_layer("clas_an", none_ok=True)

    if path.value:
        CurrentRasterDisplay(path.value, on_clear=clear_classification)
    else:
        FileInputComponent(on_value=select_classification_map)
