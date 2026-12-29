import dataclasses
from datetime import date

import pytest

from tiktoksearch.constants import SETTINGS_PATH
from tiktoksearch.settings import SearchSettings, load_settings
from tiktoksearch.utils import get_column_schema
from tiktoksearch.web import session_settings
from tiktoksearch.web.filters import conditions_to_inputs, get_input_kind, inputs_to_conditions


@pytest.mark.parametrize("column, kind", [
    ("caption", "query"), ("mentions", "query"), ("views", "number"), ("engagement_rate", "number"),
    ("posted_at", "date"), ("video_id", "id"), ("is_ad", "flag")])
def test_input_kind(column, kind):
    assert get_input_kind(column) == kind


# these fit the normal inputs, so they must survive being shown on the page and saved again
@pytest.mark.parametrize("column, conditions, inputs", [
    ("caption", ["cat OR dog"], {"query": "cat OR dog"}),
    ("views", [">=1000", "<=5000"], {"low": 1000, "high": 5000}),
    ("views", ["<=5000"], {"low": None, "high": 5000}),
    ("engagement_rate", [">=0.05"], {"low": 0.05, "high": None}),
    ("posted_at", [">=2020-01-15", "<2020-02-01"], {"low": date(2020, 1, 15), "high": date(2020, 1, 31)}),
    ("video_id", ["=6800111723257941253"], {"id": "6800111723257941253"}),
    ("is_ad", ["=1"], {"flag": "Yes"}),
    ("is_ad", ["=0"], {"flag": "No"}),
])
def test_conditions_and_inputs_convert_both_ways(column, conditions, inputs):
    assert conditions_to_inputs(column, conditions) == inputs
    assert inputs_to_conditions(column, inputs) == conditions


# these don't fit, so they are shown as text and must not change
@pytest.mark.parametrize("column, conditions", [
    ("views", ["!=5"]),
    ("views", [">5", ">=9"]),
    ("views", [">=5", ">=9"]),
    ("duration_ms", [">=99999999999"]),       # larger than the column allows
    ("posted_at", [">=2020-01-15 12:00"]),
    ("video_id", [">=1", "<=5"]),
    ("is_ad", ["2"]),
])
def test_other_conditions_are_shown_as_text(column, conditions):
    inputs = conditions_to_inputs(column, conditions)
    assert list(inputs) == ["raw"]
    assert inputs_to_conditions(column, inputs) == conditions


@pytest.mark.parametrize("column, inputs", [
    ("caption", {"query": "  "}), ("views", {"low": None, "high": None}),
    ("video_id", {"id": ""}), ("is_ad", {"flag": None}), ("views", {"raw": " , "})])
def test_empty_inputs_are_no_filter(column, inputs):
    assert inputs_to_conditions(column, inputs) == []


@pytest.mark.parametrize("column, inputs, message", [
    ("caption", {"query": "cat AND"}, "ended unexpectedly"),
    ("caption", {"query": "(cat"}, "Missing closing"),
    ("mentions", {"query": "123 OR bob"}, "'bob' is not a number"),
    ("views", {"low": 5, "high": 1}, "larger than"),
    ("video_id", {"id": "12a"}, "only contain digits"),
    ("views", {"raw": ">=many"}, "'many' is not a number"),
])
def test_bad_inputs_are_explained(column, inputs, message):
    with pytest.raises(ValueError, match=message):
        inputs_to_conditions(column, inputs)


def test_settings_survive_the_page():
    settings = load_settings(SETTINGS_PATH)
    values = session_settings.settings_to_values(settings)
    page_settings = session_settings.values_to_settings(values, settings.default_columns)
    assert page_settings == dataclasses.replace(settings, filters={})
    assert session_settings.changed_settings(page_settings, settings) == {}


def test_only_changed_settings_are_saved():
    old = load_settings(SETTINGS_PATH)
    new = dataclasses.replace(old, search=dataclasses.replace(old.search, months=9))
    assert session_settings.changed_settings(new, old) == {"search": {"months": 9}}


def test_removed_filters_are_emptied_in_the_file():
    values = session_settings.filters_to_file_values({"caption": ["cat"]})
    assert list(values) == list(get_column_schema())
    assert (values["caption"], values["hashtags"], values["views"]) == ("cat", "", [])
