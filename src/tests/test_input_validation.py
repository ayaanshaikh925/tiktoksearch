import argparse
import sys

import pytest

from tiktoksearch import input_validation
from tiktoksearch.constants import SETTINGS_PATH
from tiktoksearch.settings import (
    CacheSettings, SearchSettings, SemanticSettings, load_settings)

from conftest import COLUMNS

SEMANTIC = ["--semantic_query", "--query", "pets", "--select", *COLUMNS]


def run(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["main.py", *flags])
    return input_validation.parse_args()


@pytest.fixture
def semantic_installed(monkeypatch):
    monkeypatch.setattr(input_validation.importlib.util, "find_spec", lambda name: object())


def test_defaults_come_from_settings(monkeypatch):
    args, keywords = run(monkeypatch)
    assert (args.start, args.months, args.limit) == ("2020-01", 2, 100)
    assert args.select == ["video_id"]
    assert keywords == {}


def test_command_line_overrides_settings(monkeypatch):
    args, _ = run(monkeypatch, "--months", "7", "--limit", "3", "--output_type", "csv")
    assert (args.months, args.limit, args.output_type) == (7, 3, "csv")


def test_select_accepts_any_cached_column(monkeypatch):
    # "caption" is cached but is not one of the default --select columns
    args, _ = run(monkeypatch, "--select", "caption")
    assert args.select == ["caption"]


def test_select_left_out_of_settings_means_all_cached(monkeypatch, use_settings):
    use_settings(search=SearchSettings(), cache=CacheSettings(cached_columns=COLUMNS))
    args, _ = run(monkeypatch)
    assert args.select == COLUMNS


def test_filters_are_collected(monkeypatch):
    _, keywords = run(monkeypatch, "--caption", "cat", "--views", ">1", "--views", "<9")
    assert keywords == {"caption": ["cat"], "views": [">1", "<9"]}


def test_repeated_text_flag_is_rejected(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--caption", "a", "--caption", "b")


def test_filters_from_settings_are_applied(monkeypatch, use_settings):
    use_settings(filters={"caption": ["cat"]})
    _, keywords = run(monkeypatch)
    assert keywords == {"caption": ["cat"]}


def test_output_name_comes_from_settings(monkeypatch, use_settings):
    use_settings(search=SearchSettings(output="mine"))
    assert run(monkeypatch)[0].output == "mine"
    assert run(monkeypatch, "--output", "other")[0].output == "other"


def test_command_line_filter_replaces_the_settings_filter(monkeypatch, use_settings):
    use_settings(filters={"caption": ["cat"], "views": [">1"]})
    _, keywords = run(monkeypatch, "--caption", "dog")
    assert keywords == {"caption": ["dog"], "views": [">1"]}


@pytest.mark.parametrize("flags, expected", [([], True), (["--no-open"], False)])
def test_open_setting_applies_to_semantic_search(
        monkeypatch, use_settings, semantic_installed, flags, expected):
    use_settings(semantic=SemanticSettings(open=True))
    assert run(monkeypatch, *SEMANTIC, *flags)[0].open is expected


@pytest.mark.parametrize("flags", [
    ["--select", "nope"],     # not a real column
    ["--select", "views"],    # real, but not cached
    ["--months", "0"],
    ["--start", "2020-13"],
    ["--limit", "abc"],
    ["--output_type", "json"],
    ["--query", "pets"],      # needs --semantic_query
    ["--open"],               # needs --semantic_query
    ["--mon", "1"],           # abbreviations are off
])
def test_bad_arguments_exit(monkeypatch, flags):
    with pytest.raises(SystemExit):
        run(monkeypatch, *flags)


def test_semantic_search_arguments(monkeypatch, semantic_installed):
    args, _ = run(monkeypatch, *SEMANTIC, "--top", "3", "--open")
    assert (args.semantic_query, args.query, args.top, args.open) == (True, "pets", 3, True)


@pytest.mark.parametrize("flags", [
    ["--semantic_query", "--select", *COLUMNS],                  # no query
    ["--semantic_query", "--query", "  ", "--select", *COLUMNS],  # blank query
    ["--semantic_query", "--query", "pets"],                     # columns missing
])
def test_incomplete_semantic_arguments_exit(monkeypatch, semantic_installed, flags):
    with pytest.raises(SystemExit):
        run(monkeypatch, *flags)


def test_semantic_search_not_installed_exits(monkeypatch, capsys):
    monkeypatch.setattr(input_validation.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit):
        run(monkeypatch, *SEMANTIC)
    assert "not installed" in capsys.readouterr().err


def test_semantic_query_can_be_turned_off(monkeypatch, use_settings):
    use_settings(semantic=SemanticSettings(semantic_query=True, query="pets", open=False))
    args, _ = run(monkeypatch, "--no-semantic_query")
    assert (args.semantic_query, args.query) == (False, None)


def test_open_in_settings_does_not_break_a_plain_search(monkeypatch, use_settings):
    use_settings(semantic=SemanticSettings(open=True))
    args, _ = run(monkeypatch)
    assert args.semantic_query is False


def test_shipped_settings_allow_a_search_with_no_flags(monkeypatch, use_settings):
    shipped = load_settings(SETTINGS_PATH)
    use_settings(search=shipped.search, cache=shipped.cache, semantic=shipped.semantic)
    run(monkeypatch)


def test_month_and_int_types():
    assert input_validation.month_type("2020-12") == "2020-12"
    assert input_validation.positive_int("3") == 3
    with pytest.raises(argparse.ArgumentTypeError):
        input_validation.month_type("2020-1")
    with pytest.raises(argparse.ArgumentTypeError):
        input_validation.positive_int("-1")
