import pytest

from tiktoksearch.constants import SETTINGS_PATH
# imported by name so these tests use the real loader, not the one conftest swaps in
from tiktoksearch.settings import Settings, load_settings
from tiktoksearch.utils import get_column_schema


def load(tmp_path, text):
    path = tmp_path / "settings.toml"
    path.write_text(text)
    return load_settings(path)


def test_empty_file_gives_built_in_defaults(tmp_path):
    s = load(tmp_path, "")
    assert (s.search.start, s.search.months, s.search.limit) == ("2014-07", 3, 10000)
    assert s.save_columns == list(get_column_schema())
    assert s.output_columns == s.save_columns
    assert s.filters == {}


def test_values_are_read_from_the_file(tmp_path):
    s = load(tmp_path, """
        [search]
        months = 5
        select = ["video_id"]
        [cache]
        cached_columns = ["video_id", "caption"]
        [compression]
        compression_level = 3
        [semantic]
        model = "some/model"
    """)
    assert s.search.months == 5
    assert s.output_columns == ["video_id"]
    assert s.save_columns == ["video_id", "caption"]
    assert s.compression.compression_level == 3
    assert s.semantic.model == "some/model"


def test_select_defaults_to_cached_columns():
    s = Settings()
    assert s.output_columns == s.save_columns


@pytest.mark.parametrize("text", [
    "[search]\nmonth = 1",                      # misspelled key
    "[search]\nmonths = 0",
    "[search]\nlimit = 1.5",
    "[search]\nmonths = true",
    '[search]\nstart = "2020-13"',
    '[search]\noutput_type = "json"',
    '[search]\nselect = "video_id"',            # not a list
    '[cache]\ncached_columns = ["a b"]',        # would end up in the SQL text
    "[semantic]\ntop = 0",
    '[semantic]\nsemantic_query = "yes"',
    "[semantic]\nopen = 1",
    '[filters]\nnope = "x"',
    '[filters]\ncaption = ["a", "b"]',          # text takes one string
    '[filters]\nviews = ">1"',                  # numbers take a list
    "[filters]\nviews = [1]",
])
def test_bad_settings_exit(tmp_path, text):
    with pytest.raises(SystemExit, match="settings.toml"):
        load(tmp_path, text)


def test_filters_match_the_command_line_shape(tmp_path):
    s = load(tmp_path, """
        [filters]
        caption = "cat OR dog"
        views = [">=1", "<9"]
        hashtags = ""
        likes = []
    """)
    assert s.filters == {"caption": ["cat OR dog"], "views": [">=1", "<9"]}


def test_missing_file_exits(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        load_settings(tmp_path / "none.toml")


def test_shipped_settings_file_is_where_the_code_looks():
    assert SETTINGS_PATH.exists()
    load_settings(SETTINGS_PATH)
