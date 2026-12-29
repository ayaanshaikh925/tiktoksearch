import pytest

from tiktoksearch import settings as settings_module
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
    "[cache]\nmax_local_parquet_byte_size = 0",
    "[compression]\ncompression_level = 23",
    '[cache]\ncached_columns = ["views"]\nnever_cache_columns = ["views"]',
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


@pytest.fixture
def settings_file(monkeypatch):
    """The temporary copy of settings.toml, read with the real loader."""
    monkeypatch.setattr(settings_module, "load_settings", load_settings)
    settings_module.get_file_settings.cache_clear()
    return settings_module.SETTINGS_PATH


def test_update_keeps_the_rest_of_the_file(settings_file):
    before = settings_file.read_text().splitlines()
    settings_module.update_settings_file({"search": {"months": 7}, "filters": {"views": [">=5"]}})
    after = settings_file.read_text().splitlines()

    changed = [new for old, new in zip(before, after, strict=True) if old != new]
    assert len(changed) == 2
    # the comment behind the value is still there
    assert changed[0].startswith("months = 7") and "# --months N" in changed[0]
    # the new values are used straight away
    assert settings_module.get_settings().search.months == 7
    assert settings_module.get_settings().filters == {"views": [">=5"]}


def test_invalid_update_does_not_change_the_file(settings_file):
    before = settings_file.read_bytes()
    with pytest.raises(SystemExit):
        settings_module.update_settings_file({"search": {"months": 0}})
    assert settings_file.read_bytes() == before
    assert not list(settings_file.parent.glob("*.tmp"))


def test_cache_choices_move_columns_between_the_lists(settings_file):
    settings_module.save_cache_choices({"views": True, "likes": False})
    cache = settings_module.get_settings().cache
    assert "views" in cache.cached_columns and "video_id" in cache.cached_columns
    assert cache.never_cache_columns == ["likes"]

    settings_module.save_cache_choices({"likes": True})
    cache = settings_module.get_settings().cache
    assert "likes" in cache.cached_columns and cache.never_cache_columns == []


def test_override_only_lasts_inside_the_block():
    new = Settings()
    with settings_module.settings_override(new):
        assert settings_module.get_settings() is new
    assert settings_module.get_settings() is not new
