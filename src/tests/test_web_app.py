"""Runs the whole web page without a browser. The network is faked."""
import pyarrow.parquet as pq
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from tiktoksearch import hf_validation, parquet_sql, utils
from tiktoksearch import settings as settings_module
from tiktoksearch.parquet_sql import JoinSource
from tiktoksearch.settings import load_settings
from tiktoksearch.web import launch

from conftest import COLUMNS
from test_hf_and_main import FakeFS


@pytest.fixture
def page(posts, posts_file, tmp_path, monkeypatch):
    """The open page, with January 2020 in the cache except for the views column."""
    import streamlit as st
    st.cache_data.clear()
    path = tmp_path / "settings.toml"
    path.write_text("""
        [search]
        start = "2020-01"
        months = 1
        select = ["caption"]  # my comment
        [cache]
        cached_columns = ["hashtags", "caption", "video_id"]
    """)
    monkeypatch.setattr(settings_module, "load_settings", load_settings)
    settings_module.get_file_settings.cache_clear()
    monkeypatch.setattr(hf_validation, "get_hf_system", FakeFS)

    pq.write_table(posts.select(COLUMNS).slice(0, 3), utils.CACHE_DIR / "2020-01__old.parquet")
    real = parquet_sql.build_from_clause

    # read the local file instead of hugging face
    def build_from_clause(source):
        if isinstance(source, JoinSource):
            source = JoinSource(source.local_path, posts_file, source.missing)
        return real(source)

    monkeypatch.setattr(parquet_sql, "build_from_clause", build_from_clause)
    page = AppTest.from_file(str(launch.APP_PATH), default_timeout=30).run()
    assert not page.exception
    return page


def button(page, label):
    return next(b for b in page.button if b.label == label)


def add_filter(page, column, name, value):
    page.multiselect(key="filter_columns").select(column).run()
    kinds = {"query": page.text_input, "raw": page.text_input, "low": page.number_input}
    kinds[name](key=f"filter.{column}.{name}").set_value(value).run()
    assert not page.exception


def results(page):
    # the first table shows where each month is read from
    return page.dataframe[-1].value


def test_search_with_cached_columns(page):
    add_filter(page, "caption", "query", "python OR java")
    button(page, "Search").click().run()
    assert not page.exception and not page.error
    assert results(page)["caption"].to_list() == ["Learning Python", "Java tips"]
    assert results(page)["link"].to_list()[0] == "https://tiktok.com/share/video/1"
    # video_id is only fetched for the link, it is not an output column
    assert "video_id" not in results(page).columns


def test_bad_query_turns_off_the_search_button(page):
    add_filter(page, "caption", "query", "(cat")
    assert "Missing closing" in page.error[0].value
    assert button(page, "Search").disabled


def test_filters_survive_an_invalid_setting(page):
    add_filter(page, "caption", "query", "python")
    page.multiselect(key="search.select").set_value([]).run()
    assert button(page, "Search").disabled
    page.multiselect(key="search.select").set_value(["caption"]).run()
    assert page.text_input(key="filter.caption.query").value == "python"
    assert not button(page, "Search").disabled


@pytest.mark.parametrize("answer, cached, never", [
    ("Save", [*COLUMNS, "views"], []),
    ("Don't save", COLUMNS, ["views"]),
])
def test_missing_column_question(page, answer, cached, never):
    add_filter(page, "views", "low", 5000)
    button(page, "Search").click().run()
    page.radio(key="save_column.views").set_value(answer)
    button(page, "Continue").click().run()
    assert not page.exception and not page.error
    assert results(page)["caption"].to_list() == ["Java tips", "my cat"]

    # the answer is in settings.toml and on the page
    cache = load_settings(settings_module.SETTINGS_PATH).cache
    assert (cache.cached_columns, cache.never_cache_columns) == (cached, never)
    assert page.multiselect(key="cache.cached_columns").value == cached
    # the same search doesn't ask again
    button(page, "Search").click().run()
    assert not [b for b in page.button if b.label == "Continue"]
    assert results(page)["caption"].to_list() == ["Java tips", "my cat"]


def test_save_as_defaults_and_reset(page):
    page.number_input(key="search.months").set_value(2).run()
    add_filter(page, "caption", "query", "cat")
    page.checkbox(key="save_filters").check()
    button(page, "Save as defaults").click().run()
    assert page.success[0].value == "Saved to settings.toml."
    saved = load_settings(settings_module.SETTINGS_PATH)
    assert saved.search.months == 2 and saved.filters == {"caption": ["cat"]}
    assert "# my comment" in settings_module.SETTINGS_PATH.read_text()

    page.number_input(key="search.months").set_value(5).run()
    button(page, "Reset to file").click().run()
    assert page.number_input(key="search.months").value == 2
    assert page.text_input(key="filter.caption.query").value == "cat"


def test_ranking_and_going_back(page, fake_model, monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    button(page, "Search").click().run()
    next(t for t in page.text_input if t.label == "What are you looking for?").set_value("cat")
    next(n for n in page.number_input if n.label == "Top results").set_value(1)
    button(page, "Rank").click().run()
    assert not page.exception and not page.error
    assert results(page)["caption"].to_list() == ["my cat"]
    assert "score" in results(page).columns

    button(page, "Show all results").click().run()
    assert len(results(page)) == 3


def test_search_error_is_shown_and_the_page_still_works(page, monkeypatch):
    def broken(*args):
        raise OSError("connection lost")

    monkeypatch.setattr("tiktoksearch.search.get_parquet_file", broken)
    button(page, "Search").click().run()
    assert "connection lost" in page.error[0].value
    assert not button(page, "Search").disabled


def test_no_connection(page, monkeypatch):
    import streamlit as st

    def offline():
        raise SystemExit(1)

    st.cache_data.clear()
    monkeypatch.setattr(hf_validation, "get_hf_system", offline)
    page.run()
    assert "Can't connect to Hugging Face" in page.error[0].value
