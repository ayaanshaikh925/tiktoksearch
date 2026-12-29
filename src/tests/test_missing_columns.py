"""Downloading only the columns that a cached month is missing."""
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiktoksearch import parquet_sql
from tiktoksearch import utils
from tiktoksearch.parquet_sql import JoinSource, get_parquet_file, plan_month, search_tables
from tiktoksearch.settings import CacheSettings

from conftest import COLUMNS

VIEWS_FILTER = {"views": [">=5000"]}
SAVE_VIEWS = CacheSettings(max_local_parquet_byte_size=10**6, cached_columns=[*COLUMNS, "views"])
EXPECTED = [{"video_id": 2, "caption": "Java tips", "views": 5000},
            {"video_id": 3, "caption": "my cat", "views": 100000}]


@pytest.fixture
def asked(posts, tmp_path, monkeypatch):
    """Set up a month where only COLUMNS are cached. Returns a list of the missing columns that were read."""
    # the "remote" file has its rows in another order, so matching by position would give wrong results
    remote = tmp_path / "remote" / "2020-01.parquet"
    remote.parent.mkdir()
    pq.write_table(posts.take([3, 2, 1, 0]), remote)
    pq.write_table(posts.select(COLUMNS).slice(0, 3), utils.CACHE_DIR / "2020-01__old.parquet")

    # read the local file instead of hugging face
    real, asked = parquet_sql.build_from_clause, []

    def build_from_clause(source):
        if isinstance(source, JoinSource):
            asked.append(source.missing)
            source = JoinSource(source.local_path, remote.as_posix(), source.missing)
        return real(source)

    monkeypatch.setattr(parquet_sql, "build_from_clause", build_from_clause)
    monkeypatch.setattr(parquet_sql, "build_filtered_table", lambda path: pytest.fail("downloaded the whole month"))
    return asked


def search():
    select = ["video_id", "caption", "views"]
    source, is_filtered = get_parquet_file("repo/2020-01.parquet", VIEWS_FILTER, {}, select)
    return source, search_tables(source, is_filtered, VIEWS_FILTER, select).sort_by("video_id").to_pylist()


def cache_files():
    return sorted(p.name for p in utils.CACHE_DIR.iterdir())


def test_missing_column_is_used_without_saving(asked):
    assert search()[1] == EXPECTED
    assert asked == [("views",)]
    assert cache_files() == ["2020-01__old.parquet"]


def test_missing_column_is_saved_to_the_month(asked, use_settings):
    use_settings(cache=SAVE_VIEWS)
    source, rows = search()
    assert rows == EXPECTED
    # the new file replaces the old one and still has every cached post
    assert cache_files() == ["2020-01__caption_hashtags_video_id_views.parquet"]
    assert pq.read_table(source).sort_by("video_id")["views"].to_pylist() == [50, 5000, 100000]

    # the second search doesn't download anything
    asked.clear()
    assert search()[1] == EXPECTED
    assert asked == []


def test_only_cached_columns_are_saved(use_settings, monkeypatch):
    use_settings(cache=SAVE_VIEWS)
    monkeypatch.setattr(parquet_sql, "add_columns_to_cache", lambda *args: "new.parquet")
    plan = parquet_sql.MonthPlan("partial", "old.parquet", ("likes", "views"))
    assert parquet_sql.get_partial_source("repo/2020-01.parquet", plan, {}) == JoinSource(
        "new.parquet", "hf://repo/2020-01.parquet", ("likes",))


def test_file_that_gets_too_big_is_used_but_not_saved(asked, use_settings):
    use_settings(cache=CacheSettings(max_local_parquet_byte_size=1, cached_columns=SAVE_VIEWS.cached_columns))
    sizes = {}
    for _ in range(2):
        source, _ = get_parquet_file("repo/2020-01.parquet", VIEWS_FILTER, sizes, ["video_id"])
        assert isinstance(source, JoinSource)
    assert cache_files() == ["2020-01__old.parquet"]
    # the size is remembered, so the file is only built once
    assert len(asked) == 1


def test_leftover_tmp_file_turns_off_saving(asked, use_settings):
    use_settings(cache=SAVE_VIEWS)
    (utils.CACHE_DIR / "2020-01__x.tmp").touch()
    assert search()[1] == EXPECTED
    assert "2020-01__old.parquet" in cache_files()


def test_failed_download_can_be_tried_again(asked, use_settings, monkeypatch):
    use_settings(cache=SAVE_VIEWS)

    class BrokenWriter:
        def __init__(self, path, *args, **kwargs):
            path.touch()
            raise duckdb.IOException("connection lost")

    monkeypatch.setattr(parquet_sql.pq, "ParquetWriter", BrokenWriter)
    with pytest.raises(duckdb.IOException):
        search()
    assert cache_files() == ["2020-01__old.parquet"]


def test_old_cache_is_reused_after_adding_a_cached_column(asked, use_settings):
    # views is now a cached column, but this search doesn't need it
    use_settings(cache=SAVE_VIEWS)
    assert plan_month("repo/2020-01.parquet", {"caption"}, {}).kind == "cached"


@pytest.mark.parametrize("columns, sizes, kind, missing", [
    ({"caption"}, {}, "build", ()),
    ({"caption", "views"}, {}, "remote", ("views",)),
    ({"caption"}, {"2020-02__caption_hashtags_video_id": 10**9}, "remote", ()),   # too big to save
])
def test_plan_for_a_month_that_is_not_cached(columns, sizes, kind, missing):
    plan = plan_month("repo/2020-02.parquet", columns, sizes)
    assert (plan.kind, plan.missing) == (kind, missing)


def test_cached_file_without_video_id_is_not_matched():
    pq.write_table(pa.table({"caption": ["a"]}), utils.CACHE_DIR / "2020-01__caption.parquet")
    assert utils.find_partial_cache("2020-01.parquet", {"caption", "views"}) == (None, [])


def test_long_cache_names_fit_in_a_windows_file_name():
    columns = list(utils.get_column_schema())
    assert utils.get_parquet_name("2020-01.parquet", columns) == "2020-01"
    name = utils.get_parquet_name("2020-01.parquet", columns[1:])
    assert name.startswith("2020-01__30cols_") and len(name) < 60
    assert name != utils.get_parquet_name("2020-01.parquet", columns[:-1])
