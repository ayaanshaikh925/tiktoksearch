import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiktoksearch import utils
from tiktoksearch.settings import CacheSettings


def cache_file(name, columns):
    path = utils.CACHE_DIR / name
    pq.write_table(pa.table({c: [1] for c in columns}), path)
    return path


@pytest.mark.parametrize("schema_type, kind", [
    ("VARCHAR", "text"), ("VARCHAR[]", "list"), ("UBIGINT", "number"),
    ("TIMESTAMP WITH TIME ZONE", "time")])
def test_get_type(schema_type, kind):
    assert utils.get_type(schema_type) == kind


def test_json_round_trip(tmp_path):
    utils.write_json(tmp_path / "a.json", {"x": 1})
    assert utils.load_json(tmp_path / "a.json") == {"x": 1}
    assert utils.load_json(tmp_path / "missing.json") == {}


def test_compatible_cache_picks_smallest_match():
    small = cache_file("2020-01__a.parquet", ["a"])
    cache_file("2020-01__a_b.parquet", ["a", "b"])
    assert utils.find_compatible_cache("2020-01.parquet", {"a"}) == small.as_posix()
    assert utils.find_compatible_cache("2020-01.parquet", {"z"}) is None


def test_redundant_cache_is_removed():
    old = cache_file("2020-01__a.parquet", ["a"])
    new = cache_file("2020-01__a_b.parquet", ["a", "b"])
    utils.remove_redundant_cache("2020-01.parquet", new, ["a", "b"])
    assert new.exists() and not old.exists()


def test_save_name_is_safe_and_short():
    name = utils.parquet_save_name({"views": [">=1" * 100]}, "2020-01", "2020-02")
    assert name.startswith("2020-01__2020-02_views_")
    assert len(name) <= 150 and ">" not in name


def test_output_path_cannot_leave_output_folder():
    assert utils.resolve_output_path("../../x", "csv") == utils.OUTPUT_DIR / "x.csv.zst"


def test_get_months():
    files = ["d/2020-01.parquet", "d/2020-02.parquet", "d/2020-03.parquet"]
    assert utils.get_months(files, "2020-02", 5) == files[1:]
    with pytest.raises(SystemExit):
        utils.get_months(files, "1999-01", 1)


def test_cache_name_lists_the_cached_columns():
    assert utils.get_parquet_name("d/2020-01.parquet") == "2020-01__caption_hashtags_video_id"


def test_cache_name_is_just_the_month_when_everything_is_cached(use_settings):
    use_settings(cache=CacheSettings(cached_columns=None))
    assert utils.get_parquet_name("d/2020-01.parquet") == "2020-01"


@pytest.mark.parametrize("name, output_type, expected", [
    ("result", "parquet", "result.parquet"),
    ("result.parquet", "parquet", "result.parquet"),
    ("result.csv.zst", "csv", "result.csv.zst"),
])
def test_output_suffix_is_not_doubled(name, output_type, expected):
    assert utils.resolve_output_path(name, output_type).name == expected


def test_open_posts_opens_each_video(posts, monkeypatch):
    opened = []
    monkeypatch.setattr(utils.webbrowser, "open_new", opened.append)
    monkeypatch.setattr(utils.time, "sleep", lambda seconds: None)
    utils.open_posts(posts.slice(0, 2))
    assert [url.rsplit("/", 1)[1] for url in opened] == ["1", "2"]
