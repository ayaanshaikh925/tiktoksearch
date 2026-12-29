import json

import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import pytest
import zstandard as zstd

from tiktoksearch import parquet_sql
from tiktoksearch import utils
from tiktoksearch.settings import CacheSettings, get_settings
from tiktoksearch.parquet_sql import get_parquet_file, save_arrow_table_to_disk, search_tables

from conftest import COLUMNS


def ids(source, keywords, is_filtered=True, limit=None):
    table = search_tables(source, is_filtered, keywords, ["video_id"], limit)
    return sorted(table["video_id"].to_pylist())


@pytest.mark.parametrize("keywords, expected", [
    ({"caption": ["python"]}, [1]),                  # ignores case
    ({"caption": ["python OR java"]}, [1, 2]),
    ({"caption": ["NOT python"]}, [2, 3, 4]),
    ({"hashtags": ["python"]}, [1, 4]),
    ({"hashtags": ["Python"]}, []),                  # case-sensitive
    ({"hashtags": ["pyth"]}, []),                    # whole items only
    ({"views": [">=100", "<=5000"]}, [2]),
    ({"views": ["50"]}, [1]),                        # no operator means =
    ({"caption": ["cat"], "views": [">10"]}, [3]),   # both must match
])
def test_search(posts, keywords, expected):
    assert ids(posts, keywords) == expected


def test_unfiltered_file_skips_empty_captions(posts_file):
    assert ids(posts_file, {"hashtags": ["python"]}, is_filtered=False) == [1]


def test_limit(posts):
    assert len(ids(posts, {}, limit=2)) == 2


def test_search_term_cannot_inject_sql(posts):
    assert ids(posts, {"caption": ["'; DROP"]}) == []


@pytest.fixture
def fake_download(monkeypatch):
    """Replace the slow Hugging Face download and count how often it happens."""
    calls = []

    def build(path):
        calls.append(path)
        return pa.table({c: pa.array([], pa.string()) for c in get_settings().save_columns})

    monkeypatch.setattr(parquet_sql, "build_filtered_table", build)
    return calls


def test_second_search_uses_the_cache(fake_download):
    sizes = {}
    get_parquet_file("repo/2020-01.parquet", {"caption": ["a"]}, sizes)
    source, is_filtered = get_parquet_file("repo/2020-01.parquet", {"caption": ["a"]}, sizes)
    assert len(fake_download) == 1
    assert source.endswith("2020-01__caption_hashtags_video_id.parquet")
    assert is_filtered


def test_cache_is_reused_when_all_columns_are_cached(fake_download, use_settings):
    use_settings(cache=CacheSettings(cached_columns=None))
    sizes = {}
    get_parquet_file("repo/2020-01.parquet", {}, sizes)
    get_parquet_file("repo/2020-01.parquet", {}, sizes)
    assert len(fake_download) == 1


def test_cached_column_can_be_searched_without_being_selected(fake_download):
    # --select is only video_id here, but caption is a cached column
    source, is_filtered = get_parquet_file("repo/2020-01.parquet", {"caption": ["a"]}, {})
    assert is_filtered
    assert len(fake_download) == 1


def test_uncached_search_column_reads_remote(fake_download):
    result = get_parquet_file("repo/2020-01.parquet", {"views": [">1"]}, {})
    assert result == ("hf://repo/2020-01.parquet", False)
    assert fake_download == []


def test_file_too_big_is_not_saved(fake_download, use_settings):
    use_settings(cache=CacheSettings(max_local_parquet_byte_size=1, cached_columns=COLUMNS))
    sizes = {}
    get_parquet_file("repo/2020-01.parquet", {}, sizes)
    assert list(utils.CACHE_DIR.iterdir()) == []
    # the size is remembered, so the month is not downloaded and built a second time
    assert get_parquet_file("repo/2020-01.parquet", {}, sizes)[1] is False
    assert len(fake_download) == 1


def test_download_keeps_cached_columns_and_drops_empty_posts(posts_file):
    table = parquet_sql.build_filtered_table(posts_file)
    assert table.column_names == COLUMNS
    assert table["video_id"].to_pylist() == [1, 2, 3]


def test_leftover_tmp_file_reads_remote(fake_download):
    (utils.CACHE_DIR / "2020-01__caption.tmp").touch()
    assert get_parquet_file("repo/2020-01.parquet", {}, {})[1] is False


@pytest.mark.parametrize("output_type", ["parquet", "csv"])
def test_save_results(tmp_path, posts, output_type):
    path = tmp_path / "out"
    save_arrow_table_to_disk(posts.select(["video_id"]), path, output_type)
    if output_type == "parquet":
        saved = pq.read_table(path)
    else:
        with open(path, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as data:
            saved = csv.read_csv(data)
    assert saved["video_id"].to_pylist() == [1, 2, 3, 4]


def test_csv_stores_lists_as_json(tmp_path):
    hashtags = [["caf\u00e9", 'a,"b"'], [], None]
    mentions = [[1, 2], [], None]
    table = pa.table({
        "hashtags": pa.array(hashtags, pa.list_(pa.string())),
        "mentions": pa.array(mentions, pa.list_(pa.uint64())),
    })
    path = tmp_path / "out"
    save_arrow_table_to_disk(table, path, "csv")
    with open(path, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as data:
        saved = csv.read_csv(data)

    assert saved.column_names == ["hashtags", "mentions"]
    for name, expected in [("hashtags", hashtags), ("mentions", mentions)]:
        # a null list is an empty cell
        assert [json.loads(v) if v else None for v in saved[name].to_pylist()] == expected
