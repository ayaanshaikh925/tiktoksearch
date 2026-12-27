import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiktoksearch import hf_validation
from tiktoksearch import parquet_sql
import tiktoksearch.main as main_module

from conftest import COLUMNS


class FakeFS:
    def exists(self, path):
        return True

    def glob(self, pattern):
        return ["repo/2020-01.parquet", "repo/2020-02.parquet"]


def test_connection_failure_exits(monkeypatch):
    class Broken:
        def exists(self, path):
            raise ConnectionError

    monkeypatch.setattr(hf_validation, "HfFileSystem", Broken)
    with pytest.raises(SystemExit):
        hf_validation.get_hf_system()


def test_missing_column_in_dataset_exits(monkeypatch):
    monkeypatch.setattr(hf_validation.pq, "read_schema",
                        lambda path: pa.schema([("caption", pa.string())]))
    with pytest.raises(SystemExit):
        hf_validation.schema_validation()


def test_schema_with_all_cached_columns_passes(monkeypatch):
    schema = pa.schema([(c, pa.string()) for c in COLUMNS])
    monkeypatch.setattr(hf_validation.pq, "read_schema", lambda path: schema)
    hf_validation.schema_validation()


@pytest.fixture
def run_main(isolated_project, posts_file, monkeypatch):
    """Run main.py from start to finish, with the network faked."""
    root = isolated_project
    for name, value in [("ROOT_DIR", root), ("CACHE_DIR", root / "cache"),
                        ("OUTPUT_DIR", root / "output"), ("LOGS_DIR", root / "logs"),
                        ("EMBEDDING_DIR", root / "embeddings")]:
        monkeypatch.setattr(main_module, name, value)
    monkeypatch.setattr(main_module, "get_hf_system", FakeFS)
    monkeypatch.setattr(main_module, "schema_validation", lambda: None)
    monkeypatch.setattr(main_module, "get_parquet_file", lambda *a: (posts_file, False))

    def run(*flags):
        monkeypatch.setattr("sys.argv", ["main.py", "--output", "result", *flags])
        main_module.main()
        return pq.read_table(root / "output" / "result.parquet")

    return run


def test_whole_program(run_main):
    saved = run_main("--caption", "python")
    assert saved["video_id"].to_pylist() == [1, 1]  # same fake file for both months


def test_limit_stops_the_search_early(run_main):
    assert run_main("--limit", "2")["video_id"].to_pylist() == [1, 2]


def test_whole_program_with_semantic_search(run_main, fake_model, monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    opened = []
    monkeypatch.setattr(main_module, "open_posts", opened.append)

    saved = run_main("--semantic_query", "--query", "java", "--top", "1",
                     "--months", "1", "--select", *COLUMNS, "--open")

    assert saved["video_id"].to_pylist() == [2]
    assert len(opened) == 1
