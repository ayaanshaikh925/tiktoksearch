import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiktoksearch import constants
from tiktoksearch import hf_validation
from tiktoksearch import parquet_sql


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


def test_whole_program(isolated_project, posts_file, monkeypatch):
    """Run main.py from start to finish, with the network faked."""
    root = isolated_project
    for name, folder in [("ROOT_DIR", root), ("CACHE_DIR", root / "cache"),
                         ("OUTPUT_DIR", root / "output"), ("LOGS_DIR", root / "logs")]:
        monkeypatch.setattr(constants, name, folder)
    monkeypatch.setattr(hf_validation, "get_hf_system", FakeFS)
    monkeypatch.setattr(hf_validation, "schema_validation", lambda: None)
    monkeypatch.setattr(parquet_sql, "get_parquet_file", lambda *a: (posts_file, False))
    monkeypatch.setattr("sys.argv", ["main.py", "--caption", "python", "--output", "result"])

    main_py = Path(constants.__file__).with_name("main.py")
    runpy.run_path(str(main_py), run_name="__main__")

    saved = pq.read_table(root / "output" / "result.parquet")
    assert saved["video_id"].to_pylist() == [1, 1]  # same fake file for both months
