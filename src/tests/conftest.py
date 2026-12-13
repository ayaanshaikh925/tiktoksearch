"""Shared setup. pytest loads this file automatically before the tests."""
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# let the tests import your modules the same way main.py does
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tiktoksearch"))

import input_validation
import parquet_sql
import utils

COLUMNS = ["hashtags", "caption", "video_id"]


@pytest.fixture(autouse=True)
def isolated_project(tmp_path, monkeypatch):
    """Point every test at a temporary folder and a fixed set of settings."""
    cache, output = tmp_path / "cache", tmp_path / "output"
    cache.mkdir()
    output.mkdir()
    monkeypatch.setattr(utils, "CACHE_DIR", cache)
    monkeypatch.setattr(utils, "OUTPUT_DIR", output)
    monkeypatch.setattr(parquet_sql, "CACHE_DIR", cache)
    monkeypatch.setattr(parquet_sql, "SIZES_PATH", tmp_path / "sizes.json")
    monkeypatch.setattr(input_validation, "save_columns", COLUMNS)
    monkeypatch.setattr(input_validation, "output_columns", ["video_id"])
    monkeypatch.setattr(parquet_sql, "save_columns", COLUMNS)
    monkeypatch.setattr(input_validation, "config", {
        "default_columns": list(input_validation.column_types),
        "start_month": "2020-01", "months": 2, "limit": 100,
    })
    monkeypatch.setattr(parquet_sql, "config", {"max_local_parquet_byte_size": 10**6})
    return tmp_path


@pytest.fixture
def posts():
    """A tiny made-up version of one month of the dataset."""
    return pa.table({
        "video_id": pa.array([1, 2, 3, 4], pa.uint64()),
        "caption": ["Learning Python", "Java tips", "my cat", ""],
        "hashtags": pa.array([["python", "code"], ["java"], ["cat"], ["python"]]),
        "views": pa.array([50, 5000, 100000, 10], pa.uint64()),
    })


@pytest.fixture
def posts_file(tmp_path, posts):
    path = tmp_path / "2020-01.parquet"
    pq.write_table(posts, path)
    return path.as_posix()
