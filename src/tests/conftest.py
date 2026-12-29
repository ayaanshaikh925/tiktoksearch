"""Shared setup. pytest loads this file automatically before the tests."""
import dataclasses
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiktoksearch import input_validation
from tiktoksearch import parquet_sql
from tiktoksearch import semantic_search
from tiktoksearch import settings as settings_module
from tiktoksearch import utils
from tiktoksearch.constants import SETTINGS_PATH

COLUMNS = ["hashtags", "caption", "video_id"]

TEST_SETTINGS = settings_module.Settings(
    search=settings_module.SearchSettings(
        start="2020-01", months=2, limit=100, select=["video_id"]),
    cache=settings_module.CacheSettings(
        max_local_parquet_byte_size=10**6, cached_columns=COLUMNS),
    semantic=settings_module.SemanticSettings(open=False),
)


@pytest.fixture
def use_settings(monkeypatch):
    """Swap in different settings. Pass whole sections: use_settings(cache=...)."""
    def use(**sections):
        new = dataclasses.replace(TEST_SETTINGS, **sections)
        # for modules that call get_settings() when they need it
        monkeypatch.setattr(settings_module, "load_settings", lambda *a: new)
        settings_module.get_file_settings.cache_clear()
        # input_validation keeps its own copy from import time
        monkeypatch.setattr(input_validation, "settings", new)
        return new

    yield use
    settings_module.get_file_settings.cache_clear()


@pytest.fixture(autouse=True)
def isolated_project(tmp_path, monkeypatch, use_settings):
    """Point every test at a temporary folder and a fixed set of settings."""
    cache, output = tmp_path / "cache", tmp_path / "output"
    cache.mkdir()
    output.mkdir()
    monkeypatch.setattr(utils, "CACHE_DIR", cache)
    monkeypatch.setattr(utils, "OUTPUT_DIR", output)
    monkeypatch.setattr(utils, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(utils, "EMBEDDING_DIR", tmp_path / "embeddings")
    monkeypatch.setattr(parquet_sql, "CACHE_DIR", cache)
    monkeypatch.setattr(parquet_sql, "SIZES_PATH", tmp_path / "sizes.json")
    monkeypatch.setattr(semantic_search, "EMBEDDING_DIR", tmp_path / "embeddings")
    # a copy of the real settings.toml, so tests that save settings can't change the real one
    shutil.copy(SETTINGS_PATH, tmp_path / "settings.toml")
    monkeypatch.setattr(settings_module, "SETTINGS_PATH", tmp_path / "settings.toml")
    use_settings()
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


class FakeModel:
    """Stands in for the embedding model: one direction per topic word."""
    TOPICS = ("python", "java", "cat")

    def __init__(self):
        self.encoded = []   # every caption the model was asked to embed

    def _vector(self, text):
        return [float(topic in text.lower()) for topic in self.TOPICS]

    def encode_document(self, texts, **kwargs):
        import numpy as np
        self.encoded.extend(texts)
        return np.array([self._vector(t) for t in texts])

    def encode_query(self, text, **kwargs):
        import numpy as np
        return np.array(self._vector(text), dtype=np.float32)


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(semantic_search, "load_model", lambda name: model)
    return model
