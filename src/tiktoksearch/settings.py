import tomllib
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .constants import SETTINGS_PATH

# This module will serve as the way for all other modules to access settings.toml defaults

@dataclass(frozen=True)
class SearchSettings:
    start = "2020-01"
    months: int = 1
    limit: int = 1000
    select: list[str] = field(default_factory=lambda: ["video_id"])
    output: str = ""
    output_type: str = "parquet"

@dataclass(frozen=True)
class CacheSettings:
    max_local_parquet_byte_size: int = 500 * 1024**2
    cached_columns: list[str] | None = None   # None = cache all columns

@dataclass(frozen=True)
class CompressionSettings:
    compression_level: int = 9

dataclass(frozen=True)
class SemanticSettings:
    semantic_query: bool = False
    query: str = ""
    top: int = 10
    model: str = "Qwen/Qwen3-Embedding-4B"


@dataclass(frozen=True)
class Settings:
    search: SearchSettings
    cache: CacheSettings
    compression: CompressionSettings
    semantic: SemanticSettings
    filters: dict                 # column name -> query string or list of conditions
    default_columns: list[str]

def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return Settings(
        search=SearchSettings(**raw.get("search", {})),
        cache=CacheSettings(**raw.get("cache", {})),
        compression=CompressionSettings(**raw.get("compression", {})),
        semantic=SemanticSettings(**raw.get("semantic", {})),
        filters=raw.get("filters", {}),
        default_columns=raw.get("schema", {}).get("default_columns", []),
    )

# runs once, then returns the same settings object every call
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()