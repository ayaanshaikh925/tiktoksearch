import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re


from .constants import SETTINGS_PATH, MONTH_PATTERN
from .utils import get_column_schema, get_type
# This module will serve as the way for all other modules to access settings.toml defaults

@dataclass(frozen=True)
class SearchSettings:
    start: str = "2014-07"
    months: int = 3
    limit: int = 10000
    select: list[str] | None = None          # None = same as the cached columns
    output: str = ""                         # "" = name the file automatically
    output_type: str = "parquet"

@dataclass(frozen=True)
class CacheSettings:
    max_local_parquet_byte_size: int = 500 * 1024**2
    cached_columns: list[str] | None = None  # None = cache all columns

@dataclass(frozen=True)
class CompressionSettings:
    compression_level: int = 9

@dataclass(frozen=True)
class SemanticSettings:
    semantic_query: bool = False
    query: str = ""
    top: int = 10
    model: str = "Qwen/Qwen3-Embedding-4B"
    open: bool = True

@dataclass(frozen=True)
class Settings:
    search: SearchSettings = field(default_factory=SearchSettings)
    cache: CacheSettings = field(default_factory=CacheSettings)
    compression: CompressionSettings = field(default_factory=CompressionSettings)
    semantic: SemanticSettings = field(default_factory=SemanticSettings)
    filters: dict[str, list[str]] = field(default_factory=dict)  # column -> conditions
    default_columns: list[str] = field(default_factory=lambda: list(get_column_schema()))

    # columns stored in the local cache
    @property
    def save_columns(self) -> list[str]:
        if self.cache.cached_columns is None:
            return self.default_columns
        return self.cache.cached_columns

    # default for --select
    @property
    def output_columns(self) -> list[str]:
        if self.search.select is None:
            return self.save_columns
        return self.search.select

# this function checks a condition and raises an error with a custom error message if the condition is false
def _require(condition, message):
    if not condition:
        raise SystemExit(f"settings.toml: {message}")

# builds an instance of a passed dataclass.
def _build_section(settings_class, raw_data:dict, section_name):
    settings = raw_data.get(section_name, {})
    # unknown_settings is settings read from toml file minus the settings defined in this file.
    unknown_settings = set(settings) - set(settings_class.__dataclass_fields__)
    # check to see if unknown_settings is not empty (user added a settings in toml file that doesn't exist.)
    _require(not unknown_settings, f"unknown settings in [{section_name}]: {sorted(unknown_settings)}" )
    return settings_class(**settings)

def _validate_settings(s: Settings):
    # validate that the types from settings.toml are correct
    int_settings = [("search.months", s.search.months), ("search.limit", s.search.limit),("semantic.top", s.semantic.top)]
    # validate int settings
    for key, value in int_settings:
        _require(type(value) is int and value >= 1, f"{key} must a whole number, 1 or more")
    # check that start month is in correct format
    _require(isinstance(s.search.start, str) and re.fullmatch(MONTH_PATTERN, s.search.start),'search.start must look like "YYYY-MM"')
    # check that output type is either parquet or csv
    _require(s.search.output_type in ("parquet", "csv"), 'search.output_type must be "parquet" or "csv"')
    # check if --semantic_query and --open are boolean
    _require(type(s.semantic.semantic_query) is bool, "semantic.semantic_query must be true or false")
    _require(type(s.semantic.open) is bool, "semantic.open must be true or false")
    for key, columns in [("cache.cached_columns", s.save_columns), ("search.select", s.output_columns)]:
        # column names go into the SQL text, so only allow letters, digits and _
        _require(isinstance(columns, list) and all(
            isinstance(c, str) and re.fullmatch(r"\w+", c) for c in columns),
            f"{key} must be a list of column names")

# turn the [filters] table into the same shape the command line produces: column -> list of strings
def _parse_filters(raw: dict) -> dict[str, list[str]]:
    column_types = get_column_schema()
    filters = {}
    for column, value in raw.items():
        # check if there are unknown columns in [filters] section of toml
        _require(column in column_types, f"unknown column in [filters]: {column}")
        if value == "" or value == []:
            continue  # empty means no filter, skip column
        if get_type(column_types[column]) in ("text", "list"):
            # check if filter query for a text or list column type is one query string
            _require(isinstance(value, str), f"filters.{column} must be one query string")
            filters[column] = [value]
        else:
            # check that number and timestamp filters are a list of strings.
            _require(isinstance(value, list) and all(isinstance(v, str) for v in value),
                     f'filters.{column} must be a list of strings, e.g. [">=100"]')
            filters[column] = value
    return filters

def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    _require(path.exists(), f"file not found at {path}") # make sure settings.toml exists
    with open(path, "rb") as f: # read settings.toml
        raw = tomllib.load(f)
    # build Settings object by building each section, parsing filters, and getting default schema from either the settings.toml or get_column_schema
    settings = Settings(
        search=_build_section(SearchSettings, raw, "search"),
        cache=_build_section(CacheSettings, raw, "cache"),
        compression=_build_section(CompressionSettings, raw, "compression"),
        semantic=_build_section(SemanticSettings, raw, "semantic"),
        filters=_parse_filters(raw.get("filters", {})),
        default_columns=raw.get("schema", {}).get("default_columns") or list(get_column_schema()),
    )
    # validate the Settings object
    _validate_settings(settings)
    return settings

# return the settings object. Caches the result on first settings.get_settings call from other modules.
@lru_cache(maxsize=1)
def get_settings():
    return load_settings()
