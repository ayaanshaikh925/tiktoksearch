import os
import tomllib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re

import tomlkit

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
    # columns the user said "don't save" to. they are downloaded again for every search that needs them
    never_cache_columns: list[str] = field(default_factory=list)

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

# checks every value in a Settings object. exits with a message if a value is invalid.
# also used by the web app to check settings before they are used or saved
def validate_settings(s: Settings):
    # validate that the types from settings.toml are correct
    int_settings = [("search.months", s.search.months), ("search.limit", s.search.limit),("semantic.top", s.semantic.top),
                    ("cache.max_local_parquet_byte_size", s.cache.max_local_parquet_byte_size)]
    # validate int settings
    for key, value in int_settings:
        _require(type(value) is int and value >= 1, f"{key} must a whole number, 1 or more")
    # zstd only supports levels 1 to 22
    level = s.compression.compression_level
    _require(type(level) is int and 1 <= level <= 22, "compression.compression_level must be a whole number from 1 to 22")
    # check that start month is in correct format
    _require(isinstance(s.search.start, str) and re.fullmatch(MONTH_PATTERN, s.search.start),'search.start must look like "YYYY-MM"')
    # check that output type is either parquet or csv
    _require(s.search.output_type in ("parquet", "csv"), 'search.output_type must be "parquet" or "csv"')
    # check if --semantic_query and --open are boolean
    _require(type(s.semantic.semantic_query) is bool, "semantic.semantic_query must be true or false")
    _require(type(s.semantic.open) is bool, "semantic.open must be true or false")
    for key, columns in [("cache.cached_columns", s.save_columns), ("search.select", s.output_columns),
                         ("cache.never_cache_columns", s.cache.never_cache_columns)]:
        # column names go into the SQL text, so only allow letters, digits and _
        _require(isinstance(columns, list) and all(
            isinstance(c, str) and re.fullmatch(r"\w+", c) for c in columns),
            f"{key} must be a list of column names")
    # a column can't be both saved and never saved. only check when cached_columns is written in the file,
    # because leaving it out means "cache all columns"
    in_both = set(s.cache.cached_columns or []) & set(s.cache.never_cache_columns)
    _require(not in_both, f"{sorted(in_both)} can't be in both cache.cached_columns and cache.never_cache_columns")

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
    validate_settings(settings)
    return settings

# read settings.toml once and remember the result, so the file isn't read on every call.
@lru_cache(maxsize=1)
def get_file_settings() -> Settings:
    return load_settings(SETTINGS_PATH)

# settings that replace the ones from settings.toml for a while. None = use the file.
# a ContextVar is separate for each thread, so two browser tabs can't change each other's settings
_override: ContextVar[Settings | None] = ContextVar("settings_override", default=None)

# return the settings object. call this when a setting is needed instead of keeping a copy at import time,
# otherwise changes made by settings_override and update_settings_file are missed.
def get_settings() -> Settings:
    return _override.get() or get_file_settings()

# use different settings inside a with block, without changing settings.toml.
# e.g. with settings_override(new_settings): run_search(...)
@contextmanager
def settings_override(settings: Settings):
    token = _override.set(settings)
    try:
        yield
    finally:
        _override.reset(token)

# change some values in settings.toml and leave the rest of the file, including comments, as it is.
# e.g. update_settings_file({"search": {"months": 3}, "filters": {"caption": "cat"}})
def update_settings_file(changes: dict[str, dict]):
    path = SETTINGS_PATH
    # read and write bytes so line endings are not changed
    document = tomlkit.parse(path.read_bytes().decode("utf-8"))
    for section_name, values in changes.items():
        if section_name not in document:
            document[section_name] = tomlkit.table()
        for key, value in values.items():
            document[section_name][key] = value

    # write to a temp file and load it first, so an invalid value can't break the real settings.toml
    temp_path = path.with_suffix(".toml.tmp")
    temp_path.write_bytes(tomlkit.dumps(document).encode("utf-8"))
    try:
        load_settings(temp_path)
        os.replace(temp_path, path)
    finally:
        # already gone if the replace worked
        temp_path.unlink(missing_ok=True)
    # forget the old settings so the next get_settings call reads the new file
    get_file_settings.cache_clear()

# remember whether a downloaded column should be saved to the cache.
# choices is column -> bool, e.g. {"views": True, "likes": False}
def save_cache_choices(choices: dict[str, bool]):
    settings = get_file_settings()
    cached = [c for c in settings.save_columns if choices.get(c) is not False]
    never = [c for c in settings.cache.never_cache_columns if choices.get(c) is not True]
    for column, save in choices.items():
        chosen_list = cached if save else never
        if column not in chosen_list:
            chosen_list.append(column)
    update_settings_file({"cache": {"cached_columns": cached, "never_cache_columns": never}})
