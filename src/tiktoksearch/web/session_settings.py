from ..settings import CacheSettings, CompressionSettings, SearchSettings, SemanticSettings, Settings
from ..utils import get_column_schema, get_type
# This module converts between a Settings object and the values of the settings inputs on the web page

# the cache size is shown in MiB, because a size in bytes is hard to read
MIB = 1024**2
CACHE_SIZE = "cache.max_local_parquet_byte_size"

# return every setting as "section.name" -> value. the names are also used as keys for the inputs
def settings_to_values(settings: Settings) -> dict:
    return {
        "search.start": settings.search.start,
        "search.months": settings.search.months,
        "search.limit": settings.search.limit,
        "search.select": list(settings.output_columns),
        "search.output": settings.search.output,
        "search.output_type": settings.search.output_type,
        CACHE_SIZE: settings.cache.max_local_parquet_byte_size / MIB,
        "cache.cached_columns": list(settings.save_columns),
        "cache.never_cache_columns": list(settings.cache.never_cache_columns),
        "compression.compression_level": settings.compression.compression_level,
        "semantic.semantic_query": settings.semantic.semantic_query,
        "semantic.query": settings.semantic.query,
        "semantic.top": settings.semantic.top,
        "semantic.model": settings.semantic.model,
        "semantic.open": settings.semantic.open,
    }

# the opposite of settings_to_values. default_columns has no input, so it is passed separately
def values_to_settings(values: dict, default_columns) -> Settings:
    sections = {"search": {}, "cache": {}, "compression": {}, "semantic": {}}
    for key, value in values.items():
        section, name = key.split(".")
        sections[section][name] = round(value * MIB) if key == CACHE_SIZE else value
    return Settings(
        search=SearchSettings(**sections["search"]),
        cache=CacheSettings(**sections["cache"]),
        compression=CompressionSettings(**sections["compression"]),
        semantic=SemanticSettings(**sections["semantic"]),
        default_columns=default_columns,
    )

# return the settings in new that are different from old, in the shape that update_settings_file needs
# e.g. {"search": {"months": 3}}
def changed_settings(new: Settings, old: Settings) -> dict[str, dict]:
    old_values = settings_to_values(old)
    changes = {}
    for key, value in settings_to_values(new).items():
        if value != old_values[key]:
            section, name = key.split(".")
            changes.setdefault(section, {})[name] = getattr(getattr(new, section), name)
    return changes

# return a value for every column in the [filters] section of settings.toml.
# columns without a filter get an empty value, so filters that were removed on the page are removed from the file
def filters_to_file_values(keywords: dict[str, list[str]]) -> dict:
    values = {}
    for column, column_type in get_column_schema().items():
        conditions = keywords.get(column, [])
        if get_type(column_type) in ("text", "list"):
            values[column] = conditions[0] if conditions else ""
        else:
            values[column] = conditions
    return values
