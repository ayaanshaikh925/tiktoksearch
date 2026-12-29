import duckdb
import io
import json
import zstandard as zstd
import pyarrow.parquet as pq
import pyarrow.csv as csv
import pyarrow as pa
import os
from dataclasses import dataclass

from .utils import (get_parquet_name, find_compatible_cache, find_partial_cache, check_for_temp_file, load_json,
                    write_json, get_column_schema, get_type, remove_redundant_cache)
from .constants import CACHE_DIR, SIZES_PATH, OPERATOR_PATTERN
from .boolean_search import tokenize, Parser ,to_sql
from .settings import get_settings

column_types = get_column_schema()

# describes how the data for one month will be read. made by plan_month.
# kind is one of:
#   "cached"  - a cached file has every needed column
#   "partial" - a cached file has some of the columns, only the missing ones are downloaded
#   "build"   - no cached file yet, download the month and save it to the cache
#   "remote"  - read the month from hugging face without saving it
@dataclass(frozen=True)
class MonthPlan:
    kind: str
    local_path: str | None = None    # cached file, only for "cached" and "partial"
    missing: tuple[str, ...] = ()    # needed columns that are not in the cache

# a cached file plus the columns it is missing, which duckdb reads from hugging face during the search
@dataclass(frozen=True)
class JoinSource:
    local_path: str
    hf_path: str
    missing: tuple[str, ...]

# size of each month's filtered file, from earlier runs
def load_parquet_sizes():
    return load_json(SIZES_PATH)

def build_filtered_table(hf_path: str):
    cols = ", ".join(f'"{c}"' for c in get_settings().save_columns)
    query = f"""
        SELECT {cols}
        FROM read_parquet(?)
        WHERE caption != '' AND len(hashtags) > 0
    """
    # use a new connection for each query, so searches in two browser tabs don't share one
    with duckdb.connect() as con:
        return con.sql(query, params=[hf_path]).to_arrow_table()

# check if a month's file is allowed to be saved to the cache. key is the file name without .parquet
def can_save_to_cache(file_path, key, parquet_sizes):
    # check to see if filtered file_size for this month has already been calculated.
    # if file_size exists and is greater than user defined max_bytes, then the month can't be saved.
    if parquet_sizes.get(key, 0) > get_settings().cache.max_local_parquet_byte_size:
        return False
    # month has a tmp file, means program crashed while trying to save parquet to disk. Don't try again
    return not check_for_temp_file(file_path)

# decide how a month will be read. only looks at the cache folder and settings, nothing is downloaded.
# needed_columns is every column that is searched or selected
def plan_month(file_path, needed_columns, parquet_sizes) -> MonthPlan:
    needed_columns = set(needed_columns)

    local_parquet_path = find_compatible_cache(file_path, needed_columns)
    if local_parquet_path is not None:
        # compatible parquet file found in cache folder
        return MonthPlan("cached", local_parquet_path)

    local_parquet_path, missing = find_partial_cache(file_path, needed_columns)
    if local_parquet_path is not None:
        # a cached file has some of the columns, so only the others need to be downloaded
        return MonthPlan("partial", local_parquet_path, tuple(missing))

    # check to see if all needed columns are within cached columns. Only want to build table if we can use it later.
    not_cached = tuple(sorted(needed_columns - set(get_settings().save_columns)))
    if not not_cached and can_save_to_cache(file_path, get_parquet_name(file_path), parquet_sizes):
        return MonthPlan("build")
    return MonthPlan("remote", missing=not_cached)

# download the missing columns and save them, together with the cached columns, as a new cached file.
# returns the path of the new file, or None if it could not be saved
def add_columns_to_cache(file_path, local_path, missing, parquet_sizes):
    columns = pq.read_schema(local_path).names + list(missing)
    key = get_parquet_name(file_path, columns)
    if not can_save_to_cache(file_path, key, parquet_sizes):
        return None

    new_path = CACHE_DIR / f"{key}.parquet"
    # write to temp file incase program crashes so cache check doesn't return unfinished parquet
    temp_path = new_path.with_suffix(".tmp")
    from_clause, params = build_from_clause(JoinSource(local_path, f"hf://{file_path}", tuple(missing)))
    try:
        with duckdb.connect() as con:
            # read and write in batches, because a whole month might not fit in memory
            reader = con.sql(f"SELECT * FROM {from_clause}", params=params).to_arrow_reader()
            level = get_settings().compression.compression_level
            with pq.ParquetWriter(temp_path, reader.schema, compression="zstd", compression_level=level) as writer:
                for batch in reader:
                    writer.write_batch(batch)
    except duckdb.IOException:
        # the download failed, which is not a problem with this month. delete temp file so it can be tried again
        temp_path.unlink(missing_ok=True)
        raise

    # remember the size so a file that is too big doesn't get built again
    size = temp_path.stat().st_size
    parquet_sizes[key] = size
    write_json(SIZES_PATH, parquet_sizes)

    # every cached post must be in the new file exactly once
    same_rows = pq.read_metadata(temp_path).num_rows == pq.read_metadata(local_path).num_rows
    if size > get_settings().cache.max_local_parquet_byte_size or not same_rows:
        temp_path.unlink()
        return None

    os.replace(temp_path, new_path)
    # the old file is not needed anymore, the new file has all of its columns
    remove_redundant_cache(file_path, new_path, columns)
    return new_path.as_posix()

# get the source for a month that has a cached file with some of the needed columns.
# columns in the cached_columns setting are saved to the cache, others are only used for this search
def get_partial_source(file_path, plan: MonthPlan, parquet_sizes):
    local_path, missing = plan.local_path, list(plan.missing)
    to_save = [c for c in missing if c in get_settings().save_columns]
    if to_save:
        new_path = add_columns_to_cache(file_path, local_path, to_save, parquet_sizes)
        if new_path is not None:
            local_path = new_path
            missing = [c for c in missing if c not in to_save]
    # everything that was missing is now in the cached file
    if not missing:
        return local_path
    return JoinSource(local_path, f"hf://{file_path}", tuple(missing))

# parquet file selection logic
# select is the list of columns that the search will return
def get_parquet_file(file_path, keywords, parquet_sizes, select=()):
    # return (source, is_filtered). source will be used by duckdb.
    # source can be either remote hf_path, local parquet file, pyarrow table or JoinSource
    hf_path = f"hf://{file_path}"
    plan = plan_month(file_path, set(keywords) | set(select), parquet_sizes)
    if plan.kind == "cached":
        return plan.local_path, True
    if plan.kind == "partial":
        # cached files are already filtered, so the joined posts are too
        return get_partial_source(file_path, plan, parquet_sizes), True
    if plan.kind == "remote":
        return hf_path, False

    # no parquet file size for this month has been calculated. Build a parquet file in memory from filtered table
    # and save to disk if built file is less than max_bytes
    settings = get_settings()
    max_bytes = settings.cache.max_local_parquet_byte_size
    key = get_parquet_name(file_path)
    cached_parquet_path = CACHE_DIR / f"{key}.parquet"
    #create temp file for parquet save
    temp_path = cached_parquet_path.with_suffix(".tmp")
    temp_path.touch()


    table = build_filtered_table(hf_path)
    # write parquet file to buffer in memory
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=settings.compression.compression_level)
    # get the size of built parquet file
    size = buf.getbuffer().nbytes

    # save built parquet file to json so month doesn't get computed again
    parquet_sizes[key] = size
    write_json(SIZES_PATH, parquet_sizes)

    # save to disk if size <= max_bytes
    if size <= max_bytes:
        # write to temp file incase program runs out of memory so cache check doesn't return unfinished parquet
        with open(temp_path, "wb") as f:
            f.write(buf.getbuffer())
        # only name cached file .parquet if file completes.
        os.replace(temp_path, cached_parquet_path)
        remove_redundant_cache(file_path, cached_parquet_path, settings.save_columns)
    else:
        # buffer size was too big, delete empty tmp file.
        temp_path.unlink()

    del buf
    return table, True

def build_sql_filter_condition(column:str, values:list):
    # return (sql_query, params) for duckdb sql
    col_type = column_types[column]

    kind = get_type(col_type)
    # build a query when col_type == 'text'

    # text and list type have boolean query that needs to be parsed
    if kind in ("text","list"):
        tree = Parser(tokenize(values[0])).parse()

        if column in ("language", "country"):
            # value for language or country must match exactly
            leaf = lambda t: (f'lower("{column}") = lower(?)', [t])
        elif kind == "text":
            # function that will be used in to_sql to make sql query for text type column
            leaf = lambda t: (f'contains(lower("{column}"), lower(?))', [t])
        else:
            # get the type of the list. required so that a single search term does not get converted into a list
            # e.g. --hashtags fyp will be cast into type VARCHAR[]
            elem = col_type[:-2] # removes [] from col_type
            # function that will be used in to_sql to make sql query for list type column
            leaf = lambda t: (f'list_contains("{column}", CAST(? AS {elem}))', [t])

        # convert tree into sql query and return
        return to_sql(tree, leaf)


    # user could pass 2 values for a column views >= 1000, <=5000.
    # build a query for col_type == 'number'
    parts, params = [], []
    #iterate over each search term.
    for v in values:
        # get the operation and int for each value. ">=1000" -> [">=", "1000"]
        arithmetic_operation, column_value = OPERATOR_PATTERN.match(v).groups()
        # build sql query
        parts.append(f'"{column}" {arithmetic_operation or "="} CAST(? AS {col_type})') # turn  ? string into int. only timestamp and number is passed here
        params.append(column_value.strip()) # remove leading and trailing whitespace in column_value
    return f"(" + " AND ". join(parts) + ")", params


# return (sql, params) for the FROM part of a query that reads from parquet files
def build_from_clause(source):
    if not isinstance(source, JoinSource):
        return "read_parquet(?)", [source]
    # duckdb only downloads the columns that are used, so this reads video_id and the missing columns
    # from hugging face and matches them to the cached posts
    missing_cols = ", ".join(f'remote."{c}"' for c in source.missing)
    from_clause = f"""(
            SELECT cached.*, {missing_cols}
            FROM read_parquet(?) AS cached
            LEFT JOIN read_parquet(?) AS remote USING (video_id)
        )"""
    return from_clause, [source.local_path, source.hf_path]


def search_tables(source, is_filtered, keywords, select, limit=None):
    conditions = []
    params = []
    #get all conditions to pass into sql query
    for column, values in keywords.items():
        sql_statement, param = build_sql_filter_condition(column, values)
        conditions.append(sql_statement)
        params.extend(param)

    # if the file is not filtered yet (remote path)
    if not is_filtered:
        conditions.insert(0, "caption != '' AND len(hashtags) > 0" )

    where = " AND ".join(conditions) if conditions else "true"
    cols = ", ".join(f'"{c}"' for c in select)
    # limits the number of matching queries found
    limit_clause = f"LIMIT {int(limit)}" if limit is not None else ""

    # close the connection after the search, because windows can't delete or replace a file that is still open
    with duckdb.connect() as con:
        #check passed source type
        if isinstance(source, pa.Table):
            # use in memory table as source for duckdb view
            con.register("src", source)
            from_clause = "src"
        else:
            # use parquet files as source for duckdb
            from_clause, from_params = build_from_clause(source)
            params = from_params + params

        query = f"""
            SELECT {cols}
            FROM {from_clause}
            WHERE {where}
            {limit_clause}
        """
        return con.sql(query, params=params).to_arrow_table()


# CSV has no list type, so write each list as a JSON array, e.g. ["cat","funny"]
def _lists_to_json(table: pa.Table) -> pa.Table:
    for i, field in enumerate(table.schema):
        if pa.types.is_list(field.type):
            values = [None if v is None else json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                      for v in table.column(i).to_pylist()]
            table = table.set_column(i, field.name, pa.array(values, pa.string()))
    return table


# return a table as the contents of a parquet or csv file, for downloads in the web app.
# the csv is not compressed, so it can be opened directly in excel
def table_to_bytes(table: pa.Table, output_type) -> bytes:
    buf = io.BytesIO()
    if output_type == "parquet":
        pq.write_table(table, buf, compression="zstd", compression_level=get_settings().compression.compression_level)
    else:
        csv.write_csv(_lists_to_json(table), buf)
    return buf.getvalue()


def save_arrow_table_to_disk(table:pa.Table,save_path, output_type):
    # get zstd compression level from config, default is level 9/22
    level = get_settings().compression.compression_level
    if output_type == "parquet":
        pq.write_table(table, f"{save_path}", compression="zstd", compression_level=level)
    else:
        cctx = zstd.ZstdCompressor(level=level)
        with open(save_path, "wb") as f:
            with cctx.stream_writer(f) as out:
                csv.write_csv(_lists_to_json(table), out)