import duckdb
import io
import json
import zstandard as zstd
import pyarrow.parquet as pq
import pyarrow.csv as csv
import pyarrow as pa
import os

from .utils import get_parquet_name, find_compatible_cache, check_for_temp_file, write_json, get_column_schema, get_type, remove_redundant_cache
from .constants import CACHE_DIR, SIZES_PATH, OPERATOR_PATTERN
from .boolean_search import tokenize, Parser ,to_sql
from .settings import get_settings

settings = get_settings()
column_types = get_column_schema()

def build_filtered_table(hf_path: str):
    cols = ", ".join(f'"{c}"' for c in settings.save_columns)
    query = f"""
        SELECT {cols}
        FROM read_parquet(?)
        WHERE caption != '' AND len(hashtags) > 0
    """
    return duckdb.sql(query, params=[hf_path]).to_arrow_table()

# parquet file selection logic
def get_parquet_file(file_path, keywords, parquet_sizes):
    # return (source, is_filtered). source will be used by duckdb.
    # source can be either remote hf_path, local parquet file or pyarrow table
    max_bytes = settings.cache.max_local_parquet_byte_size
    hf_path = f"hf://{file_path}"
    key = get_parquet_name(file_path)
    cached_parquet_path = CACHE_DIR / f"{key}.parquet"

    # search for parquet files that contain both columns that need to be searched and saved
    needed_columns = set(keywords) | set(settings.save_columns)

    local_parquet_path = find_compatible_cache(file_path, needed_columns)
    if local_parquet_path is not None:
        # compatible parquet file found in cache folder
        return local_parquet_path, True

    # check to see if all search columns are within output columns. Only want to build table if we can use it later.
    if not set(keywords) <= set(settings.save_columns):
        return hf_path, False


    file_size = parquet_sizes.get(key, None)
    # check to see if filtered file_size for this month has already been calculated.
    # if file_size exists and is greater than user defined max_bytes, then return hf_path and stream parquet.
    if file_size is not None and file_size > max_bytes:
        return hf_path, False

    # month has a tmp file, means program crashed while trying to save parquet to disk. Don't try again
    if check_for_temp_file(file_path):
        return hf_path, False

    # no parquet file size for this month has been calculated. Build a parquet file in memory from filtered table
    # and save to disk if built file is less than max_bytes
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
    con = duckdb.connect()

    #check passed source type
    if isinstance(source, pa.Table):
        # use in memory table as source for duckdb view
        con.register("src", source)
        from_clause = "src"
    else:
        # use parquet file as source for duckdb
        from_clause = "read_parquet(?)"
        params.insert(0,source)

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


def save_arrow_table_to_disk(table:pa.Table,save_path, output_type):
    # get zstd compression level from config, default is level 9/22
    level = settings.compression.compression_level
    if output_type == "parquet":
        pq.write_table(table, f"{save_path}", compression="zstd", compression_level=level)
    else:
        cctx = zstd.ZstdCompressor(level=level)
        with open(save_path, "wb") as f:
            with cctx.stream_writer(f) as out:
                csv.write_csv(_lists_to_json(table), out)