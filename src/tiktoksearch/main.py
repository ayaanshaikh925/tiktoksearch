import os
import re
import io

import duckdb
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
from huggingface_hub import HfFileSystem, save_torch_state_dict
import sys
import json

ROOT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)
SIZES_PATH = Path(__file__).parent / "parquet_sizes.json"
CONFIG_PATH = Path(__file__).parent / "config.json"
SCHEMA_PATH = Path(__file__).parent / "schema.json"

folder = "datasets/datasocial/tiktok-5.6B-videos/data"
start_file_index = 10
end_file_index = 15
column_types = {"caption": "string", "hashtags": "list"}
keywords = {}


def load_json(path: Path):
    if path.exists():
        with path.open("r") as f:
            return json.load(f)
    #return empty dict if json doesn't exist
    return {}

def write_json(file_path, data: dict):
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)


# load config and parquet file size values
config, parquet_sizes = load_json(CONFIG_PATH), load_json(SIZES_PATH)
#default max local parquet file is 500 MB
max_bytes = config.get("max_local_parquet_byte_size", 500 * (1024**2))
#only user defined columns are saved to save space, by default all columns are saved
save_columns = config.get("columns", config["default_columns"])
output_columns = config.get("output_columns", save_columns)


def validate_args():
    # check that passed columns are valid columns in parquet file.
    for i in range(1,len(sys.argv), 2):
        if sys.argv[i] not in column_types:
            print(f"Invalid Column: {sys.argv[i]}")
            sys.exit()

def validate_arg_values():
    for i in range(2,len(sys.argv), 2):
        # make sure that filter keyword is not a column value
        if sys.argv[i] in column_types:
            print(f"Invalid args values: {sys.argv[i]}")
            sys.exit()

def parse_args():
    for i in range(1,len(sys.argv), 2):
        if sys.argv[i] in column_types and sys.argv[i+1] not in column_types:
            keywords[sys.argv[i]] = sys.argv[i+1].split(",")

def input_validation():
    validate_args()
    validate_arg_values()
    parse_args()
    check_columns()

def check_columns():
    for c in save_columns:
        if not re.fullmatch(r"\w+", c):
            print("invalid save column spelling or format in config file")
            sys.exit()
    for c in output_columns:
        if not re.fullmatch(r"\w+", c):
            print("invalid output column spelling or format in config file")
            sys.exit()

#build parquet file name, needs to be rebuilt for different column save selections
def get_parquet_name(file_path):
    cols = ""
    file_name = Path(file_path).stem
    if save_columns != config.get("default_columns"):
        cols = "_".join(sorted(save_columns))
    # return string in format 2020-09_column1_column2.
    if cols != "":
        return f"{file_name}__{cols}"
    else:
        #return filename 2020-09 if all columns selected (default behavior)
        return file_name


def build_filtered_table(hf_path: str):
    cols = ", ".join(f'"{c}"' for c in save_columns)
    query = f"""
        SELECT {cols}
        FROM read_parquet(?)
        WHERE caption != '' AND len(hashtags) > 0
    """
    return duckdb.sql(query, params=[hf_path]).to_arrow_table()

def find_compatible_cache(file_path, needed_columns):
    file_name = Path(file_path).stem
    matches = []
    for file in CACHE_DIR.glob(f"{file_name}__*.parquet"):
        # column names of current parquet file in cache that matches file_path's month
        columns = set(pq.read_schema(file).names)
        #check if current parquet file is a superset of the file we need
        if set(needed_columns) <= set(columns):
            matches.append((file.stat().st_size, file))

    if not matches:
        return None
    else:
        # return smallest file size that can run our query
        return str(min(matches)[1])

# parquet file selection logic
def get_parquet_file(file_path):
    # return (source, is_filtered). source will be used by duckdb. source can be either remote hf_pth or pyarrow table
    hf_path = f"hf://{file_path}"
    key = get_parquet_name(file_path)
    cached_parquet_path = CACHE_DIR / f"{key}.parquet"

    # search for parquet files that contain both columns that need to be searched and saved
    needed_columns = set(keywords) | set(save_columns)

    local_parquet_path = find_compatible_cache(file_path, needed_columns)
    if local_parquet_path is not None:
        # compatible parquet file found in cache folder
        return local_parquet_path, True

    # check to see if all search columns are within output columns. Only want to build table if we can use it later.
    if not set(keywords) <= set(output_columns):
        return hf_path, False

    file_size = parquet_sizes.get(key, None)
    # check to see if filtered file_size for this month has already been calculated.
    # if file_size exists and is greater than user defined max_bytes, then return hf_path and stream parquet.
    if file_size is not None and file_size > max_bytes:
        return hf_path, False

    # no parquet file size for this month has been calculated. Build a parquet file in memory from filtered table
    # and save to disk if built file is less than max_bytes

    table = build_filtered_table(hf_path)
    # write parquet file to buffer in memory
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=config.get("compression_level",9))
    # get the size of built parquet file
    size = buf.getbuffer().nbytes

    # save built parquet file to json so month doesn't get computed again
    parquet_sizes[key] = size
    write_json(SIZES_PATH, parquet_sizes)

    # save to disk if size <= max_bytes
    if size <= max_bytes:
        # write to temp file incase program runs out of memory so cache check doesn't return unfinished parquet
        temp_path = cached_parquet_path.with_suffix(".tmp")
        with open(temp_path, "wb") as f:
            f.write(buf.getbuffer())
        # only name cached file .parquet if file completes.
        os.replace(temp_path, cached_parquet_path)

    del buf
    return table, True

def search_tables(source, is_filtered):
    conditions = []
    params = []
    #get all conditions to pass into sql query
    for column, values in keywords.items():
        if column_types[column] == "string":
            ors = " AND ".join(["contains(lower(caption), lower(?))"] * len(values))
            conditions.append(f"({ors})")
            params.extend(values)
        if column_types[column] == "list":
            conditions.append("list_has_any(hashtags, ?)")
            params.append(values)

    # if the file is not filtered yet (remote path)
    if not is_filtered:
        conditions.insert(0, "caption != '' AND len(hashtags) > 0" )

    where = " AND ".join(conditions) if conditions else "true"
    cols = ", ".join(output_columns)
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
    """
    return con.sql(query, params=params).to_arrow_table()


if __name__ == '__main__':
    input_validation()
    fs = HfFileSystem()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    for i in range(start_file_index,end_file_index):
        source, file_path = get_parquet_file(files[i])
        table = search_tables(source,file_path)
        tables.append(table)
        print(table.num_rows)

    new_table = pa.concat_tables(tables)
    print(new_table.num_rows)

