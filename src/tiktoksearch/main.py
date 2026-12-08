import os
import re
import io
import logging
from datetime import datetime, timedelta
import duckdb
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
from huggingface_hub import HfFileSystem
import sys
import json

from huggingface_hub.errors import HfHubHTTPError
logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="app.log",  # Omit this line to log to the console instead
)

# create cache folder if it doesn't exist. Files are written to cache folder during runtime if file size <= max_bytes
# by default, max_bytes is 500 MB
Path("cache").mkdir(exist_ok=True)
ROOT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)
SIZES_PATH = Path(__file__).parent / "parquet_sizes.json"
CONFIG_PATH = Path(__file__).parent / "config.json"
SCHEMA_PATH = Path(__file__).parent / "schema.json"
OPERATOR_PATTERN = re.compile(r"^(>=|<=|!=|>|<|=)?\s*(.+)$")
COLUMN_CAPTION = f"caption != '' AND len(hashtags) > 0"
repo_path = "datasets/datasocial/tiktok-5.6B-videos"
folder = "datasets/datasocial/tiktok-5.6B-videos/data"

start_file_index = 10
end_file_index = 15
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

def get_column_schema():
    rows = load_json(SCHEMA_PATH)
    return {row["column_name"]: row["column_type"] for row in rows}


# load config and parquet file size values
config, parquet_sizes = load_json(CONFIG_PATH), load_json(SIZES_PATH)
#default max local parquet file is 500 MB
max_bytes = config.get("max_local_parquet_byte_size", 500 * (1024**2))
#only user defined columns are saved to save space, by default all columns are saved
save_columns:list = config.get("saved_columns", config["default_columns"])
output_columns:dict= config.get("output_columns", save_columns)
column_types = get_column_schema()

def get_type(schema_type:str):
    if schema_type.endswith("[]"):
        return "list"
    if schema_type == "VARCHAR":
        return "text"
    if schema_type.startswith("TIMESTAMP"):
        return "time"
    return "number"

def validate_arg_count():
    # arguments have to come in pairs
    if (len(sys.argv) - 1) % 2 != 0:
        sys.exit("Each column needs a value. Usage: python main.py column value [column value ...] \n Exiting...")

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
            keywords[sys.argv[i]] = sys.argv[i+1].split(",")

def input_validation():
    validate_arg_count()
    validate_args()
    validate_arg_values()
    parse_args()
    check_columns()

def check_columns():
    for c in save_columns:
        if not re.fullmatch(r"\w+", c):
            sys.exit("invalid save column spelling or format in config file \n Exiting...")
    for c in output_columns:
        if not re.fullmatch(r"\w+", c):
            sys.exit("invalid save column spelling or format in config file \n Exiting...")

def check_for_temp_file(file_path: Path):
    # check for tmp files in cache directory
    file_name = Path(file_path).stem
    return list(CACHE_DIR.glob(f"{file_name}*.tmp"))

def get_hf_system():
    fs = HfFileSystem()
    try:
        fs.exists(repo_path)
    except FileNotFoundError:
        logging.error(f"Repo not found or requires authentication.")
        sys.exit(1)
    except HfHubHTTPError as e:
        logging.error(f"HTTP error occurred (e.g., 401 Unauthorized, 403 Forbidden): {e}")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Possible network issue or huggingface issue")
        sys.exit(1)
    else:
        return fs

def schema_validation():
    remote_path = f"hf://datasets/datasocial/tiktok-5.6B-videos/data/2015-05.parquet"
    schema = pq.read_schema(remote_path)
    for col in save_columns:
        try:
            field_name = schema.field(col).name
            print(field_name)
        except KeyError as e:
            sys.exit(f"{col} does not exist in schema")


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
        # return smallest file size that can run our query. only run min on file_size variable.
        smallest = min(matches, key= lambda m: m[0])[1]
        return smallest.as_posix()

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
    if not set(keywords) <= set(save_columns):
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
    pq.write_table(table, buf, compression="zstd", compression_level=config.get("compression_level",9))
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
    else:
        # buffer size was too big, delete empty tmp file.
        temp_path.unlink()

    del buf
    return table, True

def build_sql_filter_condition(column:str, values:list):
    # return (sql_query, params) for duckdb sql
    col_type = column_types[column]

    # build a query when col_type == 'text'
    if get_type(col_type) == "text":
        query = " AND ".join([f'contains(lower("{column}"), lower(?))'] * len(values))
        return f"({query})", values

    # build a query when col_type == 'list'
    if get_type(col_type) == "list":
        # use CAST to turn "123" into int:123 for hashtag id search, keeps value as string for regular hashtags.
        return f'list_has_any("{column}", CAST(? AS {col_type}))', [values]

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


def search_tables(source, is_filtered):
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
    # sanity check
    # 1) check network connection to huggingface repo
    # 2) check schema validation for column checks
    fs = get_hf_system()
    logging.info("File system is working")
    schema_validation()
    logging.info("Schema is validated")
    start_time = datetime.now()
    logging.info(start_time)
    input_validation()
    #fs = HfFileSystem()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    #print(schema.field("hashtags").name)
    for i in range(start_file_index,end_file_index):
        # source can be
        # 1) hf_path
        # 2) local cache
        # 3) in memory pyarrow table
        source, is_filtered = get_parquet_file(files[i])
        table = search_tables(source, is_filtered)
        tables.append(table)
        print(table.num_rows)

    new_table = pa.concat_tables(tables)
    end_time = datetime.now()
    total_time = end_time-start_time
    print(new_table.num_rows)
    print(f"Total time = {total_time.total_seconds()}")

