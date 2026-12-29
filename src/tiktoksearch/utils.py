import hashlib
import json
import re
import pyarrow.parquet as pq
from pathlib import Path
import webbrowser
import time

from .constants import SCHEMA_PATH, CACHE_DIR, EMBEDDING_DIR, OUTPUT_DIR, LOGS_DIR, TIKTOK_URL


# create cache, output, embeddings and logs folders if they don't exist.
def create_folders():
    for path in (CACHE_DIR, OUTPUT_DIR, LOGS_DIR, EMBEDDING_DIR):
        path.mkdir(exist_ok=True, parents=True)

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

def get_type(schema_type:str):
    if schema_type.endswith("[]"):
        return "list"
    if schema_type == "VARCHAR":
        return "text"
    if schema_type.startswith("TIMESTAMP"):
        return "time"
    return "number"

def check_for_temp_file(file_path: Path):
    # check for tmp files in cache directory
    file_name = Path(file_path).stem
    return list(CACHE_DIR.glob(f"{file_name}*.tmp"))

#build parquet file name, needs to be rebuilt for different column save selections
# columns is the list of columns in the file. uses the cached_columns setting if it is not passed
def get_parquet_name(file_path, columns=None):
    from .settings import get_settings
    settings = get_settings()
    if columns is None:
        columns = settings.save_columns
    cols = ""
    file_name = Path(file_path).stem
    # compare as sets, because the order of the columns doesn't matter
    if set(columns) != set(settings.default_columns):
        cols = "_".join(sorted(columns))
    # windows file names can't be longer than 255 characters. use a short hash if there are too many columns.
    # this is safe because cached files are found by the columns inside them, not by their name
    if len(cols) > 200:
        cols = f"{len(columns)}cols_{hashlib.sha1(cols.encode()).hexdigest()[:12]}"
    # return string in format 2020-09_column1_column2.
    if cols != "":
        return f"{file_name}__{cols}"
    else:
        #return filename 2020-09 if all columns selected (default behavior)
        return file_name

def find_compatible_cache(file_path, needed_columns):
    file_name = Path(file_path).stem
    matches = []
    for file in CACHE_DIR.glob(f"{file_name}*.parquet"):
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
        # return as posix path so hf path does not get converted into windows path if user os is windows
        return smallest.as_posix()

# find the cached file for this month that is missing the fewest of the needed columns.
# returns (path, missing columns), or (None, []) if no file can be used
def find_partial_cache(file_path, needed_columns):
    file_name = Path(file_path).stem
    matches = []
    for file in CACHE_DIR.glob(f"{file_name}*.parquet"):
        columns = set(pq.read_schema(file).names)
        # video_id is needed to match downloaded values to the posts in this file
        if "video_id" not in columns:
            continue
        missing = sorted(set(needed_columns) - columns)
        matches.append((len(missing), file.stat().st_size, file, missing))

    if not matches:
        return None, []
    # fewest missing columns first, then the smallest file
    _, _, best_file, missing = min(matches, key=lambda m: m[:2])
    return best_file.as_posix(), missing

def parquet_save_name(keywords:dict, start_month, end_month):
    save_string = f"{start_month}__{end_month}_"
    for column, search_terms in keywords.items():
        save_string += f"{column}_" + "_".join(search_terms) + "_"
    # replaces unsafe characters in filename.
    save_string = re.sub(r"[^\w\-]+", "_", save_string)
    # keep file under os filename char length limit
    return save_string[:150]

# make sure correct output file has correct suffix.
def resolve_output_path(name, output_type):
    name = Path(name).name
    suffix = ".parquet" if output_type == "parquet" else ".csv.zst"
    # drops any folders, so "../../x" can't escape OUTPUT_DIR
    name = Path(name).name
    for s in (".parquet", ".csv.zst"):
        if name.endswith(s):
            name = name[: -len(s)]
    return OUTPUT_DIR / f"{name}{suffix}"

# delete cached files that are contained in newly written cache file.
def remove_redundant_cache(file_path, new_path, new_columns):
    file_name = Path(file_path).stem
    new_columns = set(new_columns)
    for old in CACHE_DIR.glob(f"{file_name}__*.parquet"):
        if old == Path(new_path):
            # skip over the newly written file. only checking older cached parquets
            continue
        old_columns = set(pq.read_schema(old).names)
        if old_columns <= new_columns:
            # delete parquet that are subset of parquet stored at new_path
            try:
                old.unlink()
            except PermissionError:
                # windows can't delete a file that another search is still reading. keeping it does no harm
                pass

def get_months(files, start_month, months):
    # search through files list and find the start file name
    for i,file in enumerate(files):
        if Path(file).stem == start_month:
            # return the sublist of months [start_month:start_month+months]
            return files[i:i+months]
    # invalid start month, raise error
    raise SystemExit(
        f"Invalid start month: {start_month}. Choose a start month between {Path(files[0])} and {Path(files[-1])}"
    )

# opens all posts using a pyarrow table that contains 'video_id' column
def open_posts(table):
    new_table = table.to_pylist()
    video_ids = [row["video_id"] for row in new_table]
    for vid_id in video_ids:
        webbrowser.open_new(f"{TIKTOK_URL}/{vid_id}")
        time.sleep(0.5)