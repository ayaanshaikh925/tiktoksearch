import os
import duckdb
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa
from huggingface_hub import HfFileSystem
import sys
import json

#create cache directory if it doesn't exist
os.makedirs("cache", exist_ok=True)
folder = "datasets/datasocial/tiktok-5.6B-videos/data"
start_file_index = 10
end_file_index = 15
initial_filter = (pc.field("caption") != "") & (pc.list_value_length(pc.field("hashtags")) > 0)
column_types = {"caption": "string", "hashtags": "list"}
keywords = {}

# get config file values
config_path = Path(__file__).parent / "config.json"
with config_path.open("r", encoding="utf-8") as f:
    config = json.load(f)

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

def parse_args():
    for i in range(1,len(sys.argv), 2):
        if sys.argv[i] in column_types and sys.argv[i+1] not in column_types:
            keywords[sys.argv[i]] = sys.argv[i+1].split(",")

def input_validation():
    validate_args()
    validate_arg_values()
    parse_args()

def write_table_to_parquet(table, file_path, file_size):
    # check if non-empty caption and hashtag parquet is less than max size for
    if file_size <= config.get("max_local_parquet_byte_size", 500 * (1024**2)):
        # filename in format -> 2020-08.parquet
        filename = Path(file_path).name
        # save nonempty caption and hashtag parquet to cache directory
        pq.write_table(table, f"cache/{filename}")

#check if nonempty caption and hashtag parquet exists in cache.
def get_parquet_file(file_path, **kwargs):
    # filename in format -> 2020-08.parquet
    filename = Path(file_path).name
    parquet_path = f"cache/{filename}"
    # check if file in cache already
    if os.path.exists(parquet_path):
        table =  pq.read_table(parquet_path)
    else:
        file_size = kwargs.get("file_size", None)
        table = get_first_table(file_path, initial_filter)
        if file_size:
            write_table_to_parquet(table, file_path, file_size)
    return table



def create_filters(table):
    mask = None
    filters = [0] * len(keywords)
    for i, (column,column_values) in enumerate(keywords.items()):
        col = table[column]
        if column_types[column] == "string":
            table_filter = pc.match_substring(col, column_values[0])
            for i in range(1,len(column_values)):
                table_filter =  pc.or_(table_filter, pc.match_substring(col, column_values[i]))
            filters[i] = table_filter

        if column_types[column] == "list":


    return mask

def get_first_table(path, table_filter):
    fs = HfFileSystem()
    #filter = (pc.field("caption") != "") & (pc.list_value_length(pc.field("hashtags")) > 0)
    table = pq.read_table(path, filesystem=fs, filters=table_filter)
    return table

def filter_by_keyword(table,table_filter):
    #filter2 = pc.match_substring(table["caption"], "foryou")
    table2 = table.filter(table_filter)
    return table2

if __name__ == '__main__':
    input_validation()
    fs = HfFileSystem()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    for i in range(start_file_index,end_file_index):
        file_size = fs.size(files[i])
        table = get_first_table(files[i], initial_filter)
        # filter2 = pc.match_substring(table[filter_column_name], caption_keyword)
        filter2= create_filters(table)
        table2 = filter_by_keyword(table, filter2)
        tables.append(table2)
        print(table2.num_rows)

    new_table = pa.concat_tables(tables)
    print(new_table.num_rows)

