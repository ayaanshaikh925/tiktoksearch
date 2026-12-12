from datetime import datetime
from input_validation import *
from constants import *
from hf_validation import *
from parquet_sql import *

logger = logging.getLogger(__name__)

# create cache folder if it doesn't exist. Files are written to cache folder during runtime if file size <= max_bytes
# by default, max_bytes is 500 MB
CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
start_file_index = 10
end_file_index = 15
keywords = parse_args()
# load config and parquet file size values
config, parquet_sizes = load_json(CONFIG_PATH), load_json(SIZES_PATH)
#default max local parquet file is 500 MB
max_bytes = config.get("max_local_parquet_byte_size", 500 * (1024**2))



if __name__ == '__main__':
    logging.basicConfig(
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filename="app.log",
    )
    # sanity check
    # 1) check network connection to huggingface repo
    # 2) check schema validation for column checks
    fs = get_hf_system()
    schema_validation()
    start_time = datetime.now()
    logging.info(start_time)
    input_validation()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    for i in range(start_file_index,end_file_index):
        # source can be
        # 1) hf_path
        # 2) local cache
        # 3) in memory pyarrow table
        source, is_filtered = get_parquet_file(files[i], keywords, parquet_sizes)
        table = search_tables(source, is_filtered, keywords)
        tables.append(table)
        print(table.num_rows)

    new_table = pa.concat_tables(tables)
    print(new_table.slice(0,5))
    end_time = datetime.now()
    total_time = end_time-start_time
    print(new_table.num_rows)
    print(f"Total time = {total_time.total_seconds()}")

    start_month = Path(files[start_file_index]).stem
    end_month = Path(files[end_file_index]).stem
    save_path = OUTPUT_DIR / parquet_save_name(keywords, start_month, end_month)
    save_arrow_table_to_disk(new_table, save_path)


