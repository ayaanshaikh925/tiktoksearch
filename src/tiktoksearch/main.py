from datetime import datetime
from tqdm import tqdm
from input_validation import *
from constants import *
from hf_validation import *
from parquet_sql import *
from utils import *

logger = logging.getLogger(__name__)

# create cache folder if it doesn't exist. Files are written to cache folder during runtime if file size <= max_bytes
# by default, max_bytes is 500 MB
CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
start_file_index = 10
end_file_index = 15
# load config and parquet file size values
parquet_sizes = load_json(SIZES_PATH)
#default max local parquet file is 500 MB



if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filename=ROOT_DIR / "logs" / "app.log",
    )
    # sanity check
    # 1) check network connection to huggingface repo
    # 2) check schema validation for column checks
    fs = get_hf_system()
    schema_validation()
    start_time = datetime.now()
    logging.info(start_time)
    input_validation()
    keywords = parse_args()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    with tqdm(range(start_file_index,end_file_index), desc="Months", unit=" month") as bar:
        for i in bar:
            month = Path(files[i]).stem
            # progress bar for source fetch
            bar.set_postfix_str(f"loading {month}")
            source, is_filtered = get_parquet_file(files[i], keywords, parquet_sizes)

            # progress bar for source filter
            bar.set_postfix_str(f"searching {month}")
            table = search_tables(source, is_filtered, keywords)
            tables.append(table)

            bar.set_postfix_str(f"{month}: {table.num_rows} rows")

    new_table = pa.concat_tables(tables)
    end_time = datetime.now()
    total_time = end_time-start_time
    print(f"{new_table.num_rows} results found")
    print(f"Total time = {total_time.total_seconds()}")

    start_month = Path(files[start_file_index]).stem
    end_month = Path(files[end_file_index-1]).stem
    save_path = OUTPUT_DIR / parquet_save_name(keywords, start_month, end_month)
    save_arrow_table_to_disk(new_table, save_path)


