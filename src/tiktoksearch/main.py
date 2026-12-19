from datetime import datetime
from tqdm import tqdm
import logging

from .input_validation import *
from .constants import *
from .hf_validation import *
from .parquet_sql import *
from .utils import *
from .semantic_search import *

logger = logging.getLogger(__name__)
log_level = logging.ERROR

def main():
    # create cache, output, and logs folders if it doesn't exist.
    # Files are written to cache folder during runtime if file size <= max_bytes
    # by default, max_bytes is 500 MB
    CACHE_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=(
        # output to both console and log file
        logging.FileHandler(ROOT_DIR / "logs" / "app.log"),
        logging.StreamHandler(sys.stdout)
        )
    )

    args, keywords = parse_args()
    check_columns()

    fs = get_hf_system()
    schema_validation()
    start_time = datetime.now()


    files = get_months(fs.glob(f"{folder}/*.parquet"),args.start,args.months)
    tables, total, last_month  = [], 0, args.start
    with tqdm(range(0, len(files)), desc="Months", unit=" month") as bar:
        for i in bar:
            month = Path(files[i]).stem
            # progress bar for source fetch
            bar.set_postfix_str(f"loading {month}")
            source, is_filtered = get_parquet_file(files[i], keywords, parquet_sizes)

            # progress bar for source filter
            bar.set_postfix_str(f"searching {month}")
            limit_left = args.limit - total
            table = search_tables(source, is_filtered, keywords, args.select, limit=limit_left)
            # delete unfiltered source table after we finish filtering source to save memory
            del source
            tables.append(table)

            total += table.num_rows
            last_month = month
            bar.set_postfix_str(f"{month}: {table.num_rows} rows")

            #check if processed months are over the limit set by user
            if total >= args.limit:
                break

    new_table = pa.concat_tables(tables)
    end_time = datetime.now()
    total_time = end_time-start_time
    print(f"{new_table.num_rows} results found, total time = {total_time.total_seconds()}")

    # second stage: rank the filtered rows by meaning
    if args.semantic_query:
        new_table = semantic_search(new_table, args.query, args.top, args.model)
        for row in new_table.to_pylist():
            print(f"{row['score']:.3f}  {row['caption']}  {row['hashtags']}")


    # save output
    filename = args.output or parquet_save_name(keywords, args.start, last_month)
    save_path = resolve_output_path(filename, args.output_type)
    save_arrow_table_to_disk(new_table, save_path, args.output_type)
    print(f"Results saved to {save_path}")


if __name__ == '__main__':
    main()