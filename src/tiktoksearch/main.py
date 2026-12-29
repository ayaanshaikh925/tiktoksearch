from datetime import datetime
from tqdm import tqdm
import logging
import sys

from .constants import LOGS_DIR, folder
from .hf_validation import get_hf_system, schema_validation
from .input_validation import parse_args
from .parquet_sql import load_parquet_sizes, save_arrow_table_to_disk
from .search import rank_results, run_search, undecided_columns
from .settings import save_cache_choices
from .utils import create_folders, get_months, open_posts, parquet_save_name, resolve_output_path

logger = logging.getLogger(__name__)
log_level = logging.ERROR

# ask whether each downloaded column should be saved to the cache, and remember the answers in settings.toml
def ask_to_save_columns(columns):
    # no one can answer if the program is run from a script. the columns are downloaded but not saved
    if not columns or not sys.stdin.isatty():
        return
    choices = {}
    for column in columns:
        answer = input(f"'{column}' is not in your cache and will be downloaded. Save it for later searches? [y/n] ")
        choices[column] = answer.strip().lower() in ("y", "yes")
    save_cache_choices(choices)
    print("Saved your choice in settings.toml under [cache]")

def main():
    # create cache, output, embeddings and logs folders if it doesn't exist.
    # Files are written to cache folder during runtime if file size <= max_bytes
    # by default, max_bytes is 500 MB
    create_folders()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=(
        # output to both console and log file
        logging.FileHandler(LOGS_DIR / "app.log"),
        logging.StreamHandler(sys.stdout)
        )
    )

    args, keywords = parse_args()

    fs = get_hf_system()
    schema_validation()

    parquet_sizes = load_parquet_sizes()
    files = get_months(fs.glob(f"{folder}/*.parquet"),args.start,args.months)
    ask_to_save_columns(undecided_columns(files, set(keywords) | set(args.select), parquet_sizes))

    start_time = datetime.now()
    with tqdm(total=len(files), desc="Months", unit=" month") as bar:
        # move the progress bar to the number of finished months and show the current step
        def show_progress(months_done, message):
            bar.update(months_done - bar.n)
            bar.set_postfix_str(message)

        result = run_search(files, keywords, args.select, args.limit, parquet_sizes, show_progress)

    new_table = result.table
    end_time = datetime.now()
    total_time = end_time-start_time
    print(f"{new_table.num_rows} results found, total time = {total_time.total_seconds()}")


    if args.semantic_query and new_table.num_rows:
        # search the embeddings using the user's query, return top_k records.
        new_table = rank_results(result, args.query, args.model, args.top)
        # output the semantic query
        for row in new_table.to_pylist():
            print(f"{row['score']:.3f}  {row['caption']}  {row['hashtags']}")

        if args.open:
            # open top_k posts in browser
            open_posts(new_table)

    # save output
    last_month = result.months[-1][0]
    filename = args.output or parquet_save_name(keywords, args.start, last_month)
    save_path = resolve_output_path(filename, args.output_type)
    save_arrow_table_to_disk(new_table, save_path, args.output_type)
    print(f"Results saved to {save_path}")


if __name__ == '__main__':
    main()
