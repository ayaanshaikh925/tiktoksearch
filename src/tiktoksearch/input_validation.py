import argparse
import sys
import logging
import importlib.util

from .utils import get_column_schema, load_json, get_type
from .constants import *


logger = logging.getLogger(__name__)
#only user defined columns are saved to save space, by default all columns are saved
column_types = get_column_schema()
# load config and parquet file size values
#default max local parquet file is 500 MB
config = load_json(CONFIG_PATH)
parquet_sizes = load_json(SIZES_PATH)
save_columns:list = config.get("cached_columns", config["default_columns"])
output_columns:dict= config.get("output_columns", save_columns)

# validate  YYYY-MM is in correct from
def month_type(s):
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", s):
        raise argparse.ArgumentTypeError(f"'{s}' is not a month in YYYY-MM form")
    return s

# validate that int is positive
def positive_int(s):
    n = int(s)  # int("abc") raises ValueError, which argparse reports for us
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n

def parse_args():
    parser =  argparse.ArgumentParser(
        description="Search TikTok post metadata",
        epilog='Example: python main.py --caption "programming AND (python OR java)" --views ">=1000"',
        allow_abbrev=False
    )
    # create flag for every column in schema.json
    for col, col_type in column_types.items():
        parser.add_argument(
            f"--{col}",
            action="append",
            metavar="QUERY", # will use col as placeholder for help string
            help=f"Filter for column: {col}. (type {col_type})"
        )
    # additional cli arguments
    parser.add_argument("--start", type=month_type, metavar="YYYY-MM",
                        default=config.get("start_month", "2014-07"),
                        help="First month to search. Default 2014-07.")
    parser.add_argument("--months", type=positive_int,
                        default=config.get("months", 3),
                        help="Number of months to search. Default 3.")

    # nargs + allows user to pass multiple columns e.g. --select video_id caption
    parser.add_argument("--select", nargs="+", metavar="COLUMN",
                        default=output_columns,
                        help="Columns to save. Must be cached columns.")
    parser.add_argument("--limit", type=positive_int,
                        default=config.get("limit", 10000),
                        help="Maximum rows to save. Default 10,000.")
    parser.add_argument("--output", help="Output file name (no folders).")
    parser.add_argument("--output_type", choices=["parquet", "csv"],
                        default=config.get("output_type", "parquet"),
                        help="Output file type. Default parquet.")

    # semantic ranking, runs on the rows that survive the filters above
    parser.add_argument("--semantic_query", action="store_true",
                        help="Rank the filtered rows by meaning.")
    parser.add_argument("--query", help="Text to search for by meaning.")
    parser.add_argument("--top", type=positive_int, default=10,
                        help="Number of ranked rows to save. Default 10.")
    parser.add_argument("--model", default=config.get("embedding_model", DEFAULT_MODEL),
                        help=f"Hugging Face embedding model. Default {DEFAULT_MODEL}.")
    parser.add_argument("--open", action="store_true",
                        help="open the top semantic matches in the browser")

    # parse args
    args = parser.parse_args()
    keywords = {}
    for col, col_type in column_types.items():
        values = getattr(args, col)
        if values is None: # if col has no passed args
            continue
        # validate non int type columns.
        # if col_type is "text" or "list" only 1 cli flag can be used
        sql_type = get_type(col_type)
        if (sql_type in ("text", "list")) and len(values) > 1:
            logger.error(f"--{col} takes one query; combine terms with AND / OR. type({sql_type}")
            sys.exit(1)
        keywords[col] = values

    #check for unknown cols in "select" argument
    unknown = [c for c in args.select if c not in column_types]
    if unknown:
        parser.error(f"--select: unknown column(s) {unknown}")
    not_cached = [c for c in args.select if c not in save_columns]
    if not_cached:
        parser.error(f"--select: {not_cached} are not in cached_columns in config.json")

    # fail now, not after minutes of filtering
    if args.semantic_query:
        if not args.query or not args.query.strip():
            # check if semantic search query is missing
            parser.error("--semantic_query needs --query \"some text\"")
        # check if any columns required for semantic search are missing
        missing = [c for c in ("caption", "hashtags", "video_id") if c not in args.select]
        if missing:
            parser.error(f"--semantic_query needs {missing} in --select")
        if importlib.util.find_spec("sentence_transformers") is None:
            parser.error('semantic search is not installed: pip install -e ".[semantic]"')
    elif args.query:
        parser.error("--query only works together with --semantic_query")
    if args.open and not args.semantic_query:
        parser.error("--open only works together with --semantic_query")

    return args, keywords

# validate column spelling
def check_columns():
    for c in save_columns:
        if not re.fullmatch(r"\w+", c):
            logger.error("invalid save column spelling or format in config file \n Exiting...")
            sys.exit(1)
    for c in output_columns:
        if not re.fullmatch(r"\w+", c):
            logger.error("invalid save column spelling or format in config file \n Exiting...")
            sys.exit(1)