import argparse
import sys
import logging
import importlib.util

from .utils import get_column_schema, load_json, get_type
from .constants import *
from .settings import get_settings

logger = logging.getLogger(__name__)
column_types = get_column_schema()
parquet_sizes = load_json(SIZES_PATH)
settings = get_settings()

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
                        default=settings.search.start,
                        help="First month to search. Default 2014-07.")
    parser.add_argument("--months", type=positive_int,
                        default=settings.search.months,
                        help="Number of months to search. Default 3.")

    # nargs + allows user to pass multiple columns e.g. --select video_id caption
    parser.add_argument("--select", nargs="+", metavar="COLUMN",
                        default=settings.output_columns,
                        help="Columns to save. Must be cached columns.")
    parser.add_argument("--limit", type=positive_int,
                        default=settings.search.limit,
                        help="Maximum rows to save. Default 10,000.")
    parser.add_argument("--output", default=settings.search.output or None,
                        help="Output file name (no folders).")
    parser.add_argument("--output_type", choices=["parquet", "csv"],
                        default=settings.search.output_type,
                        help="Output file type. Default parquet.")

    # semantic ranking, runs on the rows that survive the filters above
    parser.add_argument("--semantic_query", action=argparse.BooleanOptionalAction,
                        default=settings.semantic.semantic_query,
                        help="Rank the filtered rows by meaning.")
    parser.add_argument("--query", help="Text to search for by meaning.",
                        default=settings.semantic.query or None)
    parser.add_argument("--top", type=positive_int,
                        default=settings.semantic.top,
                        help="Number of ranked rows to save. Default 10.")
    parser.add_argument("--model",
                        default=settings.semantic.model,
                        help=f"Hugging Face embedding model. Default is {settings.semantic.model}.")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="open the top semantic matches in the browser")

    # parse args
    args = parser.parse_args()
    keywords = dict(settings.filters)  # command line flags replace these below

    # validate semantic_query and query
    if args.semantic_query:
        if not args.query or not args.query.strip():   # case: --semantic_query --query ""
            # check if semantic search query is missing
            parser.error("--semantic_query needs --query \"some text\"")
        # check if any columns required for semantic search are missing
        missing = [c for c in ("caption", "hashtags", "video_id") if c not in args.select]
        if missing:
            parser.error(f"--semantic_query needs {missing} in --select")
        if importlib.util.find_spec("sentence_transformers") is None: # check if sentence_transformers is installed.
            parser.error('semantic search is not installed: pip install -e ".[semantic]"')
    else:
        # complain only if the query differs from the file's, so it must have been typed
        if args.query and args.query != settings.semantic.query:
            parser.error("--query only works together with --semantic_query") #case: no --semantic_query is passed but --query "cat" is passed.
        args.query = None    # semantic search is off, so ignore the file's query

    if args.open and not args.semantic_query:
        parser.error("--open only works together with --semantic_query") #case: no --semantic_qeuery but --open passed.
    if args.open is None:
        args.open = args.semantic_query and settings.semantic.open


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
    not_cached = [c for c in args.select if c not in settings.save_columns]
    if not_cached:
        parser.error(f"--select: {not_cached} are not in cached_columns in settings.toml")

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

