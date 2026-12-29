from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from .parquet_sql import get_parquet_file, plan_month, search_tables
from .semantic_search import get_embeddings, semantic_search
from .settings import get_settings
# This module runs a search from start to finish. It is used by both the command line (main.py) and the web app

@dataclass(frozen=True)
class SearchResult:
    table: pa.Table
    # (month, number of rows) for each searched month, in the same order as the rows in table
    # e.g. [("2020-01", 80), ("2020-02", 20)]
    months: list[tuple[str, int]]

# used when the caller doesn't want progress updates
def _no_progress(months_done, message):
    pass

# search each month until limit rows are found.
# on_progress(months_done, message) is called before each step, so the caller can show a progress bar
def run_search(files, keywords, select, limit, parquet_sizes, on_progress=_no_progress) -> SearchResult:
    tables, months, total = [], [], 0
    for i, file in enumerate(files):
        month = Path(file).stem
        on_progress(i, f"loading {month}")
        source, is_filtered = get_parquet_file(file, keywords, parquet_sizes, select)

        on_progress(i, f"searching {month}")
        table = search_tables(source, is_filtered, keywords, select, limit=limit - total)
        # delete unfiltered source table after we finish filtering source to save memory
        del source

        tables.append(table)
        months.append((month, table.num_rows))
        total += table.num_rows
        on_progress(i + 1, f"{month}: {table.num_rows} rows")

        #check if processed months are over the limit set by user
        if total >= limit:
            break

    return SearchResult(pa.concat_tables(tables), months)

# rank the results of a search by meaning and return the best top rows, with a score column.
# the table in result needs the caption and video_id columns
def rank_results(result: SearchResult, query, model, top, on_progress=_no_progress) -> pa.Table:
    vec_parts, start = [], 0
    for i, (month, row_count) in enumerate(result.months):
        # embeddings are saved per month, so take out the rows of one month at a time
        month_table = result.table.slice(start, row_count)
        start += row_count
        if row_count:
            on_progress(i, f"embedding {month}")
            vec_parts.append(get_embeddings(month_table, month, model))

    # nothing to rank
    if not vec_parts:
        return result.table
    on_progress(len(result.months), "ranking")
    # vec_parts is in the same order as the months, so each vector lines up with its row in the table
    return semantic_search(result.table, np.vstack(vec_parts), query, model, top)

# get the needed columns that would have to be downloaded, but the user hasn't chosen whether to save them yet.
# needed_columns is every column that is searched or selected
def undecided_columns(files, needed_columns, parquet_sizes) -> list[str]:
    settings = get_settings()
    decided = set(settings.save_columns) | set(settings.cache.never_cache_columns)
    undecided = set()
    for file in files:
        undecided |= set(plan_month(file, needed_columns, parquet_sizes).missing) - decided
    return sorted(undecided)
