# TikTok Metadata Search

A command-line tool that searches the [datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos) dataset on Hugging Face without downloading the whole thing. The dataset holds metadata (captions, hashtags, view counts, and so on) for billions of TikTok posts, stored as one [Parquet](https://parquet.apache.org/) file per month.

## Features

- **Boolean search** with `AND`, `OR`, `NOT`, parentheses, and quoted phrases, using a hand-written recursive descent parser
- **Filters for every column** in the dataset, including numeric and date comparisons
- **Remote querying** with DuckDB, reading files directly from Hugging Face
- **Local caching** of selected columns, so repeat searches can skip the download
- **Parquet or CSV output**, compressed with Zstandard
- **Parameterized queries**, so search terms are never pasted into the SQL text

## Installation

Requires Python 3 and an internet connection.

```bash
pip install duckdb pyarrow huggingface_hub tqdm zstandard
```

## Quick start

Run from the project root:

```bash
python src/tiktoksearch/main.py --caption "programming AND (python OR java)" --start 2020-01 --months 2 --limit 1000
```

This searches January and February 2020 and saves up to 1,000 matching video IDs to the `output/` folder. A video can be opened at `https://www.tiktok.com/@_/video/<video_id>`.

To see every available flag:

```bash
python src/tiktoksearch/main.py --help
```

## Writing queries

Every column has a flag with the same name, such as `--caption`, `--views`, or `--country`. When you filter on several columns, a post must match all of them.

### Text and list columns

| Query | Matches |
|---|---|
| `cat AND dog` | both terms |
| `cat dog` | same as above (`AND` is implied) |
| `cat OR dog` | either term |
| `cat AND NOT dog` | `cat` without `dog` |
| `(cat OR dog) AND funny` | grouped expression |
| `'"golden retriever"'` | an exact phrase |

- Operators must be uppercase. Lowercase `and`, `or`, and `not` are searched as words.
- `NOT` binds tightest, then `AND`, then `OR`.
- Use one flag per text or list column, and combine terms inside it.
- **Text columns** (such as `caption`) match substrings and ignore case, so `cat` also matches `Category`.
- **List columns** (such as `hashtags`) match whole items and are case-sensitive.
- The phrase example uses Bash quoting. Other shells may need different escaping.

### Number and date columns

Use `=`, `!=`, `>`, `>=`, `<`, or `<=`. With no operator, `=` is assumed. Repeat a flag to set a range:

```bash
python src/tiktoksearch/main.py --views ">=10000" --views "<=50000"
python src/tiktoksearch/main.py --posted_at ">=2020-01-15" --start 2020-01 --months 1
```

Keep the quotation marks, or your shell will treat `>` and `<` as file redirection.

`--start` and `--months` choose which monthly files are read. `--posted_at` filters the posts inside those files.

## Options

| Option | Description | Default in `config.json` |
|---|---|---|
| `--start YYYY-MM` | first month to search | `2018-07` |
| `--months N` | number of monthly files to search | `3` |
| `--limit N` | maximum rows to save | `1000000` |
| `--select COL ...` | columns to save (must be cached columns) | `video_id` |
| `--output NAME` | output file name | built from the months and query |
| `--output_type` | `parquet` or `csv` (saved as `.csv.zst`) | `parquet` |

## Configuration

Defaults live in `src/tiktoksearch/config.json`.

| Key | Meaning |
|---|---|
| `cached_columns` | columns stored in the local cache; if omitted, all columns |
| `output_columns` | default for `--select` |
| `max_local_parquet_byte_size` | largest cache file to save per month, in bytes (500,000,000) |
| `start_month`, `months`, `limit`, `output_type` | defaults for the matching flags |
| `compression_level` | Zstandard level for cache and output files |
| `default_columns` | the full column list; normally left unchanged |

## How it works

1. The query text is split into tokens and parsed into a tree.
2. The tree is converted into a SQL condition with placeholders for the search terms.
3. For each month, the tool looks for a local cache file that has the needed columns.
4. If there is none, it either builds a filtered copy of the month (when all searched columns are cached columns) or queries the remote file directly.
5. DuckDB runs the search month by month, stopping early once `--limit` is reached.
6. The combined results are written to `output/`.

The first search of a month can be slow because data has to come over the network.

**Note:** posts with an empty caption or no hashtags are always excluded.

## Project structure

```
src/tiktoksearch/
├── main.py               # entry point and month-by-month loop
├── input_validation.py   # command-line arguments and config checks
├── boolean_search.py     # tokenizer, parser, SQL generation
├── parquet_sql.py        # caching, querying, saving results
├── hf_validation.py      # Hugging Face connection and schema checks
├── utils.py              # file and cache helpers
├── constants.py          # paths and shared constants
├── config.json           # user settings
├── schema.json           # dataset column names and types
└── parquet_sizes.json    # recorded cache sizes (updated at runtime)
```

The `cache/`, `output/`, and `logs/` folders are created in the project root on the first run.

## Data and license

The data comes from [datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos), released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use). It was collected by a third party, not provided by TikTok. This project is not affiliated with TikTok or DataSocial.