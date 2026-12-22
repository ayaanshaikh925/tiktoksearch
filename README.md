# TikTok Search

A command-line tool that searches the [datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos) dataset on Hugging Face without downloading the whole thing. The dataset holds metadata (captions, hashtags, view counts, and so on) for billions of TikTok posts, stored as one [Parquet](https://parquet.apache.org/) file per month. Parquet stores a table column by column, so a program can read only the columns it needs.

## Features

- **Boolean search** with `AND`, `OR`, `NOT`, parentheses, and quoted phrases, using a hand-written recursive descent parser
- **Filters for every column** in the dataset, including numeric and date comparisons
- **Remote querying** with DuckDB, reading files directly from Hugging Face
- **Local caching** of selected columns, so repeat searches can skip the download
- **Parquet or CSV output**, compressed with Zstandard
- **Parameterized queries**, so search terms are never pasted into the SQL text
- **Semantic ranking** by meaning

## Installation

Requires Python 3.11 or newer and an internet connection. From the project root:

```bash
git clone https://github.com/ayaanshaikh925/tiktoksearch
cd tiktoksearch
pip install -e .
```

Use the `-e` (editable) install. The program locates `cache/`, `output/`, and `logs/` relative to its source files.

## Quick start

```bash
tiktoksearch --caption "programming AND (python OR java)" --start 2020-01 --months 2 --limit 1000
```

This searches January and February 2020 and saves up to 1,000 matching posts to the `output/` folder, with their hashtags, caption, video ID, and language. A video can be opened at `https://tiktok.com/share/video/<video_id>`.

To see every available flag:

```bash
tiktoksearch --help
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
- **`language` and `country`** must match the whole value, ignoring case.
- **List columns** (such as `hashtags`) match whole items and are case-sensitive.
- The phrase example uses Bash quoting. Other shells may need different escaping.

### Number and date columns

Use `=`, `!=`, `>`, `>=`, `<`, or `<=`. With no operator, `=` is assumed. Repeat a flag to set a range:

```bash
tiktoksearch --views ">=10000" --views "<=50000"
tiktoksearch --posted_at ">=2020-01-15" --start 2020-01 --months 1
```

Keep the quotation marks, or your shell will treat `>` and `<` as file redirection.

`--start` and `--months` choose which monthly files are read. `--posted_at` filters the posts inside those files.

## Options

| Option | Description | Default in `config.json` |
|---|---|---|
| `--start YYYY-MM` | first month to search | `2018-07` |
| `--months N` | number of monthly files to search | `3` |
| `--limit N` | maximum rows to save | `1000000` |
| `--select COL ...` | columns to save (must be cached columns) | `hashtags caption video_id language` |
| `--output NAME` | output file name | built from the months and query |
| `--output_type` | `parquet` or `csv` (saved as `.csv.zst`) | `parquet` |

## Semantic search

Keyword search finds exact words. Semantic search compares meaning: a model turns each post and your query into a list of numbers (an *embedding*), and posts whose numbers are closest to the query's rank highest. It runs only on posts that passed the filters above.

```bash
pip install -e ".[semantic]"
tiktoksearch --caption cat --semantic_query --query "funny pets" --top 10
```

| Option | Description | Default |
|---|---|---|
| `--semantic_query` | turn on ranking by meaning | off |
| `--query TEXT` | what to rank against (required with the above) | none |
| `--top N` | number of ranked posts to keep | `10` |
| `--model NAME` | Hugging Face embedding model | `Qwen/Qwen3-Embedding-4B` |
| `--open` | open the top matches in your browser | off |

The default model is large and is downloaded on first use. A smaller one, such as `Qwen/Qwen3-Embedding-0.6B`, needs much less memory. The model runs on an NVIDIA GPU if PyTorch finds one, otherwise on the CPU. Embeddings are saved in `cache/embedding_cache/` for reuse.

## Configuration

Defaults are read from `src/tiktoksearch/config.json`. (`settings.toml` and `settings.py` are an unfinished replacement, so editing them has no effect.)

| Key | Meaning |
|---|---|
| `cached_columns` | columns stored in the local cache; if omitted, all columns |
| `output_columns` | default for `--select` |
| `max_local_parquet_byte_size` | largest cache file to save per month, in bytes (currently 1.5 GiB) |
| `start_month`, `months`, `limit`, `output_type` | defaults for the matching flags |
| `embedding_model` | default for `--model` (optional) |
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
src/
├── tiktoksearch/
│   ├── main.py               # entry point and month-by-month loop
│   ├── input_validation.py   # command-line arguments and config checks
│   ├── boolean_search.py     # tokenizer, parser, SQL generation
│   ├── parquet_sql.py        # caching, querying, saving results
│   ├── semantic_search.py    # embeddings and ranking
│   ├── hf_validation.py      # Hugging Face connection and schema checks
│   ├── utils.py              # file and cache helpers
│   ├── constants.py          # paths and shared constants
│   ├── config.json           # user settings
│   ├── schema.json           # dataset column names and types
│   ├── settings.toml         # planned settings file (not used yet)
│   └── settings.py           # planned settings loader (not used yet)
└── tests/                    # pytest test suite
```

The `cache/`, `output/`, and `logs/` folders live in the project root. `parquet_sizes.json`, which records cache sizes, is created inside `src/tiktoksearch/` as needed.

## Running tests

```bash
pip install pytest
pytest src/tests
```

## Data and license

The data comes from [datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos), released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use). It was collected by a third party, not provided by TikTok. This project is not affiliated with TikTok or DataSocial.