# TikTok Search

A command-line tool and local web app for searching the [datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos) dataset (TikTok captions, hashtags, view counts, and more) without downloading the whole thing.

## Install

Requires Python 3.11 or newer and an internet connection.

```bash
git clone https://github.com/ayaanshaikh925/tiktoksearch
cd tiktoksearch
pip install -e .
```

## Quick start

```bash
tiktoksearch --caption "cat OR dog" --start 2020-01 --months 2 --limit 1000
```

This searches January and February 2020 and saves up to 1,000 matching posts to the `output/` folder. Open any result at `https://tiktok.com/share/video/<video_id>`.

## Web app

```bash
pip install -e ".[web]"
tiktoksearch-web
```

This opens the app in your browser. It only runs on your own computer.

1. Pick the columns to filter by and fill in a query, range or date for each one.
2. Choose the months, output columns and cached columns in the sidebar.
3. Press **Search**, then download the results as Parquet or CSV, or rank them by meaning.

Changes in the sidebar only apply to the open page. **Save as defaults** writes them to `settings.toml`, so the command line uses them too.

## Searching

Every column has a flag with the same name, such as `--caption`, `--hashtags`, `--views`, or `--language`. A post must match all the filters you give.

```bash
# words and phrases
tiktoksearch --caption "(cat OR dog) AND NOT puppy"
tiktoksearch --caption '"golden retriever"'

# hashtags (case-sensitive, whole tags only)
tiktoksearch --hashtags "fyp AND funny"

# numbers and dates (repeat a flag to set a range)
tiktoksearch --views ">=10000" --views "<=50000"
tiktoksearch --posted_at ">=2020-01-15" --start 2020-01
```

- Write `AND`, `OR`, and `NOT` in uppercase. Words with nothing between them are joined with `AND`.
- Keep the quotes, especially around `>` and `<`.
- Posts with no caption or no hashtags are always skipped.

## Options

| Option | What it does | Default |
|---|---|---|
| `--start YYYY-MM` | first month to search | `2018-07` |
| `--months N` | how many months to search | `1` |
| `--limit N` | maximum posts to save | `1000` |
| `--select COL ...` | columns to save | `hashtags caption video_id language` |
| `--output NAME` | output file name | built from your search |
| `--output_type` | `parquet` or `csv` (compressed, `.csv.zst`; list columns such as `hashtags` are written as JSON arrays) | `parquet` |

Run `tiktoksearch --help` to see every flag.

## Semantic search

Semantic search ranks your results by meaning instead of exact words.

```bash
pip install -e ".[semantic]"
tiktoksearch --caption cat --semantic_query --query "funny pets" --top 10
```

| Option | What it does | Default |
|---|---|---|
| `--query TEXT` | what to rank against (required) | none |
| `--top N` | how many posts to keep | `10` |
| `--model NAME` | embedding model | `Qwen/Qwen3-Embedding-4B` |
| `--open` | open the top posts in your browser | off |

The default model is large and downloads the first time you use it. For a lighter one, add `--model Qwen/Qwen3-Embedding-0.6B`. It runs much faster with an NVIDIA GPU.

## Settings

To change the defaults, edit `src/tiktoksearch/settings.toml`. You can also save filters there under `[filters]`. Command-line flags override the file.

### Cached columns

Only the columns in `cached_columns` are kept on your computer. If a search needs another column, such as `views`, only that column (and `video_id`, to match the posts) is downloaded and added to the results.

You are asked once per column whether to save it to the cache. The answer is stored in `settings.toml`: "yes" adds the column to `cached_columns`, "no" adds it to `never_cache_columns`. If the command runs in a script, where nobody can answer, the column is used but not saved.

## How it works

1. You choose the months and filters.
2. The tool reads each month's file from Hugging Face, or from your local cache if it has already saved it. Columns missing from the cache are downloaded separately.
3. Matching posts are collected until it reaches your limit.
4. With semantic search on, those posts are ranked by meaning.
5. The results are saved to `output/`.

The first search of a month is usually the slowest.

## Running tests

```bash
pip install pytest
pytest src/tests
```

## Data and license

The data comes from [datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos), released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use). It was collected by a third party, not provided by TikTok. This project is not affiliated with TikTok or DataSocial.
