import sys

import pytest

import tiktoksearch.main as main_module
from tiktoksearch import search
from tiktoksearch.search import SearchResult, rank_results, run_search, undecided_columns
from tiktoksearch.settings import CacheSettings

FILES = ["repo/2020-01.parquet", "repo/2020-02.parquet"]


def test_run_search_reports_rows_per_month(posts_file, monkeypatch):
    monkeypatch.setattr(search, "get_parquet_file", lambda *a: (posts_file, False))
    steps = []
    result = run_search(FILES, {}, ["video_id"], 5, {}, lambda done, message: steps.append(done))
    assert result.months == [("2020-01", 3), ("2020-02", 2)]
    assert result.table.num_rows == 5
    assert steps[-1] == 2


@pytest.mark.parametrize("query, video_id", [("python", 1), ("java", 2), ("cat", 3)])
def test_ranking_keeps_months_and_rows_together(posts, fake_model, query, video_id):
    # the empty month in the middle must not shift the rows after it
    result = SearchResult(posts.slice(0, 3), [("2020-01", 1), ("2020-02", 0), ("2020-03", 2)])
    assert rank_results(result, query, "m", 1)["video_id"].to_pylist() == [video_id]


def test_ranking_nothing_returns_the_empty_table(posts, fake_model):
    empty = SearchResult(posts.slice(0, 0), [("2020-01", 0)])
    assert rank_results(empty, "cat", "m", 5).num_rows == 0


def test_undecided_columns_leaves_out_answered_ones(use_settings):
    use_settings(cache=CacheSettings(cached_columns=["video_id", "caption"], never_cache_columns=["likes"]))
    assert undecided_columns(FILES, {"caption", "likes", "views"}, {}) == ["views"]


@pytest.mark.parametrize("is_terminal, expected", [
    (True, [{"views": True, "likes": False}]),
    (False, []),    # nobody can answer when the program is run from a script
])
def test_command_line_asks_and_remembers(monkeypatch, is_terminal, expected):
    saved = []
    monkeypatch.setattr(main_module, "save_cache_choices", saved.append)
    monkeypatch.setattr("builtins.input", lambda text: "y" if "views" in text else "n")
    monkeypatch.setattr(sys, "stdin", type("Input", (), {"isatty": lambda self: is_terminal})())
    main_module.ask_to_save_columns(["views", "likes"])
    assert saved == expected
