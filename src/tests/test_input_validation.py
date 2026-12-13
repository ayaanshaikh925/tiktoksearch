import argparse
import sys

import pytest

import input_validation
from input_validation import month_type, parse_args, positive_int


def run(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["main.py", *flags])
    return parse_args()


def test_defaults_come_from_config(monkeypatch):
    args, keywords = run(monkeypatch)
    assert (args.start, args.months, args.limit) == ("2020-01", 2, 100)
    assert keywords == {}


def test_filters_are_collected(monkeypatch):
    _, keywords = run(monkeypatch, "--caption", "cat", "--views", ">1", "--views", "<9")
    assert keywords == {"caption": ["cat"], "views": [">1", "<9"]}


def test_repeated_text_flag_is_rejected(monkeypatch):
    # fails until bug 1 is fixed in parse_args
    with pytest.raises(SystemExit):
        run(monkeypatch, "--caption", "a", "--caption", "b")


@pytest.mark.parametrize("flags", [
    ["--select", "nope"],     # not a real column
    ["--select", "views"],    # real, but not cached
    ["--months", "0"],
    ["--start", "2020-13"],
])
def test_bad_arguments_exit(monkeypatch, flags):
    with pytest.raises(SystemExit):
        run(monkeypatch, *flags)


def test_month_and_int_types():
    assert month_type("2020-12") == "2020-12"
    assert positive_int("3") == 3
    with pytest.raises(argparse.ArgumentTypeError):
        month_type("2020-1")


def test_check_columns_rejects_bad_names(monkeypatch):
    monkeypatch.setattr(input_validation, "save_columns", ["bad name"])
    with pytest.raises(SystemExit):
        input_validation.check_columns()
