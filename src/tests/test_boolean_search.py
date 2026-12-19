import pytest

from tiktoksearch.boolean_search import Parser, to_sql, tokenize


def parse(query):
    return Parser(tokenize(query)).parse()


def term(word):
    return ("TERM", word)


def test_tokenize_splits_parentheses_and_keeps_phrases():
    assert tokenize('cat AND ("big dog" OR horse)') == [
        "cat", "AND", "(", '"big dog"', "OR", "horse", ")"]


@pytest.mark.parametrize("query, tree", [
    ("cat", term("cat")),
    ('"big dog"', term("big dog")),
    ("cat dog", ("AND", term("cat"), term("dog"))),
    ("NOT cat", ("NOT", term("cat"))),
    ("a OR b AND c", ("OR", term("a"), ("AND", term("b"), term("c")))),
    ("(a OR b) AND c", ("AND", ("OR", term("a"), term("b")), term("c"))),
    ("cat and dog", ("AND", ("AND", term("cat"), term("and")), term("dog"))),
])
def test_parse(query, tree):
    assert parse(query) == tree


@pytest.mark.parametrize("query", [
    "", "cat AND", "OR cat", "(cat", "cat)", "cat AND )dog", "cat AND OR dog"])
def test_bad_queries_raise(query):
    with pytest.raises(ValueError):
        parse(query)


def test_to_sql_keeps_parameters_in_order():
    sql, params = to_sql(parse("a AND NOT (b OR c)"), lambda t: ("x=?", [t]))
    assert sql == "(x=? AND (NOT (x=? OR x=?)))"
    assert params == ["a", "b", "c"]
