from datetime import date, timedelta

from ..boolean_search import Parser, tokenize
from ..constants import OPERATOR_PATTERN
from ..utils import get_column_schema, get_type
# This module converts between the filter inputs on the web page and the conditions that search_tables uses.
# conditions have the same shape as on the command line, e.g. ["cat OR dog"] or [">=1000", "<=5000"]

column_types = get_column_schema()

# ids are too large for number inputs, because browsers can only store whole numbers up to 2^53 exactly
ID_COLUMNS = ("video_id", "sound_id", "product_id", "seller_id")
# number columns that only contain 0, 1 or nothing (unknown)
FLAG_COLUMNS = ("is_ad", "is_shop_video", "is_ai_generated", "not_recommended_for_fyp", "sound_muted")
# largest value that fits in each column type. bigger numbers would make duckdb raise an error
LARGEST_VALUES = {"UTINYINT": 2**8 - 1, "USMALLINT": 2**16 - 1, "UINTEGER": 2**32 - 1, "UBIGINT": 2**53 - 1}
# tiktok videos can't be older than this
FIRST_DATE = date(2014, 1, 1)

# return which kind of input a column gets: "query", "id", "flag", "date" or "number"
def get_input_kind(column):
    sql_type = get_type(column_types[column])
    if sql_type in ("text", "list"):
        return "query"
    if sql_type == "time":
        return "date"
    if column in ID_COLUMNS:
        return "id"
    if column in FLAG_COLUMNS:
        return "flag"
    return "number"

# get every search term from a parsed boolean query
# e.g. ("AND", ("TERM", "cat"), ("TERM", "dog")) -> ["cat", "dog"]
def _get_terms(node):
    if node[0] == "TERM":
        return [node[1]]
    # every item after the operator is another node
    return [term for child in node[1:] for term in _get_terms(child)]

# check a boolean query. raises ValueError with a message if it can't be used
def _check_query(column, query):
    terms = _get_terms(Parser(tokenize(query)).parse())
    # lists of ids, like mentions, can only be compared to numbers
    if column_types[column] == "UBIGINT[]":
        for term in terms:
            if not term.isdecimal():
                raise ValueError(f"'{term}' is not a number")

# split typed conditions into a list and check them. used for conditions that don't fit the normal inputs
# e.g. "!=5, <100" -> ["!=5", "<100"]
def _parse_raw_conditions(column, text):
    conditions = [c.strip() for c in text.split(",") if c.strip()]
    for condition in conditions:
        match = OPERATOR_PATTERN.match(condition)
        value = match.group(2)
        if get_type(column_types[column]) == "number":
            try:
                float(value)
            except ValueError:
                raise ValueError(f"'{value}' is not a number") from None
    return conditions

# turn the values of a column's inputs into conditions. an empty list means the filter is not used.
# raises ValueError with a message if the values can't be used.
# e.g. {"low": 1000, "high": 5000} -> [">=1000", "<=5000"]
def inputs_to_conditions(column, inputs: dict) -> list[str]:
    if "raw" in inputs:
        return _parse_raw_conditions(column, inputs["raw"])

    kind = get_input_kind(column)
    if kind == "query":
        query = inputs["query"].strip()
        if not query:
            return []
        _check_query(column, query)
        return [query]

    if kind == "id":
        text = inputs["id"].strip()
        if text and not text.isdecimal():
            raise ValueError("an ID can only contain digits")
        return [f"={text}"] if text else []

    if kind == "flag":
        return {"Yes": ["=1"], "No": ["=0"]}.get(inputs["flag"], [])

    # numbers and dates both have a first and last value. either one can be empty
    low, high = inputs["low"], inputs["high"]
    if low is not None and high is not None and low > high:
        raise ValueError("the first value is larger than the last value")
    conditions = []
    if low is not None:
        conditions.append(f">={low}")
    if high is not None and kind == "date":
        # a date means midnight, so use "before the next day" to include posts from the whole last day
        conditions.append(f"<{high + timedelta(days=1)}")
    elif high is not None:
        conditions.append(f"<={high}")
    return conditions

# turn one value from settings.toml into a number that fits the column's input
def _parse_number(column, value):
    if column_types[column] == "FLOAT":
        return float(value)
    number = int(value)
    if not 0 <= number <= LARGEST_VALUES[column_types[column]]:
        raise ValueError
    return number

# turn one value from settings.toml into a date that fits the date input
def _parse_date(value):
    day = date.fromisoformat(value)
    if day < FIRST_DATE:
        raise ValueError
    return day

# the opposite of inputs_to_conditions, used to show the filters from settings.toml on the page.
# conditions that don't fit the column's inputs are returned as text, e.g. {"raw": "!=5"}
def conditions_to_inputs(column, conditions: list[str]) -> dict:
    raw = {"raw": ", ".join(conditions)}
    kind = get_input_kind(column)
    if kind == "query":
        return {"query": conditions[0]}

    # e.g. ">= 1000" -> (">=", "1000"). no operator means "="
    parsed = [OPERATOR_PATTERN.match(c).groups() for c in conditions]
    parsed = [(operator or "=", value.strip()) for operator, value in parsed]

    if kind in ("id", "flag"):
        operator, value = parsed[0]
        if len(parsed) > 1 or operator != "=":
            return raw
        if kind == "id":
            return {"id": value}
        return {"flag": {"1": "Yes", "0": "No"}[value]} if value in ("0", "1") else raw

    # which input each operator belongs to. "<" is only used for dates, see inputs_to_conditions
    operator_inputs = {">=": "low", "<" if kind == "date" else "<=": "high"}
    inputs = {"low": None, "high": None}
    for operator, value in parsed:
        name = operator_inputs.get(operator)
        # show as text if the operator has no input, or if the same input is used twice
        if name is None or inputs[name] is not None:
            return raw
        try:
            inputs[name] = _parse_date(value) if kind == "date" else _parse_number(column, value)
        except ValueError:
            return raw
    if kind == "date" and inputs["high"] is not None:
        inputs["high"] -= timedelta(days=1)
    return inputs
