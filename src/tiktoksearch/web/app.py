import importlib.util
import time
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import streamlit as st

# streamlit runs this file as a script, so relative imports don't work here
from tiktoksearch.constants import TIKTOK_URL, folder
from tiktoksearch.hf_validation import get_hf_system
from tiktoksearch.parquet_sql import load_parquet_sizes, plan_month, table_to_bytes
from tiktoksearch.search import rank_results, run_search, undecided_columns
from tiktoksearch.settings import (
    get_file_settings, save_cache_choices, settings_override, update_settings_file, validate_settings)
from tiktoksearch.utils import create_folders, get_column_schema, get_months, parquet_save_name, resolve_output_path
from tiktoksearch.web.filters import (
    FIRST_DATE, ID_COLUMNS, LARGEST_VALUES, conditions_to_inputs, get_input_kind, inputs_to_conditions)
from tiktoksearch.web.session_settings import (
    changed_settings, filters_to_file_values, settings_to_values, values_to_settings)

# streamlit runs this whole file again every time the user changes an input. anything that has to be
# remembered between runs is kept in st.session_state:
#   "section.name", e.g. "search.months"       - value of each setting input
#   "filter.column.input", e.g. "filter.views.low" - value of each filter input
#   phase     - "idle", "requested" (search button pressed) or "running"
#   found     - the last search result and what was searched, see run_requested_search
#   ranked    - the last result ranked by meaning, or None
#   message   - (kind, text) to show once at the top of the page, or None

column_types = get_column_schema()
# the browser gets slow with very large tables. downloads always contain every row
MAX_SHOWN_ROWS = 10_000
# needed for links and for ranking by meaning, so they are fetched even if they are not output columns
HIDDEN_COLUMNS = ("video_id", "caption")


# ---------------------------------------------------------------------------
# session state
# ---------------------------------------------------------------------------

# fill every input with the values from settings.toml
def load_settings_into_page():
    state = st.session_state
    # the file could have been edited while the app is running, so read it again
    get_file_settings.cache_clear()
    settings = get_file_settings()
    state.update(settings_to_values(settings))

    state.filter_columns = list(settings.filters)
    # columns with saved conditions that don't fit the normal inputs, e.g. "!=5". they get a text box
    state.raw_filters = set()
    for column, conditions in settings.filters.items():
        for name, value in conditions_to_inputs(column, conditions).items():
            state[f"filter.{column}.{name}"] = value
            if name == "raw":
                state.raw_filters.add(column)

# set up session_state the first time the page is opened
def start_session():
    state = st.session_state
    if "phase" in state:
        return
    state.phase = "idle"
    state.found = None
    state.ranked = None
    state.message = None
    # filters from the last run of this file, used by save_as_defaults
    state.keywords = {}
    state.filters_valid = True
    load_settings_into_page()

# build a Settings object from the values that are on the page now
def get_page_settings():
    file_settings = get_file_settings()
    values = {key: st.session_state[key] for key in settings_to_values(file_settings)}
    return values_to_settings(values, file_settings.default_columns)

# return a message if the settings on the page can't be used for a search, or None if they are fine
def find_settings_problem(settings):
    if not settings.output_columns:
        return "Pick at least one output column."
    try:
        validate_settings(settings)
    except SystemExit as error:
        return error_text(error)
    return None

# turn an error into a message for the user
def error_text(error):
    if isinstance(error, SystemExit):
        # sys.exit(1) has no message, the details were logged before it was called
        if not isinstance(error.code, str):
            return "The search stopped. The reason is in the terminal where the app was started."
        return error.code.removeprefix("settings.toml: ")
    return f"{type(error).__name__}: {error}"


# ---------------------------------------------------------------------------
# button actions. streamlit calls these before it runs the file again
# ---------------------------------------------------------------------------

def request_search():
    st.session_state.phase = "requested"

def cancel_search():
    st.session_state.phase = "idle"
    st.session_state.message = ("info", "Search cancelled.")

# go back to the values from settings.toml
def reset_to_file():
    load_settings_into_page()
    st.session_state.message = ("info", "Settings and filters were reset to settings.toml.")

# write the settings on the page to settings.toml, and the filters too if the checkbox is on
def save_as_defaults():
    state = st.session_state
    settings = get_page_settings()
    problem = find_settings_problem(settings)
    if state.save_filters and not state.filters_valid:
        problem = "Fix the filters that show an error first."
    if problem:
        state.message = ("error", f"Settings were not saved. {problem}")
        return
    try:
        changes = changed_settings(settings, get_file_settings())
        if state.save_filters:
            changes["filters"] = filters_to_file_values(state.keywords)
        update_settings_file(changes)
        state.message = ("success", "Saved to settings.toml.")
    except (SystemExit, OSError) as error:
        state.message = ("error", f"Settings were not saved. {error_text(error)}")

# save the answers from the "Save downloaded columns?" window, then start the search
def save_column_answers(columns):
    state = st.session_state
    choices = {c: state[f"save_column.{c}"] == "Save" for c in columns}
    try:
        save_cache_choices(choices)
    except (SystemExit, OSError) as error:
        state.message = ("error", f"Your choice was not saved. {error_text(error)}")
        return
    # show the new choices in the sidebar. settings the user changed but didn't save stay as they are
    for column, save in choices.items():
        key = "cache.cached_columns" if save else "cache.never_cache_columns"
        state[key] = state[key] + [column]
    state.phase = "running"

def show_all_results():
    st.session_state.ranked = None


# ---------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------

# get the monthly files in the dataset. the list is remembered for an hour, because it needs the network
@st.cache_data(ttl=3600, show_spinner="Connecting to Hugging Face...")
def list_month_files():
    return sorted(get_hf_system().glob(f"{folder}/*.parquet"))

# settings that are not needed for most searches
def draw_advanced_settings(disabled):
    with st.expander("Advanced"):
        st.number_input("Largest cache file per month (MiB)", min_value=1.0, step=100.0, format="%.0f",
                        key="cache.max_local_parquet_byte_size", disabled=disabled,
                        help="Months that are larger than this are read from Hugging Face every time.")
        st.number_input("Compression level", min_value=1, max_value=22,
                        key="compression.compression_level", disabled=disabled,
                        help="Higher makes smaller files, but takes longer.")
        st.text_input("Embedding model", key="semantic.model", disabled=disabled,
                      help="Hugging Face model used to rank results by meaning.")
        st.number_input("Top results to keep when ranking", min_value=1, key="semantic.top", disabled=disabled)

        st.caption("These are only used by the `tiktoksearch` command:")
        st.text_input("Output file name", key="search.output", disabled=disabled,
                      placeholder="made from the search")
        st.selectbox("Output file type", ["parquet", "csv"], key="search.output_type", disabled=disabled)
        st.toggle("Always rank by meaning", key="semantic.semantic_query", disabled=disabled)
        st.text_input("Ranking query", key="semantic.query", disabled=disabled)
        st.toggle("Open top results in the browser", key="semantic.open", disabled=disabled)

# draw every setting. months is the list of months in the dataset, e.g. ["2014-07", ...]
def draw_sidebar(months, disabled):
    all_columns = list(column_types)
    with st.sidebar:
        st.header("Settings")
        # a month that is not in the dataset can't be shown in the list
        if st.session_state["search.start"] not in months:
            st.session_state["search.start"] = months[0]
        st.selectbox("First month", months, key="search.start", disabled=disabled)
        st.number_input("Number of months", min_value=1, key="search.months", disabled=disabled)
        st.number_input("Maximum results", min_value=1, step=100, key="search.limit", disabled=disabled)

        st.multiselect("Output columns", all_columns, key="search.select", disabled=disabled,
                       help="Columns in the results and downloads.")
        st.multiselect("Cached columns", all_columns, key="cache.cached_columns", disabled=disabled,
                       help="Columns saved on this computer. Searches that only use these are fast.")
        st.multiselect("Never cache", all_columns, key="cache.never_cache_columns", disabled=disabled,
                       help="Columns that are downloaded again for every search. "
                            "You are asked about columns that are in neither list.")
        if "video_id" not in st.session_state["cache.cached_columns"]:
            st.warning("Without `video_id` in the cache, missing columns can't be matched to cached posts. "
                       "The whole search is read from Hugging Face instead.")
        draw_advanced_settings(disabled)
        st.divider()

        # changes only apply to this page until they are saved
        if changed_settings(get_page_settings(), get_file_settings()):
            st.caption(":orange[Some settings are different from settings.toml.]")
        st.checkbox("Include current filters", key="save_filters", disabled=disabled)
        st.button("Save as defaults", on_click=save_as_defaults, disabled=disabled, width="stretch")
        st.button("Reset to file", on_click=reset_to_file, disabled=disabled, width="stretch")


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------

# help text for a boolean query box
def query_help(column):
    text = 'Use AND, OR, NOT (uppercase), parentheses and "quoted phrases".'
    if column in ("language", "country"):
        return f"{text} Values must match exactly, e.g. en OR es."
    if column_types[column].endswith("[]"):
        return f"{text} Matches whole items, and uppercase letters matter."
    return f"{text} Matches parts of words, and uppercase letters don't matter."

# draw a "from" and "to" input next to each other. draw_input is st.number_input or st.date_input
def draw_range(draw_input, key, labels, **options):
    low, high = st.columns(2)
    with low:
        low_value = draw_input(labels[0], key=f"{key}.low", **options)
    with high:
        high_value = draw_input(labels[1], key=f"{key}.high", **options)
    return {"low": low_value, "high": high_value}

# draw the right input for a column and return its values, in the shape that inputs_to_conditions needs
def draw_filter_input(column, disabled):
    key = f"filter.{column}"
    if column in st.session_state.raw_filters:
        return {"raw": st.text_input("Conditions", key=f"{key}.raw", disabled=disabled,
                                     help="Separate conditions with commas, e.g. >=100, !=500")}
    kind = get_input_kind(column)
    if kind == "query":
        return {"query": st.text_input("Query", key=f"{key}.query", disabled=disabled,
                                       placeholder="cat AND NOT dog", help=query_help(column))}
    if kind == "id":
        return {"id": st.text_input("Exact ID", key=f"{key}.id", disabled=disabled)}
    if kind == "flag":
        return {"flag": st.segmented_control("Value", ["Yes", "No"], key=f"{key}.flag", disabled=disabled,
                                             help="Posts where this is unknown match neither.")}
    # number and date inputs are empty until the user types something, unless they already have a value
    for name in ("low", "high"):
        st.session_state.setdefault(f"{key}.{name}", None)
    if kind == "date":
        return draw_range(st.date_input, key, ("From", "To"), min_value=FIRST_DATE, max_value=date.today(),
                          disabled=disabled)
    if column_types[column] == "FLOAT":
        return draw_range(st.number_input, key, ("Min", "Max"), step=0.01, format="%g", disabled=disabled)
    return draw_range(st.number_input, key, ("Min", "Max"), min_value=0, step=1,
                      max_value=LARGEST_VALUES[column_types[column]], disabled=disabled)

# get the columns that are not in the cache for at least one of the months
def find_missing_columns(files, columns, parquet_sizes):
    missing = set()
    for file in files:
        missing |= set(plan_month(file, columns, parquet_sizes).missing)
    return missing

# draw the column picker and one input for each picked column.
# returns (keywords, all filters are valid)
def draw_filters(files, parquet_sizes, disabled):
    st.subheader("Filters")
    columns = st.multiselect("Filter by", list(column_types), key="filter_columns", disabled=disabled,
                             placeholder="Pick columns to filter by",
                             help="A post must match every filter. "
                                  "Posts without a caption or hashtags are always skipped.")
    # a filter that was removed gets its normal input back when it is added again
    st.session_state.raw_filters &= set(columns)
    missing = find_missing_columns(files, columns, parquet_sizes)

    keywords, valid = {}, True
    for column in columns:
        with st.container(border=True):
            name_side, input_side = st.columns([1, 3])
            name_side.markdown(f"**{column}**")
            if column in missing:
                name_side.badge("will be downloaded", color="orange")
            else:
                name_side.badge("cached column", color="green")
            with input_side:
                inputs = draw_filter_input(column, disabled)
                try:
                    conditions = inputs_to_conditions(column, inputs)
                except ValueError as error:
                    st.error(f"{error}")
                    valid = False
                    continue
        # an empty input means the filter is not used
        if conditions:
            keywords[column] = conditions
    return keywords, valid


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

# every column the search has to read from the dataset
def get_select_columns(settings):
    hidden = [c for c in HIDDEN_COLUMNS if c not in settings.output_columns]
    return settings.output_columns + hidden

# show where the data for each month comes from, before the search is started
def draw_download_plan(files, needed_columns, parquet_sizes):
    sources = {
        "cached": "Cache",
        "partial": "Cache, plus the missing columns from Hugging Face",
        "build": "Hugging Face, then saved to the cache",
        "remote": "Hugging Face, not saved",
    }
    plans = [(Path(file).stem, plan_month(file, needed_columns, parquet_sizes)) for file in files]
    not_cached = sum(plan.kind != "cached" for _, plan in plans)
    if not_cached == 0:
        summary = "Everything this search needs is cached"
    else:
        summary = f"{not_cached} of {len(plans)} months need a download, which can take a while"

    with st.expander(summary, icon=":material/download:" if not_cached else ":material/check:"):
        st.dataframe({
            "Month": [month for month, _ in plans],
            "Read from": [sources[plan.kind] for _, plan in plans],
            "Columns not in the cache": [", ".join(plan.missing) for _, plan in plans],
        }, hide_index=True)

# ask what to do with columns that are not cached yet
@st.dialog("Save downloaded columns?")
def ask_to_save_columns(columns):
    st.write("These columns are not in your cache, so they have to be downloaded. "
             "Saving them makes later searches faster, but uses more disk space.")
    for column in columns:
        st.radio(f"`{column}`", ["Save", "Don't save"], key=f"save_column.{column}", horizontal=True)
    st.caption("Your answers are saved in settings.toml. You can change them in the sidebar.")
    # only the window is updated when the button is pressed, so rerun the page to start the search
    if st.button("Continue", type="primary", on_click=save_column_answers, args=(columns,)):
        st.rerun()

# run the search and remember the result. errors are shown as a message at the top of the page
def run_requested_search(files, keywords, settings, parquet_sizes):
    state = st.session_state
    start_time = time.monotonic()
    try:
        with st.status("Searching...", expanded=True):
            bar = st.progress(0.0)

            def show_progress(months_done, message):
                bar.progress(months_done / len(files), text=message)

            result = run_search(files, keywords, get_select_columns(settings), settings.search.limit,
                                parquet_sizes, show_progress)
        first_month, last_month = result.months[0][0], result.months[-1][0]
        state.found = {
            "result": result,
            "columns": settings.output_columns,
            "months": first_month if first_month == last_month else f"{first_month} to {last_month}",
            "seconds": time.monotonic() - start_time,
            "file_name": settings.search.output or parquet_save_name(keywords, first_month, last_month),
        }
        state.ranked = None
    except (SystemExit, Exception) as error:
        state.message = ("error", error_text(error))
    finally:
        # also runs when the search is cancelled, so the inputs can't stay disabled
        state.phase = "idle"
    # draw the page again with the inputs enabled
    st.rerun()

# draw the search button, and start the search if it was pressed
def draw_search(files, keywords, valid, settings, parquet_sizes):
    state = st.session_state
    select = get_select_columns(settings)
    needed_columns = set(keywords) | set(select)
    draw_download_plan(files, needed_columns, parquet_sizes)

    if state.phase == "running":
        st.button("Cancel", on_click=cancel_search,
                  help="Stops after the current step. A download that has started is finished first.")
        run_requested_search(files, keywords, settings, parquet_sizes)

    st.button("Search", type="primary", on_click=request_search, disabled=not valid)
    if state.phase == "requested":
        # closing the window without an answer cancels the search, so go back to idle first
        state.phase = "idle"
        undecided = undecided_columns(files, needed_columns, parquet_sizes)
        if undecided:
            ask_to_save_columns(undecided)
        elif valid:
            state.phase = "running"
            st.rerun()


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

# make a version of the results for the browser: adds links and shows ids as text.
# browsers round whole numbers above 2^53, which would change the last digits of an id
def build_display_table(table: pa.Table, columns):
    table = table.slice(0, MAX_SHOWN_ROWS)
    links = [f"{TIKTOK_URL}{video_id}" for video_id in table["video_id"].to_pylist()]
    shown = {"link": pa.array(links, pa.string())}
    for column in columns:
        values = table[column]
        if column in ID_COLUMNS:
            values = values.cast(pa.string())
        elif column_types.get(column) == "UBIGINT[]":
            values = values.cast(pa.list_(pa.string()))
        shown[column] = values
    return pa.table(shown)

# draw one download button for each file type
def draw_downloads(table, file_name, settings):
    # removes folders and file endings from the name
    name = Path(resolve_output_path(file_name, "parquet")).stem

    # the file is only made when the button is pressed. streamlit does that in another thread,
    # which doesn't have the settings from this page
    def make_file(output_type):
        with settings_override(settings):
            return table_to_bytes(table, output_type)

    left, right, _ = st.columns([1, 1, 2])
    left.download_button("Download Parquet", lambda: make_file("parquet"), f"{name}.parquet",
                         "application/vnd.apache.parquet", on_click="ignore", width="stretch")
    right.download_button("Download CSV", lambda: make_file("csv"), f"{name}.csv",
                          "text/csv", on_click="ignore", width="stretch")

# draw the form that ranks the results by meaning
def draw_ranking(result, settings):
    installed = importlib.util.find_spec("sentence_transformers") is not None
    with st.expander("Rank by meaning", expanded=st.session_state.ranked is not None, icon=":material/sort:"):
        if not installed:
            st.info('Ranking is not installed. Run `pip install -e ".[semantic]"` and restart the app.')
        with st.form("ranking", border=False):
            query = st.text_input("What are you looking for?", value=settings.semantic.query,
                                  placeholder="funny pets", disabled=not installed)
            left, right = st.columns([1, 3])
            top = left.number_input("Top results", min_value=1, value=settings.semantic.top, disabled=not installed)
            model = right.text_input("Model", value=settings.semantic.model, disabled=not installed,
                                     help="The model is downloaded the first time it is used.")
            submitted = st.form_submit_button("Rank", type="primary", disabled=not installed)

        if not submitted:
            return
        if not query.strip() or not model.strip():
            st.error("Enter what you are looking for and a model.")
            return
        try:
            with st.status(f"Ranking {result.table.num_rows:,} posts...") as status:
                ranked = rank_results(result, query, model.strip(), top,
                                      lambda months_done, message: status.update(label=message))
        except (SystemExit, Exception) as error:
            st.error(error_text(error))
            return
        st.session_state.ranked = {"table": ranked, "query": query}
        st.rerun()

# draw the results of the last search
def draw_results(settings):
    found, ranked = st.session_state.found, st.session_state.ranked
    if found is None:
        return
    st.divider()
    st.subheader("Results")
    result = found["result"]
    st.caption(f"{result.table.num_rows:,} posts from {found['months']}, found in {found['seconds']:.1f} seconds")
    if result.table.num_rows == 0:
        st.info("No posts matched your filters.")
        return

    draw_ranking(result, settings)
    table, columns = result.table, found["columns"]
    if ranked is not None:
        table, columns = ranked["table"], ["score"] + columns
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.markdown(f"Top {table.num_rows:,} posts for **{ranked['query']}**")
        right.button("Show all results", on_click=show_all_results, width="stretch")

    st.dataframe(build_display_table(table, columns), hide_index=True, column_config={
        "link": st.column_config.LinkColumn("link", display_text="Open"),
        "score": st.column_config.NumberColumn(format="%.3f"),
    })
    if table.num_rows > MAX_SHOWN_ROWS:
        st.caption(f"Showing the first {MAX_SHOWN_ROWS:,} rows. Downloads contain all of them.")
    # leave out the hidden columns that the user didn't ask for
    draw_downloads(table.select(columns), found["file_name"], settings)


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------

# show the message from the last action once
def draw_message():
    message = st.session_state.message
    if message is not None:
        kind, text = message
        {"success": st.success, "info": st.info, "error": st.error}[kind](text)
        st.session_state.message = None

def main():
    st.set_page_config(page_title="TikTok Search", page_icon=":material/search:", layout="wide")
    st.title("TikTok Search")
    create_folders()
    try:
        start_session()
        month_files = list_month_files()
    except SystemExit as error:
        # the code is a message if settings.toml is invalid, and a number if hugging face can't be reached
        st.error(error.code if isinstance(error.code, str)
                 else "Can't connect to Hugging Face. Check your internet connection.")
        st.button("Try again")
        st.stop()

    draw_message()
    # inputs are locked during a search, because changing one would stop the search
    disabled = st.session_state.phase == "running"
    draw_sidebar([Path(file).stem for file in month_files], disabled)

    # don't stop the page here if a setting is invalid. streamlit forgets inputs that are not drawn,
    # so the user would lose their filters
    settings = get_page_settings()
    problem = find_settings_problem(settings)
    if problem:
        st.error(problem)

    # use the settings from the page instead of settings.toml for everything below
    with settings_override(settings):
        parquet_sizes = load_parquet_sizes()
        files = get_months(month_files, settings.search.start, settings.search.months)
        keywords, filters_valid = draw_filters(files, parquet_sizes, disabled)
        st.session_state.keywords = keywords
        st.session_state.filters_valid = filters_valid
        draw_search(files, keywords, filters_valid and not problem, settings, parquet_sizes)
        draw_results(settings)


if __name__ == "__main__":
    main()
