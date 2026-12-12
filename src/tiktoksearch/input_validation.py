import sys
from utils import get_column_schema, load_json
from constants import *

#only user defined columns are saved to save space, by default all columns are saved
column_types = get_column_schema()
config = load_json(CONFIG_PATH)
save_columns:list = config.get("cached_columns", config["default_columns"])
output_columns:dict= config.get("output_columns", save_columns)

def validate_arg_count():
    # arguments have to come in pairs
    if (len(sys.argv) - 1) % 2 != 0:
        sys.exit("Each column needs a value. Usage: python main.py column value [column value ...] \n Exiting...")

def validate_args():
    # check that passed columns are valid columns in parquet file.
    for i in range(1,len(sys.argv), 2):
        if sys.argv[i] not in column_types:
            print(f"Invalid Column: {sys.argv[i]}")
            sys.exit()

def validate_arg_values():
    for i in range(2,len(sys.argv), 2):
        # make sure that filter keyword is not a column value
        if sys.argv[i] in column_types:
            print(f"Invalid args values: {sys.argv[i]}")
            sys.exit()

def parse_args():
    keywords = {}
    for i in range(1,len(sys.argv), 2):
            keywords[sys.argv[i]] = sys.argv[i+1].split(",")
    return keywords

def check_columns():
    for c in save_columns:
        if not re.fullmatch(r"\w+", c):
            sys.exit("invalid save column spelling or format in config file \n Exiting...")
    for c in output_columns:
        if not re.fullmatch(r"\w+", c):
            sys.exit("invalid save column spelling or format in config file \n Exiting...")

def input_validation():
    validate_arg_count()
    validate_args()
    validate_arg_values()
    check_columns()
