import json
from pathlib import Path
from constants import SCHEMA_PATH


def load_json(path: Path):
    if path.exists():
        with path.open("r") as f:
            return json.load(f)
    #return empty dict if json doesn't exist
    return {}

def write_json(file_path, data: dict):
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)

def get_column_schema():
    rows = load_json(SCHEMA_PATH)
    return {row["column_name"]: row["column_type"] for row in rows}

def get_type(schema_type:str):
    if schema_type.endswith("[]"):
        return "list"
    if schema_type == "VARCHAR":
        return "text"
    if schema_type.startswith("TIMESTAMP"):
        return "time"
    return "number"
