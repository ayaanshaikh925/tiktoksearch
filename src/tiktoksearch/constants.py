from pathlib import Path
import re

SCHEMA_PATH = Path(__file__).parent / "schema.json"
ROOT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT_DIR / "cache" / "filter_cache"
EMBEDDING_DIR = ROOT_DIR / "cache" / "embedding_cache"
OUTPUT_DIR = ROOT_DIR / "output"
LOGS_DIR = ROOT_DIR / "logs"
SIZES_PATH = Path(__file__).parent / "parquet_sizes.json"
CONFIG_PATH = Path(__file__).parent / "config.json"
SETTINGS_PATH = Path(__file__).parent / "settings.toml"
OPERATOR_PATTERN = re.compile(r"^(>=|<=|!=|>|<|=)?\s*(.+)$")
COLUMN_CAPTION = f"caption != '' AND len(hashtags) > 0"
repo_path = "datasets/datasocial/tiktok-5.6B-videos"
folder = "datasets/datasocial/tiktok-5.6B-videos/data"
TIKTOK_URL = "https://tiktok.com/share/video/"
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-4B"
