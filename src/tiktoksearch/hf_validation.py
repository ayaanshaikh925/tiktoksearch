from huggingface_hub import HfFileSystem
from huggingface_hub.errors import HfHubHTTPError
import sys
import logging
from constants import repo_path
from input_validation import save_columns
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# validate huggingface network connection and dataset repo path.
# return HfFileSystem if no issue is found connecting to dataset repo
def get_hf_system():
    fs = HfFileSystem()
    try:
        fs.exists(repo_path)
    except FileNotFoundError:
        logger.error(f"Repo not found or requires authentication.")
        sys.exit(1)
    except HfHubHTTPError as e:
        logger.error(f"HTTP error occurred (e.g., 401 Unauthorized, 403 Forbidden): {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Possible network issue or huggingface issue")
        sys.exit(1)
    else:
        logging.info("File system is working")
        return fs

# validate that save_columns are in parquet schema
def schema_validation():
    remote_path = f"hf://datasets/datasocial/tiktok-5.6B-videos/data/2015-05.parquet"
    schema = pq.read_schema(remote_path)
    for col in save_columns:
        try:
            field_name = schema.field(col).name
            print(f"{field_name} validated")
        except KeyError as e:
            logger.error(f"{col} does not exist in schema")
            sys.exit(1)
    logging.info("Schema is validated")