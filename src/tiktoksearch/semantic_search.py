import logging
import os
import sys
from functools import lru_cache
import numpy as np
import pyarrow as pa


from .constants import DEFAULT_MODEL, EMBEDDING_DIR

logger = logging.getLogger(__name__)

# cache the model load for query embedding so model only loads once when load_model is called.
@lru_cache(maxsize=1)
def load_model(model):
    # only import torch and sentence_transformers when we know that model needs to be loaded
    # e.g. don't load if only basic SQL filtering
    import torch
    from sentence_transformers import SentenceTransformer

    # check if nvidia gpu available.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("No CUDA GPU found, running on CPU (slow)")
    return SentenceTransformer(model, device=device, model_kwargs={"torch_dtype": "auto"})

def rows_to_text(table: pa.Table) -> list[str]:
    # caption contains both the caption as well as the hashtags in the hashtags list, return only the caption
    return [(c or "").strip() for c in table["caption"].to_pylist()]

# save embeddings to embeddings folder. this function makes the path for a specific embedding model and month
def embedding_save_name(model_name: str, month):
    # replace "/" in "Qwen/QwenX.X" with "__" for filesystem path
    save_path = EMBEDDING_DIR / model_name.replace("/", "__")
    save_path.mkdir(parents=True,exist_ok=True)
    # returns the ids.npy and vecs.npy paths for a given month
    return save_path / f"{month}.ids.npy" , save_path / f"{month}.vecs.npy"

# write np array to disk
def write_np_array_to_disk(save_path, nparray):
    temp_path = save_path.with_suffix(".tmp")
    with open(temp_path, "wb") as out:
        np.save(out,nparray)
    os.replace(temp_path,save_path)

def get_embeddings(table: pa.Table, month:str, model=DEFAULT_MODEL, batch_size=32):
    #check to see if table has "video_id" column
    try:
        video_ids = table["video_id"].to_numpy()
    except KeyError:
        logger.error("Unable to get video_id chunk from search results PyArrow table. Please include 'video_id' column in filtered columns to run semantic search.")
        sys.exit(1)

    ids_path, vecs_path = embedding_save_name(model, month)

    if ids_path.exists() and vecs_path.exists():
        # if this month has any embeddings, load them into a np array
        saved_ids, saved_vecs = np.load(ids_path), np.load(vecs_path)
    else:
        # no embeddings have been made for this month before, initialize saved_ids as an empty np array and saved_vecs as None
        saved_ids, saved_vecs = np.empty(0,dtype=np.uint64), None

    # finds which video_ids do not have embeddings already. returns a bool array that corresponds to whether a video_id is already in saved_ids
    missing_embeddings = ~np.isin(video_ids,saved_ids, assume_unique=True)

    # if there are any video_ids that do not have embeddings yet, create embeddings for missing video_ids
    if missing_embeddings.any():
        # create a new table that only contains records that have no embedding
        new_table = table.filter(pa.array(missing_embeddings))
        embedding_model = load_model(model)
        new_vecs = embedding_model.encode_document(
            rows_to_text(new_table), batch_size=batch_size,
            normalize_embeddings=True, show_progress_bar=True,
        ).astype(np.float16)
        # save as float16 to save space.

        new_ids = new_table["video_id"].to_numpy()
        # concatenate computed embeddings to existing ids and vecs nparrays
        saved_ids = np.concatenate([saved_ids, new_ids])
        saved_vecs = new_vecs if saved_vecs is None else np.vstack([saved_vecs, new_vecs])

        # save concatenated ids embeddings to .ids.npy and .vecs.npy files for current month
        write_np_array_to_disk(ids_path, saved_ids)
        write_np_array_to_disk(vecs_path, saved_vecs)

     # get the position for each video_id in saved_id nparray
    video_id_row = {v:i for i,v in enumerate(saved_ids.tolist())}

     # return the vectors in the order that they were given in the initial filter (video_ids nparray)
    return saved_vecs[[video_id_row[i] for i in video_ids.tolist()]]
    # in the format saved_vecs[1,4,2,3] which return a list using nparray as the indexes.

# searches embeddings and returns the top_k results (default 10), return as pyarrow table
def semantic_search(table: pa.Table, doc_vecs: np.ndarray, query: str, top_k=10,model_name=DEFAULT_MODEL) -> pa.Table:
    # if no records, return table
    if table.num_rows == 0:
        return table
    # load embedding model
    model = load_model(model_name)
    # embed the user's query with the model
    query_vec = model.encode_query(query, normalize_embeddings=True)

    # back to float32 for the math
    scores = doc_vecs.astype(np.float32) @ query_vec  # cosine dot product

    top_k = min(top_k,len(scores)) # if the len(scores) is smaller than top_k, return only len(scores) results.
    # get the top k most similar
    indexes = np.argpartition(scores, -top_k)[-top_k:]
    # sort top k scores in descending order.
    best = indexes[np.argsort(scores[indexes], descending=True)]

    # get the top k best indexes as a pyarrow table.
    result = table.take(pa.array(best))
    # append score column to result table for each record that shows cosine similarity score
    return result.append_column("score", pa.array(scores[best], type=pa.float32()))