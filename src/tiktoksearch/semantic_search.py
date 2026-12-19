from functools import lru_cache
import re
import numpy as np
import pyarrow as pa
from sentence_transformers import SentenceTransformer
from .constants import DEFAULT_MODEL

model = SentenceTransformer(DEFAULT_MODEL)


# cache the model load for query embedding after embedding arrow table
@lru_cache(1)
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
    # turn each row into one string for the model to read
    texts = []
    for row in table.select(["caption", "hashtags"]).to_pylist():
        tags = " ".join(t for t in (row["hashtags"] or []) if t)
        texts.append(f"{row['caption'] or ''} {tags}".strip())
    return texts


def semantic_search(table: pa.Table, query: str, top_k=10,
                    model_name=DEFAULT_MODEL, batch_size=32) -> pa.Table:
    # return the top_k rows closest in meaning to the query, best first
    if table.num_rows == 0:
        return table

    model = load_model(model_name)
    # encode_document / encode_query add whatever prompts the model defines
    docs = model.encode_document(rows_to_text(table), batch_size=batch_size,
                                 normalize_embeddings=True,
                                 show_progress_bar=True)
    query_vec = model.encode_query(query, normalize_embeddings=True)

    scores = docs @ query_vec
    best = np.argsort(scores)[::-1][:top_k]
    result = table.take(pa.array(best))
    return result.append_column("score", pa.array(scores[best], type=pa.float32()))