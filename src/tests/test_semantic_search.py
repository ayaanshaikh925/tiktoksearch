import numpy as np
import pyarrow as pa
import pytest

from tiktoksearch import semantic_search as ss


def test_rows_to_text_strips_and_handles_nulls():
    table = pa.table({"caption": [" cat ", None]})
    assert ss.rows_to_text(table) == ["cat", ""]


def test_model_name_becomes_a_safe_folder():
    ids_path, vecs_path = ss.embedding_save_name("org/model", "2020-01")
    assert ids_path.parent == ss.EMBEDDING_DIR / "org__model"
    assert ids_path.parent.is_dir()
    assert (ids_path.name, vecs_path.name) == ("2020-01.ids.npy", "2020-01.vecs.npy")


def test_embeddings_are_reused_and_follow_table_order(posts, fake_model):
    first = ss.get_embeddings(posts.slice(0, 2), "2020-01", "m")
    assert first.tolist() == [[1, 0, 0], [0, 1, 0]]

    # video 3 is new; 2 and 1 are cached and asked for in a different order
    second = ss.get_embeddings(posts.take([2, 1, 0]), "2020-01", "m")
    assert second.tolist() == [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    assert fake_model.encoded == ["Learning Python", "Java tips", "my cat"]


def test_embeddings_need_video_ids(fake_model):
    with pytest.raises(SystemExit):
        ss.get_embeddings(pa.table({"caption": ["a"]}), "2020-01", "m")


def test_best_matches_come_first(posts, fake_model):
    vecs = np.array([[.2, 0, 0], [0, 1, 0], [.9, 0, 0], [.5, 0, 0]], np.float16)
    result = ss.semantic_search(posts, vecs, "python", model_name="m", top_k=2)
    assert result["video_id"].to_pylist() == [3, 4]
    assert result["score"].to_pylist() == pytest.approx([.9, .5], abs=1e-3)


def test_top_larger_than_table_returns_everything(posts, fake_model):
    vecs = np.zeros((4, 3), np.float16)
    assert ss.semantic_search(posts, vecs, "cat", model_name="m", top_k=50).num_rows == 4


def test_empty_table_does_not_load_a_model(posts, monkeypatch):
    monkeypatch.setattr(ss, "load_model", lambda name: pytest.fail("model loaded"))
    empty = posts.slice(0, 0)
    assert ss.semantic_search(empty, None, "cat", model_name="m", top_k=1) is empty
