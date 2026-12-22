import numpy as np
import pytest

from shoprec.data.split import EvalUser
from shoprec.models.embeddings import ItemEmbeddings, normalize
from shoprec.models.similar import ExactIndex, SimilarItemsRecommender

IDS = ["a", "b", "c", "new"]
VECTORS = normalize(np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.8, 0.3]]))


def test_exact_index_excludes_query_and_sorts_by_cosine():
    index = ExactIndex(IDS, VECTORS)
    neighbours = index.similar("a", 3)
    names = []
    for name, _ in neighbours:
        names.append(name)
    assert names == ["b", "new", "c"]
    assert neighbours[0][1] == pytest.approx(float(VECTORS[0] @ VECTORS[1]))
    assert index.similar("unknown", 3) == []


def _model(boost, new_candidates=0, candidates=3):
    return SimilarItemsRecommender(
        ExactIndex(IDS, VECTORS),
        history_items=5,
        candidates_per_query=candidates,
        recency_decay=1.0,
        new_items={"new"},
        new_item_boost=boost,
        new_candidates_per_query=new_candidates,
        fallback=["c", "b"],
    )


def test_new_item_boost_promotes_cold_items():
    user = EvalUser("u", ["a"], [], {"new"})
    assert _model(0.0).recommend(user, 1) == ["b"]
    assert _model(0.1).recommend(user, 1) == ["new"]


def test_precompute_matches_lazy_search():
    user = EvalUser("u", ["a", "c"], [], {"b"})
    lazy = _model(0.0)
    eager = _model(0.0).precompute([user])
    assert eager.recommend(user, 2) == lazy.recommend(user, 2)


def test_fused_vectors_weight_text_and_image():
    text = normalize(np.array([[1.0, 0.0], [1.0, 0.0]]))
    image = normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))
    emb = ItemEmbeddings(["x", "y"], text, image, np.array([True, True]))
    fused = emb.fused(text_weight=0.5)
    assert float(fused[0] @ fused[1]) == pytest.approx(0.5)
    assert float(emb.fused(1.0)[0] @ emb.fused(1.0)[1]) == pytest.approx(1.0)


def test_new_only_search_adds_cold_candidates_outside_the_general_top():
    user = EvalUser("u", ["a"], [], {"new"})
    assert "new" not in _model(0.0, candidates=1).score_history(user.history)
    assert "new" in _model(0.0, new_candidates=1, candidates=1).score_history(user.history)


def test_subset_index_keeps_only_requested_items():
    sub = ExactIndex(IDS, VECTORS).subset({"c", "new"})
    assert sorted(sub.item_ids) == ["c", "new"]
    assert sub.similar("new", 5)[0][0] == "c"
