import numpy as np

from shoprec.models.embeddings import ItemEmbeddings, normalize
from shoprec.serving.vector_store import connect, similar_items, upsert_embeddings


def test_qdrant_roundtrip_in_memory():
    rng = np.random.default_rng(0)
    text = normalize(rng.normal(size=(20, 4)))
    image = normalize(rng.normal(size=(20, 3)))
    ids = []
    payloads = []
    for index in range(20):
        ids.append(f"i{index}")
        payloads.append({"item_id": f"i{index}", "is_new": index >= 15})
    emb = ItemEmbeddings(ids, text, image, np.ones(20, dtype=bool))
    fused = emb.fused(0.5)
    client = connect(":memory:")
    assert upsert_embeddings(client, "products", emb, fused, payloads, batch_size=7) == 20
    found = similar_items(client, "products", "i0", 3)
    expected = np.argsort(-(fused @ fused[0]))[1:4]
    names = []
    for name, _ in found:
        names.append(name)
    wanted = []
    for row in expected:
        wanted.append(f"i{row}")
    assert names == wanted
    new_only = similar_items(client, "products", "i0", 3, only_new=True)
    for name, _ in new_only:
        assert int(name[1:]) >= 15
    assert similar_items(client, "products", "missing", 3) == []
