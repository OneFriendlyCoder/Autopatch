"""Turns chunks (and queries) into two vectors: dense for meaning, BM25 sparse for exact names."""
from fastembed import SparseTextEmbedding, TextEmbedding

from models import Chunk
DENSE_MODEL = "jinaai/jina-embeddings-v2-base-code"
SPARSE_MODEL = "Qdrant/bm25"
DENSE_DIM = 768

_dense = TextEmbedding(DENSE_MODEL)
_sparse = SparseTextEmbedding(SPARSE_MODEL)


def embed_chunks(chunks: list[Chunk]) -> list[tuple[list[float], dict]]:
    """One (dense, sparse) pair per chunk, in the same order. Sparse = {'indices': [...], 'values': [...]}."""
    texts = [c.embed_text() for c in chunks]
    dense = _dense.embed(texts, batch_size=16)
    sparse = _sparse.embed(texts, batch_size=16)
    return [
        (d.tolist(), {"indices": s.indices.tolist(), "values": s.values.tolist()})
        for d, s in zip(dense, sparse)
    ]


def embed_query(text: str) -> tuple[list[float], dict]:
    """Same two vectors for a search query (what search_code() sends to Qdrant)."""
    d = next(_dense.query_embed(text))
    s = next(_sparse.query_embed(text))
    return d.tolist(), {"indices": s.indices.tolist(), "values": s.values.tolist()}


if __name__ == "__main__":
    code = "def add(a, b):\n    return a + b\n"
    c = Chunk(id=Chunk.make_id("x.py", "add"), file_path="x.py", name="add", kind="function",
              start_line=1, end_line=2, signature="def add(a, b):", header="# x.py\ndef add(a, b):",
              code=code, code_hash=Chunk.hash_code(code))
    [(dense, sparse)] = embed_chunks([c])
    assert len(dense) == DENSE_DIM, len(dense)
    assert sparse["indices"] and len(sparse["indices"]) == len(sparse["values"])
    qd, qs = embed_query("function that adds two numbers")
    assert len(qd) == DENSE_DIM and qs["indices"]
    print("embedder ok")