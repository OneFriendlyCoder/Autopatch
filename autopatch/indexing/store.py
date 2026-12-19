"""Keeps chunks and their two vectors in Qdrant, and runs the hybrid search."""
import os

from qdrant_client import QdrantClient, models as qm

from models import Chunk

DENSE_DIM = 768  # must match embedder.DENSE_DIM; not imported so this file loads without the models
_BATCH = 64


def _point_id(chunk_id: str) -> int:
    """Qdrant only takes ints or UUIDs; our ids are 64 bits of hex."""
    return int(chunk_id, 16)


class Store:
    """One collection per repo. QDRANT_URL picks a server, otherwise it is a local folder."""

    def __init__(self, collection: str, client: QdrantClient | None = None):
        if client is None:
            url = os.environ.get("QDRANT_URL")
            path = os.environ.get("QDRANT_PATH", os.path.expanduser("~/.cache/autopatch/qdrant"))
            # ponytail: local mode lets one process open the folder at a time; run a server if that bites
            client = QdrantClient(url=url) if url else QdrantClient(path=path)
        self.client = client
        self.collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config={"dense": qm.VectorParams(size=DENSE_DIM, distance=qm.Distance.COSINE)},
                # BM25 sparse vectors only rank properly with IDF applied by Qdrant
                sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            )

    def upsert(self, chunks: list[Chunk], vectors: list[tuple[list[float], dict]]) -> None:
        points = [
            qm.PointStruct(
                id=_point_id(c.id),
                vector={"dense": dense, "bm25": qm.SparseVector(**sparse)},
                payload=c.model_dump(),
            )
            for c, (dense, sparse) in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), _BATCH):
            self.client.upsert(self.collection, points[i:i + _BATCH])

    def set_payload(self, chunk: Chunk) -> None:
        """Refresh line numbers, calls, etc. without re-embedding."""
        self.client.overwrite_payload(self.collection, payload=chunk.model_dump(), points=[_point_id(chunk.id)])

    def delete(self, ids: list[str]) -> None:
        if ids:
            self.client.delete(self.collection, points_selector=[_point_id(i) for i in ids])

    def all_chunks(self) -> list[Chunk]:
        out: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset, with_payload=True)
            out += [Chunk(**p.payload) for p in points]
            if offset is None:
                return out

    def search(self, dense: list[float], sparse: dict, limit: int = 5) -> list[tuple[Chunk, float]]:
        """Best chunks by meaning and by exact words, merged with reciprocal rank fusion."""
        candidates = max(limit * 4, 20)
        prefetch = [qm.Prefetch(query=dense, using="dense", limit=candidates)]
        if sparse["indices"]:  # a query of only stopwords has no BM25 terms
            prefetch.append(qm.Prefetch(query=qm.SparseVector(**sparse), using="bm25", limit=candidates))
        res = self.client.query_points(
            self.collection, prefetch=prefetch, query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit, with_payload=True,
        )
        return [(Chunk(**p.payload), p.score) for p in res.points]

    def close(self) -> None:
        self.client.close()


if __name__ == "__main__":
    def mk(name):
        code = f"def {name}():\n    pass\n"
        return Chunk(id=Chunk.make_id("x.py", name), file_path="x.py", name=name, kind="function",
                     start_line=1, end_line=2, signature=f"def {name}():", header="# x.py",
                     code=code, code_hash=Chunk.hash_code(code))

    def vec(axis, term):
        dense = [0.0] * DENSE_DIM
        dense[axis] = 1.0
        return dense, {"indices": [term], "values": [1.0]}

    store = Store("t", QdrantClient(":memory:"))
    a, b = mk("a"), mk("b")
    store.upsert([a, b], [vec(0, 1), vec(1, 2)])
    assert sorted(c.name for c in store.all_chunks()) == ["a", "b"]
    assert store.search(*vec(1, 2))[0][0].id == b.id
    a.start_line = 10
    store.set_payload(a)
    assert {c.name: c.start_line for c in store.all_chunks()} == {"a": 10, "b": 1}
    store.delete([b.id])
    assert [c.name for c in store.all_chunks()] == ["a"]
    assert [c.name for c, _ in store.search(vec(0, 1)[0], {"indices": [], "values": []})] == ["a"]
    print("store ok")
