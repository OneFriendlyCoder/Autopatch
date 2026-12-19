"""Index a repo (only what changed gets re-embedded) and search it.

    python index.py <repo>              # index
    python index.py <repo> "query..."   # index, then search
"""
import hashlib
import os
import sys
from pathlib import Path

import callgraph
from chunker import chunk_source
from embedder import embed_chunks, embed_query
from models import Chunk
from store import Store

SKIP_DIRS = {"venv", "env", "__pycache__", "node_modules", "site-packages", "build", "dist"}


def collection_name(repo: str) -> str:
    root = Path(repo).resolve()
    return f"{root.name}-{hashlib.sha256(str(root).encode()).hexdigest()[:8]}"


def chunk_repo(repo: str) -> list[Chunk]:
    root = Path(repo).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {repo}")
    chunks: list[Chunk] = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(files):
            path = Path(folder, f)
            if f.endswith(".py") and path.is_file():
                chunks += chunk_source(path.read_bytes(), path.relative_to(root).as_posix())
    return chunks


def index_repo(repo: str, store: Store) -> dict[str, int]:
    """Bring the store in line with the files on disk. Returns how much work was done."""
    chunks = chunk_repo(repo)
    callgraph.build(chunks)  # fills c.calls before it is stored
    old = {c.id: c for c in store.all_chunks()}

    fresh = [c for c in chunks if c.id not in old or old[c.id].embed_text() != c.embed_text()]
    fresh_ids = {c.id for c in fresh}
    moved = [c for c in chunks if c.id not in fresh_ids and old[c.id] != c]
    gone = list(old.keys() - {c.id for c in chunks})

    if fresh:
        store.upsert(fresh, embed_chunks(fresh))
    for c in moved:
        store.set_payload(c)
    store.delete(gone)
    return {"total": len(chunks), "embedded": len(fresh), "updated": len(moved), "deleted": len(gone)}


def search_code(query: str, store: Store, limit: int = 5, neighbours: int = 4) -> list[dict]:
    """Top matches for a query, each with the functions it calls and is called by."""
    hits = store.search(*embed_query(query), limit=limit)
    chunks = store.all_chunks()
    chunks.sort(key=lambda c: (c.file_path, c.start_line))
    callers = callgraph.build(chunks)
    by_id = {c.id: c for c in chunks}
    return [
        {
            "chunk": by_id[hit.id],
            "score": score,
            "neighbours": callgraph.neighbours(by_id[hit.id], chunks, callers, limit=neighbours),
        }
        for hit, score in hits
    ]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    repo, query = sys.argv[1], " ".join(sys.argv[2:])
    store = Store(collection_name(repo))
    try:
        print(index_repo(repo, store))
        if query:
            for r in search_code(query, store):
                c = r["chunk"]
                near = ", ".join(n.name for n in r["neighbours"])
                print(f"{r['score']:.3f}  {c.file_path}:{c.start_line}-{c.end_line}  {c.name}  [{near}]")
    finally:
        store.close()
