import numpy as np
import faiss
from .embed import embed_texts
from .index import faiss_index, chunks, meta

def search(query: str, k: int = 6) -> list[dict]:
    if faiss_index is None or len(chunks) == 0:
        return []

    q = embed_texts([query])
    distances, indices = faiss_index.search(q, k=k)

    results = []
    for score, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(chunks):
            results.append({
                "chunk": chunks[idx],
                "meta": meta[idx] if idx < len(meta) else {},
                "score": float(score)
            })
    return results
