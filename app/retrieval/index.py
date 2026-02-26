from pathlib import Path
import json
import faiss
from .embed import embed_texts

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

INDEX_PATH = DATA_DIR / "faiss.index"
META_PATH = DATA_DIR / "meta.json"

faiss_index = None
chunks: list[str] = []
meta: list[dict] = []

def save_index():
    global faiss_index, meta
    if faiss_index is None:
        return
    faiss.write_index(faiss_index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

def load_index():
    global faiss_index, meta
    if INDEX_PATH.exists():
        faiss_index = faiss.read_index(str(INDEX_PATH))
        if META_PATH.exists():
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        print("✅ FAISS index loaded")

def build_index(chunks, meta):
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(chunks, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, chunks, meta

def add_to_index(new_chunks: list[str], new_meta: list[dict]):
    global faiss_index, chunks, meta
    if not new_chunks:
        return

    emb = embed_texts(new_chunks)

    if faiss_index is None:
        dim = emb.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)

    faiss_index.add(emb)
    chunks.extend(new_chunks)
    meta.extend(new_meta)
    save_index()
