import os
import shutil
import requests
import redis
import faiss
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# -----------------------------
# Config
# -----------------------------
UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

r = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)

app = FastAPI(title="Agent GenAI Platform API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Globals
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
faiss_index = None
chunks_store = []  # list[str]

# -----------------------------
# Helpers
# -----------------------------
def extract_text_pdf(path: str) -> str:
    reader = PdfReader(path)
    out = []
    for p in reader.pages:
        t = p.extract_text()
        if t:
            out.append(t)
    return "\n".join(out)

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def build_faiss_index(chunks: list[str]):
    global faiss_index, chunks_store
    chunks_store = chunks

    emb = embed_model.encode(chunks, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(emb)

    dim = emb.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)  # cosine via normalized vectors
    faiss_index.add(emb)

# -----------------------------
# Routes
# -----------------------------
@app.get("/ping")
def ping():
    return {"status": "ok"}

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        return {"error": "Only PDF allowed"}

    path = os.path.join(UPLOAD_DIR, file.filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return {"message": "Uploaded", "filename": file.filename}

@app.post("/index")
def index_latest():
    pdfs = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
    if not pdfs:
        return {"error": "Upload a PDF first"}

    latest = max(pdfs, key=lambda f: os.path.getmtime(os.path.join(UPLOAD_DIR, f)))
    path = os.path.join(UPLOAD_DIR, latest)

    text = extract_text_pdf(path)
    chunks = chunk_text(text)

    build_faiss_index(chunks)
    return {"message": "Indexed", "pdf": latest, "chunks": len(chunks)}

@app.post("/ask")
def ask(question: str):
    global faiss_index

    if faiss_index is None or len(chunks_store) == 0:
        return {"error": "Index not built yet. Call /index first."}

    # Redis cache
    cached = r.get(question)
    if cached:
        return {"question": question, "answer": cached, "cached": True}

    # Retrieve top-k chunks
    q_emb = embed_model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)

    scores, ids = faiss_index.search(q_emb, k=3)
    retrieved = [chunks_store[i] for i in ids[0] if 0 <= i < len(chunks_store)]

    if not retrieved:
        return {"error": "No relevant context found."}

    context = "\n\n".join(retrieved)

    # If no Groq key, return retrieval-only response
    if not GROQ_API_KEY.strip():
        answer = context[:1200]
        return {"question": question, "answer": answer, "mode": "retrieval_only"}

    # Groq call
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": "Answer using ONLY the provided context. If missing, say you don't know."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        "temperature": 0.2,
    }

    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        answer = data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return {"question": question, "answer": f"LLM Error: {str(e)}", "mode": "retrieval_only"}

    # Save cache
    r.set(question, answer)

    return {"question": question, "answer": answer}

@app.get("/metrics")
def metrics():
    return {"redis_keys": r.dbsize(), "chunks_indexed": len(chunks_store)}