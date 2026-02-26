import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from app.retrieval.index import add_to_index

def tool_calculator(expr: str) -> str:
    # safe: digits + operators only
    if not re.fullmatch(r"[0-9\.\+\-\*\/\(\) ]+", expr.strip()):
        return "Invalid expression"
    try:
        return str(eval(expr, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"

def tool_add_url(url: str) -> dict:
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # chunking
    chunk_size, overlap = 800, 150
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    domain = urlparse(url).netloc
    meta_list = [{"source_type": "url", "source_name": domain, "source": url, "chunk_id": i} for i in range(len(chunks))]
    add_to_index(chunks, meta_list)

    return {"url": url, "chunks_added": len(chunks)}
