from pathlib import Path
import requests
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
import numpy as np

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3:4b-instruct"

def embed(texts):
    res = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=180)
    res.raise_for_status()
    return np.asarray(res.json()["embeddings"], dtype=np.float32)

def llm(question):
    res = requests.post(f"{OLLAMA}/api/chat", json={
        "model": LLM_MODEL, "stream": False,
        "messages": [{"role": "user", "content": question}]
    }, timeout=180)
    res.raise_for_status()
    return res.json()["message"]["content"]

question = "Kapan sertifikasi ISO 27001 diperbarui?"
docs = Path("docs")
chunk_size, overlap = 600, 100
chunks = []

for file in docs.glob("*.md"):
    text = file.read_text()
    parts = text.split('\n## ')
    for idx, section in enumerate(parts):
        # Get heading (first line) as context
        lines = section.strip().splitlines()
        heading = lines[0] if lines else "General"
        
        # Sliding window per section
        for i in range(0, len(section), chunk_size - overlap):
            chunk = section[i : i + chunk_size].strip()
            if chunk:
                # CONTEXTUAL ENRICHMENT (Fast, deterministic, no LLM call)
                enriched = f"[{heading}]\n{chunk}"
                chunks.append(enriched)

if not chunks:
    raise RuntimeError("No chunks found in docs/")

docs_vector = embed(chunks)
query_vector = embed([question])[0]

top_k = 3
scores = docs_vector @ query_vector
top_idx = np.argsort(scores)[-top_k:]

embedding_model = TextEmbedding

candidates = [chunks[i] for i in reversed(top_idx)]
reranker = TextCrossEncoder('Xenova/ms-marcoo-MiniLM-L-6-v2')
rerank_scores = list(reranker.rerank(question, candidates))

base_best = candidates[0]
reranked_best = candidates[np.argmax(rerank_scores)]

# context = [chunks[i] for i in reversed(top_idx)]

prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I dont know".

Context:
{reranked_best}

Question: {question}"""

print(f"\n context:\n{reranked_best} \n\n llm=\n{llm(prompt)} \n")