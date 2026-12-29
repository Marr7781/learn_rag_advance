from pathlib import Path
import requests
import numpy as np

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3:4b-instruct"

#! FIXED/SLIDING WINDOW CHUNK

def embed(texts):
    res = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=180,
    )
    res.raise_for_status()
    return np.asarray(res.json()["embeddings"], dtype=np.float32)


def llm(question):
    res = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": LLM_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": question}],
        },
        timeout=180,
    )
    res.raise_for_status()
    return res.json()["message"]["content"]


question = "what is this context talking about?"
chunks = []
docs = Path("docs")
chunk_size = 300
overlap = 100

for file in docs.glob("*.md"):
    text = file.read_text()
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])

if not chunks:
    raise RuntimeError("No chunks found in docs/")

docs_vector = embed(chunks)           
query_vector = embed([question])[0] 

top_k = 3
scores = docs_vector @ query_vector #[0.2, 0.5, 0.9, 0.1, etc]
top_idx = np.argsort(scores)[-top_k:]

context = [chunks[i] for i in reversed(top_idx)]

prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I dont know".

Context:
{context}

Question: {question}"""

print(f"\n context:\n{context} \n\n llm=\n{llm(prompt)} \n")